"""HumanEval pass@1 evaluation with SAE-based feature masking.

WHEN TO USE:
    - Phase 2 main result: "Does the identified mask preserve HumanEval coding ability?"
    - Called by run_identification.py (with --run-humaneval) or run_poc.py
    - Want to measure pass@1 on HumanEval tasks with/without masking

HOW IT WORKS:
    1. Loads model + SAEs, installs suppression hooks (like masked_eval.py)
    2. For each HumanEval task:
       - Generates completion with do_sample=False (greedy)
       - Cleans completion to indented function body only
       - Writes to JSONL for scoring
    3. Scores completions using Windows-safe subprocess scorer:
       - Spawns separate process for each task (timeout-based)
       - No signal.setitimer (not available on Windows)
    4. Computes pass@1 = fraction of tasks solved

WHY THIS EXISTS:
    - HumanEval is the standard benchmark for code generation
    - pass@1 measures: "Does the model get it right on the first try?"
    - Windows-safe scoring avoids the setitimer issue on Windows

TYPICAL USAGE:
    python SHARD/humaneval_eval.py --model Qwen/Qwen3.5-2B --device gpu --sae-dir SAES --layers 1-23 --mask SHARD/out/id_sweep_k4/k0.950_f1.0e-04/mask_identified.pt --strength 1.0 --max-tasks 20 --allow-exec

OUTPUT:
    - JSON with: pass@1, total_tasks, solved_tasks, avg_tokens
    - JSONL with all generated completions (if --samples-out given)
"""
import argparse
import contextlib
import json
import time
from dataclasses import dataclass
from pathlib import Path
from multiprocessing import get_context

import sys
import torch
from pathlib import Path
from transformers import AutoModelForCausalLM, AutoTokenizer

# Allow importing from utils/ (sibling directory)
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "utils"))

# Updated import after moving sae_utils.py to utils/
from sae_utils import load_sae


def parse_layers(spec: str, *, n_layers: int) -> list[int]:
    spec = spec.strip().lower()
    if spec in {"", "none", "off"}:
        return []
    if spec in {"all", "*"}:
        return list(range(n_layers))
    layers: set[int] = set()
    for part in spec.split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            lo_s, hi_s = part.split("-", 1)
            lo, hi = int(lo_s), int(hi_s)
            for i in range(lo, hi + 1):
                layers.add(i)
        else:
            layers.add(int(part))
    return sorted(i for i in layers if 0 <= i < n_layers)


def parse_dtype(name: str) -> torch.dtype:
    key = name.strip().lower()
    if key in {"fp32", "float32", "f32"}:
        return torch.float32
    if key in {"fp16", "float16", "f16"}:
        return torch.float16
    if key in {"bf16", "bfloat16"}:
        return torch.bfloat16
    raise ValueError(f"Unsupported dtype: {name!r} (use float32/float16/bfloat16)")


def build_suppression_hook(*, sae, keep_mask: torch.Tensor, strength: float, device: torch.device | None = None):
    drop_mask = (~keep_mask.to(dtype=torch.bool)).flatten()
    drop_idx = drop_mask.nonzero(as_tuple=True)[0]

    compute_dtype = sae.w_enc.dtype
    if int(drop_idx.numel()) == 0:
        def _noop(module, input, output):
            return output

        return _noop

    w_enc_drop = sae.w_enc.index_select(0, drop_idx).contiguous()  # (F_drop, D)
    b_enc_drop = sae.b_enc.index_select(0, drop_idx).contiguous()  # (F_drop,)
    w_dec_drop = sae.w_dec.index_select(1, drop_idx).contiguous()  # (D, F_drop)

    # Move sliced weights to target device (e.g. GPU) while keeping full SAE on CPU
    if device is not None:
        w_enc_drop = w_enc_drop.to(device=device)
        b_enc_drop = b_enc_drop.to(device=device)
        w_dec_drop = w_dec_drop.to(device=device)

    def _hook(module, input, output):
        hidden = output[0] if isinstance(output, tuple) else output
        orig_dtype = hidden.dtype
        x = hidden.to(dtype=compute_dtype)
        pre = x @ w_enc_drop.T + b_enc_drop
        f_drop = torch.relu(pre)
        delta = f_drop @ w_dec_drop.T
        delta = delta.to(dtype=orig_dtype)
        return (hidden - strength * delta).to(dtype=orig_dtype)

    return _hook


@dataclass(frozen=True)
class HumanEvalResult:
    tasks: int
    pass_at_1: float | None
    seconds: float


def try_import_human_eval():
    try:
        from human_eval.data import read_problems  # type: ignore
        from human_eval.evaluation import evaluate_functional_correctness  # type: ignore
        import human_eval.execution as he_execution  # type: ignore

        return read_problems, evaluate_functional_correctness, he_execution
    except Exception as e:  # pragma: no cover
        raise SystemExit(
            "Missing dependency: human-eval. Install with: pip install human-eval\n"
            f"Original import error: {e}"
        )


def _unsafe_execute_no_alarm(problem: dict, completion: str, timeout_s: float, result_queue) -> None:
    # Import inside subprocess for Windows spawn compatibility.
    from human_eval.execution import (  # type: ignore
        reliability_guard,
        swallow_io,
        create_tempdir,
    )

    with create_tempdir():
        import os
        import shutil

        rmtree = shutil.rmtree
        rmdir = os.rmdir
        chdir = os.chdir

        reliability_guard()

        check_program = (
            problem["prompt"] + completion + "\n" + problem["test"] + "\n" + f"check({problem['entry_point']})"
        )

        try:
            exec_globals = {}
            with swallow_io():
                exec(check_program, exec_globals)
            result_queue.put("passed")
        except BaseException as e:  # pragma: no cover
            result_queue.put(f"failed: {e}")

        shutil.rmtree = rmtree
        os.rmdir = rmdir
        os.chdir = chdir


def _check_correctness_no_alarm(problem: dict, completion: str, timeout_s: float) -> dict:
    # Use spawn context explicitly on Windows for consistent behavior.
    ctx = get_context("spawn")
    q = ctx.Queue(maxsize=1)
    p = ctx.Process(target=_unsafe_execute_no_alarm, args=(problem, completion, timeout_s, q))
    p.start()
    p.join(timeout=timeout_s + 1.0)
    if p.is_alive():
        p.kill()

    result = None
    try:
        result = q.get_nowait()
    except BaseException:
        result = "timed out"

    passed = str(result) == "passed"
    return {"passed": passed, "result": str(result)}


def score_samples_windows_safe(
    *,
    sample_file: Path,
    problems: dict,
    timeout: float,
) -> dict:
    """Score HumanEval samples without signal.setitimer (Windows-safe).

    The upstream human-eval harness uses `signal.setitimer` inside the sandbox
    process. That API doesn't exist on Windows, causing every task to fail.

    This scorer:
    - runs each sample in its own sandbox subprocess
    - relies on Process.join(timeout) + kill for timeouts
    - computes pass@1 as mean(passed) over attempted tasks (k=1)
    """

    # Load samples
    samples = []
    with sample_file.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            samples.append(json.loads(line))

    # Execute tests
    per_sample_results = []
    passed = 0
    attempted = 0
    for i, sample in enumerate(samples, start=1):
        task_id = sample["task_id"]
        completion = sample.get("completion", "")
        if task_id not in problems:
            continue
        attempted += 1
        print(f"[{i}/{len(samples)}] Scoring {task_id} ...")
        res = _check_correctness_no_alarm(problems[task_id], completion, timeout)
        if res["passed"]:
            passed += 1
        per_sample_results.append(
            {
                "task_id": task_id,
                "completion": completion,
                "passed": bool(res["passed"]),
                "result": res["result"],
            }
        )

    out_file = sample_file.as_posix() + "_results.jsonl"
    Path(out_file).write_text("\n".join(json.dumps(r) for r in per_sample_results) + "\n", encoding="utf-8")

    pass_at_1 = (passed / attempted) if attempted else 0.0
    return {"pass@1": float(pass_at_1), "attempted": int(attempted)}


def generate_completions(
    *,
    model,
    tokenizer,
    problems: dict,
    device: torch.device,
    max_new_tokens: int,
) -> list[dict]:
    def clean_completion(text: str) -> str:
        # HumanEval concatenates: prompt + completion + test.
        # We want ONLY the function body (indented). Many LMs emit extra top-level
        # code (prints/tests/extra defs) which can introduce syntax errors.
        text = text.replace("\r\n", "\n").replace("\r", "\n")
        lines = text.split("\n")

        # Start at the first indented line (function body).
        start = None
        for i, line in enumerate(lines):
            if line.startswith((" ", "\t")):
                start = i
                break
        if start is None:
            return ""

        kept: list[str] = []
        for line in lines[start:]:
            if line == "":
                kept.append(line)
                continue
            if line.startswith((" ", "\t")):
                kept.append(line)
                continue
            # Returned to column 0 => stop (top-level junk).
            break

        out = "\n".join(kept).rstrip() + "\n"
        return out

    samples = []
    items = list(problems.items())
    for i, (task_id, prob) in enumerate(items, start=1):
        print(f"[{i}/{len(items)}] Generating {task_id} ...")
        prompt = prob["prompt"]
        inputs = tokenizer(prompt, return_tensors="pt").to(device)
        out = model.generate(
            **inputs,
            do_sample=False,
            temperature=None,
            top_p=None,
            max_new_tokens=int(max_new_tokens),
            pad_token_id=tokenizer.eos_token_id,
            use_cache=True,
        )
        gen = out[0, inputs["input_ids"].shape[1] :]
        completion = tokenizer.decode(gen, skip_special_tokens=True)
        completion = clean_completion(completion)
        samples.append({"task_id": task_id, "completion": completion})
    return samples


def clean_samples_file(samples_in: Path, *, samples_out: Path) -> int:
    n = 0
    samples_out.parent.mkdir(parents=True, exist_ok=True)
    with samples_in.open("r", encoding="utf-8") as fin, samples_out.open("w", encoding="utf-8") as fout:
        for line in fin:
            line = line.strip()
            if not line:
                continue
            blob = json.loads(line)
            completion = str(blob.get("completion", ""))
            completion = completion.replace("\r\n", "\n").replace("\r", "\n")
            lines = completion.split("\n")
            start = None
            for i, ln in enumerate(lines):
                if ln.startswith((" ", "\t")):
                    start = i
                    break
            if start is None:
                cleaned = ""
            else:
                kept: list[str] = []
                for ln in lines[start:]:
                    if ln == "":
                        kept.append(ln)
                        continue
                    if ln.startswith((" ", "\t")):
                        kept.append(ln)
                        continue
                    break
                cleaned = "\n".join(kept).rstrip() + "\n"
            blob["completion"] = cleaned
            fout.write(json.dumps(blob) + "\n")
            n += 1
    return n


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="Qwen/Qwen3.5-2B")
    p.add_argument("--device", default="auto", help="cpu | cuda | dml | dml:1 | auto")

    p.add_argument("--sae-dir", type=Path, default=Path("SAEs"))
    p.add_argument("--mask", type=Path, default=None, help="Optional mask file for identified/random condition")
    p.add_argument("--layers", default="1-23")
    p.add_argument("--strength", type=float, default=1.0)
    p.add_argument("--sae-dtype", default="float32")

    p.add_argument("--max-new-tokens", type=int, default=256)
    p.add_argument(
        "--max-tasks",
        type=int,
        default=0,
        help="If >0, only run the first N HumanEval tasks (useful for smoke tests).",
    )

    p.add_argument(
        "--allow-exec",
        action="store_true",
        help="HumanEval scoring executes generated code in a sandboxed subprocess. Require explicit opt-in.",
    )

    p.add_argument(
        "--score-only",
        action="store_true",
        help="Skip generation and only score an existing samples file (given by --samples-out).",
    )

    p.add_argument("--samples-out", type=Path, default=Path("SHARD/out/humaneval_samples.jsonl"))
    p.add_argument("--json-out", type=Path, default=Path("SHARD/out/humaneval_result.json"))
    args = p.parse_args()

    read_problems, evaluate_functional_correctness, he_execution = try_import_human_eval()

    # Windows compatibility: human-eval's sandbox uses signal.setitimer for timeouts,
    # which is not available on Windows (AttributeError => every task fails).
    # We can safely disable the inner alarm-based timeout and rely on the outer
    # multiprocessing join/kill timeout already used by human-eval.
    try:
        import signal  # noqa: WPS433

        has_setitimer = hasattr(signal, "setitimer")
    except Exception:  # pragma: no cover
        has_setitimer = False

    windows_safe_scoring = not has_setitimer

    # Allow importing from utils/ (sibling directory)
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "utils"))

    from device_utils import resolve_device
    from directml_patch import apply_directml_patches
    device = resolve_device(args.device)
    
    # Apply DirectML patches for Qwen3.5 compatibility
    if device.type == "privateuseone":
        apply_directml_patches()
    
    tokenizer = None
    model = None

    hooks = []
    seconds = 0.0

    if not args.score_only:
        tokenizer = AutoTokenizer.from_pretrained(args.model)
        if device.type == "privateuseone":
            # directml_patch is in utils/ (accessed via sys.path)
            from directml_patch import load_model_for_directml
            model = load_model_for_directml(args.model, device, dtype=torch.float32)
        else:
            model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.float32)
            model.to(device)
        model.eval()

        n_layers = len(model.model.layers)
        layers = parse_layers(args.layers, n_layers=n_layers)

        if args.mask is not None and layers and float(args.strength) != 0.0:
            mask_blob = torch.load(args.mask, map_location="cpu")
            mask_by_layer: dict[int, torch.Tensor] = {int(k): v for k, v in mask_blob["mask"].items()}

            sae_dtype = parse_dtype(args.sae_dtype)
            if device.type == "cpu" and sae_dtype in {torch.float16, torch.bfloat16}:
                print(
                    "WARNING: --sae-dtype is float16/bfloat16 on CPU. "
                    "This is often much slower than float32 for SAE matmuls."
                )

            for layer in layers:
                if layer not in mask_by_layer:
                    continue
                # Load SAE on CPU to save GPU memory; only sliced weights go to GPU
                sae = load_sae(args.sae_dir / f"layer{layer}.sae.pt", device=torch.device("cpu"), dtype=sae_dtype)
                keep = mask_by_layer[layer].to(device="cpu")
                h = model.model.layers[layer].register_forward_hook(
                    build_suppression_hook(sae=sae, keep_mask=keep, strength=float(args.strength), device=device)
                )
                hooks.append(h)

        problems = read_problems()
        if int(args.max_tasks) > 0:
            keys = sorted(problems.keys())[: int(args.max_tasks)]
            problems = {k: problems[k] for k in keys}

        start = time.perf_counter()
        samples = generate_completions(
            model=model,
            tokenizer=tokenizer,
            problems=problems,
            device=device,
            max_new_tokens=int(args.max_new_tokens),
        )
        seconds = time.perf_counter() - start

        args.samples_out.parent.mkdir(parents=True, exist_ok=True)
        with args.samples_out.open("w", encoding="utf-8") as f:
            for s in samples:
                f.write(json.dumps(s) + "\n")

    # Always clean the samples before scoring to avoid top-level junk.
    samples_in = args.samples_out
    samples_clean = args.samples_out.parent / f"{args.samples_out.stem}_clean.jsonl"
    tasks = clean_samples_file(samples_in, samples_out=samples_clean)

    pass_at_1 = None
    if args.allow_exec:
        if windows_safe_scoring:
            problems = read_problems()
            res = score_samples_windows_safe(
                sample_file=samples_clean,
                problems=problems,
                timeout=3.0,
            )
            pass_at_1 = float(res.get("pass@1", 0.0))
        else:
            # This runs correctness checks in subprocesses with timeouts (per human-eval harness).
            res = evaluate_functional_correctness(
                sample_file=str(samples_clean),
                k=[1],
                timeout=3.0,
                ignore_incomplete=(int(args.max_tasks) > 0),
            )
            # human-eval returns e.g. {'pass@1': 0.12}
            pass_at_1 = float(res.get("pass@1")) if "pass@1" in res else None

    for h in hooks:
        h.remove()

    out = HumanEvalResult(tasks=int(tasks), pass_at_1=pass_at_1, seconds=float(seconds))
    args.json_out.parent.mkdir(parents=True, exist_ok=True)
    args.json_out.write_text(json.dumps(out.__dict__, indent=2) + "\n", encoding="utf-8")

    print(f"Tasks: {out.tasks}")
    print(f"Seconds: {out.seconds:.2f}")
    if out.pass_at_1 is None:
        print("pass@1: (not computed; re-run with --allow-exec)")
    else:
        print(f"pass@1: {out.pass_at_1:.4f}")


if __name__ == "__main__":
    main()

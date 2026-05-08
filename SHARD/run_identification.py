"""Phase 1: Build identified and random masks from pre-computed SAE activation rates.

WHEN TO USE:
    - AFTER Phase 0 (run_phase0.py) has produced rates_python.pt and rates_text.pt
    - Need to create masks that keep "Python-relevant" features
    - Before running HumanEval evaluation (Phase 2 / run_poc.py)

HOW IT WORKS:
    1. Loads pre-computed activation rates (Python vs text)
    2. Builds IDENTIFIED mask: keeps features where Python rate > threshold
       - Threshold = percentile of (rate_python - rate_text) distribution
       - Default percentile: 20 (keep top 80% most Python-specific features)
    3. Builds RANDOM mask: keeps same number of features per layer, randomly chosen
       - This is the control condition
    4. Optionally runs HumanEval pass@1 with both masks (if --run-humaneval)
    5. Writes comparison JSON report

WHY THIS EXISTS:
    - The identified mask should preserve Python coding ability
    - The random mask controls for "number of features kept" (not which ones)
    - HumanEval pass@1 measures actual coding performance

TYPICAL USAGE:
    python SHARD/run_identification.py --rates-python SHARD/out/rates_python.pt --rates-text SHARD/out/rates_text.pt --percentile 20 --layers 1-23 --run-humaneval --allow-exec

OUTPUTS:
    - SHARD/out/id_sweep_k4/k0.950_f1.0e-04/mask_identified.pt
    - SHARD/out/id_sweep_k4/k0.950_f1.0e-04/mask_random.pt
    - SHARD/out/id_sweep_k4/identification_report.json (if HumanEval run)
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class RunOut:
    examples: int
    avg_nll: float


def run(cmd: list[str]) -> None:
    print("\n$ " + " ".join(cmd))
    subprocess.check_call(cmd)


def run_if_missing(cmd: list[str], *, outputs: list[Path], resume: bool) -> None:
    if resume and all(p.exists() for p in outputs):
        print("\n$ (resume) skipping; outputs exist: " + ", ".join(str(p) for p in outputs))
        return
    run(cmd)


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def normalize_masked_eval_json(blob: dict) -> dict:
    # Backwards compatible with older masked_eval outputs.
    examples = int(blob.get("examples", 0))
    avg_nll = float(blob.get("avg_nll"))
    finite_examples = int(blob.get("finite_examples", examples))
    nonfinite_examples = int(blob.get("nonfinite_examples", 0))
    nonfinite_rate = float(blob.get("nonfinite_rate", 0.0))
    return {
        "examples": examples,
        "avg_nll": avg_nll,
        "finite_examples": finite_examples,
        "nonfinite_examples": nonfinite_examples,
        "nonfinite_rate": nonfinite_rate,
    }


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="Qwen/Qwen3.5-2B")
    p.add_argument("--device", default="cpu")
    p.add_argument("--layers", default="1-23")

    p.add_argument(
        "--profile-data",
        type=Path,
        default=Path("SHARD/data/python.jsonl"),
        help="Python corpus jsonl used to profile python activation rates (no contrast required).",
    )
    p.add_argument(
        "--eval-data",
        type=Path,
        default=Path("SHARD/data/python_eval.jsonl"),
        help="Python corpus jsonl used for NLL evaluation.",
    )

    p.add_argument("--profile-examples", type=int, default=500)
    p.add_argument("--eval-examples", type=int, default=100)

    p.add_argument("--activation-thresh", type=float, default=0.01)
    p.add_argument("--python-floor", type=float, default=1e-4)
    p.add_argument("--keep-fraction", type=float, default=0.30)
    p.add_argument("--seed", type=int, default=0)

    p.add_argument("--strength", type=float, default=1.0)
    p.add_argument("--sae-dtype-eval", default="float32")
    p.add_argument("--sae-dtype-profile", default="float32")

    p.add_argument("--humaneval", action="store_true", help="Also run HumanEval generation + (optional) scoring")
    p.add_argument(
        "--allow-exec",
        action="store_true",
        help="Allow HumanEval harness to execute generated code to compute pass@1.",
    )
    p.add_argument(
        "--humaneval-tasks",
        type=int,
        default=0,
        help="If >0, only run the first N HumanEval tasks (smoke tests / fast iteration).",
    )
    p.add_argument("--max-new-tokens", type=int, default=256)

    p.add_argument("--resume", action="store_true")
    p.add_argument("--out-dir", type=Path, default=Path("SHARD/out/identification"))

    args = p.parse_args()

    root = Path(__file__).resolve().parents[1]
    py = sys.executable
    out_dir = (root / args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    rates_py = out_dir / "rates_python.pt"
    id_mask = out_dir / "mask_identified.pt"
    rand_mask = out_dir / "mask_random.pt"

    # 1) Profile python activation rates (python-only)
    run_if_missing(
        [
            py,
            str(root / "SHARD" / "profile_sae_rates.py"),
            "--model",
            args.model,
            "--domain",
            "python",
            "--data",
            str(root / args.profile_data),
            "--layers",
            args.layers,
            "--max-examples",
            str(args.profile_examples),
            "--activation-thresh",
            str(args.activation_thresh),
            "--sae-dtype",
            args.sae_dtype_profile,
            "--device",
            args.device,
            "--out",
            str(rates_py),
        ],
        outputs=[rates_py],
        resume=args.resume,
    )

    # 2) Build identified mask (keep top keep_fraction features by python rate)
    run_if_missing(
        [
            py,
            str(root / "SHARD" / "make_id_mask.py"),
            "--rates-python",
            str(rates_py),
            "--keep-fraction",
            str(args.keep_fraction),
            "--python-floor",
            str(args.python_floor),
            "--out",
            str(id_mask),
        ],
        outputs=[id_mask],
        resume=args.resume,
    )

    # 3) Random mask control (same per-layer kept counts)
    run_if_missing(
        [
            py,
            str(root / "SHARD" / "make_random_mask.py"),
            "--template-mask",
            str(id_mask),
            "--seed",
            str(args.seed),
            "--out",
            str(rand_mask),
        ],
        outputs=[rand_mask],
        resume=args.resume,
    )

    # 4) NLL evals (baseline vs identified vs random)
    py_base = out_dir / "py_base.json"
    py_id = out_dir / "py_identified.json"
    py_rand = out_dir / "py_random.json"

    timings = {}

    def timed(label: str, cmd: list[str], out_path: Path):
        if args.resume and out_path.exists():
            return
        start = time.perf_counter()
        run(cmd)
        timings[label] = time.perf_counter() - start

    eval_data = root / args.eval_data

    timed(
        "python_baseline_seconds",
        [
            py,
            str(root / "SHARD" / "masked_eval.py"),
            "--model",
            args.model,
            "--mask",
            str(id_mask),
            "--data",
            str(eval_data),
            "--layers",
            "none",
            "--max-examples",
            str(args.eval_examples),
            "--strength",
            "0.0",
            "--device",
            args.device,
            "--json-out",
            str(py_base),
        ],
        py_base,
    )

    timed(
        "python_identified_seconds",
        [
            py,
            str(root / "SHARD" / "masked_eval.py"),
            "--model",
            args.model,
            "--mask",
            str(id_mask),
            "--data",
            str(eval_data),
            "--layers",
            args.layers,
            "--max-examples",
            str(args.eval_examples),
            "--strength",
            str(args.strength),
            "--sae-dtype",
            args.sae_dtype_eval,
            "--device",
            args.device,
            "--json-out",
            str(py_id),
        ],
        py_id,
    )

    timed(
        "python_random_seconds",
        [
            py,
            str(root / "SHARD" / "masked_eval.py"),
            "--model",
            args.model,
            "--mask",
            str(rand_mask),
            "--data",
            str(eval_data),
            "--layers",
            args.layers,
            "--max-examples",
            str(args.eval_examples),
            "--strength",
            str(args.strength),
            "--sae-dtype",
            args.sae_dtype_eval,
            "--device",
            args.device,
            "--json-out",
            str(py_rand),
        ],
        py_rand,
    )

    base = normalize_masked_eval_json(read_json(py_base))
    identified = normalize_masked_eval_json(read_json(py_id))
    random_ = normalize_masked_eval_json(read_json(py_rand))

    base_nll = float(base["avg_nll"])
    id_nll = float(identified["avg_nll"])
    rand_nll = float(random_["avg_nll"])

    report = {
        "mode": "identification",
        "model": args.model,
        "device": args.device,
        "layers": args.layers,
        "profile": {
            "data": str(args.profile_data),
            "examples": int(args.profile_examples),
            "activation_thresh": float(args.activation_thresh),
            "sae_dtype": args.sae_dtype_profile,
            "rates_path": str(rates_py),
        },
        "mask": {
            "keep_fraction": float(args.keep_fraction),
            "python_floor": float(args.python_floor),
            "identified_path": str(id_mask),
            "random_path": str(rand_mask),
            "random_seed": int(args.seed),
        },
        "python_nll": {
            "eval_data": str(args.eval_data),
            "examples": int(args.eval_examples),
            "baseline": base,
            "identified": identified,
            "random": random_,
            "identified_rel_increase": (id_nll / base_nll) - 1.0,
            "random_rel_increase": (rand_nll / base_nll) - 1.0,
        },
        "timings": timings,
        "humaneval": None,
    }

    if args.humaneval:
        he = {}
        for label, mask_path in [
            ("baseline", None),
            ("identified", id_mask),
            ("random", rand_mask),
        ]:
            samples_out = out_dir / f"humaneval_{label}_samples.jsonl"
            json_out = out_dir / f"humaneval_{label}_result.json"

            cmd = [
                py,
                str(root / "SHARD" / "humaneval_eval.py"),
                "--model",
                args.model,
                "--device",
                args.device,
                "--layers",
                args.layers,
                "--strength",
                str(args.strength),
                "--sae-dtype",
                args.sae_dtype_eval,
                "--max-tasks",
                str(int(args.humaneval_tasks)),
                "--max-new-tokens",
                str(args.max_new_tokens),
                "--samples-out",
                str(samples_out),
                "--json-out",
                str(json_out),
            ]
            if mask_path is not None:
                cmd += ["--mask", str(mask_path)]
            if args.allow_exec:
                cmd += ["--allow-exec"]

            run_if_missing(cmd, outputs=[json_out, samples_out], resume=args.resume)
            he[label] = read_json(json_out)

        report["humaneval"] = he

    out_path = out_dir / "report.json"
    out_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    print("\n=== Identification Report ===")
    print(out_path.read_text(encoding="utf-8"))
    print(f"\nSaved report -> {out_path}")


if __name__ == "__main__":
    main()

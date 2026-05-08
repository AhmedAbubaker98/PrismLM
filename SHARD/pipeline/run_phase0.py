"""Phase 0: Profile SAE feature activation rates for Python vs text corpora.

WHEN TO USE:
    - FIRST STEP in the SHARD pipeline
    - Need to compute which SAE features activate for Python code vs natural text
    - Before building any masks (identified, random, etc.)

HOW IT WORKS:
    1. Optionally builds corpus via corpus_builder.py (CodeSearchNet + Wikitext)
    2. For each percentile (default: 25, optionally 20):
       a. Splits corpus into train/eval
       b. Profiles SAE rates on train split (calls profile_sae_rates.py)
       c. Builds identified mask from train rates (calls make_id_mask.py)
       d. Evaluates NLL on eval split with identified mask (calls masked_eval.py)
       e. Also evaluates with random mask for control
    3. Writes structured JSON report comparing results across percentiles

WHY THIS EXISTS:
    - Need baseline activation rates to identify "Python-relevant" features
    - The identified mask keeps features where: rate_python > percentile(rate_python - rate_text)
    - Layer-by-layer profiling avoids OOM on GPU (loads one SAE at a time)

TYPICAL USAGE:
    python SHARD/run_phase0.py --skip-build --percentiles 25,20 --train-size 400 --eval-size 100 --layers 1-23 --device gpu

OUTPUTS:
    - SHARD/out/rates_python.pt, rates_text.pt (activation rates per layer)
    - SHARD/out/id_sweep_k4/k{frac}_f{floor}/mask_identified.pt (masks)
    - SHARD/out/id_sweep_k4/k{frac}_f{floor}/eval_{split}_identified_nll.json (NLL results)
    - SHARD/out/id_sweep_k4/summary.json (comparison report)
"""
from __future__ import annotations

import argparse
import json
import random
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

import sys
import torch
from pathlib import Path

# Allow importing from utils/ (sibling directory)
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "utils"))

# Updated import after moving device_utils.py to utils/
from device_utils import resolve_device


@dataclass(frozen=True)
class EvalResult:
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


def read_jsonl(path: Path) -> list[dict]:
    items: list[dict] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            items.append(json.loads(line))
    return items


def write_jsonl(path: Path, items: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for obj in items:
            f.write(json.dumps(obj) + "\n")


def split_train_eval(
    *,
    in_path: Path,
    train_path: Path,
    eval_path: Path,
    train_size: int,
    eval_size: int,
    seed: int,
) -> None:
    items = read_jsonl(in_path)
    if len(items) < train_size + eval_size:
        raise SystemExit(
            f"Not enough examples in {in_path} ({len(items)}) for train={train_size} eval={eval_size}"
        )

    rng = random.Random(seed)
    rng.shuffle(items)
    train = items[:train_size]
    eval_ = items[train_size : train_size + eval_size]

    write_jsonl(train_path, train)
    write_jsonl(eval_path, eval_)

    print(f"Wrote train -> {train_path} ({len(train)})")
    print(f"Wrote eval  -> {eval_path} ({len(eval_)})")


def load_eval_json(path: Path) -> EvalResult:
    blob = json.loads(path.read_text(encoding="utf-8"))
    return EvalResult(examples=int(blob["examples"]), avg_nll=float(blob["avg_nll"]))


def mask_kept_fraction(mask_path: Path) -> float:
    blob = torch.load(mask_path, map_location="cpu")
    masks: dict[int, torch.Tensor] = {int(k): v for k, v in blob["mask"].items()}
    if not masks:
        return 0.0
    kept = []
    for m in masks.values():
        kept.append(float(m.to(torch.float32).mean().item()))
    return float(sum(kept) / len(kept))


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="Qwen/Qwen3.5-2B")
    p.add_argument("--device", default="auto", help="cpu | cuda | dml | dml:1 | auto (tries DirectML GPU first)")
    p.add_argument("--layers", default="1-23", help="Layers to profile/mask (default excludes 0)")

    p.add_argument("--n-total", type=int, default=500, help="Total corpus samples per domain")
    p.add_argument("--train-size", type=int, default=400)
    p.add_argument("--eval-size", type=int, default=100)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--max-length", type=int, default=256)

    p.add_argument("--activation-thresh", type=float, default=0.01)
    p.add_argument("--python-floor", type=float, default=1e-4)
    p.add_argument("--score", default="python_rate", choices=["python_rate", "diff", "diff_times_python", "ratio"])

    p.add_argument(
        "--percentiles",
        default="25",
        help="Comma-separated diff-percentiles to try, e.g. '25' or '25,20'",
    )

    p.add_argument("--strength", type=float, default=1.0)
    p.add_argument(
        "--sae-dtype-eval",
        default="float32",
        help="float32/float16/bfloat16 (note: float16 on CPU can be slower)",
    )
    p.add_argument("--sae-dtype-profile", default="float32", help="float32/float16/bfloat16")

    p.add_argument("--skip-build", action="store_true", help="Skip corpus_builder (assume SHARD/data/*.jsonl exist)")
    p.add_argument(
        "--resume",
        action="store_true",
        help="Reuse existing split/profile/mask/eval artifacts in out-dir and SHARD/data when present.",
    )
    p.add_argument("--out-dir", type=Path, default=Path("SHARD/out/phase0"))
    args = p.parse_args()

    root = Path(__file__).resolve().parents[1]
    py = sys.executable

    data_dir = root / "SHARD" / "data"
    out_dir = root / args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    python_all = data_dir / "python.jsonl"
    text_all = data_dir / "text.jsonl"

    if not args.skip_build:
        # Updated path after moving corpus_builder.py to utils/
        run(
            [
                py,
                str(root / "SHARD" / "utils" / "corpus_builder.py"),
                "--model",
                args.model,
                "--n-python",
                str(args.n_total),
                "--n-text",
                str(args.n_total),
                "--max-length",
                str(args.max_length),
                "--seed",
                str(args.seed),
            ]
        )

    # Split train/eval (B)
    py_train = data_dir / "python_train.jsonl"
    py_eval = data_dir / "python_eval.jsonl"
    tx_train = data_dir / "text_train.jsonl"
    tx_eval = data_dir / "text_eval.jsonl"

    if args.resume and all(p.exists() for p in [py_train, py_eval, tx_train, tx_eval]):
        print("\n(resume) skipping split; train/eval JSONLs already exist")
    else:
        split_train_eval(
            in_path=python_all,
            train_path=py_train,
            eval_path=py_eval,
            train_size=args.train_size,
            eval_size=args.eval_size,
            seed=args.seed,
        )
        split_train_eval(
            in_path=text_all,
            train_path=tx_train,
            eval_path=tx_eval,
            train_size=args.train_size,
            eval_size=args.eval_size,
            seed=args.seed,
        )

    # Profile rates on train split (C)
    rates_py = out_dir / "rates_python_train.pt"
    rates_tx = out_dir / "rates_text_train.pt"

    run_if_missing(
        [
            py,
            str(root / "SHARD" / "utils" / "profile_sae_rates.py"),
            "--model",
            args.model,
            "--domain",
            "python",
            "--data",
            str(py_train),
            "--layers",
            args.layers,
            "--max-examples",
            str(args.train_size),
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
    run_if_missing(
        [
            py,
            str(root / "SHARD" / "utils" / "profile_sae_rates.py"),
            "--model",
            args.model,
            "--domain",
            "text",
            "--data",
            str(tx_train),
            "--layers",
            args.layers,
            "--max-examples",
            str(args.train_size),
            "--activation-thresh",
            str(args.activation_thresh),
            "--sae-dtype",
            args.sae_dtype_profile,
            "--device",
            args.device,
            "--out",
            str(rates_tx),
        ],
        outputs=[rates_tx],
        resume=args.resume,
    )

    percentiles = [float(x.strip()) for x in args.percentiles.split(",") if x.strip()]
    if not percentiles:
        raise SystemExit("No percentiles provided")

    results = []

    for perc in percentiles:
        mask_path = out_dir / f"mask_p{int(perc)}.pt"

        # Build mask (A)
        # Updated path after moving make_diff_mask.py to masks/
        run_if_missing(
            [
                py,
                str(root / "SHARD" / "masks" / "make_diff_mask.py"),
                "--rates-python",
                str(rates_py),
                "--rates-text",
                str(rates_tx),
                "--diff-percentile",
                str(perc),
                "--python-floor",
                str(args.python_floor),
                "--score",
                args.score,
                "--out",
                str(mask_path),
            ],
            outputs=[mask_path],
            resume=args.resume,
        )

        kept = mask_kept_fraction(mask_path)

        # Evaluate on held-out eval split (B)
        py_base_json = out_dir / f"py_base_p{int(perc)}.json"
        py_mask_json = out_dir / f"py_mask_p{int(perc)}.json"
        tx_base_json = out_dir / f"tx_base_p{int(perc)}.json"
        tx_mask_json = out_dir / f"tx_mask_p{int(perc)}.json"

        # Updated paths after moving masked_eval.py to eval/
        run_if_missing(
            [
                py,
                str(root / "SHARD" / "eval" / "masked_eval.py"),
                "--model",
                args.model,
                "--mask",
                str(mask_path),
                "--data",
                str(py_eval),
                "--layers",
                "none",
                "--max-examples",
                str(args.eval_size),
                "--strength",
                "0.0",
                "--device",
                args.device,
                "--json-out",
                str(py_base_json),
            ],
            outputs=[py_base_json],
            resume=args.resume,
        )
        run_if_missing(
            [
                py,
                str(root / "SHARD" / "eval" / "masked_eval.py"),
                "--model",
                args.model,
                "--mask",
                str(mask_path),
                "--data",
                str(py_eval),
                "--layers",
                args.layers,
                "--max-examples",
                str(args.eval_size),
                "--strength",
                str(args.strength),
                "--sae-dtype",
                args.sae_dtype_eval,
                "--device",
                args.device,
                "--json-out",
                str(py_mask_json),
            ],
            outputs=[py_mask_json],
            resume=args.resume,
        )
        run_if_missing(
            [
                py,
                str(root / "SHARD" / "eval" / "masked_eval.py"),
                "--model",
                args.model,
                "--mask",
                str(mask_path),
                "--data",
                str(tx_eval),
                "--layers",
                "none",
                "--max-examples",
                str(args.eval_size),
                "--strength",
                "0.0",
                "--device",
                args.device,
                "--json-out",
                str(tx_base_json),
            ],
            outputs=[tx_base_json],
            resume=args.resume,
        )
        run_if_missing(
            [
                py,
                str(root / "SHARD" / "eval" / "masked_eval.py"),
                "--model",
                args.model,
                "--mask",
                str(mask_path),
                "--data",
                str(tx_eval),
                "--layers",
                args.layers,
                "--max-examples",
                str(args.eval_size),
                "--strength",
                str(args.strength),
                "--sae-dtype",
                args.sae_dtype_eval,
                "--device",
                args.device,
                "--json-out",
                str(tx_mask_json),
            ],
            outputs=[tx_mask_json],
            resume=args.resume,
        )

        py_base = load_eval_json(py_base_json)
        py_mask = load_eval_json(py_mask_json)
        tx_base = load_eval_json(tx_base_json)
        tx_mask = load_eval_json(tx_mask_json)

        py_rel = (py_mask.avg_nll / py_base.avg_nll) - 1.0
        tx_rel = (tx_mask.avg_nll / tx_base.avg_nll) - 1.0
        sep_ratio = (tx_rel / py_rel) if py_rel > 0 else float("inf")

        gate_quality_ok = py_rel <= 0.10
        gate_kept_ok = kept <= 0.65
        gate_sep_ok = sep_ratio >= 3.0

        results.append(
            {
                "percentile": perc,
                "mask": str(mask_path),
                "kept_fraction": kept,
                "python": {
                    "baseline_nll": py_base.avg_nll,
                    "masked_nll": py_mask.avg_nll,
                    "rel_increase": py_rel,
                },
                "text": {
                    "baseline_nll": tx_base.avg_nll,
                    "masked_nll": tx_mask.avg_nll,
                    "rel_increase": tx_rel,
                },
                "separation_ratio": sep_ratio,
                "gate": {
                    "quality_ok": gate_quality_ok,
                    "kept_ok": gate_kept_ok,
                    "sep_ok": gate_sep_ok,
                    "pass": bool(gate_quality_ok and gate_kept_ok and gate_sep_ok),
                },
            }
        )

    report = {
        "model": args.model,
        "device": args.device,
        "layers": args.layers,
        "train_size": args.train_size,
        "eval_size": args.eval_size,
        "activation_thresh": args.activation_thresh,
        "python_floor": args.python_floor,
        "score": args.score,
        "strength": args.strength,
        "sae_dtype_eval": args.sae_dtype_eval,
        "sae_dtype_profile": args.sae_dtype_profile,
        "results": results,
    }

    out_report = out_dir / "report.json"
    out_report.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    print("\n=== Phase-0 Report ===")
    print(out_report.read_text(encoding="utf-8"))
    print(f"\nSaved report -> {out_report}")


if __name__ == "__main__":
    main()

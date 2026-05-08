"""Sweep keep_fraction / python_floor to find optimal identification mask parameters.

WHEN TO USE:
    - After Phase0 (have rates_python.pt and rates_text.pt)
    - Want to find the best (keep_fraction, python_floor) combo
    - Need to balance: "keep enough features" vs "drop non-Python features"

HOW IT WORKS:
    1. Sweeps multiple keep_fraction values (e.g., 0.30 to 0.95)
    2. For each fraction, builds identified + random masks
    3. Runs NLL evaluation on Python corpus for each mask
    4. Prints table: fraction → NLL (baseline, identified, random)
    5. Writes summary.json with all results

WHY THIS EXISTS:
    - Need to find the "sweet spot": keep enough features for performance
    - Too few kept → bad NLL; too many kept → no effect
    - Sweeping automates the search for optimal parameters

TYPICAL USAGE:
    python SHARD/sweep_id_tuning.py --rates-python SHARD/out/rates_python.pt --rates-text SHARD/out/rates_text.pt --keep-fractions 0.30,0.50,0.70,0.90,0.95 --layers 1-23 --eval-examples 100

OUTPUT:
    - SHARD/out/id_sweep_k4/summary.json (all results)
    - Console table showing NLL for each configuration
"""
from __future__ import annotations

import argparse
import json
import math
import subprocess
import sys
import time
from pathlib import Path

# Updated paths after reorganization
# This script calls other scripts via subprocess, so we need to update those paths
# The actual imports are not needed here since it's a subprocess-based script


def run(cmd: list[str]) -> None:
    print("\n$ " + " ".join(cmd))
    subprocess.check_call(cmd)


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def normalize_masked_eval_json(blob: dict) -> dict:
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


def fmt_float(x: float) -> str:
    if math.isfinite(x):
        return f"{x:.4f}"
    return "inf"


def parse_csv_floats(value: str) -> list[float]:
    items = [v.strip() for v in value.split(",") if v.strip()]
    return [float(v) for v in items]


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="Qwen/Qwen3.5-2B")
    p.add_argument("--device", default="cpu")
    p.add_argument("--layers", default="1-23")

    p.add_argument(
        "--rates",
        type=Path,
        default=Path("SHARD/out/identification/rates_python.pt"),
        help="Path to precomputed python activation rates (output of profile_sae_rates.py).",
    )
    p.add_argument(
        "--baseline-mask",
        type=Path,
        default=Path("SHARD/out/identification/mask_identified.pt"),
        help=(
            "A valid mask .pt file to feed masked_eval for the baseline run. "
            "(masked_eval always loads a mask, even when --layers none.)"
        ),
    )
    p.add_argument("--eval-data", type=Path, default=Path("SHARD/data/python_eval.jsonl"))

    p.add_argument("--eval-examples", type=int, default=50)
    p.add_argument("--strength", type=float, default=1.0)
    p.add_argument("--sae-dtype", default="float32")

    p.add_argument(
        "--keep-fractions",
        type=str,
        default="0.30,0.35,0.40,0.45,0.50",
        help="Comma-separated keep fractions to sweep.",
    )
    p.add_argument(
        "--python-floors",
        type=str,
        default="1e-4",
        help="Comma-separated python_floor values to sweep.",
    )

    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out-dir", type=Path, default=Path("SHARD/out/id_sweep"))
    p.add_argument("--resume", action="store_true")

    args = p.parse_args()

    root = Path(__file__).resolve().parents[1]
    py = sys.executable

    rates_path = root / args.rates
    if not rates_path.exists():
        raise SystemExit(f"rates file not found: {rates_path} (run run_identification.py once to profile rates)")

    baseline_mask = root / args.baseline_mask

    eval_data = root / args.eval_data
    out_dir = root / args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    # Ensure we have *some* valid mask file to satisfy masked_eval's required load.
    if not baseline_mask.exists():
        baseline_mask = out_dir / "baseline_mask.pt"
        if not baseline_mask.exists() or not args.resume:
            # Updated path after moving make_id_mask.py to masks/
            run(
                [
                    py,
                    str(root / "SHARD" / "masks" / "make_id_mask.py"),
                    "--rates-python",
                    str(rates_path),
                    "--keep-fraction",
                    "1.0",
                    "--python-floor",
                    "0.0",
                    "--out",
                    str(baseline_mask),
                ]
            )

    keep_fractions = parse_csv_floats(args.keep_fractions)
    python_floors = parse_csv_floats(args.python_floors)

    # Baseline NLL (computed once)
    baseline_json = out_dir / "baseline.json"
    if not (args.resume and baseline_json.exists()):
        # Updated path after moving masked_eval.py to eval/
        run(
            [
                py,
                str(root / "SHARD" / "eval" / "masked_eval.py"),
                "--model",
                args.model,
                "--mask",
                str(baseline_mask),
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
                str(baseline_json),
            ]
        )

    baseline = normalize_masked_eval_json(read_json(baseline_json))
    base_nll = float(baseline["avg_nll"])

    results: list[dict] = []

    print("\n=== Sweep (python NLL) ===")
    print(f"Model: {args.model} | device={args.device} | layers={args.layers}")
    print(f"Eval: {args.eval_data} ({args.eval_examples} examples)")
    print(f"Baseline avg_nll={fmt_float(base_nll)} (nonfinite_rate={baseline['nonfinite_rate']:.2%})")

    header = (
        "keep  floor     id_nll  id_nonfin   rand_nll  rand_nonfin  id_rel  rand_rel  seconds"
    )
    print(header)
    print("-" * len(header))

    for keep in keep_fractions:
        for floor in python_floors:
            tag = f"k{keep:.3f}_f{floor:.1e}".replace("+", "")
            cfg_dir = out_dir / tag
            cfg_dir.mkdir(parents=True, exist_ok=True)

            id_mask = cfg_dir / "mask_identified.pt"
            rand_mask = cfg_dir / "mask_random.pt"
            id_json = cfg_dir / "py_identified.json"
            rand_json = cfg_dir / "py_random.json"

            if not (args.resume and id_mask.exists()):
                # Updated paths after moving files to masks/ and eval/
                run(
                    [
                        py,
                        str(root / "SHARD" / "masks" / "make_id_mask.py"),
                        "--rates-python",
                        str(rates_path),
                        "--keep-fraction",
                        str(keep),
                        "--python-floor",
                        str(floor),
                        "--out",
                        str(id_mask),
                    ]
                )

            if not (args.resume and rand_mask.exists()):
                run(
                    [
                        py,
                        str(root / "SHARD" / "masks" / "make_random_mask.py"),
                        "--template-mask",
                        str(id_mask),
                        "--seed",
                        str(args.seed),
                        "--out",
                        str(rand_mask),
                    ]
                )

            start = time.perf_counter()

            if not (args.resume and id_json.exists()):
                run(
                    [
                        py,
                        str(root / "SHARD" / "eval" / "masked_eval.py"),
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
                        args.sae_dtype,
                        "--device",
                        args.device,
                        "--json-out",
                        str(id_json),
                    ]
                )

            if not (args.resume and rand_json.exists()):
                run(
                    [
                        py,
                        str(root / "SHARD" / "eval" / "masked_eval.py"),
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
                        args.sae_dtype,
                        "--device",
                        args.device,
                        "--json-out",
                        str(rand_json),
                    ]
                )

            seconds = time.perf_counter() - start

            id_blob = normalize_masked_eval_json(read_json(id_json))
            rand_blob = normalize_masked_eval_json(read_json(rand_json))

            id_nll = float(id_blob["avg_nll"])
            rand_nll = float(rand_blob["avg_nll"])

            id_rel = (id_nll / base_nll) - 1.0 if math.isfinite(id_nll) and base_nll > 0 else float("inf")
            rand_rel = (rand_nll / base_nll) - 1.0 if math.isfinite(rand_nll) and base_nll > 0 else float("inf")

            row = {
                "keep_fraction": keep,
                "python_floor": floor,
                "baseline": baseline,
                "identified": id_blob,
                "random": rand_blob,
                "identified_rel_increase": id_rel,
                "random_rel_increase": rand_rel,
                "seconds": seconds,
                "tag": tag,
                "paths": {
                    "dir": str(cfg_dir),
                    "mask_identified": str(id_mask),
                    "mask_random": str(rand_mask),
                    "identified_json": str(id_json),
                    "random_json": str(rand_json),
                },
            }
            results.append(row)

            print(
                f"{keep:0.2f}  {floor:0.1e}  {fmt_float(id_nll):>7}  {id_blob['nonfinite_rate']*100:>8.1f}%"
                f"  {fmt_float(rand_nll):>8}  {rand_blob['nonfinite_rate']*100:>9.1f}%"
                f"  {id_rel*100:>6.1f}%  {rand_rel*100:>7.1f}%  {seconds:>7.1f}s"
            )

    summary = {
        "model": args.model,
        "device": args.device,
        "layers": args.layers,
        "eval_data": str(args.eval_data),
        "eval_examples": int(args.eval_examples),
        "strength": float(args.strength),
        "sae_dtype": args.sae_dtype,
        "rates": str(args.rates),
        "baseline": baseline,
        "grid": {
            "keep_fractions": keep_fractions,
            "python_floors": python_floors,
            "seed": int(args.seed),
        },
        "results": results,
    }

    summary_path = out_dir / "summary.json"
    summary_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"\nSaved summary -> {summary_path}")


if __name__ == "__main__":
    main()

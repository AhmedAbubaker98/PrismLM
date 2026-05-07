"""Phase-0 proof-of-concept runner (CPU-only by default).

This runs a small end-to-end pipeline on Qwen/Qwen3.5-2B:
1) Build two small corpora (python vs text)
2) Profile SAE activation rates per feature per layer for each domain
3) Build differential masks from |rate_py - rate_text|
4) Evaluate masked vs unmasked average NLL on each corpus

This is NOT the full SliceML runtime; it is a validation harness.
"""

import argparse
import subprocess
import sys
from pathlib import Path


def run(cmd: list[str]):
    print("\n$ " + " ".join(cmd))
    subprocess.check_call(cmd)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="Qwen/Qwen3.5-2B")
    p.add_argument("--layers", default="0-23")
    p.add_argument("--n", type=int, default=50, help="examples per domain")
    p.add_argument("--max-length", type=int, default=256)
    p.add_argument("--activation-thresh", type=float, default=0.01)
    p.add_argument("--diff-percentile", type=float, default=40.0)
    p.add_argument("--strength", type=float, default=1.0)
    p.add_argument("--device", default="cpu")
    args = p.parse_args()

    root = Path(__file__).resolve().parents[1]
    py = sys.executable

    run(
        [
            py,
            str(root / "SHARD" / "corpus_builder.py"),
            "--model",
            args.model,
            "--n-python",
            str(args.n),
            "--n-text",
            str(args.n),
            "--max-length",
            str(args.max_length),
        ]
    )

    run(
        [
            py,
            str(root / "SHARD" / "profile_sae_rates.py"),
            "--model",
            args.model,
            "--domain",
            "python",
            "--layers",
            args.layers,
            "--max-examples",
            str(args.n),
            "--activation-thresh",
            str(args.activation_thresh),
            "--device",
            args.device,
        ]
    )
    run(
        [
            py,
            str(root / "SHARD" / "profile_sae_rates.py"),
            "--model",
            args.model,
            "--domain",
            "text",
            "--layers",
            args.layers,
            "--max-examples",
            str(args.n),
            "--activation-thresh",
            str(args.activation_thresh),
            "--device",
            args.device,
        ]
    )

    run(
        [
            py,
            str(root / "SHARD" / "make_diff_mask.py"),
            "--diff-percentile",
            str(args.diff_percentile),
        ]
    )

    print("\n--- Baseline (unmasked) NLL on python corpus ---")
    run(
        [
            py,
            str(root / "SHARD" / "masked_eval.py"),
            "--model",
            args.model,
            "--mask",
            str(root / "SHARD" / "out" / "mask.pt"),
            "--data",
            str(root / "SHARD" / "data" / "python.jsonl"),
            "--layers",
            "none",  # no hooks
            "--max-examples",
            str(args.n),
            "--strength",
            "0.0",
            "--device",
            args.device,
        ]
    )

    print("\n--- Masked NLL on python corpus ---")
    run(
        [
            py,
            str(root / "SHARD" / "masked_eval.py"),
            "--model",
            args.model,
            "--mask",
            str(root / "SHARD" / "out" / "mask.pt"),
            "--data",
            str(root / "SHARD" / "data" / "python.jsonl"),
            "--layers",
            args.layers,
            "--max-examples",
            str(args.n),
            "--strength",
            str(args.strength),
            "--device",
            args.device,
        ]
    )

    print("\n--- Baseline (unmasked) NLL on text corpus ---")
    run(
        [
            py,
            str(root / "SHARD" / "masked_eval.py"),
            "--model",
            args.model,
            "--mask",
            str(root / "SHARD" / "out" / "mask.pt"),
            "--data",
            str(root / "SHARD" / "data" / "text.jsonl"),
            "--layers",
            "none",
            "--max-examples",
            str(args.n),
            "--strength",
            "0.0",
            "--device",
            args.device,
        ]
    )

    print("\n--- Masked NLL on text corpus ---")
    run(
        [
            py,
            str(root / "SHARD" / "masked_eval.py"),
            "--model",
            args.model,
            "--mask",
            str(root / "SHARD" / "out" / "mask.pt"),
            "--data",
            str(root / "SHARD" / "data" / "text.jsonl"),
            "--layers",
            args.layers,
            "--max-examples",
            str(args.n),
            "--strength",
            str(args.strength),
            "--device",
            args.device,
        ]
    )


if __name__ == "__main__":
    main()

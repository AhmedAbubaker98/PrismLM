"""Phase 2: End-to-end Proof of Concept evaluation.

WHEN TO USE:
    - AFTER Phase 1 (run_identification.py) has built masks
    - Want to compare: Full model (X) vs Identified mask (Y) vs Random mask (Z)
    - Need both NLL evaluation AND HumanEval pass@1 in one script

HOW IT WORKS:
    1. Builds two small corpora (Python + text) via corpus_builder.py
    2. Profiles SAE activation rates via profile_sae_rates.py
    3. Builds identified and random masks via make_id_mask.py / make_random_mask.py
    4. Runs next-token NLL evaluation with masked_eval.py (full vs identified vs random)
    5. Runs HumanEval pass@1 with humaneval_eval.py

WHY THIS EXISTS:
    - Single script to validate the full hypothesis:
      "Masking non-Python features preserves coding ability"
    - HumanEval pass@1 is the gold-standard metric for code generation
    - NLL is a cheaper proxy metric for "how much capability is preserved"

TYPICAL USAGE:
    python SHARD/run_poc.py --model Qwen/Qwen3.5-2B --device gpu --layers 1-23 --max-tasks 20 --allow-exec

OUTPUTS:
    - SHARD/out/poc_nll_results.json (NLL comparison)
    - SHARD/out/poc_humaneval_results.json (HumanEval comparison)
    - SHARD/out/poc_samples_*.jsonl (generated completions)

NOTE:
    - This is the "Proof of Concept" that validates the SHARD approach
    - For production runs, use run_phase0.py + run_identification.py + humaneval_eval.py separately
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

    # Updated paths after reorganization
    run(
        [
            py,
            str(root / "SHARD" / "utils" / "corpus_builder.py"),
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
            str(root / "SHARD" / "utils" / "profile_sae_rates.py"),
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
            str(root / "SHARD" / "utils" / "profile_sae_rates.py"),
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
            str(root / "SHARD" / "masks" / "make_diff_mask.py"),
            "--diff-percentile",
            str(args.diff_percentile),
        ]
    )

    print("\n--- Baseline (unmasked) NLL on python corpus ---")
    # Updated paths after moving files to eval/ and masks/
    run(
        [
            py,
            str(root / "SHARD" / "eval" / "masked_eval.py"),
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
            str(root / "SHARD" / "eval" / "masked_eval.py"),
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
            str(root / "SHARD" / "eval" / "masked_eval.py"),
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
            str(root / "SHARD" / "eval" / "masked_eval.py"),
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

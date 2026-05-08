"""Build DIFFERENTIAL mask from Python vs Text SAE activation rates.

WHEN TO USE:
    - Alternative to identified mask (uses both Python AND text rates)
    - Want features that are SPECIFICALLY Python (high Python, low text)
    - Standalone script (not called by pipeline scripts)

HOW IT WORKS:
    1. Loads Python and Text activation rates
    2. Computes score per feature: rate_python - rate_text (or other modes)
    3. Keeps features where score > percentile threshold
    4. Modes: "diff" (default), "diff*python", "ratio", "python"

WHY THIS EXISTS:
    - Alternative to identified-only mask
    - Directly optimizes for "features that fire for Python but not text"
    - Less conservative than identified mask (may keep fewer features)

TYPICAL USAGE:
    python SHARD/make_diff_mask.py --rates-python SHARD/out/rates_python.pt --rates-text SHARD/out/rates_text.pt --diff-percentile 40 --out SHARD/out/mask_diff.pt

OUTPUT:
    - mask_diff.pt: dict[int, Tensor] where True = keep (high Python, low text)
    - Prints per-layer statistics
"""
import argparse
from pathlib import Path

import torch


def percentile_threshold(x: torch.Tensor, *, percentile: float) -> float:
    # percentile in [0, 100]
    q = float(percentile) / 100.0
    return float(torch.quantile(x, q).item())


def compute_score(
    *,
    rate_python: torch.Tensor,
    rate_other: torch.Tensor,
    mode: str,
    eps: float,
) -> torch.Tensor:
    mode = mode.strip().lower()

    diff = (rate_python - rate_other).abs()

    if mode == "diff":
        return diff

    if mode in {"diff_times_python", "diff*python", "diff_python"}:
        return diff * rate_python

    if mode in {"ratio", "python_over_other"}:
        return rate_python / (rate_other + eps)

    if mode in {"python", "python_rate", "py"}:
        # Prioritize python-importance directly (keeps shared/general features too).
        return rate_python

    raise ValueError(f"Unknown score mode: {mode!r}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--rates-python", type=Path, default=Path("SHARD/out/rates_python.pt"))
    p.add_argument("--rates-text", type=Path, default=Path("SHARD/out/rates_text.pt"))
    p.add_argument(
        "--diff-percentile",
        type=float,
        default=40.0,
        help=(
            "Threshold at this percentile of the chosen score among eligible features. "
            "40 => keep top 60%."
        ),
    )
    p.add_argument(
        "--python-floor",
        type=float,
        default=1e-3,
        help="Hard floor on python activation rate. Features below this are always dropped.",
    )
    p.add_argument(
        "--score",
        choices=["diff", "diff_times_python", "ratio", "python_rate"],
        default="diff_times_python",
        help="How to rank features after applying python-floor.",
    )
    p.add_argument("--eps", type=float, default=1e-6, help="Stability epsilon for ratio score")
    p.add_argument("--out", type=Path, default=Path("SHARD/out/mask.pt"))
    args = p.parse_args()

    py = torch.load(args.rates_python, map_location="cpu")
    tx = torch.load(args.rates_text, map_location="cpu")

    py_rates: dict[int, torch.Tensor] = py["rates"]
    tx_rates: dict[int, torch.Tensor] = tx["rates"]

    layers = sorted(set(py_rates.keys()) & set(tx_rates.keys()))
    if not layers:
        raise SystemExit("No overlapping layers between python/text rate files")

    mask_by_layer: dict[int, torch.Tensor] = {}
    stats = {}

    for layer in layers:
        r_py = py_rates[layer].to(torch.float32)
        r_tx = tx_rates[layer].to(torch.float32)

        eligible = r_py >= float(args.python_floor)
        score = compute_score(rate_python=r_py, rate_other=r_tx, mode=args.score, eps=float(args.eps))
        score = score.to(torch.float32)

        # Threshold only among eligible features (otherwise rare-but-spiky noise dominates).
        if int(eligible.sum().item()) == 0:
            thr = float("inf")
            mask = torch.zeros_like(eligible)
        else:
            thr = percentile_threshold(score[eligible], percentile=args.diff_percentile)
            mask = eligible & (score >= thr)
        mask_by_layer[layer] = mask
        stats[layer] = {
            "threshold": thr,
            "python_floor": float(args.python_floor),
            "kept_fraction": float(mask.float().mean().item()),
            "eligible_fraction": float(eligible.float().mean().item()),
        }

    args.out.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model": py.get("model"),
            "layers": layers,
            "diff_percentile": args.diff_percentile,
            "python_floor": float(args.python_floor),
            "score": args.score,
            "mask": {k: v.to(torch.bool) for k, v in mask_by_layer.items()},
            "stats": stats,
        },
        args.out,
    )

    kept = [stats[l]["kept_fraction"] for l in layers]
    print(f"Saved mask -> {args.out}")
    print(f"Avg kept fraction across {len(layers)} layers: {sum(kept)/len(kept):.3f}")


if __name__ == "__main__":
    main()

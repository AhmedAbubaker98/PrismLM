import argparse
from pathlib import Path

import torch


def percentile_threshold(x: torch.Tensor, *, percentile: float) -> float:
    # percentile in [0, 100]
    q = float(percentile) / 100.0
    return float(torch.quantile(x, q).item())


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--rates-python", type=Path, required=True)
    p.add_argument(
        "--keep-fraction",
        type=float,
        default=0.30,
        help="Fraction of eligible python features to keep PER LAYER (e.g. 0.30 keeps top 30%).",
    )
    p.add_argument(
        "--python-floor",
        type=float,
        default=1e-4,
        help="Hard floor on python activation rate. Features below this are always dropped.",
    )
    p.add_argument(
        "--out",
        type=Path,
        default=Path("SHARD/out/id_mask.pt"),
    )
    args = p.parse_args()

    if not (0.0 < args.keep_fraction <= 1.0):
        raise SystemExit("--keep-fraction must be in (0, 1]")

    blob = torch.load(args.rates_python, map_location="cpu")
    py_rates: dict[int, torch.Tensor] = blob["rates"]

    layers = sorted(int(k) for k in py_rates.keys())
    if not layers:
        raise SystemExit("No layers found in rates file")

    mask_by_layer: dict[int, torch.Tensor] = {}
    stats: dict[int, dict] = {}

    # Keep top-k fraction => threshold at (1 - keep_fraction) percentile.
    drop_percentile = 100.0 * (1.0 - float(args.keep_fraction))

    kept_fracs = []
    elig_fracs = []

    for layer in layers:
        r_py = py_rates[layer].to(torch.float32)
        eligible = r_py >= float(args.python_floor)

        if int(eligible.sum().item()) == 0:
            thr = float("inf")
            mask = torch.zeros_like(eligible)
        else:
            thr = percentile_threshold(r_py[eligible], percentile=drop_percentile)
            mask = eligible & (r_py >= thr)

        mask_by_layer[layer] = mask.to(torch.bool)
        kept = float(mask.float().mean().item())
        elig = float(eligible.float().mean().item())
        kept_fracs.append(kept)
        elig_fracs.append(elig)
        stats[layer] = {
            "python_floor": float(args.python_floor),
            "keep_fraction": float(args.keep_fraction),
            "threshold": float(thr),
            "kept_fraction": kept,
            "eligible_fraction": elig,
        }

    args.out.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model": blob.get("model"),
            "layers": layers,
            "python_floor": float(args.python_floor),
            "keep_fraction": float(args.keep_fraction),
            "mask": {k: v for k, v in mask_by_layer.items()},
            "stats": stats,
        },
        args.out,
    )

    print(f"Saved ID mask -> {args.out}")
    print(f"Avg eligible fraction: {sum(elig_fracs)/len(elig_fracs):.3f}")
    print(f"Avg kept fraction:     {sum(kept_fracs)/len(kept_fracs):.3f}")


if __name__ == "__main__":
    main()

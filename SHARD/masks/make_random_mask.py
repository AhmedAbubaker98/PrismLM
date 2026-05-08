"""Build RANDOM mask matching per-layer kept counts of a template mask.

WHEN TO USE:
    - Phase1: as a CONTROL for the identified mask
    - After building identified mask (make_id_mask.py)
    - Called by run_identification.py

HOW IT WORKS:
    1. Loads a template mask (usually the identified mask)
    2. For each layer, counts how many features are kept (True) in template
    3. Creates new mask with SAME COUNT per layer, but randomly chosen features
    4. Uses torch.randperm for reproducible randomness (--seed)

WHY THIS EXISTS:
    - Control condition: "Is it the specific features, or just fewer features?"
    - Random mask keeps same number per layer as identified mask
    - If identified mask outperforms random, it's not just a "less is more" effect

TYPICAL USAGE:
    python SHARD/make_random_mask.py --template-mask SHARD/out/id_sweep_k4/k0.950_f1.0e-04/mask_identified.pt --seed 42 --out SHARD/out/id_sweep_k4/k0.950_f1.0e-04/mask_random.pt

OUTPUT:
    - mask_random.pt: dict[int, Tensor] with same per-layer kept counts as template
    - Prints per-layer statistics (kept count, fraction)
"""
import argparse
from pathlib import Path

import torch


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument(
        "--template-mask",
        type=Path,
        required=True,
        help="Mask file to match per-layer kept counts.",
    )
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", type=Path, default=Path("SHARD/out/random_mask.pt"))
    args = p.parse_args()

    tpl = torch.load(args.template_mask, map_location="cpu")
    tpl_masks: dict[int, torch.Tensor] = {int(k): v.to(torch.bool) for k, v in tpl["mask"].items()}
    if not tpl_masks:
        raise SystemExit("Template mask contains no layers")

    g = torch.Generator(device="cpu")
    g.manual_seed(int(args.seed))

    out_masks: dict[int, torch.Tensor] = {}
    stats: dict[int, dict] = {}

    for layer, m in tpl_masks.items():
        m = m.flatten().to(torch.bool)
        n = int(m.numel())
        k = int(m.sum().item())

        if k <= 0:
            out = torch.zeros_like(m)
        elif k >= n:
            out = torch.ones_like(m)
        else:
            perm = torch.randperm(n, generator=g)
            keep_idx = perm[:k]
            out = torch.zeros(n, dtype=torch.bool)
            out[keep_idx] = True

        out_masks[int(layer)] = out
        stats[int(layer)] = {
            "n_features": n,
            "kept": k,
            "kept_fraction": float(k) / float(n),
        }

    args.out.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model": tpl.get("model"),
            "layers": sorted(out_masks.keys()),
            "seed": int(args.seed),
            "template_mask": str(args.template_mask),
            "mask": {k: v for k, v in out_masks.items()},
            "stats": stats,
        },
        args.out,
    )

    kept = [stats[l]["kept_fraction"] for l in sorted(stats.keys())]
    print(f"Saved random mask -> {args.out}")
    print(f"Avg kept fraction across {len(kept)} layers: {sum(kept)/len(kept):.3f}")


if __name__ == "__main__":
    main()

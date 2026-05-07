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

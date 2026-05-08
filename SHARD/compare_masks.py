"""Compare two mask files and compute overlap/Jaccard similarity.

WHEN TO USE:
    - Standalone utility: compare masks from different profiling runs
    - Check mask stability: 20-sample vs 500-sample profiling
    - Validate that masks are consistent across different runs

HOW IT WORKS:
    1. Loads two mask files (dict[int, Tensor] format)
    2. For each layer, computes:
       - Overlap count: features kept in BOTH masks
       - Jaccard similarity: overlap / union
       - Kept counts for each mask
    3. Prints per-layer statistics and overall summary
    4. Prints conclusion: STABLE (overlap > 85%) or UNSTABLE

WHY THIS EXISTS:
    - Need to verify that profiling with fewer examples gives similar masks
    - If masks are unstable, need more profiling examples
    - Jaccard similarity is a standard set-similarity metric

TYPICAL USAGE:
    python SHARD/compare_masks.py
    (Edit the file to point to your two mask files, then run)

OUTPUT:
    - Console output with per-layer and summary statistics
    - Conclusion: STABLE or UNSTABLE
"""
import torch
from pathlib import Path

# EDIT THESE PATHS to point to your mask files
MASK_20 = Path("SHARD/out/mask_py50.pt")
MASK_500 = Path("SHARD/out/mask_500.pt")

mask_20 = torch.load(str(MASK_20), map_location="cpu")
mask_500 = torch.load("SHARD/out/mask_500.pt", map_location="cpu")

print("=== Mask Stability Analysis ===")
print(f"20-sample mask layers: {sorted(mask_20['mask'].keys())}")
print(f"500-sample mask layers: {sorted(mask_500['mask'].keys())}")

layers = sorted(set(mask_20['mask'].keys()) & set(mask_500['mask'].keys()))

total_overlap = 0
total_20 = 0
total_500 = 0
total_features = 0

for layer in layers:
    m20 = mask_20['mask'][layer]
    m500 = mask_500['mask'][layer]
    
    overlap = (m20 & m500).sum().item()
    kept_20 = m20.sum().item()
    kept_500 = m500.sum().item()
    total_f = m20.shape[0]
    
    # Jaccard similarity
    union = (m20 | m500).sum().item()
    jaccard = overlap / max(1, union)
    
    total_overlap += overlap
    total_20 += kept_20
    total_500 += kept_500
    total_features += total_f
    
    print(f"\nLayer {layer}:")
    print(f"  20-sample:  {kept_20:5.0f} kept ({kept_20/total_f*100:5.1f}%)")
    print(f"  500-sample: {kept_500:5.0f} kept ({kept_500/total_f*100:5.1f}%)")
    print(f"  Overlap:    {overlap:5.0f} ({overlap/max(1,kept_500)*100:5.1f}% of 500-sample)")
    print(f"  Jaccard:    {jaccard:.4f}")

print(f"\n=== Summary ===")
print(f"Total features: {total_features}")
print(f"Avg kept (20-sample):  {total_20/len(layers):.0f} per layer ({total_20/total_features*100:.1f}%)")
print(f"Avg kept (500-sample): {total_500/len(layers):.0f} per layer ({total_500/total_features*100:.1f}%)")
print(f"Overall overlap: {total_overlap} ({total_overlap/max(1,total_500)*100:.1f}% of 500-sample)")
print(f"\nConclusion: Masks are {'STABLE' if total_overlap/max(1,total_500) > 0.85 else 'UNSTABLE'} (overlap > 85% for stability)")

"""Next-token NLL evaluation with SAE-based feature masking.

WHEN TO USE:
    - Phase 2 evaluation: measure "how much language modeling capability is preserved"
    - Compare NLL between: full model vs identified mask vs random mask
    - Called by run_phase0.py, run_identification.py, run_poc.py

HOW IT WORKS:
    1. Loads model + specified SAE layers
    2. Installs suppression hooks on transformer layers:
       - Encodes hidden states → SAE features
       - Drops (masks out) features not in keep_mask
       - Decodes back to residual stream and subtracts from original
    3. Runs forward pass on evaluation corpus, computes average NLL
    4. Tracks non-finite outputs (NaN/Inf) as a failure metric

WHY THIS EXISTS:
    - NLL is a proxy for "model quality": lower = better
    - If identified mask preserves Python ability, NLL on Python corpus should stay low
    - Random mask should show higher NLL (worse) if our identification is correct

TYPICAL USAGE:
    python SHARD/masked_eval.py --model Qwen/Qwen3.5-2B --layers 1-23 --mask SHARD/out/id_sweep_k4/k0.950_f1.0e-04/mask_identified.pt --strength 1.0 --eval-data SHARD/data/python_eval.jsonl --device gpu

OUTPUT:
    JSON with: examples, avg_nll, finite_examples, nonfinite_examples, nonfinite_rate
"""
import argparse
import json
import math
from pathlib import Path

import sys
import torch
from pathlib import Path
from transformers import AutoTokenizer, AutoModelForCausalLM
from tqdm import tqdm

# Allow importing from utils/ (sibling directory)
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "utils"))

# Updated import after moving sae_utils.py to utils/
from sae_utils import load_sae, encode_features


def read_jsonl(path: Path):
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            yield json.loads(line)


def parse_layers(spec: str, *, n_layers: int) -> list[int]:
    spec = spec.strip().lower()
    if spec in {"", "none", "off"}:
        return []
    if spec in {"all", "*"}:
        return list(range(n_layers))
    layers: set[int] = set()
    for part in spec.split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            lo_s, hi_s = part.split("-", 1)
            lo, hi = int(lo_s), int(hi_s)
            for i in range(lo, hi + 1):
                layers.add(i)
        else:
            layers.add(int(part))
    return sorted(i for i in layers if 0 <= i < n_layers)


def build_suppression_hook(*, sae, keep_mask: torch.Tensor, strength: float):
    # Exact hard gating, optimized:
    # We only need to encode/decode the *dropped* features, because kept features
    # are never subtracted from the residual stream.
    drop_mask = (~keep_mask.to(dtype=torch.bool)).flatten()
    drop_idx = drop_mask.nonzero(as_tuple=True)[0]

    compute_dtype = sae.w_enc.dtype
    if int(drop_idx.numel()) == 0:
        def _noop(module, input, output):
            return output

        return _noop

    # Reduce SAE weights to dropped features only.
    w_enc_drop = sae.w_enc.index_select(0, drop_idx).contiguous()  # (F_drop, D)
    b_enc_drop = sae.b_enc.index_select(0, drop_idx).contiguous()  # (F_drop,)
    w_dec_drop = sae.w_dec.index_select(1, drop_idx).contiguous()  # (D, F_drop)

    def _hook(module, input, output):
        hidden = output[0] if isinstance(output, tuple) else output
        # hidden: (batch, seq, d_model)
        orig_dtype = hidden.dtype
        x = hidden.to(dtype=compute_dtype)
        # Encode only dropped features.
        pre = x @ w_enc_drop.T + b_enc_drop
        f_drop = torch.relu(pre)  # (b, s, F_drop)
        # Decode without bias (b_dec is a constant offset, not feature-specific)
        delta = f_drop @ w_dec_drop.T  # (b, s, d_model)
        # IMPORTANT: return the same dtype as the model's activations (often bf16)
        delta = delta.to(dtype=orig_dtype)
        return (hidden - strength * delta).to(dtype=orig_dtype)

    return _hook


@torch.no_grad()
def avg_nll(*, model, input_ids: torch.Tensor) -> float:
    # next-token loss, averaged over tokens
    out = model(input_ids=input_ids, use_cache=False, return_dict=True)
    logits = out.logits[:, :-1, :]
    labels = input_ids[:, 1:]
    loss = torch.nn.functional.cross_entropy(
        logits.reshape(-1, logits.shape[-1]),
        labels.reshape(-1),
        reduction="mean",
    )
    val = float(loss.item())
    if not math.isfinite(val):
        return float("inf")
    return val


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="Qwen/Qwen3.5-2B")
    p.add_argument("--sae-dir", type=Path, default=Path("SAEs"))
    p.add_argument("--mask", type=Path, default=Path("SHARD/out/mask.pt"))
    p.add_argument("--data", type=Path, default=Path("SHARD/data/python.jsonl"))
    p.add_argument("--layers", default="0-23", help="Layer spec, or 'none' for baseline (no hooks)")
    p.add_argument("--max-examples", type=int, default=50)
    p.add_argument("--strength", type=float, default=1.0)
    p.add_argument(
        "--sae-dtype",
        default="float32",
        help="SAE weight dtype for masking hooks (float32/float16/bfloat16).",
    )
    p.add_argument(
        "--json-out",
        type=Path,
        default=None,
        help="Optional path to write {'examples':N,'avg_nll':X} as JSON.",
    )
    p.add_argument("--device", default="auto", help="cpu | cuda | dml | dml:1 | auto")
    args = p.parse_args()

    def parse_dtype(name: str) -> torch.dtype:
        key = name.strip().lower()
        if key in {"fp32", "float32", "f32"}:
            return torch.float32
        if key in {"fp16", "float16", "f16"}:
            return torch.float16
        if key in {"bf16", "bfloat16"}:
            return torch.bfloat16
        raise ValueError(f"Unsupported dtype: {name!r} (use float32/float16/bfloat16)")

    # Allow importing from utils/ (sibling directory)
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "utils"))

    from device_utils import resolve_device
    from directml_patch import apply_directml_patches
    device = resolve_device(args.device)
    
    # Apply DirectML patches for Qwen3.5 compatibility
    if device.type == "privateuseone":
        apply_directml_patches()

    mask# directml_patch is in utils/ (accessed via sys.path)
        _blob = torch.load(args.mask, map_location="cpu")
    mask_by_layer: dict[int, torch.Tensor] = {int(k): v for k, v in mask_blob["mask"].items()}

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    if device.type == "privateuseone":
        from directml_patch import load_model_for_directml
        model = load_model_for_directml(args.model, device, dtype=torch.float32)
    else:
        model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.float32)
        model.to(device)
    model.eval()

    n_layers = len(model.model.layers)
    layers = parse_layers(args.layers, n_layers=n_layers)
    if layers:
        layers = [l for l in layers if l in mask_by_layer]
        if not layers:
            raise SystemExit("No layers selected that exist in mask file")

    # Prepare SAEs + hooks
    hooks = []
    if layers and args.strength != 0.0:
        sae_dtype = parse_dtype(args.sae_dtype)
        if device.type == "cpu" and sae_dtype in {torch.float16, torch.bfloat16}:
            print(
                "WARNING: --sae-dtype is float16/bfloat16 on CPU. "
                "This is often *much* slower than float32 for large matmuls and can appear stuck. "
                "Consider --sae-dtype float32."
            )
        for layer in layers:
            sae = load_sae(args.sae_dir / f"layer{layer}.sae.pt", device=device, dtype=sae_dtype)
            keep = mask_by_layer[layer].to(device=device)
            h = model.model.layers[layer].register_forward_hook(
                build_suppression_hook(sae=sae, keep_mask=keep, strength=args.strength)
            )
            hooks.append(h)

    examples = list(read_jsonl(args.data))[: args.max_examples]
    losses: list[float] = []
    nonfinite = 0
    for ex in tqdm(examples, desc="eval"):
        input_ids = torch.tensor(ex["input_ids"], dtype=torch.long, device=device).unsqueeze(0)
        loss = avg_nll(model=model, input_ids=input_ids)
        if not math.isfinite(loss):
            nonfinite += 1
            continue
        losses.append(loss)

    for h in hooks:
        h.remove()

    if len(losses) == 0:
        mean_loss = float("inf")
    else:
        mean_loss = sum(losses) / float(len(losses))
    print(f"Examples: {len(examples)}")
    print(f"Avg NLL:  {mean_loss:.4f} (finite-only)")
    if nonfinite:
        print(f"Non-finite examples: {nonfinite} ({nonfinite / max(1, len(examples)):.1%})")

    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(
            json.dumps(
                {
                    "examples": len(examples),
                    "avg_nll": mean_loss,
                    "finite_examples": len(losses),
                    "nonfinite_examples": nonfinite,
                    "nonfinite_rate": nonfinite / max(1, len(examples)),
                },
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )


if __name__ == "__main__":
    main()

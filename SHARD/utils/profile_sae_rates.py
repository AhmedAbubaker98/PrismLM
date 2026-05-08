"""Profile SAE feature activation rates for a given domain (Python or text).

WHEN TO USE:
    - Phase0: compute which SAE features activate for a given corpus
    - Called by run_phase0.py for both Python and text domains
    - Produces rates_python.pt / rates_text.pt

HOW IT WORKS:
    1. Loads model + SAE encoder for each specified layer
    2. For each example in corpus:
       - Runs forward pass, hooks into transformer layer
       - Encodes hidden states → SAE features
       - Computes binary activation: feature > activation_thresh
    3. Averages across all examples → activation rate per feature per layer
    4. Saves: {"rates": dict[int, Tensor], "domain": str, "n_examples": int}

WHY THIS EXISTS:
    - Need activation rates to identify "Python-relevant" features
    - Layer-by-layer profiling avoids OOM (loads one SAE at a time)
    - Rates are the foundation for building identified masks

TYPICAL USAGE:
    python SHARD/profile_sae_rates.py --model Qwen/Qwen3.5-2B --domain python --layers 1-23 --max-examples 400 --activation-thresh 0.01 --device gpu

OUTPUT:
    - SHARD/out/rates_python.pt or SHARD/out/rates_text.pt
    - Contains: rates per layer (Tensor of shape [n_features])
"""
import argparse
import json
from pathlib import Path

from dataclasses import dataclass

import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from tqdm import tqdm

# sae_utils is in the same directory (utils/)
from sae_utils import encode_features


@dataclass(frozen=True)
class SAEEncoder:
    w_enc: torch.Tensor  # (n_features, d_model)
    b_enc: torch.Tensor  # (n_features,)


def parse_dtype(name: str) -> torch.dtype:
    key = name.strip().lower()
    if key in {"fp32", "float32", "f32"}:
        return torch.float32
    if key in {"fp16", "float16", "f16"}:
        return torch.float16
    if key in {"bf16", "bfloat16"}:
        return torch.bfloat16
    raise ValueError(f"Unsupported dtype: {name!r} (use float32/float16/bfloat16)")


def load_sae_encoder(path: Path, *, device: torch.device, dtype: torch.dtype) -> SAEEncoder:
    # Load checkpoint from CPU, then only move encoder weights to target device/dtype.
    # This avoids holding W_dec/b_dec in device memory during profiling.
    ckpt = torch.load(str(path), map_location="cpu")
    w_enc = ckpt["W_enc"].to(device=device, dtype=dtype)
    b_enc = ckpt["b_enc"].to(device=device, dtype=dtype)
    return SAEEncoder(w_enc=w_enc, b_enc=b_enc)


def encode_features_encoder(x: torch.Tensor, enc: SAEEncoder) -> torch.Tensor:
    pre = x @ enc.w_enc.T + enc.b_enc
    return torch.relu(pre)


def read_jsonl(path: Path):
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            yield json.loads(line)


def parse_layers(spec: str, *, n_layers: int) -> list[int]:
    spec = spec.strip().lower()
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


@torch.no_grad()
def profile_domain(
    *,
    model,
    device: torch.device,
    layer_sae_cpu: dict[int, SAEEncoder],
    examples,
    max_examples: int,
    activation_thresh: float,
):
    """Profile one layer at a time to avoid GPU OOM with multiple SAEs."""
    n_features = next(iter(layer_sae_cpu.values())).w_enc.shape[0]
    rates = {layer: torch.zeros(n_features, dtype=torch.float64) for layer in layer_sae_cpu}
    total_tokens = 0

    # Pre-load all examples into GPU tensors to avoid repeated CPU->GPU transfers
    # But keep input_ids as list since seq lengths vary
    example_inputs = []
    for idx, ex in enumerate(examples):
        if idx >= max_examples:
            break
        input_ids = torch.tensor(ex["input_ids"], dtype=torch.long, device=device).unsqueeze(0)
        example_inputs.append(input_ids)

    # Run model once per example, cache hidden states on CPU
    cached_hs = []
    for input_ids in tqdm(example_inputs, desc="forward"):
        out = model(
            input_ids=input_ids,
            use_cache=False,
            output_hidden_states=True,
            return_dict=True,
        )
        # Move hidden states to CPU to free GPU memory
        hs_cpu = tuple(h.cpu() for h in out.hidden_states)
        cached_hs.append(hs_cpu)
        total_tokens += int(input_ids.shape[1])
        # Clear intermediate activations
        del out

    # Profile each layer independently
    for layer, sae_cpu in tqdm(list(layer_sae_cpu.items()), desc="layers"):
        # Move SAE to GPU for this layer only
        sae = SAEEncoder(
            w_enc=sae_cpu.w_enc.to(device=device),
            b_enc=sae_cpu.b_enc.to(device=device),
        )
        for hs in cached_hs:
            h = hs[layer + 1][0]  # (seq, d_model) on CPU
            h = h.to(device=device, dtype=sae.w_enc.dtype)
            feats = encode_features_encoder(h, sae)  # (seq, n_features)
            active = feats > activation_thresh
            rates[layer] += active.sum(dim=0).to(dtype=torch.float64).cpu()
            del h, feats, active
        # Move SAE back to CPU
        del sae

    for layer in rates:
        rates[layer] /= max(1, total_tokens)

    return rates, total_tokens


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="Qwen/Qwen3.5-2B")
    p.add_argument("--sae-dir", type=Path, default=Path("SAEs"))
    p.add_argument("--data-dir", type=Path, default=Path("SHARD/data"))
    p.add_argument(
        "--data",
        type=Path,
        default=None,
        help="Optional explicit jsonl path (overrides --data-dir/--domain).",
    )
    p.add_argument("--domain", choices=["python", "text"], required=True)
    p.add_argument("--layers", default="all", help="e.g. all | 0,1,2 | 0-5,12,23")
    p.add_argument("--max-examples", type=int, default=50)
    p.add_argument("--activation-thresh", type=float, default=0.01)
    p.add_argument(
        "--sae-dtype",
        default="float32",
        help="SAE encoder dtype for profiling (float32/float16/bfloat16).",
    )
    p.add_argument("--device", default="auto", help="cpu | cuda | dml | dml:1 | auto")
    p.add_argument("--out", type=Path, default=None)
    args = p.parse_args()

    # These modules are in the same directory (utils/)
    from device_utils import resolve_device
    from directml_patch import apply_directml_patches
    device = resolve_device(args.device)
    
    # Apply DirectML patches for Qwen3.5 compatibility
    if device.type == "privateuseone":
        apply_directml_patches()

    sae_dtype = parse_dtype(args.sae_dtype)

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    if device.type == "privateuseone":
        # directml_patch is in the same directory (utils/)
        from directml_patch import load_model_for_directml
        model = load_model_for_directml(args.model, device, dtype=torch.float32)
    else:
        model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.float32)
        model.to(device)
    model.eval()

    n_layers = len(model.model.layers)
    layers = parse_layers(args.layers, n_layers=n_layers)
    if not layers:
        raise SystemExit("No layers selected")

    # Load SAE encoders on CPU to avoid GPU OOM; profile_domain moves them one at a time
    layer_sae_cpu = {
        layer: load_sae_encoder(args.sae_dir / f"layer{layer}.sae.pt", device=torch.device("cpu"), dtype=sae_dtype)
        for layer in layers
    }

    path = args.data or (args.data_dir / f"{args.domain}.jsonl")
    examples = list(read_jsonl(path))

    rates, total_tokens = profile_domain(
        model=model,
        device=device,
        layer_sae_cpu=layer_sae_cpu,
        examples=examples,
        max_examples=args.max_examples,
        activation_thresh=args.activation_thresh,
    )

    out_path = args.out or Path("SHARD/out") / f"rates_{args.domain}.pt"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "domain": args.domain,
            "model": args.model,
            "layers": layers,
            "activation_thresh": args.activation_thresh,
            "total_tokens": total_tokens,
            "rates": {k: v.to(dtype=torch.float32) for k, v in rates.items()},
        },
        out_path,
    )
    print(f"Saved rates -> {out_path}")


if __name__ == "__main__":
    main()

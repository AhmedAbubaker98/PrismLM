import os
import argparse
import time

import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from transformers import BitsAndBytesConfig

quantization_config = BitsAndBytesConfig(load_in_8bit=True)
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"


def device_from_string(value: str) -> torch.device:
    value = value.strip().lower()

    if value in {"cpu"}:
        return torch.device("cpu")

    if value.startswith("cuda"):
        return torch.device(value)

    if value in {"dml", "directml"}:
        import torch_directml  # type: ignore

        return torch_directml.device()

    raise ValueError(f"Unknown device selector: {value!r} (use cpu/cuda[:N]/dml)")


def pick_device() -> torch.device:
    """Pick the fastest available device.

    - NVIDIA: CUDA
    - Windows + AMD/Intel: DirectML (if torch-directml is installed)
    - Fallback: CPU
    """

    if torch.cuda.is_available():
        return torch.device("cuda")

    # DirectML is the typical way to use AMD GPUs on Windows with PyTorch.
    try:
        import torch_directml  # type: ignore

        return torch_directml.device()
    except Exception:
        return torch.device("cpu")


def sync_if_needed(device: torch.device, *, force_cpu_read: torch.Tensor | None = None) -> None:
    """Best-effort device sync for benchmarking.

    - CUDA: uses torch.cuda.synchronize()
    - DirectML: no guaranteed global sync API; optionally force a small CPU read
    - CPU: no-op
    """

    if device.type == "cuda":
        torch.cuda.synchronize()
        return

    # DirectML devices show up as privateuseone
    if device.type == "privateuseone":
        if force_cpu_read is not None:
            _ = force_cpu_read.float().cpu().item()
        return


def benchmark_forward(
    *,
    model: torch.nn.Module,
    inputs: dict,
    device: torch.device,
    warmup: int,
    runs: int,
) -> None:
    for _ in range(max(0, warmup)):
        with torch.inference_mode():
            out = model(**inputs, use_cache=False)
        # For DirectML, force a tiny CPU read to ensure work is complete.
        sync_if_needed(device, force_cpu_read=out.logits[0, -1, 0])

    times = []
    for _ in range(max(1, runs)):
        start = time.perf_counter()
        with torch.inference_mode():
            out = model(**inputs, use_cache=False)
        sync_if_needed(device, force_cpu_read=out.logits[0, -1, 0])
        end = time.perf_counter()
        times.append(end - start)

    total = sum(times)
    mean = total / len(times)
    p50 = sorted(times)[len(times) // 2]
    tokens = int(inputs["input_ids"].shape[-1])
    print("\n=== Forward-pass benchmark ===")
    print(f"Device: {device}")
    print(f"Tokens per prompt: {tokens}")
    print(f"Runs: {len(times)} (warmup {warmup})")
    print(f"Mean: {mean * 1000:.2f} ms")
    print(f"P50:  {p50 * 1000:.2f} ms")
    print(f"Throughput (prompt tokens/s): {tokens / mean:.2f}")


parser = argparse.ArgumentParser()
parser.add_argument("--text", type=str, default="The capital of Sudan is")
parser.add_argument("--layer", type=int, default=0)
parser.add_argument("--bench", action="store_true", help="Run forward-pass benchmark and exit")
parser.add_argument("--warmup", type=int, default=3)
parser.add_argument("--runs", type=int, default=10)
args = parser.parse_args()

MODEL_DEVICE = device_from_string(os.environ["PRISMLM_MODEL_DEVICE"]) if "PRISMLM_MODEL_DEVICE" in os.environ else pick_device()
# Guardrail: keep SAE computations on CPU by default.
# The SAE projection is a large matmul (2048 x 32768) and can stress GPU drivers,
# especially via DirectML. You can override at your own risk.
SAE_DEVICE = device_from_string(os.environ["PRISMLM_SAE_DEVICE"]) if "PRISMLM_SAE_DEVICE" in os.environ else torch.device("cpu")

print(f"Using model device: {MODEL_DEVICE}")
print(f"Using SAE device:   {SAE_DEVICE}")

# ── 1. Load base model ────────────────────────────────────────────────────────
model_name = "Qwen/Qwen3-8B-Base"
MODEL_DTYPE = torch.float16
tokenizer = AutoTokenizer.from_pretrained(model_name)
model = AutoModelForCausalLM.from_pretrained(
    model_name,
    torch_dtype=MODEL_DTYPE,
    quantization_config=quantization_config,
    device_map="auto",        # splits across GPU + CPU RAM automatically
    low_cpu_mem_usage=True,   # stream weights instead of loading all at once
)
model.eval()

# ── 2. Load SAE for a target layer ───────────────────────────────────────────
LAYER = int(args.layer)  # choose any layer in 0–23
# sae = torch.load(f"layer{LAYER}.sae.pt", map_location="cpu")
# Load from SAEs folder locally.
# NOTE: map_location supports "cpu" / "cuda[:N]" / a torch.device.
# "gpu" is not a valid PyTorch device tag and will crash on load.
sae = torch.load(f"SAEs/layer{LAYER}.sae.pt", map_location="cpu")

# Ensure SAE weights are float32. Default: keep them on CPU for stability.
W_enc = sae["W_enc"].to(device=SAE_DEVICE, dtype=torch.float32)  # (32768, 2048)
b_enc = sae["b_enc"].to(device=SAE_DEVICE, dtype=torch.float32)  # (32768,)

THRESH = 0.01

def get_feature_acts(residual: torch.Tensor) -> torch.Tensor:
    """residual: (..., 2048) → sparse feature activations (..., 32768)"""
    # Ensure residual is on the same device + dtype as SAE weights.
    if residual.device != W_enc.device:
        residual = residual.to(W_enc.device)
    residual = residual.to(torch.float32)
    pre_acts = residual @ W_enc.T + b_enc
    # topk_vals, topk_idx = pre_acts.topk(50, dim=-1)  # Use top 50 features
    # Use threshold-based sparsity instead
    pre_acts[pre_acts <= THRESH] = 0.0
    return pre_acts

# ── 3. Hook residual stream after the target transformer layer ────────────────
captured = {}

def _hook(module, input, output):
    hidden = output[0] if isinstance(output, tuple) else output
    # Immediately move to CPU to reduce GPU memory pressure / driver stress.
    captured["residual"] = hidden.detach().to(device="cpu", dtype=torch.float32)

hook = model.model.layers[LAYER].register_forward_hook(_hook)

# ── 4. Forward pass ───────────────────────────────────────────────────────────
text = args.text
inputs = tokenizer(text, return_tensors="pt")
first_device = next(model.parameters()).device
inputs = {k: v.to(first_device) for k, v in inputs.items()}

if args.bench:
    # Benchmark model forward pass only (SAE + hook are removed to keep the measurement clean).
    hook.remove()
    benchmark_forward(model=model, inputs=inputs, device=MODEL_DEVICE, warmup=args.warmup, runs=args.runs)
    raise SystemExit(0)

with torch.inference_mode():
    model(**inputs, use_cache=False)
hook.remove()

# ── 5. Extract feature activations ───────────────────────────────────────────
residual = captured["residual"]               # (1, seq_len, 2048)
feature_acts = get_feature_acts(residual)     # (1, seq_len, 32768)

# Inspect active features for the last token
last_token_acts = feature_acts[0, -1]         # (32768,)
last_token_acts_cpu = last_token_acts.detach().cpu()
active_idx = last_token_acts_cpu.nonzero(as_tuple=True)[0]
print(f"used model device: {MODEL_DEVICE}")
print(f"used SAE device:   {SAE_DEVICE}")
print(f"Active feature count: {len(active_idx)}")
print(f"Active features : {active_idx.tolist()}")
print(f"Feature values  : {last_token_acts_cpu[active_idx].tolist()}")

"""DirectML compatibility patches for Qwen3.5 models on AMD GPUs.

WHEN TO USE:
    - Running Qwen3.5 models on AMD GPU via DirectML (--device gpu)
    - Before loading the model with AutoModelForCausalLM.from_pretrained()
    - ONLY needed on Windows with AMD GPUs (RX 9070, etc.)

HOW IT WORKS:
    - Patches `torch_chunk_gated_delta_rule` in Qwen3.5's modeling code
    - The patched version detects DirectML devices and runs the attention
      computation on CPU (to avoid BSOD-causing operations), then moves
      results back to the GPU
    - All other model operations run normally on the DirectML device

WHY THIS EXISTS:
    - Qwen3.5 uses a custom linear attention mechanism that contains
      operations (like .tril().exp()) that cause BSOD on AMD GPUs with DirectML
    - This is a known issue: https://github.com/microsoft/DirectML/issues/379
    - The patch is a workaround: run only the problematic op on CPU

TYPICAL USAGE:
    from directml_patch import apply_directml_patches
    apply_directml_patches()  # Must be called BEFORE loading the model

    from device_utils import resolve_device
    device = resolve_device('gpu')
    model = AutoModelForCausalLM.from_pretrained("Qwen/Qwen3.5-2B")
    model = model.to(device)
"""
from __future__ import annotations

import torch


def _patch_chunk_gated_delta_rule():
    """Patch Qwen3.5's chunk_gated_delta_rule to run on CPU with DirectML.

    WHEN TO USE:
        Called automatically by apply_directml_patches().
        Only patches if the current device is DirectML (privateuseone).

    WHY CPU FALLBACK:
        The original function uses torch operations that trigger BSOD on
        AMD GPUs under DirectML. Running on CPU avoids the issue while
        keeping the rest of the model on GPU for performance.
    """
    """Patch torch_chunk_gated_delta_rule to run on CPU with DirectML."""
    try:
        import transformers.models.qwen3_5.modeling_qwen3_5 as qwen_module
    except ImportError:
        return  # Qwen3.5 not installed or not needed
    
    _original = qwen_module.torch_chunk_gated_delta_rule
    
    def _patched(query, key, value, g, beta, chunk_size=64, initial_state=None, output_final_state=False, use_qk_l2norm_in_kernel=False):
        # Check if we're on a DirectML device
        device = query.device
        if device.type != "privateuseone":
            # Not DirectML, use original
            return _original(query, key, value, g, beta, chunk_size, initial_state, output_final_state, use_qk_l2norm_in_kernel)
        
        # Move inputs to CPU for computation
        query_cpu = query.cpu()
        key_cpu = key.cpu()
        value_cpu = value.cpu()
        g_cpu = g.cpu()
        beta_cpu = beta.cpu()
        initial_state_cpu = initial_state.cpu() if initial_state is not None else None
        
        # Call original on CPU
        result = _original(query_cpu, key_cpu, value_cpu, g_cpu, beta_cpu, chunk_size, initial_state_cpu, output_final_state, use_qk_l2norm_in_kernel)
        
        # Move results back to original device
        if isinstance(result, tuple):
            return tuple(r.to(device) if isinstance(r, torch.Tensor) else r for r in result)
        return result.to(device) if isinstance(result, torch.Tensor) else result
    
    qwen_module.torch_chunk_gated_delta_rule = _patched
    print("[directml_patch] Patched torch_chunk_gated_delta_rule for DirectML compatibility")


def apply_directml_patches():
    """Apply all DirectML compatibility patches."""
    _patch_chunk_gated_delta_rule()


def load_model_for_directml(model_name: str, device: torch.device, dtype: torch.dtype = torch.float32):
    """Load a model with DirectML compatibility patches applied.
    
    Args:
        model_name: HuggingFace model name or path
        device: Target device (should be a DirectML device)
        dtype: Model dtype (float32 recommended for DirectML)
    
    Returns:
        Model loaded on the target device
    """
    from transformers import AutoModelForCausalLM, AutoConfig
    
    # Apply patches before loading
    apply_directml_patches()
    
    # Force float32 in config to avoid bfloat16 issues
    # Qwen3.5 requires BOTH config.torch_dtype AND dtype parameter to load as float32
    config = AutoConfig.from_pretrained(model_name)
    config.torch_dtype = torch.float32
    if hasattr(config, 'text_config') and hasattr(config.text_config, 'dtype'):
        config.text_config.dtype = 'float32'
    
    # Load model with explicit dtype
    model = AutoModelForCausalLM.from_pretrained(model_name, config=config, dtype=torch.float32)
    
    # Ensure float32 (fallback if config didn't work)
    if dtype == torch.float32 and model.dtype != torch.float32:
        model = model.to(torch.float32)
    
    # Move to device
    model = model.to(device)
    
    return model

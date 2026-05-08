"""Device utilities for unified CPU/GPU (DirectML) support.

WHEN TO USE:
    - Any script that accepts a `--device` CLI argument
    - Need to run on AMD GPU (RX 9070) via DirectML on Windows
    - Want automatic device selection with sensible defaults

HOW IT WORKS:
    - `resolve_device()`: Maps string arguments to torch.device objects
    - Supports: 'cpu', 'cuda', 'dml'/'gpu' (DirectML), 'auto' (best available)
    - DirectML adapter 1 = AMD RX 9070 (discrete GPU)
    - DirectML adapter 0 = integrated GPU (fallback)

WHY THIS EXISTS:
    - CUDA doesn't work on AMD GPUs on Windows
    - DirectML (`torch-directml`) is the supported AMD GPU path
    - Need a single function that all scripts call for device selection
    - Avoids duplicating device-selection logic across 10+ scripts

TYPICAL USAGE:
    from device_utils import resolve_device
    device = resolve_device(args.device)  # args.device = 'gpu', 'cpu', 'auto', etc.
    model = model.to(device)
"""
from __future__ import annotations

import os
import torch


def resolve_device(device_arg: str | None = None) -> torch.device:
    """Resolve a device string to a torch.device.

    WHEN TO USE:
        Call this at the start of any script that uses a model or tensors.
        Pass the user's --device argument (or None for auto-detection).

    SUPPORTED VALUES:
        - 'cpu' → CPU (always available)
        - 'cuda', 'cuda:0' → NVIDIA GPU via CUDA
        - 'dml', 'dml:0', 'dml:1', 'gpu', 'privateuseone:0' → DirectML (AMD GPU)
        - 'auto' → DirectML if available, else CPU

    WHY DIRECTML:
        AMD RX 9070 on Windows requires DirectML. The device type is
        'privateuseone' (PyTorch's generic extension device). Adapter 1
        is the RX 9070; adapter 0 is the integrated GPU.

    RETURNS:
        torch.device: The resolved device object.
    """
    """Resolve a device string to a torch.device.

    Supports:
      - 'cpu' -> CPU
      - 'cuda', 'cuda:0' -> CUDA if available
      - 'dml', 'dml:0', 'dml:1', 'gpu', 'privateuseone:0' -> DirectML
      - 'auto' -> DirectML GPU if available, else CPU
    """
    if device_arg is None:
        device_arg = "auto"
    device_arg = device_arg.strip().lower()

    if device_arg == "cpu":
        return torch.device("cpu")

    if device_arg.startswith("cuda"):
        if torch.cuda.is_available():
            return torch.device(device_arg)
        raise RuntimeError(f"CUDA requested but not available: {device_arg}")

    # DirectML / GPU support
    if device_arg in {"dml", "gpu", "auto"}:
        try:
            import torch_directml
            # Default to device 1 (RX 9070) if available, else device 0
            if torch_directml.device_count() > 1:
                dev = torch_directml.device(1)
            else:
                dev = torch_directml.device(0)
            print(f"[device_utils] DirectML device: {dev} ({torch_directml.device_name(dev.index)})")
            return dev
        except ImportError:
            if device_arg == "auto":
                print("[device_utils] DirectML not available, falling back to CPU")
                return torch.device("cpu")
            raise RuntimeError("DirectML requested but torch-directml not installed")

    if device_arg.startswith("dml:"):
        try:
            import torch_directml
            idx = int(device_arg.split(":", 1)[1])
            dev = torch_directml.device(idx)
            print(f"[device_utils] DirectML device: {dev} ({torch_directml.device_name(idx)})")
            return dev
        except ImportError:
            raise RuntimeError("DirectML requested but torch-directml not installed")

    if device_arg.startswith("privateuseone"):
        return torch.device(device_arg)

    # Fallback: let torch parse it
    return torch.device(device_arg)


def empty_cache(device: torch.device) -> None:
    """Best-effort cache empty for the device type."""
    if device.type == "cuda":
        torch.cuda.empty_cache()
    # DirectML has no explicit empty_cache, but deleting tensors helps


def print_device_info(device: torch.device) -> None:
    """Print device information."""
    print(f"[device_utils] Using device: {device}")
    if device.type == "privateuseone":
        try:
            import torch_directml
            name = torch_directml.device_name(device.index)
            print(f"[device_utils] Device name: {name}")
        except Exception:
            pass

"""Device utilities for unified CPU/GPU (DirectML) support."""
from __future__ import annotations

import os
import torch


def resolve_device(device_arg: str | None = None) -> torch.device:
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

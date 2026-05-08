"""SAE (Sparse Autoencoder) utilities for loading and using trained SAE checkpoints.

WHEN TO USE:
    - Any script that needs to load SAE weights from `SAEs/layer{N}.sae.pt`
    - Building hooks that modify transformer activations via SAE encoding/decoding
    - Computing feature activations from model hidden states

HOW IT WORKS:
    - `load_sae()`: Loads a single SAE checkpoint, returns an SAE dataclass with
      encoder/decoder weights and biases
    - `encode_features()`: Projects hidden states into SAE feature space (ReLU activation)
    - `decode_features()`: Reconstructs hidden states from SAE features

WHY THIS EXISTS:
    - Centralizes SAE loading logic so all pipeline scripts use the same format
    - Provides a clean interface for SAE encode/decode operations
    - Handles device placement and dtype casting consistently

TYPICAL USAGE:
    from sae_utils import load_sae, SAE
    sae = load_sae("SAEs/layer5.sae.pt", device=device, dtype=torch.float32)
    features = encode_features(hidden_states, sae)  # (batch, seq, n_features)
    reconstructed = decode_features(features, sae)   # (batch, seq, d_model)
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import torch


@dataclass(frozen=True)
class SAE:
    """Container for a single Sparse Autoencoder's weights and biases.

    Attributes:
        w_enc: Encoder weights, shape (n_features, d_model)
        b_enc: Encoder bias, shape (n_features,)
        w_dec: Decoder weights, shape (d_model, n_features)
        b_dec: Decoder bias, shape (d_model,)
    """
    w_enc: torch.Tensor  # (n_features, d_model)
    b_enc: torch.Tensor  # (n_features,)
    w_dec: torch.Tensor  # (d_model, n_features)
    b_dec: torch.Tensor  # (d_model,)


def load_sae(path: str | Path, *, device: torch.device, dtype: torch.dtype = torch.float32) -> SAE:
    ckpt = torch.load(str(path), map_location="cpu")
    # Expected keys: W_enc (F,D), b_enc (F,), W_dec (D,F), b_dec (D,)
    w_enc = ckpt["W_enc"].to(device=device, dtype=dtype)
    b_enc = ckpt["b_enc"].to(device=device, dtype=dtype)
    w_dec = ckpt["W_dec"].to(device=device, dtype=dtype)
    b_dec = ckpt["b_dec"].to(device=device, dtype=dtype)
    return SAE(w_enc=w_enc, b_enc=b_enc, w_dec=w_dec, b_dec=b_dec)


def encode_features(x: torch.Tensor, sae: SAE) -> torch.Tensor:
    # x: (..., d_model)
    pre = x @ sae.w_enc.T + sae.b_enc
    return torch.relu(pre)


def decode_features(f: torch.Tensor, sae: SAE) -> torch.Tensor:
    # f: (..., n_features)
    return f @ sae.w_dec.T + sae.b_dec

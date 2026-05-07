from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import torch


@dataclass(frozen=True)
class SAE:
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

"""Rotary Positional Embedding (RoPE) with FP32 rotation and dynamic extension."""

from __future__ import annotations

import torch
import torch.nn as nn
from torch import Tensor


class RotaryEmbedding(nn.Module):
    """Rotary position embedding precomputed in FP32 for numerical precision."""

    def __init__(self, head_dim: int, max_seq_len: int = 2048, theta: float = 10000.0) -> None:
        super().__init__()
        if head_dim % 2 != 0:
            raise ValueError(f"head_dim must be even for RoPE, got {head_dim}")
        self.head_dim = head_dim
        self.theta = float(theta)
        inv_freq = 1.0 / (
            self.theta ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim)
        )
        self.register_buffer("inv_freq", inv_freq, persistent=False)
        self._max_cached = 0
        self.register_buffer("cos_cached", torch.empty(0), persistent=False)
        self.register_buffer("sin_cached", torch.empty(0), persistent=False)
        self._extend_cache(max_seq_len, device=inv_freq.device)

    def _extend_cache(self, seq_len: int, device: torch.device) -> None:
        if seq_len <= self._max_cached and self.cos_cached.device == device:
            return
        new_len = max(seq_len, self._max_cached * 2 if self._max_cached > 0 else seq_len)
        positions = torch.arange(new_len, device=device, dtype=torch.float32)
        freqs = torch.outer(positions, self.inv_freq.to(device=device, dtype=torch.float32))
        emb = torch.cat((freqs, freqs), dim=-1)
        self.cos_cached = emb.cos()
        self.sin_cached = emb.sin()
        self._max_cached = new_len

    def apply_rotary(self, q: Tensor, k: Tensor, offset: int = 0) -> tuple[Tensor, Tensor]:
        """Apply RoPE to query/key tensors of shape ``(B, H, L, D_h)``."""
        seq_len_q = q.size(-2)
        seq_len_k = k.size(-2)
        needed = offset + max(seq_len_q, seq_len_k)
        self._extend_cache(needed, device=q.device)

        cos_q = self.cos_cached[offset : offset + seq_len_q].unsqueeze(0).unsqueeze(0)
        sin_q = self.sin_cached[offset : offset + seq_len_q].unsqueeze(0).unsqueeze(0)
        cos_k = self.cos_cached[offset : offset + seq_len_k].unsqueeze(0).unsqueeze(0)
        sin_k = self.sin_cached[offset : offset + seq_len_k].unsqueeze(0).unsqueeze(0)

        q_out = _rotate(q, cos_q, sin_q)
        k_out = _rotate(k, cos_k, sin_k)
        return q_out, k_out


def _rotate_half(x: Tensor) -> Tensor:
    half = x.size(-1) // 2
    x1 = x[..., :half]
    x2 = x[..., half:]
    return torch.cat((-x2, x1), dim=-1)


def _rotate(x: Tensor, cos: Tensor, sin: Tensor) -> Tensor:
    orig_dtype = x.dtype
    x_fp32 = x.float()
    out = x_fp32 * cos + _rotate_half(x_fp32) * sin
    return out.to(orig_dtype)

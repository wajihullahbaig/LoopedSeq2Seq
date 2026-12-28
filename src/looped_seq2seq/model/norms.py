"""FP16-safe normalization and update-clipping utilities."""

from __future__ import annotations

import torch
import torch.nn as nn
from torch import Tensor


class RMSNorm(nn.Module):
    """Root Mean Square Layer Normalization with FP32 variance accumulation."""

    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps = float(eps)
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: Tensor) -> Tensor:
        input_dtype = x.dtype
        x_fp32 = x.float()
        variance = x_fp32.pow(2).mean(dim=-1, keepdim=True)
        # Guard exact-zero (e.g., padded/masked) tokens so chained RMSNorms never
        # amplify backward gradients by (1 / sqrt(eps))^depth in FP16.
        inv_rms = torch.where(
            variance > 0.0,
            torch.rsqrt(variance + self.eps),
            torch.zeros_like(variance),
        )
        normed = x_fp32 * inv_rms
        return (normed * self.weight.float()).to(input_dtype)


def soft_l2_update_clip(delta: Tensor, max_norm: float, eps: float = 1e-6) -> Tensor:
    """Bound per-token L2 norm of a latent residual update in FP32 (RLD, 2026).

    Prevents large initial jumps and late-stage stochastic drift across deep loops.
    """
    if max_norm <= 0.0:
        return delta
    orig_dtype = delta.dtype
    with torch.amp.autocast(device_type=delta.device.type, enabled=False):
        d_fp32 = delta.float()
        norm = torch.linalg.vector_norm(d_fp32, ord=2, dim=-1, keepdim=True)
        scale = torch.clamp(max_norm / (norm + eps), max=1.0)
        return (d_fp32 * scale).to(orig_dtype)

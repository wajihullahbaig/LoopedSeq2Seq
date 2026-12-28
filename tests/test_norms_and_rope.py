"""Tests for FP16-safe RMSNorm, soft L2 update clipping, and RoPE."""

from __future__ import annotations

import torch

from looped_seq2seq.model.norms import RMSNorm, soft_l2_update_clip
from looped_seq2seq.model.rope import RotaryEmbedding


def test_rmsnorm_matches_fp32_reference_and_handles_large_values() -> None:
    norm = RMSNorm(64, eps=1e-6)
    x_fp32 = torch.randn(4, 16, 64, dtype=torch.float32)
    ref = (
        x_fp32 * torch.rsqrt(x_fp32.pow(2).mean(dim=-1, keepdim=True) + 1e-6) * norm.weight
    )
    out = norm(x_fp32)
    assert torch.allclose(out, ref, atol=1e-5)

    # High-magnitude FP16 input must stay finite (would overflow without FP32 variance).
    x_huge = (torch.randn(2, 8, 64) * 1000.0).to(torch.float16)
    out_huge = norm(x_huge)
    assert out_huge.dtype == torch.float16
    assert torch.isfinite(out_huge).all()
    rms_out = out_huge.float().pow(2).mean(dim=-1).sqrt()
    assert torch.allclose(rms_out, torch.ones_like(rms_out), atol=5e-2)


def test_soft_l2_update_clip() -> None:
    small = torch.ones(2, 4, 16) * 0.1
    assert torch.allclose(soft_l2_update_clip(small, max_norm=4.0), small)

    large = torch.ones(2, 4, 16) * 5.0  # L2 norm = 20.0
    clipped = soft_l2_update_clip(large, max_norm=4.0)
    norms = torch.linalg.vector_norm(clipped, ord=2, dim=-1)
    assert torch.allclose(norms, torch.full_like(norms, 4.0), atol=1e-4)

    # Disabled clipping is an exact no-op.
    assert torch.equal(soft_l2_update_clip(large, max_norm=0.0), large)


def test_rope_preserves_norms_and_extends_dynamically() -> None:
    rope = RotaryEmbedding(head_dim=32, max_seq_len=16, theta=10000.0)
    q = torch.randn(2, 4, 48, 32, dtype=torch.float32)
    k = torch.randn(2, 4, 48, 32, dtype=torch.float32)
    q_rot, k_rot = rope.apply_rotary(q, k, offset=0)
    assert q_rot.shape == q.shape
    assert k_rot.shape == k.shape
    assert torch.allclose(q_rot.norm(dim=-1), q.norm(dim=-1), atol=1e-5)
    assert torch.allclose(k_rot.norm(dim=-1), k.norm(dim=-1), atol=1e-5)
    assert rope._max_cached >= 48

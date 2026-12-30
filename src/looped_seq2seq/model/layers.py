"""Transformer blocks with Sandwich-Norm, QK-Norm, RoPE, SwiGLU, and safe boolean SDPA."""

from __future__ import annotations

import math
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from looped_seq2seq.model.norms import RMSNorm
from looped_seq2seq.model.rope import RotaryEmbedding

KVCache = tuple[Tensor, Tensor]


def _init_linear(module: nn.Linear, std: float = 0.02) -> None:
    nn.init.normal_(module.weight, mean=0.0, std=std)
    if module.bias is not None:
        nn.init.zeros_(module.bias)


def build_safe_self_attn_mask(
    key_mask: Optional[Tensor],
    seq_len_q: int,
    seq_len_k: int,
    is_causal: bool,
    device: torch.device,
) -> Optional[Tensor]:
    """Build a single boolean attention mask ``(B, 1, Q, K)`` with zero all-masked rows.

    Never passes ``is_causal=True`` alongside ``attn_mask`` to SDPA (unsupported in PyTorch 2.5).
    """
    if key_mask is None and not is_causal:
        return None

    batch_size = key_mask.size(0) if key_mask is not None else 1
    mask: Optional[Tensor] = None

    if key_mask is not None:
        mask = key_mask.to(device=device, dtype=torch.bool).view(batch_size, 1, 1, seq_len_k)
        mask = mask.expand(batch_size, 1, seq_len_q, seq_len_k)

    if is_causal:
        offset = seq_len_k - seq_len_q
        q_idx = torch.arange(seq_len_q, device=device).unsqueeze(1) + offset
        k_idx = torch.arange(seq_len_k, device=device).unsqueeze(0)
        causal = (k_idx <= q_idx).view(1, 1, seq_len_q, seq_len_k)
        mask = causal if mask is None else (mask & causal)

    if mask is not None:
        # Clone before mutating expanded view; guarantee no row is completely masked (avoids NaN).
        all_masked = ~mask.any(dim=-1)
        if all_masked.any():
            mask = mask.clone()
            mask[..., 0] = mask[..., 0] | all_masked
    return mask


def build_safe_cross_attn_mask(
    src_mask: Optional[Tensor],
    seq_len_q: int,
    device: torch.device,
) -> Optional[Tensor]:
    """Build boolean cross-attention mask ``(B, 1, 1, S)`` with zero all-masked rows."""
    if src_mask is None:
        return None
    mask = src_mask.to(device=device, dtype=torch.bool).unsqueeze(1).unsqueeze(2)
    all_masked = ~mask.any(dim=-1, keepdim=True)
    if all_masked.any():
        mask = mask.clone()
        mask[..., 0:1] = mask[..., 0:1] | all_masked
    _ = seq_len_q  # broadcast across all query positions
    return mask


class SwiGLUFFN(nn.Module):
    """Bias-free SwiGLU feed-forward network with depth-aware residual scaling."""

    def __init__(
        self,
        d_model: int,
        d_ff: int,
        dropout: float = 0.0,
        residual_scale: float = 1.0,
    ) -> None:
        super().__init__()
        self.w_gate = nn.Linear(d_model, d_ff, bias=False)
        self.w_up = nn.Linear(d_model, d_ff, bias=False)
        self.w_down = nn.Linear(d_ff, d_model, bias=False)
        self.dropout = nn.Dropout(dropout)
        _init_linear(self.w_gate, std=0.02)
        _init_linear(self.w_up, std=0.02)
        _init_linear(self.w_down, std=0.02 * residual_scale)

    def forward(self, x: Tensor) -> Tensor:
        return self.dropout(self.w_down(F.silu(self.w_gate(x)) * self.w_up(x)))


def _expand_kv_groups(k: Tensor, v: Tensor, group_size: int) -> tuple[Tensor, Tensor]:
    """Expand GQA key/value heads ``(B, H_kv, L, D_h)`` to ``(B, H_q, L, D_h)``."""
    if group_size == 1:
        return k, v
    return k.repeat_interleave(group_size, dim=1), v.repeat_interleave(group_size, dim=1)


class MultiHeadSelfAttention(nn.Module):
    """Self-attention with Grouped-Query Attention (GQA), QK-Norm, RoPE, and safe boolean SDPA.

    Follows Raschka's LLMs-from-scratch ch04/04_gqa design:
    - ``n_kv_heads == n_heads`` (or ``None``) -> standard Multi-Head Attention (MHA)
    - ``1 < n_kv_heads < n_heads``            -> Grouped-Query Attention (GQA)
    - ``n_kv_heads == 1``                     -> Multi-Query Attention (MQA)
    KV caches retain only ``n_kv_heads`` unexpanded heads for ``group_size``x memory savings.
    """

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        n_kv_heads: Optional[int] = None,
        dropout: float = 0.0,
        use_qk_norm: bool = True,
        is_causal: bool = False,
        eps: float = 1e-6,
        residual_scale: float = 1.0,
    ) -> None:
        super().__init__()
        self.d_model = d_model
        self.n_heads = n_heads
        self.n_kv_heads = n_heads if n_kv_heads is None else int(n_kv_heads)
        if self.n_heads % self.n_kv_heads != 0:
            raise ValueError(
                f"n_heads ({self.n_heads}) must be divisible by n_kv_heads ({self.n_kv_heads})"
            )
        self.group_size = self.n_heads // self.n_kv_heads
        self.head_dim = d_model // n_heads
        self.kv_dim = self.n_kv_heads * self.head_dim
        self.dropout = float(dropout)
        self.is_causal = bool(is_causal)
        self.qkv_proj = nn.Linear(d_model, d_model + 2 * self.kv_dim, bias=False)
        self.o_proj = nn.Linear(d_model, d_model, bias=False)
        self.q_norm = RMSNorm(self.head_dim, eps=eps) if use_qk_norm else nn.Identity()
        self.k_norm = RMSNorm(self.head_dim, eps=eps) if use_qk_norm else nn.Identity()
        _init_linear(self.qkv_proj, std=0.02)
        _init_linear(self.o_proj, std=0.02 * residual_scale)

    def forward(
        self,
        x: Tensor,
        rope: RotaryEmbedding,
        mask: Optional[Tensor] = None,
        kv_cache: Optional[KVCache] = None,
    ) -> tuple[Tensor, KVCache]:
        batch_size, seq_len, _ = x.shape
        qkv = self.qkv_proj(x)
        q, k, v = torch.split(qkv, [self.d_model, self.kv_dim, self.kv_dim], dim=-1)
        q = q.view(batch_size, seq_len, self.n_heads, self.head_dim).transpose(1, 2)
        k = k.view(batch_size, seq_len, self.n_kv_heads, self.head_dim).transpose(1, 2)
        v = v.view(batch_size, seq_len, self.n_kv_heads, self.head_dim).transpose(1, 2)

        q = self.q_norm(q)
        k = self.k_norm(k)

        past_len = kv_cache[0].size(-2) if kv_cache is not None else 0
        q, k = rope.apply_rotary(q, k, offset=past_len)

        if kv_cache is not None:
            k = torch.cat((kv_cache[0], k), dim=-2)
            v = torch.cat((kv_cache[1], v), dim=-2)

        k_attn, v_attn = _expand_kv_groups(k, v, self.group_size)
        use_fast_causal = self.is_causal and mask is None and past_len == 0
        attn_mask = (
            None
            if use_fast_causal
            else build_safe_self_attn_mask(
                key_mask=mask,
                seq_len_q=seq_len,
                seq_len_k=k_attn.size(-2),
                is_causal=self.is_causal,
                device=x.device,
            )
        )
        drop_p = self.dropout if self.training else 0.0
        out = F.scaled_dot_product_attention(
            q,
            k_attn,
            v_attn,
            attn_mask=attn_mask,
            dropout_p=drop_p,
            is_causal=use_fast_causal,
        )
        out = out.transpose(1, 2).contiguous().view(batch_size, seq_len, self.d_model)
        return self.o_proj(out), (k, v)


class MultiHeadCrossAttention(nn.Module):
    """Cross-attention with Grouped-Query Attention (GQA) & cached encoder K/V across loops."""

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        n_kv_heads: Optional[int] = None,
        dropout: float = 0.0,
        use_qk_norm: bool = True,
        eps: float = 1e-6,
        residual_scale: float = 1.0,
    ) -> None:
        super().__init__()
        self.d_model = d_model
        self.n_heads = n_heads
        self.n_kv_heads = n_heads if n_kv_heads is None else int(n_kv_heads)
        if self.n_heads % self.n_kv_heads != 0:
            raise ValueError(
                f"n_heads ({self.n_heads}) must be divisible by n_kv_heads ({self.n_kv_heads})"
            )
        self.group_size = self.n_heads // self.n_kv_heads
        self.head_dim = d_model // n_heads
        self.kv_dim = self.n_kv_heads * self.head_dim
        self.dropout = float(dropout)
        self.q_proj = nn.Linear(d_model, d_model, bias=False)
        self.kv_proj = nn.Linear(d_model, 2 * self.kv_dim, bias=False)
        self.o_proj = nn.Linear(d_model, d_model, bias=False)
        self.q_norm = RMSNorm(self.head_dim, eps=eps) if use_qk_norm else nn.Identity()
        self.k_norm = RMSNorm(self.head_dim, eps=eps) if use_qk_norm else nn.Identity()
        _init_linear(self.q_proj, std=0.02)
        _init_linear(self.kv_proj, std=0.02)
        _init_linear(self.o_proj, std=0.02 * residual_scale)

    def project_memory(self, memory: Tensor) -> KVCache:
        """Project encoder memory to normalized unexpanded ``(K, V)`` for reuse across loops."""
        batch_size, src_len, _ = memory.shape
        kv = self.kv_proj(memory).view(batch_size, src_len, 2, self.n_kv_heads, self.head_dim)
        k, v = kv.unbind(dim=2)
        k = self.k_norm(k.transpose(1, 2))
        v = v.transpose(1, 2)
        return k, v

    def forward(
        self,
        x: Tensor,
        memory: Optional[Tensor],
        src_mask: Optional[Tensor] = None,
        enc_kv: Optional[KVCache] = None,
    ) -> Tensor:
        batch_size, tgt_len, _ = x.shape
        q = self.q_proj(x).view(batch_size, tgt_len, self.n_heads, self.head_dim).transpose(1, 2)
        q = self.q_norm(q)

        if enc_kv is None:
            if memory is None:
                raise ValueError("Either memory or enc_kv must be provided")
            k, v = self.project_memory(memory)
        else:
            k, v = enc_kv

        k_attn, v_attn = _expand_kv_groups(k, v, self.group_size)
        attn_mask = build_safe_cross_attn_mask(src_mask=src_mask, seq_len_q=tgt_len, device=x.device)
        drop_p = self.dropout if self.training else 0.0
        out = F.scaled_dot_product_attention(
            q,
            k_attn,
            v_attn,
            attn_mask=attn_mask,
            dropout_p=drop_p,
            is_causal=False,
        )
        out = out.transpose(1, 2).contiguous().view(batch_size, tgt_len, self.d_model)
        return self.o_proj(out)


class SandwichEncoderBlock(nn.Module):
    """Encoder block with Huginn-style Sandwich RMSNorm around Attention and SwiGLU FFN."""

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        d_ff: int,
        n_kv_heads: Optional[int] = None,
        dropout: float = 0.0,
        use_qk_norm: bool = True,
        eps: float = 1e-6,
        effective_depth: int = 4,
    ) -> None:
        super().__init__()
        res_scale = 1.0 / math.sqrt(2.0 * max(1, effective_depth))
        self.attn_pre_norm = RMSNorm(d_model, eps=eps)
        self.self_attn = MultiHeadSelfAttention(
            d_model=d_model,
            n_heads=n_heads,
            n_kv_heads=n_kv_heads,
            dropout=dropout,
            use_qk_norm=use_qk_norm,
            is_causal=False,
            eps=eps,
            residual_scale=res_scale,
        )
        self.attn_post_norm = RMSNorm(d_model, eps=eps)

        self.ffn_pre_norm = RMSNorm(d_model, eps=eps)
        self.ffn = SwiGLUFFN(d_model=d_model, d_ff=d_ff, dropout=dropout, residual_scale=res_scale)
        self.ffn_post_norm = RMSNorm(d_model, eps=eps)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: Tensor, rope: RotaryEmbedding, mask: Optional[Tensor] = None) -> Tensor:
        attn_out, _ = self.self_attn(self.attn_pre_norm(x), rope=rope, mask=mask)
        x = x + self.dropout(self.attn_post_norm(attn_out))
        ffn_out = self.ffn(self.ffn_pre_norm(x))
        x = x + self.dropout(self.ffn_post_norm(ffn_out))
        return x


class SandwichDecoderBlock(nn.Module):
    """Decoder block with Sandwich RMSNorm around Causal Self-Attn, Cross-Attn, and FFN."""

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        d_ff: int,
        n_kv_heads: Optional[int] = None,
        dropout: float = 0.0,
        use_qk_norm: bool = True,
        eps: float = 1e-6,
        effective_depth: int = 4,
    ) -> None:
        super().__init__()
        res_scale = 1.0 / math.sqrt(3.0 * max(1, effective_depth))
        self.self_pre_norm = RMSNorm(d_model, eps=eps)
        self.self_attn = MultiHeadSelfAttention(
            d_model=d_model,
            n_heads=n_heads,
            n_kv_heads=n_kv_heads,
            dropout=dropout,
            use_qk_norm=use_qk_norm,
            is_causal=True,
            eps=eps,
            residual_scale=res_scale,
        )
        self.self_post_norm = RMSNorm(d_model, eps=eps)

        self.cross_pre_norm = RMSNorm(d_model, eps=eps)
        self.cross_attn = MultiHeadCrossAttention(
            d_model=d_model,
            n_heads=n_heads,
            n_kv_heads=n_kv_heads,
            dropout=dropout,
            use_qk_norm=use_qk_norm,
            eps=eps,
            residual_scale=res_scale,
        )
        self.cross_post_norm = RMSNorm(d_model, eps=eps)

        self.ffn_pre_norm = RMSNorm(d_model, eps=eps)
        self.ffn = SwiGLUFFN(d_model=d_model, d_ff=d_ff, dropout=dropout, residual_scale=res_scale)
        self.ffn_post_norm = RMSNorm(d_model, eps=eps)
        self.dropout = nn.Dropout(dropout)

    def project_memory(self, memory: Tensor) -> KVCache:
        return self.cross_attn.project_memory(memory)

    def forward(
        self,
        x: Tensor,
        rope: RotaryEmbedding,
        memory: Optional[Tensor] = None,
        tgt_mask: Optional[Tensor] = None,
        src_mask: Optional[Tensor] = None,
        enc_kv: Optional[KVCache] = None,
    ) -> Tensor:
        self_out, _ = self.self_attn(self.self_pre_norm(x), rope=rope, mask=tgt_mask)
        x = x + self.dropout(self.self_post_norm(self_out))

        cross_out = self.cross_attn(
            self.cross_pre_norm(x),
            memory=memory,
            src_mask=src_mask,
            enc_kv=enc_kv,
        )
        x = x + self.dropout(self.cross_post_norm(cross_out))

        ffn_out = self.ffn(self.ffn_pre_norm(x))
        x = x + self.dropout(self.ffn_post_norm(ffn_out))
        return x

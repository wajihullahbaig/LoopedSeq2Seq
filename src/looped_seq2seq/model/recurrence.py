"""Modern looped-transformer recurrence primitives (2025-2026 literature).

Includes:
- ``InputInjectionAdapter`` (Huginn / Geiping et al., NeurIPS 2025)
- ``RecurrentDepthModulator`` (RLD, 2026)
- ``InfiLoopResidual`` (InfiLoop, Li et al., 2026)
- ``AdaptiveExitGate`` + stick-breaking & KL objective (Ouro, Zhu et al., 2025/2026)
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from looped_seq2seq.model.norms import RMSNorm


class InputInjectionAdapter(nn.Module):
    """Anchor recurrent hidden states to the initial prelude representation ``x_0``."""

    def __init__(self, d_model: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.norm_state = RMSNorm(d_model, eps=eps)
        self.norm_anchor = RMSNorm(d_model, eps=eps)
        self.proj = nn.Linear(2 * d_model, d_model, bias=False)
        with torch.no_grad():
            eye = torch.eye(d_model)
            self.proj.weight.copy_(torch.cat((0.5 * eye, 0.5 * eye), dim=1))

    def forward(self, state: Tensor, anchor: Tensor) -> Tensor:
        fused = torch.cat((self.norm_state(state), self.norm_anchor(anchor)), dim=-1)
        return self.proj(fused)


class RecurrentDepthModulator(nn.Module):
    """Sinusoidal loop-step embedding driving AdaLN-zero FiLM modulation (RLD, 2026)."""

    def __init__(self, d_model: int, max_step_freq: float = 10000.0) -> None:
        super().__init__()
        if d_model % 2 != 0:
            raise ValueError(f"d_model must be even for sinusoidal modulation, got {d_model}")
        self.d_model = d_model
        self.max_step_freq = float(max_step_freq)
        half = d_model // 2
        freqs = torch.exp(
            -math.log(self.max_step_freq) * torch.arange(half, dtype=torch.float32) / half
        )
        self.register_buffer("freqs", freqs, persistent=False)
        self.mlp = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.SiLU(),
            nn.Linear(d_model, 2 * d_model),
        )
        # AdaLN-zero init: neutral identity modulation at step 0.
        nn.init.zeros_(self.mlp[-1].weight)
        nn.init.zeros_(self.mlp[-1].bias)

    def _step_embedding(self, step_idx: int, device: torch.device) -> Tensor:
        angles = float(step_idx) * self.freqs.to(device=device, dtype=torch.float32)
        return torch.cat((angles.sin(), angles.cos()), dim=-1)

    def forward(self, h: Tensor, step_idx: int) -> Tensor:
        emb = self._step_embedding(step_idx, device=h.device).to(dtype=h.dtype)
        scale, shift = self.mlp(emb).chunk(2, dim=-1)
        # Bounded scale prevents explosive amplification in FP16.
        scale = scale.clamp(-2.0, 2.0)
        return h * (1.0 + scale) + shift


class InfiLoopResidual(nn.Module):
    """O(1)-memory loop-native attention residual (InfiLoop, Li et al., 2026).

    Maintains the exact streaming convex combination in FP32:
        e_t     = exp(clamp(score(h_t), -6, 6))
        D_t     = beta * D_{t-1} + e_t
        gamma_t = e_t / D_t
        s_t     = (1 - gamma_t) * s_{t-1} + gamma_t * h_t
    """

    def __init__(self, d_model: int, init_beta: float = 0.85, eps: float = 1e-6) -> None:
        super().__init__()
        if not (0.05 < init_beta < 0.999):
            raise ValueError(f"init_beta must be in (0.05, 0.999), got {init_beta}")
        self.norm = RMSNorm(d_model, eps=eps)
        self.scorer = nn.Linear(d_model, 1, bias=True)
        nn.init.zeros_(self.scorer.weight)
        nn.init.zeros_(self.scorer.bias)
        init_logit = math.log(init_beta / (1.0 - init_beta))
        self.beta_logit = nn.Parameter(torch.tensor(init_logit, dtype=torch.float32))

    def init_state(self, x0: Tensor, init_d: float = 1.0) -> tuple[Tensor, Tensor]:
        """Return initial ``(s_0, D_0)`` accumulator state."""
        denom = torch.full(
            (x0.size(0), x0.size(1), 1),
            fill_value=float(init_d),
            device=x0.device,
            dtype=torch.float32,
        )
        return x0, denom

    @property
    def beta_value(self) -> float:
        with torch.no_grad():
            return float(torch.sigmoid(self.beta_logit.float()).clamp(0.05, 0.999).item())

    def step(self, s_prev: Tensor, d_prev: Tensor, h_t: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        """Advance streaming accumulator by one loop iteration strictly in FP32."""
        orig_dtype = h_t.dtype
        normed = self.norm(h_t)
        with torch.amp.autocast(device_type=h_t.device.type, enabled=False):
            beta = torch.sigmoid(self.beta_logit.float()).clamp(0.05, 0.999)
            score = self.scorer(normed.float()).clamp(-6.0, 6.0)
            e_t = torch.exp(score)
            d_next = (beta * d_prev.float() + e_t).clamp(min=1e-6, max=1e6)
            gamma_t = (e_t / d_next).clamp(0.0, 1.0)
            s_next = (1.0 - gamma_t) * s_prev.float() + gamma_t * h_t.float()
        return s_next.to(orig_dtype), d_next, gamma_t.mean().detach()


class AdaptiveExitGate(nn.Module):
    """Ouro-style conditional exit hazard gate computed per sequence in FP32."""

    def __init__(self, d_model: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.norm = RMSNorm(d_model, eps=eps)
        self.proj = nn.Linear(d_model, 1, bias=True)
        nn.init.zeros_(self.proj.weight)
        nn.init.zeros_(self.proj.bias)

    def forward(self, h: Tensor, mask: Tensor | None = None) -> Tensor:
        """Return per-sequence exit probability ``lambda_t`` of shape ``(B,)`` in FP32."""
        normed = self.norm(h)
        with torch.amp.autocast(device_type=h.device.type, enabled=False):
            normed_fp32 = normed.float()
            if mask is not None:
                weights = mask.float().unsqueeze(-1)
                denom = weights.sum(dim=1).clamp(min=1.0)
                pooled = (normed_fp32 * weights).sum(dim=1) / denom
            else:
                pooled = normed_fp32.mean(dim=1)
            logit = self.proj(pooled).squeeze(-1).clamp(-12.0, 12.0)
            return torch.sigmoid(logit).clamp(1e-5, 1.0 - 1e-5)


def compute_exit_distribution(lambdas: list[Tensor]) -> Tensor:
    """Compute stick-breaking exit probabilities ``p`` of shape ``(T, B)`` summing to 1.

    At step ``t < T - 1``: ``p_t = survival_t * lambda_t``.
    At the final step ``T - 1``: ``p_{T-1} = survival_{T-1}`` so ``sum_t p_t == 1``.
    """
    if not lambdas:
        raise ValueError("lambdas must be non-empty")
    num_steps = len(lambdas)
    survival = torch.ones_like(lambdas[0], dtype=torch.float32)
    probs: list[Tensor] = []
    for idx, lam in enumerate(lambdas):
        lam_fp32 = lam.float().clamp(1e-5, 1.0 - 1e-5)
        if idx == num_steps - 1:
            probs.append(survival)
        else:
            p_t = survival * lam_fp32
            probs.append(p_t)
            survival = (survival * (1.0 - lam_fp32)).clamp(min=0.0)
    return torch.stack(probs, dim=0)


def ouro_kl_to_uniform(exit_probs: Tensor, eps: float = 1e-8) -> tuple[Tensor, Tensor, Tensor]:
    """Compute Ouro KL divergence to uniform prior, entropy, and expected exit depth.

    Args:
        exit_probs: Tensor of shape ``(T, B)`` with columns summing to 1.

    Returns:
        Tuple ``(kl_loss, entropy, expected_depth)`` as FP32 scalar tensors.
    """
    num_steps = exit_probs.size(0)
    p = exit_probs.float().clamp(min=0.0)
    log_p = torch.log(p.clamp(min=eps))
    entropy_per_ex = -(p * log_p).sum(dim=0)
    kl_per_ex = (p * (log_p + math.log(float(num_steps)))).sum(dim=0).clamp(min=0.0)
    depths = torch.arange(1, num_steps + 1, device=p.device, dtype=torch.float32).unsqueeze(1)
    expected_depth_per_ex = (p * depths).sum(dim=0)
    return kl_per_ex.mean(), entropy_per_ex.mean(), expected_depth_per_ex.mean()


class CrossDepthMemoryRouter(nn.Module):
    """Novelty 1: Step-conditioned soft routing over encoder depth trajectory.

    Each decoder loop ``t`` computes FP32 softmax weights over
    ``(surface_memory, mid_memory, deep_memory)`` produced by the looped encoder.
    Initialized biased toward ``deep_memory`` (~79%) so early training matches
    standard encoder-decoder coupling while learning per-loop specialization.
    """

    def __init__(
        self,
        d_model: int,
        num_depths: int = 3,
        max_step_freq: float = 10000.0,
    ) -> None:
        super().__init__()
        if d_model % 2 != 0:
            raise ValueError(f"d_model must be even for sinusoidal routing, got {d_model}")
        if num_depths < 2:
            raise ValueError(f"num_depths must be >= 2, got {num_depths}")
        self.num_depths = num_depths
        half = d_model // 2
        freqs = torch.exp(
            -math.log(float(max_step_freq)) * torch.arange(half, dtype=torch.float32) / half
        )
        self.register_buffer("freqs", freqs, persistent=False)
        hidden = max(32, d_model // 4)
        self.mlp = nn.Sequential(
            nn.Linear(d_model, hidden),
            nn.SiLU(),
            nn.Linear(hidden, num_depths),
        )
        nn.init.zeros_(self.mlp[-1].weight)
        with torch.no_grad():
            bias = torch.zeros(num_depths, dtype=torch.float32)
            bias[-1] = 2.0
            self.mlp[-1].bias.copy_(bias)

    def _step_embedding(self, step_idx: int, device: torch.device) -> Tensor:
        angles = float(step_idx) * self.freqs.to(device=device, dtype=torch.float32)
        return torch.cat((angles.sin(), angles.cos()), dim=-1)

    def forward(
        self,
        memories: tuple[Tensor, ...],
        step_idx: int,
    ) -> tuple[Tensor, Tensor]:
        if len(memories) != self.num_depths:
            raise ValueError(f"Expected {self.num_depths} memories, got {len(memories)}")
        orig_dtype = memories[0].dtype
        emb = self._step_embedding(step_idx, device=memories[0].device).to(
            dtype=self.mlp[0].weight.dtype
        )
        with torch.amp.autocast(device_type=memories[0].device.type, enabled=False):
            logits = self.mlp(emb.float()).clamp(-10.0, 10.0)
            weights = F.softmax(logits, dim=-1)
            blended = torch.zeros_like(memories[0], dtype=torch.float32)
            for idx, mem in enumerate(memories):
                blended = blended + weights[idx] * mem.float()
        return blended.to(orig_dtype), weights.detach()


def compute_contraction_loss(
    deltas: list[Tensor],
    alpha: float = 0.95,
    eps: float = 1e-6,
) -> Tensor:
    """Novelty 2: Fixed-point contractive trajectory penalty on latent updates.

    Penalizes only expanding transitions where ``rms(Delta_t) > alpha * rms(Delta_{t-1})``
    in FP32, encouraging convergent latent trajectories and mitigating overthinking
    at extrapolated test-time loop counts.
    """
    if len(deltas) < 2:
        device = deltas[0].device if deltas else torch.device("cpu")
        return torch.zeros((), device=device, dtype=torch.float32)
    with torch.amp.autocast(device_type=deltas[0].device.type, enabled=False):
        rms_norms = [
            torch.sqrt(d.float().pow(2).mean(dim=-1) + eps) for d in deltas
        ]
        terms = [
            F.relu(rms_norms[i] - float(alpha) * rms_norms[i - 1]).pow(2).mean()
            for i in range(1, len(rms_norms))
        ]
        return torch.stack(terms).mean()


class StepLoRAAdapter(nn.Module):
    """Novelty 3: Zero-initialized per-loop low-rank adapter (LoRA-on-Loops).

    Breaks strict weight-tying rigidity across recurrent steps ``t`` with tiny
    parameter/VRAM overhead: each step ``t`` learns a specialized low-rank delta
    ``(RMSNorm(h) @ A_t) @ B_t`` initialized to exact identity (``B_t = 0``).
    Clamps ``step_idx`` to ``max_steps - 1`` so test-time extrapolation works cleanly.
    """

    def __init__(
        self,
        d_model: int,
        rank: int = 16,
        max_steps: int = 16,
        eps: float = 1e-6,
    ) -> None:
        super().__init__()
        self.d_model = int(d_model)
        self.rank = int(rank)
        self.max_steps = int(max_steps)
        self.norm = RMSNorm(d_model, eps=eps)
        self.A = nn.Parameter(torch.empty(self.max_steps, self.d_model, self.rank))
        self.B = nn.Parameter(torch.zeros(self.max_steps, self.rank, self.d_model))
        nn.init.normal_(self.A, mean=0.0, std=0.02)
        self.scale = 1.0 / math.sqrt(float(self.rank))

    def forward(self, h: Tensor, step_idx: int) -> Tensor:
        idx = max(0, min(int(step_idx), self.max_steps - 1))
        normed = self.norm(h)
        a_mat = self.A[idx].to(dtype=normed.dtype)
        b_mat = self.B[idx].to(dtype=normed.dtype)
        delta = (normed @ a_mat) @ b_mat
        return h + delta * self.scale

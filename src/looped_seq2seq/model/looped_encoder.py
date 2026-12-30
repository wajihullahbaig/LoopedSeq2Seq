"""Looped Transformer Encoder: Prelude -> Shared Recurrent Core (T loops) -> Coda."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

import torch
import torch.nn as nn
from torch import Tensor
from torch.utils.checkpoint import checkpoint

from looped_seq2seq.config import ModelConfig
from looped_seq2seq.model.layers import SandwichEncoderBlock
from looped_seq2seq.model.norms import RMSNorm, soft_l2_update_clip
from looped_seq2seq.model.recurrence import (
    AdaptiveExitGate,
    InfiLoopResidual,
    InputInjectionAdapter,
    RecurrentDepthModulator,
    StepLoRAAdapter,
    compute_contraction_loss,
    compute_exit_distribution,
    ouro_kl_to_uniform,
)
from looped_seq2seq.model.rope import RotaryEmbedding


@dataclass
class EncoderOutput:
    """Outputs and loop telemetry from a LoopedTransformerEncoder forward pass."""

    memory: Tensor
    surface_memory: Optional[Tensor] = None
    mid_memory: Optional[Tensor] = None
    contraction_loss: Optional[Tensor] = None
    loop_delta_norms: list[float] = field(default_factory=list)
    mean_gamma: Optional[float] = None
    exit_probs: Optional[Tensor] = None
    expected_depth: float = 0.0
    loops_executed: int = 0
    max_activation_abs: float = 0.0


class LoopedTransformerEncoder(nn.Module):
    """Bidirectional encoder with weight-shared recurrent core and stability primitives."""

    def __init__(self, config: ModelConfig, embedding: nn.Embedding) -> None:
        super().__init__()
        self.config = config
        self.loop_cfg = config.encoder_loop
        self.embedding = embedding
        self.embed_norm = RMSNorm(config.d_model, eps=config.rms_norm_eps)
        self.embed_dropout = nn.Dropout(config.dropout)
        self.rope = RotaryEmbedding(
            head_dim=config.d_model // config.n_heads,
            max_seq_len=config.max_seq_len,
            theta=config.rope_theta,
        )

        eff_depth = (
            self.loop_cfg.num_prelude_layers
            + self.loop_cfg.num_core_layers * self.loop_cfg.eval_loops
            + self.loop_cfg.num_coda_layers
        )
        self.prelude = nn.ModuleList(
            [
                SandwichEncoderBlock(
                    d_model=config.d_model,
                    n_heads=config.n_heads,
                    n_kv_heads=config.n_kv_heads,
                    d_ff=config.d_ff,
                    dropout=config.dropout,
                    use_qk_norm=config.use_qk_norm,
                    eps=config.rms_norm_eps,
                    effective_depth=eff_depth,
                )
                for _ in range(self.loop_cfg.num_prelude_layers)
            ]
        )
        self.core = nn.ModuleList(
            [
                SandwichEncoderBlock(
                    d_model=config.d_model,
                    n_heads=config.n_heads,
                    n_kv_heads=config.n_kv_heads,
                    d_ff=config.d_ff,
                    dropout=config.dropout,
                    use_qk_norm=config.use_qk_norm,
                    eps=config.rms_norm_eps,
                    effective_depth=eff_depth,
                )
                for _ in range(self.loop_cfg.num_core_layers)
            ]
        )
        self.coda = nn.ModuleList(
            [
                SandwichEncoderBlock(
                    d_model=config.d_model,
                    n_heads=config.n_heads,
                    n_kv_heads=config.n_kv_heads,
                    d_ff=config.d_ff,
                    dropout=config.dropout,
                    use_qk_norm=config.use_qk_norm,
                    eps=config.rms_norm_eps,
                    effective_depth=eff_depth,
                )
                for _ in range(self.loop_cfg.num_coda_layers)
            ]
        )
        self.final_norm = RMSNorm(config.d_model, eps=config.rms_norm_eps)

        self.input_adapter = (
            InputInjectionAdapter(config.d_model, eps=config.rms_norm_eps)
            if self.loop_cfg.use_input_injection
            else None
        )
        self.depth_modulator = (
            RecurrentDepthModulator(config.d_model)
            if self.loop_cfg.use_depth_modulator
            else None
        )
        self.infiloop = (
            InfiLoopResidual(
                config.d_model,
                init_beta=config.infiloop_init_beta,
                eps=config.rms_norm_eps,
            )
            if self.loop_cfg.residual_mode == "infiloop"
            else None
        )
        self.exit_gate = (
            AdaptiveExitGate(config.d_model, eps=config.rms_norm_eps)
            if self.loop_cfg.use_exit_gate
            else None
        )
        self.loop_lora = (
            StepLoRAAdapter(
                d_model=config.d_model,
                rank=config.loop_lora_rank,
                max_steps=config.loop_lora_max_steps,
                eps=config.rms_norm_eps,
            )
            if config.use_loop_lora
            else None
        )

    def _core_step_carry(
        self,
        state: Tensor,
        anchor: Tensor,
        step_idx: int,
        mask: Optional[Tensor],
    ) -> Tensor:
        h = self.input_adapter(state, anchor) if self.input_adapter is not None else state
        if self.depth_modulator is not None:
            h = self.depth_modulator(h, step_idx)
        for block in self.core:
            h = block(h, rope=self.rope, mask=mask)
        if self.loop_lora is not None:
            h = self.loop_lora(h, step_idx)
        delta = soft_l2_update_clip(h - state, self.loop_cfg.update_clip_norm)
        next_state = state + delta
        if mask is not None:
            next_state = next_state * mask.unsqueeze(-1).to(dtype=next_state.dtype)
        return next_state

    def _core_step_infiloop(
        self,
        state: Tensor,
        denom: Tensor,
        anchor: Tensor,
        step_idx: int,
        mask: Optional[Tensor],
    ) -> tuple[Tensor, Tensor, Tensor]:
        assert self.infiloop is not None
        h = self.input_adapter(state, anchor) if self.input_adapter is not None else state
        if self.depth_modulator is not None:
            h = self.depth_modulator(h, step_idx)
        for block in self.core:
            h = block(h, rope=self.rope, mask=mask)
        if self.loop_lora is not None:
            h = self.loop_lora(h, step_idx)
        delta = soft_l2_update_clip(h - state, self.loop_cfg.update_clip_norm)
        proposal = state + delta
        next_state, next_denom, mean_gamma = self.infiloop.step(state, denom, proposal)
        if mask is not None:
            next_state = next_state * mask.unsqueeze(-1).to(dtype=next_state.dtype)
        return next_state, next_denom, mean_gamma

    def forward(
        self,
        src_ids: Tensor,
        src_mask: Optional[Tensor] = None,
        num_loops: Optional[int] = None,
        early_exit: bool = False,
    ) -> EncoderOutput:
        loops = self.loop_cfg.eval_loops if num_loops is None else int(num_loops)
        if loops < 1:
            raise ValueError(f"num_loops must be >= 1, got {loops}")

        if src_mask is None:
            src_mask = src_ids != self.config.pad_token_id
        else:
            src_mask = src_mask.to(dtype=torch.bool)

        x = self.embed_dropout(self.embed_norm(self.embedding(src_ids)))
        x = x * src_mask.unsqueeze(-1).to(dtype=x.dtype)

        for block in self.prelude:
            x = block(x, rope=self.rope, mask=src_mask)
        x = x * src_mask.unsqueeze(-1).to(dtype=x.dtype)

        anchor = x
        state = x
        denom: Optional[Tensor] = None
        if self.infiloop is not None:
            state, denom = self.infiloop.init_state(anchor)

        bptt_start = max(0, loops - self.loop_cfg.bptt_steps) if self.training else loops
        use_ckpt = self.training and self.loop_cfg.gradient_checkpointing

        delta_norms: list[float] = []
        gammas: list[float] = []
        exit_lambdas: list[Tensor] = []
        bptt_deltas: list[Tensor] = []
        need_contraction = self.training and self.config.trajectory_contraction_weight > 0.0
        mid_loop_idx = (loops - 1) // 2
        surface_memory: Optional[Tensor] = None
        mid_memory: Optional[Tensor] = None
        if self.config.use_cross_memory_router:
            surface_memory = self.final_norm(anchor) * src_mask.unsqueeze(-1).to(dtype=anchor.dtype)

        cum_exit = torch.zeros(src_ids.size(0), device=src_ids.device, dtype=torch.float32)
        survival = torch.ones(src_ids.size(0), device=src_ids.device, dtype=torch.float32)
        max_abs = float(x.detach().abs().max().item()) if x.numel() > 0 else 0.0
        loops_executed = 0

        for t in range(loops):
            prev_state = state
            prev_state_det = state.detach()
            in_bptt = self.training and t >= bptt_start
            if self.training and t == bptt_start and bptt_start > 0:
                if use_ckpt and src_ids.device.type == "cuda":
                    torch.clear_autocast_cache()
                state = state.detach()
                prev_state = state
                if denom is not None:
                    denom = denom.detach()

            if self.infiloop is not None:
                assert denom is not None
                if self.training and not in_bptt:
                    with torch.no_grad():
                        state, denom, g_mean = self._core_step_infiloop(
                            state, denom, anchor, t, src_mask
                        )
                elif use_ckpt:
                    state, denom, g_mean = checkpoint(
                        self._core_step_infiloop,
                        state,
                        denom,
                        anchor,
                        t,
                        src_mask,
                        use_reentrant=False,
                    )
                else:
                    state, denom, g_mean = self._core_step_infiloop(
                        state, denom, anchor, t, src_mask
                    )
                gammas.append(float(g_mean.item()))
            else:
                if self.training and not in_bptt:
                    with torch.no_grad():
                        state = self._core_step_carry(state, anchor, t, src_mask)
                elif use_ckpt:
                    state = checkpoint(
                        self._core_step_carry,
                        state,
                        anchor,
                        t,
                        src_mask,
                        use_reentrant=False,
                    )
                else:
                    state = self._core_step_carry(state, anchor, t, src_mask)

            loops_executed = t + 1
            if need_contraction and in_bptt:
                bptt_deltas.append(state - prev_state)
            if self.config.use_cross_memory_router and t == mid_loop_idx:
                mid_memory = self.final_norm(state) * src_mask.unsqueeze(-1).to(dtype=state.dtype)

            with torch.no_grad():
                diff = state.detach().float() - prev_state_det.float()
                rel_delta = (
                    diff.norm(dim=-1).mean() / (prev_state_det.float().norm(dim=-1).mean() + 1e-6)
                )
                delta_norms.append(float(rel_delta.item()))
                cur_max = float(state.detach().abs().max().item()) if state.numel() > 0 else 0.0
                if cur_max > max_abs:
                    max_abs = cur_max

            if self.exit_gate is not None:
                lam_t = self.exit_gate(state, mask=src_mask)
                exit_lambdas.append(lam_t)
                if early_exit and not self.training:
                    p_t = survival * lam_t
                    cum_exit = cum_exit + p_t
                    survival = survival * (1.0 - lam_t)
                    if bool((cum_exit >= self.loop_cfg.exit_threshold).all().item()):
                        break

        memory = state
        for block in self.coda:
            memory = block(memory, rope=self.rope, mask=src_mask)
        memory = self.final_norm(memory)
        memory = memory * src_mask.unsqueeze(-1).to(dtype=memory.dtype)
        if self.config.use_cross_memory_router and mid_memory is None:
            mid_memory = memory

        contraction_loss: Optional[Tensor] = None
        if need_contraction and len(bptt_deltas) >= 2:
            contraction_loss = compute_contraction_loss(
                bptt_deltas, alpha=self.config.trajectory_contraction_alpha
            )

        exit_probs: Optional[Tensor] = None
        expected_depth = float(loops_executed)
        if exit_lambdas:
            exit_probs = compute_exit_distribution(exit_lambdas)
            _, _, exp_d = ouro_kl_to_uniform(exit_probs)
            expected_depth = float(exp_d.detach().item())

        return EncoderOutput(
            memory=memory,
            surface_memory=surface_memory,
            mid_memory=mid_memory,
            contraction_loss=contraction_loss,
            loop_delta_norms=delta_norms,
            mean_gamma=(sum(gammas) / len(gammas)) if gammas else None,
            exit_probs=exit_probs,
            expected_depth=expected_depth,
            loops_executed=loops_executed,
            max_activation_abs=max_abs,
        )

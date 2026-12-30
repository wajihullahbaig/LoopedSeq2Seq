"""Looped Transformer Decoder: Prelude -> Shared Recurrent Core (T loops) -> Coda."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

import torch
import torch.nn as nn
from torch import Tensor
from torch.utils.checkpoint import checkpoint

from looped_seq2seq.config import ModelConfig
from looped_seq2seq.model.layers import KVCache, SandwichDecoderBlock
from looped_seq2seq.model.norms import RMSNorm, soft_l2_update_clip
from looped_seq2seq.model.recurrence import (
    AdaptiveExitGate,
    CrossDepthMemoryRouter,
    InfiLoopResidual,
    InputInjectionAdapter,
    RecurrentDepthModulator,
    StepLoRAAdapter,
    compute_contraction_loss,
)
from looped_seq2seq.model.rope import RotaryEmbedding


@dataclass
class DecoderOutput:
    """Outputs and loop states (pre-LM-head) from a LoopedTransformerDecoder forward pass."""

    hidden_states: Tensor
    loop_states: list[Tensor] = field(default_factory=list)
    exit_lambdas: list[Tensor] = field(default_factory=list)
    loop_delta_norms: list[float] = field(default_factory=list)
    mean_gamma: Optional[float] = None
    cross_router_weights: Optional[list[float]] = None
    contraction_loss: Optional[Tensor] = None
    loops_executed: int = 0
    max_activation_abs: float = 0.0


class LoopedTransformerDecoder(nn.Module):
    """Causal cross-attention decoder with weight-shared recurrent core & cached enc K/V."""

    def __init__(self, config: ModelConfig, embedding: nn.Embedding) -> None:
        super().__init__()
        self.config = config
        self.loop_cfg = config.decoder_loop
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
                SandwichDecoderBlock(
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
                SandwichDecoderBlock(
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
                SandwichDecoderBlock(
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
        self.cross_memory_router = (
            CrossDepthMemoryRouter(config.d_model, num_depths=3)
            if config.use_cross_memory_router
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

    def _run_core_blocks(
        self,
        h: Tensor,
        memory: Tensor,
        tgt_mask: Optional[Tensor],
        src_mask: Optional[Tensor],
        core_enc_kv: Optional[list[KVCache]],
    ) -> Tensor:
        if core_enc_kv is None:
            for block in self.core:
                h = block(
                    h,
                    rope=self.rope,
                    memory=memory,
                    tgt_mask=tgt_mask,
                    src_mask=src_mask,
                    enc_kv=None,
                )
        else:
            for block, enc_kv in zip(self.core, core_enc_kv):
                h = block(
                    h,
                    rope=self.rope,
                    memory=memory,
                    tgt_mask=tgt_mask,
                    src_mask=src_mask,
                    enc_kv=enc_kv,
                )
        return h

    def _core_step_carry(
        self,
        state: Tensor,
        anchor: Tensor,
        step_idx: int,
        memory: Tensor,
        tgt_mask: Optional[Tensor],
        src_mask: Optional[Tensor],
        *core_kv_flat: Tensor,
    ) -> Tensor:
        core_enc_kv: Optional[list[KVCache]] = (
            [(core_kv_flat[2 * i], core_kv_flat[2 * i + 1]) for i in range(len(self.core))]
            if core_kv_flat
            else None
        )
        h = self.input_adapter(state, anchor) if self.input_adapter is not None else state
        if self.depth_modulator is not None:
            h = self.depth_modulator(h, step_idx)
        h = self._run_core_blocks(h, memory, tgt_mask, src_mask, core_enc_kv)
        if self.loop_lora is not None:
            h = self.loop_lora(h, step_idx)
        delta = soft_l2_update_clip(h - state, self.loop_cfg.update_clip_norm)
        next_state = state + delta
        if tgt_mask is not None:
            next_state = next_state * tgt_mask.unsqueeze(-1).to(dtype=next_state.dtype)
        return next_state

    def _core_step_infiloop(
        self,
        state: Tensor,
        denom: Tensor,
        anchor: Tensor,
        step_idx: int,
        memory: Tensor,
        tgt_mask: Optional[Tensor],
        src_mask: Optional[Tensor],
        *core_kv_flat: Tensor,
    ) -> tuple[Tensor, Tensor, Tensor]:
        assert self.infiloop is not None
        core_enc_kv: Optional[list[KVCache]] = (
            [(core_kv_flat[2 * i], core_kv_flat[2 * i + 1]) for i in range(len(self.core))]
            if core_kv_flat
            else None
        )
        h = self.input_adapter(state, anchor) if self.input_adapter is not None else state
        if self.depth_modulator is not None:
            h = self.depth_modulator(h, step_idx)
        h = self._run_core_blocks(h, memory, tgt_mask, src_mask, core_enc_kv)
        if self.loop_lora is not None:
            h = self.loop_lora(h, step_idx)
        delta = soft_l2_update_clip(h - state, self.loop_cfg.update_clip_norm)
        proposal = state + delta
        next_state, next_denom, mean_gamma = self.infiloop.step(state, denom, proposal)
        if tgt_mask is not None:
            next_state = next_state * tgt_mask.unsqueeze(-1).to(dtype=next_state.dtype)
        return next_state, next_denom, mean_gamma

    def run_coda(
        self,
        state: Tensor,
        memory: Tensor,
        tgt_mask: Optional[Tensor],
        src_mask: Optional[Tensor],
        coda_enc_kv: Optional[list[KVCache]] = None,
    ) -> Tensor:
        """Apply coda layers and final RMSNorm to a recurrent hidden state."""
        h = state
        if coda_enc_kv is None:
            coda_enc_kv = [block.project_memory(memory) for block in self.coda]
        for block, enc_kv in zip(self.coda, coda_enc_kv):
            h = block(
                h,
                rope=self.rope,
                memory=memory,
                tgt_mask=tgt_mask,
                src_mask=src_mask,
                enc_kv=enc_kv,
            )
        h = self.final_norm(h)
        if tgt_mask is not None:
            h = h * tgt_mask.unsqueeze(-1).to(dtype=h.dtype)
        return h

    def forward(
        self,
        tgt_ids: Tensor,
        memory: Tensor,
        tgt_mask: Optional[Tensor] = None,
        src_mask: Optional[Tensor] = None,
        num_loops: Optional[int] = None,
        early_exit: bool = False,
        collect_loop_states: bool = True,
        memory_bank: Optional[tuple[Tensor, Tensor, Tensor]] = None,
    ) -> DecoderOutput:
        loops = self.loop_cfg.eval_loops if num_loops is None else int(num_loops)
        if loops < 1:
            raise ValueError(f"num_loops must be >= 1, got {loops}")

        if tgt_mask is None:
            tgt_mask = tgt_ids != self.config.pad_token_id
        else:
            tgt_mask = tgt_mask.to(dtype=torch.bool)
        if src_mask is not None:
            src_mask = src_mask.to(dtype=torch.bool)

        x = self.embed_dropout(self.embed_norm(self.embedding(tgt_ids)))
        x = x * tgt_mask.unsqueeze(-1).to(dtype=x.dtype)

        for block in self.prelude:
            x = block(x, rope=self.rope, memory=memory, tgt_mask=tgt_mask, src_mask=src_mask)
        x = x * tgt_mask.unsqueeze(-1).to(dtype=x.dtype)

        use_router = self.cross_memory_router is not None and memory_bank is not None
        # When cross-depth router is disabled, precompute encoder K/V once across all T loops.
        core_kv_flat: list[Tensor] = []
        if not use_router:
            core_enc_kv = [block.project_memory(memory) for block in self.core]
            for k_mem, v_mem in core_enc_kv:
                core_kv_flat.append(k_mem)
                core_kv_flat.append(v_mem)
        coda_enc_kv = [block.project_memory(memory) for block in self.coda]

        anchor = x
        state = x
        denom: Optional[Tensor] = None
        if self.infiloop is not None:
            state, denom = self.infiloop.init_state(anchor)

        bptt_start = max(0, loops - self.loop_cfg.bptt_steps) if self.training else loops
        use_ckpt = self.training and self.loop_cfg.gradient_checkpointing

        delta_norms: list[float] = []
        gammas: list[float] = []
        router_w_list: list[Tensor] = []
        bptt_deltas: list[Tensor] = []
        need_contraction = self.training and self.config.trajectory_contraction_weight > 0.0
        loop_states: list[Tensor] = []
        exit_lambdas: list[Tensor] = []
        cum_exit = torch.zeros(tgt_ids.size(0), device=tgt_ids.device, dtype=torch.float32)
        survival = torch.ones(tgt_ids.size(0), device=tgt_ids.device, dtype=torch.float32)
        max_abs = float(x.detach().abs().max().item()) if x.numel() > 0 else 0.0
        loops_executed = 0

        for t in range(loops):
            prev_state = state
            prev_state_det = state.detach()
            in_bptt = self.training and t >= bptt_start
            if self.training and t == bptt_start and bptt_start > 0:
                if use_ckpt and tgt_ids.device.type == "cuda":
                    torch.clear_autocast_cache()
                state = state.detach()
                prev_state = state
                if denom is not None:
                    denom = denom.detach()

            if use_router:
                assert self.cross_memory_router is not None and memory_bank is not None
                if self.training and not in_bptt:
                    with torch.no_grad():
                        step_memory, w_t = self.cross_memory_router(memory_bank, step_idx=t)
                else:
                    step_memory, w_t = self.cross_memory_router(memory_bank, step_idx=t)
                router_w_list.append(w_t)
            else:
                step_memory = memory

            if self.infiloop is not None:
                assert denom is not None
                if self.training and not in_bptt:
                    with torch.no_grad():
                        state, denom, g_mean = self._core_step_infiloop(
                            state, denom, anchor, t, step_memory, tgt_mask, src_mask, *core_kv_flat
                        )
                elif use_ckpt:
                    state, denom, g_mean = checkpoint(
                        self._core_step_infiloop,
                        state,
                        denom,
                        anchor,
                        t,
                        step_memory,
                        tgt_mask,
                        src_mask,
                        *core_kv_flat,
                        use_reentrant=False,
                    )
                else:
                    state, denom, g_mean = self._core_step_infiloop(
                        state, denom, anchor, t, step_memory, tgt_mask, src_mask, *core_kv_flat
                    )
                gammas.append(float(g_mean.item()))
            else:
                if self.training and not in_bptt:
                    with torch.no_grad():
                        state = self._core_step_carry(
                            state, anchor, t, step_memory, tgt_mask, src_mask, *core_kv_flat
                        )
                elif use_ckpt:
                    state = checkpoint(
                        self._core_step_carry,
                        state,
                        anchor,
                        t,
                        step_memory,
                        tgt_mask,
                        src_mask,
                        *core_kv_flat,
                        use_reentrant=False,
                    )
                else:
                    state = self._core_step_carry(
                        state, anchor, t, step_memory, tgt_mask, src_mask, *core_kv_flat
                    )

            loops_executed = t + 1
            if need_contraction and in_bptt:
                bptt_deltas.append(state - prev_state)

            with torch.no_grad():
                diff = state.detach().float() - prev_state_det.float()
                rel_delta = (
                    diff.norm(dim=-1).mean() / (prev_state_det.float().norm(dim=-1).mean() + 1e-6)
                )
                delta_norms.append(float(rel_delta.item()))
                cur_max = float(state.detach().abs().max().item()) if state.numel() > 0 else 0.0
                if cur_max > max_abs:
                    max_abs = cur_max

            should_record = collect_loop_states and (not self.training or in_bptt)
            if should_record and self.exit_gate is not None:
                lam_t = self.exit_gate(state, mask=tgt_mask)
                exit_lambdas.append(lam_t)
                loop_states.append(state)
                if early_exit and not self.training:
                    p_t = survival * lam_t
                    cum_exit = cum_exit + p_t
                    survival = survival * (1.0 - lam_t)
                    if bool((cum_exit >= self.loop_cfg.exit_threshold).all().item()):
                        break
            elif early_exit and not self.training and self.exit_gate is not None:
                lam_t = self.exit_gate(state, mask=tgt_mask)
                p_t = survival * lam_t
                cum_exit = cum_exit + p_t
                survival = survival * (1.0 - lam_t)
                if bool((cum_exit >= self.loop_cfg.exit_threshold).all().item()):
                    break

        hidden_final = self.run_coda(
            state, memory=memory, tgt_mask=tgt_mask, src_mask=src_mask, coda_enc_kv=coda_enc_kv
        )
        mean_router_w: Optional[list[float]] = None
        if router_w_list:
            stacked = torch.stack(router_w_list, dim=0).mean(dim=0)
            mean_router_w = [float(v) for v in stacked.tolist()]

        contraction_loss: Optional[Tensor] = None
        if need_contraction and len(bptt_deltas) >= 2:
            contraction_loss = compute_contraction_loss(
                bptt_deltas, alpha=self.config.trajectory_contraction_alpha
            )

        return DecoderOutput(
            hidden_states=hidden_final,
            loop_states=loop_states,
            exit_lambdas=exit_lambdas,
            loop_delta_norms=delta_norms,
            mean_gamma=(sum(gammas) / len(gammas)) if gammas else None,
            cross_router_weights=mean_router_w,
            contraction_loss=contraction_loss,
            loops_executed=loops_executed,
            max_activation_abs=max_abs,
        )

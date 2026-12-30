"""Top-level Dual-Looped Sequence-to-Sequence Transformer model."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from looped_seq2seq.config import ModelConfig
from looped_seq2seq.model.looped_decoder import DecoderOutput, LoopedTransformerDecoder
from looped_seq2seq.model.looped_encoder import EncoderOutput, LoopedTransformerEncoder
from looped_seq2seq.model.recurrence import compute_exit_distribution, ouro_kl_to_uniform


@dataclass
class Seq2SeqForwardOutput:
    """Outputs and rich loop telemetry from a dual-looped Seq2Seq forward pass."""

    loss: Optional[Tensor]
    final_ce_loss: Optional[Tensor]
    exit_kl_loss: Optional[Tensor]
    logits: Tensor
    loss_by_loop: list[float] = field(default_factory=list)
    enc_output: Optional[EncoderOutput] = None
    dec_output: Optional[DecoderOutput] = None
    exit_expected_depth: float = 0.0
    exit_entropy: float = 0.0
    contraction_loss: Optional[Tensor] = None
    cross_router_weights: Optional[list[float]] = None
    max_activation_abs: float = 0.0
    mlm_loss: Optional[Tensor] = None
    mlm_acc: float = 0.0


class LoopedSeq2SeqModel(nn.Module):
    """Sequence-to-Sequence Transformer with looped Encoder and looped Decoder."""

    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        config.validate()
        self.config = config
        self.embedding = nn.Embedding(
            num_embeddings=config.vocab_size,
            embedding_dim=config.d_model,
            padding_idx=config.pad_token_id,
        )
        nn.init.normal_(self.embedding.weight, mean=0.0, std=0.02)
        with torch.no_grad():
            self.embedding.weight[config.pad_token_id].zero_()

        self.encoder = LoopedTransformerEncoder(config=config, embedding=self.embedding)
        self.decoder = LoopedTransformerDecoder(config=config, embedding=self.embedding)
        self.lm_head = nn.Linear(config.d_model, config.vocab_size, bias=False)
        if config.tie_embeddings:
            self.lm_head.weight = self.embedding.weight
        else:
            nn.init.normal_(self.lm_head.weight, mean=0.0, std=0.02)

    def _project_logits_fp32(self, hidden: Tensor) -> Tensor:
        """Project hidden states to vocabulary logits in FP32 with optional soft-capping."""
        logits = self.lm_head(hidden).float()
        cap = self.config.logit_soft_cap
        if cap > 0.0:
            logits = cap * torch.tanh(logits / cap)
        return logits

    def _streaming_ce_loss(
        self,
        logits_fp32: Tensor,
        labels: Tensor,
        label_smoothing: float,
    ) -> Tensor:
        if not bool((labels != -100).any().item()):
            return logits_fp32.sum() * 0.0
        vocab_size = logits_fp32.size(-1)
        return F.cross_entropy(
            logits_fp32.reshape(-1, vocab_size),
            labels.reshape(-1),
            ignore_index=-100,
            label_smoothing=label_smoothing,
        )

    def _streaming_ce_per_example(
        self,
        logits_fp32: Tensor,
        labels: Tensor,
        label_smoothing: float,
    ) -> Tensor:
        batch_size, seq_len, vocab_size = logits_fp32.shape
        per_tok = F.cross_entropy(
            logits_fp32.reshape(-1, vocab_size),
            labels.reshape(-1),
            ignore_index=-100,
            label_smoothing=label_smoothing,
            reduction="none",
        ).view(batch_size, seq_len)
        valid = (labels != -100).float()
        denom = valid.sum(dim=1).clamp(min=1.0)
        return (per_tok * valid).sum(dim=1) / denom

    def forward(
        self,
        src_ids: Tensor,
        tgt_ids: Tensor,
        src_mask: Optional[Tensor] = None,
        tgt_mask: Optional[Tensor] = None,
        labels: Optional[Tensor] = None,
        enc_loops: Optional[int] = None,
        dec_loops: Optional[int] = None,
        early_exit: bool = False,
        label_smoothing: float = 0.0,
        mlm_labels: Optional[Tensor] = None,
        mlm_loss_weight: float = 0.0,
    ) -> Seq2SeqForwardOutput:
        if src_mask is None:
            src_mask = src_ids != self.config.pad_token_id
        else:
            src_mask = src_mask.to(dtype=torch.bool)
        if tgt_mask is None:
            tgt_mask = tgt_ids != self.config.pad_token_id
        else:
            tgt_mask = tgt_mask.to(dtype=torch.bool)

        enc_out = self.encoder(
            src_ids=src_ids,
            src_mask=src_mask,
            num_loops=enc_loops,
            early_exit=early_exit,
        )
        supervise_loops = (
            labels is not None
            and self.config.decoder_loop.use_exit_gate
            and self.training
        )
        memory_bank = None
        if (
            self.config.use_cross_memory_router
            and enc_out.surface_memory is not None
            and enc_out.mid_memory is not None
        ):
            memory_bank = (enc_out.surface_memory, enc_out.mid_memory, enc_out.memory)

        dec_out = self.decoder(
            tgt_ids=tgt_ids,
            memory=enc_out.memory,
            tgt_mask=tgt_mask,
            src_mask=src_mask,
            num_loops=dec_loops,
            early_exit=early_exit,
            collect_loop_states=self.config.decoder_loop.use_exit_gate,
            memory_bank=memory_bank,
        )

        # Compute final-loop logits in FP32 (soft-capped).
        final_logits = self._project_logits_fp32(dec_out.hidden_states)

        loss: Optional[Tensor] = None
        final_ce: Optional[Tensor] = None
        exit_kl: Optional[Tensor] = None
        loss_by_loop: list[float] = []
        exit_expected_depth = float(dec_out.loops_executed)
        exit_entropy = 0.0

        if labels is not None:
            has_multi_ouro = (
                len(dec_out.loop_states) > 1
                and len(dec_out.exit_lambdas) == len(dec_out.loop_states)
                and self.config.decoder_loop.use_exit_gate
            )
            if has_multi_ouro and supervise_loops:
                # Stream per-loop CE strictly in FP32 so T copies of (B, L, V) never coexist.
                exit_probs = compute_exit_distribution(dec_out.exit_lambdas)  # (K, B)
                kl_loss, ent_loss, exp_depth = ouro_kl_to_uniform(exit_probs)
                exit_kl = kl_loss
                exit_entropy = float(ent_loss.detach().item())
                exit_expected_depth = float(exp_depth.detach().item())

                coda_enc_kv = [block.project_memory(enc_out.memory) for block in self.decoder.coda]
                weighted_ce = torch.zeros((), device=final_logits.device, dtype=torch.float32)
                n_sup = len(dec_out.loop_states)
                for idx in range(n_sup):
                    if idx == n_sup - 1:
                        logits_t = final_logits
                    else:
                        h_t = self.decoder.run_coda(
                            dec_out.loop_states[idx],
                            memory=enc_out.memory,
                            tgt_mask=tgt_mask,
                            src_mask=src_mask,
                            coda_enc_kv=coda_enc_kv,
                        )
                        logits_t = self._project_logits_fp32(h_t)
                    ce_vec = self._streaming_ce_per_example(logits_t, labels, label_smoothing)
                    loss_by_loop.append(float(ce_vec.detach().mean().item()))
                    weighted_ce = weighted_ce + (exit_probs[idx] * ce_vec).mean()
                    if idx < n_sup - 1:
                        del logits_t

                final_ce = self._streaming_ce_loss(final_logits, labels, label_smoothing)
                loss = weighted_ce + self.config.decoder_loop.exit_kl_weight * kl_loss
            else:
                final_ce = self._streaming_ce_loss(final_logits, labels, label_smoothing)
                loss = final_ce
                loss_by_loop.append(float(final_ce.detach().item()))
                if dec_out.exit_lambdas:
                    exit_probs = compute_exit_distribution(dec_out.exit_lambdas)
                    _, ent_loss, exp_depth = ouro_kl_to_uniform(exit_probs)
                    exit_entropy = float(ent_loss.detach().item())
                    exit_expected_depth = float(exp_depth.detach().item())

        total_contraction: Optional[Tensor] = None
        if labels is not None and self.config.trajectory_contraction_weight > 0.0:
            c_terms = [
                t for t in (enc_out.contraction_loss, dec_out.contraction_loss) if t is not None
            ]
            if c_terms:
                total_contraction = torch.stack(c_terms).sum()
                assert loss is not None
                loss = loss + self.config.trajectory_contraction_weight * total_contraction

        mlm_loss: Optional[Tensor] = None
        mlm_acc = 0.0
        if mlm_labels is not None and mlm_loss_weight > 0.0:
            mask_pos = mlm_labels != -100
            if bool(mask_pos.any().item()):
                # Project only masked encoder positions to keep extra VRAM negligible.
                mlm_hidden = enc_out.memory[mask_pos]
                mlm_logits = self._project_logits_fp32(mlm_hidden)
                mlm_targets = mlm_labels[mask_pos]
                mlm_loss = F.cross_entropy(
                    mlm_logits,
                    mlm_targets,
                    label_smoothing=label_smoothing,
                )
                mlm_acc = float((mlm_logits.argmax(dim=-1) == mlm_targets).float().mean().item())
                if loss is not None:
                    loss = loss + float(mlm_loss_weight) * mlm_loss
                else:
                    loss = float(mlm_loss_weight) * mlm_loss

        max_act = max(enc_out.max_activation_abs, dec_out.max_activation_abs)
        return Seq2SeqForwardOutput(
            loss=loss,
            final_ce_loss=final_ce,
            exit_kl_loss=exit_kl,
            logits=final_logits,
            loss_by_loop=loss_by_loop,
            enc_output=enc_out,
            dec_output=dec_out,
            exit_expected_depth=exit_expected_depth,
            exit_entropy=exit_entropy,
            contraction_loss=total_contraction,
            cross_router_weights=dec_out.cross_router_weights,
            max_activation_abs=max_act,
            mlm_loss=mlm_loss,
            mlm_acc=mlm_acc,
        )

    @torch.inference_mode()
    def generate(
        self,
        src_ids: Tensor,
        src_mask: Optional[Tensor] = None,
        max_new_tokens: int = 64,
        enc_loops: Optional[int] = None,
        dec_loops: Optional[int] = None,
        temperature: float = 0.0,
        top_p: float = 1.0,
        early_exit: bool = False,
        repetition_penalty: float = 1.0,
        no_repeat_ngram_size: int = 0,
    ) -> Tensor:
        """Autoregressively decode sequences with arbitrary test-time encoder/decoder loops."""
        was_training = self.training
        self.eval()
        try:
            if src_mask is None:
                src_mask = src_ids != self.config.pad_token_id
            else:
                src_mask = src_mask.to(dtype=torch.bool)

            enc_out = self.encoder(
                src_ids=src_ids,
                src_mask=src_mask,
                num_loops=enc_loops,
                early_exit=early_exit,
            )

            batch_size = src_ids.size(0)
            device = src_ids.device
            generated = torch.full(
                (batch_size, 1),
                fill_value=self.config.bos_token_id,
                device=device,
                dtype=torch.long,
            )
            finished = torch.zeros(batch_size, device=device, dtype=torch.bool)

            memory_bank = None
            if (
                self.config.use_cross_memory_router
                and enc_out.surface_memory is not None
                and enc_out.mid_memory is not None
            ):
                memory_bank = (enc_out.surface_memory, enc_out.mid_memory, enc_out.memory)

            for _ in range(max_new_tokens):
                tgt_mask = torch.ones_like(generated, dtype=torch.bool)
                dec_out = self.decoder(
                    tgt_ids=generated,
                    memory=enc_out.memory,
                    tgt_mask=tgt_mask,
                    src_mask=src_mask,
                    num_loops=dec_loops,
                    early_exit=early_exit,
                    collect_loop_states=False,
                    memory_bank=memory_bank,
                )
                last_hidden = dec_out.hidden_states[:, -1:, :]
                logits = self._project_logits_fp32(last_hidden).squeeze(1)
                if repetition_penalty > 1.0 and generated.size(1) > 1:
                    for b_idx in range(batch_size):
                        if bool(finished[b_idx].item()):
                            continue
                        seen = torch.unique(generated[b_idx, 1:])
                        scores = logits[b_idx, seen]
                        logits[b_idx, seen] = torch.where(
                            scores < 0.0,
                            scores * float(repetition_penalty),
                            scores / float(repetition_penalty),
                        )
                if no_repeat_ngram_size >= 2 and generated.size(1) >= no_repeat_ngram_size:
                    n = int(no_repeat_ngram_size)
                    for b_idx in range(batch_size):
                        if bool(finished[b_idx].item()):
                            continue
                        seq_toks = generated[b_idx, 1:].tolist()
                        if len(seq_toks) < n:
                            continue
                        prefix = tuple(seq_toks[-(n - 1) :])
                        banned: set[int] = set()
                        for pos in range(len(seq_toks) - n + 1):
                            if tuple(seq_toks[pos : pos + n - 1]) == prefix:
                                banned.add(seq_toks[pos + n - 1])
                        banned.discard(self.config.eos_token_id)
                        if banned:
                            logits[b_idx, list(banned)] = float("-inf")
                if temperature <= 0.0:
                    next_token = logits.argmax(dim=-1)
                else:
                    scaled = logits / max(temperature, 1e-5)
                    probs = F.softmax(scaled, dim=-1)
                    if top_p < 1.0:
                        sorted_probs, sorted_idx = torch.sort(probs, descending=True)
                        cdf = sorted_probs.cumsum(dim=-1)
                        drop = cdf - sorted_probs > top_p
                        sorted_probs[drop] = 0.0
                        sorted_probs = sorted_probs / sorted_probs.sum(dim=-1, keepdim=True).clamp(
                            min=1e-8
                        )
                        next_idx = torch.multinomial(sorted_probs, num_samples=1)
                        next_token = sorted_idx.gather(-1, next_idx).squeeze(-1)
                    else:
                        next_token = torch.multinomial(probs, num_samples=1).squeeze(-1)

                next_token = torch.where(
                    finished,
                    torch.full_like(next_token, self.config.pad_token_id),
                    next_token,
                )
                generated = torch.cat((generated, next_token.unsqueeze(1)), dim=1)
                finished = finished | (next_token == self.config.eos_token_id)
                if bool(finished.all().item()):
                    break
            return generated
        finally:
            if was_training:
                self.train()

    def parameter_summary(self) -> dict[str, Any]:
        """Return physical and effective parameter counts at evaluation recurrent depth."""
        total = sum(p.numel() for p in self.parameters())
        emb = self.embedding.weight.numel()
        enc_core = sum(p.numel() for p in self.encoder.core.parameters())
        dec_core = sum(p.numel() for p in self.decoder.core.parameters())
        enc_loops = self.config.encoder_loop.eval_loops
        dec_loops = self.config.decoder_loop.eval_loops
        effective = total + enc_core * (enc_loops - 1) + dec_core * (dec_loops - 1)
        eff_enc_layers = (
            self.config.encoder_loop.num_prelude_layers
            + self.config.encoder_loop.num_core_layers * enc_loops
            + self.config.encoder_loop.num_coda_layers
        )
        eff_dec_layers = (
            self.config.decoder_loop.num_prelude_layers
            + self.config.decoder_loop.num_core_layers * dec_loops
            + self.config.decoder_loop.num_coda_layers
        )
        return {
            "physical_params": int(total),
            "embedding_params": int(emb),
            "encoder_core_params": int(enc_core),
            "decoder_core_params": int(dec_core),
            "n_heads": int(self.config.n_heads),
            "n_kv_heads": int(self.config.n_kv_heads or self.config.n_heads),
            "effective_params_at_eval_loops": int(effective),
            "effective_enc_layers": int(eff_enc_layers),
            "effective_dec_layers": int(eff_dec_layers),
            "encoder_eval_loops": int(enc_loops),
            "decoder_eval_loops": int(dec_loops),
        }

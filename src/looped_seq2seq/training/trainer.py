"""End-to-end resumable training, evaluation, sample logging, and depth-scaling engine."""

from __future__ import annotations

import json
import math
import random
import shutil
import time
from contextlib import nullcontext
from pathlib import Path
from typing import Any, Iterator, Optional, Sequence

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from looped_seq2seq.config import ExperimentConfig
from looped_seq2seq.data.collator import Seq2SeqBatch, Seq2SeqCollator
from looped_seq2seq.data.datasets import build_dataloaders
from looped_seq2seq.data.tokenizer import TokenizerWrapper, build_tokenizer
from looped_seq2seq.logging_utils import close_file_handlers, inspect_gpu_vram, setup_logger
from looped_seq2seq.metrics.plotter import plot_depth_sweep, plot_metrics_from_jsonl
from looped_seq2seq.metrics.seq2seq_metrics import (
    compute_corpus_bleu,
    compute_exact_match,
    compute_rouge_l,
    compute_token_accuracy,
    safe_perplexity,
)
from looped_seq2seq.metrics.tracker import MetricsTracker, collect_gpu_stats
from looped_seq2seq.model.seq2seq import LoopedSeq2SeqModel
from looped_seq2seq.precision.fp16_guard import NaNDebugHooks, NumericalGuard, PrecisionManager
from looped_seq2seq.training.checkpoint import CheckpointManager
from looped_seq2seq.training.scheduler import WarmupCosineScheduler, sample_loop_count


def set_global_seed(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def build_optimizer(model: nn.Module, config: ExperimentConfig) -> torch.optim.AdamW:
    """Create FP32 AdamW optimizer with weight decay excluded from norms, biases, & scalars."""
    decay_params: list[nn.Parameter] = []
    no_decay_params: list[nn.Parameter] = []
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        if (
            param.ndim < 2
            or "norm" in name.lower()
            or "bias" in name.lower()
            or "beta_logit" in name.lower()
        ):
            no_decay_params.append(param)
        else:
            decay_params.append(param)

    groups = [
        {"params": decay_params, "weight_decay": config.optim.weight_decay},
        {"params": no_decay_params, "weight_decay": 0.0},
    ]
    return torch.optim.AdamW(
        groups,
        lr=config.optim.lr,
        betas=tuple(config.optim.betas),
        eps=config.optim.eps,
    )


def _infinite_batches(loader: DataLoader) -> Iterator[Seq2SeqBatch]:
    while True:
        for batch in loader:
            yield batch


def _infinite_bucketed_batches(
    loader: DataLoader,
    batch_size: int,
    collator: Seq2SeqCollator,
    pool_batches: int = 8,
    seed: int = 42,
) -> Iterator[Seq2SeqBatch]:
    """Yield length-bucketed batches from a map dataset to cut padding waste by ~40-55%."""
    dataset = loader.dataset
    n_items = len(dataset)  # type: ignore[arg-type]
    rng = random.Random(seed)
    pool_size = max(batch_size, batch_size * pool_batches)
    cursor = 0
    while True:
        features = []
        for _ in range(pool_size):
            features.append(dataset[cursor % n_items])
            cursor += 1
        # Sort by combined sequence length so similar-length examples share a batch.
        features.sort(key=lambda f: len(f["src_ids"]) + len(f["tgt_ids"]))
        chunks = [
            features[i : i + batch_size]
            for i in range(0, len(features), batch_size)
            if len(features[i : i + batch_size]) == batch_size
        ]
        rng.shuffle(chunks)
        for chunk in chunks:
            yield collator(chunk)


class Trainer:
    """Orchestrates dual-looped Seq2Seq training, FP16 safety, resumability, & sample logging."""

    def __init__(
        self,
        config: ExperimentConfig,
        device: Optional[torch.device] = None,
        tokenizer: Optional[TokenizerWrapper] = None,
        train_loader: Optional[DataLoader] = None,
        val_loader: Optional[DataLoader] = None,
        model: Optional[LoopedSeq2SeqModel] = None,
    ) -> None:
        config.validate()
        self.config = config
        set_global_seed(config.train.seed)

        self.output_dir = Path(config.train.output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.logger = setup_logger(
            name=f"looped_seq2seq.trainer.{id(self)}",
            log_file=self.output_dir / "train.log",
        )

        if device is None:
            device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.device = device
        self.rng = random.Random(config.train.seed)

        # Check live GPU VRAM BEFORE deciding/building dataset loaders or model tensors.
        self.vram_report = inspect_gpu_vram(self.device, self.logger)

        self._external_loaders = train_loader is not None or val_loader is not None
        self.tokenizer = (
            tokenizer if tokenizer is not None else build_tokenizer(config.data, config.model)
        )
        if self.tokenizer.bos_token_id >= config.model.vocab_size:
            raise ValueError(
                f"tokenizer.bos_token_id ({self.tokenizer.bos_token_id}) must be < "
                f"model.vocab_size ({config.model.vocab_size})"
            )
        if config.model.bos_token_id != self.tokenizer.bos_token_id:
            self.logger.info(
                "Syncing model.bos_token_id (%d) -> tokenizer.bos_token_id (%d)",
                config.model.bos_token_id,
                self.tokenizer.bos_token_id,
            )
            config.model.bos_token_id = self.tokenizer.bos_token_id
        if train_loader is None or val_loader is None:
            tr, va = build_dataloaders(
                data_cfg=config.data,
                model_cfg=config.model,
                tokenizer=self.tokenizer,
                batch_size=config.train.batch_size,
                seed=config.train.seed,
                mlm_cfg=config.mlm,
            )
            self.train_loader = tr if train_loader is None else train_loader
            self.val_loader = va if val_loader is None else val_loader
        else:
            self.train_loader = train_loader
            self.val_loader = val_loader

        self.model = (model if model is not None else LoopedSeq2SeqModel(config.model)).to(
            self.device
        )
        self.precision = PrecisionManager(config.precision, self.device)
        self.guard = NumericalGuard(config.precision, self.device)
        self.optimizer = build_optimizer(self.model, config)
        self.scheduler = WarmupCosineScheduler(
            optimizer=self.optimizer,
            base_lr=config.optim.lr,
            warmup_steps=config.optim.warmup_steps,
            total_steps=config.optim.total_steps,
            min_lr_ratio=config.optim.min_lr_ratio,
            schedule_type=config.optim.schedule_type,
            wsd_decay_ratio=config.optim.wsd_decay_ratio,
            sin_cycles=config.optim.sin_cycles,
            sin_amplitude=config.optim.sin_amplitude,
        )

        config.to_yaml(self.output_dir / "config.yaml")
        if config.data.tokenizer_name.endswith(".json"):
            tok_src = Path(config.data.tokenizer_name)
            if tok_src.exists():
                tok_dst = self.output_dir / "tokenizer.json"
                if tok_src.resolve() != tok_dst.resolve():
                    shutil.copy2(tok_src, tok_dst)

        self.ckpt_manager = CheckpointManager(
            output_dir=self.output_dir,
            keep_last=config.train.keep_last_checkpoints,
            logger=self.logger,
        )
        self.tracker = MetricsTracker(
            output_dir=self.output_dir,
            logger=self.logger,
            enable_tensorboard=config.train.enable_tensorboard,
            enable_wandb=config.train.enable_wandb,
            wandb_project=config.train.wandb_project,
            run_config=config.to_dict(),
        )
        self.step: int = 0
        self.best_val_loss: float = float("inf")
        self.samples_seen: int = 0
        self.src_tokens_seen: int = 0
        self.tgt_tokens_seen: int = 0
        self.tokens_seen: int = 0

    def _log_startup_summary(self) -> None:
        ps = self.model.parameter_summary()
        rows = [
            ("Device", f"{self.vram_report.device_name} (cc {self.vram_report.compute_capability})"),
            (
                "VRAM (Free / Total)",
                f"{self.vram_report.free_gb:.2f} / {self.vram_report.total_gb:.2f} GiB"
                if self.vram_report.is_cuda
                else "CPU",
            ),
            (
                "Precision",
                f"{self.precision.effective_dtype} (requested {self.precision.requested_dtype})",
            ),
            ("Physical Params", f"{ps['physical_params']:,}"),
            ("Attention (Q / KV)", f"GQA {ps['n_heads']}Q / {ps['n_kv_heads']}KV" if ps["n_kv_heads"] < ps["n_heads"] else f"MHA {ps['n_heads']}Q / {ps['n_kv_heads']}KV"),
            ("Effective Params (eval)", f"{ps['effective_params_at_eval_loops']:,}"),
            ("Effective Enc Layers", f"{ps['effective_enc_layers']} ({ps['encoder_eval_loops']} loops)"),
            ("Effective Dec Layers", f"{ps['effective_dec_layers']} ({ps['decoder_eval_loops']} loops)"),
            (
                "Residual Mode",
                f"enc={self.config.model.encoder_loop.residual_mode}, "
                f"dec={self.config.model.decoder_loop.residual_mode}",
            ),
            (
                "Novelties",
                f"cross_router={self.config.model.use_cross_memory_router}, "
                f"contraction_w={self.config.model.trajectory_contraction_weight}, "
                f"loop_lora={self.config.model.use_loop_lora}(r={self.config.model.loop_lora_rank})",
            ),
            (
                "Schedule / Speed",
                f"sched={self.config.optim.schedule_type}, "
                f"length_bucket={self.config.train.length_bucket}, "
                f"progressive_depth={self.config.train.progressive_depth}",
            ),
            ("Dataset", f"{self.config.data.dataset_type} ({self.config.data.dataset_name})"),
            (
                "MLM Objective",
                f"enabled={self.config.mlm.enabled} "
                f"(mask_p={self.config.mlm.mask_prob:.2f}, enc_w={self.config.mlm.encoder_loss_weight:.2f}, task_w={self.config.mlm.task_weight:.2f})"
                if self.config.mlm.enabled
                else "disabled",
            ),
            ("Batch x Accum", f"{self.config.train.batch_size} x {self.config.train.grad_accum_steps}"),
            ("Output Dir", str(self.output_dir)),
        ]
        self.tracker.log_table("LoopedSeq2Seq Run Summary", rows)

    def resume_from(self, checkpoint_path: str | Path) -> bool:
        """Resume training from an explicit checkpoint path or ``'auto'``.

        Returns ``True`` if a checkpoint was loaded, ``False`` if ``'auto'`` found none.
        """
        if str(checkpoint_path).lower() == "auto":
            resolved = self.ckpt_manager.find_latest_checkpoint()
            if resolved is None:
                self.logger.info("No existing checkpoint found for --resume auto; starting fresh.")
                return False
            path = resolved
        else:
            path = Path(checkpoint_path)

        meta = self.ckpt_manager.load(
            path=path,
            model=self.model,
            optimizer=self.optimizer,
            scheduler=self.scheduler,
            guard=self.guard,
            trainer_rng=self.rng,
            map_location=self.device,
            restore_rng=True,
        )
        self.step = meta["step"]
        self.best_val_loss = meta["best_val_loss"]
        self.samples_seen = meta["samples_seen"]
        self.src_tokens_seen = meta.get("src_tokens_seen", 0)
        self.tgt_tokens_seen = meta.get("tgt_tokens_seen", 0)
        self.tokens_seen = meta.get("tokens_seen", 0)

        # Advance dataloader seed deterministically so resumed streaming runs see fresh batches.
        if not self._external_loaders and self.step > 0:
            tr, va = build_dataloaders(
                data_cfg=self.config.data,
                model_cfg=self.config.model,
                tokenizer=self.tokenizer,
                batch_size=self.config.train.batch_size,
                seed=self.config.train.seed + self.step * 997,
                mlm_cfg=self.config.mlm,
            )
            self.train_loader = tr
            self.val_loader = va

        self.logger.info(
            "Resumed from %s | step=%d | samples=%d | tokens=%.3fM | best_val_loss=%.4f | lr=%.3e | scale=%.0f",
            path,
            self.step,
            self.samples_seen,
            self.tokens_seen / 1e6,
            self.best_val_loss,
            self.scheduler.get_lr(),
            self.guard.get_scale(),
        )
        return True

    def _decode_train_samples(
        self,
        batch: Seq2SeqBatch,
        logits: torch.Tensor,
        enc_loops: int,
        dec_loops: int,
    ) -> list[dict[str, Any]]:
        limit = min(self.config.train.num_logged_train_samples, batch.src_ids.size(0))
        if limit <= 0:
            return []
        pred_ids = logits.detach().argmax(dim=-1)
        samples: list[dict[str, Any]] = []
        for i in range(limit):
            src_seq = batch.src_ids[i][batch.src_mask[i]].tolist()
            valid_lbl = batch.labels[i] != -100
            ref_seq = batch.labels[i][valid_lbl].tolist()
            pred_seq = pred_ids[i][valid_lbl].tolist()
            src_txt = self.tokenizer.decode(src_seq, skip_special_tokens=True)
            ref_txt = self.tokenizer.decode(ref_seq, skip_special_tokens=True)
            pred_txt = self.tokenizer.decode(pred_seq, skip_special_tokens=True)
            samples.append(
                {
                    "src": src_txt,
                    "ref": ref_txt,
                    "pred": pred_txt,
                    "src_tokens": len(src_seq),
                    "tgt_tokens": len(ref_seq),
                    "enc_loops": enc_loops,
                    "dec_loops": dec_loops,
                    "exact_match": int(pred_seq == ref_seq),
                }
            )
        return samples

    @torch.inference_mode()
    def evaluate(
        self,
        enc_loops: Optional[int] = None,
        dec_loops: Optional[int] = None,
        run_generation: bool = True,
        max_batches: Optional[int] = None,
        log_samples: bool = True,
    ) -> dict[str, float]:
        """Run validation loss, accuracy, perplexity, BLEU/ROUGE-L/EM, and sample logging."""
        was_training = self.model.training
        self.model.eval()
        limit = self.config.train.eval_batches if max_batches is None else max_batches
        eff_enc = self.config.model.encoder_loop.eval_loops if enc_loops is None else enc_loops
        eff_dec = self.config.model.decoder_loop.eval_loops if dec_loops is None else dec_loops
        total_loss = 0.0
        total_acc = 0.0
        total_mlm_loss = 0.0
        total_mlm_acc = 0.0
        n_mlm_batches = 0
        total_exit_depth = 0.0
        total_exit_ent = 0.0
        n_batches = 0
        preds_text: list[str] = []
        refs_text: list[str] = []
        srcs_text: list[str] = []
        gen_needed = self.config.train.num_gen_samples if run_generation else 0
        mlm_w = self.config.mlm.encoder_loss_weight if self.config.mlm.enabled else 0.0

        try:
            for batch in self.val_loader:
                if n_batches >= limit:
                    break
                b = batch.to(self.device)
                with self.precision.autocast():
                    out = self.model(
                        src_ids=b.src_ids,
                        src_mask=b.src_mask,
                        tgt_ids=b.decoder_input_ids,
                        tgt_mask=b.tgt_mask,
                        labels=b.labels,
                        enc_loops=eff_enc,
                        dec_loops=eff_dec,
                        label_smoothing=0.0,
                        mlm_labels=b.mlm_labels if self.config.mlm.enabled else None,
                        mlm_loss_weight=mlm_w,
                    )
                if out.final_ce_loss is not None:
                    loss_val = float(out.final_ce_loss.item())
                    if math.isfinite(loss_val):
                        total_loss += loss_val
                if out.mlm_loss is not None:
                    mlm_val = float(out.mlm_loss.item())
                    if math.isfinite(mlm_val):
                        total_mlm_loss += mlm_val
                        total_mlm_acc += out.mlm_acc
                        n_mlm_batches += 1
                total_acc += compute_token_accuracy(out.logits, b.labels)
                total_exit_depth += out.exit_expected_depth
                total_exit_ent += out.exit_entropy
                n_batches += 1

                if len(preds_text) < gen_needed:
                    take = min(gen_needed - len(preds_text), b.src_ids.size(0))
                    with self.precision.autocast():
                        gen_ids = self.model.generate(
                            src_ids=b.src_ids[:take],
                            src_mask=b.src_mask[:take],
                            max_new_tokens=self.config.train.max_gen_tokens,
                            enc_loops=eff_enc,
                            dec_loops=eff_dec,
                            repetition_penalty=1.18,
                            no_repeat_ngram_size=3,
                        )
                    for i in range(take):
                        src_seq = b.src_ids[i][b.src_mask[i]].tolist()
                        gen_seq = gen_ids[i, 1:].tolist()
                        ref_seq = [t for t in b.labels[i].tolist() if t != -100]
                        srcs_text.append(self.tokenizer.decode(src_seq, skip_special_tokens=True))
                        preds_text.append(self.tokenizer.decode(gen_seq, skip_special_tokens=True))
                        refs_text.append(self.tokenizer.decode(ref_seq, skip_special_tokens=True))
        finally:
            if was_training:
                self.model.train()

        if n_batches == 0:
            return {"loss": float("nan"), "ppl": float("nan"), "tok_acc": 0.0}

        avg_loss = total_loss / float(n_batches)
        metrics: dict[str, float] = {
            "loss": avg_loss,
            "ppl": safe_perplexity(avg_loss),
            "tok_acc": total_acc / float(n_batches),
            "exit_expected_depth": total_exit_depth / float(n_batches),
            "exit_entropy": total_exit_ent / float(n_batches),
        }
        if n_mlm_batches > 0:
            metrics["mlm_loss"] = total_mlm_loss / float(n_mlm_batches)
            metrics["mlm_acc"] = total_mlm_acc / float(n_mlm_batches)
        if preds_text and refs_text:
            metrics["exact_match"] = compute_exact_match(preds_text, refs_text)
            metrics["bleu"] = compute_corpus_bleu(preds_text, refs_text)
            metrics["rouge_l"] = compute_rouge_l(preds_text, refs_text)
            if log_samples and self.config.train.num_logged_eval_samples > 0:
                n_log = min(self.config.train.num_logged_eval_samples, len(preds_text))
                eval_samples = [
                    {
                        "src": srcs_text[i],
                        "ref": refs_text[i],
                        "pred": preds_text[i],
                        "enc_loops": eff_enc,
                        "dec_loops": eff_dec,
                        "exact_match": int(preds_text[i].strip() == refs_text[i].strip()),
                    }
                    for i in range(n_log)
                ]
                self.tracker.log_samples(self.step, "eval", eval_samples)
        return metrics

    def _run_depth_scaling_eval(self) -> dict[str, float]:
        """Evaluate test-time loop extrapolation across ``train.eval_extra_loops``."""
        results: dict[str, float] = {}
        losses_by_t: dict[int, float] = {}
        for loop_t in self.config.train.eval_extra_loops:
            sub = self.evaluate(
                enc_loops=loop_t,
                dec_loops=loop_t,
                run_generation=False,
                max_batches=max(2, self.config.train.eval_batches // 2),
                log_samples=False,
            )
            results[f"depth_scaling/T{loop_t}_loss"] = sub["loss"]
            results[f"depth_scaling/T{loop_t}_tok_acc"] = sub["tok_acc"]
            if math.isfinite(sub["loss"]):
                losses_by_t[int(loop_t)] = sub["loss"]
        if len(losses_by_t) >= 2:
            min_t = min(losses_by_t.keys())
            max_t = max(losses_by_t.keys())
            eval_t = self.config.model.decoder_loop.eval_loops
            ref_loss = losses_by_t.get(eval_t, min(losses_by_t.values()))
            results["depth_scaling/depth_gain_loss"] = losses_by_t[min_t] - ref_loss
            results["depth_scaling/overthinking_gap"] = losses_by_t[max_t] - min(losses_by_t.values())
        return results

    @torch.inference_mode()
    def benchmark_loop_depths(
        self,
        symmetric_loops: Sequence[int] = (1, 2, 4, 6, 8, 12, 16),
        asymmetric_pairs: Sequence[tuple[int, int]] = ((2, 6), (6, 2), (12, 6), (6, 12)),
        max_batches: int = 12,
    ) -> dict[str, Any]:
        """Sweep symmetric & asymmetric encoder/decoder loop depths and save JSON + JPG plot."""
        was_training = self.model.training
        self.model.eval()
        enc_core_p = sum(p.numel() for p in self.model.encoder.core.parameters())
        dec_core_p = sum(p.numel() for p in self.model.decoder.core.parameters())
        base_p = sum(p.numel() for p in self.model.parameters())

        # Materialize validation batches once so every loop depth is compared on identical data.
        cached_batches: list[Seq2SeqBatch] = []
        for batch in self.val_loader:
            if len(cached_batches) >= max_batches:
                break
            cached_batches.append(batch)

        def _eval_pair(enc_t: int, dec_t: int) -> dict[str, Any]:
            if self.device.type == "cuda":
                torch.cuda.synchronize(self.device)
            t0 = time.perf_counter()
            loss_sum = 0.0
            acc_sum = 0.0
            enc_d_sum = 0.0
            dec_d_sum = 0.0
            tok_total = 0
            n_b = 0
            for raw_b in cached_batches:
                b = raw_b.to(self.device)
                with self.precision.autocast():
                    out = self.model(
                        src_ids=b.src_ids,
                        src_mask=b.src_mask,
                        tgt_ids=b.decoder_input_ids,
                        tgt_mask=b.tgt_mask,
                        labels=b.labels,
                        enc_loops=enc_t,
                        dec_loops=dec_t,
                        label_smoothing=0.0,
                    )
                if out.final_ce_loss is not None and math.isfinite(float(out.final_ce_loss.item())):
                    loss_sum += float(out.final_ce_loss.item())
                acc_sum += compute_token_accuracy(out.logits, b.labels)
                if out.enc_output is not None and out.enc_output.loop_delta_norms:
                    enc_d_sum += out.enc_output.loop_delta_norms[-1]
                if out.dec_output is not None and out.dec_output.loop_delta_norms:
                    dec_d_sum += out.dec_output.loop_delta_norms[-1]
                tok_total += b.num_src_tokens + b.num_tgt_tokens
                n_b += 1
            if self.device.type == "cuda":
                torch.cuda.synchronize(self.device)
            dt = max(time.perf_counter() - t0, 1e-6)
            avg_loss = loss_sum / max(1, n_b)
            eff_enc = (
                self.config.model.encoder_loop.num_prelude_layers
                + self.config.model.encoder_loop.num_core_layers * enc_t
                + self.config.model.encoder_loop.num_coda_layers
            )
            eff_dec = (
                self.config.model.decoder_loop.num_prelude_layers
                + self.config.model.decoder_loop.num_core_layers * dec_t
                + self.config.model.decoder_loop.num_coda_layers
            )
            return {
                "enc_loops": int(enc_t),
                "dec_loops": int(dec_t),
                "loss": avg_loss,
                "ppl": safe_perplexity(avg_loss),
                "tok_acc": acc_sum / max(1, n_b),
                "enc_rel_delta": enc_d_sum / max(1, n_b),
                "dec_rel_delta": dec_d_sum / max(1, n_b),
                "latency_ms": (dt * 1000.0) / max(1, n_b),
                "tokens_per_sec": tok_total / dt,
                "eval_tokens_total": int(tok_total),
                "effective_enc_layers": int(eff_enc),
                "effective_dec_layers": int(eff_dec),
                "effective_params": int(base_p + enc_core_p * (enc_t - 1) + dec_core_p * (dec_t - 1)),
            }

        try:
            sym_results = [_eval_pair(int(t), int(t)) for t in symmetric_loops]
            asym_pairs_clean: list[tuple[int, int]] = []
            for pair in asymmetric_pairs:
                if pair not in asym_pairs_clean:
                    asym_pairs_clean.append((int(pair[0]), int(pair[1])))
            asym_results = [_eval_pair(e_t, d_t) for e_t, d_t in asym_pairs_clean]
        finally:
            if was_training:
                self.model.train()

        best_sym = min(sym_results, key=lambda r: r["loss"]) if sym_results else None
        t1_loss = sym_results[0]["loss"] if sym_results else float("nan")
        max_t_loss = sym_results[-1]["loss"] if sym_results else float("nan")
        min_loss = best_sym["loss"] if best_sym else float("nan")

        sweep_data: dict[str, Any] = {
            "checkpoint_step": int(self.step),
            "train_loops_min": int(self.config.model.decoder_loop.train_loops_min),
            "train_loops_max": int(self.config.model.decoder_loop.train_loops_max),
            "symmetric": sym_results,
            "asymmetric": asym_results,
            "summary": {
                "best_symmetric_loops": int(best_sym["enc_loops"]) if best_sym else 0,
                "best_symmetric_loss": float(min_loss),
                "depth_gain_loss_t1_to_best": float(t1_loss - min_loss),
                "overthinking_gap_at_max_t": float(max_t_loss - min_loss),
                "eval_tokens_per_config": int(sym_results[0]["eval_tokens_total"]) if sym_results else 0,
            },
        }
        sweep_path = self.output_dir / "depth_sweep.json"
        sweep_path.write_text(json.dumps(sweep_data, indent=2), encoding="utf-8")

        rows = [
            (
                f"T=({r['enc_loops']},{r['dec_loops']}) [{r['effective_enc_layers']}+{r['effective_dec_layers']}L]",
                f"loss={r['loss']:.4f} ppl={r['ppl']:.1f} acc={r['tok_acc']*100:.2f}% "
                f"lat={r['latency_ms']:.1f}ms ({r['tokens_per_sec']:,.0f} tok/s)",
            )
            for r in (sym_results + asym_results)
        ]
        self.tracker.log_table(f"Loop-Depth Sweep (step={self.step})", rows)
        plot_path = plot_depth_sweep(
            sweep_data=sweep_data,
            plots_dir=self.output_dir / "plots",
            title_prefix=self.output_dir.name,
        )
        self.logger.info("Saved loop-depth sweep report to %s and plot to %s", sweep_path, plot_path)
        return sweep_data

    def _update_plots(self) -> None:
        if not self.config.train.auto_plot_jpg:
            return
        try:
            total_gb = self.vram_report.total_gb if self.vram_report.is_cuda else 16.0
            paths = plot_metrics_from_jsonl(
                jsonl_path=self.tracker.jsonl_path,
                plots_dir=self.output_dir / "plots",
                title_prefix=self.output_dir.name,
                total_vram_gb=total_gb,
            )
            self.logger.info(
                "Updated %d JPG metric plots in %s",
                len(paths),
                self.output_dir / "plots",
            )
        except Exception as exc:
            self.logger.warning("Failed to update JPG metric plots: %s", exc)

    def _handle_circuit_breaker(self) -> None:
        new_lr = self.scheduler.scale_lr(self.config.precision.lr_backoff_on_circuit_break)
        self.logger.error(
            "Circuit breaker triggered at step %d: scaled LR -> %.3e",
            self.step,
            new_lr,
        )
        if self.ckpt_manager.last_healthy_path.exists():
            self.ckpt_manager.load(
                path=self.ckpt_manager.last_healthy_path,
                model=self.model,
                optimizer=self.optimizer,
                map_location=self.device,
                restore_rng=False,
            )
            self.logger.warning("Rolled back weights to %s", self.ckpt_manager.last_healthy_path)
        self.guard.reset_circuit_breaker()

    def train(self) -> dict[str, Any]:
        """Execute full resumable training loop up to ``optim.total_steps``."""
        self._log_startup_summary()
        if self.device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(self.device)

        self.model.train()
        if self.config.train.length_bucket and hasattr(self.train_loader.dataset, "__len__"):
            collator = Seq2SeqCollator(
                pad_token_id=self.tokenizer.pad_token_id,
                bos_token_id=self.tokenizer.bos_token_id,
                eos_token_id=self.tokenizer.eos_token_id,
                pad_to_multiple_of=self.config.data.pad_to_multiple_of,
            )
            batch_iter: Iterator[Seq2SeqBatch] = _infinite_bucketed_batches(
                self.train_loader,
                batch_size=self.config.train.batch_size,
                collator=collator,
                pool_batches=8,
                seed=self.config.train.seed + self.step * 131,
            )
        else:
            batch_iter = _infinite_batches(self.train_loader)
        hooks_ctx = (
            NaNDebugHooks(self.model) if self.config.precision.debug_nan_hooks else nullcontext()
        )
        total_steps = self.config.optim.total_steps
        accum_steps = self.config.train.grad_accum_steps

        def _curriculum_max_loops(min_l: int, max_l: int, cur_step: int) -> int:
            if not self.config.train.progressive_depth or max_l <= min_l:
                return max_l
            frac = float(cur_step) / float(max(1, total_steps))
            if frac < 0.20:
                return min(max_l, max(min_l, 2))
            if frac < 0.45:
                return min(max_l, max(min_l, 4))
            return max_l

        last_metrics: dict[str, Any] = {}
        try:
            with hooks_ctx:
                while self.step < total_steps:
                    step_t0 = time.perf_counter()
                    self.optimizer.zero_grad(set_to_none=True)

                    step_loss_sum = 0.0
                    step_ce_sum = 0.0
                    step_kl_sum = 0.0
                    step_contract_sum = 0.0
                    step_mlm_loss_sum = 0.0
                    step_mlm_acc_sum = 0.0
                    step_mlm_count = 0
                    step_acc_sum = 0.0
                    step_tokens = 0
                    step_src_tokens = 0
                    step_tgt_tokens = 0
                    step_examples = 0
                    step_non_finite = False
                    last_out = None
                    last_batch: Optional[Seq2SeqBatch] = None
                    enc_loops_used = 0
                    dec_loops_used = 0

                    for _ in range(accum_steps):
                        batch = next(batch_iter).to(self.device)
                        enc_max = _curriculum_max_loops(
                            self.config.model.encoder_loop.train_loops_min,
                            self.config.model.encoder_loop.train_loops_max,
                            self.step,
                        )
                        dec_max = _curriculum_max_loops(
                            self.config.model.decoder_loop.train_loops_min,
                            self.config.model.decoder_loop.train_loops_max,
                            self.step,
                        )
                        enc_loops_used = sample_loop_count(
                            self.config.model.encoder_loop.train_loops_min,
                            enc_max,
                            self.rng,
                        )
                        dec_loops_used = sample_loop_count(
                            self.config.model.decoder_loop.train_loops_min,
                            dec_max,
                            self.rng,
                        )
                        mlm_w = self.config.mlm.encoder_loss_weight if self.config.mlm.enabled else 0.0
                        with self.precision.autocast():
                            out = self.model(
                                src_ids=batch.src_ids,
                                src_mask=batch.src_mask,
                                tgt_ids=batch.decoder_input_ids,
                                tgt_mask=batch.tgt_mask,
                                labels=batch.labels,
                                enc_loops=enc_loops_used,
                                dec_loops=dec_loops_used,
                                label_smoothing=self.config.optim.label_smoothing,
                                mlm_labels=batch.mlm_labels if self.config.mlm.enabled else None,
                                mlm_loss_weight=mlm_w,
                            )
                        assert out.loss is not None
                        if not self.guard.check_loss_finite(out.loss, self.optimizer):
                            self.logger.warning(
                                "Non-finite loss at step %d; skipping update (scale=%.0f, consec=%d)",
                                self.step + 1,
                                self.guard.get_scale(),
                                self.guard.consecutive_skips,
                            )
                            step_non_finite = True
                            break

                        scaled_loss = out.loss / float(accum_steps)
                        self.guard.backward(scaled_loss)

                        step_loss_sum += float(out.loss.detach().item())
                        step_ce_sum += float(
                            out.final_ce_loss.detach().item()
                            if out.final_ce_loss is not None
                            else out.loss.detach().item()
                        )
                        step_kl_sum += float(
                            out.exit_kl_loss.detach().item()
                            if out.exit_kl_loss is not None
                            else 0.0
                        )
                        step_contract_sum += float(
                            out.contraction_loss.detach().item()
                            if out.contraction_loss is not None
                            else 0.0
                        )
                        if out.mlm_loss is not None:
                            mlm_l = float(out.mlm_loss.detach().item())
                            if math.isfinite(mlm_l):
                                step_mlm_loss_sum += mlm_l
                                step_mlm_acc_sum += out.mlm_acc
                                step_mlm_count += 1
                        step_acc_sum += compute_token_accuracy(out.logits, batch.labels)
                        b_src_toks = batch.num_src_tokens
                        b_tgt_toks = batch.num_tgt_tokens
                        step_src_tokens += b_src_toks
                        step_tgt_tokens += b_tgt_toks
                        step_tokens += b_src_toks + b_tgt_toks
                        step_examples += batch.src_ids.size(0)
                        last_out = out
                        last_batch = batch

                    if step_non_finite:
                        self.tracker.log(
                            self.step + 1,
                            {
                                "fp16/grad_scale": self.guard.get_scale(),
                                "fp16/overflow_steps_total": self.guard.overflow_steps_total,
                                "fp16/nan_loss_events": self.guard.nan_loss_events,
                                "fp16/consecutive_skips": self.guard.consecutive_skips,
                            },
                        )
                        if (self.step + 1) % self.config.train.plot_every == 0:
                            self._update_plots()
                        if self.guard.consecutive_skips >= self.config.precision.max_consecutive_skips:
                            self._handle_circuit_breaker()
                        self.step += 1
                        continue

                    health = self.guard.step_optimizer(self.model, self.optimizer)
                    if health.step_skipped:
                        self.logger.warning(
                            "FP16 grad overflow at step %d; skipped (scale=%.0f, ovf_total=%d)",
                            self.step + 1,
                            health.grad_scale,
                            health.overflow_steps_total,
                        )
                        self.tracker.log(
                            self.step + 1,
                            {
                                "fp16/grad_scale": health.grad_scale,
                                "fp16/overflow_steps_total": health.overflow_steps_total,
                                "fp16/nan_loss_events": health.nan_loss_events,
                                "fp16/consecutive_skips": health.consecutive_skips,
                            },
                        )
                        if (self.step + 1) % self.config.train.plot_every == 0:
                            self._update_plots()
                        if health.circuit_breaker_triggered:
                            self._handle_circuit_breaker()
                        self.step += 1
                        continue

                    lr = self.scheduler.step()
                    self.step += 1
                    self.samples_seen += step_examples
                    self.src_tokens_seen += step_src_tokens
                    self.tgt_tokens_seen += step_tgt_tokens
                    self.tokens_seen += step_tokens
                    dt = max(time.perf_counter() - step_t0, 1e-6)

                    avg_loss = step_loss_sum / float(accum_steps)
                    avg_ce = step_ce_sum / float(accum_steps)
                    avg_kl = step_kl_sum / float(accum_steps)
                    avg_contract = step_contract_sum / float(accum_steps)
                    avg_acc = step_acc_sum / float(accum_steps)

                    if (
                        self.step % self.config.train.log_every == 0
                        or self.step == 1
                        or self.step == total_steps
                    ):
                        payload: dict[str, float | int] = {
                            "train/loss": avg_loss,
                            "train/ce_loss": avg_ce,
                            "train/exit_kl_loss": avg_kl,
                            "train/ppl": safe_perplexity(avg_ce),
                            "train/tok_acc": avg_acc,
                            "train/lr": lr,
                            "train/enc_loops": enc_loops_used,
                            "train/dec_loops": dec_loops_used,
                            "train/samples_seen": self.samples_seen,
                            "tokens/step_src": step_src_tokens,
                            "tokens/step_tgt": step_tgt_tokens,
                            "tokens/step_total": step_tokens,
                            "tokens/seen_src": self.src_tokens_seen,
                            "tokens/seen_tgt": self.tgt_tokens_seen,
                            "tokens/seen_total": self.tokens_seen,
                            "tokens/seen_millions": self.tokens_seen / 1e6,
                            "novelty/contraction_loss": avg_contract,
                            "fp16/grad_scale": health.grad_scale,
                            "fp16/grad_norm_pre_clip": health.grad_norm_pre_clip,
                            "fp16/grad_norm_post_clip": health.grad_norm_post_clip,
                            "fp16/overflow_steps_total": health.overflow_steps_total,
                            "fp16/nan_loss_events": health.nan_loss_events,
                            "fp16/consecutive_skips": health.consecutive_skips,
                            "perf/tokens_per_sec": step_tokens / dt,
                            "perf/step_ms": dt * 1000.0,
                        }
                        if last_out is not None:
                            payload["fp16/max_activation_abs"] = last_out.max_activation_abs
                            payload["exit_gate/expected_depth"] = last_out.exit_expected_depth
                            payload["exit_gate/entropy"] = last_out.exit_entropy
                            if last_out.cross_router_weights and len(last_out.cross_router_weights) == 3:
                                payload["novelty/cross_router_w_surface"] = last_out.cross_router_weights[0]
                                payload["novelty/cross_router_w_mid"] = last_out.cross_router_weights[1]
                                payload["novelty/cross_router_w_deep"] = last_out.cross_router_weights[2]
                            for i, l_val in enumerate(last_out.loss_by_loop):
                                payload[f"loss_by_loop/sup_{i}"] = l_val
                            if last_out.enc_output is not None:
                                if last_out.enc_output.loop_delta_norms:
                                    payload["loop_delta/enc_last"] = last_out.enc_output.loop_delta_norms[-1]
                                if last_out.enc_output.mean_gamma is not None:
                                    payload["infiloop/enc_mean_gamma"] = last_out.enc_output.mean_gamma
                            if last_out.dec_output is not None:
                                if last_out.dec_output.loop_delta_norms:
                                    payload["loop_delta/dec_last"] = last_out.dec_output.loop_delta_norms[-1]
                                if last_out.dec_output.mean_gamma is not None:
                                    payload["infiloop/dec_mean_gamma"] = last_out.dec_output.mean_gamma
                        if self.model.encoder.infiloop is not None:
                            payload["infiloop/enc_beta"] = self.model.encoder.infiloop.beta_value
                        if self.model.decoder.infiloop is not None:
                            payload["infiloop/dec_beta"] = self.model.decoder.infiloop.beta_value
                        if step_mlm_count > 0:
                            payload["train/mlm_loss"] = step_mlm_loss_sum / float(step_mlm_count)
                            payload["train/mlm_acc"] = step_mlm_acc_sum / float(step_mlm_count)
                        payload.update(collect_gpu_stats(self.device))
                        self.tracker.log(self.step, payload)
                        last_metrics = dict(payload)

                        mem_str = (
                            f" | vram={payload['gpu/mem_peak_gb']:.2f}G"
                            if "gpu/mem_peak_gb" in payload
                            else ""
                        )
                        self.logger.info(
                            "step %5d/%d | loss=%.4f ce=%.4f ppl=%.2f acc=%.3f | "
                            "T=(%d,%d) lr=%.2e gnorm=%.2f scale=%.0f ovf=%d tok/s=%.0f toks=%.3fM%s",
                            self.step,
                            total_steps,
                            avg_loss,
                            avg_ce,
                            safe_perplexity(avg_ce),
                            avg_acc,
                            enc_loops_used,
                            dec_loops_used,
                            lr,
                            health.grad_norm_pre_clip,
                            health.grad_scale,
                            health.overflow_steps_total,
                            step_tokens / dt,
                            self.tokens_seen / 1e6,
                            mem_str,
                        )

                    if (
                        last_batch is not None
                        and last_out is not None
                        and self.config.train.num_logged_train_samples > 0
                        and (self.step == 1 or self.step % self.config.train.sample_log_every == 0)
                    ):
                        train_samples = self._decode_train_samples(
                            batch=last_batch,
                            logits=last_out.logits,
                            enc_loops=enc_loops_used,
                            dec_loops=dec_loops_used,
                        )
                        self.tracker.log_samples(self.step, "train", train_samples)

                    if self.step % self.config.train.eval_every == 0 or self.step == total_steps:
                        val_metrics = self.evaluate(run_generation=True, log_samples=True)
                        self.tracker.log(self.step, val_metrics, prefix="val")
                        is_best = (
                            math.isfinite(val_metrics["loss"])
                            and val_metrics["loss"] < self.best_val_loss
                        )
                        if is_best:
                            self.best_val_loss = val_metrics["loss"]
                        depth_metrics = (
                            self._run_depth_scaling_eval()
                            if self.config.train.eval_extra_loops
                            else {}
                        )
                        if depth_metrics:
                            self.tracker.log(self.step, depth_metrics)
                        depth_str = " ".join(
                            f"T{t}={depth_metrics.get(f'depth_scaling/T{t}_loss', float('nan')):.3f}"
                            for t in self.config.train.eval_extra_loops
                        )
                        self.logger.info(
                            "EVAL %5d | val_loss=%.4f ppl=%.2f acc=%.3f EM=%.3f BLEU=%.2f "
                            "ROUGE-L=%.2f%s%s",
                            self.step,
                            val_metrics["loss"],
                            val_metrics["ppl"],
                            val_metrics["tok_acc"],
                            val_metrics.get("exact_match", 0.0),
                            val_metrics.get("bleu", 0.0),
                            val_metrics.get("rouge_l", 0.0),
                            f" | {depth_str}" if depth_str else "",
                            " [BEST]" if is_best else "",
                        )
                        if is_best:
                            self.ckpt_manager.save_step(
                                model=self.model,
                                optimizer=self.optimizer,
                                scheduler=self.scheduler,
                                guard=self.guard,
                                config=self.config,
                                step=self.step,
                                best_val_loss=self.best_val_loss,
                                samples_seen=self.samples_seen,
                                src_tokens_seen=self.src_tokens_seen,
                                tgt_tokens_seen=self.tgt_tokens_seen,
                                tokens_seen=self.tokens_seen,
                                trainer_rng=self.rng,
                                is_best=True,
                            )

                    if self.step % self.config.train.save_every == 0 or self.step == total_steps:
                        self.ckpt_manager.save_step(
                            model=self.model,
                            optimizer=self.optimizer,
                            scheduler=self.scheduler,
                            guard=self.guard,
                            config=self.config,
                            step=self.step,
                            best_val_loss=self.best_val_loss,
                            samples_seen=self.samples_seen,
                            src_tokens_seen=self.src_tokens_seen,
                            tgt_tokens_seen=self.tgt_tokens_seen,
                            tokens_seen=self.tokens_seen,
                            trainer_rng=self.rng,
                            is_best=False,
                        )
                    if (
                        self.step == 1
                        or self.step % self.config.train.plot_every == 0
                        or self.step % self.config.train.eval_every == 0
                        or self.step == total_steps
                    ):
                        self._update_plots()
        except KeyboardInterrupt:
            self.ckpt_manager.save_step(
                model=self.model,
                optimizer=self.optimizer,
                scheduler=self.scheduler,
                guard=self.guard,
                config=self.config,
                step=self.step,
                best_val_loss=self.best_val_loss,
                samples_seen=self.samples_seen,
                src_tokens_seen=self.src_tokens_seen,
                tgt_tokens_seen=self.tgt_tokens_seen,
                tokens_seen=self.tokens_seen,
                trainer_rng=self.rng,
                tag="interrupted",
            )
            self.logger.warning("Training interrupted at step %d; checkpoint saved.", self.step)
        finally:
            self._update_plots()
            self.tracker.close()
            close_file_handlers(self.logger)

        return {
            "step": self.step,
            "best_val_loss": self.best_val_loss,
            "samples_seen": self.samples_seen,
            "src_tokens_seen": self.src_tokens_seen,
            "tgt_tokens_seen": self.tgt_tokens_seen,
            "tokens_seen": self.tokens_seen,
            "overflow_steps_total": self.guard.overflow_steps_total,
            "nan_loss_events": self.guard.nan_loss_events,
            "last_metrics": last_metrics,
        }

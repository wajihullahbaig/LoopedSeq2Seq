"""Standalone checkpoint-backed inference engine with logger and JSONL sample logging."""

from __future__ import annotations

import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Sequence

import torch

from looped_seq2seq.config import ExperimentConfig
from looped_seq2seq.data.tokenizer import TokenizerWrapper, build_tokenizer
from looped_seq2seq.logging_utils import close_file_handlers, inspect_gpu_vram, setup_logger
from looped_seq2seq.metrics.plotter import plot_sample_showcase
from looped_seq2seq.model.seq2seq import LoopedSeq2SeqModel
from looped_seq2seq.precision.fp16_guard import PrecisionManager
from looped_seq2seq.training.checkpoint import CheckpointManager


@dataclass
class InferenceResult:
    """Single decoded output from ``InferenceEngine.predict``."""

    src_text: str
    pred_text: str
    enc_loops: int
    dec_loops: int
    latency_ms: float
    cross_router_weights: Optional[list[float]] = None


class InferenceEngine:
    """Load any LoopedSeq2Seq checkpoint directly for batched generation & sample logging."""

    def __init__(
        self,
        model: LoopedSeq2SeqModel,
        tokenizer: TokenizerWrapper,
        config: ExperimentConfig,
        device: torch.device,
        checkpoint_step: int = 0,
        log_dir: Optional[str | Path] = None,
    ) -> None:
        self.model = model.to(device)
        self.model.eval()
        self.tokenizer = tokenizer
        self.config = config
        self.device = device
        self.checkpoint_step = checkpoint_step
        self.precision = PrecisionManager(config.precision, device)

        self.log_dir = Path(log_dir) if log_dir is not None else None
        log_file = (self.log_dir / "inference.log") if self.log_dir is not None else None
        self.logger = setup_logger(
            name=f"looped_seq2seq.inference.{id(self)}",
            log_file=log_file,
        )
        self._sample_path = (
            self.log_dir / "samples_inference.jsonl" if self.log_dir is not None else None
        )

    @classmethod
    def from_checkpoint(
        cls,
        checkpoint_path: str | Path,
        config_path: Optional[str | Path] = None,
        device: Optional[torch.device] = None,
        log_dir: Optional[str | Path] = None,
    ) -> "InferenceEngine":
        """Construct an ``InferenceEngine`` recovering architecture config from the checkpoint."""
        target_device = device if device is not None else torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )
        tmp_log_file = Path(log_dir) / "inference.log" if log_dir is not None else None
        logger = setup_logger("looped_seq2seq.inference.loader", log_file=tmp_log_file)
        inspect_gpu_vram(target_device, logger)

        ckpt = torch.load(Path(checkpoint_path), map_location=target_device, weights_only=False)
        if config_path is not None:
            cfg = ExperimentConfig.from_yaml(config_path)
        elif isinstance(ckpt.get("config"), dict):
            cfg = ExperimentConfig.from_dict(ckpt["config"])
        else:
            raise ValueError(
                f"Checkpoint {checkpoint_path} has no embedded config; pass config_path explicitly."
            )

        if cfg.data.tokenizer_name.endswith(".json") and not Path(cfg.data.tokenizer_name).exists():
            run_tok = Path(checkpoint_path).parent.parent / "tokenizer.json"
            if run_tok.exists():
                cfg.data.tokenizer_name = str(run_tok)
        tokenizer = build_tokenizer(cfg.data, cfg.model)
        model = LoopedSeq2SeqModel(cfg.model).to(target_device)
        meta = CheckpointManager.load(
            path=checkpoint_path,
            model=model,
            map_location=target_device,
            restore_rng=False,
        )
        logger.info(
            "Loaded checkpoint %s | step=%d | precision=%s",
            checkpoint_path,
            meta["step"],
            cfg.precision.dtype,
        )
        close_file_handlers(logger)
        return cls(
            model=model,
            tokenizer=tokenizer,
            config=cfg,
            device=target_device,
            checkpoint_step=meta["step"],
            log_dir=log_dir,
        )

    @torch.inference_mode()
    def predict(
        self,
        texts: str | Sequence[str],
        max_new_tokens: int = 64,
        enc_loops: Optional[int] = None,
        dec_loops: Optional[int] = None,
        temperature: float = 0.0,
        top_p: float = 1.0,
        early_exit: bool = False,
        repetition_penalty: float = 1.18,
        no_repeat_ngram_size: int = 3,
    ) -> list[InferenceResult]:
        """Generate predictions for one or more strings and log every sample."""
        items = [texts] if isinstance(texts, str) else list(texts)
        if not items:
            return []

        eff_enc = self.config.model.encoder_loop.eval_loops if enc_loops is None else int(enc_loops)
        eff_dec = self.config.model.decoder_loop.eval_loops if dec_loops is None else int(dec_loops)

        encoded = [
            self.tokenizer.encode(t, max_length=self.config.data.max_src_len) for t in items
        ]
        max_len = max(len(seq) for seq in encoded)
        src_ids = torch.full(
            (len(items), max_len),
            fill_value=self.tokenizer.pad_token_id,
            device=self.device,
            dtype=torch.long,
        )
        src_mask = torch.zeros((len(items), max_len), device=self.device, dtype=torch.bool)
        for i, seq in enumerate(encoded):
            src_ids[i, : len(seq)] = torch.tensor(seq, device=self.device, dtype=torch.long)
            src_mask[i, : len(seq)] = True

        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
        t0 = time.perf_counter()
        with self.precision.autocast():
            gen = self.model.generate(
                src_ids=src_ids,
                src_mask=src_mask,
                max_new_tokens=max_new_tokens,
                enc_loops=eff_enc,
                dec_loops=eff_dec,
                temperature=temperature,
                top_p=top_p,
                early_exit=early_exit,
                repetition_penalty=repetition_penalty,
                no_repeat_ngram_size=no_repeat_ngram_size,
            )
            # Capture cross-depth router weights from a single forward inspection when enabled.
            router_w: Optional[list[float]] = None
            if self.config.model.use_cross_memory_router and self.model.decoder.cross_memory_router is not None:
                enc_out = self.model.encoder(src_ids=src_ids, src_mask=src_mask, num_loops=eff_enc)
                if enc_out.surface_memory is not None and enc_out.mid_memory is not None:
                    w_list = [
                        self.model.decoder.cross_memory_router(
                            (enc_out.surface_memory, enc_out.mid_memory, enc_out.memory), step_idx=t
                        )[1]
                        for t in range(eff_dec)
                    ]
                    router_w = [float(v) for v in torch.stack(w_list, dim=0).mean(dim=0).tolist()]
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
        batch_ms = (time.perf_counter() - t0) * 1000.0
        per_item_ms = batch_ms / float(len(items))

        results: list[InferenceResult] = []
        sample_fh = (
            self._sample_path.open("a", encoding="utf-8") if self._sample_path is not None else None
        )
        try:
            self.logger.info(
                "--- INFERENCE Samples (ckpt_step=%d, T=(%d,%d), batch=%.1fms) ---",
                self.checkpoint_step,
                eff_enc,
                eff_dec,
                batch_ms,
            )
            for i, src_text in enumerate(items):
                pred_text = self.tokenizer.decode(gen[i, 1:].tolist(), skip_special_tokens=True)
                res = InferenceResult(
                    src_text=src_text,
                    pred_text=pred_text,
                    enc_loops=eff_enc,
                    dec_loops=eff_dec,
                    latency_ms=per_item_ms,
                    cross_router_weights=router_w,
                )
                results.append(res)
                self.logger.info(
                    "  [%d] SRC: %s | PRED: %s | T=(%d,%d) %.1fms",
                    i + 1,
                    src_text,
                    pred_text,
                    eff_enc,
                    eff_dec,
                    per_item_ms,
                )
                if sample_fh is not None:
                    sample_fh.write(
                        json.dumps(
                            {
                                "step": self.checkpoint_step,
                                "split": "inference",
                                "src": src_text,
                                "pred": pred_text,
                                "enc_loops": eff_enc,
                                "dec_loops": eff_dec,
                                "latency_ms": round(per_item_ms, 3),
                                "cross_router_weights": router_w,
                            },
                            ensure_ascii=False,
                        )
                        + "\n"
                    )
            if sample_fh is not None:
                sample_fh.flush()
        finally:
            if sample_fh is not None:
                sample_fh.close()
        if self.log_dir is not None:
            try:
                plot_sample_showcase(
                    run_dir=self.log_dir,
                    plots_dir=self.log_dir / "plots",
                    title_prefix=self.log_dir.name,
                )
            except Exception as exc:
                self.logger.warning("Failed to refresh sample showcase plot: %s", exc)
        return results

    def close(self) -> None:
        close_file_handlers(self.logger)

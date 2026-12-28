"""Structured multi-sink metrics & sample tracker (Logger + TensorBoard + JSONL + optional W&B)."""

from __future__ import annotations

import json
import logging
import math
import time
from pathlib import Path
from typing import Any, Literal, Mapping, Optional

import torch

from looped_seq2seq.logging_utils import close_file_handlers, setup_logger


def collect_gpu_stats(device: torch.device) -> dict[str, float]:
    """Return current CUDA VRAM stats in GiB (empty dict on CPU)."""
    if device.type != "cuda" or not torch.cuda.is_available():
        return {}
    gib = float(1024 ** 3)
    return {
        "gpu/mem_allocated_gb": torch.cuda.memory_allocated(device) / gib,
        "gpu/mem_reserved_gb": torch.cuda.memory_reserved(device) / gib,
        "gpu/mem_peak_gb": torch.cuda.max_memory_allocated(device) / gib,
    }


def _md_escape(text: str) -> str:
    return text.replace("|", "\\|").replace("\n", " ").replace("\r", " ")


class MetricsTracker:
    """Write scalar metrics and decoded text samples to logger, TensorBoard, JSONL, & W&B."""

    def __init__(
        self,
        output_dir: str | Path,
        logger: Optional[logging.Logger] = None,
        enable_tensorboard: bool = True,
        enable_wandb: bool = False,
        wandb_project: str = "looped-seq2seq",
        run_config: dict[str, Any] | None = None,
        log_file_name: str = "train.log",
    ) -> None:
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self._owns_logger = logger is None
        self.logger = (
            logger
            if logger is not None
            else setup_logger("looped_seq2seq.metrics", log_file=self.output_dir / log_file_name)
        )
        self.jsonl_path = self.output_dir / "metrics.jsonl"
        self._jsonl_fh = self.jsonl_path.open("a", encoding="utf-8")
        self._sample_fhs: dict[str, Any] = {}
        self._start_time = time.perf_counter()

        self._tb_writer: Any = None
        if enable_tensorboard:
            from torch.utils.tensorboard import SummaryWriter

            self._tb_writer = SummaryWriter(log_dir=str(self.output_dir / "tb"))

        self._wandb: Any = None
        if enable_wandb:
            import wandb

            wandb.init(project=wandb_project, config=run_config or {})
            self._wandb = wandb

    def log(self, step: int, metrics: Mapping[str, float | int], prefix: str | None = None) -> None:
        """Record a dictionary of scalar metrics for a training/eval step."""
        record: dict[str, Any] = {
            "step": int(step),
            "elapsed_sec": round(time.perf_counter() - self._start_time, 3),
        }
        clean_scalars: dict[str, float] = {}
        for key, raw_val in metrics.items():
            full_key = f"{prefix}/{key}" if prefix else key
            val = float(raw_val)
            if math.isfinite(val):
                record[full_key] = val
                clean_scalars[full_key] = val
                if self._tb_writer is not None:
                    self._tb_writer.add_scalar(full_key, val, global_step=int(step))
            else:
                record[full_key] = None

        self._jsonl_fh.write(json.dumps(record) + "\n")
        self._jsonl_fh.flush()

        if self._wandb is not None and clean_scalars:
            self._wandb.log(clean_scalars, step=int(step))

    def log_samples(
        self,
        step: int,
        split: Literal["train", "eval", "inference"],
        samples: list[dict[str, Any]],
    ) -> None:
        """Log decoded train/eval/inference samples to logger, JSONL, and TensorBoard text."""
        if not samples:
            return

        if split not in self._sample_fhs:
            sample_path = self.output_dir / f"samples_{split}.jsonl"
            self._sample_fhs[split] = sample_path.open("a", encoding="utf-8")
        fh = self._sample_fhs[split]

        md_lines = [
            "| # | SRC | REF | PRED | Meta |",
            "|---:|---|---|---|---|",
        ]
        self.logger.info("--- %s Samples (step %d) ---", split.upper(), int(step))
        for idx, item in enumerate(samples, start=1):
            src = str(item.get("src", ""))
            ref = item.get("ref")
            pred = str(item.get("pred", ""))
            record: dict[str, Any] = {
                "step": int(step),
                "split": split,
                "elapsed_sec": round(time.perf_counter() - self._start_time, 3),
                **item,
            }
            fh.write(json.dumps(record, ensure_ascii=False) + "\n")

            meta_parts: list[str] = []
            if "enc_loops" in item and "dec_loops" in item:
                meta_parts.append(f"T=({item['enc_loops']},{item['dec_loops']})")
            if "exact_match" in item:
                meta_parts.append(f"EM={int(bool(item['exact_match']))}")
            if "latency_ms" in item:
                meta_parts.append(f"{float(item['latency_ms']):.1f}ms")
            meta_str = " ".join(meta_parts)

            ref_part = f" | REF: {ref}" if ref is not None else ""
            meta_part = f" | {meta_str}" if meta_str else ""
            self.logger.info("  [%d] SRC: %s%s | PRED: %s%s", idx, src, ref_part, pred, meta_part)
            md_lines.append(
                f"| {idx} | {_md_escape(src)} | {_md_escape(str(ref) if ref is not None else '-')} "
                f"| {_md_escape(pred)} | {_md_escape(meta_str)} |"
            )

        fh.flush()

        if self._tb_writer is not None:
            self._tb_writer.add_text(
                f"samples/{split}",
                "\n".join(md_lines),
                global_step=int(step),
            )

    def info(self, message: str, *args: object) -> None:
        self.logger.info(message, *args)

    def warning(self, message: str, *args: object) -> None:
        self.logger.warning(message, *args)

    def log_table(self, title: str, rows: list[tuple[str, str]]) -> None:
        self.logger.info("=== %s ===", title)
        width = max((len(k) for k, _ in rows), default=0)
        for key, val in rows:
            self.logger.info("  %-*s : %s", width, key, val)

    def close(self) -> None:
        if self._tb_writer is not None:
            self._tb_writer.flush()
            self._tb_writer.close()
            self._tb_writer = None
        if self._wandb is not None:
            self._wandb.finish()
            self._wandb = None
        if not self._jsonl_fh.closed:
            self._jsonl_fh.flush()
            self._jsonl_fh.close()
        for fh in self._sample_fhs.values():
            if not fh.closed:
                fh.flush()
                fh.close()
        self._sample_fhs.clear()
        if self._owns_logger:
            close_file_handlers(self.logger)

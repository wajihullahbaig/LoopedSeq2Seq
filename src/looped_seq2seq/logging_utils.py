"""Standard Python logging utilities and GPU VRAM pre-flight inspection."""

from __future__ import annotations

import logging
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import torch

LOG_FORMAT = "%(asctime)s | %(levelname)-7s | %(name)s | %(message)s"
DATE_FORMAT = "%Y-%m-%d %H:%M:%S"


@dataclass
class GPUVramReport:
    """Pre-flight GPU memory and capability report."""

    device_name: str
    is_cuda: bool
    compute_capability: str
    total_gb: float
    free_gb: float
    used_gb: float
    fp16_supported: bool
    bf16_supported: bool


def setup_logger(
    name: str = "looped_seq2seq",
    log_file: Optional[str | Path] = None,
    level: int = logging.INFO,
) -> logging.Logger:
    """Configure an idempotent Python logger with console and optional UTF-8 file output."""
    logger = logging.getLogger(name)
    logger.setLevel(level)
    logger.propagate = False

    formatter = logging.Formatter(fmt=LOG_FORMAT, datefmt=DATE_FORMAT)

    has_console = any(
        isinstance(h, logging.StreamHandler) and not isinstance(h, logging.FileHandler)
        for h in logger.handlers
    )
    if not has_console:
        console_handler = logging.StreamHandler(stream=sys.stdout)
        console_handler.setLevel(level)
        console_handler.setFormatter(formatter)
        logger.addHandler(console_handler)

    if log_file is not None:
        target = Path(log_file).resolve()
        target.parent.mkdir(parents=True, exist_ok=True)
        has_file = any(
            isinstance(h, logging.FileHandler) and Path(h.baseFilename).resolve() == target
            for h in logger.handlers
        )
        if not has_file:
            file_handler = logging.FileHandler(target, mode="a", encoding="utf-8")
            file_handler.setLevel(level)
            file_handler.setFormatter(formatter)
            logger.addHandler(file_handler)

    return logger


def close_file_handlers(logger: logging.Logger) -> None:
    """Flush and close all file handlers attached to ``logger``."""
    for handler in list(logger.handlers):
        if isinstance(handler, logging.FileHandler):
            handler.flush()
            handler.close()
            logger.removeHandler(handler)


def inspect_gpu_vram(
    device: torch.device,
    logger: logging.Logger,
    warn_below_free_gb: float = 2.0,
) -> GPUVramReport:
    """Inspect live GPU VRAM availability before constructing datasets or models."""
    if device.type != "cuda" or not torch.cuda.is_available():
        report = GPUVramReport(
            device_name="CPU",
            is_cuda=False,
            compute_capability="N/A",
            total_gb=0.0,
            free_gb=0.0,
            used_gb=0.0,
            fp16_supported=False,
            bf16_supported=False,
        )
        logger.warning("CUDA not available; running on CPU (FP32 fallback).")
        return report

    idx = device.index if device.index is not None else 0
    props = torch.cuda.get_device_properties(idx)
    free_bytes, total_bytes = torch.cuda.mem_get_info(idx)
    gib = float(1024 ** 3)
    total_gb = total_bytes / gib
    free_gb = free_bytes / gib
    used_gb = (total_bytes - free_bytes) / gib
    cc = f"{props.major}.{props.minor}"
    bf16_ok = bool(torch.cuda.is_bf16_supported())
    report = GPUVramReport(
        device_name=props.name,
        is_cuda=True,
        compute_capability=cc,
        total_gb=total_gb,
        free_gb=free_gb,
        used_gb=used_gb,
        fp16_supported=True,
        bf16_supported=bf16_ok,
    )
    logger.info(
        "GPU Pre-Flight Check | %s (cc %s) | Total: %.2f GiB | Free: %.2f GiB | "
        "Used: %.2f GiB | FP16: yes | BF16: %s",
        report.device_name,
        report.compute_capability,
        report.total_gb,
        report.free_gb,
        report.used_gb,
        "yes" if report.bf16_supported else "no",
    )
    if free_gb < warn_below_free_gb:
        logger.warning(
            "Low free GPU VRAM (%.2f GiB < %.2f GiB threshold). Consider lowering batch_size "
            "or max_src_len/max_tgt_len before loading the dataset.",
            free_gb,
            warn_below_free_gb,
        )
    return report

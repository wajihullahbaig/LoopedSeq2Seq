"""Atomic checkpoint management with full RNG resumability, auto-resume, and rollback."""

from __future__ import annotations

import logging
import os
import random
from pathlib import Path
from typing import Any, Optional

import torch
import torch.nn as nn

from looped_seq2seq.config import ExperimentConfig
from looped_seq2seq.precision.fp16_guard import NumericalGuard
from looped_seq2seq.training.scheduler import WarmupCosineScheduler

_DEFAULT_LOGGER = logging.getLogger("looped_seq2seq.checkpoint")


def _atomic_torch_save(payload: dict[str, Any], target_path: Path) -> None:
    target_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = target_path.with_suffix(target_path.suffix + ".tmp")
    torch.save(payload, tmp_path)
    os.replace(tmp_path, target_path)


def capture_rng_state(trainer_rng: Optional[random.Random] = None) -> dict[str, Any]:
    """Capture Python, Trainer, CPU PyTorch, and CUDA RNG states for exact resume."""
    state: dict[str, Any] = {
        "python_random": random.getstate(),
        "torch_cpu": torch.get_rng_state(),
    }
    if trainer_rng is not None:
        state["trainer_rng"] = trainer_rng.getstate()
    if torch.cuda.is_available():
        state["torch_cuda"] = torch.cuda.get_rng_state_all()
    return state


def restore_rng_state(
    rng_state: Optional[dict[str, Any]],
    trainer_rng: Optional[random.Random] = None,
) -> None:
    """Restore previously captured RNG states safely across CPU/CUDA."""
    if not rng_state:
        return
    if "python_random" in rng_state:
        random.setstate(rng_state["python_random"])
    if trainer_rng is not None and "trainer_rng" in rng_state:
        trainer_rng.setstate(rng_state["trainer_rng"])
    if "torch_cpu" in rng_state:
        cpu_state = rng_state["torch_cpu"]
        if isinstance(cpu_state, torch.Tensor):
            torch.set_rng_state(cpu_state.cpu().to(dtype=torch.uint8))
    if "torch_cuda" in rng_state and torch.cuda.is_available():
        cuda_states = rng_state["torch_cuda"]
        if isinstance(cuda_states, list) and len(cuda_states) == torch.cuda.device_count():
            torch.cuda.set_rng_state_all([s.cpu().to(dtype=torch.uint8) for s in cuda_states])


class CheckpointManager:
    """Manage atomic checkpoint writes, pruning, best.pt, last_healthy.pt, and auto-resume."""

    def __init__(
        self,
        output_dir: str | Path,
        keep_last: int = 3,
        logger: Optional[logging.Logger] = None,
    ) -> None:
        self.ckpt_dir = Path(output_dir) / "checkpoints"
        self.ckpt_dir.mkdir(parents=True, exist_ok=True)
        self.keep_last = max(1, int(keep_last))
        self.logger = logger if logger is not None else _DEFAULT_LOGGER

    @property
    def best_path(self) -> Path:
        return self.ckpt_dir / "best.pt"

    @property
    def last_healthy_path(self) -> Path:
        return self.ckpt_dir / "last_healthy.pt"

    @property
    def interrupted_path(self) -> Path:
        return self.ckpt_dir / "interrupted.pt"

    def find_latest_checkpoint(self) -> Optional[Path]:
        """Locate the most recent resumable checkpoint in ``ckpt_dir``."""
        candidates: list[Path] = []
        step_files = sorted(self.ckpt_dir.glob("step_*.pt"))
        if step_files:
            candidates.append(step_files[-1])
        for fallback in (self.interrupted_path, self.last_healthy_path):
            if fallback.exists():
                candidates.append(fallback)
        if not candidates:
            return None
        # Choose newest by modification time so an interrupted checkpoint after step_X wins.
        return max(candidates, key=lambda p: p.stat().st_mtime)

    def _build_payload(
        self,
        model: nn.Module,
        optimizer: torch.optim.Optimizer,
        scheduler: WarmupCosineScheduler,
        guard: NumericalGuard,
        config: ExperimentConfig,
        step: int,
        best_val_loss: float,
        samples_seen: int = 0,
        src_tokens_seen: int = 0,
        tgt_tokens_seen: int = 0,
        tokens_seen: int = 0,
        trainer_rng: Optional[random.Random] = None,
    ) -> dict[str, Any]:
        return {
            "step": int(step),
            "best_val_loss": float(best_val_loss),
            "samples_seen": int(samples_seen),
            "src_tokens_seen": int(src_tokens_seen),
            "tgt_tokens_seen": int(tgt_tokens_seen),
            "tokens_seen": int(tokens_seen),
            "config": config.to_dict(),
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict(),
            "guard": guard.state_dict(),
            "rng_state": capture_rng_state(trainer_rng),
        }

    def save_step(
        self,
        model: nn.Module,
        optimizer: torch.optim.Optimizer,
        scheduler: WarmupCosineScheduler,
        guard: NumericalGuard,
        config: ExperimentConfig,
        step: int,
        best_val_loss: float,
        samples_seen: int = 0,
        src_tokens_seen: int = 0,
        tgt_tokens_seen: int = 0,
        tokens_seen: int = 0,
        trainer_rng: Optional[random.Random] = None,
        is_best: bool = False,
        tag: Optional[str] = None,
    ) -> Path:
        payload = self._build_payload(
            model=model,
            optimizer=optimizer,
            scheduler=scheduler,
            guard=guard,
            config=config,
            step=step,
            best_val_loss=best_val_loss,
            samples_seen=samples_seen,
            src_tokens_seen=src_tokens_seen,
            tgt_tokens_seen=tgt_tokens_seen,
            tokens_seen=tokens_seen,
            trainer_rng=trainer_rng,
        )
        if tag is not None:
            path = self.ckpt_dir / f"{tag}.pt"
            _atomic_torch_save(payload, path)
            self.logger.info(
                "Saved checkpoint %s (step=%d, samples=%d, tokens=%d)",
                path,
                step,
                samples_seen,
                tokens_seen,
            )
            return path

        path = self.ckpt_dir / f"step_{step:07d}.pt"
        _atomic_torch_save(payload, path)
        _atomic_torch_save(payload, self.last_healthy_path)
        self.logger.info(
            "Saved checkpoint %s (step=%d, samples=%d, tokens=%d)",
            path,
            step,
            samples_seen,
            tokens_seen,
        )
        if is_best:
            _atomic_torch_save(payload, self.best_path)
            self.logger.info("Updated best checkpoint %s (best_val_loss=%.4f)", self.best_path, best_val_loss)
        self._prune_step_checkpoints()
        return path

    def _prune_step_checkpoints(self) -> None:
        step_files = sorted(self.ckpt_dir.glob("step_*.pt"))
        excess = len(step_files) - self.keep_last
        for old_file in step_files[: max(0, excess)]:
            old_file.unlink(missing_ok=True)
            self.logger.debug("Pruned old checkpoint %s", old_file)

    @staticmethod
    def load(
        path: str | Path,
        model: nn.Module,
        optimizer: Optional[torch.optim.Optimizer] = None,
        scheduler: Optional[WarmupCosineScheduler] = None,
        guard: Optional[NumericalGuard] = None,
        trainer_rng: Optional[random.Random] = None,
        map_location: str | torch.device = "cpu",
        restore_rng: bool = True,
    ) -> dict[str, Any]:
        """Restore checkpoint state; returns metadata ``step``, ``best_val_loss``, ``samples_seen``."""
        ckpt = torch.load(Path(path), map_location=map_location, weights_only=False)
        model.load_state_dict(ckpt["model"])
        if optimizer is not None and "optimizer" in ckpt:
            optimizer.load_state_dict(ckpt["optimizer"])
        if scheduler is not None and "scheduler" in ckpt:
            scheduler.load_state_dict(ckpt["scheduler"])
        if guard is not None and "guard" in ckpt:
            guard.load_state_dict(ckpt["guard"])
        if restore_rng:
            restore_rng_state(ckpt.get("rng_state"), trainer_rng=trainer_rng)
        return {
            "step": int(ckpt.get("step", 0)),
            "best_val_loss": float(ckpt.get("best_val_loss", float("inf"))),
            "samples_seen": int(ckpt.get("samples_seen", 0)),
            "src_tokens_seen": int(ckpt.get("src_tokens_seen", 0)),
            "tgt_tokens_seen": int(ckpt.get("tgt_tokens_seen", 0)),
            "tokens_seen": int(ckpt.get("tokens_seen", 0)),
            "config": ckpt.get("config"),
        }

"""Learning-rate scheduler and randomized recurrent-depth sampler."""

from __future__ import annotations

import math
import random

import torch


def sample_loop_count(min_loops: int, max_loops: int, rng: random.Random) -> int:
    """Uniformly sample recurrent loop depth ``T`` in ``[min_loops, max_loops]``."""
    if max_loops <= min_loops:
        return int(min_loops)
    return rng.randint(int(min_loops), int(max_loops))


class WarmupCosineScheduler:
    """Linear warmup followed by cosine decay, WSD, or damped sinusoidal cycles with LR backoff."""

    def __init__(
        self,
        optimizer: torch.optim.Optimizer,
        base_lr: float,
        warmup_steps: int,
        total_steps: int,
        min_lr_ratio: float = 0.05,
        schedule_type: str = "cosine",
        wsd_decay_ratio: float = 0.25,
        sin_cycles: float = 5.0,
        sin_amplitude: float = 0.25,
    ) -> None:
        self.optimizer = optimizer
        self.base_lr = float(base_lr)
        self.warmup_steps = max(0, int(warmup_steps))
        self.total_steps = max(1, int(total_steps))
        self.min_lr_ratio = float(min_lr_ratio)
        self.schedule_type = str(schedule_type)
        self.wsd_decay_ratio = float(wsd_decay_ratio)
        self.sin_cycles = float(sin_cycles)
        self.sin_amplitude = float(sin_amplitude)
        self.lr_multiplier: float = 1.0
        self.current_step: int = 0
        self._apply_lr(self.compute_lr(0))

    def compute_lr(self, step: int) -> float:
        s = max(0, step)
        if self.warmup_steps > 0 and s < self.warmup_steps:
            ratio = float(s + 1) / float(self.warmup_steps)
        elif s >= self.total_steps:
            ratio = self.min_lr_ratio
        elif self.schedule_type == "wsd":
            decay_steps = max(1, int(round(self.total_steps * self.wsd_decay_ratio)))
            decay_start = max(self.warmup_steps, self.total_steps - decay_steps)
            if s < decay_start:
                ratio = 1.0
            else:
                progress = float(s - decay_start) / float(max(1, self.total_steps - decay_start))
                cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
                ratio = self.min_lr_ratio + (1.0 - self.min_lr_ratio) * cosine
        elif self.schedule_type == "sinusoidal":
            progress = float(s - self.warmup_steps) / float(
                max(1, self.total_steps - self.warmup_steps)
            )
            cosine_env = self.min_lr_ratio + (1.0 - self.min_lr_ratio) * 0.5 * (
                1.0 + math.cos(math.pi * progress)
            )
            # Damping smoothly shrinks oscillations to 0 near the end so final convergence settles cleanly.
            damping = 1.0 - progress
            wave = 1.0 + self.sin_amplitude * damping * math.sin(
                2.0 * math.pi * self.sin_cycles * progress
            )
            ratio = max(self.min_lr_ratio, cosine_env * wave)
        else:
            progress = float(s - self.warmup_steps) / float(
                max(1, self.total_steps - self.warmup_steps)
            )
            cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
            ratio = self.min_lr_ratio + (1.0 - self.min_lr_ratio) * cosine
        return self.base_lr * ratio * self.lr_multiplier

    def _apply_lr(self, lr: float) -> None:
        for group in self.optimizer.param_groups:
            group["lr"] = lr

    def step(self) -> float:
        lr = self.compute_lr(self.current_step)
        self._apply_lr(lr)
        self.current_step += 1
        return lr

    def get_lr(self) -> float:
        return float(self.optimizer.param_groups[0]["lr"])

    def scale_lr(self, factor: float) -> float:
        """Permanently scale LR multiplier (e.g. after FP16 circuit breaker triggers)."""
        self.lr_multiplier = max(1e-4, self.lr_multiplier * float(factor))
        lr = self.compute_lr(self.current_step)
        self._apply_lr(lr)
        return lr

    def state_dict(self) -> dict[str, float | int]:
        return {
            "current_step": self.current_step,
            "lr_multiplier": self.lr_multiplier,
        }

    def load_state_dict(self, state: dict[str, float | int]) -> None:
        self.current_step = int(state.get("current_step", 0))
        self.lr_multiplier = float(state.get("lr_multiplier", 1.0))
        self._apply_lr(self.compute_lr(self.current_step))

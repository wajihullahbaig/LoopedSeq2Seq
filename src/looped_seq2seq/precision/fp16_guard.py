"""FP16 numerical stability guard: GradScaler, finite checks, circuit breaker, NaN hooks."""

from __future__ import annotations

import math
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Iterator, Optional

import torch
import torch.nn as nn
from torch import Tensor

from looped_seq2seq.config import PrecisionConfig


@dataclass
class StepHealth:
    """Per-step numerical health snapshot reported by ``NumericalGuard``."""

    step_skipped: bool
    overflow_detected: bool
    grad_norm_pre_clip: float
    grad_norm_post_clip: float
    grad_scale: float
    consecutive_skips: int
    overflow_steps_total: int
    nan_loss_events: int
    circuit_breaker_triggered: bool


class PrecisionManager:
    """Resolve autocast dtype safely across CUDA and CPU devices."""

    def __init__(self, config: PrecisionConfig, device: torch.device) -> None:
        self.config = config
        self.device = device
        self.is_cuda = device.type == "cuda"
        if not self.is_cuda:
            self.requested_dtype = config.dtype
            self.effective_dtype = "fp32"
            self.autocast_dtype = torch.float32
            self.use_amp = False
        elif config.dtype == "fp16":
            self.requested_dtype = "fp16"
            self.effective_dtype = "fp16"
            self.autocast_dtype = torch.float16
            self.use_amp = True
        elif config.dtype == "bf16" and torch.cuda.is_bf16_supported():
            self.requested_dtype = "bf16"
            self.effective_dtype = "bf16"
            self.autocast_dtype = torch.bfloat16
            self.use_amp = True
        elif config.dtype == "bf16":
            # Turing (cc 7.5) lacks native BF16 tensor cores -> safe fallback to FP16.
            self.requested_dtype = "bf16"
            self.effective_dtype = "fp16"
            self.autocast_dtype = torch.float16
            self.use_amp = True
        else:
            self.requested_dtype = "fp32"
            self.effective_dtype = "fp32"
            self.autocast_dtype = torch.float32
            self.use_amp = False

    @contextmanager
    def autocast(self) -> Iterator[None]:
        # Disable autocast weight cache so no_grad T-BPTT loops never leak
        # non-differentiable cast weights into gradient-checkpointed loops.
        with torch.amp.autocast(
            device_type=self.device.type,
            dtype=self.autocast_dtype,
            enabled=self.use_amp,
            cache_enabled=False,
        ):
            yield


class NumericalGuard:
    """Guard FP16/mixed-precision training against NaN/Inf loss & gradient corruption."""

    def __init__(self, config: PrecisionConfig, device: torch.device) -> None:
        self.config = config
        self.device = device
        self.is_cuda = device.type == "cuda"
        self.scaler_enabled = config.dtype == "fp16" and self.is_cuda
        self.scaler = torch.amp.GradScaler(
            "cuda" if self.is_cuda else "cpu",
            init_scale=config.init_scale,
            growth_factor=config.growth_factor,
            backoff_factor=config.backoff_factor,
            growth_interval=config.growth_interval,
            enabled=self.scaler_enabled,
        )
        if self.scaler_enabled:
            # Eagerly materialize scale/growth_tracker buffers via public API so
            # backoff/unscale/step are always safe even before the first backward().
            self.scaler.scale(torch.zeros((), device=self.device))
        self.consecutive_skips: int = 0
        self.overflow_steps_total: int = 0
        self.nan_loss_events: int = 0
        self.circuit_breaks_total: int = 0

    def get_scale(self) -> float:
        return float(self.scaler.get_scale()) if self.scaler_enabled else 1.0

    def _backoff_scale(self) -> None:
        if not self.scaler_enabled:
            return
        cur = float(self.scaler.get_scale())
        new_scale = max(self.config.min_scale, cur * self.config.backoff_factor)
        self.scaler.update(new_scale)

    def check_loss_finite(self, loss: Tensor, optimizer: Optional[torch.optim.Optimizer] = None) -> bool:
        """Verify loss finiteness; on NaN/Inf zero grads, back off scaler, and count skip."""
        if bool(torch.isfinite(loss).all().item()):
            return True
        self.nan_loss_events += 1
        self.overflow_steps_total += 1
        self.consecutive_skips += 1
        if optimizer is not None:
            optimizer.zero_grad(set_to_none=True)
        self._backoff_scale()
        return False

    def backward(self, loss: Tensor) -> None:
        """Backward pass routed through ``GradScaler`` when FP16 CUDA is active."""
        self.scaler.scale(loss).backward()

    def _record_skip(self, optimizer: torch.optim.Optimizer) -> StepHealth:
        self.overflow_steps_total += 1
        self.consecutive_skips += 1
        if self.scaler_enabled:
            self.scaler.step(optimizer)
            self.scaler.update()
            cur = float(self.scaler.get_scale())
            if cur < self.config.min_scale:
                self.scaler.update(self.config.min_scale)
        else:
            optimizer.zero_grad(set_to_none=True)
        triggered = self.consecutive_skips >= self.config.max_consecutive_skips
        if triggered:
            self.circuit_breaks_total += 1
        return StepHealth(
            step_skipped=True,
            overflow_detected=True,
            grad_norm_pre_clip=float("inf"),
            grad_norm_post_clip=0.0,
            grad_scale=self.get_scale(),
            consecutive_skips=self.consecutive_skips,
            overflow_steps_total=self.overflow_steps_total,
            nan_loss_events=self.nan_loss_events,
            circuit_breaker_triggered=triggered,
        )

    def step_optimizer(
        self,
        model: nn.Module,
        optimizer: torch.optim.Optimizer,
    ) -> StepHealth:
        """Unscale, check gradient finiteness, clip norms, and safely step optimizer."""
        if self.scaler_enabled:
            self.scaler.unscale_(optimizer)

        grad_norm_tensor = torch.nn.utils.clip_grad_norm_(
            model.parameters(),
            max_norm=self.config.max_grad_norm,
        )
        grad_norm_pre = float(grad_norm_tensor.detach().item())

        if not math.isfinite(grad_norm_pre):
            return self._record_skip(optimizer)

        if self.scaler_enabled:
            prev_scale = self.get_scale()
            self.scaler.step(optimizer)
            self.scaler.update()
            new_scale = self.get_scale()
            if new_scale < prev_scale:
                # GradScaler detected an overflow inside unscaled buffer and skipped update.
                self.overflow_steps_total += 1
                self.consecutive_skips += 1
                triggered = self.consecutive_skips >= self.config.max_consecutive_skips
                if triggered:
                    self.circuit_breaks_total += 1
                return StepHealth(
                    step_skipped=True,
                    overflow_detected=True,
                    grad_norm_pre_clip=grad_norm_pre,
                    grad_norm_post_clip=0.0,
                    grad_scale=new_scale,
                    consecutive_skips=self.consecutive_skips,
                    overflow_steps_total=self.overflow_steps_total,
                    nan_loss_events=self.nan_loss_events,
                    circuit_breaker_triggered=triggered,
                )
        else:
            optimizer.step()

        self.consecutive_skips = 0
        grad_norm_post = min(grad_norm_pre, self.config.max_grad_norm)
        return StepHealth(
            step_skipped=False,
            overflow_detected=False,
            grad_norm_pre_clip=grad_norm_pre,
            grad_norm_post_clip=grad_norm_post,
            grad_scale=self.get_scale(),
            consecutive_skips=0,
            overflow_steps_total=self.overflow_steps_total,
            nan_loss_events=self.nan_loss_events,
            circuit_breaker_triggered=False,
        )

    def reset_circuit_breaker(self) -> None:
        self.consecutive_skips = 0

    def state_dict(self) -> dict[str, object]:
        return {
            "scaler": self.scaler.state_dict() if self.scaler_enabled else None,
            "consecutive_skips": self.consecutive_skips,
            "overflow_steps_total": self.overflow_steps_total,
            "nan_loss_events": self.nan_loss_events,
            "circuit_breaks_total": self.circuit_breaks_total,
        }

    def load_state_dict(self, state: dict[str, object]) -> None:
        if self.scaler_enabled and state.get("scaler") is not None:
            self.scaler.load_state_dict(state["scaler"])  # type: ignore[arg-type]
        self.consecutive_skips = int(state.get("consecutive_skips", 0))  # type: ignore[arg-type]
        self.overflow_steps_total = int(state.get("overflow_steps_total", 0))  # type: ignore[arg-type]
        self.nan_loss_events = int(state.get("nan_loss_events", 0))  # type: ignore[arg-type]
        self.circuit_breaks_total = int(state.get("circuit_breaks_total", 0))  # type: ignore[arg-type]


def _inspect_tensors(obj: object, name: str, phase: str) -> None:
    if isinstance(obj, Tensor):
        if not obj.is_floating_point():
            return
        if not bool(torch.isfinite(obj).all().item()):
            n_nan = int(torch.isnan(obj).sum().item())
            n_inf = int(torch.isinf(obj).sum().item())
            finite = obj[torch.isfinite(obj)]
            f_min = float(finite.min().item()) if finite.numel() > 0 else float("nan")
            f_max = float(finite.max().item()) if finite.numel() > 0 else float("nan")
            raise FloatingPointError(
                f"Non-finite tensor detected in {phase} of module '{name}': "
                f"shape={tuple(obj.shape)}, dtype={obj.dtype}, "
                f"nan={n_nan}, inf={n_inf}, finite_range=[{f_min:.3e}, {f_max:.3e}]"
            )
    elif isinstance(obj, (tuple, list)):
        for item in obj:
            _inspect_tensors(item, name, phase)


class NaNDebugHooks:
    """Context manager attaching forward/backward NaN/Inf detectors to every leaf module."""

    def __init__(self, model: nn.Module) -> None:
        self.model = model
        self._handles: list[torch.utils.hooks.RemovableHandle] = []

    def __enter__(self) -> "NaNDebugHooks":
        for name, module in self.model.named_modules():
            if len(list(module.children())) > 0:
                continue

            def _fwd_hook(_mod: nn.Module, _inp: object, out: object, mod_name: str = name) -> None:
                _inspect_tensors(out, mod_name, phase="forward")

            def _bwd_hook(_mod: nn.Module, grad_inp: object, grad_out: object, mod_name: str = name) -> None:
                _inspect_tensors(grad_out, mod_name, phase="backward(grad_output)")
                _inspect_tensors(grad_inp, mod_name, phase="backward(grad_input)")

            self._handles.append(module.register_forward_hook(_fwd_hook))
            self._handles.append(module.register_full_backward_hook(_bwd_hook))
        return self

    def __exit__(self, exc_type: object, exc: object, tb: object) -> None:
        for handle in self._handles:
            handle.remove()
        self._handles.clear()

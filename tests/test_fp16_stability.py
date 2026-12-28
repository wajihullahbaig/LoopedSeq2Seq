"""CUDA FP16 stability stress tests, fault injection, and 16 GB VRAM budget verification."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch

from looped_seq2seq.config import ExperimentConfig, LoopConfig, ModelConfig, PrecisionConfig
from looped_seq2seq.model.seq2seq import LoopedSeq2SeqModel
from looped_seq2seq.precision.fp16_guard import NaNDebugHooks, NumericalGuard, PrecisionManager
from looped_seq2seq.training.trainer import build_optimizer

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA GPU required")


def _cuda_test_model(d_model: int = 128, n_heads: int = 4, vocab_size: int = 128) -> LoopedSeq2SeqModel:
    enc = LoopConfig(
        num_core_layers=1,
        num_prelude_layers=1,
        num_coda_layers=1,
        train_loops_min=2,
        train_loops_max=6,
        eval_loops=6,
        bptt_steps=4,
        gradient_checkpointing=True,
        use_exit_gate=False,
        exit_kl_weight=0.0,
    )
    dec = LoopConfig(
        num_core_layers=1,
        num_prelude_layers=1,
        num_coda_layers=1,
        train_loops_min=2,
        train_loops_max=6,
        eval_loops=6,
        bptt_steps=4,
        gradient_checkpointing=True,
        use_exit_gate=True,
        exit_kl_weight=0.05,
    )
    cfg = ModelConfig(
        vocab_size=vocab_size,
        d_model=d_model,
        n_heads=n_heads,
        d_ff=d_model * 3,
        dropout=0.0,
        logit_soft_cap=30.0,
        encoder_loop=enc,
        decoder_loop=dec,
    )
    return LoopedSeq2SeqModel(cfg).cuda()


def test_32_loop_fp16_forward_backward_zero_nan() -> None:
    model = _cuda_test_model()
    prec = PrecisionManager(PrecisionConfig(dtype="fp16"), torch.device("cuda"))
    src = torch.randint(4, 120, (2, 16), device="cuda")
    tgt = torch.randint(4, 120, (2, 16), device="cuda")
    with prec.autocast():
        out = model(src_ids=src, tgt_ids=tgt, labels=tgt, enc_loops=32, dec_loops=32)
    assert out.loss is not None and torch.isfinite(out.loss)
    assert torch.isfinite(out.logits).all()
    out.loss.backward()
    for name, p in model.named_parameters():
        if p.grad is not None:
            assert torch.isfinite(p.grad).all(), f"Non-finite grad in {name}"


def test_adversarial_all_pad_and_all_ignore_labels_and_soft_cap() -> None:
    model = _cuda_test_model()
    prec = PrecisionManager(PrecisionConfig(dtype="fp16"), torch.device("cuda"))
    with torch.no_grad():
        model.embedding.weight.mul_(100.0)
        model.embedding.weight[0].zero_()

    src = torch.randint(4, 120, (2, 16), device="cuda")
    src_mask = torch.ones((2, 16), device="cuda", dtype=torch.bool)
    src[1].zero_()
    src_mask[1].zero_()  # All-pad row
    tgt = torch.randint(4, 120, (2, 16), device="cuda")
    tgt_mask = torch.ones((2, 16), device="cuda", dtype=torch.bool)
    labels = torch.full((2, 16), -100, device="cuda", dtype=torch.long)  # All-ignored labels

    with prec.autocast():
        out = model(
            src_ids=src,
            src_mask=src_mask,
            tgt_ids=tgt,
            tgt_mask=tgt_mask,
            labels=labels,
            enc_loops=4,
            dec_loops=4,
        )
    assert out.loss is not None and torch.isfinite(out.loss)
    assert torch.isfinite(out.logits).all()
    assert float(out.logits.abs().max().item()) <= model.config.logit_soft_cap + 1e-3


def test_numerical_guard_fault_injection_and_nan_hooks() -> None:
    device = torch.device("cuda")
    model = _cuda_test_model(d_model=64, n_heads=4, vocab_size=64)
    p_cfg = PrecisionConfig(dtype="fp16", init_scale=1024.0, max_consecutive_skips=3)
    guard = NumericalGuard(p_cfg, device)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, eps=1e-6)

    # 1. NaN loss injection
    nan_loss = torch.tensor(float("nan"), device=device)
    assert not guard.check_loss_finite(nan_loss, opt)
    assert guard.nan_loss_events == 1
    assert guard.get_scale() == pytest.approx(512.0)

    # 2. Inf gradient injection -> weights untouched, overflow counted, circuit breaker fires
    snap = model.embedding.weight.detach().clone()
    guard.reset_circuit_breaker()
    for step_idx in range(3):
        opt.zero_grad(set_to_none=True)
        model.embedding.weight.grad = torch.full_like(model.embedding.weight, float("inf"))
        health = guard.step_optimizer(model, opt)
        assert health.step_skipped
        assert health.overflow_detected
        if step_idx < 2:
            assert not health.circuit_breaker_triggered
        else:
            assert health.circuit_breaker_triggered
    assert torch.equal(model.embedding.weight.detach(), snap)

    # 3. NaNDebugHooks pinpoints the exact offending module
    target_mod = model.encoder.final_norm

    def _inject_nan(_m: torch.nn.Module, _inp: object, out: torch.Tensor) -> torch.Tensor:
        return torch.full_like(out, float("nan"))

    injector = target_mod.register_forward_hook(_inject_nan)
    try:
        with pytest.raises(FloatingPointError, match="encoder\\.final_norm"):
            with NaNDebugHooks(model):
                src = torch.randint(4, 60, (1, 8), device=device)
                tgt = torch.randint(4, 60, (1, 8), device=device)
                model(src_ids=src, tgt_ids=tgt, enc_loops=2, dec_loops=2)
    finally:
        injector.remove()


def test_base_16gb_wmt14_fits_vram_budget() -> None:
    cfg_path = Path(__file__).resolve().parents[1] / "configs" / "base_16gb_wmt14.yaml"
    cfg = ExperimentConfig.from_yaml(cfg_path)
    device = torch.device("cuda")
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(device)

    model = LoopedSeq2SeqModel(cfg.model).to(device)
    precision = PrecisionManager(cfg.precision, device)
    guard = NumericalGuard(cfg.precision, device)
    opt = build_optimizer(model, cfg)

    bs = cfg.train.batch_size
    s_len = cfg.data.max_src_len
    t_len = cfg.data.max_tgt_len
    src = torch.randint(4, cfg.model.vocab_size, (bs, s_len), device=device)
    tgt = torch.randint(4, cfg.model.vocab_size, (bs, t_len), device=device)
    labels = torch.randint(4, cfg.model.vocab_size, (bs, t_len), device=device)

    for _ in range(2):
        opt.zero_grad(set_to_none=True)
        with precision.autocast():
            out = model(
                src_ids=src,
                tgt_ids=tgt,
                labels=labels,
                enc_loops=cfg.model.encoder_loop.train_loops_max,
                dec_loops=cfg.model.decoder_loop.train_loops_max,
                label_smoothing=cfg.optim.label_smoothing,
            )
        assert out.loss is not None and guard.check_loss_finite(out.loss, opt)
        guard.backward(out.loss)
        guard.step_optimizer(model, opt)

    peak_gb = torch.cuda.max_memory_allocated(device) / (1024 ** 3)
    assert peak_gb < 13.5, f"Peak VRAM {peak_gb:.2f} GiB exceeded 13.5 GiB budget"


def test_zero_token_rmsnorm_fp16_no_backward_nan() -> None:
    """Regression: exact-zero pad token at decoder pos 0 must never explode chained RMSNorms."""
    device = torch.device("cuda")
    model = _cuda_test_model(d_model=512, n_heads=8, vocab_size=256)
    prec = PrecisionManager(PrecisionConfig(dtype="fp16"), device)
    src = torch.randint(4, 250, (4, 32), device=device)
    tgt = torch.randint(4, 250, (4, 32), device=device)
    tgt[:, 0] = 0  # Frozen exact-zero pad embedding at pos 0
    labels = torch.randint(4, 250, (4, 32), device=device)

    for scale in (1.0, 16384.0):
        model.zero_grad(set_to_none=True)
        with prec.autocast():
            out = model(
                src_ids=src,
                tgt_ids=tgt,
                tgt_mask=torch.ones_like(tgt, dtype=torch.bool),
                labels=labels,
                enc_loops=4,
                dec_loops=4,
            )
        assert out.loss is not None and torch.isfinite(out.loss)
        (out.loss * scale).backward()
        for name, p in model.named_parameters():
            if p.grad is not None:
                assert torch.isfinite(p.grad).all(), f"Non-finite grad in {name} at scale={scale}"

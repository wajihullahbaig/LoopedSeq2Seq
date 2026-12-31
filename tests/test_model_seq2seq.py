"""Tests for the dual-looped Encoder-Decoder Transformer model."""

from __future__ import annotations

import copy

import pytest
import torch

from looped_seq2seq.config import LoopConfig, ModelConfig
from looped_seq2seq.model.seq2seq import LoopedSeq2SeqModel


def _tiny_config(
    residual_mode: str = "infiloop",
    use_router: bool = True,
    grad_ckpt: bool = False,
    bptt_steps: int = 3,
    use_exit_gate: bool = True,
) -> ModelConfig:
    enc = LoopConfig(
        num_core_layers=1,
        num_prelude_layers=1,
        num_coda_layers=1,
        train_loops_min=2,
        train_loops_max=4,
        eval_loops=4,
        bptt_steps=bptt_steps,
        residual_mode=residual_mode,  # type: ignore[arg-type]
        use_exit_gate=False,
        exit_kl_weight=0.0,
        gradient_checkpointing=grad_ckpt,
    )
    dec = LoopConfig(
        num_core_layers=1,
        num_prelude_layers=1,
        num_coda_layers=1,
        train_loops_min=2,
        train_loops_max=4,
        eval_loops=4,
        bptt_steps=bptt_steps,
        residual_mode=residual_mode,  # type: ignore[arg-type]
        use_exit_gate=use_exit_gate,
        exit_kl_weight=0.05 if use_exit_gate else 0.0,
        gradient_checkpointing=grad_ckpt,
    )
    return ModelConfig(
        vocab_size=64,
        pad_token_id=0,
        bos_token_id=1,
        eos_token_id=2,
        d_model=64,
        n_heads=4,
        d_ff=128,
        dropout=0.0,
        max_seq_len=64,
        use_cross_memory_router=use_router,
        trajectory_contraction_weight=0.01,
        encoder_loop=enc,
        decoder_loop=dec,
    )


@pytest.mark.parametrize("residual_mode", ["infiloop", "carry_last"])
@pytest.mark.parametrize("use_router", [True, False])
def test_dual_looped_forward_backward_shapes(residual_mode: str, use_router: bool) -> None:
    cfg = _tiny_config(residual_mode=residual_mode, use_router=use_router)
    model = LoopedSeq2SeqModel(cfg)
    src = torch.randint(4, 60, (2, 8))
    tgt = torch.randint(4, 60, (2, 6))
    labels = tgt.clone()
    out = model(src_ids=src, tgt_ids=tgt, labels=labels, enc_loops=4, dec_loops=4)
    assert out.logits.shape == (2, 6, 64)
    assert out.loss is not None and torch.isfinite(out.loss)
    assert out.contraction_loss is not None and torch.isfinite(out.contraction_loss)
    if use_router:
        assert out.cross_router_weights is not None
        assert len(out.cross_router_weights) == 3
        assert sum(out.cross_router_weights) == pytest.approx(1.0, abs=1e-4)
    else:
        assert out.cross_router_weights is None
    out.loss.backward()
    for name, p in model.named_parameters():
        if p.grad is not None:
            assert torch.isfinite(p.grad).all(), f"Non-finite grad in {name}"


def test_mlm_auxiliary_loss_and_repetition_free_generate() -> None:
    cfg = _tiny_config()
    model = LoopedSeq2SeqModel(cfg)
    src = torch.randint(5, 60, (2, 10))
    tgt = torch.randint(5, 60, (2, 8))
    labels = tgt.clone()
    mlm_labels = torch.full_like(src, -100)
    mlm_labels[0, 2] = src[0, 2]
    mlm_labels[1, 5] = src[1, 5]
    src[0, 2] = 4
    src[1, 5] = 4
    out = model(
        src_ids=src,
        tgt_ids=tgt,
        labels=labels,
        enc_loops=2,
        dec_loops=2,
        mlm_labels=mlm_labels,
        mlm_loss_weight=0.25,
    )
    assert out.mlm_loss is not None and torch.isfinite(out.mlm_loss)
    assert 0.0 <= out.mlm_acc <= 1.0
    assert out.loss is not None and torch.isfinite(out.loss)
    out.loss.backward()
    assert model.embedding.weight.grad is not None and torch.isfinite(model.embedding.weight.grad).all()

    gen = model.generate(
        src_ids=src,
        max_new_tokens=12,
        enc_loops=2,
        dec_loops=2,
        repetition_penalty=1.2,
        no_repeat_ngram_size=3,
    )
    assert gen.shape[0] == 2 and gen.shape[1] >= 2


def test_loop_lora_and_wsd_scheduler() -> None:
    from looped_seq2seq.training.scheduler import WarmupCosineScheduler

    cfg = _tiny_config()
    cfg.use_loop_lora = True
    cfg.loop_lora_rank = 8
    cfg.loop_lora_max_steps = 6
    model = LoopedSeq2SeqModel(cfg)
    assert model.encoder.loop_lora is not None and model.decoder.loop_lora is not None
    src = torch.randint(4, 60, (2, 8))
    tgt = torch.randint(4, 60, (2, 6))
    # Extrapolation past loop_lora_max_steps must clamp cleanly without error.
    out = model(src_ids=src, tgt_ids=tgt, labels=tgt, enc_loops=8, dec_loops=8)
    assert out.loss is not None and torch.isfinite(out.loss)
    out.loss.backward()
    assert model.encoder.loop_lora.B.grad is not None and torch.isfinite(model.encoder.loop_lora.B.grad).all()
    assert model.decoder.loop_lora.B.grad is not None and torch.isfinite(model.decoder.loop_lora.B.grad).all()

    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    sched = WarmupCosineScheduler(
        opt, base_lr=1e-3, warmup_steps=10, total_steps=100, min_lr_ratio=0.1,
        schedule_type="wsd", wsd_decay_ratio=0.2,
    )
    assert sched.compute_lr(10) == pytest.approx(1e-3, rel=1e-5)
    assert sched.compute_lr(50) == pytest.approx(1e-3, rel=1e-5)
    assert sched.compute_lr(79) == pytest.approx(1e-3, rel=1e-5)
    assert sched.compute_lr(90) < 1e-3
    assert sched.compute_lr(100) == pytest.approx(1e-4, rel=1e-5)

    # Damped sinusoidal LR scheduler (used by 200k profile).
    sin_sched = WarmupCosineScheduler(
        opt, base_lr=1e-3, warmup_steps=10, total_steps=110, min_lr_ratio=0.05,
        schedule_type="sinusoidal", sin_cycles=5.0, sin_amplitude=0.25,
    )
    assert sin_sched.compute_lr(10) == pytest.approx(1e-3, rel=1e-5)
    # First cycle peak (~quarter of first cycle: step 10 + 5 = 15) exceeds base_lr * env.
    assert sin_sched.compute_lr(15) > 1.1e-3
    # First cycle trough (~three-quarters: step 10 + 15 = 25) dips below peak.
    assert sin_sched.compute_lr(25) < sin_sched.compute_lr(15)
    # Always respects min_lr floor and lands smoothly at min_lr at total_steps.
    vals = [sin_sched.compute_lr(s) for s in range(111)]
    assert all(v >= 0.0 for v in vals)
    assert sin_sched.compute_lr(110) == pytest.approx(5e-5, rel=1e-5)


def test_gradient_checkpointing_parity() -> None:
    torch.manual_seed(7)
    cfg_no = _tiny_config(grad_ckpt=False, bptt_steps=3)
    cfg_yes = copy.deepcopy(cfg_no)
    cfg_yes.encoder_loop.gradient_checkpointing = True
    cfg_yes.decoder_loop.gradient_checkpointing = True

    m_no = LoopedSeq2SeqModel(cfg_no)
    m_yes = LoopedSeq2SeqModel(cfg_yes)
    m_yes.load_state_dict(m_no.state_dict())

    src = torch.randint(4, 60, (2, 8))
    tgt = torch.randint(4, 60, (2, 8))
    labels = tgt.clone()

    o_no = m_no(src_ids=src, tgt_ids=tgt, labels=labels, enc_loops=4, dec_loops=4)
    o_yes = m_yes(src_ids=src, tgt_ids=tgt, labels=labels, enc_loops=4, dec_loops=4)
    assert o_no.loss is not None and o_yes.loss is not None
    assert torch.allclose(o_no.loss, o_yes.loss, atol=1e-5)

    o_no.loss.backward()
    o_yes.loss.backward()
    for (n1, p1), (_, p2) in zip(m_no.named_parameters(), m_yes.named_parameters()):
        if p1.grad is None:
            assert p2.grad is None
        else:
            assert p2.grad is not None
            assert torch.allclose(p1.grad, p2.grad, atol=1e-4), f"Grad mismatch in {n1}"


def test_truncated_bptt_limits_supervised_states() -> None:
    cfg = _tiny_config(bptt_steps=2, use_exit_gate=True)
    model = LoopedSeq2SeqModel(cfg)
    model.train()
    src = torch.randint(4, 60, (2, 8))
    tgt = torch.randint(4, 60, (2, 8))
    out = model(src_ids=src, tgt_ids=tgt, labels=tgt, enc_loops=6, dec_loops=6)
    assert out.dec_output is not None
    assert len(out.dec_output.loop_states) == 2
    assert len(out.loss_by_loop) == 2
    assert out.loss is not None
    out.loss.backward()
    assert model.encoder.core[0].self_attn.qkv_proj.weight.grad is not None


def test_extrapolation_and_generate_eos_stopping() -> None:
    cfg = _tiny_config()
    model = LoopedSeq2SeqModel(cfg)
    src = torch.randint(4, 60, (2, 8))
    tgt = torch.randint(4, 60, (2, 8))
    model.eval()
    out = model(src_ids=src, tgt_ids=tgt, enc_loops=12, dec_loops=12)
    assert out.enc_output is not None and out.enc_output.loops_executed == 12
    assert out.dec_output is not None and out.dec_output.loops_executed == 12
    assert torch.isfinite(out.logits).all()

    gen = model.generate(src_ids=src, max_new_tokens=10, enc_loops=8, dec_loops=8)
    assert gen.size(0) == 2
    assert gen.size(1) <= 11
    assert torch.all(gen[:, 0] == cfg.bos_token_id)

    # Bias lm_head to emit EOS immediately -> verify early stop after 1 token.
    with torch.no_grad():
        if cfg.tie_embeddings:
            # Disable tying temporarily just for this synthetic EOS test.
            model.lm_head = torch.nn.Linear(cfg.d_model, cfg.vocab_size, bias=True)
            torch.nn.init.zeros_(model.lm_head.weight)
            model.lm_head.bias.fill_(-5.0)
            model.lm_head.bias[cfg.eos_token_id] = 10.0
    gen_eos = model.generate(src_ids=src, max_new_tokens=10, enc_loops=2, dec_loops=2)
    assert gen_eos.size(1) == 2
    assert torch.all(gen_eos[:, 1] == cfg.eos_token_id)


@pytest.mark.parametrize("n_kv_heads", [1, 2])
def test_grouped_query_attention_shapes_cache_and_savings(n_kv_heads: int) -> None:
    cfg_mha = _tiny_config()
    cfg_gqa = _tiny_config()
    cfg_gqa.n_kv_heads = n_kv_heads

    m_mha = LoopedSeq2SeqModel(cfg_mha)
    m_gqa = LoopedSeq2SeqModel(cfg_gqa)

    ps_mha = m_mha.parameter_summary()
    ps_gqa = m_gqa.parameter_summary()
    assert ps_gqa["n_kv_heads"] == n_kv_heads
    assert ps_gqa["physical_params"] < ps_mha["physical_params"]

    src = torch.randint(4, 60, (2, 8))
    tgt = torch.randint(4, 60, (2, 6))
    out = m_gqa(src_ids=src, tgt_ids=tgt, labels=tgt, enc_loops=3, dec_loops=3)
    assert out.logits.shape == (2, 6, 64)
    assert out.loss is not None and torch.isfinite(out.loss)
    out.loss.backward()
    for name, p in m_gqa.named_parameters():
        if p.grad is not None:
            assert torch.isfinite(p.grad).all(), f"Non-finite grad in {name}"

    # Verify KV cache stores only n_kv_heads unexpanded heads (group_size memory savings).
    mem = torch.randn(2, 8, cfg_gqa.d_model)
    k_mem, v_mem = m_gqa.decoder.core[0].project_memory(mem)
    assert k_mem.shape == (2, n_kv_heads, 8, cfg_gqa.d_model // cfg_gqa.n_heads)
    assert v_mem.shape == (2, n_kv_heads, 8, cfg_gqa.d_model // cfg_gqa.n_heads)

    gen = m_gqa.generate(src_ids=src, max_new_tokens=6, enc_loops=2, dec_loops=2)
    assert gen.shape[0] == 2 and gen.shape[1] >= 2

    bad_cfg = _tiny_config()
    bad_cfg.n_kv_heads = 3
    with pytest.raises(ValueError, match="divisible"):
        bad_cfg.validate()

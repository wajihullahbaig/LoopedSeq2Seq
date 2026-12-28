"""Tests for looped-transformer recurrence primitives and experimental novelties."""

from __future__ import annotations

import math

import pytest
import torch

from looped_seq2seq.model.recurrence import (
    AdaptiveExitGate,
    CrossDepthMemoryRouter,
    InfiLoopResidual,
    InputInjectionAdapter,
    RecurrentDepthModulator,
    compute_contraction_loss,
    compute_exit_distribution,
    ouro_kl_to_uniform,
)


def test_input_injection_identity_like_init() -> None:
    adapter = InputInjectionAdapter(d_model=32)
    state = torch.randn(2, 6, 32)
    anchor = torch.randn(2, 6, 32)
    out = adapter(state, anchor)
    expected = 0.5 * adapter.norm_state(state) + 0.5 * adapter.norm_anchor(anchor)
    assert torch.allclose(out, expected, atol=1e-5)


def test_recurrent_depth_modulator_zero_init_identity() -> None:
    rdm = RecurrentDepthModulator(d_model=32)
    h = torch.randn(2, 5, 32)
    assert torch.allclose(rdm(h, step_idx=0), h, atol=1e-6)
    assert torch.allclose(rdm(h, step_idx=7), h, atol=1e-6)

    with torch.no_grad():
        rdm.mlp[-1].weight.fill_(0.05)
    assert not torch.allclose(rdm(h, step_idx=0), rdm(h, step_idx=3))


def test_infiloop_matches_exact_decayed_attention_closed_form() -> None:
    torch.manual_seed(0)
    infiloop = InfiLoopResidual(d_model=16, init_beta=0.8)
    with torch.no_grad():
        torch.nn.init.normal_(infiloop.scorer.weight, std=0.3)
        torch.nn.init.normal_(infiloop.scorer.bias, std=0.2)

    beta = infiloop.beta_value
    steps = 8
    proposals = [torch.randn(2, 4, 16) for _ in range(steps)]
    s, d = infiloop.init_state(proposals[0], init_d=0.0)

    e_list: list[torch.Tensor] = []
    for h_t in proposals:
        score = infiloop.scorer(infiloop.norm(h_t)).clamp(-6.0, 6.0)
        e_list.append(torch.exp(score))
        s, d, _ = infiloop.step(s, d, h_t)

    # Closed-form decayed weighted average over k=0..steps-1
    num = torch.zeros_like(proposals[0])
    den = torch.zeros_like(d)
    for k, (h_k, e_k) in enumerate(zip(proposals, e_list)):
        decay = beta ** (steps - 1 - k)
        num = num + decay * e_k * h_k
        den = den + decay * e_k
    expected = num / den
    assert torch.allclose(s, expected, atol=1e-5)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for FP16 test")
def test_infiloop_200_steps_fp16_cuda_stability() -> None:
    device = torch.device("cuda")
    infiloop = InfiLoopResidual(d_model=64, init_beta=0.85).to(device)
    x0 = torch.randn(2, 8, 64, device=device, dtype=torch.float16)
    s, d = infiloop.init_state(x0)
    with torch.amp.autocast(device_type="cuda", dtype=torch.float16):
        for _ in range(200):
            prop = s + torch.randn_like(s) * 0.5
            s, d, gamma = infiloop.step(s, d, prop)
            assert torch.isfinite(s).all()
            assert torch.isfinite(d).all()
            assert 0.0 <= float(gamma.item()) <= 1.0


def test_adaptive_exit_gate_and_ouro_kl() -> None:
    gate = AdaptiveExitGate(d_model=32)
    h = torch.randn(3, 6, 32)
    mask = torch.tensor(
        [
            [1, 1, 1, 0, 0, 0],
            [1, 1, 1, 1, 1, 1],
            [1, 0, 0, 0, 0, 0],
        ],
        dtype=torch.bool,
    )
    lambdas = [gate(h + 0.1 * t, mask=mask) for t in range(5)]
    probs = compute_exit_distribution(lambdas)
    assert probs.shape == (5, 3)
    assert torch.allclose(probs.sum(dim=0), torch.ones(3), atol=1e-5)

    uniform = torch.full((4, 2), 0.25)
    kl_u, ent_u, depth_u = ouro_kl_to_uniform(uniform)
    assert float(kl_u.item()) == pytest.approx(0.0, abs=1e-5)
    assert float(ent_u.item()) == pytest.approx(math.log(4.0), abs=1e-5)
    assert float(depth_u.item()) == pytest.approx(2.5, abs=1e-5)

    peaked = torch.tensor([[0.97, 0.01, 0.01, 0.01]]).T
    kl_p, _, _ = ouro_kl_to_uniform(peaked)
    assert float(kl_p.item()) > 0.5


def test_cross_depth_memory_router_and_contraction_loss() -> None:
    router = CrossDepthMemoryRouter(d_model=32, num_depths=3)
    m0 = torch.zeros(2, 5, 32)
    m1 = torch.ones(2, 5, 32)
    m2 = torch.full((2, 5, 32), 2.0)
    blended, weights = router((m0, m1, m2), step_idx=0)
    assert blended.shape == m0.shape
    assert torch.allclose(weights.sum(), torch.tensor(1.0), atol=1e-5)
    assert float(weights[-1].item()) > 0.7  # initialized deep-biased

    # Strictly contracting deltas -> zero loss
    contracting = [torch.ones(2, 4, 8) * 1.0, torch.ones(2, 4, 8) * 0.8, torch.ones(2, 4, 8) * 0.6]
    assert float(compute_contraction_loss(contracting, alpha=0.95).item()) == pytest.approx(0.0, abs=1e-6)

    # Expanding deltas -> strictly positive loss with finite gradients
    d0 = torch.full((2, 4, 8), 0.5, requires_grad=True)
    d1 = torch.full((2, 4, 8), 1.5, requires_grad=True)
    loss = compute_contraction_loss([d0, d1], alpha=0.95)
    assert float(loss.item()) > 0.5
    loss.backward()
    assert torch.isfinite(d0.grad).all()
    assert torch.isfinite(d1.grad).all()

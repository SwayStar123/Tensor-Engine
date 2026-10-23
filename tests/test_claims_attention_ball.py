"""Claims and finite-dimensional numerical checks for attention-init backward small balls."""
from __future__ import annotations

import torch

from tensor_engine import torch_ops
from tensor_engine.claims import (
    ATTENTION_ONE_DIM_NORM_VJP_ZERO,
    ATTENTION_KEY_CONSTANTS_POSITIVE,
    ATTENTION_NONUNIFORM_GAIN_PROJECTION_COUNTEREXAMPLE,
    ATTENTION_QUERY_CONSTANTS_POSITIVE,
    ATTENTION_QUERY_CONDITIONAL_TRACE,
    ATTENTION_QUERY_PROBABILITY_ASSEMBLY,
    ATTENTION_QUERY_SPREAD,
    ATTENTION_REVERSE_MARKOV,
    ATTENTION_SCALAR_GAIN_NORM_VJP,
    ATTENTION_SCORE_BOUND,
    ATTENTION_SPREAD_RADIUS_EVENT,
    ATTENTION_SINGLE_KEY_ZERO,
    ATTENTION_VALUE_BACKWARD_ENERGY,
    CONDITIONAL_GAUSSIAN_MATRIX_SMALL_BALL,
    GAUSSIAN_MATRIX_FOURTH,
    GAUSSIAN_MATRIX_SMALL_BALL,
    GAUSSIAN_NORM_MOMENTS,
    GAUSSIAN_NORM_SMALL_BALL,
    GAUSSIAN_RMS_DIRECTION_MOMENT,
    PALEY_ZYGMUND,
    PALEY_ZYGMUND_FINITE,
)
from tensor_engine.primitives.softmax import softmax


def test_attention_ball_claims_name_executed_ops_and_law() -> None:
    statements = " ".join(
        claim.statement
        for claim in (
            ATTENTION_VALUE_BACKWARD_ENERGY,
            ATTENTION_SINGLE_KEY_ZERO,
            ATTENTION_ONE_DIM_NORM_VJP_ZERO,
            ATTENTION_NONUNIFORM_GAIN_PROJECTION_COUNTEREXAMPLE,
            ATTENTION_SCORE_BOUND,
            GAUSSIAN_MATRIX_FOURTH,
            GAUSSIAN_MATRIX_SMALL_BALL,
            GAUSSIAN_NORM_MOMENTS,
            GAUSSIAN_NORM_SMALL_BALL,
            PALEY_ZYGMUND,
            PALEY_ZYGMUND_FINITE,
            CONDITIONAL_GAUSSIAN_MATRIX_SMALL_BALL,
            ATTENTION_REVERSE_MARKOV,
            ATTENTION_SPREAD_RADIUS_EVENT,
            ATTENTION_SCALAR_GAIN_NORM_VJP,
            ATTENTION_QUERY_CONSTANTS_POSITIVE,
            ATTENTION_QUERY_CONDITIONAL_TRACE,
            ATTENTION_QUERY_SPREAD,
            ATTENTION_QUERY_PROBABILITY_ASSEMBLY,
            ATTENTION_KEY_CONSTANTS_POSITIVE,
            GAUSSIAN_RMS_DIRECTION_MOMENT,
        )
    )
    for text in ("attention_init_law", "Ops.attendBackV", "causal softmax", "Ops.rmsnormGainVjp"):
        assert text in statements
    for clause in ("independent N(0,s^2 I_d)", "a is N(0,sigma^2 I_K)", "u is N(0,sigma_u^2 I_d)"):
        assert clause in statements
    assert "E||Mg||^4 <= 3||M||_F^4" in GAUSSIAN_MATRIX_FOURTH.statement
    assert "E||g||^4=d(d+2)" in GAUSSIAN_NORM_MOMENTS.statement
    assert "finite Cauchy--Schwarz" in PALEY_ZYGMUND_FINITE.statement
    assert "(1-theta)^2 mu^2/nu" in PALEY_ZYGMUND_FINITE.statement
    assert "P(Y >= theta E[Y]) >= (1-theta)^2 E[Y]^2/E[Y^2]" in PALEY_ZYGMUND.statement
    assert "P(||Mg||^2 >= theta||M||_F^2) >= (1-theta)^2/3" in GAUSSIAN_MATRIX_SMALL_BALL.statement
    assert "P(||g||^2 >= theta*d) >= (1-theta)^2*d/(d+2)" in GAUSSIAN_NORM_SMALL_BALL.statement
    assert "explicit product probability space Omega1 x Omega2" in CONDITIONAL_GAUSSIAN_MATRIX_SMALL_BALL.statement
    assert "ofReal((1-theta)^2/3)" in CONDITIONAL_GAUSSIAN_MATRIX_SMALL_BALL.statement
    assert "|z|<=f*d*g_hi^2" in ATTENTION_SCORE_BOUND.statement
    assert "exp(-2*f*d*g_hi^2)/K" in ATTENTION_SCORE_BOUND.statement
    assert "s^2/R^2<beta_q" in ATTENTION_QUERY_CONSTANTS_POSITIVE.statement
    assert "remaining law-to-event W_q inequality is not claimed" in ATTENTION_QUERY_CONSTANTS_POSITIVE.statement
    assert "K*s^2/R^2<beta_k" in ATTENTION_KEY_CONSTANTS_POSITIVE.statement
    assert "executed W_k inequality remain open" in ATTENTION_KEY_CONSTANTS_POSITIVE.statement
    assert "squared norm 1/8" in ATTENTION_NONUNIFORM_GAIN_PROJECTION_COUNTEREXAMPLE.statement
    assert "cannot be claimed under Setting S as written" in ATTENTION_NONUNIFORM_GAIN_PROJECTION_COUNTEREXAMPLE.statement
    assert "delta_i=(gamma/rho_q)" in ATTENTION_SCALAR_GAIN_NORM_VJP.statement
    assert "conditional covariance trace" in ATTENTION_QUERY_CONDITIONAL_TRACE.statement
    assert "m=exp(-2B)/K" in ATTENTION_QUERY_CONDITIONAL_TRACE.statement
    assert "E[S_q]=(K-1)(d-1)gamma^2" in ATTENTION_QUERY_SPREAD.statement
    assert "c*(beta-eta)" in ATTENTION_QUERY_PROBABILITY_ASSEMBLY.statement
    assert "E[k k^T/(||k||^2/d)]=I_d" in GAUSSIAN_RMS_DIRECTION_MOMENT.statement
    assert "P(S>=alpha*mu and rho2<=R^2)>=" in ATTENTION_SPREAD_RADIUS_EVENT.statement
    assert "beta_q-s^2/R^2" in ATTENTION_SPREAD_RADIUS_EVENT.statement


def test_gaussian_rms_direction_and_projection_moments() -> None:
    torch.manual_seed(20261022)
    draws, d, gamma = 100_000, 4, 1.3
    z = torch.randn(draws, d, dtype=torch.float64)
    y = gamma * z / z.square().mean(-1, keepdim=True).sqrt()
    second = y.T @ y / draws
    assert torch.allclose(second, gamma**2 * torch.eye(d, dtype=torch.float64), atol=0.015, rtol=0)
    q = torch.tensor([1.0, -2.0, 0.5, 3.0], dtype=torch.float64)
    projected = y - (y @ q / q.square().sum()).unsqueeze(1) * q
    assert abs(projected.square().sum(-1).mean().item() - (d - 1) * gamma**2) < 0.02


def test_scalar_gain_norm_vjp_is_tangent_projection() -> None:
    q = torch.tensor([[1.0, 2.0, -1.0]], dtype=torch.float64, requires_grad=True)
    gain = torch.full((3,), 1.5, dtype=torch.float64)
    y = torch.tensor([[0.5, -0.25, 2.0]], dtype=torch.float64)
    out = torch_ops.norm(q, 1, gain=gain, eps=0.0, kind="rms")
    (actual,) = torch.autograd.grad(out, q, y)
    rho = q.detach().square().mean().sqrt()
    projected = y - (y @ q.detach().T / (q.detach() @ q.detach().T)) * q.detach()
    expected = 1.5 / rho * projected
    assert torch.allclose(actual, expected, atol=1e-15, rtol=1e-15)


def test_nonuniform_gain_breaks_unweighted_projection_lower_bound() -> None:
    q = torch.tensor([[1.0, 1.0]], dtype=torch.float64, requires_grad=True)
    gain = torch.tensor([1.0, 2.0], dtype=torch.float64)
    y = torch.tensor([[1.0, 0.5]], dtype=torch.float64)
    out = torch_ops.norm(q, 1, gain=gain, eps=0.0, kind="rms")
    (dq,) = torch.autograd.grad(out, q, y)
    tangent = y - (y @ q.detach().T / (q.detach() @ q.detach().T)) * q.detach()
    assert torch.equal(dq, torch.zeros_like(dq))
    assert tangent.square().sum().item() == 0.125


def test_attention_init_backward_monte_carlo_a3_to_a6() -> None:
    """Loose fixed-dimension bounds; the reported ratios make their numerical slack visible."""
    torch.manual_seed(20261022)
    draws, k, d = 2048, 3, 4
    q = torch.randn(draws, 1, d, dtype=torch.float64, requires_grad=True)
    keys = torch.randn(draws, k, d, dtype=torch.float64, requires_grad=True)
    gq = torch.ones(d, dtype=torch.float64, requires_grad=True)
    gk = torch.ones(d, dtype=torch.float64, requires_grad=True)
    a = torch.randn(draws, 1, k, dtype=torch.float64)
    u = torch.randn(draws, d, dtype=torch.float64)
    qhat = torch_ops.norm(q, 1, gain=gq, eps=0.0, kind="rms")
    khat = torch_ops.norm(keys, 1, gain=gk, eps=0.0, kind="rms")
    scores = torch_ops.contract(qhat, khat, 1, factor=d**-0.5)
    p = softmax(scores, mask="none")

    # A3 is pointwise, rather than a sampling assertion.
    value_energy = p.square().sum((-1, -2)) * u.square().sum(-1)
    assert torch.all(value_energy >= u.square().sum(-1) / k - 1e-12)

    r = torch.autograd.grad(p, scores, a, create_graph=True)[0]
    score_loss = (scores * r.detach()).sum()
    dq, dk = torch.autograd.grad(score_loss, (q, keys), retain_graph=True)
    q_energy = dq.square().sum(-1).squeeze(1)
    k_energy = dk.square().sum((-1, -2))
    threshold = 1e-6
    assert (q_energy >= threshold).double().mean().item() >= 0.95
    assert (k_energy >= threshold).double().mean().item() >= 0.95

    yq, yk = torch.autograd.grad(score_loss, (gq, gk))
    for y in (yq, yk):
        second = y.square().mean().item()
        fourth = y.pow(4).mean().item()
        assert second > 1e-4
        assert fourth < 1e12 * second**2

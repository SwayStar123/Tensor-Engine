"""Muon's orthogonalisers (`newton_schulz.Orthogonaliser`): each one's declared monotonicity against its executed op,
the exact polar factor's execution, and the hooks of `calculus.Orthogonal` that read the chosen one."""
from __future__ import annotations

import math
from fractions import Fraction

import numpy as np
import pytest
import torch

from tensor_engine.calculus import EXACT_POLAR_SPECTRUM, Orthogonal, orthogonal_saturated_branch
from tensor_engine.newton_schulz import (NEWTON_SCHULZ, NEWTON_SCHULZ_STEPS, QUINTIC_DECREASING_AT, QUINTIC_WITNESS,
                                         Orthogonaliser, correlation_map, orthogonal_linear_fraction, orthogonal_map,
                                         polar)
from tensor_engine.torch_optim import EngineOptimizer

POLAR = Orthogonaliser.EXACT_POLAR
QUINTIC = Orthogonaliser.NEWTON_SCHULZ


def _witness_pair(dtype):
    return tuple(torch.diag(torch.tensor([1.0, float(x)], dtype=dtype)) for x in QUINTIC_WITNESS)


def _pairs(seed=0):
    """Random pairs (A, B): independent, nearby (B = A + small E), and rank-deficient, over several shapes."""
    gen = torch.Generator().manual_seed(seed)
    out = []
    for shape in ((2, 2), (3, 5), (6, 2), (8, 8)):
        for _ in range(100):
            a = torch.randn(*shape, generator=gen, dtype=torch.float64)
            low = torch.randn(shape[0], 1, generator=gen, dtype=torch.float64) @ torch.randn(
                1, shape[1], generator=gen, dtype=torch.float64)
            out += [(a, torch.randn(*shape, generator=gen, dtype=torch.float64)),
                    (a, a + 1e-3 * torch.randn(*shape, generator=gen, dtype=torch.float64)),
                    (low, low + 0.1 * torch.randn(*shape, generator=gen, dtype=torch.float64))]
    return out


@pytest.mark.parametrize("orthogonaliser", list(Orthogonaliser))
def test_declared_monotonicity_matches_the_executed_op(orthogonaliser):
    """<O(A) - O(B), A - B> >= 0 (to float64 rounding) on every random pair and the quintic's witness iff the
    orthogonaliser declares itself monotone; a declared refutation is seen on the witness."""
    pairs = [*_pairs(), _witness_pair(torch.float64)]
    inner = min(((orthogonaliser(a) - orthogonaliser(b)) * (a - b)).sum().item() for a, b in pairs)
    assert (inner >= -1e-12) == orthogonaliser.monotonicity.monotone, inner


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_the_quintic_witness_is_negative_through_orthogonalise(dtype):
    """`QUINTIC_WITNESS` through the executed `orthogonalise` (Muon's default, float32 as trained): its small singular
    values map to decreasing outputs, so the inner product is negative beyond rounding."""
    a, b = _witness_pair(dtype)
    oa, ob = QUINTIC(a), QUINTIC(b)
    assert oa[1, 1] > ob[1, 1]
    assert ((oa - ob) * (a - b)).sum().item() < -1e-4


def test_the_quintic_singular_value_map_decreases_exactly():
    """p'(QUINTIC_DECREASING_AT) < 0 for the executed coefficients, in exact rational arithmetic (chain rule through
    the iterates)."""
    a, b, c = (Fraction(str(x)) for x in NEWTON_SCHULZ)
    s, slope = QUINTIC_DECREASING_AT, Fraction(1)
    for _ in range(NEWTON_SCHULZ_STEPS):
        slope *= a + 3 * b * s ** 2 + 5 * c * s ** 4
        s = a * s + b * s ** 3 + c * s ** 5
    assert slope < 0


def test_a_normalised_cubic_newton_schulz_step_is_not_monotone():
    """Why no normalised Newton-Schulz polynomial is offered as monotone (pro answer p9 Lemma 11): one Frobenius-
    normalised cubic step Q(G) = 3/2 H - 1/2 H H^T H, H = G / ||G||_F, whose scalar map is increasing on [0, 1], has
    <M, DQ(U) M> = -21/800 at U = diag(1, 2) / sqrt(5), M = U - V / 4, V = diag(2, -1) / sqrt(5)."""
    def cubic(g):
        h = g / g.norm()
        return 1.5 * h - 0.5 * h @ h.T @ h

    u = torch.diag(torch.tensor([1.0, 2.0], dtype=torch.float64)) / math.sqrt(5)
    v = torch.diag(torch.tensor([2.0, -1.0], dtype=torch.float64)) / math.sqrt(5)
    m = u - v / 4
    jacobian = torch.autograd.functional.jacobian(cubic, u)
    assert (m * torch.einsum("ijkl,kl->ij", jacobian, m)).sum().item() == pytest.approx(-21 / 800, rel=1e-12)


def test_polar_is_the_polar_factor_on_the_input_s_rank():
    """`polar` is U V^T over the nonzero singular values: unit singular values on the input's rank, the input's
    singular vectors, 0 at G = 0, and inert to a positive scale (the damping eps)."""
    gen = torch.Generator().manual_seed(1)
    full = torch.randn(4, 7, generator=gen, dtype=torch.float64)
    p = polar(full)
    assert torch.allclose(p @ p.T, torch.eye(4, dtype=torch.float64), atol=1e-12)
    assert ((p * full).sum() - torch.linalg.svdvals(full).sum()).abs() < 1e-12          # <P(A), A> = ||A||_*
    low = full[:, :2] @ torch.randn(2, 7, generator=gen, dtype=torch.float64)
    assert torch.allclose(torch.linalg.svdvals(polar(low)), torch.tensor([1.0, 1.0, 0, 0], dtype=torch.float64),
                          atol=1e-12)
    assert torch.equal(polar(torch.zeros(3, 5)), torch.zeros(3, 5))
    assert torch.allclose(POLAR(1e-3 * full, eps=1.0), p, atol=1e-12)


def test_engine_optimizer_runs_the_chosen_orthogonaliser():
    """A first Muon step with the exact polar factor through `EngineOptimizer` is -lr P((1 + mu) G) = -lr P(G)."""
    gen = torch.Generator().manual_seed(2)
    w = torch.nn.Parameter(torch.randn(5, 3, generator=gen, dtype=torch.float64))
    start, grad = w.detach().clone(), torch.randn(5, 3, generator=gen, dtype=torch.float64)
    opt = EngineOptimizer([{"params": [w], "lr": 0.1, "transform": Orthogonal(orthogonaliser="exact_polar"),
                            "sphere": False, "step": "raw", "betas": (0.9, 0.99), "eps": 1e-8}], momentum=None)
    w.grad = grad
    opt.step()
    assert torch.allclose(w.detach() - start, -0.1 * polar(grad), atol=1e-12)


def test_orthogonal_hooks_read_the_chosen_orthogonaliser():
    """The exact polar factor's singular-value map is 1 on every nonzero value: its lag responses are 1, its first
    step is its executed step on the gradient's draw, it states its unit spectrum in place of the quintic's branch,
    refuses the linear branch, and its correlation map's linear part is derived from its own map."""
    from tensor_engine.step_constants import GradientLaw, Stat, dense_columns, drawn_step
    exact, shipped = Orthogonal(orthogonaliser="exact_polar"), Orthogonal()
    assert np.array_equal(exact.lag_response(6, 2.0), np.ones(6))
    assert not np.array_equal(shipped.lag_response(6, 2.0), np.ones(6))
    law = GradientLaw(16, dense_columns(16, 8, Stat(1.0)), 1.0, Stat(0.1), 8.0, True, Stat(1.0))
    step, drawn = exact.first_step(law, (0.9, 0.99)), drawn_step(law, exact, (0.9, 0.99))
    assert (step.gain, step.fro) == (pytest.approx(drawn.gain, rel=1e-9), pytest.approx(drawn.fro, rel=1e-9))
    assert EXACT_POLAR_SPECTRUM in exact.assumes and orthogonal_saturated_branch() not in exact.assumes
    assert exact.monotonicity.monotone and not shipped.monotonicity.monotone
    with pytest.raises(ValueError, match="no linear branch"):
        Orthogonal(orthogonaliser="exact_polar", branch="linear")
    assert exact.correlation_map(32, 96)(0.0) == 0
    assert orthogonal_linear_fraction(32, 96, POLAR) != orthogonal_linear_fraction(32, 96, QUINTIC)


def test_exact_polar_correlation_map_is_its_simulated_map():
    """The exact polar factor's stated correlation map (its derived c1 and tabulated h) against a simulation of the
    executed op at the table's shape."""
    simulated = orthogonal_map((128, 128), (0.5, 0.9), samples=200, seed=3, orthogonaliser=POLAR)
    stated = correlation_map(128, 128, POLAR)
    for rho, f, _ in simulated:
        assert stated(rho) == pytest.approx(f, abs=0.01), rho


def test_polar_runs_under_vmap():
    """`step_correlation.MeasuredMap` vmaps the stateless step: the batched polar factor is the per-sample one."""
    gen = torch.Generator().manual_seed(4)
    batch = torch.randn(3, 4, 6, generator=gen, dtype=torch.float64)
    batched = torch.func.vmap(Orthogonal(orthogonaliser="exact_polar").stateless_step())(batch)
    assert torch.allclose(batched, torch.stack([polar(g) for g in batch]), atol=1e-12)


def test_the_limit_core_is_the_polar_factor_on_the_span():
    """`tp.updates.polar_core`: D R X^T is the exact polar factor of D K X^T, also for rank-deficient factors; Muon's
    limit core with the exact polar factor is it at -e_norm whatever eps's exponent (eps is inert)."""
    from fractions import Fraction as F

    from tensor_engine.tp.series import Scalar
    from tensor_engine.tp.updates import muon_core, polar_core
    gen = torch.Generator().manual_seed(5)
    d, x = (torch.randn(rows, 3, generator=gen, dtype=torch.float64) for rows in (30, 20))
    k = torch.randn(3, 3, generator=gen, dtype=torch.float64)
    for factor in (d, torch.cat([d[:, :2], d[:, :1]], 1)):
        assert torch.allclose(factor @ polar_core(k, factor.T @ factor, x.T @ x) @ x.T, polar(factor @ k @ x.T),
                              atol=1e-12)
    coefs = torch.tensor([1.0, 0.5, 0.25], dtype=torch.float64)
    for eps in (None, Scalar(1e-3, F(5))):
        ((shift, core),) = muon_core(d, x, F(0), F(0), coefs, 1.0, 1.0, 0, 0, eps, POLAR)
        assert shift == 0
        assert torch.allclose(d @ core @ x.T, polar(d @ torch.diag(coefs) @ x.T), atol=1e-12)

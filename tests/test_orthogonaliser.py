"""Muon's orthogonalisers (`newton_schulz.Orthogonaliser`): every transform's declared monotonicity against its executed
stateless step, the exact polar factor's execution, and the hooks of `calculus.Orthogonal` that read the chosen one."""
from __future__ import annotations

import dataclasses
import math
from fractions import Fraction

import numpy as np
import pytest
import torch

from tensor_engine.calculus import (Chain, ATTAINED_STEP_MAGNITUDE, MUON, ORTHOGONAL_INPUT_CAPTURE, UNCERTIFIED_INPUT_CAPTURE,
                                    Orthogonal, executed_transforms, with_settings)
from tensor_engine.newton_schulz import (EXACT_POLAR_SPECTRUM, NEWTON_SCHULZ, POLAR_MONOTONICITY, NEWTON_SCHULZ_STEPS, QUINTIC_DECREASING_AT,
                                         QUINTIC_WITNESS, Orthogonaliser, correlation_map, newton_schulz_polynomial,
                                         _spectral_moments, odd_step_positive, orthogonal_map, polar)
from tensor_engine.sde import TrainingScale, schedule
from tensor_engine.torch_optim import EngineOptimizer
from tests import bands
from tests.fixed_filter import filtered_noise
from tensor_engine.unit_ball import UnitBall
from tensor_engine.dual import DUAL, Dual
from tensor_engine.update_norms import SignOrthogonal

POLAR = Orthogonaliser.EXACT_POLAR
QUINTIC = Orthogonaliser.NEWTON_SCHULZ


def _witness_pair(dtype):
    return tuple(torch.diag(torch.tensor([1.0, float(x)], dtype=dtype)) for x in QUINTIC_WITNESS)


def _pairs(seed=0):
    """Random float64 pairs (A, B): independent, nearby (B = A + small E), and rank-deficient, over several shapes."""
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


def _declaring():
    """Every executed transform, AdaMuon's direction and each `Dual` kind, under every orthogonaliser, that declares a
    monotonicity."""
    duals = (Dual(kind=kind) for kind in ("spectral", "rows", "columns", "sign"))
    candidates = {with_settings(t, orthogonaliser=o): None
                  for t in (*executed_transforms(), SignOrthogonal(), *duals) for o in Orthogonaliser}
    return [t for t in candidates if t.monotonicity is not None]


@pytest.mark.parametrize("transform", _declaring(), ids=str)
def test_declared_monotonicity_matches_the_executed_stateless_step(transform):
    """A declared monotone step keeps <T(A) - T(B), A - B> >= -(its declared violation: the rank cut's, else 0) on
    every random pair and on the quintic's witness; a declared refutation is seen on those pairs. The step is its
    stateless form, or (where it declares none: the sign, whose stated map is exact) its executed first step with no
    momentum, betas (0, 0)."""
    step = transform.stateless_step() or (lambda g: transform.execute(g, {}, 1, (0.0, 0.0), 0.0))
    violation = transform.monotonicity.violation or (lambda a, b: 0.0)
    pairs = [*_pairs(), _witness_pair(torch.float64)]
    margins = [((step(a) - step(b)) * (a - b)).sum().item() + violation(a, b) for a, b in pairs]
    assert (min(margins) >= 0) == transform.monotonicity.monotone, min(margins)


def test_every_orthogonaliser_is_declared_and_adamuon_s_direction_is_not():
    """Muon declares its orthogonaliser's monotonicity; Newton-Schulz of Sign(G) declares none: it is not monotone
    even with the exact polar factor (Sign moves A and B to unrelated unit-entry matrices)."""
    assert {t.orthogonaliser for t in _declaring() if isinstance(t, Orthogonal)} == set(Orthogonaliser)
    assert all(SignOrthogonal(orthogonaliser=o).monotonicity is None for o in Orthogonaliser)
    a = torch.tensor([[-1.04, -0.02, -0.93], [0.66, 3.69, 1.67]], dtype=torch.float64)
    b = torch.tensor([[-0.98, 0.20, -0.30], [0.13, 0.45, 0.63]], dtype=torch.float64)
    step = SignOrthogonal(orthogonaliser="exact_polar").stateless_step()
    assert ((step(a) - step(b)) * (a - b)).sum().item() < -0.5


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_the_rank_cut_breaks_monotonicity_within_its_slack(dtype):
    """The executed cut's threshold moves with s_max: A = diag(1, 4 tau), B = diag(1e3, 1e3 tau / 4), tau = 2u keeps
    A's small value and drops B's, a negative inner product inside the declared violation."""
    tau = 2 * torch.finfo(dtype).eps
    a = torch.diag(torch.tensor([1.0, 4 * tau], dtype=dtype))
    b = torch.diag(torch.tensor([1e3, 1e3 * tau / 4], dtype=dtype))
    inner = ((polar(a) - polar(b)) * (a - b)).sum().item()
    assert -POLAR_MONOTONICITY.violation(a, b) <= inner < 0


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_the_quintic_witness_is_negative_through_orthogonalise(dtype):
    """`QUINTIC_WITNESS` through the executed `orthogonalise` (float32 as trained): the smaller singular value maps
    higher, so the inner product is negative beyond rounding."""
    a, b = _witness_pair(dtype)
    oa, ob = QUINTIC(a), QUINTIC(b)
    assert oa[1, 1] > ob[1, 1]
    assert ((oa - ob) * (a - b)).sum().item() < -1e-4


def test_the_quintic_singular_value_map_decreases_exactly():
    """p'(QUINTIC_DECREASING_AT) < 0 for the executed (binary) coefficients, in exact rational arithmetic (chain rule
    through the iterates)."""
    a, b, c = map(Fraction, NEWTON_SCHULZ)
    s, slope = QUINTIC_DECREASING_AT, Fraction(1)
    for _ in range(NEWTON_SCHULZ_STEPS):
        slope *= a + 3 * b * s ** 2 + 5 * c * s ** 4
        s = a * s + b * s ** 3 + c * s ** 5
    assert slope < 0


def test_a_frobenius_normalised_cubic_newton_schulz_step_is_not_monotone():
    """Why no Frobenius-normalised Newton-Schulz polynomial is offered (pro answer p9 Lemma 11): one step
    Q(G) = 3/2 H - 1/2 H H^T H, H = G / ||G||_F, whose scalar map is increasing on [0, 1], has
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
    """`polar` is U V^T over the nonzero singular values: semi-orthogonal, <P(A), A> = ||A||_*, unit singular values
    on the input's rank, 0 at G = 0 and on an empty matrix, inert to a positive scale (the damping eps)."""
    gen = torch.Generator().manual_seed(1)
    full = torch.randn(4, 7, generator=gen, dtype=torch.float64)
    p = polar(full)
    assert torch.allclose(p @ p.T, torch.eye(4, dtype=torch.float64), atol=1e-12)
    assert ((p * full).sum() - torch.linalg.svdvals(full).sum()).abs() < 1e-12
    low = full[:, :2] @ torch.randn(2, 7, generator=gen, dtype=torch.float64)
    assert torch.allclose(torch.linalg.svdvals(polar(low)), torch.tensor([1.0, 1.0, 0, 0], dtype=torch.float64),
                          atol=1e-12)
    assert torch.equal(polar(torch.zeros(3, 5)), torch.zeros(3, 5))
    assert polar(torch.zeros(0, 5)).shape == (0, 5)
    assert torch.allclose(POLAR(1e-3 * full, eps=1.0), p, atol=1e-12)


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
def test_polar_runs_half_precision_in_float32(dtype):
    """Half precision: the SVD runs in float32 and the result is cast back."""
    g = torch.randn(4, 6, generator=torch.Generator().manual_seed(6)).to(dtype)
    out = polar(g)
    assert out.dtype == dtype
    assert torch.equal(out, polar(g.float()).to(dtype))


def test_polar_propagates_a_non_finite_input_as_the_quintic_does():
    g = torch.randn(3, 4, generator=torch.Generator().manual_seed(7))
    g[1, 2] = math.nan
    assert polar(g).isnan().all() and QUINTIC(g).isnan().all()


def test_engine_optimizer_runs_the_chosen_orthogonaliser():
    """A first Muon step with the exact polar factor through `EngineOptimizer` is -lr P((1 + mu) G) = -lr P(G)."""
    gen = torch.Generator().manual_seed(2)
    w = torch.nn.Parameter(torch.randn(5, 3, generator=gen, dtype=torch.float64))
    start, grad = w.detach().clone(), torch.randn(5, 3, generator=gen, dtype=torch.float64)
    opt = EngineOptimizer([{"optimizer": Chain(Orthogonal(orthogonaliser="exact_polar")), "params": [w], "lr": 0.1, "transform": Orthogonal(orthogonaliser="exact_polar"),
                            "sphere": False, "step": "raw", "betas": (0.9, 0.99), "eps": 1e-8}], momentum=None)
    w.grad = grad
    opt.step()
    assert torch.allclose(w.detach() - start, -0.1 * polar(grad), atol=1e-12)


def test_orthogonal_hooks_read_the_chosen_orthogonaliser():
    """The exact polar factor maps every nonzero singular value to 1: its lag responses are 1, its first step is its
    executed step on the gradient's draw; it states its own spectrum and an uncertified capture (with attainment) in
    place of the claims about `Ops.orthogonalise`, has no first-step coefficient form, and refuses the linear branch."""
    from tensor_engine.step_constants import GradientLaw, Stat, dense_columns, drawn_step
    exact, shipped = Orthogonal(orthogonaliser="exact_polar"), Orthogonal()
    assert np.array_equal(exact.lag_response(6, 2.0), np.ones(6))
    law = GradientLaw(16, dense_columns(16, 8, Stat(1.0)), 1.0, Stat(0.1), 8.0, True, Stat(1.0))
    step, drawn = exact.first_step(law, (0.9, 0.99)), drawn_step(law, exact, (0.9, 0.99))
    assert (step.gain, step.fro) == (pytest.approx(drawn.gain, rel=1e-9), pytest.approx(drawn.fro, rel=1e-9))
    assert exact.assumes == (EXACT_POLAR_SPECTRUM, UNCERTIFIED_INPUT_CAPTURE, ATTAINED_STEP_MAGNITUDE)
    assert ORTHOGONAL_INPUT_CAPTURE in shipped.assumes
    assert exact.step_form is None and shipped.step_form is not None
    assert exact.monotonicity.monotone and not shipped.monotonicity.monotone
    with pytest.raises(ValueError, match="no linear branch"):
        Orthogonal(orthogonaliser="exact_polar", branch="linear")


def test_dual_s_spectral_step_follows_its_orthogonaliser():
    """`Dual`'s spectral direction is its orthogonaliser's, scaled by the ball's radius: with the exact polar factor
    it is sqrt(fan_out / fan_in) P(G), monotone, undamped and stating the polar spectrum."""
    exact = DUAL.with_settings(orthogonaliser="exact_polar").transform
    resolved = dataclasses.replace(exact, kind="spectral")
    g = torch.randn(6, 4, generator=torch.Generator().manual_seed(5), dtype=torch.float64)
    radius = UnitBall.of("spectral", False).r(*g.shape)
    assert torch.allclose(resolved.direction(g), polar(g) * radius, atol=1e-12)
    assert resolved.monotonicity == POLAR_MONOTONICITY and resolved.damping is None
    b = torch.randn(6, 4, generator=torch.Generator().manual_seed(6), dtype=torch.float64)
    assert resolved.monotonicity.violation(g, b) == radius * POLAR_MONOTONICITY.violation(g, b)
    assert resolved.below_damping_degree() is None and resolved.eps(None, None, None) is None
    assert EXACT_POLAR_SPECTRUM in resolved.assumes


def test_exact_polar_cites_no_newton_schulz_certificate():
    """Derived with the exact polar factor, Muon's matrices get no capture certificate (whose damping floor and
    `capture_frame` are about `Ops.orthogonalise`) and no first-step coefficient certificate (`StepForm.MUON` cites
    the Newton-Schulz band); the quintic's get both."""
    from tensor_engine import derive_for
    from tensor_engine.claims.coefficient_certificates import Unavailable, _transform
    from tensor_engine.model_zoo.models import mlp
    graph = mlp()
    op = next(op for op in graph.ops if op.param is not None and op.param.name == "W_h1")
    exact = MUON.with_settings(orthogonaliser="exact_polar")
    assert derive_for(graph, exact, init_independent_of=("depth",)).capture == {}
    assert "W_h1" in derive_for(graph, MUON, init_independent_of=("depth",)).capture
    assert isinstance(_transform(exact, op, graph), Unavailable)
    assert not isinstance(_transform(MUON, op, graph), Unavailable)


def test_exact_polar_correlation_map_is_its_simulated_map():
    """The exact polar factor's stated correlation map (its derived c1 and tabulated h) against a simulation of the
    executed op at the table's shape."""
    rhos, samples, table_samples, table_digits = (0.5, 0.9), 25, 1500, 5e-5     # newton_schulz.py: POLAR_HIGHER
    runs = [orthogonal_map((128, 128), rhos, samples=samples, seed=seed, orthogonaliser=POLAR) for seed in range(3, 11)]
    stated = correlation_map(128, 128, POLAR)
    for i, rho in enumerate(rhos):
        f = np.array([run[i][1] for run in runs])
        # the table's own noise: a replicate's spread at the table's sample count; its digits round h by <= 5e-5
        table = bands.t(len(f) - 1, tests=len(rhos)) * f.std(ddof=1) * math.sqrt(samples / table_samples)
        assert abs(f.mean() - stated(rho)) < math.hypot(bands.mean(f, tests=len(rhos)), table) + table_digits, rho


def test_polar_runs_under_vmap():
    """`step_correlation.MeasuredMap` vmaps the stateless step: the batched polar factor is the per-sample one."""
    gen = torch.Generator().manual_seed(4)
    batch = torch.randn(3, 4, 6, generator=gen, dtype=torch.float64)
    batched = torch.func.vmap(Orthogonal(orthogonaliser="exact_polar").stateless_step())(batch)
    assert torch.allclose(batched, torch.stack([polar(g) for g in batch]), atol=1e-12)


def test_the_limit_core_is_the_polar_factor_on_the_span():
    """`tp.updates.polar_core`: D R X^T is the exact polar factor of D K X^T, also for rank-deficient factors."""
    from tensor_engine.tp.updates import polar_core
    gen = torch.Generator().manual_seed(5)
    d, x = (torch.randn(rows, 3, generator=gen, dtype=torch.float64) for rows in (30, 20))
    k = torch.randn(3, 3, generator=gen, dtype=torch.float64)
    for factor in (d, torch.cat([d[:, :2], d[:, :1]], 1)):
        assert torch.allclose(factor @ polar_core(k, factor.T @ factor, x.T @ x) @ x.T, polar(factor @ k @ x.T),
                              atol=1e-12)


def test_fixed_memory_muon_derives_each_orthogonaliser_by_its_own_certificate():
    """Fixed-memory Muon at the weak force, its momentum noise-dominated: the quintic, not monotone, derives by its
    invariant descent under isotropic innovations; the exact polar factor by its monotone-map certificate
    (`sde._readout_certificate`)."""
    from tensor_engine import sde
    scale = filtered_noise(Orthogonal(), scale=sde.TrainingScale.noise_dominated(duration_exponent=Fraction(-1, 2)))
    quintic, exact = (sde.schedule(Orthogonal(orthogonaliser=o), scale) for o in Orthogonaliser)
    assert quintic.lr == exact.lr and not isinstance(exact.lr, sde.Undetermined)
    assert QUINTIC.rules.invariant_descent.why in quintic.assumes and sde.ISOTROPIC_INNOVATIONS in quintic.assumes
    assert POLAR.rules.monotonicity.why in exact.assumes and sde.NORM_GRADIENT_SUSCEPTIBILITY in exact.assumes


@pytest.mark.parametrize("coefficients, positive", [
    (NEWTON_SCHULZ, True),          # the executed quintic: b^2 < 4 a c
    ((1, -3, 1), False),            # q(1/2) = -1/4: a sign change on (0, 1]
    ((1, -2, 1), False),            # q = (1 - u)^2: a root at u = 1, exactly
    ((0, 0, 1), True), ((0, 1, 0), True), ((1, 0, 0), True),
    ((-1, 3, 0), False), ((1, 1, -1), False), ((0, 0, 0), False),
], ids=str)
def test_odd_step_positivity_is_decided_exactly(coefficients, positive):
    """q(u) = a + b u + c u^2 > 0 on u > 0, decided on exact rationals; a dense grid agrees off its exact root."""
    assert odd_step_positive(coefficients) is positive
    a, b, c = map(Fraction, coefficients)
    grid = [Fraction(k, 64) for k in range(1, 64 * 8)]
    assert all(a + b * u + c * u * u > 0 for u in grid) is positive


def test_the_quintic_declares_its_invariant_descent_and_maps_into_the_positive_reals():
    assert QUINTIC.rules.invariant_descent is not None and POLAR.rules.invariant_descent is not None
    assert QUINTIC.rules.invariant_descent.why.name == "newton-schulz quintic descends along its state"
    s = torch.linspace(1e-6, 1.0, 100001, dtype=torch.float64)
    assert (newton_schulz_polynomial(s) > 0).all()


MC_SAMPLES = 400
MC_BAND = 4     # standard errors: the Monte Carlo error is the band (a two-sided 6e-5 chance of a false alarm)


@pytest.mark.parametrize("orthogonaliser", list(Orthogonaliser), ids=str)
@pytest.mark.parametrize("shape", [(64, 64), (32, 96)], ids=str)
def test_the_executed_isotropic_susceptibility_is_the_quadratures(orthogonaliser, shape):
    """<d/dr O(R + r M), M> by a symmetric difference through the shipped map, R iid N(0, 1), M = E_11 (one entry: J =
    chi I answers every direction alike): its mean times sqrt(m n) is chi s sqrt(m n) = E<O(R), R / |R|_F> (chi =
    E<O(R), R> / (s^2 m n) > 0, `sde.ISOTROPIC_INNOVATIONS`) by the engine's Marchenko-Pastur quadrature, within
    MC_BAND of the sample's standard error. The Marchenko-Pastur law's finite-size bias and the difference's O(r^2) are
    not bounded separately: at these shapes they sit inside the band. An anisotropic Gaussian law can make the
    quintic's alignment negative (tests/test_muon_susceptibility.py certifies one through `orthogonalise`)."""
    gen = torch.Generator().manual_seed(0)
    r = 0.05
    direction = torch.zeros(*shape, dtype=torch.float64)
    direction[0, 0] = 1
    samples = []
    for _ in range(MC_SAMPLES):
        state = torch.randn(*shape, generator=gen, dtype=torch.float64)
        step = orthogonaliser(state + r * direction) - orthogonaliser(state - r * direction)
        samples.append((step * direction).sum().item() / (2 * r) * math.sqrt(shape[0] * shape[1]))
    samples = torch.tensor(samples)
    error = samples.std().item() / math.sqrt(MC_SAMPLES)
    assert abs(samples.mean().item() - _spectral_moments(*shape, orthogonaliser, 4001)[0]) <= MC_BAND * error


def _noise(shape, rank, gen):
    """iid N(0, 1) entries, or (``rank``) that many Gaussian outer products summed at the same per-entry variance."""
    if rank is None:
        return torch.randn(*shape, generator=gen, dtype=torch.float64)
    left, right = (torch.randn(n, rank, generator=gen, dtype=torch.float64) for n in shape)
    return left @ right.T / math.sqrt(rank)


def _linear_response(orthogonaliser, mean, tests, samples=200, seed=1, rank=None):
    """(q - 1, its band about 1) for q = E<T(Z + M), M> / (chi |M|_F^2), Z iid N(0, 1) (of ``rank``: `_noise`): the
    ratio of the means of the per-draw <(T(Z + M) - T(Z - M)) / 2, M> / |M|_F^2 (T odd, Z symmetric: the noise's even
    part removed) and <T(Z), Z> / N, whose mean is the exact finite-size chi under iid Gaussian entries (J = chi I at
    any size); `bands.ratio` over the ``tests`` cases one test asserts."""
    gen = torch.Generator().manual_seed(seed)
    response, chi = [], []
    for _ in range(samples):
        noise = _noise(mean.shape, rank, gen)
        response.append(((orthogonaliser(noise + mean) - orthogonaliser(noise - mean)) / 2 * mean).sum().item())
        chi.append((orthogonaliser(noise) * noise).sum().item() / noise.numel())
    response, chi = np.array(response) / (mean ** 2).sum().item(), np.array(chi)
    return response.mean() / chi.mean() - 1, bands.ratio(response, chi, 1.0, tests=tests)


def _flat_and_spike(shape, rho, seed=0):
    """A full-rank flat mean and a rank-one mean with the same per-entry RMS rho (noise entries have s = 1)."""
    rows, cols = shape
    gen = torch.Generator().manual_seed(seed)
    isometry, _ = torch.linalg.qr(torch.randn(rows, cols, generator=gen, dtype=torch.float64))
    u, v = (torch.randn(n, generator=gen, dtype=torch.float64) for n in shape)
    spike = torch.outer(u / u.norm(), v / v.norm())
    scale = rho * math.sqrt(rows * cols)
    return scale / math.sqrt(min(shape)) * isometry, scale * spike


@pytest.mark.torch_threads(1)
@pytest.mark.parametrize("orthogonaliser", list(Orthogonaliser), ids=str)
def test_the_mean_response_is_linear_for_a_flat_mean_and_a_sub_threshold_spike_but_not_a_saturated_spike(orthogonaliser):
    """Clean cases (q = 1 within its band) and negative control (q below it: a rank-one mean above the statement's
    sqrt(r) (m n)^-1/4 under-responds) through the shipped maps; the flat and the spike means share one per-entry
    RMS. One square shape at rank one: the threshold's place, its sqrt(r) and its shape dependence are not probed.
    Each orthogonaliser's derived rule states the threshold as its premise."""
    shape = (128, 128)
    threshold = (shape[0] * shape[1]) ** -0.25
    rho = 1.7 * threshold      # the spike above the threshold; the flat mean's own nonlinearity O(rho^2) below the band
    flat, spike = _flat_and_spike(shape, rho)
    _, low_spike = _flat_and_spike(shape, threshold / 6)
    cases = ((flat, True), (low_spike, True), (spike, False))
    for mean, linear in cases:
        departure, band = _linear_response(orthogonaliser, mean, len(cases))
        assert abs(departure) <= band if linear else departure < -band
    rule = schedule(Orthogonal(orthogonaliser=orthogonaliser),
                    TrainingScale.noise_dominated(duration_exponent=Fraction(-1, 2)))
    premise = [s.statement for s in rule.assumes if "inside the filtered noise's spectrum" in s.statement]
    assert len(premise) == 1 and "sqrt(r) (m n)^-1/4" in premise[0]     # each certificate rests on the threshold


@pytest.mark.torch_threads(1)
@pytest.mark.parametrize("orthogonaliser", list(Orthogonaliser), ids=str)
def test_rank_deficient_noise_leaves_the_isotropic_response(orthogonaliser):
    """Negative control for the capped-rank refusal (`sde._readout_certificate`), through the shipped maps: the
    sub-threshold spike that responds at chi under full-rank noise over-responds under noise of rank 8 at the same
    per-entry variance (chi there the same <T(Z), Z> / N), meeting no noise outside the noise's span."""
    shape = (128, 128)
    _, spike = _flat_and_spike(shape, (shape[0] * shape[1]) ** -0.25 / 6)
    cases = (None, 8)
    for rank in cases:
        departure, band = _linear_response(orthogonaliser, spike, len(cases), rank=rank)
        assert abs(departure) <= band if rank is None else departure > band

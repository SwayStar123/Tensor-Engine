"""Deterministic equivalents of first steps (`tensor_engine.equivalents`) against the executed transforms on Monte Carlo
draws of the gradient's Gaussian law (validation, never an input). Each comparison's tolerance is its stated error plus
three standard errors of the Monte Carlo mean: 0 for an exact form (row and column steps), 1 / min(rows, cols, K) for the
spectral equivalent (`SPECTRAL_EQUIVALENT`), 1 / rows + 1 / cols for the mean field (`NORMALISED_MEAN_FIELD`). Negative
controls show each comparison can fail."""
from __future__ import annotations

import math
from dataclasses import replace

import numpy as np
import pytest
import torch

from tensor_engine.calculus import Elementwise, Kronecker, Orthogonal
from tensor_engine.equivalents import (QUADRATURE_TOLERANCE, Profile, Separable, _psd_root, divergence, singular_law,
                                       zeroed_rows)
from tensor_engine.errors import DerivationError
from tensor_engine.step_constants import (Column, GradientLaw, Stat, StepContext, _noise_f2, dense_columns,
                                          gradient_spectrum, muon_spectrum_response, ns_derivative,
                                          ns_divided_difference, ns_iterate, separable)
from tensor_engine.update_norms import Balanced, PostSecondMoment
from tensor_engine.use_kernels import Block, Uses, coherence, dense, equicorrelated

BETAS = (0.9, 0.95)
SDS = 3.0


def _law(rows, cols, uses, batch=None, rho=0.0, across=0.0, signals=0.0, row_profile=None, col_profile=None):
    """A dense gradient law: ``batch`` sequences of correlated uses (inputs equicorrelated at ``rho`` within a sequence,
    ``across`` between, signals at ``signals`` within), else independent uses; probe profiles of Delta and x."""
    x, delta = Stat(1.0, spectrum=col_profile), Stat(0.1, spectrum=row_profile)
    coh = None
    if batch:
        t = uses // batch
        coh = coherence(Uses(equicorrelated(t, rho), across), Uses(equicorrelated(t, signals), 0.0), batch)
    return GradientLaw(rows, dense_columns(cols, uses, x), 1.0, delta, float(uses), True, x, coherence=coh)


def _lookup(rows, energies):
    """A lookup's law: one column per energy (0: an inactive column)."""
    columns = tuple(Column(1, e, math.sqrt(e), 1.0 if e > 0 else 0.0) for e in energies)
    return GradientLaw(rows, columns, 1.0, Stat(0.1), float(sum(energies)), True, None)


def _profile(stat, n):
    s = np.ones(n) if stat.spectrum is None else np.asarray(stat.spectrum, dtype=float)
    return s / s.mean()


def _sample(law, rng):
    """One draw of the law's gradient (rescaled to its expected squared norm) and its inputs (None: a lookup)."""
    m, n = law.rows, int(law.cols)
    rows = np.sqrt(_profile(law.delta, m))[:, None]
    if law.x is None:
        e = np.concatenate([np.repeat([c.energy / c.active if c.active else 0.0, 0.0],
                                      [int(round(c.count * c.active)), int(round(c.count * (1 - c.active)))])
                            for c in law.columns])
        g = rows * rng.standard_normal((m, n)) * np.sqrt(e)[None, :]
        return g * math.sqrt(_noise_f2(law) / (m * e.sum())), None
    k = int(law.uses)
    coh = law.coherence
    gamma, s = ((dense(coh.signals, coh.batch), dense(coh.inputs, coh.batch)) if coh is not None
                else (np.eye(k), np.eye(k)))
    lg, ls = (_psd_root(a) for a in (gamma, s))           # symmetric roots: strong correlations are near-singular
    delta = rows * rng.standard_normal((m, k)) @ lg
    x = np.sqrt(_profile(law.x, n))[:, None] * rng.standard_normal((n, k)) @ ls
    scale = math.sqrt(_noise_f2(law) / (_profile(law.delta, m).sum() * _profile(law.x, n).sum() * np.sum(gamma * s)))
    return scale * delta @ x.T, x


def _monte_carlo(law, statistic, reps, seed=0):
    rng = np.random.default_rng(seed)
    values = np.array([statistic(*_sample(law, rng)) for _ in range(reps)])
    return values.mean(axis=0), values.std(axis=0, ddof=1) / math.sqrt(reps)


def _executed(transform):
    def statistic(g, x):
        u = np.nan_to_num(transform.execute(torch.from_numpy(g), {}, 1, BETAS, 0.0).numpy())
        return [float(np.sum(g * u)), float(np.linalg.norm(u))]
    return statistic


def _action(transform):
    def statistic(g, x):
        u = np.nan_to_num(transform.execute(torch.from_numpy(g), {}, 1, BETAS, 0.0).numpy())
        return [float(np.mean(np.sum((u @ x) ** 2, axis=0))), float(np.sum(u ** 2) * np.mean(x ** 2))]
    return statistic


def _within(value, mean, se, rate):
    return abs(value - mean) <= rate * abs(mean) + SDS * se


def _ratio_within(value, mean, se, rate):
    """``value`` against the ratio of two Monte Carlo means, its standard error by the delta method."""
    ratio = mean[0] / mean[1]
    return _within(value, ratio, ratio * math.hypot(se[0] / mean[0], se[1] / mean[1]), rate)


def _spectral_rate(law):
    """`SPECTRAL_EQUIVALENT`'s stated rate (`Separable.rate`)."""
    return separable(law)[0].rate


def _field_rate(law):
    return 1.0 / law.rows + 1.0 / law.cols


SHAPES = {
    "few uses": dict(rows=64, cols=48, uses=4),
    "uses ~ cols": dict(rows=48, cols=64, uses=64),
    "many uses": dict(rows=16, cols=24, uses=256),                 # K > 8 max(rows, cols)
    "correlated": dict(rows=96, cols=64, uses=64, batch=4, rho=0.5, across=0.2),
    "shared spike": dict(rows=64, cols=64, uses=32, batch=2, rho=0.6, across=0.4, signals=0.3),
    "probe spectra": dict(rows=48, cols=64, uses=32, row_profile=np.linspace(0.2, 3.0, 48),
                          col_profile=np.geomspace(0.1, 4.0, 64)),
}
FLAT = {k: v for k, v in SHAPES.items() if k != "probe spectra"}
# strong correlation (rho >= 0.8): a component all uses share carries most of the energy (K_eff ~ 1-2), several
# sequences' components (K_eff ~ batch), and the laws the Stieltjes branch was lost on
STRONG = {
    "one shared component": dict(rows=32, cols=32, uses=64, batch=2, rho=0.9, across=0.9, signals=0.9),
    "all 0.9": dict(rows=64, cols=64, uses=64, batch=4, rho=0.9, across=0.9, signals=0.9),
    "sequences": dict(rows=64, cols=64, uses=64, batch=4, rho=0.95, across=0.0),
    "few rows": dict(rows=8, cols=64, uses=32, batch=4, rho=0.95),
    "wide": dict(rows=16, cols=128, uses=128, batch=8, rho=0.95),
}


@pytest.mark.parametrize("shape", SHAPES, ids=str)
def test_spectral_steps_match_their_executed_monte_carlo(shape):
    """Muon (Newton-Schulz, non-monotone over the spectrum) and Shampoo's polar step: gain and size on the singular-value
    equivalent, within `SPECTRAL_EQUIVALENT`'s rate of the executed steps' means."""
    law = _law(**SHAPES[shape])
    for transform, label in ((Orthogonal(), "muon"), (Kronecker(0.25, 0.25), "polar")):
        step = transform.first_step(law, BETAS)
        if label == "polar":
            transform = Orthogonal(orthogonaliser="exact_polar")    # Shampoo's first step is the polar factor U V^T
        mean, se = _monte_carlo(law, _executed(transform), 30)
        rate = _spectral_rate(law)
        assert _within(step.gain, mean[0], se[0], rate), (label, step.gain, mean[0], se[0])
        assert _within(step.fro, mean[1], se[1], rate), (label, step.fro, mean[1], se[1])


@pytest.mark.parametrize("shape", SHAPES, ids=str)
def test_row_and_column_steps_are_exact(shape):
    """Row and column blocks to unit RMS on several uses: ||G_i|| = gamma sqrt(r_i) sqrt(Sum sigma g^2) sqrt(Sum c h^2) with
    independent factors, so the first step is exact: the executed mean within three standard errors."""
    law = _law(**SHAPES[shape])
    for moment in ("rows", "columns"):
        transform = Elementwise(moment=moment)
        step = transform.first_step(law, BETAS)
        mean, se = _monte_carlo(law, _executed(transform), 60)
        assert _within(step.gain, mean[0], se[0], 0.0), (moment, step.gain, mean[0], se[0])
        assert step.fro == pytest.approx(mean[1], rel=1e-9)


@pytest.mark.parametrize("shape", FLAT, ids=str)
def test_mean_field_steps_match_their_executed_monte_carlo(shape):
    """Adafactor's factored step and Sinkhorn's balance within `NORMALISED_MEAN_FIELD`'s rate, and the mean-field action
    ratios of the row, column and factored steps."""
    law = _law(**SHAPES[shape])
    rate = _field_rate(law)
    for transform in (Elementwise(power=2, moment="factored"), Balanced(), Balanced(iterations=3, side="out")):
        step = transform.first_step(law, BETAS)
        mean, se = _monte_carlo(law, _executed(transform), 30)
        assert _within(step.gain, mean[0], se[0], rate), (transform.name, step.gain, mean[0], se[0])
        assert _within(step.fro, mean[1], se[1], rate), (transform.name, step.fro, mean[1], se[1])
    for moment in ("rows", "columns", "factored"):
        transform = Elementwise(power=2 if moment == "factored" else 1, moment=moment)
        ratio = transform.action_ratio(law, BETAS)
        mean, se = _monte_carlo(law, _action(transform), 30)
        assert _ratio_within(ratio, mean, se, rate), (moment, ratio, mean[0] / mean[1])


@pytest.mark.parametrize("shape", FLAT, ids=str)
def test_post_moment_steps_on_haar_frames_match_their_executed_monte_carlo(shape):
    """NorMuon's row (and the column) moment over Newton-Schulz, and the entry moment's sign agreement <G, sign Q> /
    ||G||_1, on Haar frames (exact for flat profiles) and the spectral equivalent; the row moment's action ratio."""
    law = _law(**SHAPES[shape])
    rate = _spectral_rate(law)
    for block in ("rows", "columns"):
        transform = PostSecondMoment(Orthogonal(), block, beta=0.95)
        step = transform.first_step(law, BETAS)
        mean, se = _monte_carlo(law, _executed(transform), 30)
        assert _within(step.gain, mean[0], se[0], rate), (block, step.gain, mean[0], se[0])
    entry = PostSecondMoment(Orthogonal(), "entry", beta=0.95).first_step(law, BETAS)

    def agreement(g, x):
        q = Orthogonal().execute(torch.from_numpy(g), {}, 1, BETAS, 0.0).numpy()
        return [float(np.sum(g * np.sign(q)) / np.abs(g).sum())]
    mean, se = _monte_carlo(law, agreement, 30)
    predicted = entry.gain * math.sqrt(0.05) / law.grad_l1()
    assert _within(predicted, mean[0], se[0], rate), (predicted, mean[0], se[0])
    rows = PostSecondMoment(Orthogonal(), "rows", beta=0.95)
    mean, se = _monte_carlo(law, _action(rows), 30)
    assert _ratio_within(rows.action_ratio(law, BETAS), mean, se, rate)


@pytest.mark.parametrize("energies", [(1.0,) * 32 + (0.0,) * 8, (4.0, 3.0, 2.0, 1.0, 1.0, 1.0, 0.5, 0.0)],
                         ids=["uniform", "skewed"])
def test_lookup_steps_match_their_executed_monte_carlo(energies):
    """A lookup's independent Gaussian columns with their energies (inactive ones zero): Muon on the spectral equivalent,
    row and column blocks exactly, the factored step and Sinkhorn in the mean field."""
    law = _lookup(24, energies)
    active = sum(e > 0 for e in energies)
    for transform, rate in ((Orthogonal(), 1.0 / min(24, active)), (Elementwise(moment="rows"), 0.0),
                            (Elementwise(moment="columns"), 0.0),
                            (Elementwise(power=2, moment="factored"), 1.0 / 24 + 1.0 / active),
                            (Balanced(), 1.0 / 24 + 1.0 / active)):
        step = transform.first_step(law, BETAS)
        mean, se = _monte_carlo(law, _executed(transform), 60)
        assert _within(step.gain, mean[0], se[0], rate), (transform.name, step.gain, mean[0], se[0])


def _exact_divergence(g, x, steps=5):
    """S_D = X^T D X on one draw, D the Newton-Schulz map's partial divergence by Daleckii-Krein (checked against autograd
    in tests/test_claims_step_constants.py)."""
    from tests.divergence_reference import spectral_divergence
    v, c = spectral_divergence(g, lambda t: ns_iterate(steps, t), lambda t: ns_derivative(steps, t), normalised=True,
                               divided_difference=lambda s, t: ns_divided_difference(steps, s, t))
    xv = v.T @ x
    return xv.T @ (c[:, None] * xv)


@pytest.mark.parametrize("shape", ["correlated", "shared spike", "few uses correlated", "K = cols", "K > cols",
                                   "8 cubed", "6 cubed strong"], ids=str)
def test_the_stein_ratio_brackets_its_ratio_of_expectations(shape):
    """The Stein ratio's bracket (`STEIN_BRACKET`): its mean's equivalent's share on the direction all uses share,
    1^T S_D 1 / tr(S_D M) (what the divergence suppresses), is the executed draws' within the spectral rate, and the
    draws' ratio of expectations K E tr((S_D M)^2) / (E tr S_D M)^2 lies inside the bracket, including where the
    mean-only value is 31-60% short of it (K >= cols)."""
    spec = dict(SHAPES, **{"few uses correlated": dict(rows=64, cols=48, uses=8, batch=2, rho=0.5, across=0.3),
                           "K = cols": dict(rows=16, cols=16, uses=16, batch=2, rho=0.5, across=0.3),
                           "K > cols": dict(rows=16, cols=8, uses=32, batch=4, rho=0.5, across=0.3),
                           "8 cubed": dict(rows=8, cols=8, uses=8, batch=2, rho=0.5, across=0.3),
                           "6 cubed strong": dict(rows=6, cols=6, uses=6, batch=2, rho=0.9, across=0.5)})[shape]
    law = _law(**spec)
    lower, upper = muon_spectrum_response(law).shared
    assert 1.0 <= lower <= upper
    coh = law.coherence
    gram = dense(coh.signals, coh.batch)

    def moments(g, x):
        sd = _exact_divergence(g, x)
        sm = sd @ gram
        return [float(sd.sum()), float(np.trace(sm)), float(np.sum(sm * sm.T))]
    mean, se = _monte_carlo(law, moments, 400 if law.rows < 16 else 200)
    _, basis = separable(law)
    weights = divergence(gradient_spectrum(law), lambda t: ns_iterate(5, t), lambda t: ns_derivative(5, t),
                         lambda a, b: ns_divided_difference(5, a, b), True)
    sd = Block(*basis.weighted(weights), coh.batch)
    shared = coh.batch * float(sd.e.sum()) + coh.batch ** 2 * float(sd.f.sum())       # 1^T S_D 1 in block form
    ratio, measured = shared / (sd @ Block.of(coh.signals, coh.batch)).trace(), mean[0] / mean[1]
    spread = measured * (se[0] / abs(mean[0]) + se[1] / mean[1])
    assert abs(ratio - measured) <= _spectral_rate(law) * abs(measured) + SDS * spread, (ratio, measured, spread)
    k = law.uses
    assert lower <= k * (mean[2] + SDS * se[2]) / (mean[1] - SDS * se[1]) ** 2, (lower, k * mean[2] / mean[1] ** 2)
    assert upper >= k * (mean[2] - SDS * se[2]) / (mean[1] + SDS * se[1]) ** 2, (upper, k * mean[2] / mean[1] ** 2)
    if shape.startswith(("K ", "8")):       # the mean-only side alone is far short there: the upper side is needed
        assert lower < 0.8 * k * mean[2] / mean[1] ** 2


def _polar(g):
    u, s, vt = np.linalg.svd(g, full_matrices=False)
    rank = int((s > 1e-9 * s[0]).sum())
    return u[:, :rank] @ vt[:rank]


@pytest.mark.parametrize("rows", [10, 4], ids=["rank = uses+ < rows", "rank = rows < uses+"])
def test_the_projected_divergence_matches_finite_differences_where_the_gradient_is_rank_deficient(rows, monkeypatch):
    """Signals summing to zero within a sequence (attention's key gradient) leave G rank-deficient while the inputs reach
    its null space: the polar map's slope at 0 is infinite, but the gradient only moves along dDelta X^T with dDelta in
    range(Gamma), so D enters projected on S = span(X P_Gamma) (`equivalents.divergence`). E X^T D X / its trace (M = I)
    against central differences of the executed polar factor along those directions, within the spectral rate; the
    null space read as wholly reached is not."""
    from tensor_engine import equivalents
    t, batch = 4, 2
    law = _law(rows, 12, t * batch, batch=batch, rho=0.4, across=0.2, signals=-1.0 / (t - 1))
    assert Kronecker(0.25, 0.25).first_step(law, BETAS).shared is not None          # derives (no refusal)
    _, basis = separable(law)
    coh = law.coherence
    gamma = dense(coh.signals, batch)
    w, v = np.linalg.eigh(gamma)
    span = v[:, w > 1e-9]

    def engine():
        g = divergence(gradient_spectrum(law), np.ones_like, np.zeros_like, lambda a, b: 1.0 / (a + b), False)
        sd = Block(*basis.weighted(g), batch)
        full = np.kron(np.eye(batch), sd.e) + np.kron(np.ones((batch, batch)), sd.f)
        return full / np.trace(full)

    def projected(g, x):
        q, _ = np.linalg.qr(x @ span)
        ds = np.zeros((q.shape[1],) * 2)
        for a in range(q.shape[1]):
            for i in range(g.shape[0]):
                step = np.zeros_like(g)
                step[i] = 1e-6 * q[:, a]
                ds[:, a] += (_polar(g + step) - _polar(g - step))[i] @ q / 2e-6
        y = q.T @ x
        return (y.T @ ds @ y).ravel()
    mean, _ = _monte_carlo(law, projected, 150)
    measured = mean.reshape(t * batch, -1) / np.trace(mean.reshape(t * batch, -1))
    error = lambda m: np.linalg.norm(m - measured) / np.linalg.norm(measured)
    assert error(engine()) <= _spectral_rate(law), error(engine())
    monkeypatch.setattr(equivalents, "_null_reach", lambda law, positive: np.ones_like(positive, dtype=float))
    assert error(engine()) > _spectral_rate(law)


@pytest.mark.parametrize("shape", [(2, 2, 8), (4, 4, 16), (16, 16, 64), (64, 64, 512), (128, 128, 1024), (100, 100, 1000)],
                         ids=str)
def test_square_spectra_solve(shape):
    """Square i.i.d. gradients with K >= 4 n: the solve converges to `equivalents.SOLVE_ACCURACY` on both unknowns at
    the hard edge (its residual at rounding, its Jacobian's condition ~1e6), and the equivalent keeps its exact mass
    and first moment."""
    m, n, k = shape
    spectrum = singular_law(Separable(Profile.of(np.ones(m)), Profile.of(np.ones(n)), Profile.of(np.ones(k))))
    assert spectrum.error <= QUADRATURE_TOLERANCE           # the unrescaled mass and first moment against the exact ones


def test_the_solve_and_the_integrals_refuse_rather_than_fall_back(monkeypatch):
    """Without continuation steps the Newton path from eta = 1 leaves the Stieltjes branch on a strongly correlated law:
    refused, as is a Gaussian integral whose quadrature error exceeds `INTEGRAL_TOLERANCE`."""
    from tensor_engine import equivalents
    law = separable(_law(**STRONG["few rows"]))[0]
    monkeypatch.setattr(equivalents, "_SUBDIVISIONS", 0)
    equivalents._singular_law.cache_clear()
    with pytest.raises(DerivationError, match="Stieltjes branch"):
        singular_law(law)
    monkeypatch.setattr(equivalents, "INTEGRAL_TOLERANCE", 0.0)
    with pytest.raises(DerivationError, match="quadrature error"):
        equivalents.gaussian_root(Profile.of(np.ones(5)))
    equivalents._singular_law.cache_clear()


def test_the_inverse_power_limit_is_the_hard_edges():
    """The named thresholds: P121 (22)'s exponent over `INVERSE_MOMENT_ORDER`, and `HARD_EDGE_EXPONENT` by how many
    other dimensions equal the smallest."""
    from tensor_engine.equivalents import HARD_EDGE_EXPONENT, INVERSE_MOMENT_ORDER, inverse_power_limit

    def limit(m, n, k):
        return inverse_power_limit(Separable(Profile.of(np.ones(m)), Profile.of(np.ones(n)), Profile.of(np.ones(k))))
    assert limit(32, 32, 32) == min(1 / INVERSE_MOMENT_ORDER, HARD_EDGE_EXPONENT[2])
    assert limit(32, 32, 64) == limit(32, 64, 32) == min(1 / INVERSE_MOMENT_ORDER, HARD_EDGE_EXPONENT[1])
    assert limit(48, 48, 24) == 25 / INVERSE_MOMENT_ORDER and limit(16, 48, 8) == 9 / INVERSE_MOMENT_ORDER
    assert limit(8, 9, 100) == 2 / INVERSE_MOMENT_ORDER


@pytest.mark.parametrize("shape", STRONG, ids=str)
def test_strongly_correlated_spectral_steps_match_their_executed_monte_carlo(shape):
    """Uses correlated at rho >= 0.8 within (and up to rho across) sequences: Muon and the polar factor within
    `SPECTRAL_EQUIVALENT`'s rate, whose K_eff term carries a shared component's weight fluctuation."""
    law = _law(**STRONG[shape])
    for transform, executed in ((Orthogonal(), Orthogonal()), (Kronecker(0.25, 0.25), Orthogonal(orthogonaliser="exact_polar"))):
        step = transform.first_step(law, BETAS)
        mean, se = _monte_carlo(law, _executed(executed), 60)
        rate = _spectral_rate(law)
        assert _within(step.gain, mean[0], se[0], rate), (step.gain, mean[0], se[0], rate)
        assert _within(step.fro, mean[1], se[1], rate), (step.fro, mean[1], se[1], rate)


def test_a_use_covariance_that_is_not_positive_semidefinite_is_refused():
    """Inputs correlated more across sequences than within (across > rho + (1 - rho) / T) have no Gaussian law: refused,
    not clipped."""
    with pytest.raises(DerivationError, match="not positive semidefinite"):
        Orthogonal().first_step(_law(64, 64, 64, batch=4, rho=0.5, across=0.8), BETAS)
    Orthogonal().first_step(_law(64, 64, 64, batch=4, rho=0.5, across=0.5), BETAS)


@pytest.mark.parametrize("shape", [(16, 16, 64), (32, 32, 128)], ids=str)
def test_square_gradients_with_many_uses_match_their_executed_monte_carlo(shape):
    """K >= 4 n square shapes (the hard edge the solve's accuracy is certified at): Muon within the spectral rate."""
    law = _law(*shape)
    step = Orthogonal().first_step(law, BETAS)
    mean, se = _monte_carlo(law, _executed(Orthogonal()), 60)
    assert _within(step.gain, mean[0], se[0], _spectral_rate(law)), (step.gain, mean[0], se[0])
    assert _within(step.fro, mean[1], se[1], _spectral_rate(law)), (step.fro, mean[1], se[1])


@pytest.mark.parametrize("shape, power, refused", [((32, 32, 32), -1.0, True), ((32, 32, 32), -0.4, True),
                                                   ((32, 32, 32), -0.2, False), ((48, 48, 24), -1.0, False),
                                                   ((16, 48, 8), -1.0, False), ((32, 32, 64), -1.0, True),
                                                   ((8, 9, 100), -0.9, True), ((8, 9, 100), -0.4, False)], ids=str)
def test_negative_powers_are_refused_at_the_hard_edge(shape, power, refused):
    """Shampoo's s -> s^p, p < 0: refused at or beyond `equivalents.inverse_power_limit`'s named thresholds; elsewhere
    derived."""
    transform = Kronecker((1 - power) / 4, (1 - power) / 4)
    if refused:
        with pytest.raises(DerivationError, match="hard edge"):
            transform.first_step(_law(*shape), BETAS)
    else:
        assert math.isfinite(transform.first_step(_law(*shape), BETAS).fro)


@pytest.mark.parametrize("shape", [(64, 48, 16), (64, 48, 4), (64, 48, 1)], ids=str)
def test_sinkhorn_thresholds_rows_below_its_certified_bound(shape):
    """Sinkhorn zeroes rows below tau x the mean row norm: `equivalents.zeroed_rows` bounds their fraction from above
    (the executed draws' fraction within three standard errors below it), the default tau is stated, and a tau whose
    zeroed rows move the step beyond the mean field's resolution is refused."""
    from tensor_engine.step_constants import SINKHORN_THRESHOLD
    law = _law(*shape)
    sep = separable(law)[0]
    for tau in (0.3, 0.5):
        bound, _ = zeroed_rows(sep, tau)

        def fraction(g, x):
            norms = np.linalg.norm(g, axis=1)
            return [float(np.mean(norms <= tau * norms.mean()))]
        mean, se = _monte_carlo(law, fraction, 200)
        assert mean[0] - SDS * se[0] <= bound, (tau, mean[0], bound)
        if law.uses == 1:           # one use: |delta_i| below a threshold, the small-ball bound is near tight
            assert bound <= 1.1 * mean[0] + SDS * se[0], (tau, mean[0], bound)
    sc = StepContext(None, 1, 1, tracked=frozenset())
    Balanced().first_step(replace(law, context=sc), BETAS)
    assert SINKHORN_THRESHOLD in sc.stated
    with pytest.raises(DerivationError, match="tau"):
        Balanced(tau=0.9).first_step(law, BETAS)


@pytest.mark.parametrize("shape", [(256, 256, 2), (512, 512, 4)], ids=str)
def test_newton_schulz_of_sign_gain_matches_its_executed_monte_carlo(shape):
    """AdaMuon's direction on a few isotropic uses: its gain's fixed-rank limit (P121 (75)) within its stated rate
    (nu / lambda_1)^2 of the executed Newton-Schulz of Sign(G)."""
    from tensor_engine.update_norms import SignOrthogonal
    law = _law(*shape)
    gain = SignOrthogonal().first_step(law, BETAS).gain
    d = law.uses
    lambda_1 = math.exp(math.lgamma(d / 2) - math.lgamma((d + 1) / 2)) / math.sqrt(math.pi)
    rate = ((1 / math.sqrt(law.rows) + 1 / math.sqrt(law.cols)) / lambda_1) ** 2

    def executed(g, x):
        u = Orthogonal().execute(torch.from_numpy(np.sign(g)), {}, 1, BETAS, 0.0).numpy()
        return [float(np.sum(g * u))]
    mean, se = _monte_carlo(law, executed, 20)
    assert _within(gain, mean[0], se[0], rate), (gain, mean[0], se[0], rate)


@pytest.mark.parametrize("shape", [(256, 256, 64), (128, 256, 128)], ids=str)
def test_newton_schulz_of_sign_on_many_uses_reads_its_surrogates_free_spectrum(shape):
    """From `FREE_SIGN_USES` uses, AdaMuon's direction's gain and size on the flat surrogate's free spectrum (P124
    (47)-(48)): within 1% of the executed Newton-Schulz of Sign(G) (plus three standard errors)."""
    from tensor_engine.update_norms import SignOrthogonal
    law = _law(*shape)
    step = SignOrthogonal().first_step(law, BETAS)

    def executed(g, x):
        u = Orthogonal().execute(torch.from_numpy(np.sign(g)), {}, 1, BETAS, 0.0).numpy()
        return [float(np.sum(g * u)), float(np.linalg.norm(u))]
    mean, se = _monte_carlo(law, executed, 10)
    assert _within(step.gain, mean[0], se[0], 0.01), (step.gain, mean[0], se[0])
    assert _within(step.size, mean[1], se[1], 0.01), (step.size, mean[1], se[1])


def test_haar_frames_under_state_a_probes_step():
    """`HAAR_FRAMES` on a probe's spectra: NorMuon's row moment's gain is under-stated (one-sided, as stated), by at most
    the stated 17% without a spike."""
    law = _law(**SHAPES["probe spectra"])
    transform = PostSecondMoment(Orthogonal(), "rows", beta=0.95)
    step = transform.first_step(law, BETAS)
    mean, se = _monte_carlo(law, _executed(transform), 30)
    assert step.gain <= mean[0] + SDS * se[0] and step.gain >= 0.83 * mean[0] - SDS * se[0], (step.gain, mean[0])


def test_a_positive_divergence_caps_the_upper_stein_side():
    """The polar map's divergence is positive semidefinite, so rho_A = tr(D C D C) / tr(D C)^2 <= 1 and the upper side is
    at most R_S + K (1 + R_S / K), R_S the inputs' own ratio, also where the equivalent's integral of c^2 runs high."""
    law = _law(32, 8, 16, batch=2, rho=0.5, across=0.3)
    lower, upper = Kronecker(0.25, 0.25).first_step(law, BETAS).shared
    coh = law.coherence
    s_m = Block.of(coh.inputs, coh.batch) @ Block.of(coh.signals, coh.batch)
    own = law.uses * (s_m @ s_m).trace() / s_m.trace() ** 2
    assert 1.0 <= lower <= upper <= own + law.uses * (1 + own / law.uses) + 1e-9


@pytest.mark.parametrize("transform, shape, finite", [
    (Kronecker(0.25, 0.25), (32, 8, 8), False),         # nu = 1: 2 (1 - 0) >= nu (its uncapped upper side read 7301)
    (Kronecker(0.25, 0.25), (17, 16, 32), False),       # nu = 2 (P123 referee: engine bracket (1.32, 8.47))
    (Kronecker(0.25, 0.25), (8, 8, 32), False),         # square: the boundary term 2 v v^T delta(s_min)
    (Kronecker(0.25, 0.25), (32, 8, 16), True),         # nu = 9
    (Kronecker(0.5, 0.5), (32, 8, 16), True),           # s^-1: 2 (1 + 1) = 4 < 9
    (Kronecker(0.375, 0.375), (24, 8, 10), False),      # s^-1/2: 2 (1 + 1/2) = 3 >= nu = 3, its size derives (1 < 3/2)
    (Orthogonal(), (2, 16, 16), True),                  # Newton-Schulz: rank R x use rank = 2 x 8
], ids=str)
def test_the_stein_ratio_is_refused_where_its_ratio_of_expectations_is_infinite(transform, shape, finite):
    """`step_constants.stein_refusal`: s^p (p < 1) needs 2 (1 - p) below P121 (22)'s exponent nu, a map with f(0+) != 0
    is refused at equal active row and column ranks at most K, Newton-Schulz needs rank R x rank(Gamma^1/2 S^1/2) > 2;
    stricter than the size's `inverse_power_limit` (the gain and size still derive)."""
    m, n, k = shape
    step = transform.first_step(_law(m, n, k, batch=2, rho=0.5, across=0.3), BETAS)
    assert math.isfinite(step.gain) and math.isfinite(step.size)
    assert (step.shared is not None and not step.refused) == finite, (step.shared, step.refused)


@pytest.mark.parametrize("shape, power", [((48, 48, 24), -1.0), ((16, 48, 8), -1.0), ((48, 48, 24), -2.0),
                                          ((48, 64, 96), -1.0)], ids=str)
def test_integer_negative_powers_read_their_exact_finite_size_moments(shape, power):
    """s -> s^-1, s^-2 (Shampoo's full and squared inverse): E Sum s^2p exactly at finite size for flat profiles (P124
    (68), (70); independent and flat uses here), the executed draws' mean within three standard errors, where the free
    value (+8.9% to +17% at s^-1) is outside."""
    law = _law(*shape)
    e = (1 - power) / 4
    step = Kronecker(e, e).first_step(law, BETAS)

    def moment(g, x):
        s = np.linalg.svd(g, compute_uv=False)
        return [float(np.sum(s[s > 1e-9 * s[0]] ** (2 * power)))]
    mean, se = _monte_carlo(law, moment, 400)
    assert _within(step.size ** 2, mean[0], se[0], 0.0), (step.size ** 2, mean[0], se[0])
    spectrum, frob = gradient_spectrum(law), math.sqrt(law.grad_f2())
    free = frob ** (2 * power) * float(spectrum.weights @ spectrum.values ** (2 * power))
    assert not _within(free, mean[0], se[0], 0.0)


def test_a_post_step_moments_coherence_ratio_is_refused_not_read_entrywise():
    """NorMuon's row moment over Newton-Schulz on correlated uses: its divergence is not symmetric (P123 (4.3)), so its
    coherence ratio is refused rather than read as the entrywise steps': kept through a rescaling wrapper, raised by
    `ParamStep.shared_factor` and `cross_factor`; its gain and size stand, and on independent uses nothing is refused."""
    from tensor_engine.step_constants import ParamStep
    from tensor_engine.update_norms import UnitRMS
    law = _law(**SHAPES["correlated"])
    transform = PostSecondMoment(Orthogonal(), "rows", beta=0.95)
    step = UnitRMS(transform, 0.2, by="actual").first_step(law, BETAS)
    assert "nonsymmetric" in step.refused and math.isfinite(step.gain)
    param = ParamStep("W", 0, law, step, 1.0, False, "normuon", mixed=True, coherence=law.coherence)
    with pytest.raises(DerivationError, match="nonsymmetric"):
        param.shared_factor()
    with pytest.raises(DerivationError, match="nonsymmetric"):
        param.cross_factor(replace(param, name="V"), law.uses)
    assert not transform.first_step(_law(**SHAPES["few uses"]), BETAS).refused


def test_mass_above_the_normalised_value_one_is_refused_beyond_the_rate(monkeypatch):
    """A dominant shared component's bump above t = 1 is read at 1 within `Separable.rate`, refused beyond it."""
    from tensor_engine import equivalents
    law = separable(_law(**STRONG["one shared component"]))[0]
    equivalents._singular_law.cache_clear()
    spectrum = singular_law(law)
    assert spectrum.weights @ np.clip(spectrum.nodes - 1, 0, None) > 0
    monkeypatch.setattr(Separable, "rate", property(lambda self: 0.0))
    equivalents._singular_law.cache_clear()
    with pytest.raises(DerivationError, match="above the normalised singular value 1"):
        singular_law(law)
    equivalents._singular_law.cache_clear()


@pytest.mark.parametrize("shape", [(16, 16, 32), (16, 32, 16)], ids=str)
def test_conditionally_square_stein_ratios_are_refused_with_their_reasons(shape):
    """Active rows = min(cols, uses) (G | X square): nu = 1 refuses every p <= 1/2; the stated reason is the polar
    factor's jump term at p = 0 and the non-integrable a.e. divergence at p < 0 (P124 (30)-(31))."""
    law = _law(*shape, batch=2, rho=0.5, across=0.3)
    assert "jump" in Kronecker(0.25, 0.25).first_step(law, BETAS).refused
    assert "not integrable" in Kronecker(0.3, 0.3).first_step(law, BETAS).refused         # s^-0.2


def test_the_stein_ratio_is_refused_where_its_unweighted_divergence_is_not_the_gains():
    """A non-flat row profile: the coherent change pairs through D_R = E[F^T G | X] A^+ (P124 (3)), not the unweighted
    divergence integrated here, so the ratio is refused; and a Jacobian Gram weighting uses outside the signals' range
    (M not <= c Gamma) is refused."""
    spiked = _law(32, 32, 32, batch=2, rho=0.5, across=0.3, row_profile=np.r_[31.0, np.ones(31)])
    assert "D_R" in Orthogonal().first_step(spiked, BETAS).refused
    law = _law(32, 32, 32, batch=2, rho=0.5, across=0.3, signals=-1.0 / 15)       # signals sum to zero per sequence
    gram = replace(law.delta, gram=Uses(np.eye(16), 0.0))
    assert "range" in Orthogonal().first_step(replace(law, delta=gram), BETAS).refused
    assert not Orthogonal().first_step(law, BETAS).refused


def test_newton_schulz_stein_ratio_is_refused_at_rank_two():
    """rows x use rank = 2 (two rows, one shared use direction): K tr H^2 / (E tr H)^2 diverges (P123 (2.6))."""
    law = replace(_law(2, 16, 16), coherence=coherence(Uses(np.ones((8, 8)), 1.0), Uses(np.ones((8, 8)), 1.0), 2))
    step = Orthogonal().first_step(law, BETAS)
    assert "infinite" in step.refused and step.shared is None


def test_a_rank_one_divergence_is_its_one_singular_directions():
    """A rank-one gradient (one positive use class) has no density for `use_densities` to integrate: its use class holds
    the one right singular vector, so E Y^T D Y is D's value there, (rows - 1) f(1) for a normalised map, exactly."""
    law = Separable(Profile.of(np.ones(16)), Profile.of(np.ones(12)), Profile(np.array([0.0, 1.0]), np.array([3.0, 1.0])))
    spectrum = singular_law(law)
    g = divergence(spectrum, lambda t: ns_iterate(5, t), lambda t: ns_derivative(5, t),
                   lambda a, b: ns_divided_difference(5, a, b), True)
    assert g[1] == pytest.approx(15 * ns_iterate(5, 1.0), rel=1e-12)


def test_negative_controls_fire():
    """Each comparison can fail: the spectral equivalent of half the uses, an exact column step of a flat profile against
    a probe's draws, the factored mean field of many uses (rows' use norms read as constant, the i.i.d. limit) against
    four uses' draws, and Sinkhorn's likewise, all leave their tolerances."""
    law = _law(**SHAPES["uses ~ cols"])
    half = _law(**dict(SHAPES["uses ~ cols"], uses=32))
    mean, se = _monte_carlo(law, _executed(Orthogonal()), 30)
    assert not _within(Orthogonal().first_step(half, BETAS).gain * math.sqrt(law.grad_f2() / half.grad_f2()), mean[0],
                       se[0], _spectral_rate(law))
    probe = _law(**SHAPES["probe spectra"])
    flat = _law(**dict(SHAPES["probe spectra"], row_profile=None, col_profile=None))
    columns = Elementwise(moment="columns")
    mean, se = _monte_carlo(probe, _executed(columns), 60)
    assert not _within(columns.first_step(flat, BETAS).gain, mean[0], se[0], 0.0)
    factored = Elementwise(power=2, moment="factored")
    few, many = _law(**SHAPES["few uses"]), _law(**dict(SHAPES["few uses"], uses=1024))
    mean, se = _monte_carlo(few, _executed(factored), 30)
    iid = factored.first_step(many, BETAS).gain * math.sqrt(few.grad_f2() / many.grad_f2())
    assert not _within(iid, mean[0], se[0], _field_rate(few))
    mean, se = _monte_carlo(few, _executed(Balanced()), 30)
    iid = Balanced().first_step(many, BETAS).gain * math.sqrt(few.grad_f2() / many.grad_f2())
    assert not _within(iid, mean[0], se[0], _field_rate(few))


def test_a_rank_one_spectrum_is_exact_and_states_nothing():
    """One use (or a part all uses share) is rank one: its one normalised singular value is 1, exactly."""
    sc = StepContext(None, 1, 1, tracked=frozenset())
    law = _law(32, 24, 1)
    step = Orthogonal().first_step(replace(law, context=sc), BETAS)
    assert step.gain == pytest.approx(ns_iterate(5, 1.0) * math.sqrt(law.grad_f2()), rel=1e-12)
    assert not sc.stated
    shared = coherence(Uses(np.ones((1, 1)), 1.0), Uses(np.ones((1, 1)), 1.0), 5000, inputs=4)
    law = replace(_law(4, 4, 5000), coherence=shared)
    assert Orthogonal().first_step(law, BETAS).gain == pytest.approx(ns_iterate(5, 1.0) * math.sqrt(law.grad_f2()))


def test_the_quadrature_refuses_beyond_its_tolerance(monkeypatch):
    """The singular law's quadrature is checked against its exact mass (the rank) and first moment; a deviation beyond
    `QUADRATURE_TOLERANCE` is refused, not rescaled."""
    from tensor_engine import equivalents
    law = Separable(Profile.of(np.ones(40)), Profile.of(np.ones(30)), Profile.of(np.ones(20)))
    assert singular_law(law).error <= QUADRATURE_TOLERANCE
    monkeypatch.setattr(equivalents, "QUADRATURE_TOLERANCE", 0.0)
    equivalents._singular_law.cache_clear()
    with pytest.raises(DerivationError, match="quadrature"):
        singular_law(law)
    equivalents._singular_law.cache_clear()

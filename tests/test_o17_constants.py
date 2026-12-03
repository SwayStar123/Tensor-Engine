"""Independent identities and high-precision references for the scalar constants."""
import math
from dataclasses import replace
from fractions import Fraction as F
from types import SimpleNamespace

import json
from pathlib import Path

import mpmath as mp
import numpy as np
import pytest

from tensor_engine import constants, gaussian_forms
from tensor_engine.activations import ACTIVATIONS, key, resolve
from tensor_engine.errors import DerivationError
from tensor_engine.formats import E4M3, E5M2, BlockScaled
from tensor_engine.gaussian_forms import RADIUS, Piecewise, moment
from tensor_engine.precision.range import block_fractions
from tensor_engine.scalar_integrals import gaussian_root, laplace_root
from tensor_engine.step_constants import (MOMENT_MATCHED_NORM, GradientLaw, Stat, StepContext, block_rank_one_step,
                                          dense_columns, expected_l1)


def checked(actual, reference, tolerance=2e-12):
    reference = float(reference)
    assert actual == pytest.approx(reference, rel=tolerance, abs=tolerance)
    assert actual != pytest.approx(reference + 100 * tolerance * max(1, abs(reference)), rel=tolerance, abs=tolerance)


@pytest.mark.parametrize("name", ["silu", "gelu"])
@pytest.mark.parametrize("scale", [0.0, 0.03, 1.3, 1000.0])
def test_absolute_mean_reads_the_claim_without_quadrature(monkeypatch, name, scale):
    def forbidden(*args, **kwargs):
        raise AssertionError("the claim needs no quadrature")

    monkeypatch.setattr(constants, "moment", forbidden)
    with mp.workdps(60):
        checked(constants.act_abs(name, scale), mp.mpf(scale) / mp.sqrt(2 * mp.pi), 2e-15)


@pytest.mark.parametrize("name,derivative", [
    ("tanh", lambda x: 1 / mp.cosh(x) ** 2),
    ("silu", lambda x: 1 / (1 + mp.exp(-x)) + x * mp.exp(-x) / (1 + mp.exp(-x)) ** 2),
    ("gelu", lambda x: (1 + mp.erf(x / mp.sqrt(2))) / 2 + x * mp.exp(-x * x / 2) / mp.sqrt(2 * mp.pi)),
    ("sin", mp.cos),
    ("sigmoid", lambda x: 1 / (4 * mp.cosh(x / 2) ** 2)),
])
def test_derivative_moments_against_independent_exact_derivatives(name, derivative):
    scale = 1.7
    with mp.workdps(50):
        def moment(power, absolute=False):
            def integrand(z):
                d = derivative(scale * z)
                return (abs(d) if absolute else d) ** power * mp.exp(-z * z / 2) / mp.sqrt(2 * mp.pi)

            grid = [mp.mpf(k) / 8 for k in range(-160, 161)]
            zeros = [mp.findroot(lambda z: derivative(scale * z), (a, b), solver="anderson")
                     for a, b in zip(grid, grid[1:]) if derivative(scale * a) * derivative(scale * b) < 0]
            return mp.quad(integrand, [-mp.inf, *sorted(set(zeros) | {0}), mp.inf])

        second = moment(2)
        checked(constants.act_derivative_rms(name, scale), mp.sqrt(second), 2e-12)
        checked(constants.act_derivative_abs(name, scale), moment(1, True), 2e-12)
        checked(constants.act_derivative_kurtosis(name, scale), moment(4) / second ** 2, 2e-12)


def _autograd(name, x):
    """The torch executor's derivative at ``x`` (float64), with its choices at kinks."""
    import torch
    z = torch.tensor(x, dtype=torch.float64, requires_grad=True)
    (dy,) = torch.autograd.grad(resolve(ACTIVATIONS[name].torch)(z).sum(), z)
    return dy.numpy()


@pytest.mark.parametrize("name", ["relu", "abs", "identity", key("leaky_relu", {"negative_slope": 0.2})])
def test_declared_linear_halves_and_autograd_kinks(name):
    activation = ACTIVATIONS[name]
    slopes = activation.linear_halves
    actual = _autograd(name, np.array([-2.0, 0.0, 3.0]))
    np.testing.assert_array_equal(actual, [slopes[0], activation.derivative_at_zero, slopes[1]])
    assert actual[0] != slopes[0] + 0.25
    checked(constants.act_derivative_rms(name, 2.3), math.sqrt(sum(v * v for v in slopes) / 2), 2e-15)
    checked(constants.act_derivative_abs(name, 2.3), sum(abs(v) for v in slopes) / 2, 2e-15)
    checked(constants.act_derivative_kurtosis(name, 2.3),
            2 * sum(v ** 4 for v in slopes) / sum(v * v for v in slopes) ** 2)


@pytest.mark.parametrize("scale", [0.0, 1.3, 9.0])
def test_declared_exponential_uses_the_gaussian_moment_generating_function(monkeypatch, scale):
    def forbidden(*args, **kwargs):
        raise AssertionError("exponential Gaussian moments are analytic")

    monkeypatch.setattr(gaussian_forms, "_integral", forbidden)
    with mp.workdps(60):
        variance = mp.mpf(scale) ** 2
        checked(constants.act_abs("exp", scale), mp.exp(variance / 2), 3e-14)
        checked(constants.act_rms("exp", scale), mp.exp(variance), 3e-14)
        checked(constants.act_moment("exp", 4, scale), mp.exp(8 * variance), 3e-14)
        checked(constants.act_derivative_abs("exp", scale), mp.exp(variance / 2), 3e-14)
        checked(constants.act_derivative_rms("exp", scale), mp.exp(variance), 3e-14)
        checked(constants.act_derivative_kurtosis("exp", scale), mp.exp(4 * variance), 3e-14)
        for derivative in (False, True):
            checked(constants.act_corr_map("exp", scale, derivative)(0.7), mp.exp(variance * (mp.mpf(0.7) - 1)), 3e-14)


@pytest.mark.parametrize("rho", [-0.999999, -0.3, 0.6, 0.999999])
def test_declared_halfline_kernels_against_arccosine_and_arcsine(rho):
    with mp.workdps(60):
        angle = mp.acos(rho)
        kernel = (mp.sin(angle) + (mp.pi - angle) * rho) / mp.pi
        checked(constants.act_corr("relu", 1000, rho), kernel, 2e-15)
        checked(constants.act_corr_map("abs", 2, True)(rho), 2 * mp.asin(rho) / mp.pi, 2e-15)
        slope = mp.mpf("0.2")
        name = key("leaky_relu", {"negative_slope": float(slope)})
        checked(constants.act_corr(name, 0.1, rho), (2 * slope * rho + (1 - slope) ** 2 * kernel) / (1 + slope ** 2),
                2e-15)


def test_laplace_simpson_bound_holds_for_a_discrete_energy_law():
    value, error = laplace_root(lambda t: np.logaddexp(math.log(0.3) - t, math.log(0.7) - 4 * t), 3.1, 45.1)
    assert abs(value - 1.7) <= error + 2e-15
    assert error <= 2e-12 * math.sqrt(3.1)
    assert abs(value - 1.8) > error


@pytest.mark.parametrize("covariance,mean", [
    ([[2.0]], None),
    ([[1.0, 1.0], [1.0, 1.0]], None),
    ([[2.0, 0.4], [0.4, 0.5]], [0.3, -0.7]),
])
def test_gaussian_norm_against_high_precision_laplace_integral(covariance, mean):
    with mp.workdps(60):
        sigma = mp.matrix(covariance)
        shift = mp.matrix(mean or [0] * len(covariance))
        eigenvalues, vectors = mp.eigsy(sigma)
        projected = vectors.T * shift

        def integrand(v):
            if v == 0:
                return sum(sigma[i, i] for i in range(len(covariance))) + (shift.T * shift)[0]
            log_laplace = sum(-mp.log1p(2 * v * v * eigenvalues[i]) / 2
                              - v * v * projected[i] ** 2 / (1 + 2 * v * v * eigenvalues[i])
                              for i in range(len(covariance)))
            return -mp.expm1(log_laplace) / (v * v)

        reference = mp.quad(integrand, [0, 1, mp.inf]) / mp.sqrt(mp.pi)
        value, error = gaussian_root(covariance, mean, error=True)
        assert abs(mp.mpf(value) - reference) <= error + mp.mpf("3e-15") * reference
        energy = sum(sigma[i, i] for i in range(len(covariance))) + (shift.T * shift)[0]
        assert error <= 2e-12 * math.sqrt(float(energy))
        checked(value, reference, 3e-12)


def test_gaussian_norm_degenerate_and_invalid_covariances():
    checked(gaussian_root([[0.0]], [3.0], offset=7), 4.0, 2e-15)
    for covariance in ([[1, 2], [2, 1]], [[1, 0.1], [0, 1]], [1, 2]):
        with pytest.raises(ValueError):
            gaussian_root(covariance)


@pytest.mark.parametrize("scale", [1e-100, 1.0, 1e100])
def test_gaussian_norm_is_homogeneous_without_moment_overflow(scale):
    with mp.workdps(60):
        reference = mp.mpf(scale) * mp.sqrt(mp.pi / 2)
        value, error = gaussian_root(np.eye(2) * scale ** 2, error=True)
        assert abs(mp.mpf(value) - reference) <= error + 3e-15 * reference
        assert abs(mp.mpf(value) - reference * mp.mpf("1.001")) > error


def test_norm_readings_are_exact_where_the_law_is_known_and_stated_elsewhere():
    """Gaussian factors read the chi mean, constant magnitudes sqrt(K), both unstated; anything else is Gamma-matched,
    inside Hoelder's bracket, and stated (`MOMENT_MATCHED_NORM`)."""
    def context():
        return StepContext(None, 1, 1, frozenset())

    with mp.workdps(50):
        chi = lambda k: mp.sqrt(2) * mp.gamma(mp.mpf(k + 1) / 2) / mp.gamma(mp.mpf(k) / 2)
        x, d = Stat(0.4), Stat(0.3)
        sc = context()
        law = GradientLaw(2, dense_columns(5, 1, x), -2, d, 1, True, x, context=sc)
        checked(block_rank_one_step(law, True).gain, 2 * 2 * d.abs * mp.sqrt(5) * mp.mpf("0.4") * chi(5), 3e-15)
        checked(block_rank_one_step(law, False).gain, 2 * 5 * x.abs * mp.sqrt(2) * mp.mpf("0.3") * chi(2), 3e-15)
        several = GradientLaw(2, dense_columns(5, 6, x), -2, d, 6, True, x, context=sc)
        checked(expected_l1(several), 2 * 5 * 2 * mp.sqrt(2 / mp.pi) * mp.mpf("0.12") * chi(6), 3e-15)
        constant = Stat(0.4, abs_mean=0.4, kurt=1)
        checked(expected_l1(replace(several, x=constant, columns=dense_columns(5, 6, constant))),
                2 * 5 * 2 * mp.sqrt(2 / mp.pi) * mp.mpf("0.12") * mp.sqrt(6), 3e-15)
        assert not sc.stated
    heavy = Stat(0.4, abs_mean=0.25, kurt=6)
    for read in (lambda law: block_rank_one_step(law, True), expected_l1):
        sc = context()
        read(GradientLaw(2, dense_columns(5, 6 if read is expected_l1 else 1, heavy), -2, d, 6 if read is expected_l1
                         else 1, True, heavy, context=sc))
        assert list(sc.stated) == [MOMENT_MATCHED_NORM]
    with pytest.raises(DerivationError, match="not derived"):
        dense_columns(5, 6, x)[0].root_mean()


def test_derived_gaussians_stay_gaussian_and_other_readings_are_stated():
    """A sum of Gaussians (its kurtosis rounds near 3) and a scaled Gaussian are still read as Gaussians; a non-Gaussian
    signal and correlated uses state their readings; a zero tensor's norm is 0."""
    from tensor_engine.step_constants import (EFFECTIVE_USES_NORM, SCALE_MIXTURE_SIGNAL, scaled, sum_kurtosis,
                                              vector_norm)
    summed = Stat(math.sqrt(0.3 ** 2 + 0.7 ** 2), kurt=sum_kurtosis(Stat(0.3), Stat(0.7)))
    assert summed.kurt != 3 and summed.gaussian and scaled(Stat(0.4), 3.7).gaussian
    assert not Stat(0.4, kurt=3.001).gaussian and not Stat(0.4, abs_mean=0.3).gaussian
    sc = StepContext(None, 1, 1, frozenset())
    assert vector_norm(Stat(0.0, abs_mean=0.0, kurt=0.0), 5, sc) == 0.0
    x, heavy = Stat(0.4), Stat(0.3, abs_mean=0.2, kurt=6)
    expected_l1(GradientLaw(2, dense_columns(5, 6, x), 1, heavy, 6, True, x, context=sc))
    assert set(sc.stated) == {SCALE_MIXTURE_SIGNAL, MOMENT_MATCHED_NORM}

    class Correlated:
        effective_uses, batch, signals = 3.5, 0, None
    sc = StepContext(None, 1, 1, frozenset())
    expected_l1(GradientLaw(2, dense_columns(5, 6, x), 1, Stat(0.3), 6, True, x, coherence=Correlated(), context=sc))
    assert list(sc.stated) == [EFFECTIVE_USES_NORM]


def test_identical_supplied_moments_do_not_determine_the_norm_mean():
    with mp.workdps(70):
        base = [mp.mpf(1) / 5] * 5
        other = [p + mp.mpf(v) / 240 for p, v in zip(base, [5, -18, 24, -14, 3])]
        for power in (0, 1, 2, 4):
            checked(sum(p * j ** power for j, p in enumerate(base)), sum(p * j ** power for j, p in enumerate(other)),
                    1e-15)
        norm = lambda ps: sum(p * q * mp.sqrt(i * i + j * j) for i, p in enumerate(ps) for j, q in enumerate(ps))
        assert abs(norm(base) - norm(other)) > mp.mpf("1e-6")


def test_zero_energy_variance_determines_norms_without_a_gaussian_declaration():
    x, d = Stat(2.0, abs_mean=2.0, kurt=1), Stat(3.0, abs_mean=3.0, kurt=1)
    sc = StepContext(None, 1, 1, frozenset())
    law = GradientLaw(2, dense_columns(3, 1, x), 1, d, 1, True, x, context=sc)
    with mp.workdps(50):
        checked(block_rank_one_step(law, True).gain, 2 * 3 * mp.sqrt(3) * 2 * mp.sqrt(3), 2e-15)
        checked(block_rank_one_step(law, False).gain, 3 * 2 * mp.sqrt(2) * 3 * mp.sqrt(2), 2e-15)
    assert not sc.stated


@pytest.mark.parametrize("scale,ma,mb", [(0.0, 1.0, 0.5), (0.7, 1.2, 0.4), (2.0, 0.0, 1.0), (1.0, 0.0, 0.0)])
def test_lerp_first_step_against_gaussian_integrals(monkeypatch, scale, ma, mb):
    from tensor_engine.primitives.lerp import Lerp
    from tensor_engine.step_constants import StepContext

    monkeypatch.setattr("tensor_engine.primitives.base.weight_std", lambda op, ctx: scale)
    sc = StepContext(SimpleNamespace(), 1, 1, frozenset())
    rule = Lerp().first_step(None, [Stat(math.sqrt(ma)), Stat(math.sqrt(mb))], None, sc)
    with mp.workdps(60):
        density = lambda z: mp.exp(-z * z / 2) / mp.sqrt(2 * mp.pi)
        energy = lambda z: (1 - scale * z) ** 2 * ma + (scale * z) ** 2 * mb
        first = mp.quad(lambda z: energy(z) * density(z), [-mp.inf, 0, mp.inf])
        fourth = 3 * mp.quad(lambda z: energy(z) ** 2 * density(z), [-mp.inf, 0, mp.inf])
        absolute = mp.sqrt(2 / mp.pi) * mp.quad(lambda z: mp.sqrt(energy(z)) * density(z), [-mp.inf, 0, mp.inf])
        checked(rule.abs_mean, absolute, 3e-12)
        checked(rule.kurt, fourth / first ** 2 if first else 3, 3e-12)
        for result, mean in zip(rule.backward(Stat(1)), (1, 0)):
            moment = mp.quad(lambda z: (mean + scale * z) ** 2 * density(z), [-mp.inf, 0, mp.inf])
            absolute = mp.quad(lambda z: abs(mean + scale * z) * density(z),
                               [-mp.inf, -mean / scale, mp.inf] if scale else [-mp.inf, 0, mp.inf])
            fourth = 3 * mp.quad(lambda z: (mean + scale * z) ** 4 * density(z), [-mp.inf, 0, mp.inf])
            checked(result.rms, mp.sqrt(moment), 2e-14)
            checked(result.abs, mp.sqrt(2 / mp.pi) * absolute, 2e-14)
            checked(result.kurt, fourth / moment ** 2 if moment else 3, 2e-14)


@pytest.mark.parametrize("element", [E4M3, E5M2])
@pytest.mark.parametrize("block", [1, 2, 32])
def test_block_binades_against_independent_high_precision_order_statistics(element, block):
    fmt, rms = BlockScaled(element, block=block), 1.3
    with mp.workdps(50):
        cdf = lambda x: mp.erf(x / rms / mp.sqrt(2))
        density = lambda x: mp.sqrt(2 / mp.pi) / rms * mp.exp(-x * x / (2 * rms * rms))
        references = []
        for boundary, overflow in ((element.overflow, True), (element.normal, False), (element.flush, False)):
            total = mp.mpf(0)
            for exponent in range(-70, 10):
                low, high = mp.mpf(2) ** exponent, mp.mpf(2) ** (exponent + 1)
                threshold = mp.mpf(2) ** (exponent - element.emax) * mp.mpf(boundary.numerator) / boundary.denominator
                edges = [low, threshold, high] if low < threshold < high else [low, high]

                def integrand(m):
                    p = cdf(m)
                    selected = int(m >= threshold) if overflow else int(m < threshold)
                    other = max(p - cdf(threshold), 0) if overflow else cdf(min(m, threshold))
                    return density(m) * (p ** (block - 1) * selected
                                         + ((block - 1) * p ** (block - 2) * other if block > 1 else 0))

                total += mp.quad(integrand, edges)
            references.append(total)
        actual = block_fractions(fmt, rms)
        for value, reference in zip((actual.overflow, actual.subnormal, actual.flush), references):
            checked(value, reference, 3e-14)




# ----- declared forms (`gaussian_forms`) and the constants read from them ---------------------------------------------

FORMED = [name for name in ACTIVATIONS if ACTIVATIONS[name].gaussian_form is not None] + \
    [key("leaky_relu", {"negative_slope": 0.2})]
REFERENCES = json.loads(Path(__file__).with_name("constant_references.json").read_text())
ULP = 2.0 ** -52
MC_DRAWS, MC_SIGMAS = 2_000_000, 5      # 5 standard errors: ~6e-7 per check, ~1e-4 over the parametrisation


def _executed(name, x):
    import torch
    return resolve(ACTIVATIONS[name].torch)(torch.tensor(x, dtype=torch.float64)).numpy()


def _agrees(declared, executed, x):
    """Within 4e-15 relative, plus 4e-15 max(1, |x|) absolute: the executor rounds terms of size |x| (gelu_tanh's
    x (1 + tanh) is 0 in floats where it is -5e-15)."""
    declared, executed = np.asarray(declared, dtype=float), np.asarray(executed, dtype=float)
    bad = np.abs(declared - executed) > 4e-15 * (np.abs(executed) + np.maximum(1, np.abs(x)))
    assert not bad.any(), list(zip(x[bad][:5], declared[bad][:5], executed[bad][:5]))


@pytest.mark.parametrize("name", FORMED)
def test_declared_forms_are_the_executed_functions_and_derivatives(name):
    """Each `gaussian_form`, evaluated in arb, against the torch executor on [-40, 40] and beside its edges, and its
    declared derivative against autograd away from them (`constants.DECLARED_FORMS`: grid-checked, not proved); a
    perturbed declaration fails."""
    form = ACTIVATIONS[name].gaussian_form
    edges = [float(e) for e in getattr(form, "edges", ())]
    x = np.concatenate([np.linspace(-40, 40, 8001), *[[e - 1e-7, e + 1e-7] for e in edges]])
    _agrees([form(v) for v in x], _executed(name, x), x)
    smooth = x[np.all([np.abs(x - e) > 1e-6 for e in edges], axis=0)] if edges else x
    derivative, executed = np.array([form.derivative()(v) for v in smooth]), _autograd(name, smooth)
    # torch's hardsigmoid backward multiplies by float32 1/6: one positive factor, which no correlation sees
    factor = float(np.max(np.abs(executed))) / float(np.max(np.abs(derivative)))
    assert abs(factor - 1) < 1e-7
    _agrees(factor * derivative, executed, smooth)
    if isinstance(form, Piecewise):
        wrong = Piecewise(form.edges, form.polynomials[:-1] + ((*form.polynomials[-1], F(1, 1000)),))
        with pytest.raises(AssertionError):
            _agrees([wrong(v) for v in x], _executed(name, x), x)


def _within(actual, reference, relative, scale=0.0):
    """|actual - reference| within the engine's budget ``relative`` of max(|reference|, scale), plus 4 ulps of
    rounding."""
    assert abs(actual - reference) <= relative * max(abs(reference), scale) + 4 * ULP * abs(reference), \
        (actual, reference)


def _reference(name, which, r):
    return {k: float(v) for k, v in REFERENCES["moments"][name][f"{which} {r!r}"].items()}


MOMENTS = [(name, which, r) for name in REFERENCES["moments"] for which in "fd"
           for r in (0.01, 0.3, 1.0, 3.0, 30.0)]


@pytest.mark.parametrize("name,which,r", MOMENTS)
def test_moment_enclosures_hold_the_independent_references(name, which, r):
    """E h(f(rZ)) of the declared form or derivative, h in (y, y^2, y^4, |y|): the enclosure overlaps the generator's
    40-digit value (`tests/constant_references.py`) and is within RADIUS; exp's at r = 30 overflows a float and is
    refused."""
    from tests.constant_references import enclosure_misses
    form, bound = constants._form(name, which == "d")
    selectors = {"mean": gaussian_forms.MEAN, "square": gaussian_forms.SQUARE, "fourth": gaussian_forms.FOURTH,
                 "absolute": gaussian_forms.ABSOLUTE}
    if name == "exp" and r == 30.0:
        with pytest.raises(DerivationError, match="not a finite float"):
            constants.act_moment(name, 4, r)
        return
    for kind, h in selectors.items():
        reference = REFERENCES["moments"][name][f"{which} {r!r}"][kind]
        ball = moment(form, bound, r, h)
        scale = math.sqrt(float(REFERENCES["moments"][name][f"{which} {r!r}"]["square"])) if kind == "mean" else 0.0
        assert enclosure_misses(ball, reference, 1e-38 * max(abs(float(reference)), scale)) is None
        assert float(ball.rad()) <= RADIUS * abs(float(ball.mid())) or kind == "mean"


@pytest.mark.parametrize("name,which,r", MOMENTS)
def test_moment_readers_against_the_independent_references(name, which, r):
    """Every moment reader (act_moment, act_rms, act_abs, act_kurtosis and the derivative's) against the 40-digit
    references, to the engine's own budget RADIUS (a claim or a pair of slopes: to its float rounding)."""
    if name == "exp" and r == 30.0:
        return      # refused: the enclosure test above
    m = _reference(name, which, r)
    if which == "f":
        for p, kind in ((1, "mean"), (2, "square"), (4, "fourth")):
            _within(constants.act_moment(name, p, r), m[kind], RADIUS, math.sqrt(m["square"]) if p == 1 else 0.0)
        _within(constants.act_rms(name, r), math.sqrt(m["square"]), RADIUS)
        _within(constants.act_abs(name, r), m["absolute"], RADIUS)
        _within(constants.act_kurtosis(name, r), m["fourth"] / m["square"] ** 2, 3 * RADIUS)
    elif m["square"] > 0:
        _within(constants.act_derivative_rms(name, r), math.sqrt(m["square"]), RADIUS)
        _within(constants.act_derivative_abs(name, r), m["absolute"], RADIUS)
        _within(constants.act_derivative_kurtosis(name, r), m["fourth"] / m["square"] ** 2, 3 * RADIUS)


KERNELS = sorted(REFERENCES["kernels"])


@pytest.mark.parametrize("entry", KERNELS)
def test_correlations_against_the_independent_references(entry):
    """C(rho) of the activation or its derivative against the generator's reference (1-D mpmath at 40 digits, or a
    long-double product rule within its recorded error), to the budget RADIUS; where the enclosure does not close
    within TERMS (or E f^2 overflows a float) it refuses, typed; C(1) = 1."""
    name, which, r, rho = entry.split()
    mapped = constants.act_corr_map(name, float(r), which == "d")
    if REFERENCES["kernels"][entry] == "refused":
        with pytest.raises(DerivationError, match="wider than the budget|not a finite float"):
            mapped(float(rho))
        return
    value, error = REFERENCES["kernels"][entry]
    assert abs(mapped(float(rho)) - float(value)) <= RADIUS + float(error) + 4 * ULP
    assert mapped(1.0) == 1.0


def _draws(r, rho):
    z = np.random.default_rng(0).standard_normal((2, MC_DRAWS))
    return r * z[0], r * (rho * z[0] + math.sqrt((1 - rho) * (1 + rho)) * z[1])


# exp at r = 3: e^{X + Y}'s own variance is e^{36 (1 + rho)}-heavy, so its sample standard error is itself unreliable
MONTE_CARLO = [(name, which, r, rho) for name in FORMED for which in "fd"
               for r, rho in ((0.3, -0.9), (1.0, -0.5), (1.0, 0.5), (1.0, 0.9), (3.0, 0.5))
               if not (name == "exp" and r == 3.0)]


@pytest.mark.parametrize("name,which,r,rho", MONTE_CARLO)
def test_correlations_against_monte_carlo(name, which, r, rho):
    """The ratio E f(X) f(Y) / E f(X)^2 of the executor (autograd for f') over 2e6 fixed-seed draws against C(rho),
    within MC_SIGMAS delta-method standard errors plus the pairwise sums' rounding (log2 N ulps)."""
    x, y = _draws(r, rho)
    f = _executed if which == "f" else _autograd
    fx = f(name, x)
    products, squares = fx * f(name, y), fx * fx
    ratio = float(np.mean(products)) / float(np.mean(squares))
    error = float(np.std(products - ratio * squares)) / float(np.mean(squares)) / math.sqrt(MC_DRAWS)
    predicted = constants.act_corr_map(name, r, which == "d")(rho)
    assert abs(ratio - predicted) <= MC_SIGMAS * error + math.log2(MC_DRAWS) * ULP, (predicted, ratio, error)


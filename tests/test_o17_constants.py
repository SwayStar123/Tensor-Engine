"""Independent identities and high-precision references for the scalar constants."""
import math
from dataclasses import replace
from fractions import Fraction as F
from types import SimpleNamespace

import mpmath as mp
import numpy as np
import pytest

from tensor_engine import constants
from tensor_engine.activations import ACTIVATIONS, key
from tensor_engine.calculus import Momentum, Transform, lag_bounds, lag_count
from tensor_engine.errors import DerivationError
from tensor_engine.formats import E4M3, E5M2, BlockScaled
from tensor_engine.lag_series import polynomial_lag_count, polynomial_value
from tensor_engine.precision.range import block_fractions
from tensor_engine.scalar_integrals import gaussian_root, gaussian_root_variance, laplace_root
from tensor_engine.step_constants import GradientLaw, Stat, block_rank_one_step, dense_columns, expected_l1


def checked(actual, reference, tolerance=2e-12):
    reference = float(reference)
    assert actual == pytest.approx(reference, rel=tolerance, abs=tolerance)
    assert actual != pytest.approx(reference + 100 * tolerance * max(1, abs(reference)), rel=tolerance, abs=tolerance)


@pytest.mark.parametrize("name", ["silu", "gelu"])
@pytest.mark.parametrize("scale", [0.0, 0.03, 1.3, 1000.0])
def test_absolute_mean_reads_the_claim_without_quadrature(monkeypatch, name, scale):
    def forbidden(*args, **kwargs):
        raise AssertionError("the claim needs no quadrature")

    monkeypatch.setattr(constants, "gaussian_mean", forbidden)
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

            edges = [-mp.inf, 0, mp.inf]
            if absolute and name in ("silu", "gelu"):
                zero = mp.findroot(derivative, -1) / scale
                edges = [-mp.inf, zero, 0, mp.inf]
            return mp.quad(integrand, edges)

        second = moment(2)
        checked(constants.act_derivative_rms(name, scale), mp.sqrt(second), 2e-12)
        checked(constants.act_derivative_abs(name, scale), moment(1, True), 2e-12)
        checked(constants.act_derivative_kurtosis(name, scale), moment(4) / second ** 2, 2e-12)


@pytest.mark.parametrize("name", ["relu", "abs", "identity", key("leaky_relu", {"negative_slope": 0.2})])
def test_declared_linear_halves_and_autograd_kinks(name):
    activation = ACTIVATIONS[name]
    slopes = activation.linear_halves
    actual = constants._derivative(name)(np.array([-2.0, 0.0, 3.0]))
    np.testing.assert_array_equal(actual, [slopes[0], activation.derivative_at_zero, slopes[1]])
    assert actual[0] != slopes[0] + 0.25
    checked(constants.act_derivative_rms(name, 2.3), math.sqrt(sum(v * v for v in slopes) / 2), 2e-15)
    checked(constants.act_derivative_abs(name, 2.3), sum(abs(v) for v in slopes) / 2, 2e-15)
    checked(constants.act_derivative_kurtosis(name, 2.3), 2 * sum(v ** 4 for v in slopes) / sum(v * v for v in slopes) ** 2)


@pytest.mark.parametrize("scale", [0.0, 1.3, 9.0])
def test_declared_exponential_uses_the_gaussian_moment_generating_function(monkeypatch, scale):
    def forbidden(*args, **kwargs):
        raise AssertionError("exponential Gaussian moments are analytic")

    monkeypatch.setattr(constants, "gaussian_mean", forbidden)
    monkeypatch.setattr(constants, "quad", forbidden)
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


@pytest.mark.parametrize("rho", [-1.0, -0.8, 0.0, 0.37, 0.99, 1.0])
@pytest.mark.parametrize("derivative", [False, True])
def test_mehler_correlation_against_the_gaussian_characteristic_function(rho, derivative):
    with mp.workdps(60):
        variance = mp.mpf("1.69")
        numerator = mp.exp(-variance) * (mp.cosh(variance * rho) if derivative else mp.sinh(variance * rho))
        denominator = (1 + (1 if derivative else -1) * mp.exp(-2 * variance)) / 2
        checked(constants.act_corr_map("sin", 1.3, derivative)(rho), numerator / denominator)


@pytest.mark.parametrize("rho", [-0.999999, -0.3, 0.6, 0.999999])
def test_declared_halfline_kernels_against_arccosine_and_arcsine(rho):
    with mp.workdps(60):
        angle = mp.acos(rho)
        kernel = (mp.sin(angle) + (mp.pi - angle) * rho) / mp.pi
        checked(constants.act_corr("relu", 1000, rho), kernel, 2e-15)
        checked(constants.act_corr_map("abs", 2, True)(rho), 2 * mp.asin(rho) / mp.pi, 2e-15)
        slope = mp.mpf("0.2")
        name = key("leaky_relu", {"negative_slope": float(slope)})
        checked(constants.act_corr(name, 0.1, rho), (2 * slope * rho + (1 - slope) ** 2 * kernel) / (1 + slope ** 2), 2e-15)


def test_mehler_rejects_an_unacceptable_coefficient_error(monkeypatch):
    original = constants.quad_vec
    with monkeypatch.context() as context:
        context.setattr(constants, "quad_vec", lambda *a, **kw: (np.r_[np.zeros(16), 100.0], 1.0))
        with pytest.raises(DerivationError, match="quadrature error"):
            constants._hermite_corr(np.sin, 1, 0.3, (), 1)
    assert constants.quad_vec is original
    checked(constants._hermite_corr(lambda x: x, 1, 0.3, (), 1), 0.3)


def test_laplace_simpson_enclosure_for_a_discrete_energy_law():
    value, error = laplace_root(lambda t: np.logaddexp(math.log(0.3) - t, math.log(0.7) - 4 * t), 3.1, 45.1)
    assert abs(value - 1.7) <= error + 2e-15
    assert error <= 2e-12 * math.sqrt(3.1)
    assert abs(value - 1.8) > error


@pytest.mark.parametrize("covariance,mean", [
    ([[2.0]], None),
    ([[1.0, 1.0], [1.0, 1.0]], None),
    ([[2.0, 0.4], [0.4, 0.5]], [0.3, -0.7]),
])
def test_gaussian_norm_and_variance_against_high_precision_laplace_integral(covariance, mean):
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
        assert error <= 2e-12 * math.sqrt(float(sum(sigma[i, i] for i in range(len(covariance))) + (shift.T * shift)[0]))
        checked(value, reference, 3e-12)
        variance = sum(sigma[i, i] for i in range(len(covariance))) + (shift.T * shift)[0] - reference ** 2
        actual_variance, variance_error = gaussian_root_variance(covariance, mean, error=True)
        assert abs(mp.mpf(actual_variance) - variance) <= variance_error + mp.mpf("2e-14")
        checked(actual_variance, variance, 2e-11)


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


def test_dense_column_and_block_gain_require_the_full_norm_law():
    x, d = Stat(0.4), Stat(0.3)
    covariance = np.diag([0.16, 0.16])
    columns = dense_columns(2, 2, x, covariance=covariance)
    with mp.workdps(50):
        root = mp.mpf("0.4") * mp.sqrt(mp.pi / 2)
        checked(columns[0].root, root, 3e-12)
        law = GradientLaw(2, dense_columns(2, 1, x), -2, d, 1, True, x)
        step = block_rank_one_step(law, True, input_covariance=covariance)
        checked(step.gain, 2 * 2 * d.abs * mp.sqrt(2) * root, 3e-12)
    unknown_column = dense_columns(2, 2, x)[0]
    checked(unknown_column.energy, 2 * x.rms ** 2, 2e-15)
    with pytest.raises(DerivationError, match="joint entry law"):
        unknown_column.root_mean()
    with pytest.raises(DerivationError, match="joint norm law"):
        block_rank_one_step(law, True)
    with pytest.raises(ValueError, match="covariance"):
        dense_columns(2, 2, x, covariance=np.eye(2))
    with pytest.raises(ValueError, match="absolute mean"):
        dense_columns(2, 2, replace(x, abs_mean=0.4), covariance=covariance)
    unknown = replace(law, uses=2)
    with pytest.raises(DerivationError, match="mixing-energy law"):
        expected_l1(unknown)


def test_identical_supplied_moments_do_not_determine_the_norm_mean():
    with mp.workdps(70):
        base = [mp.mpf(1) / 5] * 5
        other = [p + mp.mpf(v) / 240 for p, v in zip(base, [5, -18, 24, -14, 3])]
        for power in (0, 1, 2, 4):
            checked(sum(p * j ** power for j, p in enumerate(base)), sum(p * j ** power for j, p in enumerate(other)), 1e-15)
        norm = lambda ps: sum(p * q * mp.sqrt(i * i + j * j) for i, p in enumerate(ps) for j, q in enumerate(ps))
        assert abs(norm(base) - norm(other)) > mp.mpf("1e-6")


def test_zero_energy_variance_determines_norms_without_a_gaussian_declaration():
    x, d = Stat(2.0, abs_mean=2.0, kurt=1), Stat(3.0, abs_mean=3.0, kurt=1)
    columns = dense_columns(3, 4, x)
    checked(columns[0].root_mean(), 4.0, 2e-15)
    law = GradientLaw(2, dense_columns(3, 1, x), 1, d, 1, True, x)
    with mp.workdps(50):
        checked(block_rank_one_step(law, True).gain, 2 * 3 * mp.sqrt(3) * 2 * mp.sqrt(3), 2e-15)
        checked(block_rank_one_step(law, False).gain, 3 * 2 * mp.sqrt(2) * 3 * mp.sqrt(2), 2e-15)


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


def test_rational_polynomial_lag_sum_against_an_independent_infinite_sum():
    coefficients = (F(0), F(4), F(-4), F(1))
    with mp.workdps(70):
        mu, uses = F(2, 3), F(5, 2)
        actual = polynomial_lag_count(coefficients, F(5, 3), mu, mu, uses)
        m, r = mp.mpf(2) / 3, mp.mpf(5) / 2
        energy = (1 + m) ** 2 + m ** 4 / (1 - m * m)
        q = lambda x: x * (2 - x) ** 2
        reference = (q((1 + m) ** 2 / (r * energy))
                     + mp.nsum(lambda k: q(m ** (2 * k + 2) / (r * energy)), [1, mp.inf])) / q(1 / r)
        assert isinstance(actual, F)
        checked(float(actual), reference, 2e-15)
        floating = polynomial_lag_count(coefficients, 5 / 3, 2 / 3, 2 / 3, 2.5)
        checked(floating, reference, 2e-15)


def test_lag_summability_is_algebraic_even_for_arbitrarily_long_memory():
    mu = 1 - F(1, 10 ** 20)
    checked(float(polynomial_lag_count((F(0), F(1)), 1, 1, mu, F(3))), 1, 2e-15)
    for coefficients in (None, (F(1), F(1))):
        with pytest.raises(DerivationError, match="not summable"):
            polynomial_lag_count(coefficients, 1, 1, F(1, 2), 1)
    with pytest.raises(DerivationError, match="not summable"):
        polynomial_lag_count((F(0), F(1)), 1, 1, F(1), 1)
    assert lag_count(Transform(), 1) is None


def test_lag_bounds_cover_all_partial_counts_with_a_certified_remaining_tail():
    class PolynomialTransform(Transform):
        def lag_polynomial(self):
            return (F(0), F(4), F(-4), F(1)), F(3, 2), F(1, 2), F(1, 2)

        def lag_response(self, t, uses):
            h = np.r_[1.5, 0.5 ** (np.arange(1, t) + 1)]
            s = h / (np.linalg.norm(h) * math.sqrt(uses))
            return s * (2 - s * s)

    transform = PolynomialTransform()
    low, high = lag_bounds(transform, 2.0)
    stationary = lag_count(transform, 2.0)
    for t in (1, 2, 5, 20, 200):
        partial = polynomial_lag_count(*transform.lag_polynomial(), F(2), steps=t)
        assert low <= float(partial) <= high
    assert low <= stationary <= high
    assert high > low
    assert not (high + 1 <= stationary <= high)


@pytest.mark.parametrize("form", list(Momentum))
def test_momentum_rational_geometric_declaration_matches_the_executed_filter(form):
    a, c, mu = form.geometric(F(3, 5))
    assert all(isinstance(value, (int, F)) for value in (a, c, mu))
    actual = form.filter(0.6)(np.arange(8))
    reference = [float(a)] + [float(c * mu ** k) for k in range(1, 8)]
    np.testing.assert_allclose(actual, reference, rtol=2e-15, atol=0)
    assert actual[0] != reference[0] + 0.1


def test_newton_schulz_polynomial_declaration_matches_composition(monkeypatch):
    from tensor_engine import newton_schulz as ns

    with monkeypatch.context() as context:
        context.setattr(ns, "NEWTON_SCHULZ_STEPS", 2)
        ns.newton_schulz_squared_coefficients.cache_clear()
        ns.newton_schulz_squared_lipschitz.cache_clear()
        coefficients = ns.newton_schulz_squared_coefficients()
        with mp.workdps(80):
            s = mp.mpf("0.37")
            value = s
            for _ in range(2):
                a, b, c = [mp.mpf(F(x).numerator) / F(x).denominator for x in ns.NEWTON_SCHULZ]
                value = a * value + b * value ** 3 + c * value ** 5
            checked(float(polynomial_value(coefficients, F(37, 100) ** 2)), value ** 2, 2e-15)
        bound = ns.newton_schulz_squared_lipschitz(F(1))
        for u in (F(0), F(1, 4), F(1)):
            derivative = sum(j * v * u ** (j - 1) for j, v in enumerate(coefficients) if j)
            assert abs(derivative) <= bound
        assert bound > 0
        ns.newton_schulz_squared_coefficients.cache_clear()
        ns.newton_schulz_squared_lipschitz.cache_clear()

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
from tensor_engine.errors import DerivationError
from tensor_engine.formats import E4M3, E5M2, BlockScaled
from tensor_engine.gaussian_forms import Exponential, Piecewise, certified_corr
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

            grid = [mp.mpf(k) / 8 for k in range(-160, 161)]
            zeros = [mp.findroot(lambda z: derivative(scale * z), (a, b), solver="anderson")
                     for a, b in zip(grid, grid[1:]) if derivative(scale * a) * derivative(scale * b) < 0]
            return mp.quad(integrand, [-mp.inf, *sorted(set(zeros) | {0}), mp.inf])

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
    checked(constants.act_derivative_kurtosis(name, 2.3),
            2 * sum(v ** 4 for v in slopes) / sum(v * v for v in slopes) ** 2)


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


# ----- declared closed forms (`gaussian_forms`) -----------------------------------------------------------------------

FORMED = [name for name in ACTIVATIONS if ACTIVATIONS[name].gaussian_form is not None] + \
    [key("leaky_relu", {"negative_slope": 0.2})]
CERTIFIED = ["relu6", "hardswish", "hardsigmoid", "gelu"]


def _form_values(form, x):
    return np.exp(form.rate * x) if isinstance(form, Exponential) else form(x)


@pytest.mark.parametrize("name", FORMED)
def test_declared_forms_are_the_executed_functions_and_derivatives(name):
    """Each `gaussian_form` against the executor on a grid that straddles its edges, and its derivative against the
    executor's autograd away from the kinks (up to one positive factor); a perturbed declaration fails."""
    form = ACTIVATIONS[name].gaussian_form
    edges = [float(e) for e in getattr(form, "edges", ())]
    x = np.concatenate([np.linspace(-9, 9, 1801), *[[e - 1e-7, e + 1e-7] for e in edges]])
    executed = constants._numpy(name)(x)
    np.testing.assert_allclose(_form_values(form, x), executed, rtol=4e-15, atol=4e-15)
    smooth = x[np.all([np.abs(x - e) > 1e-6 for e in edges], axis=0)] if edges else x
    derivative = (form.rate * np.exp(form.rate * smooth) if isinstance(form, Exponential)
                  else form.derivative()(smooth))
    executed_derivative = constants._derivative(name)(smooth)
    # torch's hardsigmoid backward multiplies by float32 1/6: one positive factor, which no correlation sees
    factor = float(np.max(np.abs(executed_derivative))) / float(np.max(np.abs(derivative)))
    assert abs(factor - 1) < 1e-7
    np.testing.assert_allclose(factor * derivative, executed_derivative, rtol=4e-15, atol=4e-15)
    if isinstance(form, Piecewise):
        wrong = Piecewise(form.edges, form.pieces[:-1] + ((*form.pieces[-1], F(1, 1000)),))
        assert not np.allclose(wrong(x), executed, rtol=4e-15, atol=4e-15)


def _nested(f, r, rho, kinks):
    """E f(rX) f(rY) / E f(rX)^2 by nested adaptive quadrature split at the kinks (an independent algorithm)."""
    from scipy.integrate import quad
    density = lambda z: math.exp(-z * z / 2) / math.sqrt(2 * math.pi)  # noqa: E731
    split = sorted({k / r for k in kinks if abs(k / r) < 12} | {0.0})
    second = quad(lambda z: f(r * z) ** 2 * density(z), -12, 12, points=split, epsabs=1e-15, epsrel=1e-14,
                  limit=400)[0]
    if rho == -1:
        return quad(lambda z: f(r * z) * f(-r * z) * density(z), -12, 12, points=split, epsabs=1e-15, epsrel=1e-14,
                    limit=400)[0] / second
    c = math.sqrt(1 - rho * rho)

    def inner(z):
        points = [p for p in sorted({(k / r - rho * z) / c for k in kinks} | {-rho * z / c}) if -12 < p < 12]
        return quad(lambda w: f(r * (rho * z + c * w)) * density(w), -12, 12, points=points, epsabs=1e-15,
                    epsrel=1e-14, limit=400)[0]
    return quad(lambda z: f(r * z) * inner(z) * density(z), -12, 12, points=split, epsabs=1e-15, epsrel=1e-14,
                limit=400)[0] / second


@pytest.mark.filterwarnings("ignore::scipy.integrate.IntegrationWarning")
@pytest.mark.parametrize("name", CERTIFIED)
@pytest.mark.parametrize("derivative", [False, True])
@pytest.mark.parametrize("r,rho", [(0.5, -0.7), (1.3, 0.37), (4.0, 0.9), (1.3, -1.0), (1.3, 0.0)])
def test_certified_correlations_against_nested_quadrature(name, derivative, r, rho):
    form = ACTIVATIONS[name].gaussian_form
    form = form.derivative() if derivative else form
    value = certified_corr(form, r, rho)
    assert value is not None
    kinks = [float(e) for e in getattr(form, "edges", ())]
    checked(value, _nested(lambda x: float(form(np.array(x))), r, rho, kinks), 3e-14)
    assert constants.act_corr_map(name, r, derivative)(rho) == value


def test_certified_enclosures_hold_the_exact_kernel_and_its_energies():
    """relu as a piecewise form (not its declared arc-cosine shortcut): the enclosure holds the exact kernel; Parseval
    keeps the partial energies below E f^2 = r^2 / 2."""
    from tensor_engine.gaussian_forms import hermite_energies
    relu = Piecewise((F(0),), ((), (0, 1), ))
    for rho in (-0.6, 0.2, 0.8):
        with mp.workdps(40):
            angle = mp.acos(rho)
            checked(certified_corr(relu, 2.0, rho), (mp.sin(angle) + (mp.pi - angle) * rho) / mp.pi, 2e-14)
    energies = hermite_energies(relu, 2.0, 64)
    assert float(sum(energies).mid()) < 2.0
    checked(float(energies[0].mid()), 4.0 / (2 * math.pi), 1e-15)        # (E relu(2Z))^2 = 4 / (2 pi)


def test_unclosed_and_undeclared_kernels_are_labelled_estimates():
    """A step function's Mehler series does not close within the budget at rho = 0.999: the map falls back to quadrature
    and says so; a declared smooth form never does; an undeclared one always does."""
    assert certified_corr(ACTIVATIONS["relu6"].gaussian_form.derivative(), 1.3, 0.999) is None
    unclosed = constants.act_corr_map("relu6", 1.3, derivative=True)
    unclosed(0.5)
    assert not unclosed.estimated
    unclosed(0.999)
    assert unclosed.estimated
    for name, estimated in (("gelu", False), ("tanh", True)):
        mapped = constants.act_corr_map(name, 1.3)
        mapped(np.array([0.2, 0.9]))
        assert mapped.estimated is estimated


@pytest.mark.parametrize("act,stated", [("gelu", False), ("tanh", True)])
def test_the_step_rules_state_kernel_estimates(act, stated):
    from tensor_engine import ADAM, derive_for, parameterize
    from tensor_engine.model_zoo.models import mlp
    from tensor_engine.step_constants import step_constants
    from tensor_engine.torch_model import GraphModel, Shape
    from tensor_engine.torch_optim import DEFAULT_BETAS
    graph = mlp(depth=2, act=act, biases=False)
    derivation = derive_for(graph, ADAM, init_independent_of=("depth",))
    model = GraphModel(graph, derivation, parameterize(derivation, ADAM),
                       Shape({"in": 8, "hidden": 16, "out": 4}, {"width": 1.0}, {}))
    result = step_constants(model, ADAM, batch=2, seq_len=3, betas=DEFAULT_BETAS)
    assert (constants.KERNEL_ESTIMATE in result.stated) is stated

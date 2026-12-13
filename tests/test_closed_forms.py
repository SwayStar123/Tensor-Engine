"""Closed-form Gaussian constants (`tensor_engine.closed_forms`) against the executed ops and independent quadrature.

Bands: the closed forms are float64 arithmetic of O(10) operations on Phi, phi, Owen's T and arcsin (each correctly
rounded to a few ulps), so they sit within ~1e-14 of the truth wherever the result is O(1) and |rho| is not within
~1e-6 of 1 (there the Owen-T differences cancel, ~1e-16 / sqrt(1 - |rho|), until `closed_forms.NEAR_ONE`); the bands
below are the references' own accuracy (mpmath at 30 digits: 1e-13 relative; nested QUADPACK at 1e-12 requested, 1e-11
attained on the kinked pieces)."""
import math

import mpmath as mp
import numpy as np
import pytest
import torch
from scipy.integrate import quad

from fractions import Fraction

from tensor_engine import closed_forms, constants, core
from tensor_engine.activations import ACTIVATIONS, resolve
from tensor_engine.errors import DerivationError

pytestmark = pytest.mark.usefixtures("one_thread")

CLOSED = sorted(fn for fn, a in ACTIVATIONS.items() if a.gaussian is not None)
PIECEWISE = sorted(fn for fn in CLOSED if isinstance(ACTIVATIONS[fn].gaussian, closed_forms.Piecewise))
DERIVED = sorted(fn for fn, a in ACTIVATIONS.items() if a.derivative is not None)
VARIANCES = (0.09, 1.0, 6.25)
_MP = {"relu": lambda x: max(x, 0), "relu6": lambda x: min(max(x, 0), 6), "abs": abs, "identity": lambda x: x,
       "hardsigmoid": lambda x: min(max(x / 6 + mp.mpf(1) / 2, 0), 1),
       "hardswish": lambda x: x * min(max(x / 6 + mp.mpf(1) / 2, 0), 1),
       "leaky_relu": lambda x: x if x > 0 else x / 100, "exp": mp.exp, "sin": mp.sin,
       "gelu": lambda x: x * mp.ncdf(x)}
_MP_DERIVATIVE = {"exp": mp.exp, "sin": mp.cos, "gelu": lambda x: mp.ncdf(x) + x * mp.npdf(x)}


def _grid(fn):
    x = np.concatenate([np.linspace(-9.0, 9.0, 3601) + 1e-3, [-30.0, -21.0, 21.0, 30.0]])  # past softplus's threshold
    return np.abs(x) + 0.1 if ACTIVATIONS[fn].floored else x


@pytest.mark.parametrize("fn", PIECEWISE)
def test_pieces_are_the_executed_function(fn):
    """The declared pieces equal the executed torch function (float64) on a grid through every breakpoint."""
    x = np.concatenate([_grid(fn), np.array(ACTIVATIONS[fn].breakpoints)])
    executed = resolve(ACTIVATIONS[fn].torch)(torch.tensor(x, dtype=torch.float64)).numpy()
    np.testing.assert_allclose(ACTIVATIONS[fn].gaussian(x), executed, rtol=4e-16, atol=1e-15)


@pytest.mark.parametrize("fn", DERIVED)
def test_derivative_is_the_executed_autograd(fn):
    """`Activation.derivative` equals torch autograd of the executed function (float64) off the breakpoints: the
    analytic derivative that replaced central differences (truncation error ~1e-10 there)."""
    x = torch.tensor(_grid(fn), dtype=torch.float64, requires_grad=True)
    (expected,) = torch.autograd.grad(resolve(ACTIVATIONS[fn].torch)(x).sum(), x)
    # ATen's hardsigmoid backward multiplies by 1/6 rounded to float32, 1/6 (1 + 2.98e-8), whatever the dtype; atol:
    # numpy's and ATen's tanh differ by an ulp, which gelu_tanh' multiplies by |x k 3 kappa x^2| / 2 <= 40 on |x| <= 9
    executed = float(np.float32(1 / 6)) * 6 if fn == "hardsigmoid" else 1.0
    np.testing.assert_allclose(executed * ACTIVATIONS[fn].derivative(x.detach().numpy()), expected.numpy(), rtol=1e-13,
                               atol=40 * np.finfo(float).eps)


def _bisect(sign, a, b):
    """The point in [a, b] where ``sign`` changes (a root or a jump), to 1e-25."""
    left = sign(a)
    while b - a > mp.mpf(10) ** -25:
        a, b = (mp.mpf(a + b) / 2, b) if sign((a + b) / 2) == left else (a, mp.mpf(a + b) / 2)
    return a


def _mp_mean(f, v, breaks):
    """E f(sqrt(v) Z) at 30 digits, split at ``breaks`` and where f changes sign on a 0.01 grid (the kinks of |f|)."""
    with mp.workdps(30):
        r = mp.sqrt(v)
        grid = [mp.mpf(k) / 100 for k in range(-1200, 1201)]
        signs = [mp.sign(f(r * z)) for z in grid]
        roots = [_bisect(lambda z: mp.sign(f(r * z)), a, b) for a, b, sa, sb in zip(grid, grid[1:], signs, signs[1:])
                 if sa != sb]
        points = sorted({-mp.inf, mp.inf, *(mp.mpf(b) / r for b in breaks), *roots,
                         *(mp.mpf(k) for k in range(-12, 13, 3))})
        return float(mp.quad(lambda z: f(r * z) * mp.npdf(z), points))


@pytest.mark.parametrize(("fn", "v"), [
    *((fn, v) for v in VARIANCES for fn in CLOSED),
    ("hardsigmoid", 1254946.461459083 ** 2),  # M4 on a tiny central interval used to change sign
])
def test_closed_moments_match_high_precision_quadrature(fn, v):
    """E f^p (p = 1, 2, 4), E|f| and the same of f' (where the form states them) against mpmath at 30 digits."""
    forms = ACTIVATIONS[fn].gaussian
    breaks = ACTIVATIONS[fn].breakpoints
    if fn in PIECEWISE:
        derivative = ACTIVATIONS[fn].derivative
        mp_derivative = lambda x: mp.mpf(float(derivative(np.array(float(x)))))  # noqa: E731
    else:
        mp_derivative = _MP_DERIVATIVE[fn]
    function = _MP["leaky_relu"] if fn == "leaky_relu" else _MP[fn]
    for form, f in ((forms, function), (forms.derivative(), mp_derivative)):
        for p in (1, 2, 4):
            if (value := form.moment(p, v)) is not None:
                assert value == pytest.approx(_mp_mean(lambda x: f(x) ** p, v, breaks), rel=1e-13, abs=1e-15), p
        if (value := form.abs_mean(math.sqrt(v))) is not None:
            assert value == pytest.approx(_mp_mean(lambda x: abs(f(x)), v, breaks), rel=1e-13, abs=1e-15)


@pytest.mark.parametrize("r", [1e-200, 1.6e-162, 1e155])
def test_absolute_means_keep_rms_when_variance_loses_precision(r):
    """E|Z| and the half-normal first moment, also for x times a gate satisfying g(x) + g(-x) = 1."""
    for fn, factor in (("identity", 2), ("abs", 2), ("relu", 1), ("hardswish", 1)):
        assert constants.act_abs(fn, r) / r == pytest.approx(factor / math.sqrt(2 * math.pi), rel=1e-14)
    assert constants.act_derivative_abs("relu", r) == 0.5


def _nested(f, g, v, rho, kinks):
    """E f(x) g(y), x, y ~ N(0, v) of correlation rho, by nested QUADPACK split at g's kink lines."""
    r, c = math.sqrt(v), math.sqrt(1 - rho * rho)
    density = lambda z: math.exp(-z * z / 2) / math.sqrt(2 * math.pi)  # noqa: E731

    def inner(z):
        edges = sorted({-12.0, 12.0, *((k / r - rho * z) / c for k in kinks if abs((k / r - rho * z) / c) < 12)})
        return sum(quad(lambda w: g(r * (rho * z + c * w)) * density(w), a, b, epsabs=1e-14, epsrel=1e-13)[0]
                   for a, b in zip(edges, edges[1:]))

    edges = sorted({-12.0, 12.0, *(k / r for k in kinks if abs(k / r) < 12)})
    return sum(quad(lambda z: f(r * z) * inner(z) * density(z), a, b, epsabs=1e-13, epsrel=1e-12, limit=200)[0]
               for a, b in zip(edges, edges[1:]))


@pytest.mark.parametrize("fn", CLOSED)
@pytest.mark.parametrize("derivative", [False, True])
def test_closed_kernels_match_nested_quadrature(fn, derivative):
    """E f(x) f(y) (and of f') against nested adaptive QUADPACK at the kink lines, normalised by E f^2."""
    activation = ACTIVATIONS[fn]
    form = activation.gaussian.derivative() if derivative else activation.gaussian
    f = activation.derivative if derivative else activation.numpy
    scalar = lambda x: float(f(np.array(x)))  # noqa: E731
    for v in (0.3, 2.0):
        norm = form.moment(2, v)
        for rho in (-0.8, 0.4, 0.95):
            reference = _nested(scalar, scalar, v, rho, activation.breakpoints)
            assert form.kernel(v, rho) / norm == pytest.approx(reference / norm, abs=1e-11), (v, rho)


@pytest.mark.parametrize("fn", PIECEWISE)
@pytest.mark.parametrize("r", [0.3, 1.0, 4.0])
def test_kink_aligned_quadrature_matches_closed_kernels(fn, r):
    """The quadrature that serves activations without a closed form (`constants.scalar_moments`), its panels aligned
    with the moving kink line, agrees with the closed kernels up to |rho| = 0.99999 (it was ~1e-3 off for relu' with
    panels straddling the line)."""
    activation = ACTIVATIONS[fn]
    for derivative in (False, True):
        g = activation.derivative if derivative else activation.numpy
        for rho in (-0.99999, -0.9, 0.3, 0.95, 0.99999):
            exact = float(constants.act_corr_map(fn, r, derivative)(rho))
            assert constants.scalar_moments(fn, g, r, rho, activation.breakpoints)[1] == pytest.approx(
                exact, abs=2e-13), (derivative, rho)


@pytest.mark.parametrize("fn", [fn for fn in PIECEWISE if ACTIVATIONS[fn].gaussian.continuous])
def test_continuous_kernels_near_one_follow_prices_first_order(fn):
    """Near |rho| = 1: the closed kernel at 1 - |rho| = 1e-7 agrees with Price's first order K(s) + (rho - s) v K'(s)
    up to its remainder, at most 2 v (1 - |rho|)^(3/2) (K'' = v^2 E phi'' phi'' has the 1 / sqrt(1 - rho^2) of each
    kink: sum of jump(phi')^2 v / (2 pi), at most 4 v / (2 pi) here), and the switch to that first order at
    `closed_forms.NEAR_ONE` is continuous (slope v K'(s) across it, to 1e-13)."""
    pieces, v = ACTIVATIONS[fn].gaussian, 1.69
    for side in (1.0, -1.0):
        slope = v * pieces.derivative().kernel(v, side)
        rho = side * (1 - 1e-7)
        assert pieces.kernel(v, rho) == pytest.approx(pieces.kernel(v, side) + (rho - side) * slope,
                                                      abs=2 * v * 1e-7 ** 1.5)
        inside, outside = (side * (1 - closed_forms.NEAR_ONE * f) for f in (0.999, 1.001))
        assert pieces.kernel(v, inside) - pieces.kernel(v, outside) == pytest.approx(
            (inside - outside) * slope, abs=1e-13)


@pytest.mark.parametrize("rho", [-0.99, -0.5, 0.0, 0.3, 0.99])
def test_relu_and_abs_derivative_kernels_are_the_arcsine_laws(rho):
    """relu' and abs' = sign: E 1[x>0] 1[y>0] / E 1[x>0] = 1/2 + arcsin(rho) / pi,
    E sgn x sgn y = (2 / pi) arcsin rho."""
    assert constants.act_corr_map("relu", 1.7, True)(rho) == pytest.approx(0.5 + math.asin(rho) / math.pi, abs=1e-15)
    assert constants.act_corr_map("abs", 1.7, True)(rho) == pytest.approx(2 * math.asin(rho) / math.pi, abs=1e-15)


def test_bivariate_cdf_matches_the_orthant_and_quadrature():
    for h, k, rho in ((0.3, -1.2, 0.6), (0.0, -1.2, 0.6), (-0.7, 0.0, -0.6), (0.0, 0.0, 0.25), (2.0, 1.5, -0.95)):
        c = math.sqrt(1 - rho * rho)
        reference = quad(lambda x: math.exp(-x * x / 2) / math.sqrt(2 * math.pi)
                         * 0.5 * math.erfc(-(k - rho * x) / (c * math.sqrt(2))), -40, h, epsabs=1e-15, epsrel=1e-14)[0]
        assert closed_forms.bivariate_cdf(h, k, rho) == pytest.approx(reference, abs=2e-15)


def test_exp_kurtosis_is_exact_where_the_truncated_quadrature_was_half():
    """E e^(4x) / (E e^(2x))^2 = e^(4v): at v = 6.25 the quadrature over |z| <= 10 returned half of it."""
    assert constants.act_kurtosis("exp", 2.5) == pytest.approx(math.exp(25.0), rel=1e-14)


def test_the_constants_come_from_the_core(monkeypatch):
    """act_abs of silu is the midpoint of the core's certified enclosure, which holds E|silu(z)| = E|z| / 2 (the
    symmetry `act_abs_mean` proves); act_rms of a leaky relu member is its decided second moment (1 + s^2) / 2. Without
    the core the closed forms still answer, but the enclosure is refused."""
    from tensor_engine.gauss_quad import _abs_bound, act_abs_bound
    exact = 1.3 * math.sqrt(2 / math.pi) / 2
    low, high = act_abs_bound("silu", 1.3)
    assert low <= Fraction(exact) <= high
    assert constants.act_abs("silu", 1.3) == float((low + high) / 2)
    member = "leaky_relu@0.2"
    assert constants.act_rms(member, 2.0) == pytest.approx(2.0 * math.sqrt((1 + 0.04) / 2), rel=1e-15)
    monkeypatch.setattr(core, "_LIB", None)
    assert constants.exact_second_moment(member) is None
    assert constants.act_rms(member, 2.0) == pytest.approx(2.0 * math.sqrt((1 + 0.04) / 2), rel=1e-12)
    _abs_bound.cache_clear()        # the enclosure above is cached for the process
    with pytest.raises(DerivationError, match="no certified Gaussian expectation"):
        constants.act_abs("silu", 1.3)

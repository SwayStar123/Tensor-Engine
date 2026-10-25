import math

import pytest
from scipy.integrate import IntegrationWarning, quad

from experiments import activation_readout_bracket as readout


def _direct_gelu_bracket(c: float) -> float:
    """Integrate the defining product measure, without conditioning out either Gaussian."""
    normalizer = 2 * math.pi

    def derivative(x: float) -> float:
        cdf = (1 + math.erf(x / math.sqrt(2))) / 2
        return cdf + x * math.exp(-x * x / 2) / math.sqrt(2 * math.pi)

    def outer(s: float) -> float:
        slope = derivative(s)
        return quad(
            lambda u: slope * derivative(s - c * slope * u)
            * math.exp(-(s * s + u * u) / 2) / normalizer,
            -9,
            9,
            epsabs=2e-10,
            epsrel=2e-10,
            limit=300,
        )[0]

    return quad(outer, -9, 9, points=(-0.75, 0), epsabs=2e-9, epsrel=2e-9, limit=300)[0]


@pytest.mark.parametrize("c", (0.1, 1, 3))
def test_gelu_bracket_matches_independent_direct_product_integration(c):
    numerical = readout.bracket(c, "gelu", 1e-10)
    direct = _direct_gelu_bracket(c)
    assert numerical.value == pytest.approx(direct, abs=2e-9)
    assert numerical.error < 5e-10


@pytest.mark.parametrize("tolerance", (1e-9, 1e-12))
@pytest.mark.parametrize(
    ("c", "expected"),
    # Independent 80-decimal mpmath tanh-sinh quadrature of the defining two-Gaussian integral,
    # split at zero and the root of SiLU', then rounded to 13 significant digits.
    ((1e4, 0.2500140581912), (1e6, 0.2500001405818)),
)
def test_large_silu_scale_matches_independent_reference(c, expected, tolerance):
    estimate = readout.bracket(c, "silu", tolerance)
    assert estimate.value == pytest.approx(expected, abs=5 * tolerance)
    assert estimate.error < 5 * tolerance


def test_quadrature_warnings_are_errors(monkeypatch):
    def warns(*args, **kwargs):
        import warnings
        warnings.warn("unresolved", IntegrationWarning)
        return 0.0, 1.0

    monkeypatch.setattr(readout, "quad", warns)
    with pytest.raises(IntegrationWarning, match="unresolved"):
        readout._quad_checked(lambda x: x, 0, 1)


def test_silu_propagated_error_includes_outer_quadrature_uncertainty(monkeypatch):
    tolerance = 1e-7
    baseline = readout.bracket(10, "silu", tolerance)
    original = readout._quad_checked
    marker = 0.01

    def marked(function, left, right, **kwargs):
        value, error = original(function, left, right, **kwargs)
        if kwargs.get("epsrel") == tolerance / 4:
            error += marker
        return value, error

    monkeypatch.setattr(readout, "_quad_checked", marked)
    estimate = readout.bracket(10, "silu", tolerance)
    assert estimate.error - baseline.error == pytest.approx(3 * marker)


def _direct_stein(activation: str, c: float) -> float:
    """Direct activation-difference integral, independent of ``bracket``'s derivative convolution."""
    normalizer = math.sqrt(2 * math.pi)
    derivative = readout.DERIVATIVES[activation]
    function = ((lambda x: x * readout.expit(x)) if activation == "silu"
                else (lambda x: x * (1 + math.erf(x / math.sqrt(2))) / 2))

    def outer(s: float) -> float:
        slope = derivative(s)
        split = s / (c * slope) if slope else 0.0
        points = [split] if -10 < split < 10 else None
        inner = quad(
            lambda u: -u * (function(s - c * slope * u) - function(s))
            * math.exp(-u * u / 2) / normalizer,
            -10, 10, points=points, epsabs=2e-10, epsrel=2e-10, limit=300,
        )[0]
        return inner * math.exp(-s * s / 2) / normalizer

    points = (*readout._zeros(derivative), 0.0)
    return quad(outer, -9, 9, points=points, epsabs=2e-9, epsrel=2e-9, limit=300)[0]


@pytest.mark.parametrize("activation", ("silu", "gelu"))
@pytest.mark.parametrize(("c", "error_budget"), ((10, 2e-9), (1e3, 5e-6)))
def test_large_scale_stein_identity(activation, c, error_budget):
    direct = _direct_stein(activation, c)
    derivative_side = c * readout.bracket(c, activation, 1e-10).value
    assert abs(direct - derivative_side) <= error_budget

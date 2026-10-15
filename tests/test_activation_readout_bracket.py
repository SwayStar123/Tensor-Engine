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


@pytest.mark.parametrize("step", (1e-4, 0.1, 1, 10, 1e3))
def test_adam_gelu_integral_is_numerically_positive(step):
    estimate = readout.adam_gelu_bracket(step, 1e-10)
    assert estimate.value - estimate.error > 0


def test_adam_gelu_zero_step_is_zero():
    assert readout.adam_gelu_bracket(0, 1e-10).value == 0


def test_adam_gelu_error_includes_truncated_gaussian_tails(monkeypatch):
    monkeypatch.setattr(readout, "_quad_checked", lambda *args, **kwargs: (0.5, 0.0))
    step = 1e12
    expected = (5 / 2) * step / math.sqrt(2 * math.pi) * math.erfc(10 / math.sqrt(2))
    assert readout.adam_gelu_bracket(step, 1e-10).error == pytest.approx(expected)


@pytest.mark.parametrize("step", (0.1, 1, 10))
def test_adam_gelu_reported_tail_budget_bounds_direct_tail_integration(step, monkeypatch):
    normalizer = math.sqrt(2 * math.pi)

    def density(x: float) -> float:
        return math.exp(-x * x / 2) / normalizer

    half_abs_moment = 1 / normalizer

    def gelu(x: float) -> float:
        return x * (1 + math.erf(x / math.sqrt(2))) / 2

    def derivative(x: float) -> float:
        return (1 + math.erf(x / math.sqrt(2))) / 2 + x * math.exp(-x * x / 2) / math.sqrt(2 * math.pi)

    def tail_at_s(s: float) -> float:
        direction = 1 if derivative(s) >= 0 else -1
        negative = abs(gelu(s + step * direction) - gelu(s))
        positive = abs(gelu(s - step * direction) - gelu(s))
        return density(s) * half_abs_moment * (negative + positive)

    direct_tail = sum(
        quad(tail_at_s, left, right, epsabs=1e-30, epsrel=1e-8, limit=300)[0]
        for left, right in ((-math.inf, -10), (10, math.inf))
    )
    monkeypatch.setattr(readout, "_quad_checked", lambda *args, **kwargs: (0.0, 0.0))
    reported = readout.adam_gelu_bracket(step, 1e-10).error
    assert direct_tail <= reported
    assert reported <= 3 * direct_tail

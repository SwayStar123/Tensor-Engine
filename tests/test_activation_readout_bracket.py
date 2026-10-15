import math

import pytest
from scipy.integrate import IntegrationWarning, quad
from scipy.special import ndtr

from experiments import activation_readout_bracket as readout


def _analytic_gelu_bracket(c: float) -> float:
    normalizer = math.sqrt(2 * math.pi)

    def integrand(s: float) -> float:
        slope = readout.gelu_derivative(s)
        q = math.sqrt(1 + (c * slope) ** 2)
        density = math.exp(-0.5 * (s / q) ** 2) / normalizer
        conditional = ndtr(s / q) + s * density / q ** 3
        return slope * conditional * math.exp(-0.5 * s * s) / normalizer

    zero = readout._zeros(readout.gelu_derivative)[0]
    return sum(
        quad(integrand, left, right, epsabs=1e-13, epsrel=1e-13, limit=500)[0]
        for left, right in ((-10, zero), (zero, 0), (0, 10))
    )


@pytest.mark.parametrize("tolerance", (1e-9, 1e-12))
@pytest.mark.parametrize("c", (1e4, 1e6))
def test_gelu_large_shift_matches_independent_analytic_expectation(c, tolerance):
    numerical = readout.bracket(c, "gelu", tolerance)
    analytic = _analytic_gelu_bracket(c)
    assert numerical.value == pytest.approx(analytic, abs=5 * tolerance)
    assert numerical.error < 5 * tolerance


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


@pytest.mark.parametrize("step", (1e-4, 0.1, 1, 10, 1e3))
def test_adam_gelu_integral_is_numerically_positive(step):
    estimate = readout.adam_gelu_bracket(step, 1e-10)
    assert estimate.value - estimate.error > 0


def test_adam_gelu_zero_step_is_zero():
    assert readout.adam_gelu_bracket(0, 1e-10).value == 0

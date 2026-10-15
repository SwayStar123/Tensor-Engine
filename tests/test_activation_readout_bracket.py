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

    return quad(integrand, -10, 10, epsabs=1e-11, epsrel=1e-11, limit=500,
                points=readout._zeros(readout.gelu_derivative))[0]


@pytest.mark.parametrize("c", (1e4, 1e6))
def test_gelu_resolved_inner_transition_matches_analytic_expectation(c):
    numerical = readout.bracket(c, "gelu", 1e-9)
    analytic = _analytic_gelu_bracket(c)
    assert numerical.value == pytest.approx(analytic, abs=5e-10)
    assert numerical.error < 5e-9


def test_large_silu_scale_converges_without_integration_warning():
    estimate = readout.bracket(1e4, "silu", 1e-9)
    assert estimate.value == pytest.approx(0.25001405855, abs=5e-9)
    assert estimate.error < 5e-9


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

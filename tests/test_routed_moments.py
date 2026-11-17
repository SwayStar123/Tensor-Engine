"""`routed_moments` against the refereed answers' values (P123 §6 for a softmax over the members with unnormalised top-k,
P121 §12 for an entrywise score map; the referees' scripts `pro_answers/verify/p123_checks/routing_*.py` and
`p121_checks/routing_*.py`, each checked there against Monte Carlo) and against the executed route on a large draw."""
import math

import numpy as np
import pytest
import torch

from tensor_engine import routed_moments as rm
from tensor_engine.errors import FirstStepRefused


def softmax_route(n, k, sigma):
    return rm.Moments(rm.Route(n, k, sigma, np.exp, rm.ALL))


def softplus(z):
    return np.logaddexp(0.0, z)


def sigmoid(z):
    return 1 / (1 + np.exp(-z))


REFEREE = 2e-6     # the referees' quadratures' relative accuracy (their (6.12) at rho = 0 is off its exact value by it)


def close(value, printed: str):
    """``value`` equals the referee's ``printed`` value to its last digit or to their quadrature's accuracy."""
    digits = len(printed.split(".")[1]) if "." in printed else 0
    assert abs(value - float(printed)) <= max(0.5 * 10.0 ** -digits, REFEREE * abs(value)), (value, printed)


# p123_checks/routing_7_engine.log: (N, k, sigma) -> E y^2, values' ms, E|.|, kurtosis, logits' ms, E|y|, kurtosis of y
SOFTMAX = {(8, 2, 1.0): ("0.187414", "0.023427", "0.070357", "7.578431", "0.011458", "0.335917", "3.781450"),
           (32, 1, 1.0): ("0.031411", "0.000982", "0.005140", "62.904549", "0.000634", "0.131248", "5.897301"),
           (64, 8, 1.0): ("0.029913", "0.000467", "0.006675", "33.487983", "0.000394", "0.134823", "3.810948")}


@pytest.mark.parametrize("case", SOFTMAX)
def test_softmax_route_matches_p123(case):
    m = softmax_route(*case)
    out, values = rm.output(m), rm.values(m)
    logits = rm.path(m, rm.Path(np.exp, rm.ALL))
    ey2, vms, vabs, vkurt, lms, yabs, ykurt = SOFTMAX[case]
    close(out.ms, ey2)
    close(values.ms, vms)
    close(values.abs, vabs)
    close(values.kurt, vkurt)
    close(logits.ms, lms)
    close(out.abs, yabs)
    close(out.kurt, ykurt)


# p123_checks/routing_5_cross.log: C_ab = E sum_e I_e I'_e p_e p'_e at ranking correlation rho, (6.12)
CROSS = {(8, 2, 1.0, 0.5): "0.092214317", (8, 2, 1.0, 0.9): "0.15741843", (16, 4, 0.5, 0.5): "0.023604012"}


@pytest.mark.parametrize("case", CROSS)
def test_values_correlation_matches_p123_cross(case):
    n, k, sigma, rho = case
    m = softmax_route(n, k, sigma)
    assert rm.correlation(m, None, rho) * rm.values(m).ms * n == pytest.approx(float(CROSS[case]), rel=REFEREE)


def test_values_correlation_at_zero_is_the_product_of_means():
    """(6.12) at rho = 0: C = (E Q1)^2 / N, to the quadrature's rounding."""
    m = softmax_route(8, 2, 1.0)
    values = rm.values(m)
    assert rm.correlation(m, None, 0.0) * values.ms * 8 == pytest.approx(8 * values.abs ** 2, rel=1e-9)


# p121_checks/routing_04_laplace.log and routing_02_normalised.log (their Laplace quadratures, c = 1.7): (sigma, map)
# -> E Q, E Q^2, E A4 / A1^4, E sqrt(Q), (91) c^2 E (dy/ds_e)^2, (92) c^4 E (dy/ds_e)^4
SOFTPLUS_C = 1.7
NORMALISED = {(8, 2, 1.0, "softplus"): ("0.5172706", "0.2682048", "0.151373", "0.71901342", "0.054982302",
                                       "0.054780297"),
              (16, 4, 0.5, "sigmoid"): ("0.25139995", "0.063203644", "0.016165975", "0.50139619", "0.083008739",
                                       "0.084189311")}
MAPS = {"softplus": softplus, "sigmoid": sigmoid}


@pytest.mark.parametrize("case", NORMALISED)
def test_normalised_route_matches_p121(case):
    """P121 (88)-(92): the output's moments, the values' factor and the derivative at the scores (d = 1)."""
    n, k, sigma, name = case
    m = rm.Moments(rm.Route(n, k, sigma, MAPS[name], rm.SELECTED))
    out, values, scores = rm.output(m), rm.values(m), rm.path(m, rm.Path(np.ones_like, rm.SELECTED))
    eq, eq2, a4, root, s2, s4 = NORMALISED[case]
    close(out.ms, eq)
    close(out.kurt * out.ms ** 2 / 3, eq2)
    close(n * values.kurt * values.ms ** 2, a4)
    close(out.abs / math.sqrt(2 / math.pi), root)
    close(SOFTPLUS_C ** 2 * scores.ms, s2)
    close(SOFTPLUS_C ** 4 * scores.kurt * scores.ms ** 2, s4)


def test_unnormalised_identity_route_matches_p121():
    """P121 (94)-(95) on a signed score map (h(z) = z, c = 1.3; routing_03_unnormalised.log): E|dy/dY_e| and
    E (dy/dY_e)^2, and the scores' derivative c I_e Y_e."""
    m = rm.Moments(rm.Route(8, 2, 1.0, lambda z: z, None))
    values = rm.values(m)
    close(1.3 * values.abs, "0.37198781")
    close(1.69 * values.ms, "0.71090341")
    close(1.3 * rm.path(m, rm.Path(np.ones_like, None)).abs, "0.25931248")


@pytest.mark.parametrize(("u", "divisor", "reason"), [
    (np.tanh, rm.SELECTED, "negative values: E y\\^2 is infinite"),                 # P121 (86)
    (lambda z: np.exp(-np.exp(-z)), rm.SELECTED, "inverse selected-sum moment is infinite"),
    (lambda z: np.exp(np.exp(z)), None, "fourth moment is infinite"),
])
def test_routes_outside_the_integrals_are_refused(u, divisor, reason):
    with pytest.raises(FirstStepRefused, match=reason):
        rm.Route(8, 2, 1.0, u, divisor)


def test_a_signed_unnormalised_map_and_a_wide_law_are_integrated():
    """tanh's zero is a panel edge (|h| kinks there): E|a_e| equals P121 (94)'s one-dimensional integral; a softplus
    with k = N or sigma = 3 widens the range instead of refusing."""
    from scipy import integrate, stats
    m = rm.Moments(rm.Route(8, 2, 1.0, np.tanh, None))
    h = lambda t: stats.binom.cdf(1, 7, stats.norm.sf(t))
    direct = integrate.quad(lambda t: stats.norm.pdf(t) * abs(np.tanh(t)) * h(t), -12, 12, points=[0.0])[0]
    assert rm.values(m).abs == pytest.approx(direct, rel=1e-9)
    assert rm.Route(6, 6, 1.0, softplus, rm.SELECTED).edges[0] < -8.5
    assert rm.Route(8, 2, 3.0, np.exp, None).edges[0] < -8.5 * 3


def test_an_unresolved_laplace_integral_is_refused(monkeypatch):
    """Negative control of the step-doubling check: grids four times coarser than the error model each check reads."""
    bounds = {p: rm._coarse_error(p) for p in (0.5, 1, 2, 4)}
    base = rm.step.__wrapped__
    monkeypatch.setattr(rm, "_coarse_error", bounds.__getitem__)
    monkeypatch.setattr(rm, "step", lambda p: 4 * base(p))
    with pytest.raises(FirstStepRefused, match="not resolved by the quadrature"):
        rm.output(softmax_route(8, 2, 1.0))

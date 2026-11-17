"""`routed_moments` against the refereed answers' values (P123 §6: a softmax over the members, unnormalised top-k; P121
§12: an entrywise score map; their referees' scripts `pro_answers/verify/p12{1,3}_checks/routing_*.py`, each checked
there against Monte Carlo), against `quad` of P121 (94), (96), and its refusals."""
import math

import numpy as np
import pytest
import torch

from tensor_engine import routed_moments as rm
from tensor_engine.errors import FirstStepRefused


def softmax_route(n, k, sigma):
    return rm.Route(n, k, sigma, np.exp, rm.ALL)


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
    assert rm.correlation(m, None, rho, 1.0) * n == pytest.approx(float(CROSS[case]), rel=REFEREE)


@pytest.mark.parametrize(("route", "factor"), [
    (softmax_route(6, 2, 1.0), None), (softmax_route(6, 2, 1.0), rm.Path(np.exp, rm.ALL)),
    (rm.Route(6, 2, 1.0, softplus, rm.SELECTED), rm.Path(sigmoid, rm.SELECTED)),
    (rm.Route(6, 2, 1.0, np.exp, rm.SELECTED), rm.Path(np.ones_like, rm.SELECTED, psi=1)),
    (rm.Route(6, 2, 1.0, softplus, None), rm.Path(sigmoid, None))])
def test_the_correlation_at_zero_factorises(route, factor):
    """rho = 0's one-position factorisation against the two-position integral at rho = +-1e-3 (their mean: O(rho^2))."""
    two = np.mean([rm._numerator(route, factor, rho) for rho in (1e-3, -1e-3)])
    assert rm._numerator(route, factor, 0.0) == pytest.approx(two, rel=2e-6)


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
    m = rm.Route(n, k, sigma, MAPS[name], rm.SELECTED)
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
    m = rm.Route(8, 2, 1.0, lambda z: z, None)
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


def selection_integrals(n, k, sigma, h):
    """P121 (94), (96) by `quad`: E sum_S |h|, E A2, E A2^2 for top-k over an entrywise map ``h`` of N(0, sigma^2)."""
    from scipy import integrate, stats
    phi = lambda t: stats.norm.pdf(t, scale=sigma)
    above = lambda t: stats.norm.sf(t, scale=sigma)
    def tagged(t, m, j=k - 1):
        return stats.binom.cdf(j, m, above(t))                        # at most j of m others above t

    def quad(f):
        return integrate.quad(f, -20 * sigma, 20 * sigma, points=[0.0], limit=400, epsabs=0, epsrel=1e-12)[0]
    pair = 0.0 if k < 2 else quad(lambda t: phi(t) * h(t) ** 2 * tagged(t, n - 2, k - 2) * integrate.quad(
        lambda v: phi(v) * h(v) ** 2, t, 20 * sigma, epsabs=0, epsrel=1e-12)[0])
    return (n * quad(lambda t: phi(t) * abs(h(t)) * tagged(t, n - 1)), n * quad(lambda t: phi(t) * h(t) ** 2 *
            tagged(t, n - 1)), n * quad(lambda t: phi(t) * h(t) ** 4 * tagged(t, n - 1)) + 2 * n * (n - 1) * pair)


@pytest.mark.parametrize(("n", "k", "sigma", "h"), [(8, 2, 1.0, lambda z: z), (8, 1, 1.0, lambda z: z),
                                                   (4, 2, 1.0, np.tanh), (8, 2, 3.0, np.exp), (6, 2, 0.7, np.exp)])
def test_unnormalised_routes_match_the_selection_integrals(n, k, sigma, h):
    """Signed maps (their zero a panel edge), a wide law (sigma = 3: the range widened) and the threshold operator's
    E A2^2 against P121 (94), (96) by `quad`; E|y| = sqrt(2 / pi) E|h(z_max)| at k = 1, refused over signed scores at
    k >= 2 (A2 reaches zero inside the range)."""
    route = rm.Route(n, k, sigma, h, None)
    a2_mark = rm.Mark(status=True, power=2)

    def moment(sums):
        return rm.converged(lambda r: rm.Moments(r).expectation(sums, 0), route)
    l1, a2, a2sq = selection_integrals(n, k, sigma, h)
    assert n * rm.values(route).abs == pytest.approx(l1, rel=1e-8)
    assert moment([a2_mark]) == pytest.approx(a2, rel=1e-8)
    assert moment([a2_mark, a2_mark]) == pytest.approx(a2sq, rel=1e-7)
    if route.low <= 0 and k > 1:
        with pytest.raises(FirstStepRefused, match="signed scores"):
            rm.output(route)
    elif k == 1:
        assert rm.output(route).abs == pytest.approx(math.sqrt(2 / math.pi) * l1, rel=1e-7)


def test_a_normalised_softplus_with_k_n_widens_its_range():
    """k = N = 6 (no threshold suppresses the inverse moment's tail): the range widens past 8.5 sigma and E Q, E Q^2
    match P121's quadrature (routing_04_laplace.log)."""
    route = rm.Route(6, 6, 1.0, softplus, rm.SELECTED)
    out = rm.output(route)
    assert route.edges[0] < -8.5
    close(out.ms, "0.22196613")
    close(out.kurt * out.ms ** 2 / 3, "0.050432645")
    close(out.abs / math.sqrt(2 / math.pi), "0.46985233")


@pytest.mark.parametrize("rho", [-1.0, 0.95, -0.95])
def test_correlations_beyond_the_reach_are_refused(rho):
    with pytest.raises(FirstStepRefused, match="are not integrated"):
        rm.correlation(softmax_route(8, 2, 1.0), None, rho, 1.0)


def test_an_unresolved_laplace_integral_is_refused(monkeypatch):
    """Negative control of the step-doubling check: grids four times coarser than the error model each check reads."""
    bounds = {p: rm._coarse_error(p) for p in (0.5, 1, 2, 4)}
    base = rm.step.__wrapped__
    monkeypatch.setattr(rm, "_coarse_error", bounds.__getitem__)
    monkeypatch.setattr(rm, "step", lambda p: 4 * base(p))
    with pytest.raises(FirstStepRefused, match="not resolved by the quadrature"):
        rm.output(softmax_route(8, 2, 1.0))

"""The sign update's coherence is its actual response mu, not covariance (P41; claims in `claims/sign_stein.py`).

Counterexamples to the stronger readings `assumptions.TESTED_USE_NONCANCELLATION` and
`assumptions.CONDITIONAL_GAUSSIAN_UPDATE_COHERENCE` once made, through the shipped probes: the covariance P_eff
(`probes.effective_positions`, on Gauss-Hermite-weighted use gradients, exact for these smooth integrands) against the
exact response mu of the reconciliation's formulas (10) and (11) and the open answer's ReLU / exact-GELU families
(24)-(47) by adaptive quadrature; and the per-draw tested-use ratio (`probes.tested_use_noncancellation`) on the exact
Rademacher law."""
import itertools
import math

import numpy as np
import pytest
import torch
from scipy import integrate, optimize, stats

from tensor_engine.probes import effective_positions
from tensor_engine.probes import tested_use_noncancellation as action_ratio

NODES = 160
TOL = 1e-13
QUAD = 1e-11      # the quadratures' requested accuracy (1e-13 per piece, a few pieces, O(1) integrands), x10


def _expect(f) -> float:
    """E f(Z), Z ~ N(0, 1), by adaptive quadrature on each side of 0."""
    left = integrate.quad(lambda z: f(z) * stats.norm.pdf(z), -np.inf, 0, epsabs=TOL, limit=500)[0]
    right = integrate.quad(lambda z: f(z) * stats.norm.pdf(z), 0, np.inf, epsabs=TOL, limit=500)[0]
    return left + right


def _hermite(dims: int):
    """Probabilists' Gauss-Hermite nodes and normalised weights on a ``dims``-dimensional product grid."""
    z, w = np.polynomial.hermite_e.hermegauss(NODES)
    w = w / w.sum()
    grids = np.meshgrid(*([z] * dims), indexing="ij")
    weight = np.prod(np.meshgrid(*([w] * dims), indexing="ij"), axis=0)
    return [g.ravel() for g in grids], weight.ravel()


def _uses(columns, coefficients, weight):
    """Per-position use gradients g_p x_p, each entry weighted by the square root of its quadrature weight."""
    root = np.sqrt(weight)
    return [torch.from_numpy(root * g * x) for g, x in zip(coefficients, columns)]


def _decreasing(gaps) -> bool:
    return all(abs(b) < abs(a) for a, b in zip(gaps, gaps[1:]))


def test_independent_tanh_positions_have_covariance_peff_five_and_vanishing_sign_response():
    """(11)-(12): x_p = tanh(s Z_p) normalised, Z_1, Z_2 independent, G = x_1 + 2 x_2: covariance P_eff = 5 for every s
    (exact on the symmetric grid), while s mu_s -> sqrt(2/pi) artanh(1/2), so mu_s -> 0 against the Gaussian reading's
    mu^2 = (2/pi)/5."""
    gaps = []
    for s in (100.0, 400.0, 1600.0):
        (z1, z2), weight = _hermite(2)
        peff = float(effective_positions(_uses((np.tanh(s * z1), np.tanh(s * z2)), (1.0, 2.0), weight), query=0))
        assert peff == pytest.approx(5.0, rel=1e-12)
        q = _expect(lambda z: math.tanh(s * z) ** 2)
        mu = _expect(lambda z: abs(math.tanh(s * z)) * (2 * stats.norm.cdf(math.atanh(abs(math.tanh(s * z)) / 2) / s)
                                                        - 1)) / math.sqrt(q)
        gaps.append(s * mu - math.sqrt(2 / math.pi) * math.atanh(0.5))
    assert _decreasing(gaps)
    assert mu ** 2 < (2 / math.pi) / peff


@pytest.mark.parametrize("k", [3.0, 2.0, 2 * math.log(2)])
def test_shared_latent_tanh_family_separates_response_from_covariance(k):
    """(8)-(10): latent inputs (eps Z, 2 eps Z), g = (2 k eps^2 - 2, 1), tested x = tanh(eps Z). As eps -> 0 the signed
    covariance fraction (shipped probe) tends to (k - 3)/sqrt((k - 3)^2 + 6) (at k = 3 like (29/sqrt 6) eps^2) and the
    exact response (10) to sqrt(2/pi)(1 - 2 e^(-k/2)): ratio 0 (k = 2 log 2), infinity (k = 3) and the wrong sign
    (2 log 2 < k < 3)."""
    response_limit = math.sqrt(2 / math.pi) * (1 - 2 * math.exp(-k / 2))
    covariance_limit = (k - 3) / math.sqrt((k - 3) ** 2 + 6)
    mu_gaps, covariance_gaps = [], []
    for eps in (0.02, 0.01, 0.005):
        (z,), weight = _hermite(1)
        t1, t2 = np.tanh(eps * z), np.tanh(2 * eps * z)
        uses = _uses((t1, t2), (2 * k * eps ** 2 - 2, 1.0), weight)
        total = uses[0] + uses[1]
        tested = torch.from_numpy(np.sqrt(weight) * t1)
        signed = float((tested @ total) / (tested.norm() * total.norm()))
        assert float(effective_positions(uses, query=0)) == pytest.approx(1 / signed ** 2, rel=1e-12)
        cut = math.atanh(math.sqrt(k * eps ** 2 / (1 - k * eps ** 2))) / eps
        q = _expect(lambda x: math.tanh(eps * x) ** 2)
        absolute = _expect(lambda x: abs(math.tanh(eps * x)))
        tail = 2 * integrate.quad(lambda x: math.tanh(eps * x) * stats.norm.pdf(x), cut, np.inf, epsabs=TOL)[0]
        mu = (absolute - 2 * tail) / math.sqrt(q)
        assert mu > 0
        mu_gaps.append(mu - response_limit)
        covariance_gaps.append(signed / eps ** 2 - 29 / math.sqrt(6) if k == 3 else signed - covariance_limit)
    assert _decreasing(mu_gaps) and _decreasing(covariance_gaps)
    if 2 * math.log(2) < k < 3:
        assert signed < 0


def test_independent_rademacher_terms_cancel_on_half_the_draws():
    """c = 0, n = 2, P_eff = infinity: the update's signs and the tested inputs are independent Rademacher, every draw
    equally likely. The shipped per-draw ratio is 0 on exactly half of them (no every-draw fraction), while its root
    mean square over the draws is exactly 1 (E y^2 = n, the prediction at P_eff = infinity)."""
    signs = [torch.tensor(v, dtype=torch.float64) for v in itertools.product((-1.0, 1.0), repeat=2)]
    ratios = torch.stack([action_ratio(u[None, :], x, math.inf) for u in signs for x in signs])
    assert int((ratios == 0).sum()) == len(ratios) // 2
    assert float(ratios.square().mean()) == pytest.approx(1.0, rel=1e-15)


# ReLU and exact-GELU families (P41 open answer §§3-4): latent positions (Z, -Z, W, -W), Z, W independent N(0, 1),
# gradient G = g_1 act(Z) + g_2 act(-Z) + g_3 act(W) + g_4 act(-W), tested input act(Z) (raw or centred).
A_COEF, K_COEF = math.pi - 1, math.pi / 2


def _relu(z):
    return max(z, 0.0)


def _gelu(s):
    """The scaled exact GELU f_s(z) = gelu(s z) / s = z Phi(s z)."""
    return lambda z: z * stats.norm.cdf(s * z)


def _moments(act, points=()):
    """m = E act(Z), sigma^2 = Var act(Z), q = E act(Z)^2 and Cov(act(Z), act(-Z)), by quadrature split at ``points``."""
    def expect(f):
        cuts = sorted({-12.0, 12.0, *points})
        return sum(integrate.quad(lambda z: f(z) * stats.norm.pdf(z), lo, hi, epsabs=TOL, epsrel=1e-13, limit=500)[0]
                   for lo, hi in zip(cuts, cuts[1:]))
    m = expect(act)
    q = expect(lambda z: act(z) ** 2)
    return m, q - m ** 2, q, expect(lambda z: act(z) * act(-z)) - m ** 2, expect


def _covariance_fraction(act, g, points=()):
    """|Cov(x_c, G)| / sqrt(Var G) through the shipped `effective_positions` (P_eff^-1/2): the four positions'
    activations enter as rows of a factor of their exact covariance."""
    _, var, _, cross, _ = _moments(act, points)
    block = np.array([[var, cross], [cross, var]])
    cov = np.kron(np.eye(2), block)
    values, vectors = np.linalg.eigh(cov)
    factor = vectors * np.sqrt(np.clip(values, 0, None))
    uses = [torch.from_numpy(gp * factor[p]) for p, gp in enumerate(g)]
    return float(effective_positions(uses, query=0)) ** -0.5


def _response(act, g, inverse, centred, points=()):
    """mu = E[x sign G] by conditioning on Z: given Z the W part -k e(W), e(w) = act(w) + act(-w), is below
    psi(Z) = g_1 act(Z) + g_2 act(-Z) with probability 2 Phi(r(psi / k)) - 1, r the inverse of e on [0, inf)."""
    m, var, q, _, expect = _moments(act, points)
    k = -g[2]

    def h(z):
        psi = g[0] * act(z) + g[1] * act(-z)
        return -1.0 if psi <= 0 else 4 * stats.norm.cdf(inverse(psi / k)) - 3

    if centred:
        return expect(lambda z: (act(z) - m) * h(z)) / math.sqrt(var)
    return expect(lambda z: act(z) * h(z)) / math.sqrt(q)


def _relu_root(centred):
    """k with zero ReLU response for the lower family g = (1, 2k - 1, -k, -k): sqrt 3 raw; centred, the root of (32)
    on [sqrt 3, 2] by bisection."""
    if not centred:
        return math.sqrt(3)
    f = lambda k: 2 / math.sqrt(1 + k * k) - 2 / math.pi * (math.atan(1 / k) + math.atan(2 - 1 / k))
    assert f(math.sqrt(3)) > 0 > f(2.0)
    return _root(f, math.sqrt(3), 2.0)


def _root(f, lo, hi):
    return optimize.brentq(f, lo, hi, xtol=1e-15)


SIGMA = math.sqrt((math.pi - 1) / (2 * math.pi))
Q0 = 3 * math.pi ** 2 / 4 - 2 * math.pi + 1


def _relu_upper_response(t, centred):
    """(24) raw, (25) centred."""
    ratio = 2 * (1 + t) / math.sqrt((1 + t) ** 2 + K_COEF ** 2)
    if not centred:
        return (ratio - 1) / math.sqrt(math.pi)
    return (ratio - 2 / math.pi * (math.atan((1 + t) / K_COEF) + math.atan((A_COEF - t) / K_COEF))) / math.sqrt(
        math.pi - 1)


@pytest.mark.parametrize("centred", [False, True])
def test_relu_upper_family_covariance_vanishes_while_the_response_does_not(centred):
    """(20)-(28): g_t = (1 + t, a - t, -k, -k): rho_t = t / (2 sigma sqrt Q_t) (shipped probe) while the response is
    (24) / (25) (checked by quadrature) and tends to L_0 / sqrt(pi) (raw) or M_c >= L_0 / sqrt(pi - 1) (centred), with
    L_0 = 2 / sqrt(1 + pi^2/4) - 1 > 0: mu / rho diverges like 1/t."""
    l0 = 2 / math.sqrt(1 + math.pi ** 2 / 4) - 1
    limit = _relu_upper_response(0.0, centred)
    assert limit >= l0 / math.sqrt(math.pi - 1 if centred else math.pi) > 0
    if not centred:
        assert limit == pytest.approx(l0 / math.sqrt(math.pi), rel=1e-15)
    gaps, ratios = [], []
    for t in (1e-2, 1e-3, 1e-4):
        g = (1 + t, A_COEF - t, -K_COEF, -K_COEF)
        rho = _covariance_fraction(_relu, g, (0.0,))
        assert rho == pytest.approx(t / (2 * SIGMA * math.sqrt(Q0 + (1 - A_COEF) * t + t * t)), rel=1e-9)
        mu = _response(_relu, g, lambda y: y, centred, points=(0.0,))
        assert mu == pytest.approx(_relu_upper_response(t, centred), abs=QUAD)
        gaps.append(mu - limit)
        ratios.append(mu / rho)
    assert _decreasing(gaps) and all(b > 9 * a for a, b in zip(ratios, ratios[1:]))


@pytest.mark.parametrize("centred", [False, True])
def test_relu_lower_family_has_zero_response_and_positive_covariance(centred):
    """(29)-(33): g = (1, 2k - 1, -k, -k) at the k of zero response keeps |pi - 2k| / (2 pi sigma sqrt Q^(k)) > 0."""
    k = _relu_root(centred)
    g = (1.0, 2 * k - 1, -k, -k)
    assert _response(_relu, g, lambda y: y, centred, points=(0.0,)) == pytest.approx(0.0, abs=QUAD)
    q_k = 3 * k * k - 2 * k + 1 - 4 * k * k / math.pi
    rho = _covariance_fraction(_relu, g, (0.0,))
    assert rho == pytest.approx(abs(math.pi - 2 * k) / (2 * math.pi * SIGMA * math.sqrt(q_k)), rel=1e-9)
    assert rho >= (2 * math.sqrt(3) - math.pi) / (6 * math.pi * SIGMA)


def _gelu_case(s, family, centred):
    act = _gelu(s)
    points = (-8 / s, 0.0, 8 / s)
    if family == "upper":
        eps = s ** -0.5
        g = (1 + eps, A_COEF - eps, -K_COEF, -K_COEF)
    else:
        k = _relu_root(centred)
        g = (1.0, 2 * k - 1, -k, -k)
    inverse = lambda y: _root(lambda w: w * (2 * stats.norm.cdf(s * w) - 1) - y, 0.0, y + 1.0)
    return _covariance_fraction(act, g, points), _response(act, g, inverse, centred, points), _moments(act, points), g


def test_exact_gelu_upper_family_covariance_vanishes_while_the_response_tends_to_relus():
    """(36)-(42): g_s = (1 + s^-1/2, a - s^-1/2, -k, -k): the covariance coefficient obeys (38)-(39),
    s^-1/2 / (4 sigma_s) <= c_s <= 3 s^-1/2 / (4 sigma_s), so rho_s -> 0, while mu_c,s -> M_c > 0 (ReLU's (27))."""
    limit = (2 / math.sqrt(1 + K_COEF ** 2) - 2 / math.pi * (math.atan(1 / K_COEF) + math.atan(A_COEF / K_COEF))) / (
        math.sqrt(math.pi - 1))
    gaps = []
    for s in (512.0, 2048.0, 8192.0):
        rho, mu, (_, var, _, cross, _), g = _gelu_case(s, "upper", centred=True)
        q_s = (g[0] ** 2 + g[1] ** 2) * var + 2 * g[0] * g[1] * cross + 2 * g[2] ** 2 * (var + cross)
        coefficient = rho * math.sqrt(q_s)
        assert s ** -0.5 / (4 * math.sqrt(var)) <= coefficient <= 3 * s ** -0.5 / (4 * math.sqrt(var))
        gaps.append(mu - limit)
    assert _decreasing(gaps)


@pytest.mark.parametrize("centred", [False, True])
def test_exact_gelu_lower_family_response_vanishes_while_covariance_does_not(centred):
    """(46)-(47): g_s = (1, 2k - 1, -k, -k) at ReLU's zero-response k: mu_s -> 0 while rho_s -> |pi - 2k| /
    (2 pi sigma sqrt Q^(k)) > 0."""
    k = _relu_root(centred)
    rho_limit = abs(math.pi - 2 * k) / (2 * math.pi * SIGMA * math.sqrt(3 * k * k - 2 * k + 1 - 4 * k * k / math.pi))
    responses, rho_gaps = [], []
    for s in (512.0, 2048.0, 8192.0):
        rho, mu, _, _ = _gelu_case(s, "lower", centred)
        responses.append(mu)
        rho_gaps.append(rho - rho_limit)
    assert _decreasing(responses) and _decreasing(rho_gaps) and rho_limit > 0

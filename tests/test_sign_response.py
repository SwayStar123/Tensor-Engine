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


def test_independent_tanh_positions_have_covariance_peff_five_and_vanishing_sign_response():
    """(11): x_p = tanh(s Z_p) normalised, Z_1, Z_2 independent, G = x_1 + 2 x_2: covariance P_eff = 5 for every s,
    while mu_s ~ sqrt(2/pi) artanh(1/2) / s -> 0, so the Gaussian reading's mu^2 = (2/pi)/5 overstates it."""
    s = 100.0
    (z1, z2), weight = _hermite(2)
    peff = float(effective_positions(_uses((np.tanh(s * z1), np.tanh(s * z2)), (1.0, 2.0), weight), query=0))
    assert peff == pytest.approx(5.0, rel=1e-12)
    q = _expect(lambda z: math.tanh(s * z) ** 2)
    mu = _expect(lambda z: abs(math.tanh(s * z)) * (2 * stats.norm.cdf(math.atanh(abs(math.tanh(s * z)) / 2) / s) - 1))
    mu /= math.sqrt(q)
    assert mu == pytest.approx(0.00436412, abs=5e-9)                       # the reconciliation's quadrature table
    assert mu == pytest.approx(math.sqrt(2 / math.pi) * math.atanh(0.5) / s, rel=0.01)    # (12)
    assert mu ** 2 / ((2 / math.pi) / peff) < 2e-4


@pytest.mark.parametrize(("k", "response", "covariance"), [
    (3.0, 0.44213775, 0.00118456),                    # covariance near zero, response near its limit 0.4418
    (2.0, 0.21107579, -0.37760739),                   # covariance of the wrong sign
    (2 * math.log(2), 0.00016467, -0.55014025),       # response near zero, covariance not
])
def test_shared_latent_tanh_family_separates_response_from_covariance(k, response, covariance):
    """(8)/(10): latent inputs (eps Z, 2 eps Z), g = (2 k eps^2 - 2, 1), tested x = tanh(eps Z): the covariance P_eff
    (shipped probe) and the exact response mu disagree by any factor and in sign."""
    eps = 0.01
    (z,), weight = _hermite(1)
    t1, t2 = np.tanh(eps * z), np.tanh(2 * eps * z)
    uses = _uses((t1, t2), (2 * k * eps ** 2 - 2, 1.0), weight)
    peff = float(effective_positions(uses, query=0))
    total = uses[0] + uses[1]
    tested = torch.from_numpy(np.sqrt(weight) * t1)
    signed = float((tested @ total) / (tested.norm() * total.norm()))
    assert signed == pytest.approx(covariance, abs=5e-9)
    assert peff == pytest.approx(1 / signed ** 2, rel=1e-9)
    cut = math.atanh(math.sqrt(k * eps ** 2 / (1 - k * eps ** 2))) / eps
    q = _expect(lambda x: math.tanh(eps * x) ** 2)
    absolute = _expect(lambda x: abs(math.tanh(eps * x)))
    tail = 2 * integrate.quad(lambda x: math.tanh(eps * x) * stats.norm.pdf(x), cut, np.inf, epsabs=TOL)[0]
    mu = (absolute - 2 * tail) / math.sqrt(q)
    assert mu == pytest.approx(response, abs=5e-9)
    assert mu > 0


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
    root = _root(f, math.sqrt(3), 2.0)
    assert root == pytest.approx(1.90871071989, abs=5e-12)
    return root


def _root(f, lo, hi):
    return optimize.brentq(f, lo, hi, xtol=1e-15)


SIGMA = math.sqrt((math.pi - 1) / (2 * math.pi))
Q0 = 3 * math.pi ** 2 / 4 - 2 * math.pi + 1


def test_relu_upper_family_covariance_vanishes_while_the_response_does_not():
    """(20)-(28): g_t = (1 + t, a - t, -k, -k): rho_t ~ t / (2 sigma sqrt Q_0) (shipped probe) while mu_c(t) is (25)
    and tends to M_c > 0, so mu / rho diverges like 1/t."""
    for t in (1e-2, 1e-4):
        g = (1 + t, A_COEF - t, -K_COEF, -K_COEF)
        rho = _covariance_fraction(_relu, g, (0.0,))
        assert rho == pytest.approx(t / (2 * SIGMA * math.sqrt(Q0 + (1 - A_COEF) * t + t * t)), rel=1e-9)
        mu = _response(_relu, g, lambda y: y, centred=True, points=(0.0,))
        closed = (2 * (1 + t) / math.sqrt((1 + t) ** 2 + K_COEF ** 2)
                  - 2 / math.pi * (math.atan((1 + t) / K_COEF) + math.atan((A_COEF - t) / K_COEF))) / math.sqrt(
                      math.pi - 1)
        assert mu == pytest.approx(closed, abs=1e-10)
    assert mu == pytest.approx(0.07928623983, abs=1e-4)          # M_c, the referee's value
    assert mu / rho > 1e3


@pytest.mark.parametrize("centred", [False, True])
def test_relu_lower_family_has_zero_response_and_positive_covariance(centred):
    """(29)-(33): g = (1, 2k - 1, -k, -k) at the k of zero response keeps |pi - 2k| / (2 pi sigma sqrt Q^(k)) > 0."""
    k = _relu_root(centred)
    g = (1.0, 2 * k - 1, -k, -k)
    assert _response(_relu, g, lambda y: y, centred, points=(0.0,)) == pytest.approx(0.0, abs=1e-10)
    q_k = 3 * k * k - 2 * k + 1 - 4 * k * k / math.pi
    rho = _covariance_fraction(_relu, g, (0.0,))
    assert rho == pytest.approx(abs(math.pi - 2 * k) / (2 * math.pi * SIGMA * math.sqrt(q_k)), rel=1e-9)
    assert rho >= (2 * math.sqrt(3) - math.pi) / (6 * math.pi * SIGMA)


# tolerances: the table's last digit, except the centred lower response, where the referee's quadrature itself is
# 7.7e-12 off this one (both resolve it as ~1e-8 of the covariance fraction)
@pytest.mark.parametrize(("family", "centred", "response", "covariance", "tolerance"), [
    ("upper", True, 0.08854505, 0.01307717, 5e-9),
    ("lower", False, 6.7293e-8, 0.05334613, 5e-13),
    ("lower", True, 5.7274e-8, 0.09885434, 1e-11),
])
def test_exact_gelu_families_separate_response_from_covariance(family, centred, response, covariance, tolerance):
    """(36)-(47) at s = 2048 against the referee's conditional quadrature: the GELU limit of the ReLU families."""
    s = 2048.0
    act = _gelu(s)
    points = (-8 / s, 0.0, 8 / s)
    if family == "upper":
        eps = s ** -0.5
        g = (1 + eps, A_COEF - eps, -K_COEF, -K_COEF)
    else:
        k = _relu_root(centred)
        g = (1.0, 2 * k - 1, -k, -k)
    inverse = lambda y: _root(lambda w: w * (2 * stats.norm.cdf(s * w) - 1) - y, 0.0, y + 1.0)
    assert _covariance_fraction(act, g, points) == pytest.approx(covariance, abs=5e-9)
    assert _response(act, g, inverse, centred, points) == pytest.approx(response, abs=tolerance)

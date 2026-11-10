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


def _quad(f, lo, hi):
    """Integral of f on [lo, hi] and scipy's error estimate."""
    value, error = integrate.quad(f, lo, hi, epsabs=TOL, epsrel=TOL, limit=500)
    return value, error


def _expect(f, points=(0.0,)):
    """E f(Z), Z ~ N(0, 1), split at ``points``: the value and the summed quadrature error estimates."""
    cuts = [-np.inf, *sorted(set(points)), np.inf]
    parts = [_quad(lambda z: f(z) * stats.norm.pdf(z), lo, hi) for lo, hi in zip(cuts, cuts[1:])]
    return sum(v for v, _ in parts), sum(e for _, e in parts)


def _ratio(numerator, denominator):
    """numerator / sqrt(denominator) for (value, error) pairs, error propagated to first order."""
    (a, da), (b, db) = numerator, denominator
    return a / math.sqrt(b), da / math.sqrt(b) + abs(a) * db / (2 * b ** 1.5)


def _order(gaps, step):
    """Observed orders log(|gap_i| / |gap_i+1|) / log(step) between successive sweep points (h shrinks by ``step``)."""
    return [math.log(abs(a / b)) / math.log(step) for a, b in zip(gaps, gaps[1:])]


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


# Rate checks: a gap expanded in powers of h with step q (h = eps^2 below, 1/s or t) has observed order within q/2 of
# its leading order: half the spacing to the neighbouring orders it could be confused with.


def test_independent_tanh_positions_have_covariance_peff_five_and_vanishing_sign_response():
    """(11)-(12): x_p = tanh(s Z_p) normalised, Z_1, Z_2 independent, G = x_1 + 2 x_2: covariance P_eff = 5 for every s
    (exact on the symmetric grid), while s mu_s -> sqrt(2/pi) artanh(1/2) with an O(1/s) gap (series in 1/s), so mu_s
    -> 0 against the Gaussian reading's mu^2 = (2/pi)/5."""
    gaps = []
    for s in (100.0, 400.0, 1600.0):
        (z1, z2), weight = _hermite(2)
        peff = float(effective_positions(_uses((np.tanh(s * z1), np.tanh(s * z2)), (1.0, 2.0), weight), query=0))
        assert peff == pytest.approx(5.0, rel=1e-12)
        mu, _ = _ratio(_expect(lambda z: abs(math.tanh(s * z)) * (2 * stats.norm.cdf(
            math.atanh(abs(math.tanh(s * z)) / 2) / s) - 1)), _expect(lambda z: math.tanh(s * z) ** 2))
        gaps.append(s * mu - math.sqrt(2 / math.pi) * math.atanh(0.5))
    assert all(abs(p - 1) < 0.5 for p in _order(gaps, 4.0))
    assert mu ** 2 < (2 / math.pi) / peff


@pytest.mark.parametrize("k", [3.0, 2.0, 2 * math.log(2)])
def test_shared_latent_tanh_family_separates_response_from_covariance(k):
    """(8)-(10): latent inputs (eps Z, 2 eps Z), g = (2 k eps^2 - 2, 1), tested x = tanh(eps Z). As eps -> 0 the exact
    response (10) tends to sqrt(2/pi)(1 - 2 e^(-k/2)) with an O(eps^2) gap, and the signed covariance fraction (shipped
    probe) to (k - 3)/sqrt((k - 3)^2 + 6) (at k = 3 its ratio to (29/sqrt 6) eps^2 to 1) with an at most O(eps^2) gap
    (its eps^2 coefficient vanishes at k = 2 log 2): ratio 0 (k = 2 log 2), infinity (k = 3) and the wrong sign
    (2 log 2 < k < 3). Both expand in eps^2 (step 2 in the order)."""
    response_limit = math.sqrt(2 / math.pi) * (1 - 2 * math.exp(-k / 2))
    covariance_limit = (k - 3) / math.sqrt((k - 3) ** 2 + 6)
    mu_gaps, covariance_gaps = [], []
    for eps in (0.08, 0.04, 0.02):
        (z,), weight = _hermite(1)
        t1, t2 = np.tanh(eps * z), np.tanh(2 * eps * z)
        uses = _uses((t1, t2), (2 * k * eps ** 2 - 2, 1.0), weight)
        total = uses[0] + uses[1]
        tested = torch.from_numpy(np.sqrt(weight) * t1)
        signed = float((tested @ total) / (tested.norm() * total.norm()))
        assert float(effective_positions(uses, query=0)) == pytest.approx(1 / signed ** 2, rel=1e-12)
        cut = math.atanh(math.sqrt(k * eps ** 2 / (1 - k * eps ** 2))) / eps
        absolute, d_absolute = _expect(lambda x: abs(math.tanh(eps * x)))
        tail, d_tail = _quad(lambda x: math.tanh(eps * x) * stats.norm.pdf(x), cut, np.inf)
        mu, _ = _ratio((absolute - 4 * tail, d_absolute + 4 * d_tail), _expect(lambda x: math.tanh(eps * x) ** 2))
        assert mu > 0
        mu_gaps.append(mu - response_limit)
        covariance_gaps.append(signed / eps ** 2 - 29 / math.sqrt(6) if k == 3 else signed - covariance_limit)
    assert all(abs(p - 2) < 1 for p in _order(mu_gaps, 2.0))
    assert all(p > 1 for p in _order(covariance_gaps, 2.0))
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
SIGMA = math.sqrt((math.pi - 1) / (2 * math.pi))
Q0 = 3 * math.pi ** 2 / 4 - 2 * math.pi + 1


def _relu(z):
    return max(z, 0.0)


def _gelu(s):
    """The scaled exact GELU f_s(z) = gelu(s z) / s = z Phi(s z)."""
    return lambda z: z * stats.norm.cdf(s * z)


def _moments(act, points):
    """(value, error) of m = E act(Z), q = E act(Z)^2, sigma^2 = Var act(Z) and Cov(act(Z), act(-Z))."""
    m, dm = _expect(act, points)
    q, dq = _expect(lambda z: act(z) ** 2, points)
    cross, dcross = _expect(lambda z: act(z) * act(-z), points)
    return {"m": (m, dm), "q": (q, dq), "var": (q - m * m, dq + 2 * abs(m) * dm),
            "cross": (cross - m * m, dcross + 2 * abs(m) * dm)}


def _probe_fraction(var, cross, g):
    """|Cov(x_c, G)| / sqrt(Var G) through the shipped `effective_positions` (P_eff^-1/2): the four positions'
    activations enter as rows of a factor of their covariance."""
    values, vectors = np.linalg.eigh(np.kron(np.eye(2), np.array([[var, cross], [cross, var]])))
    factor = vectors * np.sqrt(np.clip(values, 0, None))
    return float(effective_positions([torch.from_numpy(gp * factor[p]) for p, gp in enumerate(g)], query=0)) ** -0.5


def _covariance_fraction(moments, g):
    """The probe's fraction and its error: the spread over the corners of the moments' error box."""
    (var, dvar), (cross, dcross) = moments["var"], moments["cross"]
    value = _probe_fraction(var, cross, g)
    corners = [_probe_fraction(var + a * dvar, cross + b * dcross, g) for a in (-1, 1) for b in (-1, 1)]
    return value, max(abs(c - value) for c in corners)


def _response(act, g, inverse, centred, moments, points):
    """mu = E[x sign G] and its error, by conditioning on Z: given Z the W part -k e(W), e(w) = act(w) + act(-w), is
    below psi(Z) = g_1 act(Z) + g_2 act(-Z) with probability 2 Phi(r(psi / k)) - 1, r the inverse of e on [0, inf)."""
    k = -g[2]

    def h(z):
        psi = g[0] * act(z) + g[1] * act(-z)
        return -1.0 if psi <= 0 else 4 * stats.norm.cdf(inverse(psi / k)) - 3

    if centred:
        m = moments["m"][0]
        return _ratio(_expect(lambda z: (act(z) - m) * h(z), points), moments["var"])
    return _ratio(_expect(lambda z: act(z) * h(z), points), moments["q"])


def _root(f, lo, hi):
    return optimize.brentq(f, lo, hi, xtol=XTOL)


XTOL = 1e-15


def _relu_root(centred):
    """k with zero ReLU response for the lower family g = (1, 2k - 1, -k, -k), and the response's error from k's:
    sqrt 3 raw (exact); centred, the root of (32) on [sqrt 3, 2] by brentq, |mu'(k)| (xtol + 4 ulp)."""
    if not centred:
        return math.sqrt(3), 0.0
    f = lambda k: 2 / math.sqrt(1 + k * k) - 2 / math.pi * (math.atan(1 / k) + math.atan(2 - 1 / k))
    assert f(math.sqrt(3)) > 0 > f(2.0)
    k = _root(f, math.sqrt(3), 2.0)
    slope = abs(f(k + 1e-6) - f(k - 1e-6)) / 2e-6 / math.sqrt(math.pi - 1)
    return k, slope * (XTOL + 4 * np.finfo(float).eps * k)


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
    L_0 = 2 / sqrt(1 + pi^2/4) - 1 > 0, with an O(t) gap: mu / rho diverges like 1/t."""
    l0 = 2 / math.sqrt(1 + math.pi ** 2 / 4) - 1
    limit = _relu_upper_response(0.0, centred)
    assert limit >= l0 / math.sqrt(math.pi - 1 if centred else math.pi) > 0
    if not centred:
        assert limit == pytest.approx(l0 / math.sqrt(math.pi), rel=1e-15)
    moments = _moments(_relu, (0.0,))
    gaps, products = [], []
    for t in (1e-2, 1e-3, 1e-4):
        g = (1 + t, A_COEF - t, -K_COEF, -K_COEF)
        rho, d_rho = _covariance_fraction(moments, g)
        assert abs(rho - t / (2 * SIGMA * math.sqrt(Q0 + (1 - A_COEF) * t + t * t))) <= d_rho
        mu, d_mu = _response(_relu, g, lambda y: y, centred, moments, (0.0,))
        assert abs(mu - _relu_upper_response(t, centred)) <= d_mu
        gaps.append(mu - limit)
        products.append(t * mu / rho)
    assert all(abs(p - 1) < 0.5 for p in _order(gaps, 10.0))
    assert all(abs(p) < 0.5 for p in _order(products, 10.0))       # mu / rho ~ 1/t: t mu / rho has order 0


@pytest.mark.parametrize("centred", [False, True])
def test_relu_lower_family_has_zero_response_and_positive_covariance(centred):
    """(29)-(33): g = (1, 2k - 1, -k, -k) at the k of zero response keeps |pi - 2k| / (2 pi sigma sqrt Q^(k)) > 0."""
    k, d_k = _relu_root(centred)
    g = (1.0, 2 * k - 1, -k, -k)
    moments = _moments(_relu, (0.0,))
    mu, d_mu = _response(_relu, g, lambda y: y, centred, moments, (0.0,))
    assert abs(mu) <= d_mu + d_k
    q_k = 3 * k * k - 2 * k + 1 - 4 * k * k / math.pi
    rho, d_rho = _covariance_fraction(moments, g)
    assert abs(rho - abs(math.pi - 2 * k) / (2 * math.pi * SIGMA * math.sqrt(q_k))) <= d_rho
    assert rho >= (2 * math.sqrt(3) - math.pi) / (6 * math.pi * SIGMA)


def _gelu_case(s, family, centred):
    act = _gelu(s)
    points = (-8 / s, 0.0, 8 / s)
    if family == "upper":
        g = (1 + s ** -0.5, A_COEF - s ** -0.5, -K_COEF, -K_COEF)
    else:
        k, _ = _relu_root(centred)
        g = (1.0, 2 * k - 1, -k, -k)
    inverse = lambda y: _root(lambda w: w * (2 * stats.norm.cdf(s * w) - 1) - y, 0.0, y + 1.0)
    moments = _moments(act, points)
    return _covariance_fraction(moments, g)[0], _response(act, g, inverse, centred, moments, points)[0], moments, g


GELU_SIZES = (512.0, 2048.0, 8192.0)       # s grows by 4


def test_exact_gelu_upper_family_covariance_vanishes_while_the_response_tends_to_relus():
    """(36)-(42): g_s = (1 + s^-1/2, a - s^-1/2, -k, -k): the covariance coefficient obeys (38)-(39),
    s^-1/2 / (4 sigma_s) <= c_s <= 3 s^-1/2 / (4 sigma_s), so rho_s -> 0, while mu_c,s -> M_c > 0 (ReLU's (27)) with
    the O(s^-1/2) gap of the coefficient perturbation eps_s = s^-1/2 (series in s^-1/2)."""
    limit = _relu_upper_response(0.0, centred=True)
    gaps = []
    for s in GELU_SIZES:
        rho, mu, moments, g = _gelu_case(s, "upper", centred=True)
        var, cross = moments["var"][0], moments["cross"][0]
        q_s = (g[0] ** 2 + g[1] ** 2) * var + 2 * g[0] * g[1] * cross + 2 * g[2] ** 2 * (var + cross)
        coefficient = rho * math.sqrt(q_s)
        assert s ** -0.5 / (4 * math.sqrt(var)) <= coefficient <= 3 * s ** -0.5 / (4 * math.sqrt(var))
        gaps.append(mu - limit)
    assert all(abs(p - 0.5) < 0.25 for p in _order(gaps, 4.0))


@pytest.mark.parametrize("centred", [False, True])
def test_exact_gelu_lower_family_response_vanishes_while_covariance_does_not(centred):
    """(46)-(47): g_s = (1, 2k - 1, -k, -k) at ReLU's zero-response k: mu_s -> 0 while rho_s -> |pi - 2k| /
    (2 pi sigma sqrt Q^(k)) > 0. f_s - z_+ = -|z| Phi(-s|z|) has moments O(s^-2) (its integral against a smooth density
    is s^-2 int u Phi(-u) du times the density at 0), so both go at order 2 in 1/s (series in 1/s)."""
    k, _ = _relu_root(centred)
    rho_limit = abs(math.pi - 2 * k) / (2 * math.pi * SIGMA * math.sqrt(3 * k * k - 2 * k + 1 - 4 * k * k / math.pi))
    assert rho_limit > 0
    responses, rho_gaps = [], []
    for s in GELU_SIZES:
        rho, mu, _, _ = _gelu_case(s, "lower", centred)
        responses.append(mu)
        rho_gaps.append(rho - rho_limit)
    assert all(abs(p - 2) < 0.5 for p in _order(responses, 4.0) + _order(rho_gaps, 4.0))

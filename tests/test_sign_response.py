"""The sign update's coherence is its actual response mu, not covariance (P41; claims in `claims/sign_stein.py`).

Counterexamples to the stronger readings `assumptions.TESTED_USE_NONCANCELLATION` and
`assumptions.CONDITIONAL_GAUSSIAN_UPDATE_COHERENCE` once made: the reconciliation's tanh families (10)-(12) and the
open answer's ReLU / exact-GELU families (24)-(47). Every response runs through the shipped sign step
(`probes.optimizer_response_fraction` with `Elementwise(damped=False)`) on sampled draws and must fall in a Bernstein
interval around the derived response, which excludes the covariance prediction; every covariance fraction runs through
`probes.effective_positions` on a factor of the moment matrix. Limits are checked as explicit two-sided bounds at each
size (tanh: polynomial bounds on tanh; GELU: the uniform bound (35)); quadrature error estimates are carried as
intervals. The Rademacher case is exact."""
import itertools
import math

import mpmath as mp
import numpy as np
import pytest
import torch
from scipy import integrate, optimize, stats

from tensor_engine import probes
from tensor_engine.calculus import Elementwise

TOL = 1e-13
SIGN = Elementwise(damped=False)
DRAWS = 2 ** 21
LEVEL = 1e-6                # two-sided failure probability of each Bernstein bound
CUT = 8.0                   # draws are bounded on max |Z_i| <= CUT, which fails with probability DRAWS * 2 Phi(-CUT)
mp.mp.dps = 40


def _quad(f, lo, hi):
    """Integral of f on [lo, hi] and scipy's error estimate."""
    value, error = integrate.quad(f, lo, hi, epsabs=TOL, epsrel=TOL, limit=500)
    return value, error


def _expect(f, points=(0.0,)):
    """E f(Z), Z ~ N(0, 1), split at ``points``: the value and the summed quadrature error estimates."""
    cuts = [-np.inf, *sorted(set(points)), np.inf]
    parts = [_quad(lambda z: f(z) * stats.norm.pdf(z), lo, hi) for lo, hi in zip(cuts, cuts[1:])]
    return sum(v for v, _ in parts), sum(e for _, e in parts)


def _corners(f, *entries):
    """f at the (value, error) entries and its largest deviation over the corners of their error box (exact for f
    monotone in each entry, first order otherwise)."""
    value = f(*(v for v, _ in entries))
    corners = [f(*(v + s * e for (v, e), s in zip(entries, signs)))
               for signs in itertools.product((-1, 1), repeat=len(entries))]
    return value, max(abs(c - value) for c in corners)


def _ratio(numerator, energy):
    """mu = E[x sign G] / sqrt(E x^2) for (value, error) pairs."""
    return _corners(lambda a, b: a / math.sqrt(b), numerator, energy)


def _probe(cov, g):
    """|Cov(x_0, G)| / sqrt(Var x_0 Var G) through the shipped `effective_positions` (P_eff^-1/2): the positions'
    activations, of covariance ``cov``, enter as rows of a factor of it."""
    values, vectors = np.linalg.eigh(cov)
    factor = vectors * np.sqrt(np.clip(values, 0, None))
    uses = [torch.from_numpy(gp * factor[p]) for p, gp in enumerate(g)]
    return float(probes.effective_positions(uses, query=0)) ** -0.5


def _bernstein(variance, spread):
    """Deviation t of a mean of DRAWS iid terms (variance, |term - mean| <= spread) exceeded with probability LEVEL."""
    log = math.log(2 / LEVEL)
    return (spread * log / 3 + math.sqrt((spread * log / 3) ** 2 + 2 * variance * log * DRAWS)) / DRAWS


def _check_shipped(latent, values, tested, g, numerator, energy, rho):
    """The shipped sign step's mu^2 on these draws lies in the interval implied by E[x sign G] = ``numerator`` and
    E x^2 = ``energy``, for tested |x| <= |latent| + 1, latent ~ N(0, 1): Bernstein for the means of x sign G and x^2
    truncated at CUT (variances E x^2 and E(|Z| + 1)^4), plus the truncation's bias; failure probability
    2 LEVEL + DRAWS * 2 Phi(-CUT). The covariance prediction (2/pi) rho^2 lies outside it."""
    assert bool((tested.abs() <= latent.abs() + 1).all())
    shipped = float(probes.optimizer_response_fraction(
        [(values, torch.tensor(g, dtype=torch.float64)[:, None], tested[None])], SIGN, betas=(0.0, 0.0), eps=0.0))
    pdf, tail = stats.norm.pdf(CUT), stats.norm.sf(CUT)
    fourth = 10 + 12 * math.sqrt(2 / math.pi)
    a_width = _bernstein(energy[0] + energy[1], 2 * (CUT + 1)) + 2 * pdf + 2 * tail + numerator[1]
    b_width = _bernstein(fourth, (CUT + 1) ** 2) + 2 * (CUT * pdf + tail) + 4 * pdf + 2 * tail + energy[1]
    a_lo, a_hi = numerator[0] - a_width, numerator[0] + a_width
    b_lo, b_hi = energy[0] - b_width, energy[0] + b_width
    assert b_lo > 0
    lo = 0.0 if a_lo <= 0 <= a_hi else min(a_lo ** 2, a_hi ** 2) / b_hi
    hi = max(a_lo ** 2, a_hi ** 2) / b_lo
    assert lo <= shipped <= hi
    assert not lo <= 2 / math.pi * rho ** 2 <= hi


def _draws(rows):
    return torch.randn(rows, DRAWS, generator=torch.Generator().manual_seed(0), dtype=torch.float64)


def _between(value, error, lo, hi):
    return lo - error <= value <= hi + error


def test_independent_tanh_positions_have_covariance_peff_five_and_vanishing_sign_response():
    """(11)-(12): x_p = tanh(s Z_p), Z_1, Z_2 independent, G = x_1 + 2 x_2: covariance P_eff = 5 for every s, while
    s mu_s lies in [sqrt(2/pi) (1 - L^2 / 6 s^2) F(tanh c) 2 Phi(-c/s), sqrt(2/pi) L], L = artanh(1/2), F(u) =
    u artanh(u/2), c = log(s) / 2 (from 2 Phi(y) - 1 in [sqrt(2/pi)(y - y^3/6), sqrt(2/pi) y], Jensen and F
    increasing), closing on sqrt(2/pi) L at rate log(s)/s: mu_s -> 0 against the Gaussian reading's mu^2 = (2/pi)/5."""
    big_l = math.atanh(0.5)
    z1, z2 = _draws(2)
    for s in (100.0, 400.0, 1600.0):
        q = _expect(lambda z: math.tanh(s * z) ** 2)
        assert _probe(np.diag([q[0], q[0]]), (1.0, 2.0)) ** -2 == pytest.approx(5.0, rel=1e-12)
        numerator = _expect(lambda z: abs(math.tanh(s * z)) * (2 * stats.norm.cdf(
            math.atanh(abs(math.tanh(s * z)) / 2) / s) - 1))
        mu, d_mu = _ratio(numerator, q)
        c = math.log(s) / 2
        lower = math.sqrt(2 / math.pi) * (1 - big_l ** 2 / (6 * s * s)) * math.tanh(c) * math.atanh(
            math.tanh(c) / 2) * 2 * stats.norm.sf(c / s)
        assert _between(s * mu, s * d_mu, lower, math.sqrt(2 / math.pi) * big_l)
        assert mu < math.sqrt((2 / math.pi) / 5)
        t1, t2 = torch.tanh(s * z1), torch.tanh(s * z2)
        _check_shipped(z1, torch.stack((t1, t2)), t1, (1.0, 2.0), numerator, q, 5 ** -0.5)


# u - u^3/3 + 2u^5/15 - 17u^7/315 <= tanh u <= u - u^3/3 + 2u^5/15 on u >= 0 (each by differentiating, from
# u - u^3/3 <= tanh u <= u); the lower polynomial is positive on [0, 3/2].
TANH_HI = [mp.mpf(0), 1, 0, -mp.mpf(1) / 3, 0, mp.mpf(2) / 15]
TANH_LO = TANH_HI + [0, -mp.mpf(17) / 315]
TANH_LO_POSITIVE = mp.mpf(3) / 2


def _power(poly, m):
    out = [mp.mpf(1)]
    for _ in range(m):
        out = [sum(out[i] * poly[j - i] for i in range(len(out)) if 0 <= j - i < len(poly))
               for j in range(len(out) + len(poly) - 1)]
    return out


def _tail(poly, eps, lo, hi=mp.inf):
    """2 int_lo^hi poly(eps x) phi(x) dx, 0 <= lo <= hi, exactly from int_z^inf x^j phi = z^(j-1) phi(z) + (j-1) ..."""
    def moments(z):
        out = [mp.ncdf(-z), mp.npdf(z)]
        for j in range(2, len(poly)):
            out.append((0 if z == mp.inf else z ** (j - 1) * mp.npdf(z)) + (j - 1) * out[j - 2])
        return out
    return 2 * sum(c * eps ** j * (a - b) for j, (c, a, b) in enumerate(zip(poly, moments(lo), moments(hi))))


def _tanh_moment(m, eps, z=mp.mpf(0)):
    """Bounds on E[tanh(eps|Z|)^m 1{|Z| > z}]."""
    lower = _tail(_power(TANH_LO, m), eps, z, max(z, TANH_LO_POSITIVE / eps)) if z < TANH_LO_POSITIVE / eps else 0
    return lower, _tail(_power(TANH_HI, m), eps, z)


def _divide(num, den):
    """Interval num / den for den > 0."""
    (a, b), (c, d) = num, den
    return a / (d if a >= 0 else c), b / (c if b >= 0 else d)


def _shared_bounds(eps, k):
    """Explicit bounds on (10)'s mu and the signed covariance fraction E[T G] / sqrt(E T^2 E G^2), from the tanh
    polynomials: G / 2 = T(k eps^2 - T^2) + T(T^2 - S), 0 <= T^2 - S <= T^4, S = T^2 / (1 + T^2) in
    [T^2 - T^4, T^2 - T^4 + T^6]; artanh y in [y, y + y^3 / 3(1 - y^2)] bounds the cut z_eps."""
    eps, k = mp.mpf(eps), mp.mpf(k)
    t1, t2, t4, t6, t8, t10 = (_tanh_moment(m, eps) for m in (1, 2, 4, 6, 8, 10))
    y = mp.sqrt(k * eps ** 2 / (1 - k * eps ** 2))
    cut = (y / eps, (y + y ** 3 / (3 * (1 - y ** 2))) / eps)
    tail = (_tanh_moment(1, eps, cut[1])[0], _tanh_moment(1, eps, cut[0])[1])
    root = (mp.sqrt(t2[0]), mp.sqrt(t2[1]))
    mu = _divide((t1[0] - 2 * tail[1], t1[1] - 2 * tail[0]), root)
    stable = (t4[0] - t6[1], t4[1] - t6[0] + t8[1])
    cross = (k * eps ** 2 * t2[0] - stable[1], k * eps ** 2 * t2[1] - stable[0])
    linear = (k ** 2 * eps ** 4 * t2[0] - 2 * k * eps ** 2 * t4[1] + t6[0],
              k ** 2 * eps ** 4 * t2[1] - 2 * k * eps ** 2 * t4[0] + t6[1])
    gradient = (mp.sqrt(linear[0]) - mp.sqrt(t10[1]), mp.sqrt(linear[1]) + mp.sqrt(t10[1]))
    return mu, _divide(cross, (root[0] * gradient[0], root[1] * gradient[1]))


@pytest.mark.parametrize("k", [3.0, 2.0, 2 * math.log(2)])
def test_shared_latent_tanh_family_separates_response_from_covariance(k):
    """(8)-(10): latent inputs (eps Z, 2 eps Z), g = (2 k eps^2 - 2, 1), tested x = tanh(eps Z). The exact response
    (10) and the signed covariance fraction (shipped probe) lie in `_shared_bounds`, which close as eps -> 0 on
    sqrt(2/pi)(1 - 2 e^(-k/2)) and (k - 3)/sqrt((k - 3)^2 + 6) (at k = 3 the fraction over eps^2 on 29/sqrt 6): ratio
    0 (k = 2 log 2), infinity (k = 3) and the wrong sign (2 log 2 < k < 3)."""
    response_limit = math.sqrt(2 / math.pi) * (1 - 2 * math.exp(-k / 2))
    covariance_limit = 29 / math.sqrt(6) if k == 3 else (k - 3) / math.sqrt((k - 3) ** 2 + 6)
    scale = (lambda eps: eps ** 2) if k == 3 else (lambda eps: 1)
    tiny = mp.mpf(10) ** -8
    mu_closed, signed_closed = _shared_bounds(tiny, k)
    assert all(abs(b - response_limit) < 1e-12 for b in mu_closed)
    assert all(abs(b / scale(tiny) - covariance_limit) < 1e-12 for b in signed_closed)
    (z,) = _draws(1)
    for eps in (0.08, 0.04, 0.02):
        g = (2 * k * eps ** 2 - 2, 1.0)
        moments = [_expect(f) for f in (lambda x: math.tanh(eps * x) ** 2,
                                        lambda x: math.tanh(eps * x) * math.tanh(2 * eps * x),
                                        lambda x: math.tanh(2 * eps * x) ** 2)]
        rho, d_rho = _corners(lambda a, b, c: _probe(np.array([[a, b], [b, c]]), g), *moments)
        cut = math.atanh(math.sqrt(k * eps ** 2 / (1 - k * eps ** 2))) / eps
        absolute, d_absolute = _expect(lambda x: abs(math.tanh(eps * x)))
        tail, d_tail = _quad(lambda x: math.tanh(eps * x) * stats.norm.pdf(x), cut, np.inf)
        numerator = ((absolute - 4 * tail) / eps, (d_absolute + 4 * d_tail) / eps)
        energy = (moments[0][0] / eps ** 2, moments[0][1] / eps ** 2)
        mu, d_mu = _ratio(numerator, energy)
        (mu_lo, mu_hi), signed = _shared_bounds(eps, k)
        assert mu_lo > 0 and _between(mu, d_mu, mu_lo, mu_hi)
        assert _between(rho, d_rho, *sorted(abs(b) for b in signed))
        if 2 * math.log(2) < k < 3:
            assert signed[1] < 0
        t = torch.tanh(eps * z)
        _check_shipped(z, torch.stack((t, torch.tanh(2 * eps * z))), t / eps, g, numerator, energy, rho)


def test_independent_rademacher_terms_cancel_on_half_the_draws():
    """c = 0, n = 2, P_eff = infinity: the shipped sign step's update and the tested inputs are independent
    Rademacher, every draw equally likely. The shipped per-draw ratio is 0 on exactly half of them (no every-draw
    fraction) and one value on the rest, sqrt 2 up to float64 rounding, so its exact mean square is exactly 1 (E y^2 = n, the prediction at P_eff = infinity);
    the shipped response averages (x . u / n)^2 to exactly 1/n."""
    draws = [torch.tensor(v, dtype=torch.float64) for v in itertools.product((-1.0, 1.0), repeat=2)]
    updates = [SIGN.execute(gradient[None, :], {}, 1, (0.0, 0.0), 0.0) for gradient in draws]
    ratios = torch.stack([probes.tested_use_noncancellation(u, x, math.inf) for u in updates for x in draws])
    assert int((ratios == 0).sum()) == len(ratios) // 2
    rest = ratios[ratios != 0]
    assert bool((rest == rest[0]).all()) and float(rest[0]) == pytest.approx(math.sqrt(2), rel=4 * np.finfo(float).eps)
    states = [(gradient[None, :], torch.ones(1, 1, dtype=torch.float64), x[None, :]) for gradient in draws for x in draws]
    assert float(probes.optimizer_response_fraction(states, SIGN, betas=(0.0, 0.0), eps=0.0)) == 0.5


# ReLU and exact-GELU families (P41 open answer §§3-4): latent positions (Z, -Z, W, -W), Z, W independent N(0, 1),
# gradient G = g_1 act(Z) + g_2 act(-Z) + g_3 act(W) + g_4 act(-W), g = (g_1, g_2, -k, -k), tested input act(Z) raw or
# centred. ReLU's moments are exact: m = 1/sqrt(2 pi), q = 1/2, sigma^2 = Var Z_+, Cov(Z_+, (-Z)_+) = -m^2.
A_COEF, K_COEF = math.pi - 1, math.pi / 2
RELU_M = 1 / math.sqrt(2 * math.pi)
SIGMA = math.sqrt((math.pi - 1) / (2 * math.pi))
RELU_MOMENTS = {"m": (RELU_M, 0.0), "q": (0.5, 0.0), "var": (SIGMA ** 2, 0.0), "cross": (-RELU_M ** 2, 0.0)}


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


def _covariance_fraction(moments, g):
    """The probe's centred fraction rho and its error."""
    return _corners(lambda var, cross: _probe(np.kron(np.eye(2), np.array([[var, cross], [cross, var]])), g),
                    moments["var"], moments["cross"])


def _gradient_variance(moments, g):
    var, cross = moments["var"][0], moments["cross"][0]
    return (g[0] ** 2 + g[1] ** 2) * var + 2 * g[0] * g[1] * cross + 2 * g[2] ** 2 * (var + cross)


def _response_numerator(act, g, inverse, mean, points):
    """E[(act(Z) - mean) sign G] and its error, by conditioning on Z: given Z the W part -k e(W), e(w) = act(w) +
    act(-w), is below psi(Z) = g_1 act(Z) + g_2 act(-Z) with probability 2 Phi(r(psi / k)) - 1, r the inverse of e on
    [0, inf)."""
    k = -g[2]

    def h(z):
        psi = g[0] * act(z) + g[1] * act(-z)
        return -1.0 if psi <= 0 else 4 * stats.norm.cdf(inverse(psi / k)) - 3

    return _expect(lambda z: (act(z) - mean) * h(z), points)


def _relu_response(g, centred):
    """(24) / (25) and (31) / (32): the exact ReLU response for g = (g_1, g_2, -k, -k)."""
    k = -g[2]
    ratio = 2 * g[0] / math.sqrt(g[0] ** 2 + k ** 2)
    if not centred:
        return (ratio - 1) / math.sqrt(math.pi)
    return (ratio - 2 / math.pi * (math.atan(g[0] / k) + math.atan(g[1] / k))) / math.sqrt(math.pi - 1)


def _lower(k):
    return (1.0, 2 * k - 1, -k, -k)


def _relu_root(centred):
    """k of zero ReLU response for the lower family: sqrt 3 raw (exact); centred, the root of (32) on [sqrt 3, 2]."""
    if not centred:
        return math.sqrt(3)
    f = lambda k: _relu_response(_lower(k), True)
    assert f(math.sqrt(3)) > 0 > f(2.0)
    return optimize.brentq(f, math.sqrt(3), 2.0, xtol=1e-15)


def _relu_draws(act, g, centred, mean):
    z, w = _draws(2)
    a, b = act(z), act(-z)
    values = torch.stack((a, b, act(w), act(-w)))
    return z, values, a - mean if centred else a


def _torch_relu(z):
    return z.clamp(min=0)


def _nu(moments, centred):
    return moments["var"] if centred else moments["q"]


@pytest.mark.parametrize("centred", [False, True])
def test_relu_upper_family_covariance_vanishes_while_the_response_does_not(centred):
    """(20)-(28): g_t = (1 + t, a - t, -k, -k): rho_t = t / (2 sigma sqrt Q_t) (shipped probe) while the response is
    (24) / (25) (checked by quadrature) and tends to L_0 / sqrt(pi) (raw) or M_c >= L_0 / sqrt(pi - 1) (centred), with
    L_0 = 2 / sqrt(1 + pi^2/4) - 1 > 0: mu / rho = 2 sigma sqrt(Q_t) mu_t / t diverges."""
    l0 = 2 / math.sqrt(1 + math.pi ** 2 / 4) - 1
    limit = _relu_response((1.0, A_COEF, -K_COEF, -K_COEF), centred)
    assert limit >= l0 / math.sqrt(math.pi - 1 if centred else math.pi) > 0
    if not centred:
        assert limit == pytest.approx(l0 / math.sqrt(math.pi), rel=1e-15)
    q0 = 3 * math.pi ** 2 / 4 - 2 * math.pi + 1
    energy = _nu(RELU_MOMENTS, centred)
    for t in (1e-2, 1e-3, 1e-4):
        g = (1 + t, A_COEF - t, -K_COEF, -K_COEF)
        rho, _ = _covariance_fraction(RELU_MOMENTS, g)
        assert rho == pytest.approx(t / (2 * SIGMA * math.sqrt(q0 + (1 - A_COEF) * t + t * t)), abs=1e-14)
        mu = _relu_response(g, centred)
        numerator = _response_numerator(_relu, g, lambda y: y, RELU_M if centred else 0.0, (0.0,))
        assert abs(numerator[0] - mu * math.sqrt(energy[0])) <= numerator[1]
        _check_shipped(*_relu_draws(_torch_relu, g, centred, RELU_M), g, numerator, energy, rho)


@pytest.mark.parametrize("centred", [False, True])
def test_relu_lower_family_has_zero_response_and_positive_covariance(centred):
    """(29)-(33): g = (1, 2k - 1, -k, -k) at the k of zero response keeps |pi - 2k| / (2 pi sigma sqrt Q^(k)) > 0."""
    k = _relu_root(centred)
    g = _lower(k)
    mu = _relu_response(g, centred)
    assert _relu_response(_lower(k - 1e-14), centred) * _relu_response(_lower(k + 1e-14), centred) <= 0
    energy = _nu(RELU_MOMENTS, centred)
    numerator = _response_numerator(_relu, g, lambda y: y, RELU_M if centred else 0.0, (0.0,))
    assert abs(numerator[0] - mu * math.sqrt(energy[0])) <= numerator[1]
    q_k = 3 * k * k - 2 * k + 1 - 4 * k * k / math.pi
    assert _gradient_variance(RELU_MOMENTS, g) == pytest.approx(q_k, rel=1e-14)
    rho, _ = _covariance_fraction(RELU_MOMENTS, g)
    assert rho == pytest.approx(abs(math.pi - 2 * k) / (2 * math.pi * SIGMA * math.sqrt(q_k)), rel=1e-12)
    assert rho >= (2 * math.sqrt(3) - math.pi) / (6 * math.pi * SIGMA)
    _check_shipped(*_relu_draws(_torch_relu, g, centred, RELU_M), g, numerator, energy, rho)


GELU_SIZES = (512.0, 2048.0, 8192.0)


def _gelu_case(s, g, centred):
    """Quadrature moments, probe fraction, response mu and its numerator, and the explicit distance bounds from
    ReLU at the same g implied by (35), |f_s - z_+| <= eta = 1/(s sqrt(2 pi)), so |G_s - G_relu| <= delta = eta
    sum |g|: |mu - mu_relu| <= 2 eta / (nu - eta) + 8 delta phi(0) / k (the tested input's L2 change, and sign changes
    only where |G_relu| <= delta, which has conditional probability at most 4 delta phi(0) / k given Z) and
    |rho - rho_relu| <= 2 eta / sigma + 2 delta / sqrt(Q_relu) (unit-vector perturbation)."""
    act = _gelu(s)
    points = (-8 / s, 0.0, 8 / s)
    inverse = lambda y: optimize.brentq(lambda w: w * (2 * stats.norm.cdf(s * w) - 1) - y, 0.0, y + 1.0, xtol=1e-15)
    moments = _moments(act, points)
    numerator = _response_numerator(act, g, inverse, moments["m"][0] if centred else 0.0, points)
    energy = _nu(moments, centred)
    eta = 1 / (s * math.sqrt(2 * math.pi))
    delta = eta * sum(abs(c) for c in g)
    nu = math.sqrt(_nu(RELU_MOMENTS, centred)[0])
    mu_bound = 2 * eta / (nu - eta) + 8 * delta * stats.norm.pdf(0) / -g[2]
    rho_bound = 2 * eta / SIGMA + 2 * delta / math.sqrt(_gradient_variance(RELU_MOMENTS, g))
    torch_act = lambda z: z * torch.special.ndtr(s * z)
    shipped = (*_relu_draws(torch_act, g, centred, moments["m"][0]), g, numerator, energy)
    return moments, _covariance_fraction(moments, g), _ratio(numerator, energy), mu_bound, rho_bound, shipped


def test_exact_gelu_upper_family_covariance_vanishes_while_the_response_tends_to_relus():
    """(36)-(42): g_s = (1 + s^-1/2, a - s^-1/2, -k, -k): the covariance coefficient obeys (38)-(39),
    s^-1/2 / (4 sigma_s) <= c_s <= 3 s^-1/2 / (4 sigma_s), so rho_s -> 0, while mu_c,s stays within the (35) bound
    of ReLU's (25) at t = s^-1/2, which tends to M_c > 0."""
    for s in GELU_SIZES:
        g = (1 + s ** -0.5, A_COEF - s ** -0.5, -K_COEF, -K_COEF)
        moments, (rho, _), (mu, d_mu), mu_bound, _, shipped = _gelu_case(s, g, centred=True)
        sigma_s = math.sqrt(moments["var"][0])
        coefficient = rho * math.sqrt(_gradient_variance(moments, g))
        assert s ** -0.5 / (4 * sigma_s) <= coefficient <= 3 * s ** -0.5 / (4 * sigma_s)
        relu = _relu_response(g, centred=True)
        assert abs(mu - relu) <= mu_bound + d_mu
        assert relu - mu_bound > 0
        _check_shipped(*shipped, rho)


@pytest.mark.parametrize("centred", [False, True])
def test_exact_gelu_lower_family_response_vanishes_while_covariance_does_not(centred):
    """(46)-(47): g = (1, 2k - 1, -k, -k) at ReLU's zero-response k: mu_s and rho_s stay within the (35) bounds of
    ReLU's 0 and |pi - 2k| / (2 pi sigma sqrt Q^(k)) > 0, bounds that vanish like 1/s."""
    k = _relu_root(centred)
    g = _lower(k)
    rho_relu = _probe(np.kron(np.eye(2), np.array([[SIGMA ** 2, -RELU_M ** 2], [-RELU_M ** 2, SIGMA ** 2]])), g)
    for s in GELU_SIZES:
        _, (rho, d_rho), (mu, d_mu), mu_bound, rho_bound, shipped = _gelu_case(s, g, centred)
        assert abs(mu - _relu_response(g, centred)) <= mu_bound + d_mu
        assert abs(rho - rho_relu) <= rho_bound + d_rho
        assert rho_relu - rho_bound > 0
        _check_shipped(*shipped, rho)

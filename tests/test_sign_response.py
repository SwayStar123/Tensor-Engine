"""The sign update's coherence is its actual response mu, not covariance (P41; claims in `claims/sign_stein.py`).

Counterexamples to the stronger readings `assumptions.TESTED_USE_NONCANCELLATION` and
`assumptions.CONDITIONAL_GAUSSIAN_UPDATE_COHERENCE` once made: the reconciliation's tanh families (10)-(12) and the
open answer's ReLU / exact-GELU families (24)-(47). Every response runs through the shipped sign step
(`probes.optimizer_response_fraction` with `Elementwise(damped=False)`) on sampled draws and must fall in a Bernstein
interval around the derived response, which excludes the covariance prediction; every covariance fraction runs through
`probes.effective_positions` on a factor of the moment matrix, within a float64 rounding bound. Limits are checked as
explicit two-sided bounds at each size (tanh: polynomial bounds on tanh; GELU: the uniform bound (35)). Integrals are
numerical (mpmath quadrature at dps 40, its error estimate checked below 1e-30 and a 1e-25 tolerance allowed), carried
in mpmath intervals; closed forms and the tanh moment bounds are explicit. The Rademacher case is exact."""
import functools
import itertools
import math
from fractions import Fraction

import mpmath as mp
import numpy as np
import pytest
import torch

from tensor_engine import probes
from tensor_engine.calculus import Elementwise
from tests.cached import cache

DPS = 40
QUAD_ESTIMATE = mp.mpf(10) ** -30   # mp.quad's error estimate (an estimate, not a bound) must fall below this ...
QUAD_BUDGET = mp.mpf(10) ** -25     # ... and comparisons allow this numerical tolerance, >= 1e15 below every gap
SLACK = mp.mpf(10) ** -30           # tolerance on dps-40 closed forms (a few hundred operations)
UNIT = mp.mpf(2) ** -53             # float64 unit roundoff
ACTIVATION_ULPS = 16                # torch's float64 tanh / ndtr accuracy in units of UNIT (`_check_shipped` checks it)
SIGN = Elementwise(damped=False)
DRAWS = 2 ** 21
CUT = 8                             # draws are bounded on max |Z_i| <= CUT
CHECKED = 64                        # draws whose activations `_check_shipped` evaluates in mpmath
CHECKS = 29                         # `_check_shipped` calls in this module
FAMILY_LEVEL = mp.mpf(10) ** -4     # failure probability of all of them together (union bound)
LEVEL = (FAMILY_LEVEL / CHECKS - DRAWS * 2 * mp.ncdf(-CUT)) / 2     # each two-sided Bernstein bound


@pytest.fixture(autouse=True)
def _precision():
    saved = mp.mp.dps, mp.iv.dps
    mp.mp.dps = mp.iv.dps = DPS
    yield
    mp.mp.dps, mp.iv.dps = saved


def _iv(lo, hi=None):
    return mp.iv.mpf([lo, lo if hi is None else hi])


def _ends(x):
    return tuple(mp.mpf(e) for e in x._mpi_)


def _pm(x, e):
    return x + _iv(-e, e)


def _rational(f):
    return mp.iv.mpf(f.numerator) / f.denominator


def _meets(x, lo, hi):
    """Interval x meets [lo, hi] (each closed form within SLACK)."""
    a, b = _ends(x)
    return b >= lo - SLACK and a <= hi + SLACK


def _expect(f, points=(0,)):
    """E f(Z), Z ~ N(0, 1), by mp.quad split at ``points`` (numerical), as an interval of half-width QUAD_BUDGET."""
    value, error = mp.quad(lambda z: f(z) * mp.npdf(z), [-mp.inf, *sorted(points), mp.inf], error=True, maxdegree=10)
    assert error < QUAD_ESTIMATE
    return _pm(_iv(value), QUAD_BUDGET)


def _probe(cov, g):
    """The signed fraction Cov(x_0, G) / sqrt(Var x_0 Var G) for positions of interval covariance ``cov``; the shipped
    `effective_positions` on rows of a float factor of it must land in its P_eff interval over the hull of both Gram
    matrices, widened by float64 rounding (sums: gamma_n of the absolute sums; four products and quotients)."""
    n = len(g)
    values, vectors = np.linalg.eigh(np.array([[float(sum(_ends(c)) / 2) for c in row] for row in cov]))
    uses = [gp * (vectors * np.sqrt(np.clip(values, 0, None)))[p] for p, gp in enumerate(g)]
    shipped = float(probes.effective_positions([torch.from_numpy(u) for u in uses], query=0))
    exact = [[Fraction(0) + sum(Fraction(a) * Fraction(b) for a, b in zip(uses[p], uses[q])) for q in range(n)]
             for p in range(n)]
    true = [[mp.iv.mpf(g[p]) * g[q] * cov[p][q] for q in range(n)] for p in range(n)]
    hull = [[_iv(min(_ends(t)[0], _ends(_rational(e))[0]), max(_ends(t)[1], _ends(_rational(e))[1]))
             for t, e in zip(t_row, e_row)] for t_row, e_row in zip(true, exact)]

    def reductions(gram):
        return gram[0][0], sum(gram[0]), sum(sum(row) for row in gram)

    columns = [[Fraction(abs(u[i])) for u in uses] for i in range(n)]
    absolute_square = _rational(sum(sum(c) ** 2 for c in columns))
    absolute_cross = _rational(sum(abs(Fraction(uses[0][i])) * sum(c) for i, c in enumerate(columns)))
    gamma_n = n * UNIT / (1 - n * UNIT)
    s, gamma, w = reductions(hull)
    p_eff = (s * _pm(_iv(1), gamma_n) * _pm(w, 4 * gamma_n * absolute_square)
             / _pm(gamma, 3 * gamma_n * absolute_cross) ** 2 * _pm(_iv(1), UNIT) ** 4)
    assert shipped in p_eff
    s, gamma, w = reductions(true)
    return math.copysign(1, g[0]) * gamma / mp.iv.sqrt(s * w)      # gamma = g_0 Cov(x_0, G)


def _bernstein(variance, spread):
    """Deviation of a mean of DRAWS iid terms (variance, |term - mean| <= spread) exceeded with probability LEVEL."""
    log = mp.log(2 / LEVEL)
    return (spread * log / 3 + mp.sqrt((spread * log / 3) ** 2 + 2 * variance * log * DRAWS)) / DRAWS


def _nearest_margins(margins):
    values, indices = margins.topk(CHECKED + 1, largest=False)
    # Preserve the full sort's ordering and membership when any selected margin is tied.
    if bool((values[:-1] == values[1:]).any()):
        return margins.argsort()[:CHECKED]
    return indices[:CHECKED]


def _check_shipped(latents, values, tested, rows, g, numerator, energy, rho):
    """The shipped mu^2 lies in the Bernstein interval of E[x sign G] = ``numerator``, E x^2 = ``energy`` for
    |x| <= |latents[0]| + 1, truncated at CUT (with its bias); the covariance prediction (2/pi) rho^2 does not.

    Bernstein covers the ideal variables (exact activations of the float64 draws). float64: activation p is within
    ACTIVATION_ULPS UNIT (|v_p| + |latent_p|) (absolute near underflow, as torch's ndtr is), checked against mpmath
    (``rows(i)``) on the CHECKED draws of smallest margin |G| / sum |g_p| (|v_p| + |latent_p|), the only ones near a
    flip, and on CHECKED random draws; with the four-term sum's gamma_4, no draw whose |G| exceeds 4 ACTIVATION_ULPS
    UNIT sum |g_p| (|v_p| + |latent_p|) (all of them) has a sign other than the ideal one. The two means of DRAWS terms
    move by at most gamma_DRAWS + 3 ACTIVATION_ULPS UNIT times the means of 2 (|latent_0| + 1) and its square (the
    activation bound there sample-checked, not proved), and the final squares and quotient by four roundings."""
    assert bool((tested.abs() <= latents[0].abs() + 1).all())
    coefficients = torch.tensor(g, dtype=torch.float64)[:, None]
    gradient = (coefficients.T @ values)[0]
    scale = (coefficients.abs().T @ (values.abs() + latents.abs()))[0]
    assert bool((gradient.abs() > 4 * ACTIVATION_ULPS * float(UNIT) * scale).all())
    nearest = _nearest_margins(gradient.abs() / scale)
    sample = torch.randperm(DRAWS, generator=torch.Generator().manual_seed(1))[:CHECKED]
    for i in torch.cat((nearest, sample)).tolist():
        for value, latent, exact in zip(values[:, i].tolist(), latents[:, i].tolist(), rows(i)):
            assert abs(value - exact) <= ACTIVATION_ULPS * UNIT * (abs(exact) + abs(latent))
    shipped = float(probes.optimizer_response_fraction(
        [(values, coefficients, tested[None])], SIGN, betas=(0.0, 0.0), eps=0.0))
    rounding = DRAWS * UNIT / (1 - DRAWS * UNIT) + 3 * ACTIVATION_ULPS * UNIT
    pdf, tail = mp.npdf(CUT), mp.ncdf(-CUT)
    a_lo, a_hi = _ends(_pm(numerator, _bernstein(_ends(energy)[1], 2 * (CUT + 1)) + 2 * pdf + 2 * tail
                           + rounding * float(2 * (latents[0].abs() + 1).mean())))
    b_lo, b_hi = _ends(_pm(energy, _bernstein(10 + 12 * mp.sqrt(2 / mp.pi), (CUT + 1) ** 2)
                           + 2 * (CUT * pdf + tail) + 4 * pdf + 2 * tail
                           + rounding * float(4 * (latents[0].abs() + 1).square().mean())))
    assert b_lo > 0
    lo = (0 if a_lo <= 0 <= a_hi else min(a_lo ** 2, a_hi ** 2) / b_hi) * (1 - UNIT) ** 4
    hi = max(a_lo ** 2, a_hi ** 2) / b_lo * (1 + UNIT) ** 4
    assert lo <= shipped <= hi
    r_lo, r_hi = sorted(abs(e) for e in _ends(rho))
    assert 2 / mp.pi * r_hi ** 2 < lo or 2 / mp.pi * r_lo ** 2 > hi


def _draws(rows):
    return torch.randn(rows, DRAWS, generator=torch.Generator().manual_seed(0), dtype=torch.float64)


def test_independent_tanh_positions_have_covariance_peff_five_and_vanishing_sign_response():
    """(11)-(12): x_p = tanh(s Z_p), Z_1, Z_2 independent, G = x_1 + 2 x_2: covariance P_eff = 5 for every s (the
    covariance is q I), while s mu_s lies in [sqrt(2/pi) (1 - L^2 / 6 s^2) F(tanh c) 2 Phi(-c/s), sqrt(2/pi) L],
    L = artanh(1/2), F(u) = u artanh(u/2), c = log(s) / 2 (from 2 Phi(y) - 1 in [sqrt(2/pi)(y - y^3/6),
    sqrt(2/pi) y], Jensen and F increasing): mu_s -> 0 against the Gaussian reading's mu^2 = (2/pi)/5."""
    big_l = mp.atanh(mp.mpf(1) / 2)
    identity = [[_iv(1), _iv(0)], [_iv(0), _iv(1)]]
    assert 5 in _probe(identity, (1.0, 2.0)) ** -2
    z1, z2 = _draws(2)
    for s in (100, 400, 1600):
        points = (-mp.mpf(8) / s, 0, mp.mpf(8) / s)
        q = _expect(lambda z: mp.tanh(s * z) ** 2, points)
        numerator = _expect(lambda z: abs(mp.tanh(s * z)) * (2 * mp.ncdf(mp.atanh(abs(mp.tanh(s * z)) / 2) / s) - 1),
                            points)
        c = mp.log(s) / 2
        lower = (mp.sqrt(2 / mp.pi) * (1 - big_l ** 2 / (6 * s * s)) * mp.tanh(c) * mp.atanh(mp.tanh(c) / 2)
                 * 2 * mp.ncdf(-c / s))
        assert _meets(s * numerator / mp.iv.sqrt(q), lower, mp.sqrt(2 / mp.pi) * big_l)
        t1, t2 = torch.tanh(s * z1), torch.tanh(s * z2)
        rows = lambda i: [mp.tanh(s * mp.mpf(z1[i].item())), mp.tanh(s * mp.mpf(z2[i].item()))]
        _check_shipped(torch.stack((z1, z2)), torch.stack((t1, t2)), t1, rows, (1.0, 2.0), numerator, q,
                       1 / mp.iv.sqrt(5))


# Upper, valid on u >= 0: (p_hi - tanh)' = tanh^2 - u^2 + 2u^4/3 >= 0, by tanh >= u - u^3/3 (whose derivative gap is
# u^2 - tanh^2 >= 0) where u^2 <= 3/2 and as the right side is negative beyond.
TANH_HI = [Fraction(c) for c in (0, 1, 0, Fraction(-1, 3), 0, Fraction(2, 15))]
# Lower, valid on u >= 0: (tanh - p_lo)' = u^2 - 2u^4/3 + 17u^6/45 - tanh^2 >= 0, by tanh <= p_hi with p_hi^2 below that
# polynomial where u^2 <= 5, and tanh^2 <= 1 below it beyond (it is increasing, 35.6 at u^2 = 5); p_lo > 0 on [0, 3/2].
TANH_LO = TANH_HI + [Fraction(0), Fraction(-17, 315)]
TANH_LO_POSITIVE = 1.5


def _power(poly, m):
    out = [Fraction(1)]
    for _ in range(m):
        out = [sum(out[i] * poly[j - i] for i in range(len(out)) if 0 <= j - i < len(poly))
               for j in range(len(out) + len(poly) - 1)]
    return out


def _tail(poly, eps, lo, hi=mp.inf):
    """2 int_lo^hi poly(eps x) phi(x) dx (0 <= lo <= hi), exactly by int_z^inf x^j phi's recursion."""
    def moments(z):
        out = [mp.ncdf(-z), mp.npdf(z)]
        for j in range(2, len(poly)):
            out.append((0 if z == mp.inf else z ** (j - 1) * mp.npdf(z)) + (j - 1) * out[j - 2])
        return out
    return 2 * sum(mp.mpf(c.numerator) / c.denominator * eps ** j * (a - b)
                   for j, (c, a, b) in enumerate(zip(poly, moments(lo), moments(hi))))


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


@cache
def _tanh_moments(eps):
    """The latent law depends only on eps. Each k still has its own sign cut and response."""
    def tanh(x, c=1):
        return mp.tanh(c * eps * x)
    terms = (lambda x: tanh(x) ** 2, lambda x: tanh(x) * tanh(x, 2), lambda x: tanh(x, 2) ** 2)
    cov = tuple(_expect(f) for f in terms)
    return cov, _expect(lambda x: abs(tanh(x)))


@pytest.mark.parametrize("k", [3.0, 2.0, 2 * math.log(2)])
def test_shared_latent_tanh_family_separates_response_from_covariance(k):
    """(8)-(10): latent inputs (eps Z, 2 eps Z), g = (2 k eps^2 - 2, 1), tested x = tanh(eps Z). The exact response
    (10) and the signed covariance fraction (shipped probe) lie in `_shared_bounds` (at the float g the probe gets),
    whose ends are the limits sqrt(2/pi)(1 - 2 e^(-k/2)) and (k - 3)/sqrt((k - 3)^2 + 6) (at k = 3 the fraction over
    eps^2, 29/sqrt 6) plus O(eps^2): the tanh polynomials agree with tanh through u^5, so each moment bound is its
    Gaussian moment times 1 + O(eps^2), and the cut bounds are sqrt k + O(eps^2) (a stated derivation; the test
    checks the bounds at each eps, not their rate). Ratio 0 (k = 2 log 2), infinity (k = 3) and the wrong sign
    (2 log 2 < k < 3)."""
    (z,) = _draws(1)
    for eps in (0.08, 0.04, 0.02):
        g = (2 * k * eps ** 2 - 2, 1.0)
        k_g = (mp.mpf(g[0]) + 2) / (2 * mp.mpf(eps) ** 2)      # the k of the rounded g
        bounds = _shared_bounds(eps, k_g)
        cov, absolute = _tanh_moments(eps)
        signed = _probe([[cov[0], cov[1]], [cov[1], cov[2]]], g)
        cut = mp.atanh(mp.sqrt(k_g * eps ** 2 / (1 - k_g * eps ** 2))) / eps
        numerator = (absolute - _expect(lambda x: 2 * mp.tanh(eps * abs(x)) * (abs(x) > cut), (-cut, 0, cut))) / eps
        energy = cov[0] / eps ** 2
        (mu_lo, mu_hi), signed_bounds = bounds
        assert mu_lo > 0 and _meets(numerator / mp.iv.sqrt(energy), mu_lo, mu_hi)
        assert _meets(signed, *signed_bounds)
        if 2 * math.log(2) < k < 3:
            assert signed_bounds[1] < 0
        t = torch.tanh(eps * z)
        rows = lambda i: [mp.tanh(c * eps * mp.mpf(z[i].item())) for c in (1, 2)]
        _check_shipped(torch.stack((z, z)), torch.stack((t, torch.tanh(2 * eps * z))), t / eps, rows, g, numerator,
                       energy, signed)


def test_independent_rademacher_terms_cancel_on_half_the_draws():
    """c = 0, n = 2, P_eff = infinity: the shipped sign step's update and the tested inputs are independent
    Rademacher, every draw equally likely. The shipped per-draw ratio is exactly 0 on half of them (no every-draw
    fraction) and |x . u| / sqrt(2) = sqrt 2 on the rest (to its three float64 roundings: sqrt, reciprocal, product),
    so its mean square is 1 (E y^2 = n, the prediction at P_eff = infinity); the shipped response averages
    (x . u / n)^2 to exactly 1/n."""
    draws = [torch.tensor(v, dtype=torch.float64) for v in itertools.product((-1.0, 1.0), repeat=2)]
    updates = [SIGN.execute(gradient[None, :], {}, 1, (0.0, 0.0), 0.0) for gradient in draws]
    ratios = torch.stack([probes.tested_use_noncancellation(u, x, math.inf) for u in updates for x in draws])
    assert int((ratios == 0).sum()) == len(ratios) // 2
    for r in ratios[ratios != 0].tolist():
        assert abs(r - mp.sqrt(2)) <= 3 * UNIT * mp.sqrt(2) / (1 - 3 * UNIT)
    one = torch.ones(1, 1, dtype=torch.float64)
    states = [(gradient[None, :], one, x[None, :]) for gradient in draws for x in draws]
    assert float(probes.optimizer_response_fraction(states, SIGN, betas=(0.0, 0.0), eps=0.0)) == 0.5


# ReLU and exact-GELU families (P41 open answer §§3-4): latent positions (Z, -Z, W, -W), Z, W independent N(0, 1),
# gradient G = g_1 act(Z) + g_2 act(-Z) + g_3 act(W) + g_4 act(-W), g = (g_1, g_2, -k, -k), tested input act(Z) raw or
# centred (at a float c). ReLU's moments are exact: m = 1/sqrt(2 pi), q = 1/2, sigma^2 = q - m^2, Cov = -m^2.
A_COEF, K_COEF = math.pi - 1, math.pi / 2


def _relu_moments():
    m = mp.iv.mpf(1) / mp.iv.sqrt(2 * mp.iv.pi)
    return {"m": m, "q": _iv(0.5), "var": 0.5 - m ** 2, "cross": -m ** 2}


def _sigma():
    return mp.sqrt((mp.pi - 1) / (2 * mp.pi))


def _relu(z):
    return max(z, 0)


def _gelu(s):
    """The scaled exact GELU f_s(z) = gelu(s z) / s = z Phi(s z)."""
    return lambda z: z * mp.ncdf(s * z)


@cache
def _gelu_moments(s):
    """At the module's fixed precision the three gradient choices integrate the same activation law."""
    act = _gelu(s)
    points = (-mp.mpf(8) / s, 0, mp.mpf(8) / s)
    m = _expect(act, points)
    q = _expect(lambda z: act(z) ** 2, points)
    cross = _expect(lambda z: act(z) * act(-z), points) - m ** 2
    return points, {"m": m, "q": q, "var": q - m ** 2, "cross": cross}


def _covariance(moments, g):
    """The probe's centred signed fraction (`_probe`)."""
    block = [[moments["var"], moments["cross"]], [moments["cross"], moments["var"]]]
    zero = _iv(0)
    return _probe([[block[p % 2][q % 2] if p // 2 == q // 2 else zero for q in range(4)] for p in range(4)], g)


def _gradient_variance(moments, g):
    var, cross = moments["var"], moments["cross"]
    g = [mp.iv.mpf(c) for c in g]
    return (g[0] ** 2 + g[1] ** 2) * var + 2 * g[0] * g[1] * cross + 2 * g[2] ** 2 * (var + cross)


def _response(act, g, inverse, points):
    """E[act(Z) sign G] and E[sign G], by conditioning on Z: given Z the W part -k e(W), e(w) = act(w) + act(-w), is
    below psi(Z) = g_1 act(Z) + g_2 act(-Z) with probability 2 Phi(r(psi / k)) - 1, r the inverse of e on [0, inf)."""
    k = -mp.mpf(g[2])

    @functools.cache     # the two integrals share nodes and the bracketed inverse at each one
    def h(z):
        psi = g[0] * act(z) + g[1] * act(-z)
        return -1 if psi <= 0 else 4 * mp.ncdf(inverse(psi / k)) - 3

    return _expect(lambda z: act(z) * h(z), points), _expect(h, points)


def _tested(response, moments, centre):
    """E[x sign G] and E x^2 for x = act(Z) - centre."""
    signed, sign = response
    return signed - centre * sign, moments["q"] - 2 * centre * moments["m"] + centre ** 2


def _relu_response(g, centred):
    """(24) / (25) and (31) / (32): the exact ReLU response for g = (g_1, g_2, -k, -k)."""
    g1, g2, k = mp.mpf(g[0]), mp.mpf(g[1]), -mp.mpf(g[2])
    ratio = 2 * g1 / mp.sqrt(g1 ** 2 + k ** 2)
    if not centred:
        return (ratio - 1) / mp.sqrt(mp.pi)
    return (ratio - 2 / mp.pi * (mp.atan(g1 / k) + mp.atan(g2 / k))) / mp.sqrt(mp.pi - 1)


def _lower(k):
    return (1.0, 2 * k - 1, -k, -k)    # exact in float64 for k in [sqrt 3, 2]


def _relu_root(centred):
    """k of zero ReLU response for the lower family: sqrt 3 raw (exact); centred, the root of (32) on [sqrt 3, 2],
    bisected in mp and rounded to float (the response is then evaluated at that float k)."""
    if not centred:
        return math.sqrt(3)
    f = lambda k: _relu_response(_lower(k), True)
    lo, hi = mp.sqrt(3), mp.mpf(2)
    assert f(lo) > 0 > f(hi)
    for _ in range(140):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if f(mid) > 0 else (lo, mid)
    return float((lo + hi) / 2)


def _relu_draws(act, exact, centre):
    z, w = _draws(2)
    a = act(z)
    rows = lambda i: [exact(sign * mp.mpf(v[i].item())) for v in (z, w) for sign in (1, -1)]
    return torch.stack((z, z, w, w)), torch.stack((a, act(-z), act(w), act(-w))), a - centre, rows


def _torch_relu(z):
    return z.clamp(min=0)


@pytest.mark.parametrize("centred", [False, True])
def test_relu_upper_family_covariance_vanishes_while_the_response_does_not(centred):
    """(20)-(28): g_t = (1 + t, a - t, -k, -k): rho_t = t / (2 sigma sqrt Q_t) (shipped probe, up to the float
    coefficients' unit-vector perturbation 2 sigma sum |dg| / sqrt Q_t) while the response is (24) / (25) (checked by
    quadrature) and tends to L_0 / sqrt(pi) (raw) or M_c >= L_0 / sqrt(pi - 1) (centred), with
    L_0 = 2 / sqrt(1 + pi^2/4) - 1 > 0: mu / rho = 2 sigma sqrt(Q_t) mu_t / t diverges."""
    l0 = 2 / mp.sqrt(1 + mp.pi ** 2 / 4) - 1
    a, k = mp.pi - 1, mp.pi / 2
    limit = _relu_response((1.0, a, -k, -k), centred)
    assert limit >= l0 / mp.sqrt(mp.pi - 1 if centred else mp.pi) > 0
    if not centred:
        assert abs(limit - l0 / mp.sqrt(mp.pi)) <= SLACK
    q0 = 3 * mp.pi ** 2 / 4 - 2 * mp.pi + 1
    centre = float(_relu_moments()["m"].mid) if centred else 0.0
    for t in (1e-2, 1e-3, 1e-4):
        g = (1 + t, A_COEF - t, -K_COEF, -K_COEF)
        rho = _covariance(_relu_moments(), g)
        q_t = q0 + (1 - a) * t + t * t
        shift = 2 * _sigma() * sum(abs(mp.mpf(f) - e) for f, e in zip(g, (1 + mp.mpf(t), a - t, -k, -k))) / mp.sqrt(q_t)
        paper = t / (2 * _sigma() * mp.sqrt(q_t))
        assert _meets(rho, paper - shift, paper + shift)
        response = _response(_relu, g, lambda y: y, (0,))
        exact = _tested(response, _relu_moments(), _relu_moments()["m"] if centred else 0)
        assert _meets(exact[0] / mp.iv.sqrt(exact[1]), *[_relu_response(g, centred)] * 2)
        _check_shipped(*_relu_draws(_torch_relu, _relu, centre), g, *_tested(response, _relu_moments(), centre), rho)


@pytest.mark.parametrize("centred", [False, True])
def test_relu_lower_family_has_zero_response_and_positive_covariance(centred):
    """(29)-(33): g = (1, 2k - 1, -k, -k) at the k of zero response keeps |pi - 2k| / (2 pi sigma sqrt Q^(k)) > 0."""
    k = _relu_root(centred)
    g = _lower(k)
    centre = float(_relu_moments()["m"].mid) if centred else 0.0
    response = _response(_relu, g, lambda y: y, (0,))
    exact = _tested(response, _relu_moments(), _relu_moments()["m"] if centred else 0)
    assert _meets(exact[0] / mp.iv.sqrt(exact[1]), *[_relu_response(g, centred)] * 2)
    kk = mp.mpf(k)
    q_k = 3 * kk ** 2 - 2 * kk + 1 - 4 * kk ** 2 / mp.pi
    assert _meets(_gradient_variance(_relu_moments(), g), q_k, q_k)
    rho = _covariance(_relu_moments(), g)
    assert _meets(abs(rho), *[abs(mp.pi - 2 * kk) / (2 * mp.pi * _sigma() * mp.sqrt(q_k))] * 2)
    assert _ends(abs(rho))[0] >= (2 * mp.sqrt(3) - mp.pi) / (6 * mp.pi * _sigma())
    _check_shipped(*_relu_draws(_torch_relu, _relu, centre), g, *_tested(response, _relu_moments(), centre), rho)


GELU_SIZES = (512, 2048, 8192)


def _gelu_inverse(s):
    """r_s(y): Newton on e_s(w) = w (2 Phi(s w) - 1), bracketed to RESIDUE max(1, w) by a sign change: the response
    integrand moves by at most 4 phi(0) RESIDUE (|Z| + Z^2) phi(Z), far inside QUAD_BUDGET."""
    e = lambda w: w * (2 * mp.ncdf(s * w) - 1)

    def inverse(y):
        w = max(y, mp.sqrt(y / (s * mp.sqrt(2 / mp.pi))))
        for _ in range(200):
            step = (e(w) - y) / (2 * mp.ncdf(s * w) - 1 + 2 * s * w * mp.npdf(s * w))
            w -= step
            if abs(step) < RESIDUE * max(1, w) / 10:
                break
        assert e(max(w - RESIDUE * max(1, w), 0)) < y < e(w + RESIDUE * max(1, w))
        return w

    return inverse


RESIDUE = mp.mpf(10) ** -32


def _gelu_case(s, g, centred):
    """Moments, response and probe fraction of f_s, and the (35) bounds on their distance from ReLU at the same g
    (`test_exact_gelu_lower_family_response_vanishes_while_covariance_does_not`)."""
    act = _gelu(s)
    points, moments = _gelu_moments(s)
    kink = mp.findroot(lambda u: g[0] * mp.ncdf(u) - g[1] * mp.ncdf(-u), 0) / s     # psi's zero: h ~ sqrt(psi)
    response = _response(act, g, _gelu_inverse(s), (*points, kink))
    exact = _tested(response, moments, moments["m"] if centred else 0)
    mu = exact[0] / mp.iv.sqrt(exact[1])
    eta = 1 / (s * mp.sqrt(2 * mp.pi))
    delta = eta * sum(abs(mp.mpf(c)) for c in g)
    nu = _sigma() if centred else mp.sqrt(mp.mpf(1) / 2)
    mu_bound = 2 * eta / (nu - eta) + 8 * delta * mp.npdf(0) / -mp.mpf(g[2])
    rho_bound = 2 * eta / _sigma() + 2 * delta / mp.sqrt(_ends(_gradient_variance(_relu_moments(), g))[0])
    centre = float(moments["m"].mid) if centred else 0.0
    torch_act = lambda z: z * torch.special.ndtr(s * z)
    shipped = (*_relu_draws(torch_act, act, centre), g, *_tested(response, moments, centre))
    return moments, _covariance(moments, g), mu, mu_bound, rho_bound, shipped


def test_exact_gelu_upper_family_covariance_vanishes_while_the_response_tends_to_relus():
    """(36)-(42): g_s = (1 + s^-1/2, a - s^-1/2, -k, -k): the covariance coefficient obeys (38)-(39),
    s^-1/2 / (4 sigma_s) <= c_s <= 3 s^-1/2 / (4 sigma_s) (the float a's |da| m^2 is inside the margin), so
    rho_s -> 0, while mu_c,s stays within the (35) bound of ReLU's (25) at the same g, which tends to M_c > 0."""
    for s in GELU_SIZES:
        g = (1 + s ** -0.5, A_COEF - s ** -0.5, -K_COEF, -K_COEF)
        moments, rho, mu, mu_bound, _, shipped = _gelu_case(s, g, centred=True)
        coefficient = rho * mp.iv.sqrt(_gradient_variance(moments, g))
        sigma_s = mp.iv.sqrt(moments["var"])
        lo, hi = _ends(coefficient * sigma_s * mp.sqrt(s))
        assert mp.mpf(1) / 4 <= lo and hi <= mp.mpf(3) / 4
        relu = _relu_response(g, centred=True)
        assert _meets(mu, relu - mu_bound, relu + mu_bound)
        assert relu - mu_bound > 0
        _check_shipped(*shipped, rho)
        del shipped


@pytest.mark.parametrize("centred", [False, True])
def test_exact_gelu_lower_family_response_vanishes_while_covariance_does_not(centred):
    """(46)-(47): g = (1, 2k - 1, -k, -k) at ReLU's zero-response k: mu_s and rho_s stay within the (35) bounds, which
    vanish like 1/s, of ReLU's 0 and |pi - 2k| / (2 pi sigma sqrt Q^(k)) > 0. With |f_s - z_+| <= eta = 1/(s sqrt(2 pi))
    and |G_s - G_relu| <= delta = eta sum |g|: mu_s - mu_relu = E[(x_s - x_relu) sign G_s] + E[x_relu (sign G_s -
    sign G_relu)], at most ||x_s - x_relu||_2 <= 2 eta / (nu - eta) plus 2 E|x_relu| (<= 2, x_relu of unit norm) times
    P(|G_relu| <= delta | Z) <= 4 delta phi(0) / k; |rho - rho_relu| <= 2 eta / sigma + 2 delta / sqrt(Q_relu) (unit
    vectors)."""
    k = _relu_root(centred)
    g = _lower(k)
    rho_relu = abs(_covariance(_relu_moments(), g))
    for s in GELU_SIZES:
        _, rho, mu, mu_bound, rho_bound, shipped = _gelu_case(s, g, centred)
        relu = _relu_response(g, centred)
        assert _meets(mu, relu - mu_bound, relu + mu_bound)
        lo, hi = _ends(rho_relu)
        assert _meets(abs(rho), lo - rho_bound, hi + rho_bound)
        assert lo - rho_bound > 0
        _check_shipped(*shipped, rho)
        del shipped

"""`tp.row0`'s certified quadrature of the delta rule's position-0 row against the refereed 30-digit fixtures
(`pro_answers/verify/row0_r2.md` E4; law d_k = 8, beta = 0.7, u = 1.3, eta = 1/2; the pair's second channel beta 0.5,
u 0.8): each value within the quadrature's own bound, the bound itself small; the independent sign row against its
betainc closed form; and controls that fire (the eps -> 0 limit as the value, a dropped sqrt-kink breakpoint, sigma_v
in place of a random U)."""
import math

import mpmath as mp
import numpy as np
import pytest
from scipy.special import roots_genlaguerre

from tensor_engine.errors import KernelRefused
from tensor_engine.tp import row0
from tensor_engine.tp.row0 import Angle, kernel, value_moment
from tensor_engine.tp.taylor import Iv, Segment, integrate, real

LAW, SECOND = Angle(8, 0.7), Angle(8, 0.5)
U, U2, ETA = 1.3, 0.8, 0.5
GAUSS = real(math.sqrt(2 / math.pi))
# a bound meaningful against the fixtures' digits: at most this relative (F_eps - F_0 is a difference of O(1) masses,
# its float64 rounding ~1e-15 absolute)
CLOSE = {"Q": 1e-9, "mu": 1e-9, "T": 1e-9, "dF": 1e-6}


def _fixture(found, name, eps):
    value, bound = found
    reference = FIXTURES[name][eps]
    assert abs(value - reference) <= bound, (value, reference, bound)
    assert bound <= CLOSE[name] * abs(reference), bound


def _atan_gain(eps, sigma_b, rel=1e-12):
    """mu_eps = E_(a, b) E_s[sign(a) K sign(b + a K)], a ~ N(0, 1), b ~ N(0, sigma_b^2): the (a, b) average first,
    1 - (2 / pi) atan(sigma_b / K) (the referee's H(1 / K))."""
    def f(s):
        k = kernel(s, eps, U)
        x = k.recip() * sigma_b
        angle = x.compose(x[0].monotone(np.arctan), lambda y: (y * y + 1).recip())
        return LAW.density(s) * k * (1 - angle * real(2 / math.pi)) * 2.0
    points = sorted({0.0, LAW.beta, *row0._scales(eps, U, LAW.beta)})
    return integrate([Segment(f, lo, hi, (False, hi == LAW.beta)) for lo, hi in zip(points[:-1], points[1:])], rel)


def _goodwin_staton(delta):
    """J(delta) = E 1 / (|Z| + delta)."""
    z = delta / mp.sqrt(2)
    return mp.sqrt(2 / mp.pi) * mp.exp(-z * z) * (mp.pi / 2 * mp.erfi(z) - mp.ei(z * z) / 2)


def _damped_curvature(eps, sigma_a, sigma_b, rho):
    """Q_eps = E_(a, b) E_s[K^2 psi(b + a K)^2], psi damped: the (a, b) average first, 1 - D0(v(K)) (P103 (12)),
    D0 = 2 d J - c d + d^2 - d^3 J at d = eta / v, J from J' = 1 - d J - c / d."""
    value = row0._mp(_goodwin_staton)

    def f(s):
        k = kernel(s, eps, U)
        v = (k * k * sigma_a ** 2 + k * (2 * rho * sigma_a * sigma_b) + sigma_b ** 2).sqrt()
        d = v.recip() * ETA
        j = d.solve(d[0].monotone(value, increasing=False), lambda x, y: 1 - x * y - x.recip() * GAUSS)
        deficit = d * j * 2.0 - d * GAUSS + d * d - d.ipow(3) * j
        return LAW.density(s) * k * k * (1 - deficit) * 2.0
    points = sorted({0.0, LAW.beta, *row0._scales(eps, U, LAW.beta)})
    return integrate([Segment(f, lo, hi, (False, hi == LAW.beta)) for lo, hi in zip(points[:-1], points[1:])])


FIXTURES = {     # E4: eps -> reference
    "Q": {1e-6: 1490.79832929589582, 1e-10: 150330.718723989042},
    "mu": {1e-6: 2.53049867204249476, 1e-10: 2.55144757558873947},
    "dF": {1e-6: 2.75770306751e-5, 1e-10: 4.59001270421e-9},
    "T": {1e-6: 2.53782658966140424, 1e-10: 2.55232174669121132},
}
PAIR = ((LAW, U), (SECOND, U2), (1.0, -0.6))
_P0 = tuple(float(law.p0.lo + law.p0.hi) / 2 for law in (LAW, SECOND))


@pytest.mark.parametrize("eps", [1e-6, 1e-10])
def test_the_curvature_fixture_within_its_bound(eps):
    _fixture(_damped_curvature(eps, 1.0, 0.7, 0.3), "Q", eps)


@pytest.mark.parametrize("eps", [1e-6, 1e-10])
def test_the_gain_fixture_within_its_bound(eps):
    _fixture(_atan_gain(eps, 0.8), "mu", eps)


@pytest.mark.parametrize("eps", [1e-6, 1e-10])
def test_the_pair_fixtures_within_their_bounds(eps):
    _fixture(row0.pair(*PAIR, eps, limit=True), "dF", eps)
    _fixture(row0.pair(*PAIR, eps, coincident=True), "T", eps)


def _f_sign(eps, a, b):
    """P85 (3.1): sign(b) + 2 sign(a) Pr(|s| < R_eps), R_eps where a K = -b (betainc)."""
    if a * b > 0:
        return math.copysign(1.0, b)
    radius = (row0.switch(eps, U, Iv(-b) / a) or (0.0,))[0]      # its enclosure is within a few ulps
    with mp.workdps(30):
        mass = mp.betainc(0.5, 3.5, 0, min(radius / LAW.beta, 1) ** 2, regularized=True)
    return math.copysign(1.0, b) + 2 * math.copysign(1.0, a) * float(mass)


@pytest.mark.parametrize("eps", [1e-4, 1e-6, 1e-8, 1e-10])
@pytest.mark.parametrize("a, b", [(1.5, -0.4), (-0.3, 2.0), (0.8, 0.5)])
def test_the_independent_sign_row_matches_its_closed_form(eps, a, b):
    value, bound = row0.independent(LAW, eps, U, a, b, "sign")
    assert abs(value - _f_sign(eps, a, b)) <= bound + 4 * np.finfo(float).eps


def test_the_damped_row_is_the_sign_row_averaged_over_its_noise():
    """Damped Adam's step is sign descent under noise (P85 (3.12)): t / (|t| + eta) = E sign(t + N), N of density
    w(n) = eta / (2 (eta + |n|)^2); so the damped independent row is the betainc closed form averaged over N. With
    a > 0 > b: sign(b + n) = 1 for n > -b, -1 beyond |b + n| = a / sqrt(eps) (no switch), int_c^inf w = eta / (2 (eta
    + c)); between, mpmath's quadrature (its error estimate added to the bound), breakpoints at the switch's
    saturation and w's kink."""
    eps, a, b = 1e-6, 1.5, -0.4
    value, bound = row0.independent(LAW, eps, U, a, b, "damped", ETA)
    edge = a / math.sqrt(eps)
    saturated = -a * eps / (U * LAW.beta ** 2 + eps) ** 1.5     # b + n above it: the switch radius covers the support
    with mp.workdps(25):
        middle, error = mp.quad(lambda n: ETA / (2 * (ETA + abs(n)) ** 2) * _f_sign(eps, a, b + float(n)),
                                sorted([-b - edge, -b - 100, -b - 10, -b - 1, -b + saturated, 0.0, -b]), error=True)
    reference = ETA / (2 * (ETA - b)) - ETA / (2 * (ETA + edge + b)) + float(middle)
    assert abs(value - reference) <= bound + 10 * float(error) + 4 * np.finfo(float).eps, (value, reference, bound)


def _gamma_hat():
    """Gamma = -2 p0 E[sign(a) |b / a|^(2/3) 1{ab < 0}] / sqrt(u) of the gain (P104 (2.15)) for a ~ N(0, 1), b ~
    N(0, sigma_b^2) independent, per unit sigma_b^(2/3): E|Z|^(2/3) E|Z|^(-2/3) / 2."""
    moment = lambda q: 2 ** (q / 2) * math.gamma((q + 1) / 2) / math.sqrt(math.pi)  # noqa: E731
    return -2 * _P0[0] / math.sqrt(U) * moment(2 / 3) * moment(-2 / 3) / 2


def test_the_limit_is_not_the_value():
    """The eps -> 0 limit mu_0 = 2 p0 / sqrt(u) misses mu_eps by the derivation's Gamma eps^(1/3) (at the fixture,
    sigma_b = 0.8: 4.2% at 1e-4, 0.87% at 1e-6); at sigma_b where the prediction exceeds 1% at eps = 1e-7, the measured
    miss does too, far outside the quadrature's bound."""
    mu0 = 2 * _P0[0] / math.sqrt(U)
    for eps in (1e-4, 1e-6, 1e-8):
        value, bound = _atan_gain(eps, 0.8)
        predicted = abs(_gamma_hat()) * 0.8 ** (2 / 3) * eps ** (1 / 3)
        assert abs(abs(mu0 - value) / predicted - 1) < 0.05, (eps, mu0 - value, predicted)
    sigma_b = (0.015 * mu0 / (abs(_gamma_hat()) * 1e-7 ** (1 / 3))) ** 1.5    # predicted miss 1.5% at 1e-7
    for eps in (1e-6, 1e-7):
        value, bound = _atan_gain(eps, sigma_b)
        assert abs(mu0 - value) / value > 0.01 and abs(mu0 - value) > 1e6 * bound, (eps, value, bound)


def test_the_sign_pair_resolves_its_eps_coefficient_and_refuses_without_the_sqrt_kink(monkeypatch):
    """F_eps - F_0 = A eps log(1/eps) + B eps + o(eps) (P105 (3.5)-(3.9), A closed form, B = 0.0923515493482 from the
    fixture log): the quadrature reads B to its bound; dropping the sqrt-kink breakpoint s_1 (the referee's 0.4-0.9%
    error in B with an uncertified rule) leaves a piece the certified rule cannot bound: refused, never silent."""
    third = 1 / 3
    a1, a2 = PAIR[2]
    A = 2 * _P0[0] * _P0[1] / math.sqrt(U * U2) * ((abs(a1) / abs(a2)) ** third - (abs(a2) / abs(a1)) ** third)
    eps = 1e-10
    value, bound = row0.pair(*PAIR, eps, limit=True)
    b = (value - A * eps * math.log(1 / eps)) / eps
    assert abs(b - 0.0923515493482) <= bound / eps + 1e-9, (b, bound / eps)
    kinks = row0._kinks
    monkeypatch.setattr(row0, "_kinks", lambda law, u, edge, r, e: kinks(law, u, edge, r, e)[1:])
    with pytest.raises(KernelRefused):
        row0.pair(*PAIR, eps, limit=True)


def test_sigma_v_in_place_of_a_random_u_overstates_the_coincident_sgd_coefficient():
    """The coincident SGD gain per head reads (c . v)^2 int p K_U^2 (P85 (8.10)): over v ~ N(0, I_8), E[(c . v)^2 X(U)]
    = |c|^2 E[U X(U)]; X ~ U^(-1/2), so plugging U = sigma_v^2 = 1 overstates by 1 / E[U^(1/2)] - 1 = 3.2%."""
    eps, dv = 1e-6, 8
    nu = dv / 2
    nodes, weights = roots_genlaguerre(12, nu)       # weight x^nu e^-x: U = x / nu, density nu^nu U^(nu-1) e^-nu U
    random = sum(w * row0.curvature(LAW, eps, x / nu, 0.0, 1.0, "id", rel=1e-10)[0]
                 for x, w in zip(nodes, weights)) / math.gamma(nu) / nu
    plugged = row0.curvature(LAW, eps, 1.0, 0.0, 1.0, "id")[0]
    expected = 1 / value_moment(dv, 0.5)
    assert abs(plugged / random / expected - 1) < 2e-3, (plugged / random, expected)
    assert 0.03 < expected - 1 < 0.034


def test_equal_channels_leave_the_pair_at_its_limit():
    """|a_1| = |a_2| on one law (r = 1): t = u s_1^2, the sqrt kink at s_1 = 0, graded there; F_eps = F_0 exactly
    (P105 (3.1))."""
    value, bound = row0.pair((LAW, U), (LAW, U), (1.0, -1.0), 1e-6, limit=True)
    assert abs(value) <= bound <= 1e-14, (value, bound)


def test_p0_encloses_the_gamma_ratio_at_large_dk():
    """p(0) = Gamma(d/2) / (sqrt pi Gamma((d - 1) / 2) beta), against mpmath at 80 digits (lgamma / exp in float64 carry
    tens of ulps there)."""
    for dk in (8, 64, 128, 4096):
        with mp.workdps(80):
            exact = mp.gamma(mp.mpf(dk) / 2) / (mp.sqrt(mp.pi) * mp.gamma(mp.mpf(dk - 1) / 2) * mp.mpf(0.7))
        p0 = Angle(dk, 0.7).p0
        assert mp.mpf(float(p0.lo)) <= exact <= mp.mpf(float(p0.hi)), dk

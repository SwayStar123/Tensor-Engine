"""Width certificates (`width_certificate`, patch: `tensor_engine/tp/width.py`) against noiseless and noisy synthetic
replicas whose limits are computed from their formulas, with the shipped `tp.kappa._particle` as the negative control."""
import math
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
from numpy.polynomial import Polynomial
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[4]))
from tensor_engine.assumptions import KAPPA_SAMPLING_NORMAL  # noqa: E402
from tensor_engine.sde import Undetermined  # noqa: E402
from tensor_engine.tp.kappa import _particle, _quantile  # noqa: E402

import width_certificate as wc  # noqa: E402

V, R = 64, 12
WIDTHS = (V // 2, V, 2 * V)
TAIL = 0.00135      # the shipped `kappa.TAIL`


def rows(f, widths, replicas=R):
    """Noiseless paired replicas of the mean X(w) = f(1 / w)."""
    return torch.tensor([[f(1 / w) for w in widths]] * replicas, dtype=torch.float64)


def cubic(eps):
    """P410's control F(x) = 1 + eps (x - 2)(x - 1)(x - 1/2), x = V t, as a polynomial in t."""
    x = Polynomial([0, V])
    return 1 + eps * (x - 2) * (x - 1) * (x - 0.5)


def covers(found, limit):
    return isinstance(found, wc.Bounded) and found.bounds[0] <= limit <= found.bounds[1]


# (i) the cubic control

def test_the_cubic_fires_the_shipped_particle_bound_and_refuses_without_a_certificate():
    """Three node values (1, 1, 1): the shipped bound is ~1e-12 against a true gap 0.2; with no certificate the
    width limit is undetermined, saying why."""
    F = cubic(0.2)
    limit, at_2v = F(0), F(1 / (2 * V))
    y = rows(F, WIDTHS) + 1e-12 * torch.randn(R, 3, generator=torch.Generator().manual_seed(0), dtype=torch.float64)
    bias, bound = _particle(y, lambda m, i: m[i], _quantile(R))
    assert bound < 1e-10 and abs(at_2v - limit) > 1e9 * bound
    found = wc.bounded(y, WIDTHS, None, TAIL)
    assert isinstance(found, Undetermined) and found.reason == wc.NO_CERTIFICATE


@pytest.mark.parametrize("eps", [0.2, -0.2])
def test_the_cubic_with_its_true_constants_contains_its_limit(eps):
    """The derived constants of the cubic, computed from its coefficients: an exact F''' collapses the set to the
    limit; |F'''| <= M_3 puts it at an endpoint (the cubic is A1's extremal); the nodewise M_X contains it."""
    F = cubic(eps)
    limit, third = F(0), F.deriv(3)(0)       # F''' is constant
    y = rows(F, WIDTHS)
    exact = wc.bounded(y, WIDTHS, wc.Derivative(3, third, third, V / 2, "the cubic's own F'''"), TAIL)
    assert exact.bounds == pytest.approx((limit, limit), abs=1e-12) and exact.value == pytest.approx(limit, abs=1e-12)
    two_sided = wc.bounded(y, WIDTHS, wc.Derivative(3, -abs(third), abs(third), V / 2, "|F'''|"), TAIL)
    assert sorted(abs(b - limit) for b in two_sided.bounds) == pytest.approx([0, 2 * abs(eps)], abs=1e-12)  # sharp
    remainder = wc.bounded(y, WIDTHS, wc.Remainder(abs(F.coef[3]), V / 2, "r = c3 / w^3"), TAIL)
    assert covers(remainder, limit)
    assert remainder.bounds[1] - remainder.bounds[0] == pytest.approx(2 * 5 * abs(F.coef[3]) / V ** 3)
    assert remainder.stated[1] is KAPPA_SAMPLING_NORMAL and "r(w)" in remainder.stated[0].statement


@pytest.mark.parametrize("extra", [V // 4, 4 * V], ids=["coarser", "finer"])
def test_a_too_small_constant_on_the_cubic_is_refuted_by_a_fourth_width(extra):
    """M_3 a tenth of the cubic's: undetectable at three widths (the wrong interval is reported), refuted by the
    order-3 divided difference once a fourth width is read."""
    F = cubic(0.2)
    false = wc.Derivative(3, -abs(F.deriv(3)(0)) / 10, abs(F.deriv(3)(0)) / 10, V / 4, "a false bound")
    assert not covers(wc.bounded(rows(F, WIDTHS), WIDTHS, false, TAIL), F(0))
    widths = tuple(sorted((*WIDTHS, extra)))
    found = wc.bounded(rows(F, widths), widths, false, TAIL)
    assert isinstance(found, Undetermined) and "contradicted by the widths" in found.reason
    assert "order-3 divided difference" in found.reason


def test_derived_signs_and_curvature_variation_are_refuted_on_the_cubic_by_a_finer_width():
    """The cubic's F'' changes sign: a zero-width bracket from (1, 1, 1) is all three widths can say under the sign
    premise F'' >= 0, F''' >= 0 or B1's; the finer width's second divided difference refutes both."""
    F = cubic(0.2)
    signs = wc.Signs(((2, 1), (3, 1)), V / 2, "false signs")
    curvature = wc.CurvatureVariation(1, 2.0, V / 2, "false variation")
    for certificate in (signs, curvature):
        assert wc.bounded(rows(F, WIDTHS), WIDTHS, certificate, TAIL).bounds == pytest.approx((1.0, 1.0))
        widths = (*WIDTHS, 4 * V)
        found = wc.bounded(rows(F, widths), widths, certificate, TAIL)
        assert isinstance(found, Undetermined) and "order-2 divided difference" in found.reason


# (ii) the Cauchy-majorant family

@pytest.mark.parametrize("pole", [24.25, 10.0])
def test_the_majorant_bound_contains_the_limit_and_is_attained_at_its_extremal(pole):
    """C / (1 - t pole) (sol's inverse-Gram toy at pole 24.25): the limit C sits at the interval's endpoint; inside
    for members of the class with alternating or smaller coefficients."""
    def extremal(t):
        return 1 / (1 - t * pole)
    found = wc.bounded(rows(extremal, WIDTHS), WIDTHS, wc.Majorant(1.0, pole, "1 / (1 - t pole)"), TAIL)
    assert min(abs(b - 1.0) for b in found.bounds) == pytest.approx(0, abs=1e-12)
    x = pole / V
    assert (found.bounds[1] - found.bounds[0]) / 2 == pytest.approx(x ** 3 / ((1 - 2 * x) * (1 - x) * (1 - x / 2)))
    for member in (lambda t: 1 / (1 + t * pole), lambda t: 0.5 / (1 - t * pole) + 0.3 * t * V):
        inside = wc.bounded(rows(member, WIDTHS), WIDTHS, wc.Majorant(1.0, pole, "class member"), TAIL)
        assert inside.bounds[0] < member(0) < inside.bounds[1]


def test_a_majorant_whose_radius_does_not_exceed_the_coarsest_node_is_refused():
    found = wc.bounded(rows(lambda t: 1 / (1 - 40 * t), WIDTHS), WIDTHS, wc.Majorant(1.0, 40.0, "pole 40"), TAIL)
    assert isinstance(found, Undetermined) and "covers widths [64, 128]" in found.reason


# (iii) P411's non-identification family

H = 1 / V
NODES = (2 * H, H, H / 2)


def family(s):
    """F_s = 1 + (s - 1) omega(t) / omega(0), omega = prod (t - t_i): node values (1, 1, 1), limit s."""
    omega = Polynomial.fromroots(NODES)
    return 1 + (s - 1) * omega / omega(0)


S = [0.2, 0.7, 0.89, 0.91, 0.97, 1.0, 1.02, 1.09, 1.11, 1.5, 3.0]     # members: |s - 1| <= 0.1


def c3(F):
    return F.deriv(3)(0) / 6


@pytest.mark.parametrize("extra", [V // 4, 4 * V], ids=["coarser", "finer"])
@pytest.mark.parametrize("s", S)
def test_on_the_non_identified_family_a_derivative_certificate_covers_its_members_and_refutes_the_rest(s, extra):
    """|F'''| <= M with M the third derivative of F_0.9 (|s - 1| <= 0.1): at three widths one interval for every s
    (the data are equal); with a fourth width a member is covered and a non-member refused."""
    M = abs(family(0.9).deriv(3)(0))
    certificate = wc.Derivative(3, -M, M, V / 4, "F_0.9's F'''")
    member = abs(family(s).deriv(3)(0)) <= M
    three = wc.bounded(rows(family(s), WIDTHS), WIDTHS, certificate, TAIL)
    assert three.bounds == pytest.approx((0.9, 1.1)) and covers(three, s) == member
    widths = tuple(sorted((*WIDTHS, extra)))
    found = wc.bounded(rows(family(s), widths), widths, certificate, TAIL)
    assert covers(found, s) if member else isinstance(found, Undetermined)


@pytest.mark.parametrize("s", S)
def test_on_the_non_identified_family_a_remainder_or_majorant_certificate_covers_members_and_refutes_far_ones(s):
    """The nodewise M_X and the majorant are sound on members; their order-3 check refutes a non-member once its
    divided difference exceeds the check's bound (between, the data are consistent with another member: no
    procedure can refuse)."""
    widths = (*WIDTHS, 4 * V)
    F, M = family(s), abs(c3(family(0.9)))
    pole = 20.0
    C = M / pole ** 3
    for certificate, member in ((wc.Remainder(M, V / 2, "F_0.9's c3"), abs(c3(F)) <= M),
                                (wc.Majorant(C, pole, "F_0.9's c3"), abs(c3(F)) <= C * pole ** 3)):
        found = wc.bounded(rows(F, widths), widths, certificate, TAIL)
        (_, _, lo, hi), = certificate.checks([1 / w for w in widths])
        refutable = not lo <= c3(F) <= hi
        assert covers(found, s) if member else (isinstance(found, Undetermined) or not refutable)
        assert isinstance(found, Undetermined) == refutable


# (iv) noisy replicas

def _noisy(truth, trials, rng, widths=WIDTHS):
    """``trials`` sets of R paired replicas: a replica draw shared by the widths plus particle noise ~ w^-1/2."""
    shared = rng.standard_normal((trials, R, 1)) * 0.05
    particle = rng.standard_normal((trials, R, len(widths))) * 0.05 * np.sqrt(V / np.array(widths))
    return torch.from_numpy(np.array([truth(1 / w) for w in widths]) + shared + particle)


def test_noisy_coverage_is_at_least_nominal_at_the_extremal_and_fails_without_the_sampling_radius():
    """A quadratic plus the extremal cubic (F''' = -M, the limit at the bias interval's edge): 4000 sets at two-sided
    miss 5% miss at most that (binomial p-value above 1e-3); with the sampling radius dropped (tail 1/2: z = 0) about
    half miss. The paired contrast's radius is below the sum of the three nodes' separate radii."""
    M = 6 * 0.4 * V ** 3
    truth = Polynomial([1.0, 0.5 * V, -2.0 * V ** 2, -M / 6])
    certificate = wc.Derivative(3, -M, M, V / 2, "test truth")
    x = _noisy(truth, 4000, np.random.default_rng(3))
    tail = 0.025
    misses = sum(not covers(wc.bounded(r, WIDTHS, certificate, tail), truth(0)) for r in x)
    assert stats.binom.sf(misses - 1, len(x), 2 * tail) > 1e-3, misses
    blind = sum(not covers(wc.bounded(r, WIDTHS, certificate, 0.5), truth(0)) for r in x[:400])
    assert blind > 0.3 * 400
    z = float(stats.t.ppf(1 - tail, R - 1))
    weights = torch.tensor(wc.lagrange([1 / w for w in WIDTHS]), dtype=torch.float64)
    paired = z * (x[0] @ weights).std() / math.sqrt(R)
    separate = sum(abs(w) * z * x[0][:, i].std() / math.sqrt(R) for i, w in enumerate(weights))
    assert paired < separate


# (v) the ratio's projection

def test_the_ratio_projects_four_mean_intervals_and_contains_the_true_ratio():
    """B_g A_h / (A_g B_h) of four means with known limits and their true third-derivative bounds: the projection
    is [L L / (U U), U U / (L L)] and contains the true ratio; a mean whose interval reaches 0 refuses."""
    means = []
    for limit, a1, a2, a3 in ((0.8, 0.3, -0.5, 0.2), (1.3, -0.4, 0.6, -0.3), (0.5, 0.2, 0.1, 0.25),
                              (2.0, 0.7, -1.0, 0.4)):
        F = Polynomial([limit, a1 * V, a2 * V ** 2, a3 * V ** 3])
        third = abs(F.deriv(3)(0))
        means.append((F, wc.bounded(rows(F, WIDTHS), WIDTHS, wc.Derivative(3, -third, third, V / 2, "test"), TAIL)))
    (Bg, bg), (Ah, ah), (Ag, ag), (Bh, bh) = means
    found = wc.ratio((bg, ah), (ag, bh))
    true = Bg(0) * Ah(0) / (Ag(0) * Bh(0))
    assert found.bounds[0] <= true <= found.bounds[1]
    assert found.bounds == pytest.approx((bg.bounds[0] * ah.bounds[0] / (ag.bounds[1] * bh.bounds[1]),
                                          bg.bounds[1] * ah.bounds[1] / (ag.bounds[0] * bh.bounds[0])))
    assert found.miss == pytest.approx(4 * 2 * TAIL)
    small = Polynomial([0.001, 0.0, 0.0, 0.1 * V ** 3])
    near = wc.bounded(rows(small, WIDTHS), WIDTHS, wc.Derivative(3, -6 * V ** 3, 6 * V ** 3, V / 2, "wide"), TAIL)
    refused = wc.ratio((bg, ah), (ag, near))
    assert isinstance(refused, Undetermined) and "does not exclude 0" in refused.reason


# the other kinds

def test_a_width_independent_mean_is_its_finest_value_and_refuted_when_the_widths_differ():
    exact = wc.Exact(V / 2, "proved width-free")
    flat = wc.bounded(rows(lambda t: 0.75, WIDTHS), WIDTHS, exact, TAIL)
    assert flat.bounds == (0.75, 0.75) and flat.value == 0.75
    moved = wc.bounded(rows(lambda t: 0.75 + t, WIDTHS), WIDTHS, exact, TAIL)
    assert isinstance(moved, Undetermined) and "change over widths" in moved.reason


def test_a_limit_derived_directly_reads_no_width():
    found = wc.bounded(rows(lambda t: 5.0, WIDTHS), WIDTHS, wc.Limit(0.99, 1.01, "kernel recursion"), TAIL)
    assert found.bounds == (0.99, 1.01) and found.value == pytest.approx(1.0)


def test_absolutely_monotone_signs_bracket_the_limit_between_q1_and_t_and_one_sign_is_one_sided():
    """1 / (1 - t pole) has F'', F''' >= 0: the limit lies in [Q1, T] (A7), the bracket's width |D0| / 3; F''' >= 0
    alone bounds it on one side and refuses."""
    def F(t):
        return 1 / (1 - 20 * t)
    x = [F(1 / w) for w in WIDTHS]
    q1, t3 = 2 * x[2] - x[1], x[0] / 3 - 2 * x[1] + 8 * x[2] / 3
    found = wc.bounded(rows(F, WIDTHS), WIDTHS, wc.Signs(((2, 1), (3, 1)), V / 2, "series of positive terms"), TAIL)
    assert found.bounds == pytest.approx((q1, t3)) and q1 <= 1.0 <= t3
    one = wc.bounded(rows(F, WIDTHS), WIDTHS, wc.Signs(((3, 1),), V / 2, "F''' >= 0"), TAIL)
    assert isinstance(one, Undetermined) and "one side only" in one.reason


def test_curvature_variation_contains_the_limit_within_its_sharp_range():
    """1 / (1 - t pole): F'' > 0 varies by (1 - 2h pole)^-3 on [0, 2h]; B1's interval contains the limit, inside
    (D0 / 3) [1 / kappa, kappa] around Q1."""
    pole = 20.0
    def F(t):
        return 1 / (1 - pole * t)
    kappa_2 = (1 - 2 * pole / V) ** -3
    found = wc.bounded(rows(F, WIDTHS), WIDTHS, wc.CurvatureVariation(1, kappa_2, V / 2, "derived"), TAIL)
    x = [F(1 / w) for w in WIDTHS]
    q1, d0 = 2 * x[2] - x[1], x[0] - 3 * x[1] + 2 * x[2]
    assert covers(found, 1.0)
    assert q1 + d0 / 3 / kappa_2 <= found.bounds[0] and found.bounds[1] <= q1 + d0 / 3 * kappa_2

"""The closed forms and refusals of lerp's and offset's first-step constants."""
import math
from types import SimpleNamespace

import pytest

from tensor_engine.along import Along
from tensor_engine.errors import FirstStepRefused
from tensor_engine.graph import Graph
from tensor_engine.primitives import PRIMITIVES
from tensor_engine.primitives.lerp import _root_mean
from tensor_engine.step_constants import Stat, StepContext, affine_gaussian_moments, folded_mean, gaussian_moment

C2PI = math.sqrt(2 / math.pi)


@pytest.mark.parametrize("alpha, beta, sd", [(1.0, -1.0, 0.5), (0.0, 1.0, 2.0), (0.7, 0.3, 1.3)])
def test_affine_moments_match_the_expanded_polynomial(alpha, beta, sd):
    """E (alpha + beta w)^k by the binomial expansion over the Gaussian moments of w."""
    def moment(k):
        return sum(math.comb(k, j) * alpha ** (k - j) * beta ** j * gaussian_moment(j, sd) for j in range(k + 1))
    m2, m1, m4 = affine_gaussian_moments(alpha, beta, sd)
    assert (m2, m4) == (pytest.approx(moment(2), rel=1e-14), pytest.approx(moment(4), rel=1e-14))
    assert m1 == folded_mean(alpha, abs(beta) * sd)


def test_gaussian_moments_are_double_factorials():
    assert [gaussian_moment(k, 2.0) for k in range(6)] == [1.0, 0.0, 4.0, 0.0, 48.0, 0.0]


@pytest.mark.parametrize("ma, mb, s, exact", [
    (2.0, 3.0, 0.0, math.sqrt(2.0)),
    (2.0, 0.0, 0.5, math.sqrt(2.0) * folded_mean(1.0, 0.5)),
    (0.0, 3.0, 0.5, math.sqrt(3.0) * 0.5 * C2PI),
    (0.0, 0.0, 0.5, 0.0)])
def test_the_root_mean_is_exact_at_its_degenerate_cases(ma, mb, s, exact):
    assert _root_mean(ma, mb, s) == pytest.approx(exact, rel=1e-14)


@pytest.mark.parametrize("start,end,std", [(1., 1., None), (0., 1., None), (0., 0., 1.)])
def test_lerp_at_zero_weight_or_zero_power(start, end, std):
    graph = Graph()
    width = graph.dim("width", width=1)
    a, b = [graph.input(name, width, encoding="dense") for name in ("a", "b")]
    op = graph.lerp(a, b, "interp", "w").producer
    ctx = SimpleNamespace(init_scale=lambda op: std, multiplier=lambda op: 1., init_op=None, base_std={}, unit=True)
    sc = StepContext(ctx, batch=1, seq_len=1, tracked=frozenset())
    rule = PRIMITIVES["lerp"]
    y = rule.predict(op, [(start, 0.), (end, 0.)], ctx)
    assert y == (start, 0.)
    step = rule.first_step(op, [Stat(start), Stat(end)], y, sc)
    assert math.isfinite(step.kurt)
    left, right = step.backward(Stat(1.))
    assert (left.rms, right.rms) == pytest.approx((math.hypot(1., std or 0.), std or 0.))
    assert math.isfinite(right.kurt)


def test_the_certified_root_mean_meets_its_degenerate_limits():
    """A tiny mb or tiny s sits within the enclosure's tolerance of the closed limit."""
    assert _root_mean(1.0, 1e-9, 0.5) == pytest.approx(_root_mean(1.0, 0.0, 0.5), rel=2e-4)
    assert _root_mean(1.0, 1.0, 1e-6) == pytest.approx(1.0, rel=2e-4)


def _offset_rule(x, c):
    graph = Graph()
    width = graph.dim("width", width=1)
    op = graph.offset(graph.input("a", width, encoding="dense"), "off", value=c).producer
    ctx = SimpleNamespace(size=lambda dim: 4, numel=lambda dims: 4 ** len(dims), init_scale=lambda op: 1.0,
                          multiplier=lambda op: 1.0, init_op=None, base_std={}, unit=True)
    sc = StepContext(ctx, batch=2, seq_len=3, tracked=frozenset(), law="cross_entropy", loss_seed=1.0)
    return PRIMITIVES["offset"].first_step(op, [x], None, sc)


def test_offset_reads_the_folded_normal_of_a_gaussian_input():
    assert _offset_rule(Stat(1.5), 0.7).abs_mean == pytest.approx(folded_mean(0.7, 1.5), rel=1e-14)


def test_offset_is_exact_for_zero_constant_or_zero_input():
    assert _offset_rule(Stat(1.0, abs_mean=0.5, kurt=2.0), 0.0).abs_mean == 0.5
    assert _offset_rule(Stat(0.0, abs_mean=0.0, kurt=2.0), -0.7).abs_mean == 0.7


@pytest.mark.parametrize("x", [Stat(1.0, abs_mean=0.7), Stat(1.0, kurt=1.5)])
def test_offset_refuses_an_input_whose_law_is_not_carried(x):
    with pytest.raises(FirstStepRefused, match=r"E\|x \+ c\|"):
        _offset_rule(x, 0.7)


def test_the_root_mean_is_continuous_as_one_second_moment_vanishes():
    """Scaled by the larger moment, a tiny ma is not refused where ma = 0 is closed."""
    assert _root_mean(1e-12, 1.0, 1.0) == pytest.approx(_root_mean(0.0, 1.0, 1.0), rel=2e-4)


@pytest.mark.parametrize("mean", [0.6, -0.4])
def test_offset_shifts_a_gaussian_input_by_its_derived_mean(mean):
    """x ~ N(mean rms, (1 - mean^2) rms^2): E|x + c| and E y^4 / (E y^2)^2 against numerical integration of its density."""
    import numpy as np
    rms, c = 1.5, 0.7
    z = np.linspace(-14, 14, 400001)
    y = rms * mean + rms * math.sqrt(1 - mean ** 2) * z + c
    density = np.exp(-z * z / 2)
    expect = lambda f: float(np.trapezoid(f(y) * density, z) / np.trapezoid(density, z))
    gaussian_kurt = affine_gaussian_moments(mean, 1.0, math.sqrt(1 - mean ** 2))[2]
    rule = _offset_rule(Stat(rms, kurt=gaussian_kurt, along=Along(mean)), c)
    assert rule.abs_mean == pytest.approx(expect(np.abs), rel=1e-9)
    assert rule.kurt == pytest.approx(expect(lambda v: v ** 4) / expect(lambda v: v ** 2) ** 2, rel=1e-9)


def test_offset_encloses_the_fourth_moment_of_a_non_gaussian_input_with_a_derived_mean():
    """A three-point law of mean near 1 per RMS: E y^4 is read at the midpoint of the Cauchy-Schwarz range of E x^3
    (Cov(x, x^2)^2 <= Var x Var x^2), which holds the law's own value."""
    law, c = [(0.8, 0.3), (1.0, 0.4), (1.3, 0.3)], 0.05

    def moment(k, shift=0.0):
        return sum(p * (v + shift) ** k for v, p in law)
    ms, mean = moment(2), moment(1)
    stat = Stat(math.sqrt(ms), kurt=moment(4) / ms ** 2, along=Along(mean / math.sqrt(ms)), abs_mean=mean)
    reach = math.sqrt((ms - mean ** 2) * (moment(4) - ms ** 2))
    fourth = [moment(4) + 4 * c * third + 6 * c * c * ms + 4 * c ** 3 * mean + c ** 4
              for third in (mean * ms - reach, mean * ms + reach)]
    assert fourth[0] <= moment(4, c) <= fourth[1]
    assert _offset_rule(stat, c).kurt == pytest.approx(sum(fourth) / 2 / moment(2, c) ** 2, rel=1e-12)


def test_offset_refuses_a_fourth_moment_too_loosely_enclosed():
    with pytest.raises(FirstStepRefused, match="the kurtosis of x \\+ c"):
        _offset_rule(Stat(1.0, abs_mean=1.0, kurt=1.5, along=Along(0.5)), 0.045)


def test_offset_tolerates_a_mean_an_ulp_past_one():
    assert _offset_rule(Stat(1.0, kurt=1.0, along=Along(math.nextafter(1.0, 2.0))), 0.0).kurt == 1.0


def test_offset_keeps_jensens_bound_at_a_derived_zero_mean():
    """E|x + c| >= |E x + c| = |c| at a derived mean 0: [10, 10.8], read at its midpoint."""
    assert _offset_rule(Stat(1.0, abs_mean=0.8, kurt=9.0, along=Along(0.0)), 10.0).abs_mean == pytest.approx(10.4,
                                                                                                         rel=1e-15)


def test_offset_encloses_a_skewed_input_whose_mean_is_not_derived():
    """A two-point law of mean 0.4 per RMS carried without its mean: its kurtosis after a small shift lies in the range
    over |E x| <= E|x| and |E x^3| <= sqrt(E x^2 E x^4) that the rule reads the midpoint of."""
    law, c = [(-0.5, 0.4), (1.0, 0.6)], 0.002

    def moment(k, shift=0.0, absolute=False):
        return sum(p * (abs(v + shift) if absolute else v + shift) ** k for v, p in law)
    ms = moment(2)
    stat = Stat(math.sqrt(ms), kurt=moment(4) / ms ** 2, abs_mean=moment(1, absolute=True))
    a, b3 = moment(1, absolute=True), math.sqrt(ms * moment(4))
    fourth = [moment(4) + 6 * c * c * ms + c ** 4 + sign * (4 * c * b3 + 4 * c ** 3 * a) for sign in (-1, 1)]
    second = [ms + c * c + sign * 2 * c * a for sign in (-1, 1)]
    low, high = fourth[0] / second[1] ** 2, fourth[1] / second[0] ** 2
    assert low <= moment(4, c) / moment(2, c) ** 2 <= high
    assert _offset_rule(stat, c).kurt == pytest.approx((low + high) / 2, rel=1e-12)

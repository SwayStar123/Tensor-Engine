"""The closed forms and refusals of lerp's and offset's first-step constants."""
import math
from types import SimpleNamespace

import pytest

from tensor_engine.errors import FirstStepRefused
from tensor_engine.graph import Graph
from tensor_engine.primitives import PRIMITIVES
from tensor_engine.primitives.lerp import _root_mean
from tensor_engine.step_constants import (Stat, StepContext, affine_gaussian_moments, folded_mean, gaussian_moment)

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

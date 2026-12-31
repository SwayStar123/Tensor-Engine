"""`defn.operands`: which input pairs a term meets (read by `provenance.correlated_operands` through
`Primitive.dependence`) and whose coordinates it carries (`Primitive.carried`)."""
import pytest

from tensor_engine.defn import term as t
from tensor_engine.defn.operands import carried, meetings
from tensor_engine.exponents import Mono
from tensor_engine.graph import DENSE, Dim, Graph

D = Dim("d", Mono.of(width=1))
LABELS = (t.B, t.P, *t.features((D,)))
X, Y, Z = (t.Input(LABELS, i) for i in range(3))
GAIN = t.Const((), 2.0)


def _op():
    """A three-input op hosting the synthetic terms (`scalar.additive` reads its inputs)."""
    g = Graph()
    xs = [g.input(n, g.dim(n, width=1), encoding=DENSE) for n in "xyz"]
    return g.concat(xs, (g.dim("out", width=1),), "c").producer


OP = _op()


def _weight(label):
    """A fixed table along ``label``: input-free, like a weight."""
    return t.Buf((label,), lambda ctx: None)


def _norm(s):
    return t.co("mul", s, t.co("rsqrt", t.red("mean", LABELS[2:], t.co("sq", s))))


@pytest.mark.parametrize("out, added", [(t.co("add", X, Y), True), (_norm(t.co("add", X, Y)), True),
                                        (t.co("relu", t.co("add", X, Y)), False), (t.co("mul", X, Y), False)])
def test_a_pair_is_a_sum_only_while_every_node_above_its_addition_keeps_it_one(out, added):
    assert meetings(OP, t.Defn(out)) == (((0, 1),), added)


def test_entries_placed_side_by_side_meet_where_a_reduction_reads_them_together():
    part = t.Label("part", t.KEY)
    whole = t.Label("whole", t.KEY)
    x, y = (t.Input((t.B, t.P, part), i) for i in (0, 1))
    cat = t.move((t.B, t.P, whole), t.Cat(whole, (part, part)), x, y)
    assert meetings(OP, t.Defn(cat)) == ((), False)
    assert meetings(OP, t.Defn(t.red("sum", (whole,), cat))) == (((0, 1),), True)
    assert meetings(OP, t.Defn(t.co("relu", cat))) == (((0, 1),), False)
    picked = [t.move((t.B, t.P, part), t.Gat(whole, part, i), cat) for i in (0, 1)]
    assert meetings(OP, t.Defn(t.co("add", *picked))) == (((0, 1),), True)
    assert meetings(OP, t.Defn(t.co("mul", *picked))) == (((0, 1),), False)


def test_without_the_core_an_exponential_row_carries_nothing(monkeypatch):
    from tensor_engine import core
    from tensor_engine.model_zoo import models
    op = next(op for op in models.mlp(2).ops if op.kind == "act")
    over = LABELS[2:]
    row = t.co("div", t.co("exp", X), t.red("sum", over, t.co("exp", X)))
    monkeypatch.setattr(core, "available", lambda: False)
    assert carried(op, t.Defn(row), None) == ()
    assert carried(op, t.Defn(t.co("relu", X)), None) == tuple(op.inputs)


def _over_positions(s):
    return t.red("sum", (t.P,), s)


@pytest.mark.parametrize("out", [t.co("relu", _over_positions(t.co("add", X, Y))),
                                 t.co("sq", t.co("sq", t.co("add", X, Y))), t.co("sq", t.co("add", X, Y))])
def test_a_nonlinearity_above_a_sum_or_a_partial_sum_reads_more_than_its_cross_moment(out):
    assert meetings(OP, t.Defn(out)) == (((0, 1),), False)


def test_a_masked_max_meets_its_eligibility():
    out = t.Red(LABELS[:2], "max", LABELS[2:], Z, first=t.co("add", X, Y))
    assert meetings(OP, t.Defn(out))[0] == ((0, 1), (0, 2), (1, 2))


def test_a_linear_contraction_over_placed_entries_adds_them():
    part, whole = t.Label("part", t.KEY), t.Label("whole", t.KEY)
    x, y = (t.Input((t.B, t.P, part), i) for i in (0, 1))
    cat = t.move((t.B, t.P, whole), t.Cat(whole, (part, part)), x, y)
    read = t.ein((t.B, t.P), cat, _weight(whole))
    for out in (read, t.co("mul", read, GAIN)):
        assert meetings(OP, t.Defn(out)) == (((0, 1),), True)


def _sum(s):
    return t.red("sum", LABELS[2:], s)


@pytest.mark.parametrize("out, pairs", [
    (t.co("mul", X, _sum(t.co("add", Y, Z))), ((0, 1), (0, 2), (1, 2))),
    (t.co("div", X, _sum(t.co("add", Y, Z))), ((0, 1), (0, 2), (1, 2))),
    (t.co("mul", Y, _sum(t.co("add", Y, Z))), ((1, 2),)),
    (t.co("mul", t.co("add", X, Y), _sum(t.co("mul", X, Y))), ((0, 1),)),
    (t.co("mul", t.co("add", X, Y), t.red("mean", LABELS[2:], X)), ((0, 1),))])
def test_a_statistic_of_anything_but_the_scaled_sum_is_a_product(out, pairs):
    assert meetings(OP, t.Defn(out)) == (pairs, False)


def test_a_statistic_of_one_joined_operand_is_not_one_of_the_whole():
    part, whole = t.Label("part", t.KEY), t.Label("whole", t.KEY)
    x, y = (t.Input((t.B, t.P, part), i) for i in (0, 1))

    def cat(a, b):
        return t.move((t.B, t.P, whole), t.Cat(whole, (part, part)), a, b)

    def over_part(s):
        return t.red("sum", (part,), s)

    joined, weight = cat(x, y), _weight(whole)
    read = t.ein((t.B, t.P), joined, weight)
    summed = t.co("add", x, y)
    block = cat(summed, t.red("sum", (t.P,), x))
    for out in (t.co("mul", read, over_part(x)), t.co("div", read, over_part(y)),
                t.co("mul", read, t.red("sum", (whole,), joined)),
                t.red("sum", (whole,), t.co("mul", block, over_part(summed))),
                t.red("sum", (whole,), t.co("mul", cat(summed, t.co("sub", x, y)), over_part(summed)))):
        assert meetings(OP, t.Defn(out)) == (((0, 1),), False)


def _radial(s):
    return t.co("rsqrt", _sum(t.co("sq", s)))


S = t.co("add", X, Y)
PART, WHOLE = t.Label("part", t.KEY), t.Label("whole", t.KEY)
x, y = (t.Input((t.B, t.P, PART), i) for i in (0, 1))
ONE = t.co("add", *(t.Input((t.B, t.P, t.Label("one", t.FEATURE, extent=1)), i) for i in (0, 1)))
CAT = t.move((t.B, t.P, WHOLE), t.Cat(WHOLE, (PART, PART)), t.co("relu", x), y)


@pytest.mark.parametrize("out", [
    t.co("mul", t.co("mul", S, GAIN), _radial(S)),
    t.co("mul", S, t.co("rsqrt", t.co("add", t.red("mean", LABELS[2:], t.co("sq", S)), t.Const((), 1e-6)))),
    t.co("div", S, t.co("clamp", t.co("sqrt", _sum(t.co("sq", S))), attr=1e-12))])
def test_the_core_certifies_an_affine_form_or_one_times_its_own_radial(out):
    assert meetings(OP, t.Defn(out)) == (((0, 1),), True)


@pytest.mark.parametrize("out", [
    t.co("add", t.co("relu", X), Y), t.co("add", t.co("sq", X), Y), t.co("add", t.co("mul", X, X), Y),
    t.red("sum", (WHOLE,), CAT), t.co("mul", S, _sum(S)), t.co("div", S, t.red("mean", LABELS[2:], t.co("abs", S))),
    t.co("mul", S, _sum(t.co("sq", t.co("sq", S)))), t.co("mul", S, _sum(t.co("sq", S))),
    t.co("mul", S, t.co("rsqrt", t.co("add", t.red("sum", (), t.co("sq", S)), t.Const((), 1e-6)))),   # entrywise
    t.co("mul", ONE, t.co("rsqrt", t.red("sum", ONE.labels[2:], t.co("sq", ONE)))),     # one entry
    t.co("mul", t.co("neg", S), _radial(S))])      # a radial of another node than the scaled one (`counts`)
def test_a_nonlinearity_below_the_meeting_or_any_other_statistic_is_not_a_sum(out):
    assert meetings(OP, t.Defn(out)) == (((0, 1),), False)


def test_the_core_refuses_a_product_of_three_operands():
    from tensor_engine.core import CoreError
    with pytest.raises(CoreError, match="invalid scalar program"):
        meetings(OP, t.Defn(t.co("mul", S, GAIN, _sum(S))))

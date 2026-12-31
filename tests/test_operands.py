"""`defn.operands`: which input pairs a term meets (read by `provenance.correlated_operands` through
`Primitive.dependence`) and whose coordinates it carries (`Primitive.carried`)."""
import pytest

from tensor_engine.defn import term as t
from tensor_engine.defn.operands import carried, meetings
from tensor_engine.exponents import Mono
from tensor_engine.graph import Dim

D = Dim("d", Mono.of(width=1))
LABELS = (t.B, t.P, *t.features((D,)))
X, Y, Z = (t.Input(LABELS, i) for i in range(3))


def _norm(s):
    return t.co("mul", s, t.co("rsqrt", t.red("mean", LABELS[2:], t.co("sq", s))))


@pytest.mark.parametrize("out, added", [(t.co("add", X, Y), True), (_norm(t.co("add", X, Y)), True),
                                        (t.co("relu", t.co("add", X, Y)), False), (t.co("mul", X, Y), False)])
def test_a_pair_is_a_sum_only_while_every_node_above_its_addition_keeps_it_one(out, added):
    assert meetings(t.Defn(out)) == (((0, 1),), added)


def test_entries_placed_side_by_side_meet_where_a_reduction_reads_them_together():
    part = t.Label("part", t.KEY)
    whole = t.Label("whole", t.KEY)
    x, y = (t.Input((t.B, t.P, part), i) for i in (0, 1))
    cat = t.move((t.B, t.P, whole), t.Cat(whole, (part, part)), x, y)
    assert meetings(t.Defn(cat)) == ((), False)
    assert meetings(t.Defn(t.red("sum", (whole,), cat))) == (((0, 1),), True)
    assert meetings(t.Defn(t.co("relu", cat))) == (((0, 1),), False)
    picked = [t.move((t.B, t.P, part), t.Gat(whole, part, i), cat) for i in (0, 1)]
    assert meetings(t.Defn(t.co("add", *picked))) == (((0, 1),), True)
    assert meetings(t.Defn(t.co("mul", *picked))) == (((0, 1),), False)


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
    assert meetings(t.Defn(out)) == (((0, 1),), False)


def test_a_masked_max_meets_its_eligibility():
    out = t.Red(LABELS[:2], "max", LABELS[2:], Z, first=t.co("add", X, Y))
    assert meetings(t.Defn(out))[0] == ((0, 1), (0, 2), (1, 2))

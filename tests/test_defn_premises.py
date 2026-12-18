"""Premise bindings on new local instructions, without any primitive-specific attributes."""
from dataclasses import replace
from types import SimpleNamespace

import pytest

from tensor_engine import Graph, Mono, core, measurable
from tensor_engine.assumptions import RANDOM_FORWARD_INDEPENDENCE, VANISHING_Z_DOT
from tensor_engine.defn import term
from tensor_engine.primitives.base import Primitive


class Instruction(Primitive):
    claims = ("LINEAR_INIT_FORWARD",)

    def __init__(self, out):
        self.out = out

    def defn(self, op):
        return term.Defn(self.out)


def test_weight_premises_follow_the_contracted_input_not_the_first_port():
    g = Graph()
    d = g.dim("d", width=1)
    x = g.input("x", d, encoding="dense")
    y = g.linear(x, d, "w")
    facts = measurable.analyse(g)
    i, j = term.feature(d, "/read"), term.feature(d, "/write")
    w = term.Param((j, i), (("out_dims", 0), ("in_dims", 0)))
    rule = Instruction(term.ein((j,), term.Input((i,), 1), w))
    expected = {VANISHING_Z_DOT, RANDOM_FORWARD_INDEPENDENCE}

    def discharged(inputs):
        op = replace(y.producer, inputs=inputs, attrs={})
        return {s for s, query in rule.certificates(op).items() if query(facts, op)}

    assert discharged((y, x)) == expected
    assert not discharged((x, y))  # y already used this weight


@pytest.mark.parametrize("native", [True, False])
def test_first_step_reads_the_mixed_values_covariance_only_in_the_stream_formula(monkeypatch, native):
    if not native:
        monkeypatch.setattr(core, "_LIB", None)
    g = Graph()
    n, d = g.dim("copies", base_size=3), g.dim("width", width=1)
    v = g.input("v", (n, d), encoding="dense")
    w = g.input("w", n, encoding="dense")
    op = replace(g.mix(w, v, n, "y").producer, inputs=(v, w), attrs={})
    source, feature = term.features((n, d))
    weights = term.Input((source,), 1)
    values = term.Input((source, feature), 0)
    rule = Instruction(term.ein((feature,), weights, values))
    xs = [SimpleNamespace(along=SimpleNamespace(mean=0., cov=c)) for c in (0.25, None)]
    assert rule.first_step_reads_along(op, xs) == {(0, n.name)}
    assert not rule.first_step_reads_along(op, xs[::-1])


def test_projected_write_reports_an_unfloored_branch_even_with_a_floored_state():
    g = Graph()
    d = g.dim("d", width=1)
    x = g.input("x", d, encoding="dense")
    state = g.norm(x, "state", gain=False)
    labels = term.features((d,))
    stream, branch = term.Input(labels, 1), term.Input(labels, 0)
    update = term.co("mul", term.co("mul", term.Fac(), term.Param(labels)), term.co("sub", branch, stream))
    mixed = term.co("add", stream, update)
    square = term.red("mean", labels, term.co("sq", mixed))
    step = term.co("mul", mixed, term.co("rsqrt", term.co("add", square, term.Const((), 1e-5))))
    rule = Instruction(term.Fold(labels, step, stream, Mono()))
    op = replace(state.producer, inputs=(x, state), attrs={})
    assert any("NORMALIZED_STREAM_TRANSPORT" in warning for warning in rule.issues(op, None))
    assert not rule.issues(replace(op, inputs=(state, x)), None)

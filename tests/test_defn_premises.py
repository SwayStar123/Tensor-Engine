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
    from tensor_engine.step_constants import StepRule
    xs = [SimpleNamespace(along=SimpleNamespace(mean=0., cov=c)) for c in (0.25, None)]
    # Only the executed rule's covariance read licenses the exemption, not its term shape.
    read = StepRule(lambda g: (g, g), mixed_values=xs[0])
    # Without the native coverage check the caller refuses correlated operands.
    assert rule.first_step_reads_along(op, xs, read) == ({(0, n.name)} if native else set())
    assert not rule.first_step_reads_along(op, xs[::-1], read)
    assert not rule.first_step_reads_along(op, xs, replace(read, mixed_values=None))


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


def test_a_fold_cannot_certify_a_weight_from_only_one_summand():
    g = Graph()
    d = g.dim("d", width=1)
    x = g.input("x", d, encoding="dense")
    y = g.linear(x, d, "w")
    facts = measurable.analyse(g)
    i = term.feature(d)
    source, state = term.Input((i,), 0), term.Input((i,), 1)
    w = term.Param((i,), (("in_dims", 0),))
    step = term.co("add", term.ein((i,), source, w), term.ein((i,), state, w))
    instruction = Instruction(term.Fold((i,), step, state, Mono()))
    op = replace(y.producer, inputs=(x, y))
    assert not any(test(facts, op) for test in instruction.certificates(op).values())


def _mix():
    from tensor_engine.primitives import of
    g = Graph()
    n, d = g.dim("n", base_size=2), g.dim("d", width=1)
    w = g.input("w", n, encoding="dense")
    values = g.linear(g.input("x", d, encoding="dense"), (n, d), "v")
    op = g.mix(w, values, n, "mix").producer
    instruction = Instruction(of(op).defn(op).out)
    instruction.rule_set = of(op).rule_set
    return g, op, instruction


def test_a_nested_adjoint_cannot_borrow_the_first_results_slice_certificate():
    from tensor_engine import rulelang as r
    from tensor_engine.assumptions import UNCORRELATED_SUMMED_COORDINATES
    g, op, rule = _mix()
    facts = measurable.analyse(g)
    def discharged():
        return any(test(facts, op) for s, test in rule.certificates(op).items()
                   if s == UNCORRELATED_SUMMED_COORDINATES)

    assert discharged()
    dw, dv = rule.rule_set.backward
    rule.rule_set = replace(rule.rule_set, backward=(dw, r.MaxOf(r.Cat(dv, dw))))
    assert not discharged()


def test_a_coefficient_claim_without_its_alignment_read_is_upper_only():
    from tensor_engine.claims import COEFFICIENT_GRADIENT
    g, op, rule = _mix()
    assert not rule.unattained_inputs(op, COEFFICIENT_GRADIENT, g)
    dw, dv = rule.rule_set.backward
    rule.rule_set = replace(rule.rule_set, backward=(dw.e.e, dv))
    assert 0 in rule.unattained_inputs(op, COEFFICIENT_GRADIENT, g)


def test_all_selectors_in_the_mask_contribute_to_the_value_scale_premise():
    from tensor_engine import ADAM, derive_for
    from tensor_engine.defn.selection import RESELECTION_VALUE_SCALE
    from tensor_engine.primitives import of
    from tests.test_compression import _selector_boundary_graph

    g, _ = _selector_boundary_graph(independent_selector=True)
    d = derive_for(g, ADAM)
    op = d.graph.tensors["selected"].producer
    out = of(op).defn(op).out
    sel, scores, hidden = out.args
    readers = {x: [r for r in d.graph.ops if x in r.inputs] for x in d.graph.tensors.values()}
    assert RESELECTION_VALUE_SCALE not in of(op).post_solve_premises(op, d, readers)
    mask = term.co("mul", sel, replace(sel, arg=scores))
    rule = Instruction(replace(out, args=(mask, scores, hidden)))
    assert RESELECTION_VALUE_SCALE in rule.post_solve_premises(op, d, readers)


def test_scan_aliases_are_not_independent_even_with_growing_fan_in():
    from tensor_engine.primitives import of
    from tensor_engine.primitives.delta_rule import INDEPENDENT_INPUTS

    g = Graph()
    d = g.dim("d", width=1)
    q, k, v = [g.linear(g.input(name, d, encoding="dense"), d, "W_" + name) for name in "qkv"]
    def stated(key, name):
        op = g.delta_rule(q, key, v, None, None, name, erase=False).producer
        return of(op).own_stated(op)

    assert INDEPENDENT_INPUTS not in stated(k, "distinct")
    assert INDEPENDENT_INPUTS in stated(q, "alias")


def test_a_mixed_shape_cannot_exempt_a_rule_that_ignores_covariance(monkeypatch):
    from tensor_engine import ADAM
    from tensor_engine.errors import FirstStepRefused
    from tensor_engine.objectives import CROSS_ENTROPY
    from tensor_engine.primitives import of
    from tensor_engine.step_constants import StepRule
    from tests.first_step_mhc_cases import _copies
    from tests.test_first_step_mhc import _step

    g = Graph()
    vocab, _, n, x = _copies(g)
    gate = g.act(g.linear(g.norm(x, "xh", gain=False), (n,), "W_pre"), "sigmoid", name="A")
    read = g.mix(gate, x, n, "read")
    g.loss(g.linear(read, vocab, "head"), CROSS_ENTROPY)
    _step(g, ADAM)
    monkeypatch.setattr(type(of(read.producer)), "first_step",
                        lambda *args: StepRule(lambda grad: (grad, grad)))
    with pytest.raises(FirstStepRefused, match="correlated operands"):
        _step(g, ADAM)


def test_unavailable_core_keeps_the_gradient_upper_and_scan_premise(monkeypatch):
    from tensor_engine.claims import COEFFICIENT_GRADIENT
    from tensor_engine.primitives import of
    from tensor_engine.primitives.delta_rule import INDEPENDENT_INPUTS

    g, op, rule = _mix()
    facts = measurable.analyse(g)
    d = g.dim("key", width=1)
    q, k, v = [g.input(name + "_slot", d, encoding="dense") for name in "qkv"]
    scan = g.delta_rule(q, k, v, None, None, "scan", erase=False).producer
    monkeypatch.setattr(core, "_LIB", None)
    assert not any(test(facts, op) for test in rule.certificates(op).values())
    assert 0 in rule.unattained_inputs(op, COEFFICIENT_GRADIENT, g)
    assert INDEPENDENT_INPUTS in of(scan).own_stated(scan)

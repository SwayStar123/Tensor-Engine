"""A change violating a forward domain at the trained scale invalidates the VJP there, not the init one."""
from dataclasses import replace

import pytest
import torch

from tensor_engine import (Assumptions, BroadcastMean, GradientScale, Graph, MSE, Mono, SGD, core, derive_for, parameterize,
                           rule_memo, solve, trace, validate)


class Readout(torch.nn.Module):
    def __init__(self, width):
        super().__init__()
        self.proj = torch.nn.Linear(8, width, bias=False)
        self.out = torch.nn.Linear(width, 4, bias=False)

    def forward(self, x):
        return torch.tanh(self.out(self.proj(x)))


@pytest.mark.parametrize("native", [True, False])
def test_trained_vjp_requires_a_bounded_input_even_when_the_forward_was_bounded(monkeypatch, native):
    graph = trace(Readout, lambda _: (torch.randn(2, 5, 8),), (8, 16), {"x": "BTF"}, objective=MSE).graph
    d = derive_for(graph, SGD)
    assert not d.unsound and not parameterize(d, SGD)["out.weight"].refused
    if not native:
        monkeypatch.setattr(core, "_LIB", None)
    # Change just the step: the last tanh's input now grows like width at training, not at init.
    s = d.scales["out.weight"]
    scales = d.scales | {"out.weight": replace(s, mu=s.mu + Mono.of(width=1))}
    trained = validate.reading(d, scales)
    init = validate.reading(d, scales, gradient_scale=GradientScale.INIT)
    assert trained.forward == init.forward == d.forward
    assert ("param", "out.weight") not in init.unsound
    assert ("grad", "tanh") not in trained.unsound  # the incoming cotangent
    rule = parameterize(trained, SGD)["out.weight"]
    assert rule.refused, rule.lr
    for row in ("grad", "out.weight"), ("param", "out.weight"), ("param", "proj.weight"):
        assert any("input of act tanh must be O(1)" in v.issue and v.excess == Mono.of(width=1)
                   for v in trained.unsound[row])


def test_a_step_reusing_forward_scales_checks_them_even_after_an_unchecked_memo_fill(monkeypatch):
    graph = Graph()
    x = graph.input("x", graph.dim("d"), encoding="dense")
    y = graph.act(x, "tanh", "bounded")
    op = y.producer
    a = Assumptions()
    monkeypatch.setattr(core, "_LIB", None)

    runs = []

    def compute(op, xs, *args):
        runs.append(xs)
        return solve._delta_terms(op, xs, *args)

    def read(checking, scale):
        ctx = solve._EvalContext(graph, a, {})
        ctx.checking = checking
        with ctx.rule(op, "delta"):
            rule_memo.delta_terms(compute, op, [scale], {x: solve.NO_CHANGE}, None, None, ctx)
        return ctx.violations

    growing = Mono.of(width=1)
    with rule_memo.scope():
        assert not read(False, growing)
        assert not read(True, Mono())
        violation, = read(True, growing)
        assert (violation.quantity, violation.tensor, violation.excess) == ("delta", "bounded", growing)
        assert runs == [[growing], [Mono()]]


def test_a_failed_probe_cannot_discard_the_backward_corner_that_breaks_a_stream_map():
    graph = Graph()
    d = graph.dim("d", width=1)
    stream = graph.stream(graph.input("x", d, encoding="dense"), "stream", depth=Mono.of(depth=1))
    mapped = graph.norm(stream, "norm", gain=False)
    graph.loss(graph.stream_map(stream, mapped, "continued"), MSE)
    ctx = solve._EvalContext(graph, Assumptions(), {})
    ctx.low[mapped] = Mono.of(width=-1)
    # The VJP itself is constant. Lowering the mapped side breaches the forward equality, so we must keep the corner.
    solve._backward(graph, dict.fromkeys(graph.tensors.values(), Mono()), {}, ctx)
    assert any(v.tensor == "continued" and v.quantity == "backward" and v.excess == Mono.of(width=1)
               for v in ctx.violations)


def _require_operand(monkeypatch, op, index):
    from tensor_engine import primitives, rulelang as r

    primitive = primitives.of(op)
    rs = primitive.rule_set
    guarded = r.Do(r.Require(r.Input(index), "bounded operand"), rs.forward)
    monkeypatch.setattr(primitive, "rule_set", replace(rs, forward=guarded))


def test_backward_reconstructs_auxiliary_operands_of_the_forward(monkeypatch):
    graph = Graph()
    d = graph.dim("d", width=1)
    logits = graph.input("scores", d, encoding="dense")
    weights = graph.softmax(logits, "weights", mask="none")
    result = graph.attend(weights, graph.input("value", d, encoding="dense"), "average")
    graph.loss(result, MSE)
    _require_operand(monkeypatch, result.producer, 2)  # auxiliary logits after the two direct inputs
    ctx = solve._EvalContext(graph, Assumptions(), {})
    acts = dict.fromkeys(graph.tensors.values(), Mono())
    acts[logits] = Mono.of(width=1)
    solve._backward(graph, acts, {}, ctx)
    assert any(v.tensor == "average" and v.quantity == "backward" and v.excess == acts[logits]
               for v in ctx.violations)


def test_only_the_actual_parameter_read_can_charge_a_shared_parameter(monkeypatch):
    graph = Graph()
    d = graph.dim("d")
    a, b = (graph.input(name, d, encoding="dense") for name in ("a", "b"))
    held = graph.linear(a, d, "shared")
    held.producer.attrs["parameter_detached"] = True
    live = graph.linear(b, d, "other", shared="shared")
    graph.loss(live, MSE)
    _require_operand(monkeypatch, live.producer, 0)
    unit, growing = Mono(), Mono.of(width=1)
    scales = {"shared": solve.ParamScales(unit, unit, unit)}
    ctx = solve._EvalContext(graph, Assumptions(broadcast_means=(("other", BroadcastMean(unit)),)), {})
    acts = {a: growing, b: unit}
    with ctx.rule(held.producer, "forward"):
        solve._evaluated_forward(graph, held.producer, acts, scales, ctx)

    def read(at):
        solve._param_uses(graph, {held: unit, live: unit}, acts, scales, ctx, {(id(live.producer), 0): at})
        return solve._unsound(graph, ctx.violations, ctx.assumptions)

    clean = read(unit)
    assert ("forward", "shared") in clean and ("param", "shared") not in clean
    broken = read(growing)
    failed, = broken["param", "shared"]
    assert failed.tensor == "other" and failed.quantity == "param_activation"
    assert ("grad", "b") not in broken

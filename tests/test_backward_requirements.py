"""A change violating a forward domain at the trained scale invalidates the VJP there, not the init one."""
from dataclasses import replace

import pytest
import torch

from tensor_engine import (Assumptions, BroadcastMean, CoreUnavailableWarning, DerivationError, GradientScale, Graph,
                           MSE, Mono, SGD, core, derive_for, parameterize, rule_memo, solve, trace, validate)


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
    if native:
        d = derive_for(graph, SGD)
        assert not d.unsound and not parameterize(d, SGD)["out.weight"].refused
    else:
        monkeypatch.setattr(core, "_LIB", None)
        with pytest.warns(CoreUnavailableWarning):
            d = derive_for(graph, SGD)
        assert core.UNAVAILABLE in d.stated
        with pytest.raises(DerivationError, match="did not settle"):
            parameterize(d, SGD)
    # Change just the step: the last tanh's input now grows like width at training, not at init.
    s = d.scales["out.weight"]
    scales = d.scales | {"out.weight": replace(s, mu=s.mu + Mono.of(width=1))}
    trained = validate.reading(d, scales)
    init = validate.reading(d, scales, gradient_scale=GradientScale.INIT)
    assert trained.forward == init.forward == d.forward
    assert solve._probed_rows(trained, None) == (None, True)  # settled is not sufficient for a slope
    assert ("param", "out.weight") not in init.unsound
    assert ("grad", "tanh") not in trained.unsound  # the incoming cotangent
    rule = parameterize(trained, SGD)["out.weight"]
    assert trained.trained("out.weight") == Mono.of(width=1)
    failure, = trained.unsound["param", "out.weight"]
    assert failure.quantity == "backward" and failure.issue in rule.refused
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


def _require_operand(monkeypatch, op, index, lower=False):
    from tensor_engine import primitives, rulelang as r

    primitive = primitives.of(op)
    rs = primitive.rule_set
    expr = r.Sub(r.ONE_, r.Input(index)) if lower else r.Input(index)
    guarded = r.Do(r.Require(expr, "bounded operand"), rs.forward)
    monkeypatch.setitem(vars(primitive), "rule_set", replace(rs, forward=guarded))


def test_backward_reconstructs_auxiliary_operands_of_the_forward(monkeypatch):
    graph = Graph()
    d = graph.dim("d", width=1)
    logits = graph.act(graph.input("raw", d, encoding="dense"), "tanh", "scores")
    weights = graph.softmax(logits, "weights", mask="none")
    result = graph.attend(weights, graph.input("value", d, encoding="dense"), "average")
    graph.loss(result, MSE)
    _require_operand(monkeypatch, result.producer, 2, lower=True)  # auxiliary logits after the two direct inputs
    ctx = solve._EvalContext(graph, Assumptions(), {})
    acts = dict.fromkeys(graph.tensors.values(), Mono())
    ctx.low[logits] = Mono.of(width=-1)
    solve._backward(graph, acts, {}, ctx)
    assert any(v.tensor == "average" and v.quantity == "backward" and v.excess == Mono.of(width=1)
               for v in ctx.violations)
    # A passing local bound is not enough if the auxiliary operand itself has no support.
    upstream = solve.Violation("scores", "forward", "unsupported scores", Mono.of(width=1))
    found = solve._unsound(graph, [upstream], ctx.assumptions, ())
    assert ("grad", "value") in found


def test_only_the_actual_parameter_read_can_charge_a_shared_parameter(monkeypatch):
    graph = Graph()
    d = graph.dim("d")
    raw, b = (graph.input(name, d, encoding="dense") for name in ("raw", "b"))
    a = graph.act(raw, "tanh", "a")
    held = graph.linear(a, d, "shared")
    held.producer.attrs["parameter_detached"] = True
    live = graph.linear(b, d, "other", shared="shared")
    graph.loss(held, MSE)
    graph.loss(live, MSE)  # independent seeds: a loss on their sum also reads the other branch
    _require_operand(monkeypatch, live.producer, 0)
    unit, growing = Mono(), Mono.of(width=1)
    scales = {"shared": solve.ParamScales(unit, unit, unit)}
    ctx = solve._EvalContext(graph, Assumptions(broadcast_means=(("other", BroadcastMean(unit)),)), {})
    acts = {raw: growing, a: growing, b: unit}
    with ctx.rule(a.producer, "forward"):
        solve._evaluated_forward(graph, a.producer, acts, scales, ctx)
    with ctx.rule(held.producer, "forward"):
        solve._evaluated_forward(graph, held.producer, acts, scales, ctx)

    def read(at):
        solve._param_uses(graph, {held: unit, live: unit}, acts, scales, ctx, {(id(live.producer), 0): at})
        return solve._unsound(graph, ctx.violations, ctx.assumptions, ctx.param_reads)

    clean = read(unit)
    assert ("forward", "a") in clean and ("forward", "shared") in clean and ("param", "shared") not in clean
    with monkeypatch.context() as offline:
        offline.setattr(core, "_LIB", None)
        assert ("param", "shared") in read(unit)   # keep master's uncut support without the core
    broken = read(growing)
    failed, = broken["param", "shared"]
    assert failed.tensor == "other" and failed.quantity == "param_activation"
    assert ("grad", "b") not in broken
    # Lowering removes the invalid use's only term; it cannot taint a different retained use.
    assert ("param", "shared") not in solve._unsound(graph, [failed], ctx.assumptions, {"shared"})


@pytest.mark.parametrize("lower", [False, True])
def test_invalid_domain_does_not_expand_a_box_of_every_input(monkeypatch, lower):
    from tensor_engine import primitives, rulelang as r

    graph = Graph()
    d = graph.dim("part", base_size=2)
    xs = [graph.input(f"x{i}", d, encoding="dense") for i in range(8)]
    joined = graph.concat(xs, (graph.dim("joined", base_size=16),), "join")
    graph.loss(joined, MSE)
    primitive = primitives.of(joined.producer)
    rs = primitive.rule_set
    x = r.Item("input")
    requirement = r.Each(r.Require(r.Sub(r.ONE_, x) if lower else x, "bounded operand"))
    monkeypatch.setitem(vars(primitive), "rule_set", replace(rs, forward=r.Do(requirement, rs.forward)))
    calls = []
    forward = primitive.forward

    def counted(*args):
        calls.append(None)
        return forward(*args)

    monkeypatch.setitem(vars(primitive), "forward", counted)
    ctx = solve._EvalContext(graph, Assumptions(gradient_scale=GradientScale.INIT), {})
    ctx.low = dict.fromkeys(xs, Mono.of(width=-1))
    acts = dict.fromkeys(graph.tensors.values(), Mono())
    if not lower:
        acts[xs[0]] = Mono.of(width=1)
    solve._backward(graph, acts, {}, ctx)
    assert len(calls) <= 3 * len(xs)
    assert {(v.tensor, v.excess) for v in ctx.violations} == {("join", Mono.of(width=1))}


@pytest.mark.parametrize("scale", [GradientScale.INIT, GradientScale.TRAINING])
def test_broken_symmetry_only_reads_the_parameter_activations_it_keeps(monkeypatch, scale):
    from types import SimpleNamespace

    graph = Graph()
    d = graph.dim("d", base_size=4)
    a, b, c = (graph.input(name, d, encoding="dense") for name in "abc")
    live = graph.linear(a, d, "shared")
    hidden = graph.linear(b, d, "other", shared="shared")
    null = graph.linear(graph.act(c, "identity", "source"), d, "null")
    gate = graph.act(live, "tanh", "gate")
    graph.loss(graph.add(gate, hidden), MSE)
    graph.loss(graph.act(null, "tanh", "null_gate"), MSE)
    _require_operand(monkeypatch, live.producer, 0)
    # The symmetric pass suppresses one use and a whole parameter. The broken pass supplies only the latter.
    backward = solve._backward

    def suppress(graph, acts, *args, symmetry=None, **kwargs):
        # Only the fallback sees an invalid gate VJP into the retained shared parameter.
        if symmetry is None:
            acts = acts | {live: Mono.of(width=1), null: Mono.of(width=1)}
        grad, centered = backward(graph, acts, *args, **kwargs)
        if symmetry is not None:
            args[1].violations.append(solve.Violation("source", "delta", "unsupported activation", Mono.of(width=1)))
            grad[hidden] = grad[null] = None
        return grad, centered

    monkeypatch.setattr(solve, "_copy_symmetry", lambda *args: SimpleNamespace(deviations={}))
    monkeypatch.setattr(solve, "_backward", suppress)
    monkeypatch.setattr(solve, "read_states", lambda *args: {(id(hidden.producer), 0): Mono.of(width=1)})
    scales = dict.fromkeys(graph.params, solve.ParamScales(Mono(), Mono(), Mono()))
    assumptions = solve.resolve_assumptions(graph, Assumptions(gradient_scale=scale))
    d = solve.evaluate_resolved(graph, scales, assumptions, {})
    assert d.params["null"].grad is not None
    assert ("other" in d.gradient_uses) == (scale == GradientScale.INIT)
    assert ("param", "shared") not in d.unsound
    failed = {v.tensor: v for v in d.unsound["param", "null"]}
    assert ("source" in failed) == (scale == GradientScale.TRAINING)
    assert failed["null_gate"] in solve._entered_violations(graph, d, "null")


def test_a_failed_cut_vjp_cannot_reach_a_siblings_live_input(monkeypatch):
    from tensor_engine import primitives

    graph = Graph()
    d = graph.dim("d")
    x = graph.linear(graph.input("x", d, encoding="dense"), d, "weight")
    stopped = graph.act(x, "tanh", "stopped")
    graph.loss(stopped, MSE)
    graph.loss(graph.linear(x, d, "live"), MSE)
    monkeypatch.setitem(vars(primitives.of(stopped.producer)), "backward_zero", lambda *args: ([True], None))
    v = solve.Violation("stopped", "backward", "invalid VJP", Mono.of(width=1))
    assert ("param", "weight") not in solve._unsound(graph, [v], Assumptions(), graph.params)


@pytest.mark.parametrize("shared", [True, False])
def test_one_tensor_supplies_one_box_coordinate_to_both_rules(monkeypatch, shared):
    from tensor_engine import primitives, rulelang as r

    graph = Graph()
    x = graph.input("x", graph.dim("d"), encoding="dense")
    y = x if shared else graph.input("y", x.dims, encoding="dense")
    joined = graph.concat([x, y], (graph.dim("joined"),), "join")
    graph.loss(joined, MSE)
    primitive = primitives.of(joined.producer)
    rs = primitive.rule_set
    equal = r.Require(r.Input(0), "repeated operand", bound=r.Input(1))
    monkeypatch.setitem(vars(primitive), "rule_set", replace(rs, forward=r.Do(equal, rs.forward)))
    a = Assumptions(gradient_scale=GradientScale.INIT)
    seed = solve._EvalContext(graph, a, {})
    seed.low[x] = seed.low[y] = Mono.of(width=-1)
    seed.fell = {}
    ctx, acts, _, _ = solve._sweep(graph, {}, a, {}, like=seed)
    # Independent lowerings of the RHS fail. With the shared input, both occurrences move together.
    assert ("y" in ctx.fell) == (not shared) and "x" not in ctx.fell
    ctx.fell.clear()
    solve._backward(graph, acts, {}, ctx)
    assert ("y" in ctx.fell) == (not shared) and "x" not in ctx.fell
    assert not ctx.violations and any("no interior requirement bound" in issue for issue in ctx.issues)


def test_joint_requirement_is_not_pruned_by_a_constant_vjp(monkeypatch):
    from tensor_engine import primitives, rulelang as r

    graph = Graph()
    d = graph.dim("part", base_size=2)
    xs = [graph.input(name, d, encoding="dense") for name in "xy"]
    joined = graph.concat(xs, (graph.dim("joined", base_size=4),), "join")
    graph.loss(joined, MSE)
    primitive = primitives.of(joined.producer)
    rs = primitive.rule_set
    joint = r.Require(r.ONE_, "one nonshrinking input", bound=r.MaxOf(r.Each(r.Item("input"))))
    monkeypatch.setitem(vars(primitive), "rule_set", replace(rs, forward=r.Do(joint, rs.forward)))
    ctx = solve._EvalContext(graph, Assumptions(gradient_scale=GradientScale.INIT), {})
    ctx.low = dict.fromkeys(xs, Mono.of(width=-1))
    solve._backward(graph, dict.fromkeys(graph.tensors.values(), Mono()), {}, ctx)
    assert any("one nonshrinking input" in v.issue and v.excess == Mono.of(width=1) for v in ctx.violations)

def test_a_variable_bound_that_can_fail_inside_the_box_is_not_certified_by_its_corners(monkeypatch):
    from tensor_engine import primitives, rulelang as r

    graph = Graph()
    d = graph.dim("part", base_size=2)
    xs = [graph.input(name, d, encoding="dense") for name in "xy"]
    joined = graph.concat(xs, (graph.dim("joined", base_size=4),), "join")
    graph.loss(joined, MSE)
    primitive = primitives.of(joined.producer)
    rs = primitive.rule_set
    # x <= max(2x, y) passes the corners and centre, fails at (-1/2, -1).
    x = r.Input(0)
    domain = r.Require(x, "variable bound", bound=r.MaxOf(r.Cat(r.Sum(x, x), r.Input(1))))
    monkeypatch.setitem(vars(primitive), "rule_set", replace(rs, forward=r.Do(domain, rs.forward)))
    ctx = solve._EvalContext(graph, Assumptions(gradient_scale=GradientScale.INIT), {})
    ctx.low = dict.fromkeys(xs, Mono.of(width=-1))
    solve._backward(graph, dict.fromkeys(graph.tensors.values(), Mono()), {}, ctx)
    assert any("no interior requirement bound" in why for why in ctx.issues)


def test_sibling_vjp_failure_is_neither_a_held_dependency_nor_lost_gradient_support():
    from types import SimpleNamespace
    from tensor_engine.assumptions import Checked, Propagation

    graph = Graph()
    d = graph.dim("d", base_size=4)
    x = graph.input("x", d, encoding="dense")
    a = graph.linear(x, d, "a")
    bad = graph.act(a, "tanh", "bad")
    b = graph.linear(x, d, "b")
    graph.loss(bad, MSE)
    graph.loss(b, MSE)
    assumptions = solve.resolve_assumptions(graph, Assumptions())
    ctx = solve._EvalContext(graph, assumptions, {})
    scales = dict.fromkeys(graph.params, solve.ParamScales(Mono(), Mono(), Mono()))
    acts = dict.fromkeys(graph.tensors.values(), Mono())
    acts[a] = Mono.of(width=1)
    grad, _ = solve._backward(graph, acts, scales, ctx)
    full = solve._param_grads(graph, grad, acts, scales, ctx, {})
    assert solve._proven_grads(graph, acts, scales, ctx, None, full, {}, frozenset({(id(a.producer), 0)})) == {"a": None}
    # The VJP and b's init/share both reach x's gradient. That does not make b a dependency of the VJP.
    result = SimpleNamespace(graph=graph, assumptions=assumptions, violations=ctx.violations, held_inits=("a", "b"))
    assert not solve._entered_violations(graph, result, "b")
    assert solve._entered_violations(graph, result, "a")
    share = Mono().min(Mono.of(width=1, depth=-1))
    found = solve.under_read(result, Propagation((("a", share), ("b", share))))
    assert found["b"].kind is Checked.KEPT and found["a"].kind is Checked.BOUNDED


def test_restricted_vjp_only_charges_retained_edges():
    graph = Graph()
    d = graph.dim("d", base_size=4)
    x = graph.linear(graph.input("x", d, encoding="dense"), d, "weight")
    bad = graph.act(x, "tanh", "bad")
    graph.loss(bad, MSE)
    graph.loss(graph.linear(x, d, "live"), MSE)
    assumptions = solve.resolve_assumptions(graph, Assumptions())
    scales = dict.fromkeys(graph.params, solve.ParamScales(Mono(), Mono(), Mono()))
    acts = dict.fromkeys(graph.tensors.values(), Mono())
    acts[x] = Mono.of(width=1)
    ctx = solve._EvalContext(graph, assumptions, {})
    grad, _ = solve._backward(graph, acts, scales, ctx, withheld={(id(bad.producer), 0)})
    assert ctx.violations and grad[x] is not None
    assert ("grad", "weight") not in solve._unsound(graph, ctx.violations, assumptions, graph.params, ctx)


@pytest.mark.parametrize("later", [False, True])
def test_invalid_perturbation_is_not_a_crossover_coefficient_or_a_stationary_read(monkeypatch, later):
    from tensor_engine import ADAM, crossover
    from tests.test_crossovers import head

    d = derive_for(head(), ADAM)
    original = solve._probed_rows

    def probe(along, shift, *args):
        rows, settled = original(along, shift, *args)
        if shift is not None:
            if later:
                settled = shift[1] > 0
            else:
                rows.invalid.add(("delta", "head"))
        return rows, settled

    if later:
        hop = solve._hop

        def failing(*args):
            streams, deviations, ctx, rows = hop(*args)
            if solve._PROBE.get() is not None:
                rows.invalid.add(("delta", "head"))
                rows.violations["delta", "head"] = (solve.Violation("head", "forward", "failed hop", Mono.of(t=1)),)
            return streams, deviations, ctx, rows

        monkeypatch.setattr(solve, "_hop", failing)
        monkeypatch.setattr(solve, "_periodic_rates", lambda *args: None)
        monkeypatch.setattr(solve, "PROBE_HOPS", 2)
    monkeypatch.setattr(solve, "_probed_rows", probe)
    readings = d.crossover_reach("width")
    assert readings["delta", "head"] and all(r.direction == crossover.MIXED and r.coefficient is None
                                             for r in readings["delta", "head"])
    if later:
        assert all(r.violations for r in readings["delta", "head"])
        # Unaffected rows keep the sign only when the probe fails to settle.
        assert any(r.direction != crossover.MIXED and r.coefficient is None
                   and "do not grow periodically" in r.why for r in readings["delta", "W1"])
    else:
        assert any(r.coefficient is not None for r in readings["delta", "W1"])


def test_restricted_gradient_inherits_a_failure_through_a_cone_shortcut(monkeypatch):
    from tensor_engine.entrywise_cones import Cone

    graph = Graph()
    d = graph.dim("d", base_size=4)
    source = graph.linear(graph.input("x", d, encoding="dense"), d, "weight")
    out = graph.act(source, "identity", "exit")
    graph.loss(graph.act(out, "tanh", "bad"), MSE)
    # Force the cone path in place of its equivalent direct edge.
    cone = Cone(source, frozenset({(id(out.producer), 0)}), {out: 0})
    monkeypatch.setattr(solve, "summed_cones", lambda *args: ([cone], ()))
    ctx = solve._EvalContext(graph, solve.resolve_assumptions(graph, Assumptions()), {})
    acts = dict.fromkeys(graph.tensors.values(), Mono())
    acts[source], acts[out] = Mono.of(width=-1), Mono.of(width=1)
    scales = dict.fromkeys(graph.params, solve.ParamScales(Mono(), Mono(), Mono()))
    solve._backward(graph, acts, scales, ctx)
    assert ctx.shortcuts and not cone.reads.intersection(ctx.edges)
    failed = solve._unsound(graph, ctx.violations, ctx.assumptions, graph.params, ctx)
    assert ("param", "weight") in failed

def test_copy_vjp_reads_its_own_change_only_at_training_scale():
    graph = Graph()
    d = graph.dim("d")
    x = graph.input("x", d, encoding="dense")
    y = graph.act(x, "tanh", "y")
    graph.loss(y, MSE)
    failure = solve.Violation("y", "delta", "invalid change", Mono.of(width=1))
    for scale in (GradientScale.TRAINING, GradientScale.INIT):
        a = Assumptions(gradient_scale=scale)
        ctx = solve._EvalContext(graph, a, {})
        ctx.edges.add((id(y.producer), 0))
        assert ("grad", "x") not in solve._unsound(graph, [failure], a, (), ctx)
        ctx.copy_reads.add("y")
        affected = solve._unsound(graph, [failure], a, (), ctx)
        assert (("grad", "x") in affected) == (scale == GradientScale.TRAINING)

def test_earliest_only_edge_inherits_a_held_forward_failure():
    from tests.test_violations import outgrown_stream

    graph, scales = outgrown_stream(Mono.of(depth=-1))
    a = solve.resolve_assumptions(graph, Assumptions())
    ctx, fwd, change, streams = solve._sweep(graph, scales, a, {})
    # The representative has no backward edges. The earliest pass reads the held head and sends its gradient.
    failure = solve.Violation("head", "forward", "unsupported held head", Mono.of(width=1))
    ctx.violations.append(failure)
    assert ("param", "W1") not in solve._unsound(graph, ctx.violations, a, graph.params, ctx)
    grad = dict.fromkeys(fwd, Mono())
    _, _, _, early = solve.earliest_layer(graph, scales, a, {}, fwd, change, grad, {}, {}, like=ctx)
    assert failure in early.layer_failures["param", "W1"]

@pytest.mark.parametrize("separate", [False, True])
def test_an_invalid_empty_vjp_cannot_certify_its_own_absence(monkeypatch, separate):
    graph = Graph()
    d = graph.dim("d", base_size=4)
    raw = graph.input("x", d, encoding="dense")
    x = graph.linear(raw, d, "weight")
    value = graph.act(x, "identity", "middle") if separate else x
    bad = graph.act(value, "tanh", "bad")
    graph.loss(bad, MSE)
    graph.loss(graph.linear(raw, d, "live", shared="weight") if separate else graph.linear(x, d, "live"), MSE)
    ctx = solve._EvalContext(graph, solve.resolve_assumptions(graph, Assumptions()), {})
    acts = dict.fromkeys(graph.tensors.values(), Mono())
    acts[value] = Mono.of(width=1)
    scales = dict.fromkeys(graph.params, solve.ParamScales(Mono(), Mono(), Mono()))
    original = solve.rules.backward
    monkeypatch.setattr(solve.rules, "backward", lambda op, *args: [None] if op is bad.producer else original(op, *args))
    grad, _ = solve._backward(graph, acts, scales, ctx)
    assert (grad[x] is None) == separate
    assert "weight" in solve._param_grads(graph, grad, acts, scales, ctx, {})
    failed = solve._unsound(graph, ctx.violations, ctx.assumptions, ctx.param_reads, ctx)
    assert ("param", "weight") in failed


def test_a_local_failure_does_not_replace_a_held_value():
    graph = Graph()
    d = graph.dim("d", base_size=4)
    x = graph.act(graph.input("x", d, encoding="dense"), "tanh", "a")
    held = graph.linear(x, d, "held")
    graph.loss(graph.linear(held, d, "reader"), MSE)
    ctx = solve._EvalContext(graph, solve.resolve_assumptions(graph, Assumptions()), {})
    ctx.held = {held}
    local = solve.Violation("a", "forward", "invalid in local block", Mono.of(width=1))
    row = ("param", "reader")
    assert row not in solve._unsound(graph, [local], ctx.assumptions, graph.params, ctx)
    inherited = {("forward", "held"): (local,)}
    assert row in solve._unsound(graph, [], ctx.assumptions, graph.params, ctx, inherited)


def test_falling_eps_inherits_only_the_training_gradient_it_reads():
    from tensor_engine import SHAMPOO2

    graph = trace(Readout, lambda _: (torch.randn(2, 5, 8),), (8, 16), {"x": "BTF"}, objective=MSE).graph
    d = derive_for(graph, SHAMPOO2, Assumptions(gradient_scale=GradientScale.INIT))
    assert not parameterize(d, SHAMPOO2)["out.weight"].refused
    proj = d.scales["proj.weight"]
    init = validate.reading(d, d.scales | {"proj.weight": replace(proj, mu=proj.mu + Mono.of(width=1))})
    trained = validate.reading(d, init.scales, gradient_scale=GradientScale.TRAINING)
    failed, = trained.unsound["param", "out.weight"]
    assert failed.quantity == "backward" and failed.excess == Mono.of(width=1)
    assert ("param", "out.weight") not in init.unsound
    rate = parameterize(init, SHAMPOO2)["out.weight"]
    assert failed.issue in rate.refused, rate.eps
    assert ("param", "out.weight") not in init.unsound


def test_built_share_cannot_use_an_unsupported_gradient_ratio():
    from tensor_engine import provenance

    graph = Graph()
    d = graph.dim("d", width=1, base_size=8)
    for branch in ("a", "b"):
        x = graph.input(branch, graph.dim("in_" + branch, base_size=4), encoding="dense")
        hidden = graph.linear(x, d, "proj_" + branch)
        y = graph.linear(hidden, graph.dim("out_" + branch, base_size=4), "head_" + branch)
        graph.loss(graph.act(y, "tanh", "gate_" + branch), MSE)
    clean = derive_for(graph, SGD)
    head = clean.scales["head_a"]
    trained = validate.reading(clean, clean.scales | {"head_a": replace(head, mu=head.mu + Mono.of(width=1))})
    failure, = trained.unsound["param", "head_a"]
    with rule_memo.scope():
        for _ in range(2):
            by = {part.use: part for part in provenance.built_parts(trained)}
            assert by["head_b"].share == Mono() and not by["head_b"].capped
            assert by["head_a"].share == Mono() and failure.issue in by["head_a"].capped
    assert trained.assumptions.propagation.share("head_a") == Mono()
    assert any(failure.issue in v.reason and "head_a" in v.owners for v in trained.joint_optimality_unchecked)


def _guard_identity(monkeypatch, op, effect):
    from tensor_engine import primitives, rulelang as r

    primitive = primitives.of(op)
    rs = primitive._rules(op)
    monkeypatch.setitem(vars(primitive), "_rules", lambda current: replace(rs, forward=r.Do(effect, rs.forward)))


@pytest.mark.parametrize("empty", [False, True])
def test_a_retained_linear_deviation_checks_the_substituted_operand(monkeypatch, empty):
    from tensor_engine import copies, rulelang as r

    graph = Graph()
    m, d = graph.dim("m", base_size=3), graph.dim("d", width=1)
    x = graph.input("x", d, encoding="dense")
    expanded = graph.expand(x, (m, d), "copies", new=(0,))
    out = graph.act(graph.bias(expanded, "b", dims=(m, d), zero_init=False), "identity", "prod")
    graph.loss(out, MSE)
    if empty:
        graph.loss(graph.tensors["b"], MSE)  # a live sibling still supplies the bias
        original = solve.rules.copy_backward

        def missing(op, *args):
            return ([None], [{}]) if op is out.producer else original(op, *args)
        monkeypatch.setattr(solve.rules, "copy_backward", missing)
    _guard_identity(monkeypatch, out.producer, r.Require(r.ONE_, "not shrinking", bound=r.Input(0)))
    assert copies.linear_in(out.producer, "m") == {0}
    a = solve.resolve_assumptions(graph, Assumptions())
    ctx, fwd, change, _ = solve._sweep(graph, {"b": solve.ParamScales(Mono.of(width=-1), None, None)}, a, {})
    assert ctx.deviations[out, "m"] == Mono.of(width=-1)
    failure = next(v for v in ctx.violations if v.tensor == "prod" and "not shrinking" in v.issue)
    assert failure.quantity == "delta" and failure.forward_domain
    ordinary = replace(failure, forward_domain=False)
    token = solve._PROBE.set(({}, 1))
    try:
        for order in ([ordinary, failure], [failure, ordinary]):
            ctx.violations = order
            assert ("delta", "prod") in solve._rows(ctx, fwd, change).invalid
    finally:
        solve._PROBE.reset(token)
    init = replace(a, gradient_scale=GradientScale.INIT)
    scales = {"b": solve.ParamScales(Mono.of(width=-1), None, None)}
    ctx, fwd, *_ = solve._sweep(graph, scales, init, {})
    symmetry = solve._copy_symmetry(graph, ctx, fwd, scales, init)
    grad, _ = solve._backward(graph, fwd, scales, ctx, symmetry=symmetry)
    assert grad[graph.tensors["b"]] is not None
    uses = solve._param_uses(graph, grad, fwd, scales, ctx, {})
    failures = solve._unsound(graph, ctx.violations, init, uses["b"], ctx)
    for row in ("grad", "b"), ("param", "b"):
        assert any(v.init_deviation for v in failures[row])


def test_channel_specific_domain_survives_cold_warm_and_unchecked_replay(monkeypatch):
    from tensor_engine import rulelang as r
    from tensor_engine.rules import Channel

    graph = Graph()
    x = graph.input("x", graph.dim("d"), encoding="dense")
    op = graph.act(x, "identity", "out").producer
    effect = r.If(r.StrIn(r.Str("channel"), ("local",)), r.Require(r.Input(0), "local input"), r.NOTHING)
    _guard_identity(monkeypatch, op, effect)
    change = {x: solve.NO_CHANGE | {Channel.LOCAL: Mono()}}
    a = Assumptions()
    growing = Mono.of(width=1)

    runs = []

    def compute(*args):
        runs.append(None)
        return solve._delta_terms(*args)

    def read(checking, scale=growing):
        ctx = solve._EvalContext(graph, a, {})
        ctx.checking = checking
        with ctx.rule(op, "delta"):
            values = rule_memo.delta_terms(compute, op, [scale], change, None, None, ctx)
        assert values[Channel.LOCAL] == [Mono()]
        return ctx.violations

    with rule_memo.scope():
        assert not read(False)
        assert not read(True, Mono())
        warm = read(True)
    with rule_memo.scope():
        cold = read(True)
        assert read(True) == cold
    assert len(runs) == 3   # two distinct fills in the first scope, one in the second
    assert cold == warm and len(cold) == 1
    assert cold[0].excess == growing and "local input" in cold[0].issue


def test_shifted_hidden_gate_owns_its_trained_domain():
    class Gated(Readout):
        def forward(self, x):
            h = self.proj(x)
            return self.out(h * torch.sigmoid(0.6 * h - 1))

    graph = trace(Gated, lambda _: (torch.randn(2, 5, 8),), (8, 16), {"x": "BTF"}, objective=MSE).graph
    d = derive_for(graph, SGD)
    assert not parameterize(d, SGD)["proj.weight"].refused
    s = d.scales["proj.weight"]
    enlarged = validate.reading(d, d.scales | {"proj.weight": replace(s, mu=s.mu + Mono.of(width=1))})
    rate = parameterize(enlarged, SGD)["proj.weight"]
    assert any(v.quantity == "backward" and v.issue in rate.refused
               for v in enlarged.unsound["param", "proj.weight"])


def test_slice_and_layer_failures_follow_the_slice_owner(monkeypatch):
    from tensor_engine import ADAM, parts
    from tests.test_fused_slices import bottlenecked_halves

    d = derive_for(bottlenecked_halves(), ADAM)
    split = parts.slices_of(d.graph)
    original = parts._split_evaluation
    failure = solve.Violation("a", "backward", "invalid split layer", Mono.of(width=1))

    def invalid(d, slices, scale):
        evaluated = original(d, slices, scale)
        param = evaluated.params["W_ab@a"]
        param.layer_grads = (param.grad, param.grad + Mono.of(width=-1))
        return replace(evaluated, unsound={("param", "W_ab@a"): (failure,)})

    monkeypatch.setattr(parts, "_split_evaluation", invalid)
    # Sizing, not an earlier diagnostic call, must transfer the failure to the owner's rule.
    fresh = replace(d, eps_sized=None)
    rules = parameterize(fresh, ADAM)
    assert failure.issue in rules["W_ab"].refused and not rules["W_in"].refused
    with pytest.raises(solve.InvalidState, match="invalid split layer"):
        parts.slice_gradients(d, GradientScale.INIT, split)
    readings, sizes = solve.executed_eps_readings(d, ADAM, ["W_ab", "W_in"], {"W_ab"})
    assert not readings["W_ab"] and sizes["W_ab"] is None and readings["W_in"]
    assert not parameterize(d, ADAM)["W_ab"].refused


def test_an_invalid_empty_input_change_is_not_independence(monkeypatch):
    from tensor_engine import provenance, rulelang as r

    graph = Graph()
    d = graph.dim("d", width=1, base_size=8)
    x = graph.input("x", d, encoding="dense")
    guarded = graph.act(x, "identity", "checked")
    for value, name in ((guarded, "a"), (x, "b")):
        graph.loss(graph.linear(value, graph.dim("out_" + name, base_size=4), name), MSE)
    clean = derive_for(graph, SGD)
    _guard_identity(monkeypatch, guarded.producer,
                    r.Require(r.ONE_, "invalid empty", bound=r.Sub(r.ONE_, r.Var("output_size"))))
    by = {part.use: part for part in provenance.built_parts(clean)}
    assert by["a"].change is None and by["a"].share == Mono() and "invalid empty" in by["a"].capped
    assert by["b"].change is None and by["b"].capped is None
    evaluated = validate.reading(clean, clean.scales)
    assert any("invalid empty" in note.reason and "a" in note.owners and "b" not in note.owners
               for note in evaluated.joint_optimality_unchecked)


def test_the_seed_port_follows_the_contracted_value(monkeypatch):
    from tensor_engine import provenance
    from tensor_engine.defn import structure

    graph = Graph()
    d = graph.dim("d", width=1)
    x, y = (graph.input(name, d, encoding="dense") for name in "xy")
    op = graph.linear(x, graph.dim("out"), "weight").producer
    use = structure.use(op)
    # The same contracted value supplied after an auxiliary input instead of before it.
    permuted = replace(op, inputs=(y, x))
    monkeypatch.setattr(structure, "use", lambda op: replace(use, source=replace(use.source, index=1)))
    assert provenance._contract_input(permuted) == (1, x)


def test_a_cotangent_always_reads_the_shared_forward_not_the_previous_delta_channel(monkeypatch):
    from tensor_engine import rulelang as r
    from tensor_engine.rules import Channel

    graph = Graph()
    d = graph.dim("d", width=1, base_size=4)
    x = graph.input("x", d, encoding="dense")
    out = graph.linear(x, d, "weight")
    graph.loss(out, MSE)
    a = solve.resolve_assumptions(graph, Assumptions())
    effect = r.If(r.StrIn(r.Str("channel"), ("shared",)), r.Require(r.Input(0), "shared input"), r.NOTHING)
    _guard_identity(monkeypatch, out.producer, effect)
    scales = {"weight": solve.ParamScales(Mono(), Mono(), Mono())}
    for previous in (Channel.SHARED, Channel.PROP_GROWN, Channel.LOCAL):
        for seeds in (None, {out: [Mono()]}):
            ctx = solve._EvalContext(graph, a, {})
            ctx.channel = previous
            acts = {x: Mono.of(width=1), out: Mono()}
            grad, _ = solve._backward(graph, acts, scales, ctx, seeds)
            solve._param_uses(graph, grad, acts, scales, ctx, {})
            assert {v.quantity for v in ctx.violations} == {"backward", "param_activation"}
            assert ctx.channel == previous


def test_a_permuted_fold_projects_the_bound_on_its_state_port_only():
    graph = Graph()
    d = graph.dim("d")
    x = graph.input("x", d, encoding="dense")
    start = graph.stream(x, "stream", depth=Mono.of(depth=1))
    write = graph.input("write", d, encoding="dense")
    op = graph.residual(start, write, "res", scale=Mono()).producer
    permuted = replace(op, inputs=(write, start), stream_input=1)
    source, read = solve._start_change(permuted, {x: {"shared": Mono()}}, Assumptions(grown_starts=("stream",)),
                                       {write: True, start: False})
    assert source is x and read == [Mono()]
    small = Mono.of(width=-1)
    assert solve._stream_domain(permuted, [small, small], read[0]) == [small, Mono()]


def test_a_failed_filtered_change_is_not_an_attainment_witness(monkeypatch):
    from tensor_engine import rulelang as r

    graph = Graph()
    d = graph.dim("d", width=1)
    x = graph.linear(graph.input("x", graph.dim("fixed"), encoding="dense"), d, "first")
    out = graph.bias(x, "second", zero_init=False)
    graph.loss(out, MSE)
    scales = {"first": solve.ParamScales(Mono(), Mono(), Mono()),
              "second": solve.ParamScales(Mono.of(width="-1/2"), Mono.of(width=-1), None)}
    a = solve.resolve_assumptions(graph, Assumptions())

    def read():
        return solve._sweep(graph, scales, a, {}, weak=({"second"}, set()))[0]

    assert read().attained_change["second"] is not None
    # The upper run has a live update; only its lower re-run drops it in the shared channel.
    filtered = r.And(r.StrIn(r.Str("channel"), ("shared",)), r.Absent(r.Var("mu")))
    _guard_identity(monkeypatch, out.producer, r.If(filtered, r.Require(r.Var("output_size"), "filtered"), r.NOTHING))
    ctx = read()
    assert not ctx.violations
    assert ctx.attained_change["second"] is None and ctx.unattained_change["second"] is not None


def test_empty_vjp_cannot_use_an_unsupported_operand_to_discard_its_dependency(monkeypatch):
    graph = Graph()
    d = graph.dim("d", base_size=4)
    x = graph.linear(graph.input("x", d, encoding="dense"), d, "weight")
    bad = graph.act(x, "tanh", "bad")
    graph.loss(bad, MSE)
    graph.loss(x, MSE)  # a live sibling cotangent that does not read the change of x
    ctx = solve._EvalContext(graph, solve.resolve_assumptions(graph, Assumptions()), {})
    scales = {"weight": solve.ParamScales(Mono(), Mono(), Mono())}
    acts = dict.fromkeys(graph.tensors.values(), Mono())
    original = solve.rules.backward
    monkeypatch.setattr(solve.rules, "backward", lambda op, *args: [None] if op is bad.producer else original(op, *args))
    grad, _ = solve._backward(graph, acts, scales, ctx)
    assert grad[x] is not None and not ctx.violations
    failure = solve.Violation("weight", "delta", "unsupported operand", Mono.of(width=1))
    failed = solve._unsound(graph, [failure], ctx.assumptions, graph.params, ctx)
    assert failed["param", "weight"] == (failure,)


@pytest.mark.parametrize("withheld", [False, True])
def test_an_unread_vjp_needs_support_even_for_an_empty_result(monkeypatch, withheld):
    from tensor_engine import index_maps

    graph = Graph()
    d = graph.dim("d", base_size=4)
    x = graph.linear(graph.input("x", d, encoding="dense"), d, "weight")
    bad = graph.act(x, "tanh", "bad")
    out = graph.scale(bad, Mono(), "reader")
    graph.loss(out, MSE)
    graph.loss(x, MSE)
    a = solve.resolve_assumptions(graph, Assumptions())
    scales = {"weight": solve.ParamScales(Mono(), Mono(), Mono())}
    acts = dict.fromkeys(graph.tensors.values(), Mono())
    acts[x] = Mono.of(width=1)
    original = solve.rules.backward
    calls = []

    def empty(op, *args):
        if op is bad.producer:
            calls.append(args[1])
            return [None]
        return original(op, *args)

    monkeypatch.setattr(solve.rules, "backward", empty)
    edge, reader = (id(bad.producer), 0), (id(out.producer), 0)
    positions = {bad: index_maps.SOME, x: index_maps.SOME}
    reads = {edge: index_maps.NONE, reader: index_maps.ALL}
    for incoming in (False, True):
        ctx = solve._EvalContext(graph, a, {})
        branch = {reader: [Mono()]} if incoming else {}
        calls.clear()
        grad, *_ = solve._backward_sweep(graph, acts, scales, ctx, {}, {}, {}, frozenset(),
                                        unread=((positions, reads), branch),
                                        withheld={edge} if withheld else set())
        assert len(calls) == 1 + incoming and grad[x] is not None
        assert ctx.violations
        failed = solve._unsound(graph, ctx.violations, a, graph.params, ctx)
        assert (("param", "weight") in failed) == incoming


@pytest.mark.parametrize("shared", [False, True])
def test_an_empty_seed_depends_on_its_activation_only_where_the_update_reaches(monkeypatch, shared):
    from tensor_engine import provenance, rulelang as r

    graph = Graph()
    width = graph.dim("d", width=1, base_size=8)
    fixed = graph.dim("fixed", base_size=4)
    x = graph.linear(graph.input("a", fixed, encoding="dense"), width, "P")
    z = graph.linear(graph.input("b", fixed, encoding="dense"), width, "Q", shared="P" if shared else None)
    checked = graph.act(z, "identity", "checked")
    graph.loss(graph.linear(x, fixed, "W"), MSE)
    other = graph.linear(checked, fixed, "other", shared="W")
    graph.loss(other, MSE)
    d = derive_for(graph, SGD)
    other = d.graph.tensors["other"]
    checked = d.graph.tensors["checked"]
    original = solve.rules.backward
    calls = []

    def empty(op, *args):
        if op is other.producer:
            calls.append(args[2])
            return [None]
        return original(op, *args)

    monkeypatch.setattr(solve.rules, "backward", empty)
    assert not any(part.capped for part in provenance.built_parts(d))
    _guard_identity(monkeypatch, checked.producer, r.Require(r.Var("output_size"), "seed input"))
    calls.clear()
    with rule_memo.scope():
        for _ in range(2):
            by = {part.use: part for part in provenance.built_parts(d)}
            assert any(p.grown is None for p in calls)
            assert "seed input" in by["other"].capped
            if shared:
                assert by["W"].share == Mono() and "seed input" in (by["W"].capped or "")
            else:
                assert not by["W"].capped


def _sink_graph(zero):
    graph = Graph()
    d, w = graph.dim("d"), graph.dim("w", width=1)
    a = graph.act(graph.input("inp", w), "identity", "a")
    y = graph.sink_softmax(a, "p", sink="sink", zero_init=zero, keys=Mono(), queries=Mono())
    graph.loss(graph.bias(graph.linear(y, d, "b"), "out"), MSE)
    return graph


def test_a_zero_current_parameter_can_take_a_bounded_first_step():
    from tensor_engine import ADAM

    d = derive_for(_sink_graph(True), ADAM, Assumptions(desiderata=("nondegenerate",)))
    assert not d.issues and not d.unsound
    assert d.scales["sink"].sigma is None and d.scales["sink"].mu == Mono()


def test_a_parameter_regime_checks_current_and_pending_parts_on_replay():
    graph = _sink_graph(True)
    op = graph.tensors["p"].producer
    n = Mono.of(width=1)
    calls = []

    def compute(*args):
        calls.append(None)
        return solve._delta_terms(*args)

    def read(mu, grown=None, x=Mono(), checking=True):
        ctx = solve._EvalContext(graph, Assumptions(), {})
        ctx.checking = checking
        p = solve.ParamScales(None, mu, grown)
        with ctx.rule(op, "delta"):
            rule_memo.delta_terms(compute, op, [x], {op.inputs[0]: solve.NO_CHANGE}, p, replace(p, mu=None), ctx)
        return ctx.violations

    with rule_memo.scope():
        assert not read(Mono())
        assert not read(n, checking=False)
        failed, = read(n)
        assert failed.excess == n and "change" in failed.issue and not failed.forward_domain
        assert len(calls) == 2
        current, = read(Mono(), grown=n)
        assert current.forward_domain and current.excess == n and "sink logit" in current.issue
        other, = read(Mono(), x=n)
        assert other.forward_domain and other.excess == n and "input" in other.issue


@pytest.mark.skipif(not core.available(), reason="needs the certificate checker")
def test_a_random_parameters_replayed_update_bound_preserves_its_init_certificate():
    from tensor_engine import ADAM, certificate
    from tensor_engine.exponents import Var

    d, (emitted,) = certificate.emit(
        lambda: derive_for(_sink_graph(False), ADAM, Assumptions(desiderata=("nondegenerate",))))
    assert not d.unsound
    strict, = certificate.check([emitted])
    assert strict.verdicts[Var("sigma", "sink")] == "certified"


@pytest.mark.parametrize("layout", ["readout", "normalized", "single_writer"])
def test_first_step_checks_a_zero_writers_proxy_against_the_trained_start(layout):
    from tensor_engine import ADAM
    from tensor_engine.model_zoo.models import readout_into_stack
    from tensor_engine.objectives import CROSS_ENTROPY
    from tensor_engine.step_constants import step_constants
    from tensor_engine.torch_model import GraphModel, Shape
    from tensor_engine.torch_optim import DEFAULT_BETAS

    if layout == "single_writer":
        graph = Graph()
        outer, inner = graph.dim("a", outer=1), graph.dim("b", inner=1)
        h = graph.linear(graph.input("tokens", graph.dim("in")), outer, "embed")
        m = graph.stream(graph.linear(h, inner, "merge"), "mid", depth=Mono.of(depth=1))
        writer = "writer"
        write = graph.linear(graph.norm(m, "norm", gain=False), inner, writer, zero_init=True)
        m = graph.residual(m, write, "res", scale=None, free_axes=("depth",))
        graph.loss(graph.linear(graph.norm(m, "final", gain=False), graph.dim("out"), "out"), CROSS_ENTROPY)
    else:
        graph = readout_into_stack(final_norm=layout == "normalized")
        writer = "mid.down"
    d = derive_for(graph, ADAM)
    assert d.assumptions.grown_starts == ("mid",) and not d.unsound
    shape = Shape({"a": 16, "b": 8, "f": 16, "in": 8, "out": 4},
                  {"inner": 1., "outer": 1., "depth": 1.}, {"mid": 2})
    model = GraphModel(graph, d, parameterize(d, ADAM), shape)
    assert all(not torch.count_nonzero(model.params[model.key(writer, layer)]) for layer in (0, 1))
    steps = step_constants(model, ADAM, batch=4, seq_len=2, betas=DEFAULT_BETAS)
    # The zero writer cuts the upstream branch gradient at init: mid.up has no step yet.
    expected = {(name, 0) for name in graph.params if name != "mid.up"} | {(writer, 1)}
    assert steps.params.keys() == expected
    if layout == "readout":
        from tensor_engine.errors import FirstStepRefused
        # The trained projection is for the write bound alone. A changed init still invalidates its gate.
        rule = model.rules["W_in"]
        model.rules["W_in"] = replace(rule, init_std=rule.init_std + Mono.of(outer=1))
        with pytest.raises(FirstStepRefused, match="input of act"):
            step_constants(model, ADAM, batch=4, seq_len=2, betas=DEFAULT_BETAS)

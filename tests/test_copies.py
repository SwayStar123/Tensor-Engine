"""Exchangeable copies (`tensor_engine.copies`): the deviation from the symmetric point, derived from the graph and the
primitives' own rules, never from the op that made the copies."""
from dataclasses import replace
from fractions import Fraction

import pytest
import torch

from tensor_engine import Graph, copies, derive_for, solve
from tensor_engine.calculus import ADAM
from tensor_engine.exponents import Mono, ONE
from tensor_engine.primitives.hyper_residual import conformance_graph
from tensor_engine.errors import DerivationError
from tensor_engine.primitives.sinkhorn import Sinkhorn
from tensor_engine.torch_ops import sinkhorn
from tensor_engine.torch_precond import chain_direction

from tensor_engine.model_zoo.models import gated_residual, multi_stream

INIT = "init"


def _width(m):
    return None if m is None else m.get("width")


def _derive(graph, **kwargs):
    d = derive_for(graph, ADAM, **kwargs)
    return d, derive_for(graph, ADAM, replace(d.assumptions, gradient_scale=INIT), **kwargs)


def test_generic_copy_graph_derives_its_copies_from_expand():
    d = derive_for(multi_stream(eps=0), ADAM, init_independent_of=("depth",))
    assert d.deviation[("copies", "n")] is None
    assert d.deviation[("X1", "n")] == ONE

def test_sinkhorn_exact_and_finite_residuals_match_theory():
    """Only the last-normalised sum is exact; every other residual and derivative remains visible."""
    torch.manual_seed(7)
    exact_logits = torch.randn(4, 4, dtype=torch.float64, requires_grad=True)
    exact = sinkhorn(exact_logits, iters=2, eps=0)
    assert not torch.allclose(exact.sum(-1), torch.ones(4, dtype=torch.float64), atol=1e-10, rtol=0)
    assert torch.allclose(exact.sum(-2), torch.ones(4, dtype=torch.float64), atol=1e-15, rtol=0)
    (exact.sum(-1) * torch.arange(1, 5, dtype=torch.float64)).sum().backward(retain_graph=True)
    assert exact_logits.grad.norm() > 1e-3
    exact_logits.grad.zero_()
    (exact.sum(-2) * torch.arange(1, 5, dtype=torch.float64)).sum().backward()
    assert exact_logits.grad.norm() < 1e-14

    for eps, iters in ((1e-3, 2), (1e-6, 20)):
        logits = torch.zeros(4, 4, dtype=torch.float64)
        projected = sinkhorn(logits, iters=iters, eps=eps)
        residual = max((projected.sum(-1) - 1).abs().max().item(),
                       (projected.sum(-2) - 1).abs().max().item())
        assert residual > 1e-15

    for eps, fixed in ((0.0, True), (1e-6, False)):
        sinkhorn_op = next(op for op in multi_stream(eps=eps).ops if op.kind == "sinkhorn")
        assert Sinkhorn().fixed_sums(sinkhorn_op) == ({sinkhorn_op.attrs["rows"].name} if fixed else set())


def test_positive_epsilon_sinkhorn_has_no_fixed_sum_derivative():
    torch.manual_seed(11)
    logits = torch.randn(4, 4, dtype=torch.float64, requires_grad=True)
    projected = sinkhorn(logits, iters=3, eps=1e-3)
    for dim in (-1, -2):
        logits.grad = None
        (projected.sum(dim) * torch.arange(1, 5, dtype=torch.float64)).sum().backward(retain_graph=True)
        assert logits.grad.norm() > 1e-8


def test_sinkhorn_copy_flow_requires_a_simultaneous_axis_permutation():
    graph = Graph()
    rows = graph.dim("rows")
    cols = graph.dim("cols")
    distinct = graph.sinkhorn(graph.input("z", (rows, cols), encoding="dense"), rows, cols, "distinct").producer
    assert Sinkhorn().copy_flow(distinct, [frozenset({"rows", "cols"})]) == frozenset()

    streams = graph.dim("streams")
    joint = graph.sinkhorn(graph.input("joint_z", (streams, streams), encoding="dense"),
                           streams, streams, "joint").producer
    assert Sinkhorn().copy_flow(joint, [frozenset({"streams"})]) == frozenset({"streams"})


@pytest.mark.parametrize("distinct_axes", [True, False])
def test_sinkhorn_copy_backward_centers_only_the_source_axis(distinct_axes):
    """Exact column sums annihilate source-constant cotangents for distinct and repeated matrix axes."""
    graph = Graph()
    rows = graph.dim("rows", width=1)
    cols = graph.dim("cols", width=1) if distinct_axes else rows
    projected = graph.sinkhorn(graph.input("logits", (rows, cols), encoding="dense"),
                               rows, cols, "projected", eps=0)
    op = projected.producer
    axes = frozenset({rows.name, cols.name})
    sym = copies.OpSymmetry((axes,), ({axis: None for axis in axes},), axes,
                            {axis: None for axis in axes}, ONE,
                            {axis: None for axis in axes}, {}, frozenset())

    grads, centered = Sinkhorn().copy_backward(
        op, [ONE], ONE, None, None, solve.Assumptions(), {}, sym)

    assert centered[0][rows.name] is None
    if distinct_axes:
        assert grads == [None]
        assert centered[0][cols.name] == Mono.of(width=-1)
    else:
        assert grads == [None]


@pytest.mark.parametrize("eps_scale", [Mono.of(width=-1), Mono.of(width=-2)])
def test_positive_epsilon_sinkhorn_copy_backward_keeps_source_constant_cotangent(eps_scale):
    """A finite positive-eps column step only suppresses, rather than annihilates, this cotangent."""
    graph = Graph()
    streams = graph.dim("streams")
    projected = graph.sinkhorn(graph.input("logits", (streams, streams), encoding="dense"),
                               streams, streams, "projected", eps=1e-6)
    op = projected.producer
    axes = frozenset({streams.name})
    sym = copies.OpSymmetry((axes,), ({streams.name: None},), axes,
                            {streams.name: None}, ONE,
                            {streams.name: None}, {}, frozenset())

    grads, centered = Sinkhorn().copy_backward(
        op, [ONE], ONE, None, None, solve.Assumptions(),
        {("projected", "eps"): eps_scale}, sym)

    assert grads[0] == ONE
    assert centered[0][streams.name] == eps_scale


def test_width_constant_positive_epsilon_sinkhorn_keeps_source_constant_cotangent():
    graph = Graph()
    streams = graph.dim("streams")
    projected = graph.sinkhorn(graph.input("logits", (streams, streams), encoding="dense"),
                               streams, streams, "projected", eps=1e-6)
    op = projected.producer
    axes = frozenset({streams.name})
    sym = copies.OpSymmetry((axes,), ({streams.name: None},), axes,
                            {streams.name: None}, ONE,
                            {streams.name: None}, {}, frozenset())

    grads, centered = Sinkhorn().copy_backward(
        op, [ONE], ONE, None, None, solve.Assumptions(), {}, sym)

    assert grads[0] == ONE
    assert centered[0][streams.name] == ONE


def test_positive_epsilon_sinkhorn_growing_size_uses_whole_gradient_bound():
    graph = Graph()
    streams = graph.dim("streams", width=1)
    projected = graph.sinkhorn(graph.input("logits", (streams, streams), encoding="dense"),
                               streams, streams, "projected", eps=1e-6)
    op = projected.producer
    axes = frozenset({streams.name})
    sym = copies.OpSymmetry((axes,), ({streams.name: None},), axes,
                            {streams.name: None}, ONE, {streams.name: None}, {}, frozenset())

    grads, centered = Sinkhorn().copy_backward(
        op, [ONE], ONE, None, None, solve.Assumptions(),
        {("projected", "eps"): Mono.of(width=-1)}, sym)

    assert grads[0] == Mono.of(width=-1)
    assert centered[0][streams.name] == grads[0]


def test_fixed_size_sinkhorn_source_constant_vjp_is_linear_in_epsilon():
    torch.manual_seed(23)
    logits = torch.randn(4, 4, dtype=torch.float64)
    cotangent = torch.arange(1, 5, dtype=torch.float64).expand(4, 4)
    epsilons = (1e-3, 3e-4, 1e-4)
    scaled_norms = []
    for eps in epsilons:
        x = logits.clone().requires_grad_()
        projected = sinkhorn(x, iters=3, eps=eps)
        (vjp,) = torch.autograd.grad((projected * cotangent).sum(), x)
        scaled_norms.append(vjp.norm().item() / eps)

    assert scaled_norms == pytest.approx([scaled_norms[0]] * len(scaled_norms), rel=0.025)


def test_sinkhorn_distinct_axes_vjp_uses_source_centered_cotangent():
    """The exact column normalization removes precisely the cotangent part constant along rows."""
    torch.manual_seed(19)
    size = 4
    logits = torch.randn(size, size, dtype=torch.float64, requires_grad=True)
    projected = sinkhorn(logits, iters=3, eps=0)
    column_varying = torch.arange(1, size + 1, dtype=torch.float64).expand(size, size)
    source_constant_grad, = torch.autograd.grad((projected * column_varying).sum(), logits, retain_graph=True)
    assert source_constant_grad.abs().max().item() < 1e-14

    row_varying = torch.arange(1, size + 1, dtype=torch.float64)[:, None].expand(size, size)
    source_centered_grad, = torch.autograd.grad((projected * row_varying).sum(), logits)
    assert source_centered_grad.norm().item() > 1e-3


def test_trained_gate_gradients_deviate_wholly():
    """At training scale the read gates deviate fully, and with them the gates' gradients."""
    d = derive_for(conformance_graph(), ADAM, init_independent_of=("depth",))
    assert d.deviation[("A", "n")] == ONE
    assert d.param_centered[("W_pre", "n")] == d.grad["W_pre"]
    assert d.param_centered[("W_res", "n")] == d.grad["W_res"]

def test_random_static_biases_break_the_symmetry():
    d = derive_for(conformance_graph(random_biases=True), ADAM, init_independent_of=("depth",))
    assert d.deviation[("S_pre", "n")] == ONE
    assert copies.onset(d.graph, d, ADAM).deficit == {}

def test_onset_of_the_copy_breaking():
    """A generic mixing (sigmoid gates) leaves the read gates a step-1 deficit; the executed Sinkhorn's rows are not
    normalised, so a copy-constant cotangent reaches the streams unequally and no gate keeps one."""
    d = derive_for(multi_stream(mixing="sigmoid"), ADAM, init_independent_of=("depth",))
    onset = copies.onset(d.graph, d, ADAM)
    assert onset.undetermined_after == 1
    assert set(onset.deficit) == {"W_pre1", "S_pre1", "W_pre2", "S_pre2", "W_head_pre", "S_head_pre"}
    assert set(onset.deficit.values()) == {(Mono.of(width="-1/4"),)}
    d = derive_for(conformance_graph(eps=0.0), ADAM, init_independent_of=("depth",))
    assert copies.onset(d.graph, d, ADAM).deficit == {}


def test_positive_epsilon_keeps_the_certified_init_gate_gradients():
    def init_grads(**graph):
        d = derive_for(conformance_graph(**graph), ADAM, init_independent_of=("depth",))
        i = derive_for(conformance_graph(**graph), ADAM, replace(d.assumptions, gradient_scale=INIT),
                       init_independent_of=("depth",))
        return {name: i.grad[name].get("width") for name in ("W_res", "S_res", "W_pre")}
    assert init_grads(eps=0.0) == dict.fromkeys(("W_res", "S_res", "W_pre"), Fraction(-1))
    assert init_grads(eps=1e-6) == {"W_res": Fraction(-1, 2), "S_res": Fraction(-1, 2),
                                    "W_pre": Fraction(-1)}


def test_gaussian_sign_correlation_has_square_root_deficit():
    """The Gaussian sign-correlation lemma has a square-root correlation deficit."""
    torch.manual_seed(0)
    count = 2_000_000
    x = torch.randn(count)
    z = torch.randn(count)
    deficits = torch.tensor([1e-1, 3e-2, 1e-2, 3e-3])
    measured = []
    for deficit in deficits:
        rho = 1 - deficit
        y = rho * x + torch.sqrt(1 - rho.square()) * z
        measured.append(1 - (x.sign() * y.sign()).mean())
    slope = (torch.log(torch.stack(measured)[-1] / measured[0])
             / torch.log(deficits[-1] / deficits[0]))
    assert slope.item() == pytest.approx(0.5, abs=0.04)


def test_chain_direction_adam_first_step_has_the_predicted_copy_power():
    """The executed Adam direction has the predicted square-root correlation deficit."""
    torch.manual_seed(1)
    count = 100_000
    x, z = torch.randn(count), torch.randn(count)
    measured = []
    deficits = torch.tensor([1e-1, 3e-2, 1e-2, 3e-3])
    for deficit in deficits:
        rho = 1 - deficit
        grads = (x, rho * x + torch.sqrt(1 - rho.square()) * z)
        updates = [chain_direction("adam", grad, {}, 1, (0.9, 0.99), 1e-12) for grad in grads]
        measured.append(1 - (updates[0] * updates[1]).mean())
    slope = torch.log(measured[-1] / measured[0]) / torch.log(deficits[-1] / deficits[0])
    assert slope.item() == pytest.approx(0.5, abs=0.05)


def test_copy_onset_uses_the_named_parameter_transform():
    d = derive_for(multi_stream(mixing="sigmoid"), ADAM, init_independent_of=("depth",))
    adam = copies.onset(d.graph, d, ADAM)
    linear = copies.onset(d.graph, d, ADAM, linear_steps=True)
    assert adam.deficit["W_pre1"] == (Mono.of(width="-1/4"),)
    assert linear.undetermined_after is None

def test_copy_deviation_nonconvergence_is_reported(monkeypatch):
    sweep_changes = solve._sweep_changes

    def converged_changes(*args):
        monkeypatch.setattr(solve, "MAX_STREAM_ITERATIONS", 100)
        try:
            return sweep_changes(*args)
        finally:
            monkeypatch.setattr(solve, "MAX_STREAM_ITERATIONS", 1)

    monkeypatch.setattr(solve, "MAX_STREAM_ITERATIONS", 1)
    monkeypatch.setattr(solve, "_sweep_changes", converged_changes)
    d = derive_for(conformance_graph(), ADAM, init_independent_of=("depth",))
    assert any("copy deviations along n" in issue and "fixed point" in issue for issue in d.issues)


def test_trained_copy_deviation_nonconvergence_is_an_error(monkeypatch):
    d = derive_for(conformance_graph(), ADAM, init_independent_of=("depth",))
    evaluate = solve.evaluate

    def converged_evaluate(*args, **kwargs):
        monkeypatch.setattr(solve, "MAX_STREAM_ITERATIONS", 100)
        try:
            return evaluate(*args, **kwargs)
        finally:
            monkeypatch.setattr(solve, "MAX_STREAM_ITERATIONS", 1)

    monkeypatch.setattr(solve, "MAX_STREAM_ITERATIONS", 1)
    monkeypatch.setattr(solve, "evaluate", converged_evaluate)
    with pytest.raises(DerivationError, match=r"copies\.onset:.*did not reach a fixed point"):
        copies.onset(d.graph, d, ADAM, linear_steps=True)

def test_stream_change_nonconvergence_is_reported(monkeypatch):
    graph = multi_stream()
    monkeypatch.setattr(solve, "MAX_STREAM_ITERATIONS", 1)
    monkeypatch.setattr(solve, "_propagate", lambda *args: ({}, {}, {"stream": ONE}))
    ctx = solve._sweep_changes(graph, {}, solve.Assumptions(), {}, None, {})[0]
    assert any("stream changes did not reach a fixed point" in issue and "last state:" in issue for issue in ctx.issues)


def test_centered_backward_nonconvergence_is_reported(monkeypatch):
    graph = conformance_graph()
    stream_output = next(op.output for op in graph.ops if solve._in_stream(op))
    grad = {op.output: None for op in graph.ops}
    centered = {(stream_output, "copies"): ONE}
    monkeypatch.setattr(solve, "MAX_STREAM_ITERATIONS", 1)
    monkeypatch.setattr(solve, "_backward_sweep", lambda *args: (grad, centered))
    ctx = solve._EvalContext(graph, solve.Assumptions(), {})
    solve._backward(graph, {}, {}, ctx)
    assert any("stream gradients did not reach a fixed point" in issue and "copies" in issue for issue in ctx.issues)


def test_stream_noise_nonconvergence_is_reported(monkeypatch):
    graph = conformance_graph()
    fwd = {tensor: ONE for tensor in graph.tensors.values()}
    change = {tensor: {} for tensor in graph.tensors.values()}
    monkeypatch.setattr(solve, "MAX_STREAM_ITERATIONS", 1)
    monkeypatch.setattr(solve, "_noise_channels", lambda graph: ("test-noise",))
    monkeypatch.setattr(solve, "_noise_terms", lambda *args: [ONE])
    ctx = solve._EvalContext(graph, solve.Assumptions(), {})
    solve._propagate_noise(graph, {}, ctx, fwd, change)
    assert any("test-noise did not reach a fixed point" in issue and "last state" in issue for issue in ctx.issues)


def test_zero_initialized_per_copy_matrix_gets_a_centered_gradient():
    d = derive_for(multi_stream(eps=0), ADAM, init_independent_of=("depth",))
    assert d.param_centered[("S_res1", "n")] == d.grad["S_res1"]

def _nonlinear_centered_graph(kind, source):
    graph = Graph()
    d, n = graph.dim("d", width=1), graph.dim("n")
    value = graph.expand(graph.input("x", (d,), encoding="dense"), (n, d), "copies")
    if source == "input":
        value = graph.add(value, graph.input("dx", (n, d), encoding="dense"), "deviating_input")
    value = graph.bias(value, "probe", dims=(n, d), zero_init=True)
    nonlinear_input = value
    if kind == "act":
        value = graph.act(value, "relu", "nonlinear")
    else:
        value = graph.norm(value, "normalised", over=(d,), gain=False)
    if source == "cotangent":
        value = graph.bias(value, "breaking", dims=(n, d), zero_init=False)
        value = graph.act(value, "relu", "downstream")
    graph.loss(value)
    _, initial = _derive(graph)
    return initial, nonlinear_input


@pytest.mark.parametrize("kind", ["act", "norm"])
def test_nonlinear_centered_backward_from_input_deviation(kind):
    d, nonlinear_input = _nonlinear_centered_graph(kind, "input")
    assert d.deviation[(nonlinear_input.name, "n")] == ONE
    assert d.param_centered[("probe", "n")] == d.grad["probe"]


@pytest.mark.parametrize("kind", ["act", "norm"])
def test_nonlinear_centered_backward_from_cotangent_deviation(kind):
    d, nonlinear_input = _nonlinear_centered_graph(kind, "cotangent")
    assert d.deviation[(nonlinear_input.name, "n")] is None
    assert d.param_centered[("probe", "n")] == d.grad["probe"]


@pytest.mark.parametrize("kind", ["act", "norm"])
def test_nonlinear_centered_backward_matches_torch_first_order(kind):
    """A copy-expanded input and cotangent give the first-order centred VJP used by the primitive rule."""
    torch.manual_seed(19)
    copies_count, features = 8, 64
    base = torch.randn(1, features, dtype=torch.float64)
    cotangent = torch.randn(1, features, dtype=torch.float64)
    dx = torch.randn(copies_count, features, dtype=torch.float64)
    dg = torch.randn(copies_count, features, dtype=torch.float64)

    def centered_vjp(eps):
        x = (base.expand(copies_count, -1) + eps * dx).requires_grad_()
        g = cotangent.expand(copies_count, -1) + eps * dg
        y = torch.sigmoid(x) if kind == "act" else torch.nn.functional.rms_norm(x, (features,))
        (vjp,) = torch.autograd.grad(y, x, g)
        return (vjp - vjp.mean(0, keepdim=True)).norm()

    large, small = centered_vjp(4e-2), centered_vjp(1e-2)
    order = torch.log(large / small) / torch.log(torch.tensor(4.0, dtype=torch.float64))

    graph = Graph()
    feature, copy = graph.dim("d", width=1), graph.dim("n")
    value = graph.expand(graph.input("x", (feature,), encoding="dense"), (copy, feature), "copies")
    value = (graph.act(value, "sigmoid", "nonlinear") if kind == "act" else
             graph.norm(value, "normalised", over=(feature,), gain=False))
    op = value.producer
    deviation = Mono.of(width=-1)
    sym = copies.OpSymmetry((frozenset({"n"}),), ({"n": deviation},), frozenset({"n"}),
                            {"n": deviation}, ONE, {"n": deviation}, {}, frozenset())
    from tensor_engine.primitives import of
    _, centered = of(op).copy_backward(op, [ONE], ONE, None, None, solve.Assumptions(), {}, sym)
    predicted = -float(centered[0]["n"].get("width"))
    assert order.item() == pytest.approx(predicted, abs=0.04)


@pytest.mark.parametrize("kind", ["gain", "norm"])
def test_copy_indexed_constant_parameter_keeps_stream_exact(kind):
    """A deterministic copy-indexed parameter is exact initially; its later updates are a separate deviation source."""
    graph = Graph()
    d, n = graph.dim("d", width=1), graph.dim("n")
    value = graph.expand(graph.input("x", (d,), encoding="dense"), (n, d), "copies")
    if kind == "gain":
        value = graph.gain(value, "gain", dims=(n,))
    else:
        value = graph.norm(value, "norm", over=(d,), gain_dims=(n, d))
    stream = graph.stream(value, "stream", depth=Mono.of(depth=1))
    mixing = graph.sinkhorn(graph.input("logits", (n, n), encoding="dense"), n, n, "mixing", eps=0)
    result = graph.hyper_residual(stream, mixing, graph.input("zero_sum_write", (n,), encoding="dense"),
                                  graph.input("branch", (d,), encoding="dense"), "res")
    graph.loss(result)

    flow = next(flow for flow in copies.flows(graph) if flow.axis == "n")
    assert flow.per_copy[kind] is False
    assert value.name in flow.exact
    d_ = derive_for(graph, ADAM)
    initial = solve.evaluate(graph, d_.scales, replace(d_.assumptions, gradient_scale=INIT),
                             d_.evaluated_factors)
    updates = {(name, flow.axis): (ONE if name == kind else None) for name in flow.per_copy}
    trained = solve.evaluate(graph, d_.scales, d_.assumptions, d_.evaluated_factors,
                             copy_updates=updates)
    assert initial.deviation[(value.name, "n")] is None
    assert trained.deviation[(value.name, "n")] == ONE


@pytest.mark.parametrize("broadcast", [False, True])
def test_a_single_stream_gated_residual_needs_no_copy_term(broadcast, monkeypatch):
    """x + g(x) f(x): no copies, no copy flow. A gate broadcast over the features is an expand (copies along the
    features), but no op reads its deviation: the derivation is the one without the copy analysis."""
    graph = gated_residual(broadcast)
    assert bool(copies.flows(graph)) == broadcast
    with_copies, with_copies_init = _derive(graph)
    monkeypatch.setattr(copies, "flows", lambda g: ())
    without, without_init = _derive(graph)
    for a, b in ((with_copies, without), (with_copies_init, without_init)):
        assert {n: (r.sigma, r.mu, r.grad) for n, r in a.params.items()} == \
            {n: (r.sigma, r.mu, r.grad) for n, r in b.params.items()}
        assert (a.forward, a.delta, a.grad) == (b.forward, b.delta, b.grad)

"""Exchangeable copies (`tensor_engine.copies`): the deviation from the symmetric point, derived from the graph and the
primitives' own rules, never from the op that made the copies."""
from dataclasses import replace
from fractions import Fraction

import pytest
import torch

from tensor_engine import Assumptions, Graph, copies, core, derive_for, solve
from tensor_engine.errors import DerivationError
from tensor_engine.objectives import CROSS_ENTROPY
from tensor_engine.calculus import ADAM
from tensor_engine.exponents import Mono, ONE
from tensor_engine.primitives import PRIMITIVES
from tensor_engine.primitives.add import Add
from tensor_engine.primitives.base import SCALE
from tensor_engine.primitives.expand import expand_copies
from tensor_engine.primitives.lerp import Lerp
from tensor_engine.primitives.hyper_residual import conformance_graph, identity
from tensor_engine.primitives.sinkhorn import Sinkhorn
from tensor_engine.rules import Channel, ParamScales
from tensor_engine.torch_ops import sinkhorn

from tensor_engine.model_zoo.models import gated_residual, multi_stream
from tests import copy_deviation_audit as audit
from tests.cached import cache

INIT = "init"


def _derive(graph, **kwargs):
    d = derive_for(graph, ADAM, **kwargs)
    return d, derive_for(graph, ADAM, replace(d.assumptions, gradient_scale=INIT), **kwargs)


def test_generic_copy_graph_derives_its_copies_from_expand():
    d = derive_for(multi_stream(blocks=1, eps=0), ADAM, init_independent_of=("depth",))
    assert d.deviation[("copies", "n")] is None
    assert d.deviation[("X1", "n")] == ONE


def test_output_only_copy_axis_still_requires_a_grown_matrix(monkeypatch):
    """No input carries n, but W[n, e, d] can split it; losing the core must not turn a refusal into a bound."""
    graph = Graph()
    d, n, e = graph.dim("d", width=1), graph.dim("n"), graph.dim("e", width=1)
    x = graph.input("x", d, encoding="dense")
    op = graph.linear(x, (n, e), "W", zero_init=True).producer
    sym = copies.OpSymmetry((frozenset(),), ({},), ({},), frozenset({"n"}), {"n": None}, ONE, {"n": None},
                            {"n": None}, frozenset())

    def pull(state):
        return PRIMITIVES[op.kind].copy_backward(
            op, [ONE], ONE, ParamScales(None, ONE), ONE, solve.Assumptions(), {}, state)

    for lib in (core._LIB, None):
        monkeypatch.setattr(core, "_LIB", lib)
        with pytest.raises(DerivationError, match="zero-initialized per-copy weight W"):
            pull(sym)
        assert pull(replace(sym, param_relative={"n": ONE}))[1] == [{}]


def test_missing_core_does_not_drop_a_broadcast_flow(monkeypatch):
    graph = Graph()
    n, d = graph.dim("n"), graph.dim("d", width=1)
    x = graph.input("x", d, encoding="dense")
    expanded = graph.expand(x, (n, d), "copies", new=(0,))
    graph.bias(expanded, "split", dims=(n, d), zero_init=False)
    assert copies.flows(graph)[0].axis == "n"
    monkeypatch.setattr(core, "_LIB", None)
    with pytest.raises(DerivationError, match=core.UNAVAILABLE.name):
        copies.flows(graph)


def test_missing_core_refuses_copies_it_cannot_track(monkeypatch):
    """A join of one singleton makes copies with no broadcast, and an op keeps or drops an input's: without the core
    both are unknown, not absent (`onset` refuses on copies)."""
    graph = Graph()
    s, members = graph.dim("s", base_size=1), graph.dim("members", base_size=4)
    x = graph.input("x", s, encoding="dense")
    joined = graph.concat([x] * 4, (members,), "copies").producer
    scaled = graph.scale(joined.output, name="scaled").producer
    rule = PRIMITIVES[joined.kind]
    assert rule.copy_flow(joined, [frozenset()] * 4, True) == {0}
    assert PRIMITIVES[scaled.kind].copy_flow(scaled, [frozenset({0})], True) == {0}
    monkeypatch.setattr(core, "_LIB", None)
    for op, ins in ((joined, [frozenset()] * 4), (scaled, [frozenset({0})])):
        with pytest.raises(DerivationError, match=core.UNAVAILABLE.name):
            PRIMITIVES[op.kind].copy_flow(op, ins, True)


def test_a_first_winner_is_not_read_one_slice_at_a_time():
    """`diff`'s first eligible maximum makes equal entries a one-hot pullback: along its labels the slices are not
    copies; along another label it acts slice by slice."""
    from tensor_engine.defn import copy, term
    graph = Graph()
    n, d = graph.dim("n", base_size=3), graph.dim("d", width=1)
    op = graph.scale(graph.input("x", (n, d), encoding="dense"), name="y").producer
    ln, ld = term.features(op.inputs[0].dims)
    x = term.Input((ln, ld), 0)
    along, off = copy.support(op, term.co("winner", x, x, attr=(ln,)), (ln, ld), (frozenset({0, 1}),), True)
    assert copy.UNKNOWN in along and not off


def test_feature_reduction_annihilates_centered_gradient_in_derive_for(monkeypatch):
    graph = Graph()
    copies_dim, features = graph.dim("n"), graph.dim("d", width=1)
    shared = graph.expand(graph.input("x", features, encoding="dense"), (copies_dim, features), "copies", new=(0,))
    mixed = graph.add(shared, graph.input("z", (copies_dim, features), encoding="dense"), "mixed")
    reduced = graph.feature_reduce(mixed, copies_dim, features, "mean", "mean", (2,), False)
    graph.loss(graph.linear(reduced, graph.dim("out"), "W_out"))

    seen = []
    original = Add.copy_backward

    def record(self, op, xs, g, p, factor, a, numeric_scales, sym):
        if op.output.name == "mixed":
            seen.append(sym.centered["n"])
        return original(self, op, xs, g, p, factor, a, numeric_scales, sym)

    monkeypatch.setattr(Add, "copy_backward", record)
    derivation = derive_for(graph, ADAM)
    assert seen and all(part is None for part in seen)
    assert derivation.deviation[("copies", "n")] is None
    assert derivation.deviation[("mixed", "n")] == ONE
    assert derivation.grad["mixed"] == Mono.of(width=Fraction(-1, 2))


def test_rope_rotary_copy_axis_keeps_the_whole_gradient_bound():
    """A constant cotangent is not constant after rotations that vary along the centered axis."""
    from tensor_engine.torch_ops import rope

    x = torch.randn(2, 5, 8, dtype=torch.float64, requires_grad=True)
    (vjp,) = torch.autograd.grad(rope(x, lead=0), x, torch.ones_like(x))
    assert (vjp - vjp.mean(-1, keepdim=True)).abs().max().item() > 1e-3

    graph = Graph()
    rotary = graph.dim("n", width=1)
    op = graph.rope(graph.input("copies", rotary, encoding="dense"), "rotated", over=rotary).producer
    sym = copies.OpSymmetry((frozenset({"n"}),), ({"n": None},), ({"n": None},), frozenset({"n"}), {"n": None}, ONE,
                            {"n": None}, {}, frozenset())
    _, predicted = PRIMITIVES["rope"].copy_backward(
        op, [ONE], ONE, None, None, solve.Assumptions(), {}, sym)
    assert predicted[0]["n"] == ONE


PERTURBATION = Fraction(-1, 2)      # width exponent of the measured inputs' part that varies over the copies


def _lerp_rule(centered_cotangent):
    """(whole gradients of a and b, their centered parts) from lerp's copy rule, a weight of width^PERTURBATION per
    copy."""
    graph = Graph()
    copies_dim = graph.dim("n", width=1)
    a = graph.input("a", copies_dim, encoding="dense")
    b = graph.input("b", copies_dim, encoding="dense")
    op = graph.lerp(a, b, "mixed", "w", dims=(copies_dim,)).producer
    sym = copies.OpSymmetry((frozenset({"n"}),) * 2, ({"n": ONE},) * 2, ({"n": ONE},) * 2, frozenset({"n"}),
                            {"n": ONE}, ONE, {"n": centered_cotangent}, {"n": ONE}, frozenset())
    grads, centered = Lerp().copy_backward(
        op, [ONE, ONE], ONE, ParamScales(Mono.of(width=PERTURBATION), None), None, solve.Assumptions(), {}, sym)
    return grads, [part["n"] for part in centered]


@pytest.mark.parametrize("centered_cotangent", [None, Mono.of(width=-1)], ids=("constant", "varying"))
def test_lerp_copy_indexed_weight_centered_rule(centered_cotangent):
    weight = Mono.of(width=PERTURBATION)
    assert _lerp_rule(centered_cotangent) == ([ONE, weight], [weight, weight])


def test_lerp_copy_indexed_weight_graph_derives_weight_scaled_centered_vjps(monkeypatch):
    """The mean over the n copies of lerp(a, b, w_c) is a (1 - mean w) + b mean w, Theta(1) (an LLN sum of copies,
    `FeatureReduce.init_parity`; read n^-1/2 as a CLT sum before, with the readout's output): the centered cotangents
    are n^-1."""
    graph = Graph()
    copies_dim, features = graph.dim("n", width=1), graph.dim("d")
    a = graph.expand(graph.input("a0", features, encoding="dense"), (features, copies_dim), "a", new=(1,))
    b = graph.expand(graph.input("b0", features, encoding="dense"), (features, copies_dim), "b", new=(1,))
    mixed = graph.lerp(a, b, "mixed", "w", dims=(copies_dim,))
    reduced = graph.feature_reduce(mixed, copies_dim, features, "mean", "mean", (3,), False)
    graph.loss(graph.linear(reduced, graph.dim("out"), "W_out"))

    seen = []
    original = Lerp.copy_backward

    def record(self, *args):
        result = original(self, *args)
        seen.append(result[1])
        return result

    monkeypatch.setattr(Lerp, "copy_backward", record)
    assumptions = replace(solve.Assumptions(), gradient_scale=INIT)
    derive_for(graph, ADAM, assumptions, init={"w": Mono.of(width=Fraction(-1, 2))})
    expected = Mono.of(width=-1)
    assert seen
    assert seen[0] == [{"n": expected}, {"n": expected}]


@pytest.mark.parametrize(
    ("kind", "inputs", "parameter", "expected_constant", "expected_varying"),
    [
        pytest.param("depth_stack", 1, False, [None], [Mono.of(width=-1)], id="depth-stack"),
        pytest.param("depth_push", 2, False, [None, None], [Mono.of(width=-1)] * 2, id="depth-push"),
        pytest.param("position_reduce", 1, False, [None], [Mono.of(width=-1)], id="position-reduce"),
        pytest.param("spatial_transform", 1, False, [None], [Mono.of(width=-1)], id="spatial-transform"),
        pytest.param("stop_gradient", 1, False, [None], [None], id="stop-gradient"),
        pytest.param("zero", 1, False, [None], [None], id="zero"),
        pytest.param("shortconv", 1, True, [Mono.of(width=Fraction(-1, 2))],
                     [Mono.of(width=Fraction(-1, 2))], id="shortconv-copy-indexed-taps"),
    ],
)
def test_new_affine_primitives_center_constant_and_varying_cotangents(
        kind, inputs, parameter, expected_constant, expected_varying):
    graph = Graph()
    copy_dim = graph.dim("n", width=1)
    tensors = tuple(graph.input(f"x{i}", copy_dim, encoding="dense") for i in range(inputs))
    attrs = {"kernel": graph.dim("kernel")} if kind == "shortconv" else {}
    param = graph._param("w", (copy_dim, attrs["kernel"])) if parameter else None
    if kind == "position_reduce":
        op = graph.position_reduce(tensors[0], "y", operation="sum").producer
    elif kind == "spatial_transform":
        spatial = graph.reshape(tensors[0], tensors[0].dims, "spatial")
        spatial.producer.attrs.update(physical_shape=("batch", copy_dim, 2, 2), source_batch_axis=0)
        op = graph.spatial_transform(spatial, "y", ("interpolate", (1, 1)), input_shape=("batch", copy_dim, 2, 2),
                                     input_sizes=(2, 8, 2, 2)).producer
    elif kind == "depth_stack":
        op = graph.depth_stack(tensors[0], "y", depth=Mono.of(depth=1)).producer
    elif kind == "depth_push":
        stack = graph.depth_stack(tensors[0], "stack", depth=Mono.of(depth=1))
        op = graph.depth_push(stack, tensors[1], "y").producer
    else:
        op = graph._op(kind, tensors, copy_dim, "y", param=param, **attrs).producer
    weight = Mono.of(width=Fraction(-1, 2))
    scales = ParamScales(weight, None) if parameter else None
    axes = (frozenset({"n"}),) * inputs
    devs = ({"n": ONE},) * inputs
    relative = {"n": ONE} if parameter else {}

    for part, expected in ((None, expected_constant), (Mono.of(width=-1), expected_varying)):
        sym = copies.OpSymmetry(axes, devs, devs, frozenset({"n"}), {"n": ONE}, ONE, {"n": part}, relative,
                                frozenset())
        grads, centered = PRIMITIVES[kind].copy_backward(
            op, [ONE] * inputs, ONE, scales, ONE, solve.Assumptions(), {}, sym)
        actual = [by_axis.get("n") for by_axis in centered]
        assert actual == expected
        if kind in ("stop_gradient", "zero"):
            assert grads == []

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


def test_positive_epsilon_sinkhorn_has_no_fixed_sum_derivative():
    torch.manual_seed(11)
    logits = torch.randn(4, 4, dtype=torch.float64, requires_grad=True)
    projected = sinkhorn(logits, iters=3, eps=1e-3)
    for dim in (-1, -2):
        logits.grad = None
        (projected.sum(dim) * torch.arange(1, 5, dtype=torch.float64)).sum().backward(retain_graph=True)
        assert logits.grad.norm() > 1e-8


def _spread(x: torch.Tensor, axis: int) -> float:
    """The largest difference between x's slices along ``axis``."""
    return (x - x.narrow(axis, 0, 1)).abs().max().item()


@pytest.mark.parametrize("eps", [0.0, 0.1])
@pytest.mark.parametrize("given", [(), (0,), (1,), (2,), (1, 2)])
def test_sinkhorn_copy_rule_matches_the_executed_projection(given, eps):
    """The positional copy rule (batch axis 0, rows 1, cols 2; distinct row and column dims) predicts exactly the axes
    along which the executed projection of logits that are copies along ``given`` has identical slices (up to rounding,
    `assumptions.EXACT_COPIES`; the others differ, at O(eps) where eps alone splits them)."""
    g = Graph()
    batch, rows, cols = g.dim("batch"), g.dim("rows"), g.dim("cols")
    op = g.sinkhorn(g.input("z", (batch, rows, cols), encoding="dense"), rows, cols, "s", iters=3, eps=eps).producer
    predicted = Sinkhorn().copy_flow(op, [frozenset(given)], True)
    size = [3, 4, 4]
    shape = [1 if k in given else n for k, n in enumerate(size)]
    logits = torch.randn(shape, generator=torch.Generator().manual_seed(0), dtype=torch.float64).expand(size)
    spread = [_spread(sinkhorn(logits, iters=3, eps=eps), k) for k in range(3)]
    assert {k for k in range(3) if spread[k] < 1e-15} == predicted
    assert min((spread[k] for k in range(3) if k not in predicted), default=1) > 1e-5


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
    sym = copies.OpSymmetry((axes,), ({axis: None for axis in axes},), ({axis: None for axis in axes},), axes,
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
def test_positive_epsilon_sinkhorn_copy_backward_scales_source_constant_cotangent_by_eps(eps_scale):
    """A finite positive-eps column step only suppresses, rather than annihilates, this cotangent: at fixed size its
    logit gradient is the eps scale times the cotangent (claims.SINKHORN_EXECUTED), not the whole gradient."""
    graph = Graph()
    streams = graph.dim("streams")
    projected = graph.sinkhorn(graph.input("logits", (streams, streams), encoding="dense"),
                               streams, streams, "projected", eps=1e-6)
    op = projected.producer
    axes = frozenset({streams.name})
    sym = copies.OpSymmetry((axes,), ({streams.name: None},), ({streams.name: None},), axes,
                            {streams.name: None}, ONE,
                            {streams.name: None}, {}, frozenset())

    grads, centered = Sinkhorn().copy_backward(
        op, [ONE], ONE, None, None, solve.Assumptions(),
        {("projected", "eps"): eps_scale}, sym)

    assert grads[0] == eps_scale
    assert centered[0][streams.name] == eps_scale


def test_width_constant_positive_epsilon_sinkhorn_keeps_source_constant_cotangent():
    graph = Graph()
    streams = graph.dim("streams")
    projected = graph.sinkhorn(graph.input("logits", (streams, streams), encoding="dense"),
                               streams, streams, "projected", eps=1e-6)
    op = projected.producer
    axes = frozenset({streams.name})
    sym = copies.OpSymmetry((axes,), ({streams.name: None},), ({streams.name: None},), axes,
                            {streams.name: None}, ONE,
                            {streams.name: None}, {}, frozenset())

    grads, centered = Sinkhorn().copy_backward(
        op, [ONE], ONE, None, None, solve.Assumptions(), {}, sym)

    assert grads[0] == ONE
    assert centered[0][streams.name] == ONE


def test_positive_epsilon_sinkhorn_growing_size_uses_whole_gradient_bound():
    """Only declared iteration growth absorbs the growing matrix's dimension factors."""
    graph = Graph()
    streams = graph.dim("streams", width=1)
    projected = graph.sinkhorn(graph.input("logits", (streams, streams), encoding="dense"),
                               streams, streams, "projected", eps=1e-6)
    op = projected.producer
    axes = frozenset({streams.name})
    sym = copies.OpSymmetry((axes,), ({streams.name: None},), ({streams.name: None},), axes,
                            {streams.name: None}, ONE, {streams.name: None}, {}, frozenset())

    grads, centered = Sinkhorn().copy_backward(
        op, [ONE], ONE, None, None, solve.Assumptions(),
        {("projected", "eps"): Mono.of(width=-1)}, sym)

    assert grads[0] == Mono.of(width=-1)
    assert centered[0][streams.name] == grads[0]

    decay = Mono.of(width="1/2")
    scale = Mono.of(depth=-1)
    contracted, _ = Sinkhorn().copy_backward(
        op, [ONE], ONE, None, None, solve.Assumptions(sinkhorn_defect_decay=decay),
        {("projected", "eps"): scale}, sym)
    assert contracted[0] == grads[0] + scale - decay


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


@cache
def _mhc(eps: float = 0.0):
    """The conformance stack's training-scale derivation (read only)."""
    return derive_for(conformance_graph(eps=eps), ADAM, init_independent_of=("depth",))


def test_trained_gate_gradients_deviate_wholly():
    """At training scale the read gates deviate fully."""
    d = _mhc()
    assert d.deviation[("A", "n")] == ONE


def test_random_static_biases_break_the_symmetry():
    d = derive_for(conformance_graph(random_biases=True), ADAM, init_independent_of=("depth",))
    assert d.deviation[("S_pre", "n")] == ONE


def test_positive_epsilon_keeps_the_certified_init_gate_gradients():
    def init_grads(eps):
        d = _mhc(eps)
        i = derive_for(conformance_graph(eps=eps), ADAM, replace(d.assumptions, gradient_scale=INIT),
                       init_independent_of=("depth",))
        return {name: i.grad[name].get("width") for name in ("W_res", "S_res", "W_pre")}
    assert init_grads(eps=0.0) == dict.fromkeys(("W_res", "S_res", "W_pre"), Fraction(-1))
    assert init_grads(eps=1e-6) == {"W_res": Fraction(-1, 2), "S_res": Fraction(-1, 2),
                                    "W_pre": Fraction(-1)}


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


def test_stream_change_nonconvergence_is_reported(monkeypatch):
    """A stream growing by n each sweep: the exact solve derives that it has no finite fixed point, the reported reason
    (not a sweep count)."""
    graph = multi_stream(blocks=1)

    def grown(graph, scales, ctx, streams, injected, forward, held):
        previous = streams.get("stream", {})
        return {}, {}, {"stream": {c: previous[c] + Mono.of(width=1) if c in previous else ONE
                                   for c in (Channel.PROP, Channel.PROP_GROWN)}}
    monkeypatch.setattr(solve, "_propagate", grown)
    ctx = solve._sweep_changes(graph, {}, solve.resolve_assumptions(graph, solve.Assumptions()), {}, None, {})[0]
    (reason,) = ctx.unsettled
    assert reason in ctx.issues and reason.startswith("residual stream changes diverge (derived): ")
    assert "no finite least solution" in reason and "last iterate:" in reason


def test_backward_sweeps_settle_a_centered_only_stream(monkeypatch):
    """A centered part alone takes another sweep, independent of the copy round cap."""
    graph = conformance_graph()
    stream_output = next(op.output for op in graph.ops if solve._in_stream(op))
    stream = graph.stream_of(stream_output).name
    grad = {op.output: None for op in graph.ops}
    centered = {(stream_output, "copies"): ONE}
    states = []

    def sweep(graph, fwd, scales, ctx, repeated, stream_of, streams, *args):
        states.append(streams)
        return grad, centered, {}

    monkeypatch.setattr(solve, "_backward_sweep", sweep)
    ctx = solve._EvalContext(graph, solve.Assumptions(), {})
    assert solve._backward(graph, {}, {}, ctx) == (grad, centered)
    assert ctx.settled and states == [{}, {(stream, "copies"): ONE}]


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


def _nonlinear_centered_graph(kind, source):
    graph = Graph()
    d, n = graph.dim("d", width=1), graph.dim("n")
    value = graph.expand(graph.input("x", (d,), encoding="dense"), (n, d), "copies", new=(0,))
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
    graph.loss(value, CROSS_ENTROPY)
    _, initial = _derive(graph)
    return initial, nonlinear_input


@pytest.mark.parametrize("kind", ["act", "norm"])
def test_nonlinear_centered_backward_from_input_deviation(kind):
    d, nonlinear_input = _nonlinear_centered_graph(kind, "input")
    assert d.deviation[(nonlinear_input.name, "n")] == ONE


@pytest.mark.parametrize("kind", ["act", "norm"])
def test_nonlinear_centered_backward_from_cotangent_deviation(kind):
    d, nonlinear_input = _nonlinear_centered_graph(kind, "cotangent")
    assert d.deviation[(nonlinear_input.name, "n")] is None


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
    value = graph.expand(graph.input("x", (feature,), encoding="dense"), (copy, feature), "copies", new=(0,))
    value = (graph.act(value, "sigmoid", "nonlinear") if kind == "act" else
             graph.norm(value, "normalised", over=(feature,), gain=False))
    op = value.producer
    deviation = Mono.of(width=-1)
    sym = copies.OpSymmetry((frozenset({"n"}),), ({"n": deviation},), ({"n": deviation},), frozenset({"n"}),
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
    value = graph.expand(graph.input("x", (d,), encoding="dense"), (n, d), "copies", new=(0,))
    if kind == "gain":
        value = graph.gain(value, "gain", dims=(n,))
    else:
        value = graph.norm(value, "norm", over=(d,), gain_dims=(n, d))
    stream = graph.stream(value, "stream", depth=Mono.of(depth=1))
    mixing = graph.sinkhorn(graph.input("logits", (n, n), encoding="dense"), n, n, "mixing", eps=0)
    result = graph.hyper_residual(stream, mixing, graph.input("zero_sum_write", (n,), encoding="dense"),
                                  graph.input("branch", (d,), encoding="dense"), "res")
    graph.loss(result, CROSS_ENTROPY)

    flow = next(flow for flow in copies.flows(graph) if flow.axis == "n")
    assert flow.per_copy[kind] is False
    assert value.name in flow.exact
    d_ = derive_for(graph, ADAM)
    initial = solve.evaluate(graph, d_.scales, replace(d_.assumptions, gradient_scale=INIT),
                             d_.evaluated_factors)
    assert initial.deviation[(value.name, "n")] is None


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


def test_copy_axes_are_positions_not_names():
    """Copy axes are positions: (n,) -> (n, n) is a copy along its new axis 0, not its kept axis 1 (a name-keyed set
    could say neither); a shared weight whose output dim is named like the copy axis keeps the copies along the prefix
    (a name-keyed set dropped them); a repeated axis (kv heads -> heads, groups of equal slices) is no copy axis (a
    name-keyed set claimed one), unless the repeated input axis is a copy itself; a sliced bias along the copy axis
    (indexing it through its bias_dims) breaks the copies, unless zero. The expands checked on the executed op."""
    g = Graph()
    n, d = g.dim("n", base_size=4), g.dim("d", width=1)
    kv, heads = g.dim("kv", base_size=2), g.dim("heads", base_size=4)
    v = g.linear(g.input("tokens", g.dim("vocab")), n, "W_v")
    rows = g.expand(v, (n, n), "rows", new=(0,))
    start = g.expand(g.linear(g.input("x", d, encoding="dense"), d, "embed"), (n, d), "copies", new=(0,))
    g.linear(start, n, "W_shared", over=(d,))
    y = g.input("y", d, encoding="dense")
    repeated = g.expand(g.linear(y, (kv, d), "W_kv"), (heads, d), "repeated", new=())
    g.expand(g.expand(y, (kv, d), "kv_copies", new=(0,)), (heads, d), "repeated_copies", new=())
    trailing = g.expand(y, (d, n), "trailing", new=(1,))
    g.bias(trailing, "sliced", dims=(n,), zero_init=False, param_dims=(g.dim("stored", base_size=4),),
           param_slice=(Fraction(0), Fraction(1)))
    g.bias(trailing, "sliced_zero", dims=(n,), param_dims=(g.dim("stored_zero", base_size=4),),
           param_slice=(Fraction(0), Fraction(1)))
    exact = copies.exact_axes(g)
    assert (exact["rows"], exact["copies"], exact["W_shared"], exact["repeated"], exact["repeated_copies"],
            exact["trailing"], exact["sliced"], exact["sliced_zero"]) == ({0}, {0}, {0}, frozenset(), {0}, {1},
                                                                          frozenset(), {1})
    # Per-copy storage with a different name still varies: the deviation flow must not call it exact.
    flow = next(f for f in copies.flows(g) if f.axis == "n")
    assert "sliced" not in flow.derived and "sliced_zero" not in flow.derived
    assert copies.computed(g) == {"W_shared": {0}, "sliced_zero": {1}}     # a created or repeated copy is none
    sizes = {"n": 4, "d": 3, "kv": 2, "heads": 4}
    for tensor in (rows, repeated):
        x = torch.randn(2, 1, *(sizes[dim.name] for dim in tensor.producer.inputs[0].dims), dtype=torch.float64)
        y = expand_copies(x, tensor.producer.attrs["sources"], tensor.dims, lambda dim: sizes[dim.name])
        assert {k for k in range(len(tensor.dims)) if _spread(y, 2 + k) == 0} == exact[tensor.name]


@pytest.mark.parametrize("fn", ["sum", "prod"])
@pytest.mark.parametrize("axis", [2, 3], ids=["along the copies", "along the features"])
def test_a_scan_keeps_copies_but_along_its_scanned_axis(fn, axis):
    """Copies along n, scanned along n (physical axis 2) or the features (3): the scanned axis's prefix sums or
    products of equal slices differ, every other axis stays a copy; checked on the executed scan."""
    g = Graph()
    n, d = g.dim("n", base_size=4), g.dim("d", base_size=3)
    scanned = g.scan(g.expand(g.input("x", d, encoding="dense"), (n, d), "copies", new=(0,)), "scanned", fn, axis)
    predicted = copies.exact_axes(g)["scanned"]
    x = torch.rand(2, 5, 1, 3, generator=torch.Generator().manual_seed(0), dtype=torch.float64).add(0.5).expand(
        2, 5, 4, 3)
    y = PRIMITIVES["scan"].run(scanned.producer, [x], None, None)
    assert {k for k in range(2) if _spread(y, 2 + k) == 0} == predicted == ({0} if axis == 3 else frozenset())


def test_a_shared_weight_on_a_copy_flow_keeps_its_output_exact():
    """A weight not indexed by the copy axis is one for every copy: its output on exact copies stays exact (the flow
    once raised KeyError reading it), while a per-copy bias after it breaks the copies."""
    g = Graph()
    members, hidden = g.dim("members", base_size=4), g.dim("hidden", width=1)
    start = g.expand(g.linear(g.input("tokens", g.dim("vocab")), hidden, "embed"), (members, hidden), "copies",
                     new=(0,))
    shared = g.linear(start, hidden, "W_shared", over=(hidden,))
    g.loss(g.linear(g.bias(shared, "b", zero_init=False), g.dim("classes"), "W_out"))
    (flow,) = copies.flows(g)
    assert flow.exact == {"copies", "W_shared"} and "W_shared" not in flow.per_copy and flow.per_copy["b"]


def test_a_fixed_sum_mixing_of_exact_copies_is_exact_at_init():
    """A zero-eps Sinkhorn M of per-copy random logits mixing exact copies X_i = x: M X = x in every copy at init, the
    mixing's own reading (no forward substitution of M's deviation)."""
    assert audit.derived(audit.Case(audit.fixed_sum_mix, "mixed", audit.INIT)) is None


@pytest.mark.parametrize("drawn", [False, True])
@pytest.mark.parametrize("change", [Fraction(-2), Fraction(-1)])
def test_a_fixed_sum_mixing_s_change_on_the_values_init_deviation_survives(drawn, change):
    """dM = a [[1, -1], [-1, 1]] on dX = (e, -e) gives (2ae, -2ae): the trained part is dM e (not the init-time M e),
    also where M deviates at init itself and where dM ~ M (dM e then equal in value to M e)."""
    assert not audit.surviving_product_missed(drawn, change)


def test_a_hyper_connection_s_init_write_meets_the_branch_change():
    """A write deviating at init times the branch's shared change (off the copy flow) is an ordinary product no fixed sum
    cancels: (c_b - c_bar) db in the trained part."""
    assert not audit.branch_change_missed()


def test_a_shared_table_s_update_reaches_its_lookup_of_deviating_ids():
    """A lookup is linear in its table, not in its ids: the table's update on init-deviating ids is in the trained
    part."""
    assert not audit.lookup_update_missed()


def test_a_deviation_rule_holds_only_where_its_guards_do():
    """A mixing's own deviation reading (its fixed-sum cancellation) is taken where its weights fix their sums (a
    Sinkhorn), not for a sigmoid gate, whose deviations go through its forward rule."""
    for mixing, fixed in (("sinkhorn", True), ("sigmoid", False)):
        graph = multi_stream(blocks=1, mixing=mixing, eps=0.0)
        assert copies.deviation_rule(graph.tensors["mixed0"].producer, "n") is fixed


def test_an_init_deviation_through_a_shared_zero_init_map_is_exactly_zero_at_init():
    """The init-only pass reads no update: a shared zero-init linear map's output is exactly zero at init."""
    assert audit.derived(audit.Case(audit.zero_init_map, "W_zero", audit.INIT)) is None


def test_copies_exact_at_init_keep_their_trained_deviation_in_the_lp():
    """An all-ones copy-indexed gain on exact copies is exact at init but deviates once its per-copy updates differ: the
    LP carries that deviation to the fixed-sum mixing reading it, as the evaluation does."""
    graph = audit.gained_mix()
    assert audit.derived(audit.Case(audit.gained_mix, "gain", audit.TRAINED)) is not None
    assert not audit.lp_misses_deviation(graph)


def test_a_repeated_mhc_stream_from_exact_copies_carries_its_deviation_to_the_mixing():
    """A stream starting from exact copies deviates once a repeated block's write or mixing updates per copy: the LP
    registers the stream's deviation at its start, so every block's mixing change meets it (dM^T E_X)."""
    graph = conformance_graph(eps=0.0)
    assert not audit.lp_misses_deviation(graph)
    assert not audit.mixing_drops_stream_deviation(graph, "stream", "B")


def test_a_stream_whose_branch_alone_updates_per_copy_carries_its_deviation_from_its_start():
    """No stream op updates a per-copy parameter; the branch's zero-init per-copy bias makes the write deviate, so the
    stream's start (visited first) already carries the stream's deviation."""
    assert not audit.lp_misses_deviation(audit.branch_biased_stream())


def test_a_stream_fed_by_another_streams_deviation_carries_it_to_its_early_mixing():
    """A's branch reads B's start and only B's branch updates per copy: B's feedback reaches A, so A's early mixing
    meets A's deviation (dM^T E_A) in the LP."""
    graph = audit.cross_fed_streams()
    assert {flow.axis: flow.streams for flow in copies.flows(graph)} == {"n": frozenset({"A", "B"})}
    assert not audit.mixing_drops_stream_deviation(graph, "A", "M")


def test_a_centered_change_through_a_frozen_readout_keeps_its_coherent_action():
    """Per-copy bias updates built through a frozen readout r: the executed step under the derived rules conforms to the
    derivation, and to the copy pass's reading of the centered change at a share of the whole change stated below the
    derived one (the centered change meets r coherently, ||r||^2, whatever that share)."""
    assert not audit.deviation_misses(audit.CENTERED)
    assert not audit.centered_readout_understated()


def _tabled(table):
    """An offset of a fixed (n, n) table on a matrix of copies of one input (n = 3)."""
    g = Graph()
    vocab, n = g.dim("vocab"), g.dim("n", base_size=3)
    z = g.expand(g.linear(g.input("tokens", vocab), n, "embed"), (n, n), "z", new=(0,))
    return g, g.offset(z, "V", table="t", table_value=table)


@pytest.mark.skipif(not core.available(), reason="the paired action is decided by the verified core")
@pytest.mark.parametrize("table, permutes", [([[2., 1., 1.], [1., 2., 1.], [1., 1., 2.]], True),
                                             ([[1., 0., 0.], [0., 1., 1.], [0., 0., 1.]], False)])
def test_a_table_permutes_only_when_both_axes_permuted_together_fix_it(table, permutes):
    """The core's paired action (`Core/Copy.lean` `jointlySymmetric`) on the Python producer's wire: c1 I + c2 11^T
    commutes with permuting the copies, a table off it does not."""
    g, v = _tabled(table)
    assert PRIMITIVES["offset"].permutes(v.producer, "n") is permutes


@pytest.mark.skipif(not core.available(), reason="the paired action is decided by the verified core")
def test_a_paired_table_flows_only_into_a_rule_reading_its_null():
    """I + z has unequal slices: read by a mix (whose copy rule reads identical slices) it deviates fully, so the mix
    weights' gradient <g, z + e_i> is live; the multi-stream residual reads its mixing's deviation from c1 I + c2 11^T
    and keeps the flow."""
    g, v = _tabled([[1., 0., 0.], [0., 1., 0.], [0., 0., 1.]])
    tokens = g.input("tokens2", g.dim("vocab3"))
    w = g.act(g.linear(tokens, (v.dims[0],), "Ww"), "sigmoid", name="w")
    out = g.mix(w, v, v.dims[0], "read")
    g.loss(g.linear(out, g.dim("vocab2"), "head"), CROSS_ENTROPY)
    flow, = copies.flows(g)
    assert not {"V", "read"} & flow.derived
    d = derive_for(g, ADAM)
    assert d.grad["w"] is not None and d.deviation[("V", "n")] is not None
    hyper, = copies.flows(conformance_graph(near_identity=True, streams=4))
    assert {"B", "res"} <= hyper.derived


def test_a_block_s_added_deviation_sums_over_the_blocks_so_far():
    """A near-identity mixing keeps each block's added deviation: over the L blocks a random sum, L^1/2
    (claims.HYPER_DEVIATION_SUM); at its block's earliest layer O(1) blocks so far, the one block's part alone."""
    g = conformance_graph(near_identity=True, streams=4)
    op = next(op for op in g.ops if op.kind == "hyper_residual")
    part = Mono.of(d=-1)
    earliest = replace(Assumptions(), earliest=(op.output.name, Graph.stream_of(op.output).name))
    assert copies.kept_over_depth(g, op, "n", [part], [], Assumptions()) == ([part + Mono.of(depth=Fraction(1, 2))], [])
    assert copies.kept_over_depth(g, op, "n", [part], [], earliest) == ([part], [])


def test_a_paired_table_deviates_where_its_reader_reads_it_whole():
    """A hyper-connection reads its mixing off c1 I + c2 11^T, not its branch: z + I written as the branch of a stream
    over (n, n) features deviates fully along n; the same table as the mixing does not."""
    g = Graph()
    vocab, n = g.dim("vocab"), g.dim("n", base_size=3)
    tokens = g.input("tokens", vocab)
    X = g.stream(g.expand(g.linear(tokens, (n, n), "embed"), (n, n, n), "copies", new=(0,)), "s",
                 depth=Mono.of(depth=1))
    xh = g.norm(X, "xh", gain=False)
    c = g.act(g.linear(xh, (n,), "Wc"), "sigmoid", name="c")
    eye = identity(n)
    M = g.offset(g.scale(g.expand(g.linear(tokens, (), "u"), (n, n), "z", new=(0, 1)), Mono.of(depth=-1), "small"),
                 "M", table="eye", table_value=eye)
    V = g.offset(g.expand(g.linear(tokens, (), "v"), (n, n), "w", new=(0, 1)), "V", table="eye", table_value=eye)
    X = g.hyper_residual(X, M, c, V, "res")
    g.loss(g.linear(g.mix(c, X, n, "out"), vocab, "head"), CROSS_ENTROPY)
    (flow,) = [f for f in copies.flows(g) if f.axis == "n"]
    assert "M" in flow.exact and "V" not in flow.derived


def test_a_mix_with_targets_reads_its_values_whole_deviation_behind_a_norm():
    """Blind to one global scale, a norm does not see sum_j w_jk (1 + s_j) m only up to a rescaling when the weights
    have targets k (each target its own multiple of m): the weights' centered gradient reads the values' whole
    deviation, not its projection off their mean."""
    graph = Graph()
    d, n = graph.dim("d", width=1), graph.dim("n", base_size=3)
    op = graph.mix(graph.input("w", (n, n), encoding="dense"), graph.input("x", (n, d), encoding="dense"), n,
                   "remix").producer
    whole, projected = Mono.of(width=Fraction(-1, 2)), Mono.of(width=-1)
    sym = copies.OpSymmetry((frozenset({"n"}),) * 2, ({"n": whole},) * 2, ({"n": whole}, {"n": projected}),
                            frozenset({"n"}), {"n": whole}, ONE, {"n": ONE}, {}, frozenset({SCALE}))
    pull = lambda state: PRIMITIVES["mix"].copy_backward(op, [ONE, ONE], ONE, None, ONE, solve.Assumptions(), {},
                                                        state)[1][0]["n"]
    assert pull(sym) == pull(replace(sym, shown=sym.devs))


def test_a_near_identity_mixing_gradient_keeps_its_target_centered_part():
    """<g_k, X_j> on exact copies is <g_k, m>: no source-centered part, but the targets' centered gradient reaches it.
    A Sinkhorn's copy rule reads that source-constant cotangent itself; an identity table passes it to its logits."""
    op = next(o for o in conformance_graph(near_identity=True, streams=4).ops if o.kind == "hyper_residual")
    axes = tuple(frozenset({"n"}) if "n" in {d.name for d in t.dims} else frozenset() for t in op.inputs)
    devs = tuple({axis: None for axis in a} for a in axes)
    sym = copies.OpSymmetry(axes, devs, devs, frozenset({"n"}), {"n": None}, ONE, {"n": ONE}, {}, frozenset())
    _, centered = PRIMITIVES["hyper_residual"].copy_backward(op, [ONE] * 4, ONE, None, ONE, solve.Assumptions(), {},
                                                             sym)
    assert centered[1]["n"] is not None

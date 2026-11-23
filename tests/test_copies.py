"""Exchangeable copies (`tensor_engine.copies`): the deviation from the symmetric point, derived from the graph and the
primitives' own rules, never from the op that made the copies."""
from dataclasses import replace
from fractions import Fraction

import pytest
import torch

from tensor_engine import Graph, copies, derive_for, solve
from tensor_engine.calculus import ADAM
from tensor_engine.exponents import Mono, ONE
from tensor_engine.primitives import PRIMITIVES
from tensor_engine.primitives.add import Add
from tensor_engine.primitives.expand import expand_copies
from tensor_engine.primitives.lerp import Lerp
from tensor_engine.primitives.hyper_residual import conformance_graph
from tensor_engine.primitives.sinkhorn import Sinkhorn
from tensor_engine.rules import Channel, ParamScales
from tensor_engine.torch_ops import sinkhorn

from tensor_engine.model_zoo.models import gated_residual, multi_stream
from tests.slope_null import SETS, Mean, log_slope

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


WIDTHS = (16, 32, 64, 128, 256)
PERTURBATION = Fraction(-1, 2)      # width exponent of the measured inputs' part that varies over the copies


def _rope_rule():
    """(whole, centered) gradient exponents of rope's copy rule for a cotangent whose part varying over the copies is
    width^PERTURBATION."""
    graph = Graph()
    copies_dim, features = graph.dim("n"), graph.dim("d", width=1)
    value = graph.input("copies", (copies_dim, features), encoding="dense")
    op = graph.rope(value, "rotated", over=features).producer
    sym = copies.OpSymmetry((frozenset({"n"}),), ({"n": None},), frozenset({"n"}), {"n": None}, ONE,
                            {"n": Mono.of(width=PERTURBATION)}, {}, frozenset(), {})
    (whole,), (centered,) = PRIMITIVES["rope"].copy_backward(op, [ONE], ONE, None, None, solve.Assumptions(), {}, sym)
    return whole, centered["n"]


def _rope_slopes(k):
    """Seed set ``k``: the width slopes of the centered and the whole RMS of rope's VJP for a cotangent common to the
    copies plus a part varying over them of RMS width^PERTURBATION."""
    from tensor_engine.torch_ops import rope

    centered_rms, whole_rms = [], []
    for width in WIDTHS:
        generator = torch.Generator().manual_seed(10_000 + 1000 * k + width)
        x = torch.randn(2, 5, width, 8, generator=generator, dtype=torch.float64, requires_grad=True)
        common = torch.randn(2, 5, 1, 8, generator=generator, dtype=torch.float64)
        perturbation = torch.randn(x.shape, generator=generator, dtype=torch.float64) * width ** float(PERTURBATION)
        (vjp,) = torch.autograd.grad(rope(x, lead=1), x, common + perturbation)
        centered_rms.append(vjp.var(2).mean().sqrt().item())        # unbiased over the copies: no 1 - 1/width bias
        whole_rms.append(vjp.square().mean().sqrt().item())
    return log_slope(WIDTHS, centered_rms), log_slope(WIDTHS, whole_rms)


def test_rope_centered_vjp_scales_below_the_whole_gradient_at_several_widths():
    """A shared rotation commutes with copy centering: the measured centered VJP follows the rule's centered exponent,
    told apart from the former whole-gradient bound, which the whole VJP follows."""
    whole, centered = (float(m.get("width")) for m in _rope_rule())
    measured_centered, measured_whole = (Mean.of(s) for s in zip(*(_rope_slopes(k) for k in range(SETS))))
    assert measured_centered.conforms(centered), measured_centered
    assert measured_centered.rejects(whole, at=centered), measured_centered
    assert measured_whole.conforms(whole), measured_whole
    assert measured_whole.rejects(centered, at=whole), measured_whole


def test_rope_rotary_copy_axis_keeps_the_whole_gradient_bound():
    """A constant cotangent is not constant after rotations that vary along the centered axis."""
    from tensor_engine.torch_ops import rope

    x = torch.randn(2, 5, 8, dtype=torch.float64, requires_grad=True)
    (vjp,) = torch.autograd.grad(rope(x, lead=0), x, torch.ones_like(x))
    assert (vjp - vjp.mean(-1, keepdim=True)).abs().max().item() > 1e-3

    graph = Graph()
    rotary = graph.dim("n", width=1)
    op = graph.rope(graph.input("copies", rotary, encoding="dense"), "rotated", over=rotary).producer
    sym = copies.OpSymmetry((frozenset({"n"}),), ({"n": None},), frozenset({"n"}), {"n": None}, ONE,
                            {"n": None}, {}, frozenset(), {})
    _, predicted = PRIMITIVES["rope"].copy_backward(
        op, [ONE], ONE, None, None, solve.Assumptions(), {}, sym)
    assert predicted[0]["n"] == ONE


def _lerp_rule(centered_cotangent):
    """(whole gradients of a and b, their centered parts) from lerp's copy rule, a weight of width^PERTURBATION per
    copy."""
    graph = Graph()
    copies_dim = graph.dim("n", width=1)
    a = graph.input("a", copies_dim, encoding="dense")
    b = graph.input("b", copies_dim, encoding="dense")
    op = graph.lerp(a, b, "mixed", "w", dims=(copies_dim,)).producer
    sym = copies.OpSymmetry((frozenset({"n"}),) * 2, ({"n": ONE},) * 2, frozenset({"n"}),
                            {"n": ONE}, ONE, {"n": centered_cotangent}, {"n": ONE}, frozenset(), {})
    grads, centered = Lerp().copy_backward(
        op, [ONE, ONE], ONE, ParamScales(Mono.of(width=PERTURBATION), None), None, solve.Assumptions(), {}, sym)
    return grads, [part["n"] for part in centered]


def _lerp_slopes(k):
    """Seed set ``k``: width slopes of a's centered and whole gradient and b's whole gradient of lerp(a, b, w) for a
    constant cotangent, w of RMS width^PERTURBATION per copy."""
    centered_a, whole_a, whole_b = [], [], []
    for width in WIDTHS:
        generator = torch.Generator().manual_seed(20_000 + 1000 * k + width)
        a = torch.randn(width, 64, generator=generator, dtype=torch.float64, requires_grad=True)
        b = torch.randn(width, 64, generator=generator, dtype=torch.float64, requires_grad=True)
        w = torch.randn(width, 1, generator=generator, dtype=torch.float64) * width ** float(PERTURBATION)
        ga, gb = torch.autograd.grad(torch.lerp(a, b, w), (a, b), torch.ones_like(a))
        centered_a.append(ga.var(0).mean().sqrt().item())
        whole_a.append(ga.square().mean().sqrt().item())
        whole_b.append(gb.square().mean().sqrt().item())
    return tuple(log_slope(WIDTHS, values) for values in (centered_a, whole_a, whole_b))


def test_lerp_copy_indexed_weight_vjp_scaling():
    """A constant cotangent: the measured gradients follow the rule's exponents, a's centered part told apart from a's
    whole gradient."""
    (whole_a, whole_b), (centered_a, _) = _lerp_rule(None)
    expected = [float(m.get("width")) for m in (centered_a, whole_a, whole_b)]
    measured = [Mean.of(s) for s in zip(*(_lerp_slopes(k) for k in range(SETS)))]
    assert all(m.conforms(e) for m, e in zip(measured, expected)), (measured, expected)
    assert measured[0].rejects(expected[1], at=expected[0]), measured[0]
    assert measured[1].rejects(expected[0], at=expected[1]), measured[1]
    assert measured[2].rejects(expected[1], at=expected[2]), measured[2]           # b's weight, not a's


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
        op = graph.spatial_transform(tensors[0], "y", ("interpolate", (1, 1))).producer
    else:
        op = graph._op(kind, tensors, copy_dim, "y", param=param, **attrs).producer
    weight = Mono.of(width=Fraction(-1, 2))
    scales = ParamScales(weight, None) if parameter else None
    axes = (frozenset({"n"}),) * inputs
    devs = ({"n": ONE},) * inputs
    relative = {"n": ONE} if parameter else {}

    for part, expected in ((None, expected_constant), (Mono.of(width=-1), expected_varying)):
        sym = copies.OpSymmetry(axes, devs, frozenset({"n"}), {"n": ONE}, ONE, {"n": part}, relative,
                                frozenset(), {})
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
    sym = copies.OpSymmetry((axes,), ({axis: None for axis in axes},), axes,
                            {axis: None for axis in axes}, ONE,
                            {axis: None for axis in axes}, {}, frozenset(), {})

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
    sym = copies.OpSymmetry((axes,), ({streams.name: None},), axes,
                            {streams.name: None}, ONE,
                            {streams.name: None}, {}, frozenset(), {})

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
    sym = copies.OpSymmetry((axes,), ({streams.name: None},), axes,
                            {streams.name: None}, ONE,
                            {streams.name: None}, {}, frozenset(), {})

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
                            {streams.name: None}, ONE, {streams.name: None}, {}, frozenset(), {})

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
    """At training scale the read gates deviate fully."""
    d = derive_for(conformance_graph(), ADAM, init_independent_of=("depth",))
    assert d.deviation[("A", "n")] == ONE


def test_random_static_biases_break_the_symmetry():
    d = derive_for(conformance_graph(random_biases=True), ADAM, init_independent_of=("depth",))
    assert d.deviation[("S_pre", "n")] == ONE


def test_positive_epsilon_keeps_the_certified_init_gate_gradients():
    def init_grads(**graph):
        d = derive_for(conformance_graph(**graph), ADAM, init_independent_of=("depth",))
        i = derive_for(conformance_graph(**graph), ADAM, replace(d.assumptions, gradient_scale=INIT),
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
    graph = multi_stream()

    def grown(graph, scales, ctx, streams, injected, forward):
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
    graph.loss(value)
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
    sym = copies.OpSymmetry((frozenset({"n"}),), ({"n": deviation},), frozenset({"n"}),
                            {"n": deviation}, ONE, {"n": deviation}, {}, frozenset(), {})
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
    graph.loss(result)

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
    assert copies.computed(g) == {"W_shared": {0}, "sliced_zero": {1}}     # a created or repeated copy is none
    sizes = {"n": 4, "d": 3, "kv": 2, "heads": 4}
    for tensor in (rows, repeated):
        x = torch.randn(2, 1, *(sizes[dim.name] for dim in tensor.producer.inputs[0].dims), dtype=torch.float64)
        y = expand_copies(x, tensor.producer.attrs["sources"], tensor.dims, lambda dim: sizes[dim.name])
        assert {k for k in range(len(tensor.dims)) if _spread(y, 2 + k) == 0} == exact[tensor.name]


def test_attention_carries_copies_along_its_kept_axes():
    """q, k, v copied over the heads: the scores (contract), probabilities (softmax), output (attend), its regroup's
    kept heads (reshape) and a concat along another axis stay copies along the heads (`Primitive.carries_copies`);
    the merge of heads into one axis claims none. Each checked on the executed model (`GraphModel`)."""
    from tensor_engine.parameterization import parameterize
    from tensor_engine.torch_model import GraphModel, Shape

    g = Graph()
    heads, hd = g.dim("heads", base_size=4), g.dim("head_dim", width=1)
    x = g.input("x", hd, encoding="dense")
    q, k, v = (g.expand(g.linear(x, hd, f"W_{n}"), (heads, hd), n, new=(0,)) for n in "qkv")
    probs = g.softmax(g.contract(q, k, hd, "scores"), "probs")
    out = g.attend(probs, v, "out")
    kept = g.reshape(out, (heads, hd), "kept")
    joined = g.concat([kept, kept], (heads, g.dim("joined", width=1)), "joined")
    merged = g.reshape(out, (g.dim("merged", width=1),), "merged")
    g.loss(g.linear(g.concat([g.reshape(joined, (g.dim("flat", width=1),), "flat"), merged],
                             (g.dim("all", width=1),), "all"), g.dim("out"), "W_out"))
    exact = copies.exact_axes(g)
    assert [exact[t.name] for t in (probs, out, kept, joined, merged)] == [{0}, {0}, {0}, {0}, frozenset()]
    d = derive_for(g, ADAM)
    sizes = {"heads": 4, "head_dim": 4, "joined": 8, "merged": 16, "flat": 32, "all": 48, "out": 3}
    model = GraphModel(g, d, parameterize(d, ADAM), Shape(sizes, {"width": 1}, {})).double()
    _, recorded = model(None, record=True, inputs={"x": torch.randn(2, 5, 4, dtype=torch.float64)})
    for t in (probs, out, kept, joined, merged):
        value, = recorded[t.name]
        assert {j for j in range(len(t.dims)) if _spread(value, value.dim() - len(t.dims) + j) < 1e-12} == exact[t.name]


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


def _stream_chain(normalized_readout=True, auxiliary=None, per_copy=False):
    """Two multi-stream residual streams, the second continuing the first. ``auxiliary``: a loss on a gate of the
    first's jointly normalised stream ("read"), or of that stream detached ("cut"). ``per_copy``: the gates read each
    stream normalised on its own."""
    g = Graph()
    vocab, d, n = g.dim("vocab"), g.dim("d", width=1), g.dim("n")
    X = g.expand(g.linear(g.input("tokens", vocab), d, "embed"), (n, d), "copies", new=(0,))

    def gate(x, dims, name):
        return g.bias(g.linear(x, dims, "W_" + name), "S_" + name)

    def block(X, tag):
        xh = g.norm(X, "xh_" + tag, gain=False, over=(d,) if per_copy else None)
        read = g.mix(g.act(gate(xh, (n,), "pre_" + tag), "sigmoid", name="A_" + tag), X, n, "read_" + tag)
        write = g.act(gate(xh, (n,), "post_" + tag), "sigmoid", name="C_" + tag)
        mixing = g.sinkhorn(gate(xh, (n, n), "res_" + tag), n, n, "B_" + tag)
        if auxiliary is not None and tag == "a":
            seen = g.stop_gradient(xh, "held") if auxiliary == "cut" else xh
            g.loss(g.linear(gate(seen, (n,), "selector"), vocab, "auxiliary"))
        return g.hyper_residual(X, mixing, write, g.linear(g.norm(read, "ln_" + tag), d, "W_down_" + tag), "res_" + tag)

    first = block(g.stream(X, "first", depth=Mono.of(depth=1)), "a")
    second = block(g.stream(first, "second", depth=Mono.of(depth=1)), "b")
    xf = g.norm(second, "xf", gain=False, over=(d,) if per_copy else None)
    y = g.mix(g.act(gate(xf, (n,), "head_pre"), "sigmoid", name="pre"), second, n, "collapse")
    g.loss(g.linear(g.norm(y, "ln_f") if normalized_readout else y, vocab, "head"))
    return g


def _scale_free(graph):
    """`copies.scale_free` along the streams' axis, as {start: (the starts written after it, per copy)}."""
    (flow,) = (flow for flow in copies.flows(graph) if flow.axis == "n")
    return {start: (found.after, found.per_copy) for start, found in copies.scale_free(graph, flow).items()}


def _with_loss_on(name):
    graph = conformance_graph()
    graph.loss(graph.tensors[name])
    return graph


def test_a_stream_is_scale_free_where_no_read_outside_its_blocks_sees_its_scale():
    """`copies.scale_free` on the multi-stream conformance graph: its reads are a joint norm (the streams' joint scale
    alone: not per copy) and a mix inside the block, and a gate and a mix behind the readout's norm; without that norm
    the head sees the collapsed scale."""
    assert _scale_free(conformance_graph()) == {"stream": (("stream",), False)}
    assert _scale_free(conformance_graph(normalized_readout=False)) == {}


@pytest.mark.parametrize("name", ["stream", "res"])
def test_a_loss_on_a_stream_tensor_reads_its_scale(name):
    """A loss whose input is the stream (its start, or an update's output) is a read of its scale: the stream is not
    scale-free, and the mixing's init gradient keeps its rule's reading, an upper bound."""
    graph = _with_loss_on(name)
    assert _scale_free(graph) == {}
    (op,) = (op for op in graph.ops if op.kind == "hyper_residual")
    d = derive_for(graph, ADAM, replace(solve.Assumptions(), gradient_scale=INIT))
    plain = solve.rules.backward(op, [d.forward[t.name] for t in op.inputs], d.grad[op.output.name], None,
                                 d.evaluated_factors[op.output.name], d.assumptions)[1]
    assert d.grad["B"] == plain and "B" in d.unattained_grads[1]


def test_a_continued_stream_is_written_by_the_stream_continuing_it():
    """A stream start reading another stream's output continues it: the first stream's later writes are both streams',
    and a read of the second's scale is a read of the first's."""
    both = {"first": (("first", "second"), False), "second": (("second",), False)}
    assert _scale_free(_stream_chain()) == both
    assert _scale_free(_stream_chain(normalized_readout=False)) == {}


@pytest.mark.parametrize("auxiliary, expected", [
    ("cut", {"first": (("first", "second"), False), "second": (("second",), False)}),
    ("read", {"second": (("second",), False)})])
def test_a_loss_inside_a_block_reads_past_the_updates_unless_a_stop_gradient_cuts_it(auxiliary, expected):
    """A gate of the jointly normalised stream ignores the stream's scale, not each copy's: it must reach the loss
    through the updates alone. A loss on it is outside them unless it reads the stream detached."""
    assert _scale_free(_stream_chain(auxiliary=auxiliary)) == expected


def test_the_radial_reading_states_its_premises_only_where_it_is_taken():
    """`WRITE_PAIRING_ORTHOGONALITY`, and `BLOCK_RESPONSE` for the joint norm's read, are stated on a scale-free
    stream's derivation (at either gradient scale: the eps reads the init gradient), not where the head reads the
    streams' scale."""
    from tensor_engine.primitives.hyper_residual import BLOCK_RESPONSE, WRITE_PAIRING_ORTHOGONALITY
    for graph, stated in ((conformance_graph(), True), (conformance_graph(normalized_readout=False), False)):
        for d in _derive(graph):
            assert (WRITE_PAIRING_ORTHOGONALITY in d.stated) is stated and (BLOCK_RESPONSE in d.stated) is stated


def test_reads_that_ignore_each_copy_s_scale_need_no_block_response():
    """With the gates reading each stream normalised on its own, every read ignores each copy's scale: the streams are
    scale-free per copy, and the derivation states the pairings' orthogonality without `BLOCK_RESPONSE`."""
    from tensor_engine.primitives.hyper_residual import BLOCK_RESPONSE, WRITE_PAIRING_ORTHOGONALITY
    graph = _stream_chain(per_copy=True)
    assert _scale_free(graph) == {"first": (("first", "second"), True), "second": (("second",), True)}
    for d in _derive(graph):
        assert WRITE_PAIRING_ORTHOGONALITY in d.stated and BLOCK_RESPONSE not in d.stated

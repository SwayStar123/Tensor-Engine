"""CPU execution regressions for tensor operations."""
from fractions import Fraction

import pytest
import torch
import torch.nn.functional as F
from torch import nn

from tensor_engine import Assumptions, Graph, Mono
from tensor_engine.graph import Count, Reduction
from tensor_engine.parameterization import Rule, Status
from tensor_engine.roles import parameter_roles
from tensor_engine.solve import _EvalContext
from tensor_engine.torch_model import GraphModel, Shape


@pytest.mark.parametrize("kind", ["layer", "rms"])
@pytest.mark.parametrize("gain", [False, True])
def test_batch_position_norm_multidimensional_features(kind, gain):
    class BatchPositions(nn.Module):
        def __init__(self, features):
            super().__init__()
            self.gain = nn.Parameter(torch.linspace(0.5, 1.5, 2 * features).reshape(2, features)) if gain else None

        def forward(self, x):
            h = x.square() + x
            if kind == "layer":
                h = h - h.mean((0, 1), keepdim=True)
            statistic = h.square().mean((0, 1), keepdim=True)
            h = h * torch.rsqrt(statistic + 1e-5)
            return h.sin() if self.gain is None else (h * self.gain).sin()

    graph = Graph()
    first = graph.dim("first")
    last = graph.dim("last", width=1)
    x = graph.input("x", (first, last), encoding="dense")
    h = graph.add(graph.mul(x, x, "square"), x, "shift")
    h = graph.norm(h, "norm", gain=gain, kind=kind, eps=1e-5,
                   over=_reduce(graph, ("batch", graph.seq, first, last), (0, 1)))
    y = graph.act(h, "sin", "output")
    roles = parameter_roles(graph)
    rules = {name: Rule(name, "check", Mono(), Mono(), Mono(), Mono(), role=roles[name], stock=None,
                        status=Status.STEPPED)
             for name in graph.params}
    engine = GraphModel(graph, None, rules, Shape({"first": 2, "last": 3}, {"width": 2}, {})).double()
    model = BatchPositions(6).double()
    if gain:
        with torch.no_grad():
            engine.params[engine.key("norm", 0)].copy_(model.gain)
    inputs = torch.linspace(-1.3, 2.1, 2 * 4 * 2 * 6, dtype=torch.float64).reshape(2, 4, 2, 6).requires_grad_()
    _, values = engine(None, inputs={"x": inputs}, record=True, retain_grad=True)
    actual = values[y.name][0]
    expected = model(inputs)
    torch.testing.assert_close(actual, expected)
    projection = torch.linspace(-0.7, 1.1, actual.numel(), dtype=torch.float64).reshape_as(actual)
    engine_targets = (inputs, engine.params[engine.key("norm", 0)]) if gain else (inputs,)
    model_targets = (inputs, model.gain) if gain else (inputs,)
    actual_grads = torch.autograd.grad((actual * projection).sum(), engine_targets)
    expected_grads = torch.autograd.grad((expected * projection).sum(), model_targets)
    for actual_grad, expected_grad in zip(actual_grads, expected_grads):
        torch.testing.assert_close(actual_grad, expected_grad)


def _reduce(graph, layout, axes, executed=None):
    """The shipped `Reduction.of` over entries ``axes`` of a layout ("batch", the graph's sequence `Mono`, a `Count` or
    a feature `Dim`), executed at those axes unless ``executed`` says otherwise."""
    extents = tuple(Count(Mono.of(batch=1), "batch") if layout[axis] == "batch" else
                    Count(graph.seq) if layout[axis] == graph.seq else layout[axis] for axis in axes)
    return Reduction.of(graph, extents, "norm", (axes if executed is None else executed, len(layout)))


def _layout(graph, x):
    return ("batch", graph.seq, *x.dims)


def test_graph_l2_executes_over_the_batch_axis():
    graph = Graph()
    x = graph.input("x", graph.dim("feature"), encoding="dense")
    y = graph.norm(x, "batch_l2", gain=False, kind="l2", eps=0.0, over=_reduce(graph, _layout(graph, x), (0,)))
    assert y.producer.attrs["over"].size == Mono.of(batch=1)
    engine = GraphModel(graph, None, {}, Shape({"feature": 5}, {}, {})).double()
    inputs = torch.arange(1, 31, dtype=torch.float64).reshape(2, 3, 5)
    _, values = engine(None, inputs={"x": inputs}, record=True)
    torch.testing.assert_close(values[y.name][0], inputs / torch.linalg.vector_norm(inputs, dim=0, keepdim=True))


def test_inconsistent_reductions_are_rejected():
    graph = Graph(seq=Mono.of(tokens=1))
    feature = graph.dim("feature")
    x = graph.input("x", feature, encoding="dense")
    layout = _layout(graph, x)
    for axes, executed, message in (((2,), (3,), "of rank 3"), ((2,), (-1,), "of rank 3"),
                                    ((0, 1), (1, 1), "do not match"), ((0, 1), (0,), "do not match")):
        with pytest.raises(ValueError, match=f"norm: executed axes.*{message}"):
            _reduce(graph, layout, axes, executed)
    with pytest.raises(ValueError, match="norm: reduction extents.*neither feature dims nor counts"):
        Reduction.of(graph, (3,), "norm", ((1,), 3))
    with pytest.raises(ValueError, match="norm: a reduction over the trailing dims reduces feature dims only"):
        Reduction.of(graph, (Count(Mono.of(tokens=1)),), "norm")
    with pytest.raises(ValueError, match="norm clamped: a clamped epsilon is defined for l2 norms only"):
        graph.norm(x, "clamped", gain=False, kind="rms", clamp=True)


def test_l2_counts_the_executed_axis_not_a_different_declared_extent():
    from tensor_engine import lipschitz, rules, torch_ops
    from tensor_engine.errors import DerivationError, UnsupportedMeasurementError

    graph = Graph()
    width = graph.dim("width", width=1, base_size=8)
    x = graph.input("x", width, encoding="dense")
    wrong = Reduction.of(graph, (width,), "wrong", executed=((1,), 3))
    right = Reduction.of(graph, (width,), "right", executed=((2,), 3))
    row = torch.ones(1, 1, 8, dtype=torch.float64)
    out = torch_ops.norm(row, wrong.axes, kind="l2", eps=0)
    assert out.square().mean().item() == 1
    with pytest.raises(ValueError, match="axis 1 does not hold the declared extent width"):
        graph.norm(x, "wrong", gain=False, kind="l2", eps=0, over=wrong)

    y = graph.norm(x, "right", gain=False, kind="l2", eps=0, over=right)
    graph.loss(y)
    model = GraphModel(graph, None, {}, Shape({"width": 8}, {"width": 1}, {})).double()
    assert rules.forward(y.producer, [Mono()], None, _EvalContext(graph, Assumptions(), {})) == [width.size / -2]
    cap = lipschitz.certify(model, 1).outputs[y.name].size
    (actual,), _ = model(None, inputs={"x": row})
    assert actual.square().mean().sqrt().item() == pytest.approx(cap.evaluate({}))
    assert out.square().mean().sqrt().item() > cap.evaluate({})

    y.producer.attrs["over"] = wrong
    with pytest.raises(DerivationError, match="axis 1 does not hold the declared extent width"):
        rules.forward(y.producer, [Mono()], None, _EvalContext(graph, Assumptions(), {}))
    refused = lipschitz.certify(model, 1).outputs[y.name].size
    assert not refused.bounded and any("axis 1" in reason for reason in refused.reasons)
    with pytest.raises(UnsupportedMeasurementError, match="axis 1 does not hold the declared extent width"):
        model(None, inputs={"x": row})


def test_l2_clamps_each_feature_extent_before_multiplying_counts():
    from tensor_engine import lipschitz, rules

    graph = Graph()
    grow = graph.dim("grow", base_size=1, width=1)
    shrink = graph.dim("shrink", base_size=1, width=-1)
    x = graph.input("x", (grow, shrink), encoding="dense")
    over = Reduction.of(graph, (grow, shrink), "l2", ((2, 3), 4))
    y = graph.norm(x, "l2", gain=False, kind="l2", eps=0, over=over)
    graph.loss(y)
    exponent, = rules.forward(y.producer, [Mono()], None, _EvalContext(graph, Assumptions(), {}))

    observed = []
    for width in (16, 64):
        model = GraphModel(graph, None, {}, Shape({"grow": 1, "shrink": 1}, {"width": width}, {})).double()
        row = torch.ones(1, 1, width, 1, dtype=torch.float64)
        (out,), _ = model(None, inputs={"x": row})
        rms = out.square().mean().sqrt().item()
        cap = lipschitz.certify(model, 1).outputs[y.name].size
        assert rms == pytest.approx(cap.evaluate({}))
        assert rms == pytest.approx(exponent.value({"width": width}))
        observed.append(rms)
    assert observed[1] / observed[0] == pytest.approx(0.5)
    assert over.size == Mono()


def test_l2_epsilon_crossover_uses_the_executed_group_count():
    from types import SimpleNamespace

    from tensor_engine import rules, torch_ops
    from tensor_engine.errors import UnsupportedMeasurementError
    from tensor_engine.parameterization import _past
    from tensor_engine.primitives.norm import backward_entries
    from tensor_engine.solve import _eps_crossovers
    from tests.rulecheck_differential_shared import _op_fields

    graph = Graph()
    grow = graph.dim("grow", base_size=1, width=1)
    shrink = graph.dim("shrink", base_size=1, width=-1)
    x = graph.input("x", (grow, shrink), encoding="dense")
    y = graph.norm(x, "l2", gain=False, kind="l2", eps=16)
    graph.loss(y)
    a = Assumptions()
    assert rules.forward(y.producer, [Mono()], None, _EvalContext(graph, a, {})) == [Mono()]
    key = ("forward", y.name)
    crossovers = _eps_crossovers(graph, {x: Mono()})
    (cross,) = crossovers[key]
    assert (cross.axis, cross.holds, cross.crossover) == ("width", "below", 16)
    assert _op_fields(y.producer, a)["over"] == "width:1"
    assert backward_entries(y.producer, graph)
    for width in (16, 64):
        model = GraphModel(graph, None, {}, Shape({"grow": 1, "shrink": 1}, {"width": width}, {})).double()
        row = torch.ones(1, 1, width, 1, dtype=torch.float64)
        (out,), _ = model(None, inputs={"x": row})
        torch.testing.assert_close(out, torch.full_like(row, (width + 16) ** -0.5))

    ratios = {"width": Fraction(1, 64)}
    model = GraphModel(graph, None, {}, Shape({"grow": 1, "shrink": 1}, ratios, {})).double()
    row = torch.ones(1, 1, 1, 64, dtype=torch.float64)
    assert tuple(model.ctx.size(d) for d in x.dims) == row.shape[2:]
    out = torch_ops.norm(row, (-2, -1), kind="l2", eps=16)
    torch.testing.assert_close(out, torch.full_like(row, 80 ** -0.5))
    derivation = SimpleNamespace(graph=graph, forward={x.name: Mono()}, crossovers=crossovers)
    (past,) = _past(derivation, {key: ("init_std",)})
    assert past.count_axes == ("width",)
    assert not past.excludes({"width": 8}) and past.excludes(ratios)
    with pytest.raises(UnsupportedMeasurementError, match="scaling ratios at least one"):
        model(None, inputs={"x": row})

    model = GraphModel(graph, None, {}, Shape({"grow": 1, "shrink": 16}, {"width": 1}, {})).double()
    with pytest.raises(UnsupportedMeasurementError, match="base size one for shrinking extent shrink"):
        model(None, inputs={"x": torch.ones(1, 1, 1, 16, dtype=torch.float64)})


def test_l2_epsilon_crossover_refuses_a_count_that_shrinks_then_clamps():
    from tensor_engine import torch_ops

    graph = Graph()
    shrink = graph.dim("shrink", base_size=16, width=-1)
    x = graph.input("x", shrink, encoding="dense")
    with pytest.raises(ValueError, match="L2 epsilon crossover cannot represent count shrink"):
        graph.norm(x, "l2", gain=False, kind="l2", eps=4)
    for width, count in [(1, 16), (4, 4), (32, 1), (64, 1)]:
        assert Shape({"shrink": 16}, {"width": width}, {}).size(graph, shrink.name) == count
        row = torch.ones(count, dtype=torch.float64)
        out = torch_ops.norm(row, (0,), kind="l2", eps=4)
        torch.testing.assert_close(out, torch.full_like(row, (count + 4) ** -0.5))


def test_l2_gain_only_change_reads_the_normalised_entries():
    from tensor_engine import rules, torch_ops

    graph = Graph()
    d = graph.dim("d", width=1, base_size=1)
    x = graph.input("x", d, encoding="dense")
    op = graph.norm(x, "l2", kind="l2", eps=0).producer
    p = rules.ParamScales(Mono(), Mono())
    (change,) = rules.delta(op, [Mono()], [None], p, _EvalContext(graph, Assumptions(), {}))
    assert change == -d.size / 2
    for width in (16, 64):
        row = torch.ones(width, dtype=torch.float64)
        before = torch_ops.norm(row, (0,), row, kind="l2", eps=0)
        after = torch_ops.norm(row, (0,), 2 * row, kind="l2", eps=0)
        assert (after - before).square().mean().sqrt().item() == pytest.approx(change.value({"width": width}))


def test_l2_position_count_needs_a_sequence_reference():
    from tensor_engine.errors import UnsupportedMeasurementError

    graph = Graph()
    x = graph.input("x", graph.dim("features", base_size=2), encoding="dense")
    y = graph.norm(x, "l2", gain=False, kind="l2", eps=0, over=_reduce(graph, _layout(graph, x), (1,)))
    graph.loss(y)
    shape = Shape({"features": 2}, {}, {})
    row = torch.ones(1, 3, 2)
    with pytest.raises(UnsupportedMeasurementError, match="a count of the positions needs its size"):
        GraphModel(graph, None, {}, shape)(None, inputs={"x": row})
    model = GraphModel(graph, None, {}, shape, seq_len=3)
    with pytest.raises(UnsupportedMeasurementError, match="has extent 2, expected 3"):
        model(None, inputs={"x": row[:, :2]})
    (out,), _ = model(None, inputs={"x": row})
    torch.testing.assert_close(out, torch.full_like(row, 3 ** -0.5))


def test_l2_position_count_exponent_matches_the_executed_count():
    from tensor_engine import rules, torch_ops
    from tensor_engine.errors import DerivationError, UnsupportedMeasurementError

    graph = Graph()
    width = graph.dim("width", width=1, base_size=8)
    x = graph.input("x", width, encoding="dense")
    fixed = Reduction.of(graph, (Count(Mono(), 2),), "positions", executed=((1,), 3))
    wrong = Reduction.of(graph, (Count(width.size, 2),), "positions", executed=((1,), 3))
    good = graph.norm(x, "good", gain=False, kind="l2", eps=0, over=fixed)
    graph.loss(good)
    ctx = _EvalContext(graph, Assumptions(), {})
    exponent, = rules.forward(good.producer, [Mono()], None, ctx)

    for n in (8, 32):
        row = torch.ones(1, 2, n, dtype=torch.float64)
        model = GraphModel(graph, None, {}, Shape({"width": 8}, {"width": n / 8}, {})).double()
        (out,), _ = model(None, inputs={"x": row})
        wrong_out = torch_ops.norm(row, wrong.axes, kind="l2", eps=0)
        torch.testing.assert_close(out, wrong_out)
        rms = out.square().mean().sqrt().item()
        assert rms == pytest.approx(2 ** -0.5 * exponent.value({"width": n}))
        assert rms > (wrong.size / -2).value({"width": n})

    with pytest.raises(ValueError, match="declared count scale.*executed count 2"):
        graph.norm(x, "wrong", gain=False, kind="l2", eps=0, over=wrong)
    good.producer.attrs["over"] = wrong
    with pytest.raises(DerivationError, match="declared count scale.*executed count 2"):
        rules.forward(good.producer, [Mono()], None, ctx)
    with pytest.raises(UnsupportedMeasurementError, match="declared count scale.*executed count 2"):
        model(None, inputs={"x": row})


def test_l2_group_split_checks_the_executed_feature_extent():
    from tensor_engine import lipschitz, torch_ops
    from tensor_engine.errors import UnsupportedMeasurementError

    graph = Graph()
    width = graph.dim("width", width=1, base_size=4)
    x = graph.input("x", width, encoding="dense")
    over = Reduction.of(graph, (width,), "norm", executed=((2,), 3), groups=2)
    y = graph.norm(x, "norm", gain=False, kind="l2", eps=0, over=over)
    graph.loss(y)
    model = GraphModel(graph, None, {}, Shape({"width": 4}, {"width": 2}, {})).double()
    cap = lipschitz.certify(model, 1).outputs[y.name].size.evaluate({})
    row = torch.ones(1, 1, 2, dtype=torch.float64)
    actual = torch_ops.norm(row, over.axes, kind="l2", eps=0, split=over.split(row.dim()))
    assert cap < actual.square().mean().sqrt().item() == 1
    with pytest.raises(UnsupportedMeasurementError, match="axis 2 has extent 2, expected 8 in 2 groups"):
        model(None, inputs={"x": row})
    full = row.repeat(1, 1, 4)
    (out,), _ = model(None, inputs={"x": full})
    assert out.square().mean().sqrt().item() == pytest.approx(cap)


def test_position_reduction_counts_of_each_position_axis_are_evaluated():
    """Two position axes with exact counts (3 and 5): prediction reads the reduced axis's count and execution agrees;
    a count taken from the other axis is wrong."""
    graph = Graph(seq=Mono.of(tokens=1))
    graph.position_extents.update({("x", 1): (3, Mono.of(tokens=1)), ("x", 2): (5, Mono.of(width=1))})
    feature = graph.dim("feature")
    x = graph.input("x", feature, encoding="dense")
    x.layout = ("batch", ("input", "x", 1), ("input", "x", 2), feature)     # executed as (batch, 3, 5, feature)
    layout = ("batch", Count(Mono.of(tokens=1), ("input", "x", 1)), Count(Mono.of(width=1), ("input", "x", 2)), feature)
    ys = [graph.norm(x, f"axis{axis}", gain=False, kind="l2", eps=0.0, over=_reduce(graph, layout, (axis,)))
          for axis in (1, 2)]
    engine = GraphModel(graph, None, {}, Shape({"feature": 5}, {"tokens": 1, "width": 1}, {})).double()
    sample = torch.randn(4000, 3, 5, 5, dtype=torch.float64, generator=torch.Generator().manual_seed(0))
    _, values = engine(None, inputs={"x": sample}, record=True)
    predicted = engine.predicted_rms(7)
    for y, count in zip(ys, (3, 5)):
        assert predicted[y.name][0] == pytest.approx(count ** -0.5)
        # exact: each reduced slice has unit norm, so the mean square is 1/count up to the rounding of an n-term sum
        assert values[y.name][0].pow(2).mean().sqrt().item() == pytest.approx(
            count ** -0.5, rel=sample.numel() * torch.finfo(sample.dtype).eps)
    assert ys[0].producer.attrs["over"].size == Mono.of(tokens=1)
    assert ys[1].producer.attrs["over"].size == Mono.of(width=1)


def test_position_count_without_a_known_input_extent_or_ratio_is_rejected():
    graph = Graph(seq=Mono.of(tokens=1))
    x = graph.input("x", graph.dim("feature"), encoding="dense")
    layout = ("batch", Count(Mono.of(tokens=1), ("input", "missing", 1)), *x.dims)
    with pytest.raises(ValueError, match="norm: position count requires concrete extent for input 'missing' axis 1"):
        _reduce(graph, layout, (1,))
    graph.position_extents[("missing", 1)] = (3, Mono.of(tokens=1))
    graph.norm(x, "known", gain=False, kind="l2", over=_reduce(graph, layout, (1,)))
    engine = GraphModel(graph, None, {}, Shape({"feature": 5}, {}, {})).double()
    with pytest.raises(ValueError, match="'missing' axis 1: its count needs the ratio of axis 'tokens'"):
        engine.predicted_rms(3)


def test_a_channel_axis_is_a_layer_norm_over_every_other_axis():
    from tensor_engine import torch_ops

    x = torch.randn(4, 3, 5, dtype=torch.float64)
    torch.testing.assert_close(torch_ops.norm(x, (0, 2), kind="layer", eps=1e-5, channel_axis=1),
                               F.batch_norm(x, None, None, training=True, eps=1e-5))
    for kind, dims, split in (("rms", (0, 2), None), ("layer", (0,), None), ("layer", (0, 2), (2, 5))):
        with pytest.raises(ValueError, match="an unreduced channel axis is an ungrouped layer norm's over every other"):
            torch_ops.norm(x, dims, kind=kind, channel_axis=1, split=split)


def test_reduction_counts_follow_a_scaled_graph():
    """`Graph.along` maps the batch and position counts and the graph's recorded input extents alike."""
    graph = Graph(seq=Mono.of(tokens=1))
    graph.position_extents[("x", 1)] = (3, Mono.of(tokens=1))
    x = graph.input("x", graph.dim("feature", width=1), encoding="dense")
    ys = [graph.norm(x, f"l2_{axis}", gain=False, kind="l2", over=_reduce(graph, _layout(graph, x), (axis,)))
          for axis in (0, 1)]
    scaled = graph.along({"tokens": Fraction(2), "batch": Fraction(3)})
    assert [scaled.ops[k].attrs["over"].size for k in (0, 1)] == [Mono.of(t=3), Mono.of(t=2)]
    assert scaled.position_extents == {("x", 1): (3, Mono.of(t=2))}
    assert [y.producer.attrs["over"].size for y in ys] == [Mono.of(batch=1), Mono.of(tokens=1)]


def test_l2_executed_axes_follow_the_execution_layout():
    """The reduced position axis is stored last; init prediction and execution both read its count."""
    graph = Graph(seq=Mono.of(height=1))
    feature = graph.dim("feature")
    x = graph.input("x", feature, encoding="dense")
    layout = ("batch", graph.seq, Count(Mono(), 5), feature)
    x.layout = ("batch", 5, feature, graph.seq)
    y = graph.norm(x, "height_l2", gain=False, kind="l2", eps=0.0, over=_reduce(graph, layout, (1,), executed=(3,)))
    assert y.producer.attrs["over"].size == Mono.of(height=1)
    assert y.producer.attrs["over"].axes == (3,)
    engine = GraphModel(graph, None, {}, Shape({"feature": 3}, {"height": 2}, {}), seq_len=2).double()
    logical = torch.arange(1, 61, dtype=torch.float64).reshape(2, 2, 5, 3)
    stored = logical.permute(0, 2, 3, 1)              # the height axis is stored last
    _, values = engine(None, inputs={"x": stored}, record=True)
    expected = logical / torch.linalg.vector_norm(logical, dim=1, keepdim=True)
    torch.testing.assert_close(values[y.name][0], expected.permute(0, 2, 3, 1))
    assert engine.predicted_rms(7)["height_l2"][0] == pytest.approx(7 ** -0.5)       # the count is seq_len


@pytest.mark.parametrize(("axis", "count"), (("batch", 8), ("position", 6)))
def test_l2_init_prediction_uses_the_reduced_count_not_the_feature_dims(axis, count):
    """Feature size 5 differs from the batch (8) and position (6) counts: the predicted RMS is count^-1/2, which is
    what executes."""
    graph = Graph(seq=Mono.of(tokens=1))
    x = graph.input("x", graph.dim("feature"), encoding="dense")
    y = graph.norm(x, "l2", gain=False, kind="l2", eps=0.0,
                   over=_reduce(graph, _layout(graph, x), (0 if axis == "batch" else 1,)))
    batch, positions = (8, 3) if axis == "batch" else (2, 6)
    engine = GraphModel(graph, None, {}, Shape({"feature": 5}, {}, {}), seq_len=positions).double()
    # every slice of the reduced axis has unit norm: the mean square is 1/count up to the rounding of an n-term sum
    shape = (batch, positions * 20, 5) if axis == "batch" else (batch * 20, positions, 5)
    sample = torch.randn(shape, dtype=torch.float64, generator=torch.Generator().manual_seed(0))
    _, values = engine(None, inputs={"x": sample}, record=True)
    executed = values[y.name][0].pow(2).mean().sqrt().item()
    predicted = engine.predicted_rms(positions, batch=batch)["l2"][0]
    assert predicted == pytest.approx(count ** -0.5)
    assert executed == pytest.approx(predicted, rel=sample.numel() * torch.finfo(sample.dtype).eps)
    assert y.producer.attrs["over"].size == (Mono.of(batch=1) if axis == "batch" else Mono.of(tokens=1))


def test_batch_l2_init_prediction_needs_the_batch_size():
    graph = Graph()
    x = graph.input("x", graph.dim("feature"), encoding="dense")
    graph.norm(x, "l2", gain=False, kind="l2", over=_reduce(graph, _layout(graph, x), (0,)))
    engine = GraphModel(graph, None, {}, Shape({"feature": 5}, {}, {})).double()
    with pytest.raises(ValueError, match="a count of the batch needs its size"):
        engine.predicted_rms(3)


def test_clamped_l2_prediction_is_the_executed_clamp_not_an_added_eps():
    """F.normalize divides by max(||x||, eps): constant unit inputs over 4 features (norm 2) clamped at eps=3 give
    entries 1/3; an eps added to the squared norm would give 4+3 or 4+9 under the root."""
    graph = Graph()
    x = graph.input("x", graph.dim("feature"), encoding="dense")
    y = graph.norm(x, "l2", gain=False, kind="l2", eps=3.0, clamp=True)
    engine = GraphModel(graph, None, {}, Shape({"feature": 4}, {}, {})).double()
    _, values = engine(None, inputs={"x": torch.ones(2, 3, 4, dtype=torch.float64)}, record=True)
    torch.testing.assert_close(values[y.name][0], torch.full((2, 3, 4), 1 / 3, dtype=torch.float64))
    assert engine.predicted_rms(3)["l2"][0] == pytest.approx(1 / 3)
    graph.norm(x, "unclamped", gain=False, kind="l2", eps=0.0, clamp=True)
    assert GraphModel(graph, None, {}, Shape({"feature": 4}, {}, {})).double().predicted_rms(3)["unclamped"][0] \
        == pytest.approx(0.5)


@pytest.mark.parametrize("over_count", [1, 2])
def test_feature_l2_coefficients_match_output_and_backward_scaling(over_count):
    from tensor_engine.primitives.norm import Norm

    graph = Graph()
    first = graph.dim("first", width=1)
    last = graph.dim("last", width=1)
    x = graph.input("x", (first, last), encoding="dense")
    over = (first, last) if over_count == 2 else (last,)
    y = graph.norm(x, "l2", gain=False, kind="l2", over=over)
    primitive = Norm()
    (forward,) = primitive.forward(y.producer, [Mono()], None, _EvalContext(graph, Assumptions(), {}))
    (backward,) = primitive.backward(y.producer, [Mono()], Mono(), None, Mono(), None)
    outputs, gradients = [], []
    for width in (8, 16):
        engine = GraphModel(graph, None, {}, Shape({"first": 1, "last": 1}, {"width": width}, {})).double()
        inputs = torch.ones(2, 4, width, width, dtype=torch.float64, requires_grad=True)
        _, values = engine(None, inputs={"x": inputs}, record=True, retain_grad=True)
        output = values[y.name][0]
        projection = torch.ones_like(output)
        projection[..., ::2] = -1
        gradient, = torch.autograd.grad((output * projection).sum(), inputs)
        outputs.append(output.square().mean().sqrt())
        gradients.append(gradient.square().mean().sqrt())
    expected_output = torch.tensor(forward.value({"width": 2}), dtype=torch.float64)
    expected_gradient = torch.tensor(backward.value({"width": 2}), dtype=torch.float64)
    torch.testing.assert_close(outputs[1] / outputs[0], expected_output)
    torch.testing.assert_close(gradients[1] / gradients[0], expected_gradient)


def test_clamped_l2_has_a_finite_gradient_at_zero_like_f_normalize():
    from tensor_engine import torch_ops

    x = torch.zeros(2, 3, dtype=torch.float64, requires_grad=True)
    (actual,) = torch.autograd.grad(torch_ops.norm(x, (-1,), eps=1e-3, kind="l2", clamp=True).sum(), x)
    (expected,) = torch.autograd.grad(F.normalize(x, dim=-1, eps=1e-3).sum(), x)
    assert torch.isfinite(actual).all()
    torch.testing.assert_close(actual, expected)


@pytest.mark.parametrize("channels_first", [False, True])
@pytest.mark.parametrize("gain", [False, True])
def test_grouped_reduction_executes_group_norm(gain, channels_first):
    """A `Reduction` over the channels and positions in 2 channel groups centres and normalises each group over its
    positions (`F.group_norm`), on the trailing channels of the token layout or on a physical channel axis."""
    graph = Graph()
    channels = graph.dim("channels", width=1)
    x = graph.input("x", channels, encoding="dense")
    axes = (1, 2) if channels_first else (2, 1)         # the channels, then the positions
    over = Reduction.of(graph, (channels, Count(graph.seq)), "norm", (axes, 3), groups=2)
    y = graph.norm(x, "norm", gain=gain, kind="layer", eps=1e-5, over=over)
    if channels_first:
        y.producer.attrs["channel_axis"] = 1
    roles = parameter_roles(graph)
    rules = {name: Rule(name, "check", Mono(), Mono(), Mono(), Mono(), role=roles[name], stock=None,
                        status=Status.STEPPED)
             for name in graph.params}
    engine = GraphModel(graph, None, rules, Shape({"channels": 4}, {"width": 2}, {})).double()
    weight = None
    if gain:
        weight = engine.params[engine.key("norm", 0)]
        with torch.no_grad():
            weight.copy_(torch.linspace(-1.5, 2.0, 8, dtype=torch.float64))
    inputs = torch.linspace(-1.3, 2.1, 2 * 5 * 8, dtype=torch.float64).reshape(2, 5, 8).sin()
    if channels_first:
        inputs = inputs.movedim(-1, 1).contiguous()
    inputs.requires_grad_()
    _, values = engine(None, inputs={"x": inputs}, record=True, retain_grad=True)
    expected = F.group_norm(inputs if channels_first else inputs.movedim(-1, 1), 2, weight, None, 1e-5)
    actual = values[y.name][0]
    torch.testing.assert_close(actual, expected if channels_first else expected.movedim(1, -1))
    projection = torch.linspace(-0.7, 1.1, actual.numel(), dtype=torch.float64).reshape_as(actual)
    (actual_grad,) = torch.autograd.grad((actual * projection).sum(), inputs, retain_graph=True)
    (expected_grad,) = torch.autograd.grad(
        (expected * (projection if channels_first else projection.movedim(-1, 1))).sum(), inputs)
    torch.testing.assert_close(actual_grad, expected_grad)
    assert str(over) == f"(channels,None~{graph.seq})@{axes[0]},{axes[1]}/2"
    with pytest.raises(ValueError, match="2 groups split one reduced feature dim"):
        Reduction.of(graph, (Count(graph.seq),), "norm", ((1,), 3), groups=2)
    with pytest.raises(ValueError, match="a group count is a positive int"):
        Reduction.of(graph, (channels,), "norm", groups=0)


def test_grouped_rms_reduction_normalises_each_channel_group_over_its_positions():
    graph = Graph()
    channels = graph.dim("channels", width=1)
    x = graph.input("x", channels, encoding="dense")
    over = Reduction.of(graph, (channels, Count(graph.seq)), "norm", ((2, 1), 3), groups=2)
    y = graph.norm(x, "norm", gain=False, kind="rms", eps=1e-5, over=over)
    engine = GraphModel(graph, None, {}, Shape({"channels": 4}, {"width": 2}, {})).double()
    inputs = torch.linspace(-1.3, 2.1, 2 * 5 * 8, dtype=torch.float64).reshape(2, 5, 8).sin()
    _, values = engine(None, inputs={"x": inputs}, record=True)
    grouped = inputs.reshape(2, 5, 2, 4)
    expected = grouped / (grouped.pow(2).mean((1, 3), keepdim=True) + 1e-5).sqrt()
    torch.testing.assert_close(values[y.name][0], expected.reshape(2, 5, 8))

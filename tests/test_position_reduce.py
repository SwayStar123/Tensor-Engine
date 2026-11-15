"""Graph API guards and init reads for position reductions."""
import pytest

from tensor_engine import Graph, Mono


def test_frontend_rejects_growing_position_reduce_after_trainable_parameter():
    import torch
    from torch import nn
    from tensor_engine.errors import FrontendError
    from tensor_engine.frontend import trace

    class Model(nn.Module):
        def __init__(self, rows, columns):
            super().__init__()
            self.rows = rows
            self.columns = columns
            self.linear = nn.Linear(3, 3, bias=False)

        def forward(self, x):
            return self.linear(x).mean(1).sum(1)

    def example(model):
        return (torch.randn(2, model.rows, model.columns, 3),)

    with pytest.raises(
        FrontendError,
        match="mean: growing position reduction has reachable upstream trainable parameters linear.weight",
    ):
        trace(Model, example, widths=None, layouts={"x": "BTTF"},
              axes={"rows": (4, 8), "columns": (5, 10)}, check=True)


@pytest.mark.parametrize("keepdim", [False, True])
@pytest.mark.parametrize("axis", [1, 2, -1])
@pytest.mark.parametrize("explicit_shape", [False, True])
def test_position_reduce_rejects_integer_physical_layout(keepdim, axis, explicit_shape):
    graph = Graph()
    x = graph.input("x", graph.dim("feature"), encoding="dense")
    shape = ("batch", 3, 4)
    if not explicit_shape:
        x = graph.reshape(x, x.dims, "physical")
        x.producer.attrs["physical_shape"] = shape
    before = len(graph.ops)
    with pytest.raises(ValueError, match="mean:.*unverified reduction layout"):
        graph.position_reduce(x, "mean", axes=(axis,), keepdim=keepdim,
                            input_shape=shape if explicit_shape else None)
    assert len(graph.ops) == before


@pytest.mark.parametrize("shape", [
    ("batch", 3, "feature"),
    ("batch", Mono(), "feature", "feature"),
    (Mono(), "batch", "feature"),
])
def test_position_reduce_rejects_noncanonical_axis_roles(shape):
    graph = Graph()
    feature = graph.dim("feature")
    x = graph.input("x", feature, encoding="dense")
    shape = tuple(feature if dim == "feature" else dim for dim in shape)
    with pytest.raises(ValueError, match="mean:.*unverified reduction"):
        graph.position_reduce(x, "mean", input_shape=shape)


@pytest.mark.parametrize("keepdim", [False, True])
def test_position_reduce_downstream_linear_executes(keepdim):
    import torch
    from tensor_engine.torch_model import GraphModel, Shape
    from tensor_engine import ADAM, derive, parameterize

    graph = Graph()
    x = graph.input("x", graph.dim("feature"), encoding="dense")
    mean = graph.position_reduce(x, "mean", keepdim=keepdim)
    output = graph.linear(mean, graph.dim("out"), "downstream")
    graph.loss(output)
    derivation = derive(graph)
    model = GraphModel(graph, derivation, parameterize(derivation, ADAM),
                       Shape({"feature": 4, "out": 2}, {}, {}))
    inputs = torch.randn(2, 3, 4, requires_grad=True)
    actual = model(None, inputs={"x": inputs})[0][0]
    op = output.producer
    expected = inputs.mean(1, keepdim=keepdim) @ (model.params[model._key(op, 0)] * model.use_multiplier(op)).T
    torch.testing.assert_close(actual, expected)
    torch.testing.assert_close(torch.autograd.grad(actual.sum(), inputs, retain_graph=True)[0],
                               torch.autograd.grad(expected.sum(), inputs)[0])


def test_growing_position_reduce_rejects_downstream_parameter():
    graph = Graph(seq=Mono.of(seq=1), positions=Mono.of(seq=1))
    x = graph.input("x", graph.dim("feature"), encoding="dense")
    mean = graph.position_reduce(x, "mean", keepdim=True)
    activated = graph.act(mean, "relu", "activated")

    with pytest.raises(
        ValueError,
        match="downstream: parameter downstream follows growing position reduction mean",
    ):
        graph.linear(activated, graph.dim("out"), "downstream")
    assert "downstream" not in graph.params


def test_growing_position_reduce_allows_downstream_frozen_shared_parameter():
    graph = Graph(seq=Mono.of(seq=1), positions=Mono.of(seq=1))
    feature = graph.dim("feature")
    output = graph.dim("output")
    source = graph.input("source", feature, encoding="dense")
    graph.linear(source, output, "shared")
    graph.freeze("shared")
    x = graph.input("x", feature, encoding="dense")
    mean = graph.position_reduce(x, "mean", keepdim=True)

    downstream = graph.linear(mean, output, "downstream", shared="shared")

    assert downstream.producer.param is graph.params["shared"]
    assert not downstream.producer.param.trainable


@pytest.mark.parametrize("operation", ["mean", "sum"])
def test_growing_position_reduce_rejects_reachable_upstream_parameter(operation):
    graph = Graph(seq=Mono.of(seq=1), positions=Mono.of(seq=1))
    x = graph.input("x", graph.dim("feature"), encoding="dense")
    mapped = graph.linear(x, graph.dim("hidden"), "upstream")
    activated = graph.act(mapped, "relu", "activated")

    with pytest.raises(
        ValueError,
        match=f"pooled: growing position reduction has reachable upstream trainable parameters upstream",
    ):
        graph.position_reduce(activated, "pooled", keepdim=True, operation=operation)
    assert "pooled" not in graph.tensors


@pytest.mark.parametrize("count", [Mono.of(seq=1), Mono.of(length=1)])
@pytest.mark.parametrize("keepdim", [False, True])
@pytest.mark.parametrize("operation", ["mean", "sum"])
def test_position_reduction_records_scaling_pooled_count(count, keepdim, operation):
    graph = Graph(seq=count, positions=count)
    x = graph.input("x", graph.dim("features"), encoding="dense")
    reduced = graph.position_reduce(x, "pooled", keepdim=keepdim, operation=operation)
    op = reduced.producer
    assert op.attrs["reduced_dims"] == (count,)
    assert op.attrs["factor"] == (-count if operation == "mean" else Mono())
    assert op.attrs["operation"] == operation


def test_position_reduction_rejects_shrinking_pooled_count():
    graph = Graph(seq=Mono.of(length=-1), positions=Mono.of(length=-1))
    x = graph.input("x", graph.dim("features"), encoding="dense")
    with pytest.raises(ValueError, match="pooled.*growing dimensions must have positive powers"):
        graph.position_reduce(x, "pooled")


def test_position_reduction_reports_coherent_trained_change_assumption():
    from tensor_engine import ADAM, derive_for
    from tensor_engine.primitives.position_reduce import INDEPENDENT_POSITIONS

    graph = Graph()
    x = graph.input("x", graph.dim("feature"), encoding="dense")
    graph.loss(graph.position_reduce(x, "mean", keepdim=True))
    derivation = derive_for(graph, ADAM)
    assert INDEPENDENT_POSITIONS in derivation.stated
    assert "coherently aligned across every growing reduced position axis" in INDEPENDENT_POSITIONS.statement


@pytest.mark.parametrize("kind", ["adaptive_avg", "adaptive_max"])
def test_position_reduce_audit_adaptive_pool_rejects_scaling_count(kind):
    graph = Graph(seq=Mono.of(length=1))
    x = graph.input("x", graph.dim("features"), encoding="dense")
    spatial = graph.reshape(x, x.dims, "spatial")
    spatial.producer.attrs.update(physical_shape=("batch", 1, graph.seq, 1), source_batch_axis=0)
    with pytest.raises(ValueError, match="pooled: requires a fixed pooled count"):
        graph.spatial_pool(spatial, "pooled", {"kind": kind, "output_size": 1})
    assert len(graph.ops) == 1


def test_position_reduce_allows_fixed_count_with_scaling_gradient_coherence():
    graph = Graph(positions=Mono.of(length=1))
    x = graph.input("x", graph.dim("features"), encoding="dense")
    mean = graph.position_reduce(x, "mean", keepdim=True)
    assert mean.producer.kind == "position_reduce"


@pytest.mark.parametrize("kind", ["avg", "max"])
def test_position_reduce_audit_fixed_kernel_pool_rejects_growing_spatial_dims(kind):
    graph = Graph(seq=Mono.of(length=1))
    x = graph.input("x", graph.dim("features"), encoding="dense")
    spatial = graph.reshape(x, x.dims, "spatial")
    spatial.producer.attrs.update(physical_shape=("batch", 1, graph.seq, 1), source_batch_axis=0)
    with pytest.raises(ValueError, match="pooled: requires a fixed pooled count"):
        graph.spatial_pool(spatial, "pooled", {"kind": kind, "kernel_size": 2})


def _pooled(kind, intervening):
    graph = Graph()
    channels = graph.dim("channels")
    x = graph.input("x", channels, encoding="dense")
    config = {"kind": kind, "output_size" if kind.startswith("adaptive") else "kernel_size": 1}
    pooled = graph.spatial_pool(x, "pool", config, input_shape=("batch", channels, 2, 2))
    if intervening == "activation":
        pooled = graph.act(pooled, "relu", "activation")
    elif intervening == "linear":
        pooled = graph.linear(pooled, graph.dim("mapped"), "linear")
    elif intervening == "add":
        pooled = graph.add(pooled, pooled, "add")
    return graph, pooled


@pytest.mark.parametrize("kind", ["avg", "max", "adaptive_avg", "adaptive_max"])
@pytest.mark.parametrize(("intervening", "explicit_shape"),
                         [(i, True) for i in ("none", "activation", "linear", "add")] + [("linear", False)])
def test_position_reduce_rejects_unverified_pool_output(kind, intervening, explicit_shape):
    graph, pooled = _pooled(kind, intervening)    # a conflicting shape, or a layout the linear loses
    before = len(graph.ops)
    with pytest.raises(ValueError, match="mean:.*unverified reduction layout.*" + pooled.name):
        graph.position_reduce(pooled, "mean", keepdim=True,
                              input_shape=("batch", Mono(), *pooled.dims) if explicit_shape else None)
    assert len(graph.ops) == before


@pytest.mark.parametrize("kind", ["avg", "max", "adaptive_avg", "adaptive_max"])
@pytest.mark.parametrize("intervening", ["none", "activation", "add"])
@pytest.mark.parametrize(("axes", "message"), [((1,), "feature-axis reduction is not represented"),
                                               ((2, 3), "reduced axes must be verified position axes")])
def test_position_reduce_rejects_verified_pool_output(kind, intervening, axes, message):
    graph, pooled = _pooled(kind, intervening)
    assert pooled.physical_layout is not None
    before = len(graph.ops)
    with pytest.raises(ValueError, match="mean:.*" + message):
        graph.position_reduce(pooled, "mean", axes=axes, keepdim=True)
    assert len(graph.ops) == before


@pytest.mark.parametrize("intervening", [False, True])
def test_position_reduce_requires_recorded_layout_for_unknown_op(intervening):
    graph = Graph()
    x = graph.input("x", graph.dim("feature"), encoding="dense")
    unverified = graph.slice(x, x.dims, "unverified")
    if intervening:
        unverified = graph.act(unverified, "relu", "activation")
    with pytest.raises(ValueError, match="mean:.*unverified reduction layout"):
        graph.position_reduce(unverified, "mean", input_shape=("batch", Mono(), *x.dims))


def test_position_reduce_supplied_shape_cannot_override_recorded_physical_axes():
    graph = Graph()
    feature = graph.dim("feature")
    x = graph.input("x", feature, encoding="dense")
    mapped = graph.linear(x, feature, "map")
    mapped.producer.attrs["physical_shape"] = ("batch", feature, Mono())
    with pytest.raises(ValueError, match="mean:.*unverified reduction layout"):
        graph.position_reduce(mapped, "mean", input_shape=("batch", Mono(), feature))


POSITION_MEAN_SIZES, POSITION_MEAN_SEEDS = 0.1, 10


def _position_mean(fn: str, origin: str = "data"):
    """The executed slope along seq (T = 64..1024, Gaussian dense inputs of ``origin``) of the mean over the positions
    of ``fn`` of the input, against the derivation's."""
    import numpy as np
    import torch
    from tensor_engine import ADAM, derive_for, parameterize
    from tensor_engine.torch_model import GraphModel, Shape
    from tensor_engine.validate import engine_slope
    from .slope_checks import slope_check

    graph = Graph(seq=Mono.of(seq=1), positions=Mono.of(seq=1))
    x = graph.input("x", graph.dim("feats"), encoding="dense", origin=origin)
    graph.loss(graph.position_reduce(graph.act(x, fn, "y"), "mean", keepdim=True))
    d = derive_for(graph, ADAM)
    rules = parameterize(d, ADAM)
    ratios = (1, 4, 16)
    models = {r: GraphModel(graph, d, rules, Shape({"feats": 8}, {"seq": r}, {})) for r in ratios}
    rms = [[float(models[r](None, inputs={"x": torch.randn(4, 64 * r, 8, generator=torch.Generator().manual_seed(seed),
                                                            dtype=torch.float64)})[0][0].pow(2).mean().sqrt())
            for seed in range(POSITION_MEAN_SEEDS)] for r in ratios]
    return slope_check("forward", f"mean of {fn}", engine_slope(d.forward["mean"], "seq", ratios), ratios,
                       np.array(rms).tolist())


def test_a_position_mean_of_an_odd_function_of_the_data_averages_down():
    """The control: tanh of a sign-symmetric input has mean zero, so its mean over T positions is T^-1/2, as read."""
    from tensor_engine.validate import off
    assert off([_position_mean("tanh")], POSITION_MEAN_SIZES) == []


@pytest.mark.parametrize("fn", ["relu", "abs", "gelu"])
def test_a_position_mean_of_a_non_odd_function_of_the_data_keeps_its_mean(fn):
    """A non-odd map of the data has a nonzero mean every position shares: its mean over T positions is Theta(1), read
    coherent (`provenance.position_mean_sources`)."""
    from tensor_engine.validate import off
    assert off([_position_mean(fn)], POSITION_MEAN_SIZES) == []


def test_the_position_mean_check_fires_without_the_coherent_reading(monkeypatch):
    """Negative control: reading relu's positions as zero-mean (orthogonal) gives T^-1/2, which execution refutes."""
    from tensor_engine import provenance
    from tensor_engine.validate import fired
    monkeypatch.setattr(provenance, "position_mean_sources", lambda t, out: [])
    assert fired([_position_mean("relu")], POSITION_MEAN_SIZES)


def test_an_odd_map_of_an_input_not_declared_sign_symmetric_is_read_coherent():
    """Negative control: a fixed-map input's law is not declared sign-symmetric, so tanh of it is read coherent
    (Theta(1)); fed sign-symmetric entries, execution averages down, which the check reports."""
    from tensor_engine.validate import fired
    assert fired([_position_mean("tanh", origin="fixed_map")], POSITION_MEAN_SIZES)

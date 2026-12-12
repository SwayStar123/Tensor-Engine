"""Spatial pools require verified channel and position roles."""
import pytest

from tensor_engine import Graph
from tensor_engine.errors import DerivationError


@pytest.mark.parametrize("kind", ["adaptive_avg", "adaptive_max", "avg", "max"])
@pytest.mark.parametrize(("layout", "error"), [("feature_spatial", DerivationError), ("integer", ValueError),
                                               ("wrong_feature", ValueError), ("multi_feature", ValueError),
                                               ("wrong_batch", ValueError)])
@pytest.mark.parametrize("explicit", [False, True])
def test_pool_rejects_unverified_roles_before_downstream_linear(kind, layout, error, explicit):
    graph = Graph()
    feature = graph.dim("feature")
    other = graph.dim("other")
    x = graph.input("x", (feature, other) if layout == "multi_feature" else feature, encoding="dense")
    shapes = {
        "feature_spatial": ("batch", 1, feature, 1),
        "integer": ("batch", 1, 4, 1),
        "wrong_feature": ("batch", other, 4, 1),
        "multi_feature": ("batch", feature, 4, 1),
        "wrong_batch": (2, feature, 4, 1),
    }
    spatial = graph.reshape(x, x.dims, "spatial")
    shape = shapes[layout]
    if not explicit:
        spatial.producer.attrs["physical_shape"] = shape
    config = {"kind": kind, "output_size": 1} if kind.startswith("adaptive") else {
        "kind": kind, "kernel_size": (4, 1)}
    before = len(graph.ops)
    with pytest.raises(error, match="pool: spatial_pool.*(feature-axis reduction|unverified reduction layout)"):
        pooled = graph.spatial_pool(spatial, "pool", config, input_shape=shape if explicit else None)
        graph.linear(pooled, graph.dim("out"), "downstream")
    assert len(graph.ops) == before


@pytest.mark.parametrize("size", [1, 2])
def test_max_pool_zero_needs_a_real_tap_in_every_window(size):
    import torch

    from tensor_engine.primitives import of
    from tensor_engine.primitives.dependence import Step

    graph = Graph()
    channel = graph.dim("channel")
    x = graph.input("x", channel, encoding="dense")
    x.layout = ("batch", channel, size, size)
    config = dict(kind="max", kernel_size=2, padding=1, dilation=2)
    op = graph.spatial_pool(x, "pool", config).producer
    data = torch.zeros(1, 1, size, size, dtype=torch.float64)
    primitive = of(op)

    def run(xs, w):
        return primitive.run(op, xs, w, None)

    actual = run([data], None)
    expected = -torch.inf if size == 1 else 0.
    assert (actual == expected).all()
    assert primitive.index_map(op).inputs[0].unsure == (size == 1)
    assert primitive.forward_zero(op, [True], None) == (size == 2)
    step = Step(op, None, [data.shape], actual.shape, None, [data], run, (None,))
    torch.testing.assert_close(primitive.constants(op, step), actual)

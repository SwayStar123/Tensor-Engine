"""Spatial pools require verified channel and position roles."""
import pytest

from tensor_engine import Graph


@pytest.mark.parametrize("kind", ["adaptive_avg", "adaptive_max", "avg", "max"])
@pytest.mark.parametrize("layout", ["feature_spatial", "integer", "wrong_feature", "multi_feature", "wrong_batch"])
@pytest.mark.parametrize("explicit", [False, True])
def test_pool_rejects_unverified_roles_before_downstream_linear(kind, layout, explicit):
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
    with pytest.raises(ValueError, match="pool: spatial_pool.*(feature-axis reduction|unverified reduction layout)"):
        pooled = graph.spatial_pool(spatial, "pool", config, input_shape=shape if explicit else None)
        graph.linear(pooled, graph.dim("out"), "downstream")
    assert len(graph.ops) == before

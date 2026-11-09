"""Position maps compose, and parameter gradients use the loss's normalization."""
import pytest

from tensor_engine import ADAM, Graph, Mono, derive_for


@pytest.mark.parametrize("keepdim", [False, True])
def test_mean_over_several_growing_axes_matches_a_fixed_position_control(keepdim):
    rows, columns = Mono.of(rows=1), Mono.of(columns=1)
    graph = Graph(seq=rows + columns, positions=rows + columns)
    x = graph.input("x", graph.dim("features"), encoding="dense")
    x.layout = ("batch", rows, columns, *x.dims)
    h = graph.act(graph.linear(x, graph.dim("hidden", width=1), "a"), "relu", "h")
    pooled = graph.position_reduce(h, "pooled", axes=(1, 2), keepdim=keepdim)
    graph.loss(graph.linear(pooled, graph.dim("classes"), "b"))
    control = graph.along({"rows": 0, "columns": 0, "width": 1}, axis="width")
    actual, expected = derive_for(graph, ADAM), derive_for(control, ADAM)
    assert actual.issues == expected.issues == []
    for name in ("a", "b"):
        assert actual.params[name].grad == expected.params[name].grad
        assert actual.params[name].mu == expected.params[name].mu


def test_losses_with_different_position_counts_refuse_the_ambiguous_average():
    graph = Graph(seq=Mono.of(length=1))
    x = graph.input("x", graph.dim("features"), encoding="dense")
    h = graph.linear(x, graph.dim("hidden", width=1), "weight")
    graph.loss(h)
    graph.loss(graph.position_reduce(h, "pooled", keepdim=True))
    with pytest.raises(ValueError, match="loss inputs have counts"):
        derive_for(graph, ADAM)


@pytest.mark.xfail(strict=True, raises=AssertionError,
                   reason="exact-zero logits inherit a vanishing scale and trigger a false regime diagnostic")
def test_nested_pool_counts_compose_with_an_equivalent_single_pool():
    graph = Graph()
    features = graph.dim("features")
    x = graph.input("x", features, encoding="dense")
    h = graph.linear(x, graph.dim("hidden", width=1), "weight")
    first, second = graph.dim("first", compression=1), graph.dim("second", compression=1)
    pooled = graph.pool(h, graph.zero(h), first, "first_pool", bias=False)
    pooled = graph.pool(pooled, graph.zero(pooled), second, "second_pool", bias=False)
    graph.loss(graph.linear(pooled, graph.dim("classes"), "readout"))
    control = Graph()
    y = control.input("x", control.dim("features"), encoding="dense")
    y = control.linear(y, control.dim("hidden", width=1), "weight")
    block = control.dim("block", compression=2)
    y = control.pool(y, control.zero(y), block, "pooled", bias=False)
    control.loss(control.linear(y, control.dim("classes"), "readout"))
    assert graph.position_count(pooled) == control.position_count(y)
    actual, expected = derive_for(graph, ADAM), derive_for(control, ADAM)
    assert actual.issues == expected.issues == []
    for name in ("weight", "readout"):
        assert actual.params[name].grad == expected.params[name].grad
        assert actual.params[name].mu == expected.params[name].mu


def test_position_selection_and_feature_expansion_keep_the_remaining_count():
    graph = Graph(seq=Mono.of(length=1))
    x = graph.input("x", graph.dim("features"), encoding="dense")
    selected = graph.slice(x, x.dims, "selected", position_index=(1, 0))
    expanded = graph.expand(selected, (graph.dim("copies", copies=1), *x.dims), "expanded", new=(0,))
    control = Graph()
    y = control.input("x", control.dim("features"), encoding="dense")
    reduced = control.position_reduce(y, "single", keepdim=False)
    assert graph.position_count(expanded) == control.position_count(reduced)


def test_unrecorded_input_extent_refuses_instead_of_assuming_a_count():
    graph = Graph()
    x = graph.input("x", graph.dim("features"), encoding="dense")
    x.layout = ("batch", ("input", "x", 1), *x.dims)
    with pytest.raises(ValueError, match="no scaling law for input extent"):
        graph.linear(x, graph.dim("output"), "weight")

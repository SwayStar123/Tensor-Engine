"""stream_map: a stream continued at a map of it applied in every block (`tests/test_frontend_postnorm.py` traces one)."""
from fractions import Fraction

import pytest

from tensor_engine import ADAM, Mono, derive_for
from tensor_engine.errors import DerivationError
from tensor_engine.graph import DENSE, Graph
from tensor_engine.linting import lint
from tensor_engine.primitives import PRIMITIVES, of
from tensor_engine.primitives.stream_map import conformance_graph
from tensor_engine.roles import stream_maps
from tensor_engine.validate import SMALL_SIZES, conformance, expected_quantities, fired, measured, off
from tests.test_conformance import _shifted

DEPTH = dict(PRIMITIVES["stream_map"].conformance_case().kwargs)


@pytest.fixture(scope="module")
def depth_checks():
    return conformance(conformance_graph(), ADAM, "depth", **DEPTH)


def test_executed_depth_slopes_are_the_derived_ones(depth_checks):
    """`GraphModel` over 2-16 blocks: both branches, the in-stream gains and biases and the stream after each map."""
    graph = conformance_graph()
    assert measured(depth_checks) == expected_quantities(graph)
    assert {("delta", f"map{k}") for k in (1, 2)} <= {(c.quantity, c.name) for c in depth_checks if c.bound}
    assert off(depth_checks, SMALL_SIZES) == []


def test_a_branch_written_without_its_depth_factor_fires():
    checks = conformance(conformance_graph(), ADAM, "depth", **DEPTH,
                         edit_rules=_shifted({("W_b2", "init_std"): Fraction(1)}, "depth"))
    assert [f for f in fired(checks, SMALL_SIZES) if f.startswith("forward W_b2 ")]


def in_stream_only(gain: bool) -> Graph:
    """`conformance_graph` with frozen weights, training only the norms' gains (``gain``) or only their biases: beside
    the weights' updates the in-stream parameters' are too small to measure at these depths."""
    g = Graph()
    d_in, d, d_ff, d_out = g.dim("in"), g.dim("d_model", width=1), g.dim("d_ff", width=1), g.dim("out")

    def norm(x, k):
        y = g.norm(x, f"ln{k}", kind="layer", gain=gain)
        return y if gain else g.bias(y, f"b{k}")

    h = g.stream(norm(g.linear(g.input("x", d_in, encoding=DENSE), d, "W_e"), "_e"), "stream", depth=Mono.of(depth=1))
    for k in (1, 2):
        h = g.residual(h, g.linear(g.act(g.linear(h, d_ff, f"W_a{k}"), "relu", name=f"act{k}"), d, f"W_b{k}"), f"res{k}")
        h = g.stream_map(h, norm(h, k), f"map{k}")
    g.loss(g.linear(h, d_out, "W_out"))
    g.freeze(*(name for name in g.params if name.startswith("W")))
    return g


@pytest.mark.parametrize("gain", [True, False])
def test_in_stream_parameters_alone_move_the_stream_at_the_derived_rate(gain):
    """Stepping only the in-stream gains (biases), the change of everything downstream is flat in depth at their derived
    lr; at the lr of a parameter inside a branch (L^+1 faster) it grows with depth, which fails."""
    graph = in_stream_only(gain)
    stepped = [name for name in graph.params if graph.params[name].trainable and not name.endswith("_e")]
    assert stepped == (["ln1", "ln2"] if gain else ["b1", "b2"])
    checks = conformance(in_stream_only(gain), ADAM, "depth", **DEPTH)
    assert measured(checks) == expected_quantities(graph)
    assert off(checks, SMALL_SIZES) == []
    assert not [c for c in checks if c.quantity == "delta" and c.bound]         # two-sided: the depth sum is attained
    faster = conformance(in_stream_only(gain), ADAM, "depth", **DEPTH,
                         edit_rules=_shifted({(name, "lr"): Fraction(1) for name in stepped}, "depth"))
    assert [f for f in fired(faster, SMALL_SIZES) if f.startswith("delta   map2 ")]


def _stack(value):
    g = Graph()
    d = g.dim("d", width=1)
    h = g.stream(g.linear(g.input("x", g.dim("in"), encoding=DENSE), d, "W_e"), "stream", depth=Mono.of(depth=1))
    h = g.residual(h, g.linear(g.act(h, "relu", name="a"), d, "W"), "res", scale=Mono())
    return g, h, value(g, h, d)


@pytest.mark.parametrize("value", [
    lambda g, h, d: g.linear(g.input("y", g.dim("in2"), encoding=DENSE), d, "V"),      # not computed from the stream
    lambda g, h, d: g.linear(h, d, "V"),                                               # a new coordinate space
    lambda g, h, d: g.norm(g.dropout(h, 0.1, "drop"), "ln"),                           # a mask drawn in every block
])
def test_only_a_map_in_the_streams_coordinates_continues_it(value):
    g, h, other = _stack(value)
    with pytest.raises(ValueError, match="mapped in its own coordinates"):
        g.stream_map(h, other, "map")


def test_a_map_that_rescales_its_stream_is_refused():
    """A fixed L^-1/2 on the stream in every block: the stream at a typical layer would not be at its start's scale."""
    g, h, scaled = _stack(lambda g, h, d: g.scale(h, Mono.of(depth=Fraction(-1, 2)), "shrunk"))
    g.loss(g.linear(g.stream_map(h, scaled, "map"), g.dim("out"), "W_out"))
    with pytest.raises(DerivationError, match="keeps its scale"):
        derive_for(g, ADAM)


def test_only_the_map_is_exempt_from_the_non_lazy_desideratum():
    graph = conformance_graph()
    d = derive_for(graph, ADAM)
    assert {op.output.name for op in graph.ops if id(op) in stream_maps(graph)} == {"ln1", "b1", "ln2", "b2"}
    learning = {t.name for t in d._learning()}
    assert {"ln1", "b1", "ln2", "b2"}.isdisjoint(learning)
    assert {"W_a1", "act1", "W_b1", "ln_e", "b_e", "W_out"} <= learning
    assert all(of(op).stream_role is None for op in graph.ops if op.output.name in learning)
    (non_lazy,) = [s for s in d.stated if s.name == "non-lazy tensors"]
    assert "W_a1" in non_lazy.statement and not any(name in non_lazy.statement for name in ("ln1", "ln2"))


def test_the_maps_idempotence_at_init_is_stated():
    from tensor_engine.primitives.stream_map import NEAR_IDENTITY
    assert NEAR_IDENTITY in derive_for(conformance_graph(), ADAM).stated


def test_the_maps_own_changes_summed_over_depth_are_the_streams_change():
    """`Primitive.depth_share`, which lint reads for every stream update."""
    graph = conformance_graph()
    d = derive_for(graph, ADAM)
    maps = [op for op in graph.ops if op.kind == "stream_map"]
    assert [op.output.name for op in maps] == ["map1", "map2"]
    for op in maps:
        share = of(op).depth_share(op, d)
        assert share.init is None
        assert share.change == share.each_change + op.attrs["depth"]        # one block's, summed aligned
        assert share.change.le(d.delta[op.output.name])                     # within the stream's change
    assert not [f for f in lint(graph, ADAM) if f.kind in ("fading", "unchecked")]


def test_a_map_without_parameters_has_no_share_to_lint():
    g, h, mapped = _stack(lambda g, h, d: g.act(h, "relu", name="mapped"))
    g.loss(g.linear(g.stream_map(h, mapped, "map"), g.dim("out"), "W_out"))
    assert not [f for f in lint(g, ADAM) if "'map'" in str(f) and f.kind in ("fading", "unchecked")]


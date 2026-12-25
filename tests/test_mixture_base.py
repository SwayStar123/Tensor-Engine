"""The base value of a mixture whose weights sum to one (`defn.init.base_value`, `Core.InitMoment.mixture`): a depth
read at a zero query (the stack's state over its sources, from below) and a normalised route over members alike given
the scores (their RMS over sqrt k), with the refusals each premise's failure must give."""
import math

import pytest

from tensor_engine import Graph, Mono
from tensor_engine.objectives import CROSS_ENTROPY
from tensor_engine.primitives.base import AT_LEAST, declared_base
from tensor_engine.primitives.depth_read import most_sources, sources_bound

BLOCKS = 3


def _stack(zero_init=True, tied=False, bypass=False, blocks=BLOCKS):
    """embed -> depth stack; a block of two writes, the second reading the first through a read's partial sum (so no
    joint flip negates their sum); the block's sum pushed; a final read. ``tied``: the second write reuses the first's
    map; ``bypass``: it adds the read itself (no fresh map ends it)."""
    g = Graph()
    vocab, d = g.dim("vocab", base_size=16), g.dim("d", width=1, base_size=8)
    stack = g.depth_stack(g.linear(g.input("tokens", vocab), d, "embed"), "stack", depth=Mono.of(depth=1))
    first = g.linear(g.norm(g.depth_read(stack, "read0", zero_init=zero_init), "n0"), d, "W0")
    inner = g.depth_read(stack, "read1", partial=first, zero_init=zero_init)
    second = inner if bypass else g.linear(g.norm(inner, "n1"), d, "W1", shared="W0" if tied else None)
    stack = g.depth_push(stack, g.add(first, second, "block"), "push")
    out = g.depth_read(stack, "read_out", zero_init=zero_init)
    g.loss(g.linear(g.norm(out, "n_out"), vocab, "unembed"), CROSS_ENTROPY)
    g.base_depths["stack"] = blocks
    return g


@pytest.mark.parametrize("blocks", (1, BLOCKS))
def test_a_zero_query_read_is_at_least_the_start_over_its_sources(blocks):
    g = _stack(blocks=blocks)
    start = declared_base(g.tensors["embed"], g)
    stack = declared_base(g.tensors["stack"], g)
    assert (stack.value, stack.side) == (start.value, AT_LEAST)
    for name, sources in (("read0", blocks), ("read1", blocks + 1), ("read_out", blocks + 1)):
        op = g.tensors[name].producer
        assert most_sources(op, g, {}) == sources
        base = declared_base(op.output, g)
        assert (base.side, base.value) == (AT_LEAST, start.value / sources_bound(op, g))


def test_the_source_bound_dominates_the_sources_at_every_whole_build():
    """sources(r) <= bound x r for every whole block count, attained at one block (a nonnegative offset)."""
    g = _stack()
    for name in ("read0", "read1", "read_out"):
        op = g.tensors[name].producer
        bound = sources_bound(op, g)
        ratios = [blocks / BLOCKS for blocks in range(1, 40)]
        counts = [most_sources(op, g, {"depth": r}) for r in ratios]
        assert all(k <= bound * r * (1 + 1e-12) for k, r in zip(counts, ratios))
        assert math.isclose(counts[0], bound * ratios[0])


@pytest.mark.parametrize("fault", ("zero_init", "tied", "bypass"))
def test_a_read_whose_premise_fails_has_no_base_value(fault):
    """A random query's weights depend on the sources; a tied or bypassing write may correlate with the state."""
    g = _stack(**{fault: fault != "zero_init"})
    assert declared_base(g.tensors["read_out"], g) is None


def _route(shared=True, normalize=True, same_draw=False, members=4, top=2):
    """A normalised top-k route over member maps of one shared row (``shared``; else a grouped map of member-private
    rows); ``same_draw``: the scores read the values' own map."""
    g = Graph()
    feats, n, d = g.dim("feats", base_size=32), g.dim("members", base_size=members), g.dim("d", width=1, base_size=8)
    h = g.norm(g.input("x", feats, encoding="dense"), "h", gain=False, eps=0)
    values = g.linear(h, (n, d), "V")
    if not shared:
        values = g.grouped(values, n, d, "G")
    source = g.feature_reduce(values, d, n, "collapse", "mean", (-1,), False) if same_draw else g.linear(h, n, "S")
    scores = g.act(source, "sigmoid", name="scores")
    out = g.route(scores, values, n, g.dim("top", base_size=top), "route", normalize=normalize)
    return g, out, values


def test_a_normalised_route_over_alike_members_is_at_least_their_rms_over_root_k():
    g, out, values = _route()
    v, base = declared_base(values, g), declared_base(out, g)
    assert (base.side, base.value) == (AT_LEAST, v.value / math.sqrt(2))


@pytest.mark.parametrize("fault", ({"shared": False}, {"normalize": False}, {"same_draw": True}))
def test_a_route_whose_premise_fails_has_no_base_value(fault):
    """Member-private rows are not alike given the rest; unnormalised weights do not sum to one; scores reading the
    values' draw are not fixed under its flip."""
    g, out, _ = _route(**fault)
    assert declared_base(out, g) is None

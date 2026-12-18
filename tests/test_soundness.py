"""The concrete soundness oracle (`tensor_engine.soundness`) over every primitive: no declared fact is refuted on the
corpus, every primitive and every probe is exercised, each probe refutes planted wrong declarations, its comparisons
are calibrated against valid identities and small local violations, and the probes it cannot run are listed."""
from __future__ import annotations

import functools
import itertools
from dataclasses import replace
from fractions import Fraction

import pytest
import torch

from tensor_engine import Graph, liveness, parameterize, soundness
from tensor_engine.calculus import ADAM
from tensor_engine.exponents import Mono, ONE
from tensor_engine.index_maps import IndexMap, Map, exactly, pulled
from tensor_engine.primitives import PRIMITIVES, conformance_cases, of
from tensor_engine.primitives.spatial_pool import covers
from tensor_engine.primitives.base import (KEPT, NONPOSITIVE, POSITIVE, RELEASED, Primitive, rescaled,
                                          union_restrictions, visible_keys)
from tensor_engine.torch_model import AxisRatios, GraphModel, Shape
from tensor_engine.validate import _inputs, at_measurement, derive_for
from tests.derivation_grid import BASE_BUILDS, GRAPHS
from tests.first_step_mhc_cases import _gated_mix

# graphs the oracle cannot execute, and why (reported, so no skip is silent)
OMITTED = {"hdit": "its AdaNorm offset reads a buffer `GraphModel` does not execute"}


def _eps_free():
    """Facts no grid or conformance graph declares: a lerp, a scalar offset, an eps-free norm (fixed radius), an L2
    norm (unit norm)."""
    g = Graph()
    d = g.dim("d", width=1)
    a, b = (g.linear(g.input(n, d, encoding="dense"), d, f"W_{n}") for n in "xy")
    radial = g.norm(g.offset(g.lerp(a, b, "mixed", "w_mix", (d,)), "shifted", value=1.0), "radial", eps=0.0)
    g.loss(g.linear(g.norm(radial, "unit", gain=False, kind="l2"), g.dim("out"), "head"))
    return g


def _tiny_floor():
    """A clamped L2 norm whose floor underflows to zero in float32."""
    g = Graph()
    d = g.dim("d", width=1)
    x = g.linear(g.input("x", d, encoding="dense"), d, "W_x")
    g.loss(g.linear(g.norm(x, "floored", gain=False, kind="l2", eps=1e-50, clamp=True), g.dim("out"), "head"))
    return g


def _nonpositive():
    """Entry ceilings (`base.entry_ceiling`) no grid or conformance graph declares: a negated softplus, its product
    with a sigmoid, their sum shifted by -1, and exp of that, in (0, 1]."""
    g = Graph()
    d = g.dim("d", width=1)
    x = g.linear(g.input("x", d, encoding="dense"), d, "W_x")
    negated = g.scale(g.act(x, "softplus", name="soft"), Mono(), "negated", base_factor=-1.0)
    product = g.mul(negated, g.act(x, "sigmoid", name="gate"), "product")
    shifted = g.offset(g.add(negated, product, "summed"), "shifted", value=-1.0)
    g.loss(g.linear(g.act(shifted, "exp", name="decay"), g.dim("out"), "head"))
    return g


def _cumprod():
    """A prefix product of 32 positive decays (fixed extent): underflows to zero in float32."""
    g = Graph()
    d, e = g.dim("d", width=1), g.dim("e")
    h = g.linear(g.input("x", d, encoding="dense"), e, "W")
    g.loss(g.linear(g.scan(g.act(h, "bounded_decay", name="decay"), "product", "prod", -1), g.dim("out"), "head"))
    return g


def _masked_linear():
    """A linear map reading a top-k keymask's scores: finite or -inf, so its outputs may be infinite or NaN."""
    g = Graph()
    d, heads, hd = g.dim("d", width=1), g.dim("heads", width=1), g.dim("head_dim")
    h = g.linear(g.input("x", d, encoding="dense"), (heads, hd), "W")
    selector = g.contract(h, h, over=hd, name="selector")
    masked = g.keymask(g.contract(h, h, over=hd, name="scores"), "masked", "topk", selector=selector, count=2)
    g.loss(g.linear(masked, g.dim("out"), "head"))
    return g


def _tabled_offset():
    """An offset adding a recorded fixed table (one entry per feature, distinct) to a projection."""
    g = Graph()
    d = g.dim("d", width=1)
    shifted = g.offset(g.linear(g.input("x", d, encoding="dense"), d, "W"), "shifted", table="feature_table")
    shifted.producer.attrs["table_value"] = [0.25 * k for k in range(8)]
    g.loss(g.linear(shifted, g.dim("out"), "head"))
    return g


def _one_slot_pool(learned: bool = False):
    """A softmax pooling over blocks of one slot: each weight is 1, so its logits reach nothing (``learned``: logits of
    their own map, and a bias, which then get no rule; else the shared hidden layer's)."""
    g = Graph()
    d, block = g.dim("d", width=1), g.dim("block", base_size=1)
    h = g.linear(g.input("x", d, encoding="dense"), d, "W_in")
    logits = g.linear(h, d, "W_z") if learned else h
    g.loss(g.linear(g.pool(g.linear(h, d, "W_v"), logits, block, "pooled", bias=learned), g.dim("out"), "head"))
    return g


def _one_source_read():
    """A depth read of a stack holding one source (no push, no partial) with a random query: its weight is 1, so the
    query's gradient is exactly zero (`DepthRead.flat_at`)."""
    g = Graph()
    d = g.dim("d", width=1)
    stack = g.depth_stack(g.linear(g.input("x", d, encoding="dense"), d, "W_in"), "stack")
    g.loss(g.linear(g.depth_read(stack, "read", zero_init=False), g.dim("out"), "head"))
    return g


def _joined_window():
    """A 2 x 2 self-contraction joined to 4 x 2 along its queries, a window of 2 keys over it: queries 2 and 3 see no
    key (a window shows query t its key t only where the keys are the queries' own)."""
    g = Graph()
    d, heads, hd = g.dim("d", width=1), g.dim("heads", width=1), g.dim("head_dim")
    h = g.linear(g.input("x", d, encoding="dense"), d, "W")
    scores = g.contract(g.linear(h, (heads, hd), "W_q"), g.linear(h, (heads, hd), "W_k"), over=hd, name="scores")
    joined = g.concat([scores, scores], scores.dims, "joined", along="positions", physical_axis=1)
    g.loss(g.linear(g.sink_softmax(g.keymask(joined, "masked", "window", count=2), "probs"), g.dim("out"), "head"))
    return g


def _sinkhorn_eps():
    """A Sinkhorn projection with a positive eps: its column sums are s / (s + eps), not exactly one."""
    g = Graph()
    d, n = g.dim("d", width=1), g.dim("n")
    x = g.expand(g.linear(g.input("x", d, encoding="dense"), d, "W"), (n, d), "copies", new=(0,))
    mixing = g.sinkhorn(g.linear(g.norm(x, "xh", gain=False), (n, n), "W_res"), n, n, "B", eps=1e-6)
    g.loss(g.linear(g.mix(mixing, x, n, "mixed"), g.dim("out"), "head"))
    return g


def _one_row_members():
    """A batched grouped map of two members with one output row each: an input entry reaches its own member's row."""
    g = Graph()
    d, group = g.dim("d", width=1), g.dim("group")
    h = g.linear(g.linear(g.input("x", d, encoding="dense"), d, "W_in"), (group, d), "W_split")
    g.loss(g.linear(g.grouped(h, group, g.dim("one"), "W_rows"), g.dim("out"), "head"))
    return g


def _feature_halves():
    """cat([p, q]) along the features, read through the first half (p's): q's concat part is read at no feature, q
    itself through its own head."""
    g = Graph()
    d, e, joint, half = (g.dim(name, width=1) for name in ("d", "e", "joint", "half"))
    out = g.dim("out")
    x = g.input("x", d, encoding="dense")
    q = g.linear(x, e, "W_q")
    joined = g.concat([g.linear(x, d, "W_p"), q], (joint,), "joined")
    first = g.slice(joined, (half,), "first", select={0: (Fraction(0), Fraction(1, 2))})
    g.loss(g.add(g.linear(first, out, "head"), g.linear(q, out, "head_q"), "sum"))
    return g


def _broadcast_mean():
    """A one-position mean an add broadcasts against its positions: the identity's broadcast hedge."""
    g = Graph()
    d = g.dim("d", width=1)
    h = g.linear(g.input("x", d, encoding="dense"), d, "W")
    g.loss(g.linear(g.add(g.position_reduce(h, "mean", keepdim=True), h, "sum"), g.dim("out"), "head"))
    return g


def _position_slice():
    """A slice of the positions from the third on, read by a head."""
    g = Graph()
    d = g.dim("d", width=1)
    h = g.linear(g.input("x", d, encoding="dense"), d, "W")
    g.loss(g.linear(g.slice(h, (d,), "tail", position_index=(1, slice(2, None))), g.dim("out"), "head"))
    return g


def _empty_rows():
    """A blocks keymask before a sink softmax: the first block's queries show no key, their weights all zero."""
    g = Graph()
    d, heads, hd, block = g.dim("d", width=1), g.dim("heads", width=1), g.dim("head_dim"), g.dim("block")
    h = g.linear(g.input("x", d, encoding="dense"), d, "W")
    q, kv = g.linear(h, (heads, hd), "W_q"), g.linear(h, (heads, hd), "W_kv")
    masked = g.keymask(g.contract(q, kv, over=hd, name="scores"), "masked", "blocks", block=block)
    out = g.attend(g.sink_softmax(masked, "probs"), kv, "attn")
    g.loss(g.linear(out, g.dim("out"), "head"))
    return g


def _window_over_blocks():
    """A window keymask over a blocks keymask's scores: the first block's queries show no key through either."""
    g = Graph()
    d, heads, hd, block = g.dim("d", width=1), g.dim("heads", width=1), g.dim("head_dim"), g.dim("block")
    h = g.linear(g.input("x", d, encoding="dense"), d, "W")
    scores = g.contract(g.linear(h, (heads, hd), "W_q"), g.linear(h, (heads, hd), "W_k"), over=hd, name="scores")
    masked = g.keymask(g.keymask(scores, "blocks", "blocks", block=block), "masked", "window", count=2)
    g.loss(g.linear(g.sink_softmax(masked, "probs"), g.dim("out"), "head"))
    return g


def _dropped_weights():
    """Dropout on the weights of a two-key window: a dropped weight leaves query 0, which sees one key, no key."""
    g = Graph()
    d, heads, hd = g.dim("d", width=1), g.dim("heads", width=1), g.dim("head_dim")
    h = g.linear(g.input("x", d, encoding="dense"), d, "W")
    v = g.linear(h, (heads, hd), "W_v")
    scores = g.contract(g.linear(h, (heads, hd), "W_q"), g.linear(h, (heads, hd), "W_k"), over=hd, name="scores")
    probs = g.dropout(g.softmax(g.keymask(scores, "masked", "window", count=2), "probs", mask="none"), 0.5, "dropped")
    g.loss(g.linear(g.attend(probs, v, "attn"), g.dim("out"), "head"))
    return g


def _biased_weights():
    """A score table added to causal weights, query 0 reading no row (its masked zeros stay 0), read by a linear: an
    attend refuses the underived restriction."""
    g = Graph()
    d, heads, hd = g.dim("d", width=1), g.dim("heads", width=1), g.dim("head_dim")
    h = g.linear(g.input("x", d, encoding="dense"), d, "W")
    scores = g.contract(g.linear(h, (heads, hd), "W_q"), g.linear(h, (heads, hd), "W_k"), over=hd, name="scores")
    index = [[-1] * 8] + [[min(q - k, 3) if k <= q else -1 for k in range(8)] for q in range(1, 8)]
    tabled = g.score_bias(g.softmax(scores, "probs"), "tabled", g.dim("buckets", base_size=4), index, (heads,))
    g.loss(g.linear(tabled, g.dim("out"), "head"))
    return g


def _subtracted_weights():
    """Two softmaxes over one window subtracted (a differential attention): their first rows cancel to no key."""
    g = Graph()
    d, heads, hd = g.dim("d", width=1), g.dim("heads", width=1), g.dim("head_dim")
    h = g.linear(g.input("x", d, encoding="dense"), d, "W")
    probs = [g.softmax(g.contract(g.linear(h, (heads, hd), f"W_q{i}"), g.linear(h, (heads, hd), f"W_k{i}"), over=hd,
                                  name=f"scores{i}"), f"probs{i}", mask="causal") for i in (1, 2)]
    diff = g.add(probs[0], g.scale(probs[1], base_factor=-1.0, name="negated"), "diff")
    g.loss(g.linear(g.attend(diff, g.linear(h, (heads, hd), "W_v"), "attn"), g.dim("out"), "head"))
    return g


def _queries_joined():
    """A window-masked and a blocks-masked score joined along queries: the blocks part's first queries show no key."""
    g = Graph()
    d, heads, hd, block = g.dim("d", width=1), g.dim("heads", width=1), g.dim("head_dim"), g.dim("block")
    h = g.linear(g.input("x", d, encoding="dense"), d, "W")
    scores = g.contract(g.linear(h, (heads, hd), "W_q"), g.linear(h, (heads, hd), "W_k"), over=hd, name="scores")
    parts = [g.keymask(scores, "window", "window", count=2), g.keymask(scores, "blocks", "blocks", block=block)]
    joined = g.concat(parts, scores.dims, "joined", along="positions", physical_axis=1)
    g.loss(g.linear(g.sink_softmax(joined, "probs"), g.dim("out"), "head"))
    return g


POSITION_TABLE = ((1,) + (0,) * 7, (0, 1, 1) + (0,) * 5, (0,) * 8)       # a sparse row, a denser one, an empty one


def _position_table():
    """A fixed table over the 8 positions: row 0 reads position 0, row 1 positions 1 and 2, row 2 none."""
    g = Graph()
    d = g.dim("d", width=1)
    h = g.linear(g.input("x", d, encoding="dense"), d, "W")
    g.loss(g.linear(g.position_reduce(h, "rows", operation="table", table=POSITION_TABLE), g.dim("out"), "head"))
    return g


def _window_rows():
    """A window keymask (2 keys) of 8 queries over 2 keys (the first two positions): queries 3 on see no key."""
    g = Graph()
    d, heads, hd = g.dim("d", width=1), g.dim("heads", width=1), g.dim("head_dim")
    h = g.linear(g.input("x", d, encoding="dense"), d, "W")
    keys = ("slice", None, 0, 2, None)
    kv = g.linear(g.slice(h, (d,), "first", position_index=(1, slice(0, 2))), (heads, hd), "W_kv")
    scores = g.contract(g.linear(h, (heads, hd), "W_q"), kv, over=hd, name="scores", key_count=keys)
    probs = g.sink_softmax(g.keymask(scores, "masked", "window", count=2), "probs")
    g.loss(g.linear(g.attend(probs, kv, "attn", key_count=keys), g.dim("out"), "head"))
    return g


def _corpus():
    """(name, graph builder, base sizes, base depths, positions) of every graph the oracle executes."""
    for name, make in GRAPHS.items():
        if name in BASE_BUILDS and name not in OMITTED:
            yield name, make, *BASE_BUILDS[name], 8
    for kind, case in conformance_cases().items():
        kwargs = dict(case.kwargs)
        yield f"conformance {kind}", case.graph, kwargs["base"], kwargs.get("base_depth", {}), kwargs.get("seq", 8)
    yield "eps-free norms", _eps_free, {"d": 16, "out": 8}, {}, 8
    yield "tiny floor", _tiny_floor, {"d": 16, "out": 8}, {}, 8
    yield "nonpositive entries", _nonpositive, {"d": 16, "out": 8}, {}, 8
    yield "sinkhorn eps 0", _gated_mix, {"vocab": 16, "d": 16, "n": 4}, {}, 8
    yield "sinkhorn eps 1e-6", _sinkhorn_eps, {"d": 16, "n": 4, "out": 8}, {}, 8
    yield "feature halves", _feature_halves, {"d": 8, "e": 8, "joint": 16, "half": 8, "out": 8}, {}, 8
    yield "broadcast mean", _broadcast_mean, {"d": 8, "out": 8}, {}, 8
    yield "position slice", _position_slice, {"d": 8, "out": 8}, {}, 8
    yield "position table", _position_table, {"d": 8, "out": 8}, {}, 8
    yield "window rows", _window_rows, {"d": 8, "heads": 2, "head_dim": 4, "out": 8}, {}, 8
    yield "empty rows", _empty_rows, {"d": 8, "heads": 2, "head_dim": 4, "block": 2, "out": 8}, {}, 8
    yield "cumulative product", _cumprod, {"d": 8, "e": 32, "out": 8}, {}, 8
    yield "masked linear", _masked_linear, {"d": 8, "heads": 2, "head_dim": 4, "out": 8}, {}, 8
    yield "tabled offset", _tabled_offset, {"d": 8, "out": 8}, {}, 8
    yield "one-slot pool", _one_slot_pool, {"d": 8, "block": 1, "out": 8}, {}, 8
    yield "one-source read", _one_source_read, {"d": 8, "out": 8}, {}, 8
    yield "joined window", _joined_window, {"d": 8, "heads": 2, "head_dim": 4, "out": 8}, {}, 2
    yield "window over blocks", _window_over_blocks, {"d": 8, "heads": 2, "head_dim": 4, "block": 2, "out": 8}, {}, 8
    yield "dropped weights", _dropped_weights, {"d": 8, "heads": 2, "head_dim": 4, "out": 8}, {}, 8
    yield "biased weights", _biased_weights, {"d": 8, "heads": 2, "head_dim": 4, "buckets": 4, "out": 8}, {}, 8
    yield "subtracted weights", _subtracted_weights, {"d": 8, "heads": 2, "head_dim": 4, "out": 8}, {}, 8
    yield "queries joined", _queries_joined, {"d": 8, "heads": 2, "head_dim": 4, "block": 2, "out": 8}, {}, 4
    yield "one-row members", _one_row_members, {"d": 16, "group": 2, "one": 1, "out": 8}, {}, 8
    pool = dict(conformance_cases()["pool"].kwargs)
    yield "pool odd tail", conformance_cases()["pool"].graph, pool["base"], {}, 5     # blocks of 2: the 5th dropped


def _executed(make, base, depth, seq) -> list:
    """The executed sites of the graph ``make`` builds (float64, training mode, batch 2)."""
    d = derive_for(at_measurement(make(), base, depth, batch=2, seq=seq), ADAM)
    torch.manual_seed(0)
    model = GraphModel(d.graph, d, parameterize(d, ADAM), Shape(base, AxisRatios(), depth)).double()
    model.tape = []
    drawn = _inputs(d.graph, model.shape, 2, seq)
    model(None, inputs={k: v.double() if v.is_floating_point() else v for k, v in drawn.items()})
    return soundness.sites(model, model.tape)


def _keyed_mix_graph(single_query=False, key_extent=None, weight_query_extent=None):
    g = Graph(seq=Mono.of(seq=1))
    heads, rest, over = (g.dim(name, base_size=2) for name in ("heads", "rest", "over"))
    w = g.input("weights", heads, encoding="dense")
    if weight_query_extent is not None:
        w.layout = ("batch", weight_query_extent, heads)
    q, k = (g.input(name, (heads, rest, over), encoding="dense") for name in ("q", "k"))
    if single_query:
        q.layout = ("batch", 1, *q.dims)
    if key_extent is not None:
        k.layout = ("batch", key_extent, *k.dims)
    keys = ONE if key_extent is not None else g.counts.seq
    values = g.contract(q, k, over, "values", keys=keys, queries=ONE if single_query else g.counts.seq,
                        key_count=key_extent if key_extent is not None else g.counts.seq if single_query else None)
    g.mix(w, values, heads, "mixed", keys=keys)
    return g


def keyed_mix_site():
    g = _keyed_mix_graph()
    g.loss(g.tensors["mixed"])
    model, xs = liveness.executed(g, seq=4)
    model.tape = []
    model(None, inputs=xs)
    (site,) = [site for site in soundness.sites(model, model.tape) if site.op.kind == "mix"]
    return site


def test_keyed_mix_reads_only_the_selected_pair_and_retained_feature():
    site = keyed_mix_site()
    w, v = (torch.ones_like(x).requires_grad_() for x in site.xs)
    y = site.run((w, v))
    half = y.shape[-1] // 2
    dw, dv = torch.autograd.grad(y[0, 1, 2, :half].sum(), (w, v))
    want_w, want_v = torch.zeros_like(w, dtype=torch.bool), torch.zeros_like(v, dtype=torch.bool)
    want_w[0, 1, :], want_v[0, 1, 2, :, :half] = True, True
    assert torch.equal(dw != 0, want_w)
    assert torch.equal(dv != 0, want_v)

    rest, = site.op.output.dims
    requested = ((rest, ((Fraction(0), Fraction(1, 2)),)),)
    read = replace(exactly(frozenset({1})), features=requested)
    query_hits = (dv != 0).any(dim=(0, 2, 3, 4)).nonzero().flatten().tolist()
    feature_hits = (dv != 0).any(dim=(0, 1, 2, 3)).nonzero().flatten().tolist()
    got = pulled(site.model.graph, site.op, read)[1]
    assert replace(got, features=()) == replace(exactly(frozenset(query_hits)), every=False)
    assert got.features == ((rest, ((Fraction(feature_hits[0], dv.shape[-1]),
                                     Fraction(feature_hits[-1] + 1, dv.shape[-1])),)),)


@pytest.mark.parametrize("single_query,key_extent", [(False, None), (True, None), (True, 1), (True, 2)])
def test_window_restricts_contraction_pairs_through_keyed_mix(single_query, key_extent):
    from tensor_engine.counts import position_counts
    from tensor_engine.primitives.base import PairCounts, contracted_pairs
    from tensor_engine.primitives.keymask import shows_every_row

    g = _keyed_mix_graph(single_query, key_extent)
    values, mixed = (g.tensors[n] for n in ("values", "mixed"))
    keys = g.counts.seq if key_extent is None else ONE
    mixed.layout = ("batch", g.counts.seq, key_extent or g.counts.seq, *mixed.dims)
    seq = 4
    window = g.dim("window_size", base_size=seq, seq=1) if key_extent == 2 else 1
    masked = g.keymask(mixed, "window", "window", count=window)
    g.loss(masked)

    model, xs = liveness.executed(g, seq=seq)
    model.tape = []
    (out,), _ = model(None, inputs={n: torch.ones_like(x).requires_grad_() for n, x in xs.items()})
    scores, = [y for op, _, _, y in model.tape if op is values.producer]
    dv, = torch.autograd.grad(out, scores, torch.ones_like(out))
    assert out.shape[1:3] == (seq, key_extent or seq)
    distance = torch.arange(seq)[:, None] - torch.arange(out.shape[2])
    visible = (0 <= distance) & (distance < (seq if key_extent == 2 else 1))
    assert torch.equal(out.isfinite(), visible[None, :, :, None].expand_as(out))
    if not single_query or key_extent == 1:
        assert shows_every_row(masked.producer) == bool(visible.any(dim=1).all())

    support = visible.any(dim=0, keepdim=True) if single_query else visible
    assert torch.equal(dv != 0, support[None, :, :, None, None].expand_as(dv))
    assert (values.producer.attrs["keys"], values.producer.attrs["queries"]) == (keys if single_query else ONE, ONE)
    assert contracted_pairs(mixed) == PairCounts(keys, g.counts.seq)
    assert position_counts(g)["mixed"].scale == g.counts.seq
    assert (masked.producer.attrs["keys"], masked.producer.attrs["queries"]) == (
        ONE, g.counts.seq if key_extent == 2 else ONE)


def keyed_mix_with_unresolved_queries():
    g = _keyed_mix_graph(single_query=True, key_extent=1, weight_query_extent=("floordiv", Mono.of(seq=1), 2))
    return g, g.tensors["mixed"]


def test_window_over_keyed_mix_with_unresolved_broadcast_queries():
    from tensor_engine.errors import DerivationError
    from tensor_engine.primitives.base import MASKED, PairCounts, contracted_pairs, visible_counts

    g, mixed = keyed_mix_with_unresolved_queries()
    assert contracted_pairs(mixed) == PairCounts(ONE, None)
    window = g.dim("window_size", base_size=4, seq=1)
    with pytest.raises(DerivationError, match="query scale is unresolved"):
        g.keymask(mixed, "masked", "window", count=window)
    with pytest.raises(DerivationError, match="query scale is unresolved"):
        g.softmax(mixed, "probs")

    # The stated query scale lets the window execute without discarding the known fixed key count.
    masked = g.keymask(mixed, "masked", "window", count=window, queries=g.counts.seq)
    joined = g.concat([mixed, masked], mixed.dims, "joined", along="positions", physical_axis=2)
    assert visible_counts(joined, MASKED) == PairCounts(ONE, None)
    with pytest.raises(DerivationError, match="query scale is unresolved"):
        g.softmax(joined, "p", mask="none")
    probs = g.softmax(joined, "p", mask="none", queries=g.counts.seq)
    g.loss(masked)
    g.loss(probs)
    for seq in (4, 8):
        model, xs = liveness.executed(g, seq=seq, sizes={"window_size": seq})
        xs = {n: torch.ones_like(x) for n, x in xs.items()}
        xs["weights"] = xs["weights"][:, :seq // 2, :]
        (out, p), _ = model(None, inputs=xs)
        assert out.shape[1:3] == (seq // 2, 1)
        assert out.isfinite().all()
        assert p.shape[1:3] == (seq // 2, 2)
        torch.testing.assert_close(p.sum(dim=2), torch.ones_like(p[:, :, 0]))
    assert (masked.producer.attrs["keys"], masked.producer.attrs["queries"]) == (ONE, g.counts.seq)
    assert (probs.producer.attrs["keys"], probs.producer.attrs["queries"]) == (ONE, g.counts.seq)
    values = g.tensors["values"]
    assert values.producer.attrs["queries"] == ONE

def test_causal_softmax_counts_only_the_keys_its_queries_can_see():
    g = Graph(seq=Mono.of(seq=1))
    d = g.dim("dot", base_size=2)
    q, k = (g.input(name, d, encoding="dense") for name in ("q", "k"))
    key_extent = ("mul", g.counts.seq, g.counts.seq)
    k.layout = ("batch", key_extent, d)
    scores = g.contract(q, k, d, "scores", keys=g.counts.seq + g.counts.seq, key_count=key_extent)
    probs = g.softmax(scores, "probs", mask="causal")
    g.loss(probs)
    for seq in (3, 5):
        model, xs = liveness.executed(g, seq=seq)
        xs = {n: torch.ones_like(x) for n, x in xs.items()}
        xs["k"] = xs["k"].repeat_interleave(seq, dim=1)
        (out,), _ = model(None, inputs=xs)
        assert out.shape[1:3] == (seq, seq * seq)
        assert (out != 0).sum(dim=2).tolist() == [list(range(1, seq + 1))] * 2
    assert (probs.producer.attrs["keys"], probs.producer.attrs["queries"]) == (g.counts.seq, g.counts.seq)


@pytest.mark.parametrize("queries,keys,extent_from", [
    (1, 2, "layout"), (4, 1, "softmax"), (4, 1, "layout"), (4, 1, "contraction"),
    (4, 1, "mix"), (4, 1, "relu"), (1, 1, "masked"),
])
def test_key_oracle_respects_constant_causal_rows(queries, keys, extent_from):
    g = Graph(seq=Mono.of(seq=1))
    d = g.dim("dot", base_size=2)
    heads = g.dim("heads", base_size=2) if extent_from == "mix" else None
    dims = (heads, d) if heads is not None else (d,)
    q, k = (g.input(name, dims, encoding="dense") for name in ("q", "k"))
    q.layout, k.layout = ("batch", queries, *dims), ("batch", keys, *dims)
    values = g.contract(q, k, d, "values", keys=ONE, queries=ONE,
                        key_count=keys if extent_from in ("contraction", "mix", "relu") else None)
    if extent_from == "layout":
        values.layout = ("batch", queries, keys)
    if heads is not None:
        w = g.input("weights", heads, encoding="dense")
        values = g.mix(w, values, heads, "mixed", keys=ONE)
    elif extent_from == "relu":
        values = g.act(values, "relu", name="positive_scores")
    masked = extent_from == "masked"
    if masked:
        values = g.keymask(values, "window", "window", count=1)
    probs = g.softmax(values, "probs", mask="none" if masked else "causal",
                      key_count=keys if masked or extent_from == "softmax" else None)
    probs.layout = ("batch", queries, keys)
    g.loss(probs)
    model, xs = liveness.executed(g, seq=queries)
    model.tape = []
    model(None, inputs=xs)
    site, = [s for s in soundness.sites(model, model.tape) if s.op is probs.producer]
    inp = torch.ones_like(site.xs[0]).requires_grad_()
    out = site.run((inp,))
    assert out.shape[1:3] == (queries, keys)
    expected = torch.zeros_like(out)
    expected[:, :, 0] = 1
    assert torch.equal(out, expected)
    for query in range(queries):
        grad, = torch.autograd.grad(out[:, query, :].sum(), inp, retain_graph=True)
        assert torch.equal(grad, torch.zeros_like(inp))
    if masked:
        assert pulled(g, site.op, exactly(None))[0].unread
    assert not soundness.check_index_map(site)


def plain_softmax_site(keys, *, window=None):
    g = Graph()
    d = g.dim("dot", base_size=2)
    q, k = (g.input(n, d, encoding="dense") for n in ("q", "k"))
    q.layout = k.layout = ("batch", keys, d)
    scores = g.contract(q, k, d, "scores")
    if window is not None:
        scores = g.keymask(scores, "window", "window", count=window)
    probs = g.softmax(scores, "probs", mask="none")
    g.loss(probs)
    model, xs = liveness.executed(g, seq=keys)
    model.tape = []
    model(None, inputs=xs)
    site, = [s for s in soundness.sites(model, model.tape) if s.op is probs.producer]
    return site


def test_unmasked_singleton_is_detached():
    site = plain_softmax_site(1)
    inp = torch.ones_like(site.xs[0]).requires_grad_()
    out = site.run((inp,))
    assert out.shape[1:3] == (1, 1)
    assert torch.equal(out, torch.ones_like(out))
    grad, = torch.autograd.grad(out.sum(), inp)
    assert torch.equal(grad, torch.zeros_like(inp))
    assert of(site.op).index_map(site.op).inputs[0].detached
    assert pulled(site.model.graph, site.op, exactly(None))[0].unread
    assert soundness.check_index_map(site) == []


@pytest.mark.parametrize("base,power,must", [(2, 1, True), (2, 0, True), (2, -1, False), (1, 1, False)])
def test_softmax_key_read_uses_declared_nonshrinking_base(base, power, must):
    g = Graph()
    d = g.dim("dot", base_size=2)
    extent = g.dim("key_count", base_size=base, seq=power)
    q, k = (g.input(n, d, encoding="dense") for n in ("q", "k"))
    scores = g.contract(q, k, d, "scores", key_count=extent)
    op = g.softmax(scores, "probs").producer
    declaration = of(op).index_map(op).inputs[0]
    assert not declaration.detached
    assert not declaration.unsure
    assert (declaration.key_support is None) is must


def test_joining_singleton_keys_does_not_declare_constant_rows():
    g = _keyed_mix_graph(key_extent=1)
    scores = g.tensors["mixed"]
    joined = g.concat([scores, scores], scores.dims, "joined", along="positions", physical_axis=2)
    op = g.softmax(joined, "probs").producer
    declaration = of(op).index_map(op).inputs[0]
    assert declaration.key_support is not None and not declaration.detached


def test_key_support_premise_reaches_epsilon_rules():
    from tensor_engine.model_zoo.models import transformer
    from tensor_engine.primitives.softmax import TWO_VISIBLE_KEYS

    d = derive_for(transformer(n_layers=1), ADAM)
    rules = parameterize(d, ADAM)
    charged = [rule for rule in rules.values() if TWO_VISIBLE_KEYS in rule.assumes]
    assert 0 < len(charged) < len(rules)
    assert TWO_VISIBLE_KEYS in d.stated


@functools.cache
def sites() -> dict[str, list]:
    """Graph name -> its executed sites."""
    return {name: _executed(make, base, depth, seq) for name, make, base, depth, seq in _corpus()}


def _all_sites():
    return [site for group in sites().values() for site in group]


# graphs whose sites read non-finite entries, where only the derived `constants` claim anything about the output
CONSTANTS_ONLY = {"masked linear": ("constants",)}


@functools.cache
def results() -> list:
    """(site, fact -> refutations or `Skipped`) for every site: the one corpus pass the tests read."""
    return [(site, soundness.check(site, CONSTANTS_ONLY.get(name))) for name, group in sites().items()
            for site in group]


def _skipped(found) -> bool:
    return isinstance(found, soundness.Skipped)


# declared facts the oracle refutes, by (corpus graph, kind, fact), with their refutations: each a finding
# (docs/findings.md) or a todo, none silent
REFUTED = {
    # an eps of 1e-50 moves no float64 output
    ("tiny floor", "norm", "eps_moment"): {
        "eps_moment: norm 'floored': its output stays as its eps 1e-50 moves, declared"},
    # eps added to its Theta(1/n) entries and sums, undeclared
    ("sinkhorn eps 1e-6", "sinkhorn", "eps_moment"): {
        "eps_moment: sinkhorn 'B': its output moves as its eps 1e-06 moves, undeclared"}}


def test_no_declared_fact_is_refuted_on_execution_beyond_the_listed_findings():
    graph = {id(site): name for name, group in sites().items() for site in group}
    refuted: dict[tuple, set[str]] = {}
    for site, found in results():
        for fact, facts in found.items():
            if not _skipped(facts) and facts:
                refuted.setdefault((graph[id(site)], site.op.kind, fact), set()).update(facts)
    assert refuted == REFUTED, "\n".join(sorted(set().union(*refuted.values()) ^ set().union(*REFUTED.values())))


def test_a_window_cover_claim_holds_on_executed_average_pools():
    """`spatial_pool.covers` (an every-read reaching every input position), at a fixed extent and at any, against the
    positions an executed 1-D average pool's backward reaches, over kernels, strides, paddings, dilations (a single
    tap's) and ceil mode; each path (a fixed extent, any extent, ceil mode) claims cover somewhere."""
    claimed = set()
    for k, s, p, d, ceil in itertools.product(range(1, 5), range(1, 6), range(3), range(1, 3), (False, True)):
        if 2 * p > k:
            continue
        config = {"kind": "avg", "kernel_size": k, "stride": s, "padding": p, "dilation": d, "ceil_mode": ceil}
        for n in range(k, 24):
            fixed, any_extent = covers(config, (n, n)), covers(config, (("input", "x", 2),) * 2)
            if not (fixed or any_extent):
                continue
            x = torch.ones(1, 1, n, requires_grad=True)
            torch.nn.functional.avg_pool1d(x, k, s, p, ceil).sum().backward()     # covers claims no dilated taps
            assert bool((x.grad != 0).all()), (config, n)
            claimed |= {path for path, on in (("fixed", fixed), ("any", any_extent), ("ceil", ceil)) if on}
    assert claimed == {"fixed", "any", "ceil"}


def test_a_max_pool_declares_no_cover():
    """A max pool's backward reaches each window's argmax only (one channel, a 4x4 input: 4 of 16 positions), so its
    window claims no cover (an every-read through a covering window is every position, `index_maps.Map`)."""
    x = torch.randn(1, 1, 4, 4, generator=torch.Generator().manual_seed(0), requires_grad=True)
    torch.nn.functional.max_pool2d(x, 2).sum().backward()
    assert int((x.grad != 0).sum()) == 4
    pools = [op for op in PRIMITIVES["spatial_pool"].conformance_case().graph().ops if op.kind == "spatial_pool"]
    assert {op.attrs["spatial_pool"]["kind"]: of(op).index_map(op).inputs[0].positions for op in pools} == {
        "avg": ("window", True), "max": ("window", False)}


def test_a_unit_norm_declared_under_its_eps_premise_passes_the_oracle():
    """The L2 norm "unit" (default eps) declares its unit extents with the premise its eps rests on: the oracle reads
    the declaration's extents and the executed norms are unit within the eps tolerance."""
    (site,) = [s for s in _all_sites() if s.op.output.name == "unit"]
    extents, premises = PRIMITIVES["norm"].unit_l2_over(site.op)
    assert extents == site.op.output.dims[-1:] and premises
    assert soundness.check_unit_l2_over(site) == []


def test_every_primitive_and_every_probe_is_exercised():
    assert {site.op.kind for site, _ in results()} == set(PRIMITIVES)
    probed = {fact for _, found in results() for fact, facts in found.items() if not _skipped(facts)}
    assert probed == set(soundness.CHECKS), f"never probed: {sorted(set(soundness.CHECKS) - probed)}"


# declared facts the oracle cannot probe at some corpus site, by (kind, fact): reported, so none is skipped silently
SKIPPED = {
    ("bias", "local_along"): "n names several axes",
    ("spatial_transform", "extents"): "a feature axis precedes a position axis",
    ("reshape", "extents"): "a feature axis precedes a position axis",
    ("linear", "constant_param"): "not the use the parameter is initialised at, or a mapped parameter",
    ("grouped", "applies_matrix"): "one output row per member: reach cannot tell a matrix from a per-entry map",
    ("stream_map", "index_map"): "an input read through other ops of the graph (`Map.through`), not this op's run",
}


# tensors whose extent `check_extents` cannot compare, by (kind, output or input, why): reported, so none is silent
UNCHECKED_EXTENTS = {
    *((kind, "output", "not derived") for kind in ("reshape", "spatial_pool", "spatial_transform")),
    ("linear", "output", "not derived"),            # a convolution's (channel-first) positions
    *((kind, "input", "not derived") for kind in ("linear", "position_reduce", "reshape", "spatial_pool",
                                                    "spatial_transform", "unfold")),
}


def test_the_extents_not_compared_with_execution_are_the_listed_ones():
    unchecked = set()
    for site, _ in results():
        out = site.run()
        for t, x in [(site.op.output, out)] + [(site.op.inputs[i], site.xs[i]) for i in site.free]:
            if (why := soundness.unchecked_extent(site, t, x)) is not None:
                unchecked.add((site.op.kind, "output" if t is site.op.output else "input", why))
    assert unchecked == UNCHECKED_EXTENTS


def test_a_channels_first_extent_is_compared_at_its_recorded_axis(monkeypatch):
    """`check_extents` reads a split-taps unfold's (batch, width, taps, conv grid) output at its grid axis: a recorded
    grid that drops a spatial axis (3 positions, 9 executed) is refuted; the derived one passes."""
    from tensor_engine.primitives.unfold import Unfold, conformance_graph
    case = dict(conformance_cases()["unfold"].kwargs)
    own = Unfold.output_layout

    def unfolds():
        return [s for s in _executed(conformance_graph, case["base"], {}, case["seq"]) if s.op.kind == "unfold"]
    [clean] = unfolds()
    assert soundness.unchecked_extent(clean, clean.op.output, clean.run()) is None
    assert soundness.check_extents(clean) == []
    monkeypatch.setattr(Unfold, "output_layout", lambda self, op: (*own(self, op)[:-1], own(self, op)[-1][1]))
    [planted] = unfolds()
    found = soundness.check_extents(planted)
    assert found and "position axis is 9, derived" in found[0], found


def test_the_skipped_probes_are_the_listed_ones():
    skipped = {}
    for site, found in results():
        for fact, facts in found.items():
            if _skipped(facts):
                skipped.setdefault((site.op.kind, fact), facts.why)
    assert skipped == SKIPPED


def _plant(value):
    return lambda self, op, *args, **kwargs: value(op) if callable(value) else value


def _table_plant(support):
    """A position table read by ``support`` (a row -> the positions it claims), other reductions their own map."""
    own = type(PRIMITIVES["position_reduce"]).index_map
    return lambda self, op: IndexMap((Map(("table", tuple(map(support, op.attrs["table"]))), "reduce"),), None) if (
        op.attrs["operation"] == "table") else own(self, op)


def _zero_times_inf_table(self, op, step):
    """A table's constants that miss an infinite input reaching an empty row (0 * inf)."""
    from tensor_engine.primitives.dependence import FINITE, Known, zero_unless
    from tensor_engine.primitives.position_reduce import _tabled
    if op.attrs["operation"] != "table":
        return None
    return Known(zero_unless(_tabled(op, step.constants[0] != 0) > 0, step.out_shape),
                 torch.full(step.out_shape, FINITE))


def _low_read_finite(self, op, step):
    """A linear map's constants reading a finite-or-minus-infinity input as finite."""
    from tensor_engine.primitives.dependence import FINITE, LOW
    kinds = tuple(None if k is None else k.masked_fill(k == LOW, FINITE) for k in step.kinds)
    return _LINEAR_CONSTANTS(self, op, replace(step, kinds=kinds))


_LINEAR_CONSTANTS = type(PRIMITIVES["linear"]).constants
_SCAN_MAP = type(PRIMITIVES["scan"]).index_map     # the declared one, for a plant changing feature scans alone

# (fact, kind, Primitive attribute, planted value: a constant or a function of the op): each a wrong declaration
PLANTED = [
    ("elementwise", "softmax", "elementwise", _plant(True)),
    ("extents", "attend", "index_map", _plant(lambda op: IndexMap((Map(), Map())))),            # position-wise
    ("extents", "pool", "index_map", _plant(lambda op: IndexMap((Map(), Map()), None))),         # a changed count
    # part maps, not gathers: a gather of the identity is a bijection, so that plant was arguably true
    ("extents", "contract", "index_map", _plant(lambda op: IndexMap((Map(("part", 0)), Map(("part", 1))), None))),
    ("extents", "pool", "index_map", _plant(lambda op: IndexMap((Map(("block", op.output.dims[-1])),) * 2, None))),
    ("extents", "reshape", "index_map", _plant(lambda op: IndexMap((Map(("slice", slice(3, None))),), None))),
    ("extents", "position_reduce", "index_map", _plant(lambda op: IndexMap((Map(),), None))),    # a dropped axis
    ("extents", "concat", "index_map", _plant(lambda op: IndexMap((Map("all"),) + (Map(),) * (len(op.inputs) - 1),
                                                                  None))),                     # unequal lengths
    ("local_along", "norm", "local_along", _plant(True)),
    ("local_along", "attend", "local_along", _plant(True)),                                   # a key feeds every query
    ("copy_axes", "linear", "copy_axes", _plant((0,))),
    ("copy_flow", "softmax", "copy_flow", _plant(lambda op: frozenset(range(len(op.output.dims))))),
    ("linear_inputs", "act", "linear_inputs", _plant((0,))),
    ("applies_matrix", "gain", "applies_matrix", _plant(True)),
    ("applies_matrix", "linear", "applies_matrix", _plant(False)),
    ("bilinear_score", "residual", "bilinear_score", True),
    ("odd_slots", "act", "odd_slots", _plant((0,))),
    ("affine", "norm", "affine", _plant(True)),
    ("rescaling", "act", "rescaling", _plant(lambda op: rescaled(op, {0: 2}))),
    ("multiplicative_inputs", "add", "multiplicative_inputs", _plant(((0, 1),))),
    ("multiplicative_inputs", "pool", "multiplicative_inputs", Primitive.multiplicative_inputs),     # the default
    ("parameter_multiplied_inputs", "bias", "parameter_multiplied_inputs", _plant((0,))),
    ("exchangeable_inputs", "attend", "exchangeable_inputs", _plant((0, 1))),
    ("scalar_function", "norm", "scalar_function", _plant(())),
    ("dead_entries", "act", "dead_entries", _plant(False)),  # The default now detects the off piece.
    ("projects_backward", "norm", "projects_backward", _plant(False)),      # the norm's y <y, g> / n
    ("projects_backward", "residual", "projects_backward", Primitive.projects_backward),     # the default's claim
    ("kinked", "act", "scalar_function", _plant(())),                                      # relu's kink undeclared
    ("kinked", "add", "scalar_function", _plant((0.0,))),                                  # a kink a sum lacks
    ("noncancelling", "linear", "noncancelling", _plant(True)),
    ("entry_floor", "linear", "entry_floor", _plant(POSITIVE)),
    ("entry_ceiling", "linear", "entry_ceiling", _plant(NONPOSITIVE)),
    ("unit_l2_over", "act", "unit_l2_over", _plant(lambda op: (op.output.dims, ()))),
    ("fact_producers", "delta_rule", "fact_producers", _plant(())),                    # the decay's gap read
    ("fixed_sums", "act", "fixed_sums", _plant(frozenset({0}))),
    ("order_preserving", "linear", "order_preserving", _plant(True)),
    ("order_preserving", "act", "order_preserving", _plant(True)),                             # relu's ties at 0
    ("value_preserving_inputs", "linear", "value_preserving_inputs", _plant((0,))),
    ("forward_zero", "act", "forward_zero", _plant(True)),
    ("backward_zero", "linear", "backward_zero",
     _plant(lambda op: ([True] * len(op.inputs), None if op.param is None else True))),
    ("flat_at", "act", "flat_at", _plant(lambda op: ([False] * len(op.inputs), False))),  # relu at -1 is flat
    ("flat_at", "linear", "flat_at", _plant(lambda op: ([True] * len(op.inputs), False))),
    ("flat_at", "depth_read", "flat_at", _plant(lambda op: ([False] * len(op.inputs), True))),  # many sources' query
    ("normalises", "softmax", "normalises", None),                                           # the default's claim
    ("normalises", "sink_softmax", "normalises", None),                                      # a hidden sink's mass
    ("contracts_pairs", "contract", "contracts_pairs", False),
    ("copy_axes", "expand", "copy_axes", _plant(())),     # omit the broadcast: the default now derives it
    ("unit_l2_over", "norm", "unit_l2_over", Primitive.unit_l2_over),                        # the default's claim
    ("noise_channel", "dropout", "noise_channel", Primitive.noise_channel),                  # the default's claim
    ("eps_moment", "norm", "eps_moment", _plant(None)),                                      # a fixed eps undeclared
    ("added_table", "offset", "added_table", Primitive.added_table),                          # a real fixed table
    ("constant_param", "linear", "constant_param", True),
    ("constant_param", "gain", "constant_param", False),                                      # the default's claim
    ("index_map", "stop_gradient", "index_map", _plant(lambda op: IndexMap((Map(),)))),       # its gradient reads none
    ("index_map", "softmax", "index_map", _plant(lambda op: IndexMap((Map(),) * len(op.inputs)))),  # a key mixes
    ("index_map", "zero", "index_map", _plant(lambda op: IndexMap((Map(),)))),                # its output reads none
    ("index_map", "concat", "index_map", _plant(lambda op: IndexMap(tuple(
        Map(features=(("place", op.output.dims[0], x.dims[0], Fraction(1, 2) - Fraction(i, 2), 1 - Fraction(i, 2)),),
            passes=True) for i, x in enumerate(op.inputs))))),                                 # parts swapped
    ("index_map", "reshape", "index_map", _plant(lambda op: IndexMap((Map(features=(
        ("take", op.output.dims[0], op.inputs[0].dims[0], Fraction(1, 2), Fraction(1)),)),)))),
    ("index_map", "shortconv", "index_map", _plant(lambda op: IndexMap((Map(),), None))),     # a causal window
    ("index_map", "unfold", "index_map", _plant(lambda op: IndexMap((Map(("pick", 0), "top"),), None))),  # a grid's
                                                                                          # windows read at its first
    ("index_map", "delta_rule", "index_map", _plant(lambda op: IndexMap((Map("prefix"),) * len(op.inputs), None))),
    ("index_map", "keymask", "index_map", _plant(lambda op: IndexMap((Map(),) + (Map(detached=True),) * (
        len(op.inputs) - 1), None))),       # a blocks or top-k row read certain: it may show no key
    ("index_map", "keymask", "index_map", _plant(lambda op: IndexMap((Map(unsure=op.attrs["mode"] != "window"),) + (
        Map(detached=True),) * (len(op.inputs) - 1), None))),     # a window row past the keys read certain
    ("index_map", "attend", "index_map", _plant(lambda op: IndexMap((Map(keys="all"), Map(("window", False))),
                                                                  None))),      # an empty row's values read certain
    ("index_map", "position_reduce", "index_map", _table_plant(
        lambda row: frozenset(range(len(row))) if any(row) else frozenset())),   # a sparse row read whole
    ("index_map", "position_reduce", "index_map", _table_plant(
        lambda row: frozenset(j for j, e in enumerate(row) if e) or frozenset(range(len(row))))),   # an empty row
    ("constants", "position_reduce", "constants", _zero_times_inf_table),
    ("constants", "linear", "constants", _low_read_finite),
    ("index_map", "attend", "index_map", _plant(lambda op: IndexMap((Map(keys="all"), Map("all")), None))),  # a causal
    ("index_map", "keymask", "index_map", _plant(lambda op: IndexMap((Map(),) * len(op.inputs), None))),  # empty rows
    ("index_map", "pool", "index_map", _plant(lambda op: IndexMap((Map(("pick", 0)),) * 2, None))),   # its blocks
    ("index_map", "sink_softmax", "index_map", _plant(lambda op: IndexMap((Map(keys="all"),), None))),  # causal keys
    ("index_map", "rope", "index_map", _plant(lambda op: IndexMap((Map(passes=True),), None))),   # no pair partner
    ("index_map", "scan", "index_map", _plant(lambda op: IndexMap((Map(passes=True),), 1) if op.attrs["over"] is not None
                                              else _SCAN_MAP(PRIMITIVES["scan"], op))),     # a feature scan's prefix
    ("index_map", "softmax", "index_map", _plant(lambda op: IndexMap((Map(keys="all", lag=int(
        op.attrs.get("mask") == "causal")),), None))),                                    # a causal row's later keys
    ("index_map", "position_reduce", "index_map", _plant(lambda op: IndexMap((Map(("pick", 0), "reduce"),), None))),
    # a vanishing divisor (a zero pattern's: zero input, zero scores) taken as nonzero, read by every zero, constant
    # and change rule of a dividing op
    *((fact, kind, "divisor_nonzero", _plant(True)) for kind in ("norm", "route")
      for fact in ("forward_zero", "backward_zero", "changes")),
    ("hidden_after", "act", "hidden_after", _plant(KEPT)),                                   # act(-inf) is finite
    ("hidden_after", "add", "hidden_after", _plant(KEPT)),                                   # 0 + y is not 0
    ("hidden_after", "dropout", "hidden_after", _plant(RELEASED)),                           # dropped zeros stay 0
    ("hidden_after", "score_bias", "hidden_after", _plant(RELEASED)),                       # 0 stays 0 at a -1 pair
    ("visible_keys", "dropout", "hidden_after", _plant(KEPT)),                    # a dropped one-key row shows none
    ("visible_keys", "add", "visible_keys", lambda self, op: union_restrictions(      # p1 - p2 cancels row 0
        [visible_keys(t) for t in op.inputs], "zero", True) if all(visible_keys(t) is not None and
        visible_keys(t).hidden == "zero" for t in op.inputs) else Primitive.visible_keys(self, op)),
    ("visible_keys", "keymask", "visible_keys", _plant(lambda op: replace(  # a blocks row shows no key
        type(PRIMITIVES["keymask"]).pair_restriction(PRIMITIVES["keymask"], op), empty=False))),
]


@pytest.mark.parametrize("fact, kind, attribute, value", PLANTED,
                         ids=[f"{p[0]}-{p[1]}-{i}" for i, p in enumerate(PLANTED)])
def test_a_planted_wrong_declaration_is_refuted(monkeypatch, fact, kind, attribute, value):
    of_kind = [site for site in _all_sites() if site.op.kind == kind]     # executed (derived) before the plant
    monkeypatch.setattr(type(PRIMITIVES[kind]), attribute, value)
    assert of_kind
    assert any(isinstance(found := soundness.check(site, (fact,)).get(fact), list) and found for site in of_kind), (
        f"{fact} on {kind} not refuted")


def _unfinite_mul(real):
    """The exact zero of a product without its other factor's finiteness (0 * -inf is NaN)."""
    def exact(fn, a, b, va, vb):
        return (a.zero | b.zero, 0.) if fn == "mul" else real(fn, a, b, va, vb)
    return exact


def _unfinite_sub(real):
    """A difference classed finite whatever its arguments (-inf - -inf is NaN)."""
    def unknown(fn, a, b, attr):
        return (a.fin, ~a.fin, ~a.fin) if fn == "sub" else real(fn, a, b, attr)
    return unknown


def _positive_product(real):
    """A product of finite arguments read positive (an entry's kind is checked where it is not certified)."""
    def unknown(fn, a, b, attr):
        fin, pos, nonneg = real(fn, a, b, attr)
        return (fin, a.fin & b.fin, a.fin & b.fin) if fn == "mul" else (fin, pos, nonneg)
    return unknown


def _any_factor_row(real):
    """A positive row entry kept through a product with a factor that may be zero (a relu router's scores)."""
    return lambda row, factor: row if row is not None and not row.zero else real(row, factor)


def _unexact_product(real):
    """A product of unknown positives read positive (a prefix product of 32 decays underflows in float32)."""
    from tensor_engine.defn.constants import BITS
    from tensor_engine.primitives.dependence import NONNEG, POSITIVE

    def summarise(v, m, how, *rest):
        value, k = real(v, m, how, *rest)
        if how != "prod":
            return value, k
        return value, torch.where(k & (1 << BITS) - 1 == NONNEG, k >> BITS << BITS | POSITIVE, k)
    return summarise


def _unrounded_floor(real):
    """A clamp's floor read as positive whatever the executed dtype rounds it to (float32 rounds 1e-50 to zero)."""
    return lambda fn, a, b, attr: real(fn, a, b, None if attr is None else torch.ones_like(attr))


# the derived `constants` (`defn.constants`): each fault, the kind it is seen on, the function it breaks and the
# refutation it draws
DERIVED_FAULTS = [("_exact", _unfinite_mul, "mul", "a certified entry is not executed"),
                  ("_unknown", _unfinite_sub, "delta_rule", "a certified entry is not executed"),
                  ("_unknown", _unrounded_floor, "norm", "a certified entry is not executed"),
                  ("_unknown", _positive_product, "mul", "an entry is not of its kind"),
                  ("_summarise", _unexact_product, "scan", "an entry is not of its kind"),
                  ("_product_row", _any_factor_row, "route", "a certified entry is not executed")]


@pytest.mark.parametrize("name, fault, kind, refutation", DERIVED_FAULTS,
                         ids=[f"{n}-{k}" for n, _, k, _ in DERIVED_FAULTS])
def test_a_planted_fault_in_the_derived_constants_is_refuted(monkeypatch, name, fault, kind, refutation):
    from tensor_engine.defn import constants
    of_kind = [site for site in _all_sites() if site.op.kind == kind]
    monkeypatch.setattr(constants, name, fault(getattr(constants, name)))
    assert of_kind
    found = [r for site in of_kind for r in soundness.check(site, ("constants",)).get("constants") or ()]
    assert any(refutation in r for r in found), f"{name} on {kind}"


def _inheriting(classes) -> list[str]:
    """Primitive classes subclassing another primitive's class: each would inherit facts written for another op."""
    return sorted(f"{c.__name__}({b.__name__})" for c in classes for b in classes if c is not b and issubclass(c, b))


def test_no_primitive_inherits_another_primitives_facts():
    classes = [type(p) for p in PRIMITIVES.values()]
    assert not _inheriting(classes)
    planted = type("Planted", (type(PRIMITIVES["reshape"]),), {})
    assert _inheriting(classes + [planted]) == ["Planted(Reshape)"]


def test_variant_prefixes_match_the_executed_terms():
    """Forward role prefixes must match each op's derived variant, not the class defining the hook."""
    from tensor_engine.claims.attainment import role_prefix
    from tensor_engine.claims.positivity import ATTAINS
    prefixes = {(kind, role.partition(": ")[0] + ": ") for kind, direction, *_, role in ATTAINS
                if direction == "forward" and ": " in role}
    kinds = {kind for kind, _ in prefixes}
    for site in _all_sites():
        if site.op.kind in kinds:
            assert (site.op.kind, role_prefix(site.op)) in prefixes


def test_a_value_read_claimed_at_a_key_no_row_shows_is_refuted(monkeypatch):
    """The every-position lower bound alone: attend's values claimed read at every key, refuted where the executed
    backward misses a key every row hides (the keymask conformance graph's last), not by any single-position check."""
    planted = _plant(lambda op: IndexMap((Map(keys="all"), Map("all")), None))
    monkeypatch.setattr(type(PRIMITIVES["attend"]), "index_map", planted)
    found = [r for site in sites()["conformance keymask"] if site.op.kind == "attend"
             for r in soundness.check_index_map(site) or ()]
    assert found and all("output position every misses input 1" in r for r in found), found


def test_a_window_row_past_the_keys_proves_no_value_read(monkeypatch):
    """Executed: queries past a window's keys show none, their values reached by none; a key restriction calling every
    window row nonempty lets attend's values be read certain there, which the probe refutes."""
    from tensor_engine.primitives.base import KeyRestriction, PairCounts
    (attend,) = [site for site in sites()["window rows"] if site.op.kind == "attend"]
    assert soundness.check(attend, ("index_map",))["index_map"] == []
    monkeypatch.setattr(type(PRIMITIVES["keymask"]), "pair_restriction", lambda self, op: KeyRestriction(
        PairCounts(op.attrs["keys"], op.attrs["queries"]), "-inf", empty=op.attrs["mode"] != "window"))
    assert soundness.check(attend, ("index_map",))["index_map"]


def test_a_pool_read_claimed_at_its_dropped_tail_is_refuted(monkeypatch):
    """Five positions in blocks of two: the executed pool drops the fifth. A claim that every position is read (the
    old `Map("all")` default) is refuted there by the every-position bound; the declared map is not."""
    pools = [site for site in sites()["pool odd tail"] if site.op.kind == "pool"]
    assert pools and not any(soundness.check_index_map(site) for site in pools)
    monkeypatch.setattr(type(PRIMITIVES["pool"]), "index_map", _plant(lambda op: IndexMap((Map("all"),) * len(op.inputs), None)))
    found = [r for site in pools for r in soundness.check_index_map(site) or ()]
    assert found and all("output position every misses input" in r and "[4]" in r for r in found), found
def test_the_added_table_control_is_a_real_table_its_own_declaration_passes(monkeypatch):
    """The tabled offset's own declaration names its table and is not refuted; the base default (no table) is."""
    (site,) = [site for site in sites()["tabled offset"] if site.op.kind == "offset"]
    assert not soundness.check(site, ("added_table",)).get("added_table")
    monkeypatch.setattr(type(PRIMITIVES["offset"]), "added_table", Primitive.added_table)
    found = soundness.check(site, ("added_table",))["added_table"]
    assert isinstance(found, list) and found


def test_input_independent_sums_must_agree_across_slices(monkeypatch):
    """A fixed mask can give unequal column totals even when no input perturbation changes them."""
    graph = Graph()
    n = graph.dim("n", base_size=2)
    op = graph.sinkhorn(graph.input("x", (n, n), encoding="dense"), n, n, "weights", eps=0).producer
    weights = torch.full((1, 1, 2, 2), 0.5, dtype=torch.float64)
    site = soundness.Site(None, op, 0, (torch.zeros_like(weights),), None)
    monkeypatch.setattr(site, "run", lambda xs: weights)
    assert soundness.check_fixed_sums(site) == []
    weights[..., 0, 0] = 0
    assert soundness.check_fixed_sums(site)


def test_controls_cover_every_probe():
    assert {fact for fact, *_ in PLANTED} == set(soundness.CHECKS)


def test_every_probed_default_has_a_control_where_the_default_is_wrong():
    """A `Primitive` hook whose constant default is admitted as `Probed:` (`tools.code_check`, rule constant-hook) names
    a probe, and a control has a kind rely on that default where it is false (the probe must refute it)."""
    import ast
    import inspect
    from pathlib import Path

    from tools import code_check
    probed = {name: m[2] for name, fn in vars(Primitive).items() if callable(fn)
              and (m := code_check.JUSTIFIED.search(inspect.getdoc(fn) or "")) and m[2]}
    path = Path(inspect.getsourcefile(Primitive))
    source = code_check.Source(path.name, path.read_text(encoding="utf-8"))
    cls = next(n for n in source.tree.body if isinstance(n, ast.ClassDef) and n.name == "Primitive")
    probed |= {(n.target if isinstance(n, ast.AnnAssign) else n.targets[0]).id: m[2] for n in cls.body
               if isinstance(n, (ast.Assign, ast.AnnAssign)) and (m := code_check.JUSTIFIED.search(" ".join(
                   source.comments.get(k, "").lstrip("# ") for k in range(n.lineno, n.end_lineno + 1)))) and m[2]}
    assert probed
    for hook, fact in probed.items():
        base = getattr(Primitive, hook)
        assert fact in soundness.CHECKS, hook
        assert any(f == fact and (value is base if attribute == hook else getattr(type(PRIMITIVES[kind]), hook) is base)
                   for f, kind, attribute, value in PLANTED), f"no control plants {hook}'s default where it is wrong"


def test_a_violation_only_after_the_first_layer_is_refuted(monkeypatch):
    """Every recorded execution is checked: a linear map bent only at a later layer's weight is refuted there, and at
    no first-layer site."""
    cls = type(PRIMITIVES["linear"])
    first = {site.op: site.w for site in _all_sites() if site.layer == 0 and site.w is not None}
    later = next(site for site in _all_sites() if site.op.kind == "linear" and site.layer > 0
                 and site.xs[0].is_floating_point() and not torch.equal(site.w, first[site.op]))
    op = later.op
    run = cls.run

    def bent(self, at, xs, w, ctx):
        out = run(self, at, xs, w, ctx)
        return out + 1e-3 * xs[0].sum() ** 2 if at is op and torch.equal(w, later.w) else out
    monkeypatch.setattr(cls, "run", bent)
    refuted = [site.layer for site in _all_sites() if site.op is op
               and soundness.check(site, ("linear_inputs",))["linear_inputs"]]
    assert later.layer in refuted and 0 not in refuted


def test_matrix_reach_is_counted_within_one_member(monkeypatch):
    """A broadcast grouped map made diagonal per member (each input entry reaches one row of every member) applies no
    matrix: summed across the members its reach would read as one."""
    broadcast = [site for site in _all_sites() if site.op.kind == "grouped" and not site.op.attrs["batched"]
                 and "kernel" not in site.op.attrs]

    def diagonal(self, op, xs, w, ctx):
        n = min(w.shape[1], w.shape[2])
        return torch.nn.functional.pad(w.diagonal(dim1=1, dim2=2) * xs[0][..., None, :n], (0, w.shape[1] - n))
    monkeypatch.setattr(type(PRIMITIVES["grouped"]), "run", diagonal)
    assert broadcast and all(soundness.check(site, ("applies_matrix",))["applies_matrix"] for site in broadcast)


# ----- the divisor guard's coverage ------------------------------------------------------------------------------------
_DIVIDING = {"softmax", "log_softmax", "layer_norm", "rms_norm", "normalize", "div", "true_divide", "divide",
             "reciprocal", "rsqrt", "sinkhorn", "mean", "batch_norm", "group_norm", "instance_norm"}

# dividing ops whose divisor cannot vanish, and why: their zero, constant and change rules need no guard
NONVANISHING = {
    "depth_read": "a softmax over unmasked depth logits (max-subtracted: a sum of at least 1) and sqrt(ms + eps)",
    "position_reduce": "a mean's position count",
    "rope": "constant frequencies",
    "residual": "the normalised variant divides by sqrt(ms + eps); the plain one does not divide",
    "sink_softmax": "its finite sink logit (a trained parameter) is in every row's sum",
    "spatial_pool": "an average's window count",
}


def _divides(fn, seen, owner=None) -> bool:
    """Whether ``fn`` (a method of ``owner``) divides or normalises: a division or a negative power, a dividing torch
    function (called or referenced), a registry dispatch (`resolve`: the function is not readable), or an engine function
    it calls (module level, imported inside it, or a method of ``owner``) that does."""
    import ast
    import importlib
    import inspect
    import sys
    import textwrap
    if fn in seen:
        return False
    seen.add(fn)
    try:
        tree = ast.parse(textwrap.dedent(inspect.getsource(fn)))
    except (OSError, TypeError):
        return False
    module_name = getattr(fn, "__module__", "") or ""
    scope = dict(vars(sys.modules[module_name])) if module_name in sys.modules else {}
    for node in ast.walk(tree):                         # names imported inside the function
        if isinstance(node, ast.ImportFrom):
            base = importlib.import_module(("." * node.level) + (node.module or ""), module_name.rpartition(".")[0]
                                           if node.level else None)
            scope.update({alias.asname or alias.name: getattr(base, alias.name, None) for alias in node.names})
    for node in ast.walk(tree):
        if isinstance(node, (ast.BinOp, ast.AugAssign)) and isinstance(node.op, ast.Div):
            return True
        if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Pow) and isinstance(node.right, ast.UnaryOp) \
                and isinstance(node.right.op, ast.USub):
            return True
        if isinstance(node, ast.Attribute) and (node.attr in _DIVIDING or "avg_pool" in node.attr):
            return True                     # called, or picked from a table of functions
        if isinstance(node, ast.Call):
            f = node.func
            name = f.attr if isinstance(f, ast.Attribute) else getattr(f, "id", None)
            if name in _DIVIDING or name == "resolve":
                return True
            if isinstance(f, ast.Name):
                target = scope.get(name)
            elif isinstance(f, ast.Attribute) and isinstance(f.value, ast.Name):
                holder = owner if f.value.id == "self" else scope.get(f.value.id)
                target = getattr(holder, name, None)
            else:
                target = None
            if callable(target) and (getattr(target, "__module__", "") or "").startswith("tensor_engine") \
                    and _divides(target, seen, owner):
                return True
    return False


def _term_divides(defn) -> bool:
    """Whether a term divides: a division, reciprocal or reciprocal root, or a mean over its entries."""
    from tensor_engine.defn.term import Co, Red, walk
    return any(isinstance(t, Co) and t.fn in ("div", "reciprocal", "rsqrt") or isinstance(t, Red) and t.how == "mean"
               for t in walk(defn.out))


def test_every_dividing_op_guards_its_claims_or_lists_why_its_divisor_cannot_vanish(monkeypatch):
    """A dividing op (its term divides, or for a kind without one its `run` divides or normalises, found by reading
    it) is listed in `NONVANISHING`, or none of its zero, constant and change rules claims anything once
    `divisor_nonzero` proves nothing (each reads the guard, or claims nothing at all, as the sinkhorn's; a derived
    constant claim is checked against execution instead)."""
    sites = _all_sites()
    termed = {site.op.kind for site in sites if of(site.op).defn(site.op) is not None}
    dividing = {kind for kind, p in PRIMITIVES.items() if kind not in termed and _divides(type(p).run, set(), type(p))}
    dividing |= {site.op.kind for site in sites if (d := of(site.op).defn(site.op)) is not None and _term_divides(d)}
    assert set(NONVANISHING) <= dividing, sorted(set(NONVANISHING) - dividing)
    guarded = dividing - set(NONVANISHING)
    for kind in guarded:
        monkeypatch.setattr(type(PRIMITIVES[kind]), "divisor_nonzero", _plant(False))
    for site in (site for site in sites if site.op.kind in guarded):
        prim, op = of(site.op), site.op
        for z, pz in soundness._zero_patterns(site):
            assert not prim.forward_zero(op, z, pz), (op.kind, z)
            xs, p = prim.backward_zero(op, z, pz)
            assert not any(xs) and not p, (op.kind, z)
            for moved in site.free:
                d = [i == moved for i in range(len(op.inputs))]
                assert prim.changes(op, d, z, [a and not b for a, b in zip(z, d)], False, pz), (op.kind, z)
        assert not soundness.check(site, ("constants",)).get("constants"), op.kind


# ----- calibration: valid identities pass, small local violations do not ---------------------------------------------
def test_comparisons_read_entries_locally_and_non_finite_patterns_exactly():
    big = torch.tensor([1e2, 1.0, 1e-4], dtype=torch.float64)
    assert soundness.same(big, big * (1 + 1e-12))                           # rounding at every entry's own size
    assert not soundness.same(big, big + torch.tensor([0.0, 1e-8, 0.0], dtype=torch.float64))   # a global margin
    assert soundness.same(big, big + torch.tensor([0.0, 0.0, 1e-12], dtype=torch.float64))      # missed: below FLOOR
    nan, inf = float("nan"), float("inf")
    assert soundness._finite_same(torch.tensor([1.0, nan]), torch.tensor([1.0, nan]))
    assert not soundness._finite_same(torch.tensor([1.0, nan]), torch.tensor([1.0, 2.0]))
    assert not soundness._finite_same(torch.tensor([1.0, inf]), torch.tensor([1.0, -inf]))
    rows = torch.tensor([[1.0, 2.0], [nan, nan]])                           # a partly singular output
    assert soundness._finite_same(rows, rows.clone()) and not soundness._finite_same(rows, rows.nan_to_num(0.0))


@pytest.mark.parametrize("size, refuted", [(0.0, False), (1e-6, True)])
def test_linearity_is_refuted_by_a_small_local_bend_only(monkeypatch, size, refuted):
    """One output entry of a linear op bent by ``size`` times its input's square there."""
    cls = type(PRIMITIVES["linear"])
    run = cls.run

    def bent(self, op, xs, w, ctx):
        out = run(self, op, xs, w, ctx).clone()
        out[(0,) * out.dim()] += size * xs[0][(0,) * xs[0].dim()] ** 2
        return out
    monkeypatch.setattr(cls, "run", bent)
    site = next(site for site in _all_sites() if site.op.kind == "linear" and site.xs[0].is_floating_point())
    assert bool(soundness.check(site, ("linear_inputs",))["linear_inputs"]) is refuted


def test_an_entry_preserving_op_that_declares_nothing_hides_no_fixed_table(monkeypatch):
    """A fixed table under a stop-gradient (its input, detached: it keeps every entry): the frontend's walk reaches the
    table; with the stop-gradient's term taken away (its `keeps_entries` then unknown), the walk refuses instead of
    reporting no table."""
    from tensor_engine.frontend import _Builder
    graph = _tabled_offset()
    shifted = next(op.output for op in graph.ops if op.kind == "offset")
    detached = graph.stop_gradient(shifted, "detached")
    assert _Builder.added_table(detached) == "feature_table"
    monkeypatch.setattr(type(PRIMITIVES["stop_gradient"]), "defn", lambda self, op: None)
    assert "undeclared" in _Builder.added_table(detached)


def test_a_one_slot_pool_reads_no_logits_and_its_order_is_undetermined(monkeypatch):
    """Blocks of one slot: the executed softmax is 1, so autograd gives the logits zero; the map reads none of them
    and a claim that it reads them is refuted. `step_damping` reads the logits' and bias' paths as undetermined."""
    from tensor_engine.index_maps import IndexMap
    from tensor_engine.step_damping import _gradient_reads
    (pool,) = [site for site in sites()["one-slot pool"] if site.op.kind == "pool"]
    assert soundness.check_index_map(pool) == []
    graph = _one_slot_pool(learned=True)
    unsupported = _gradient_reads(graph)[1]
    assert unsupported["W_z"] == unsupported["pooled_bias"] == "pool" and unsupported["W_v"] is None
    values = Map(("block", pool.op.attrs["block"]), "all")
    monkeypatch.setattr(type(PRIMITIVES["pool"]), "index_map", _plant(lambda op: IndexMap((values, values), None)))
    assert soundness.check_index_map(pool)
    from tensor_engine.primitives.base import first_order
    monkeypatch.setattr(type(PRIMITIVES["pool"]), "gradient_order", first_order)       # the uniform case
    assert _gradient_reads(graph)[1]["pooled_bias"] is None


def test_a_window_over_queries_joined_past_its_keys_may_show_a_row_none(monkeypatch):
    """Executed, queries 2 and 3 of the joined scores see no key and reach none; a window read as showing every row
    whatever reaches it (the scores' contractions alone, through the concat) is refuted there."""
    from tensor_engine.primitives import keymask
    (masked,) = [site for site in sites()["joined window"] if site.op.kind == "keymask"]
    assert not keymask.shows_every_row(masked.op) and soundness.check_index_map(masked) == []
    monkeypatch.setattr(keymask, "_support", lambda op: keymask.RowSupport(one=0))
    assert soundness.check_index_map(masked)


def test_a_causal_sink_softmax_executed_unmasked_is_refuted_at_its_first_row(monkeypatch):
    """The first query of a causal sink softmax reads its one key (the sink keeps its score's derivative nonzero); run
    without the causal mask it reaches every key, which the key check refutes there (the last row reads every key
    either way)."""
    from tensor_engine.primitives.sink_softmax import sink_softmax
    causal = [site for group in sites().values() for site in group
              if site.op.kind == "sink_softmax" and site.op.attrs["mask"] == "causal"]
    assert causal and not any(soundness.check_index_map(site) for site in causal)

    def unmasked(self, op, xs, w, ctx):
        return sink_softmax(xs[0].movedim((1, 2), (-2, -1)), w, causal=False).movedim((-2, -1), (1, 2))
    monkeypatch.setattr(type(PRIMITIVES["sink_softmax"]), "run", unmasked)
    found = [r for site in causal for r in soundness.check_index_map(site) or ()]
    assert found and all("query 0" in r for r in found), found


@pytest.mark.parametrize("graph, kind", [("conformance score_bias", "score_bias"),
                                         ("dropped weights", "dropout")])
def test_a_kept_or_narrowed_restriction_whose_op_moves_keys_is_refuted_at_its_held_key(monkeypatch, graph, kind):
    """A score bias keeps masked logits at -inf key by key, a dropout narrows zero weights; run with their keys reversed
    they still hold a wholly held input, but a held key 0 lands on the last key, which the key-by-key probe refutes."""
    (site,) = [site for site in sites()[graph] if site.op.kind == kind and site.xs[0].dim() > 2]
    assert soundness.check_hidden_after(site) == []
    run = type(PRIMITIVES[kind]).run
    monkeypatch.setattr(type(PRIMITIVES[kind]), "run",
                        lambda self, op, xs, w, ctx: run(self, op, [xs[0].flip(2), *xs[1:]], w, ctx))
    assert soundness.check_hidden_after(site)


@pytest.mark.parametrize("graph, kind, old", [
    ("window over blocks", "keymask", lambda m: ("shows_every_row", lambda op: op.attrs["mode"] == "window"
                                                 and m._own_pairs(op.inputs[0]))),
    ("queries joined", "concat", lambda m: ("union_restrictions", lambda parts, hidden, along_keys:
                                            union_restrictions(parts, hidden, True)))])
def test_masked_logits_derived_to_show_every_row_a_key_do(monkeypatch, graph, kind, old):
    """A window over a blocks mask and a queries join inherit empty rows; the old derivations, refuted, did not."""
    import importlib
    module = importlib.import_module(f"tensor_engine.primitives.{kind}")
    (site,) = [site for site in sites()[graph] if site.op.kind == kind and site.op.output.name in ("masked", "joined")]
    assert visible_keys(site.op.output).empty and soundness.check_visible_keys(site) is None
    monkeypatch.setattr(module, *old(module))
    assert not visible_keys(site.op.output).empty and soundness.check_visible_keys(site)

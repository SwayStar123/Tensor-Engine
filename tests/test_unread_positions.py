"""A tensor the loss reads at some positions only (`solve.position_reads`): at the others its gradient is what a
stack's branches send, summed over the blocks. A class token prepended to embedded tokens, L attention blocks with
LayerScale, the head on the class token (first, appended last, between a prefix token and the patches, or as the mean
of a one-position slice): the embedding's init gradient (its eps) carries L^-1/2, measured in plain torch at the
engine's inits; read through the mean over positions it carries none (blind wave 7, N3)."""
import functools
import itertools
import math
from dataclasses import replace
from types import SimpleNamespace

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from tensor_engine import core
from tensor_engine import ADAM, Graph, Mono, derive, derive_for, lint, parameterize, solve, trace
from tensor_engine.assumptions import CAUSE_TEXTS, EPS_UPPER_READING, Cause
from tensor_engine.claims.core import Bounds
from tensor_engine.graph import count_value
from tensor_engine.index_maps import (ALL, EVENTUALLY, FREE, NONE, SOME, TOP, Input, Map, Reads, _Bound, _Count,
                                      _eventually, _reads_at, _seed, certified_from, exactly, join, pulled, reads,
                                      transfer)
from tensor_engine.objectives import CROSS_ENTROPY
from tensor_engine.primitives.rope import rotary
from tensor_engine.validate import SMALL_SIZES, UPPER_ONLY_DAMPED, Check, _unrefused, module_conformance
from tests import bands

pytestmark = pytest.mark.skipif(not core.available(), reason="the verified core is not built (tools/build_core.py)")

WIDTH, DEPTHS, SEEDS, TOKENS, FEATURES, CLASSES, HEADS, STD, LAYERSCALE = 32, (1, 4, 16), 4, 4, 8, 10, 2, 0.02, 0.1
TOLERANCE = 0.2


class Block(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.norm = nn.LayerNorm(width)
        self.qkv = nn.Linear(width, 3 * width)
        self.proj = nn.Linear(width, width)
        self.gamma = nn.Parameter(torch.full((width,), LAYERSCALE))

    def forward(self, x):
        b, t, d = x.shape
        q, k, v = self.qkv(self.norm(x)).reshape(b, t, 3, HEADS, d // HEADS).permute(2, 0, 3, 1, 4).unbind(0)
        y = F.scaled_dot_product_attention(q, k, v).transpose(1, 2).reshape(b, t, d)
        return x + self.proj(y) * self.gamma


class Model(nn.Module):
    def __init__(self, width=WIDTH, depth=1, read="cls"):
        super().__init__()
        self.read = read
        self.emb = nn.Linear(FEATURES, width)
        self.cls = nn.Parameter(torch.randn(1, 1, width) * STD)
        self.prefix = nn.Parameter(torch.randn(1, 1, width) * STD)
        self.blocks = nn.ModuleList(Block(width) for _ in range(depth))
        self.norm = nn.LayerNorm(width)
        self.head = nn.Linear(width, CLASSES)
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.normal_(module.weight, 0.0, STD)
                nn.init.zeros_(module.bias)

    def forward(self, x):
        cls, tokens = self.cls.expand(x.shape[0], -1, -1), self.emb(x)
        h = torch.cat([tokens, cls] if self.read in ("last", "but_last") else [cls, tokens], dim=1)
        if self.read == "middle":       # a prefix token before the class token (the engine's concat joins two parts)
            h = torch.cat([self.prefix.expand(x.shape[0], -1, -1), h], dim=1)
        for block in self.blocks:
            h = block(h)
        h = self.norm(h)
        return self.head({"cls": h[:, 0], "last": h[:, -1], "middle": h[:, 1], "slice": h[:, :1].mean(1),
                          "but_last": h[:, -16:-1].mean(1),     # every patch, not the class token appended last
                          "detached": h[:, 0] + h.detach().mean(1),     # every position read, no gradient
                          "clamped": h[:, :16][:, -1], "strided": h[:, -7::2].mean(1),
                          "huge": h[:, :10 ** 12][:, 0], "mean": h.mean(1)}[self.read])


def names(read: str) -> tuple[str, ...]:
    return ("emb.weight", "emb.bias", "cls", *(("prefix",) if read == "middle" else ()))


def gradients(depth: int, read: str, gamma: float, seed: int) -> dict[str, float]:
    """Step-1 gradient RMS of the pre-stack parameters, LayerScale at the engine's depth exponent ``gamma``."""
    torch.manual_seed(seed)
    model = Model(depth=depth, read=read).double()
    with torch.no_grad():
        for block in model.blocks:
            block.gamma.mul_(depth ** gamma)
    x = torch.randn(4, TOKENS, FEATURES, dtype=torch.float64)
    F.cross_entropy(model(x), torch.randint(CLASSES, (4,))).backward()
    return {name: model.get_parameter(name).grad.square().mean().sqrt().item() for name in names(read)}


def slope(points: list[tuple[int, float]]) -> float:
    xs, ys = zip(*((math.log(n), math.log(g)) for n, g in points))
    mx, my = sum(xs) / len(xs), sum(ys) / len(ys)
    return sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / sum((x - mx) ** 2 for x in xs)


@pytest.mark.parametrize("read", ["cls", "last", "middle", "slice", "but_last", "detached", "mean"])
def test_a_position_read_only_through_the_branches_sizes_its_eps_on_their_depth_sum(read):
    traced = trace(lambda width, depth: Model(width, depth, read), lambda m: (torch.randn(4, TOKENS, FEATURES),), None,
                   {"x": "BTF"}, axes={"width": (32, 64), "depth": (1, 2)})
    d = derive_for(traced.graph, ADAM)
    rules = parameterize(d, ADAM)
    eps = {name: rules[traced.engine_name(name)].eps.get("depth") for name in names(read)}
    gamma = float(rules[traced.engine_name("blocks.0.gamma")].init_std.get("depth"))
    runs = [(depth, gradients(depth, read, gamma, seed)) for depth in DEPTHS for seed in range(SEEDS)]
    for name, exponent in eps.items():
        measured = slope([(depth, run[name]) for depth, run in runs])
        assert abs(measured - float(exponent)) < TOLERANCE, (name, exponent, measured)


def test_a_slice_that_may_clamp_places_only_reads_it_cannot_shift():
    """h[:, :16] keeps 1 + TOKENS < 16 positions: its last one is not position 15, so a read from the end (or through a
    slice from the end) is not placed (undetermined); a read from the start is."""
    graph = trace(lambda width, depth: Model(width, depth, "clamped"), lambda m: (torch.randn(4, TOKENS, FEATURES),),
                  None, {"x": "BTF"}, axes={"width": (32, 64), "depth": (1, 2)}).graph
    (op,) = [op for op in graph.ops if op.attrs.get("position_index") == (1, slice(None, 16))]
    assert pulled(graph, op, exactly(frozenset({-1}))) == [SOME]
    assert pulled(graph, op, exactly(frozenset({0, 2}))) == [exactly(frozenset({0, 2}))]


@pytest.mark.parametrize("read, selector, reads, placed", [
    ("strided", slice(-7, None, 2), ALL, [SOME]),     # 1 + TOKENS = 5 < 7: the stride shifts
    ("huge", slice(None, 10 ** 12), exactly(frozenset({0})), [exactly(frozenset({0}))]),     # by index, never listed
    ("huge", slice(None, 10 ** 12), ALL, [SOME]),     # more positions than are listed
    # the stream's extent (1 + TOKENS, at least 2) carried through the residual and its attention branch
    ("slice", slice(None, 1), ALL, [exactly(frozenset({0}))])])
def test_a_slice_places_what_the_extent_cannot_move(read, selector, reads, placed):
    graph = trace(lambda width, depth: Model(width, depth, read), lambda m: (torch.randn(4, TOKENS, FEATURES),),
                  None, {"x": "BTF"}, axes={"width": (32, 64), "depth": (1, 2)}).graph
    (op,) = [op for op in graph.ops if op.attrs.get("position_index") == (1, selector)]
    assert pulled(graph, op, reads) == placed


def _input(mapping, span, dims=()):
    floor = None if span is FREE else _Count("x") if span is None else _Bound(span)
    return Input(mapping, span, floor, dims)


def _through(mapping, out, span, *, at=1):
    return transfer([_input(mapping, span)], span, (), out, at)[0][0]


def _concat_inputs(parts):
    return [_input(Map(("part", i)), span) for i, span in enumerate(parts)]


def _through_concat(i, out, parts):
    return transfer(_concat_inputs(parts), ("add", *parts), (), out, 1)[0][i]


def _through_broadcast(kind, out, span, out_span):
    inputs = [_input(Map(kind), span), _input(Map(), out_span)]
    return transfer(inputs, out_span, (), out, 1)[0][0]


@pytest.mark.parametrize("index, extent, read", [
    (slice(2, None), 4, exactly(frozenset({2, 3}))), (slice(2, None, 1), 4, exactly(frozenset({2, 3}))),
    (slice(3, None), 3, NONE), (slice(4, None), 3, NONE),       # an exact extent: the positions it keeps
    (slice(1, None), None, Reads(None, None, False, missing=frozenset({0}))),      # not fixed: every one from start on
    (slice(1, None), 100, Reads(None, None, True, missing=frozenset({0}))),        # exact, more than are listed
    (slice(1, None), ("input", "x", 1), Reads(None, None, False, missing=frozenset({0}))),    # a traced axis: inexact
    (slice(10 ** 12, None), None, SOME),        # a start past the listed ones: which, not determined
    (slice(True, None), None, SOME), (slice(1, None, True), None, SOME)])      # a bool bound is not an index
def test_an_open_slice_of_a_whole_read_reads_every_position_from_its_start(index, extent, read):
    """The input floor clears `some` when an inexact extent may stop at the slice start."""
    assert _through(Map(("slice", index)), ALL, extent) == read


@pytest.mark.parametrize("extent, read", [(4, Reads(frozenset({3}), frozenset({2, 3}), True)),
                                          (3, Reads(frozenset(), frozenset({2}), False)),
                                          (None, Reads(None, None, False, missing=frozenset({0, 1, 2})))])
def test_an_open_slice_keeps_the_positions_its_output_misses_possible(extent, read):
    """Missing positions stay possible; the input floor clears `some` when no certain position need exist."""
    out = Reads(None, None, True, missing=frozenset({0}))
    assert _through(Map(("slice", slice(2, None))), out, extent) == read


def test_an_open_slice_maps_each_listed_read_to_its_position_from_the_start():
    """Output position p of x[:, 2:] is x's p + 2 at any extent; one from the end is x's own only where the output is
    never empty (x has at least 3), else possible only; a certain output position is a certain input one."""
    tail = Map(("slice", slice(2, None)))
    assert _through(tail, exactly(frozenset({0, 3})), None) == exactly(frozenset({2, 5}))
    assert _through(tail, Reads(frozenset({0}), None, True), None) == Reads(frozenset({2}), None, True)
    assert _through(tail, exactly(frozenset({-1})), None) == Reads(frozenset(), frozenset({-1}), True)
    assert _through(tail, exactly(frozenset({0, -1})), ("input", "x", 1)) == Reads(
        frozenset({2}), frozenset({2, -1}), True)
    assert _through(tail, exactly(frozenset({-1})), 3) == exactly(frozenset({-1}))


def test_a_tail_slice_certifies_reads_only_through_the_concat_parts_it_keeps():
    """cat([x.mean(1, keepdim=True), o])[:, 1:] with x[:, 0]: the tail drops the mean's one position, so of x only
    position 0 is certain; o, past it, is read at every position."""
    g = Graph(seq=Mono.of(seq=1))
    d = g.dim("d", width=1)
    x, o = (g.input(name, d, encoding="dense") for name in "xo")
    mean = g.position_reduce(x, "mean", keepdim=True)
    cat = g.concat([mean, o], x.dims, "cat", along="positions")
    g.loss(g.slice(cat, cat.dims, "tail", position_index=(1, slice(1, None))), CROSS_ENTROPY)
    g.loss(g.slice(x, x.dims, "first", position_index=(1, 0)), CROSS_ENTROPY)
    found = reads(g)[0]
    assert found[x] == Reads(frozenset({0}), None, True)
    assert not found[mean].some and found[o] == ALL


def _cat_graph():
    g = Graph(seq=Mono.of(seq=1))
    d = g.dim("d", width=1)
    z, o = (g.input(name, d, encoding="dense") for name in "zo")
    g.loss(g.slice(z, z.dims, "first", position_index=(1, 0)), CROSS_ENTROPY)
    return g, z, o, g.position_reduce(z, "mean", keepdim=True)


def test_a_concat_part_empty_at_every_extent_certifies_no_read():
    """cat([o, o, b[:, 1:]])[:, 1:] with b = z.mean(1, keepdim=True) + o[:, :1] (one position): its third part is
    always empty, so neither b nor the mean is read; of z, position 0 alone (z[:, 0])."""
    g, z, o, mean = _cat_graph()
    b = g.add(mean, g.slice(o, o.dims, "o0", position_index=(1, slice(None, 1))), "b")
    cat = g.concat([o, o, g.slice(b, b.dims, "b1", position_index=(1, slice(1, None)))], z.dims, "cat",
                   along="positions")
    g.loss(g.slice(cat, cat.dims, "tail", position_index=(1, slice(1, None))), CROSS_ENTROPY)
    found = reads(g)[0]
    assert not found[b].some and not found[mean].some
    assert found[z].must == frozenset({0})


def test_a_concat_part_at_an_offset_the_reads_always_cover_is_read():
    """cat([o, o, z.mean(1, keepdim=True), o, o]) read at [:3] and [4:]: the mean sits at 2 len(o), never 3, the one
    position neither read keeps, so it is certainly read."""
    g, z, o, mean = _cat_graph()
    cat = g.concat([o, o, mean, o, o], z.dims, "cat", along="positions")
    for name, index in (("head", slice(None, 3)), ("tail", slice(4, None))):
        g.loss(g.slice(cat, cat.dims, name, position_index=(1, index)), CROSS_ENTROPY)
    found = reads(g)[0]
    assert found[mean].some and found[z].must is None


def test_a_part_read_only_at_one_position_is_not_certified():
    """cat([o, z.mean(1, keepdim=True)])[:, 1]: the mean is read only where o has one position, a short length, so it
    is possible, never certain; o's position 1 is certain once it exists (`certified_from`)."""
    g, o, mean = _second_read()
    found = reads(g)[0]
    assert found[mean].unknown
    assert found[o].must == frozenset({1}) and found[o].some and certified_from(g) == 2


def _second_read():
    g, z, o, mean = _cat_graph()
    cat = g.concat([o, mean], z.dims, "cat", along="positions")
    g.loss(g.slice(cat, cat.dims, "second", position_index=(1, 1)), CROSS_ENTROPY)
    return g, o, mean


def _tail_read():
    g = Graph(seq=Mono.of(seq=1))
    x = g.input("x", g.dim("d", width=1), encoding="dense")
    tail = g.slice(x, x.dims, "tail", position_index=(1, slice(1, None)))
    for name, index in (("first", 0), ("last", -1)):
        g.loss(g.slice(tail, tail.dims, name, position_index=(1, index)), CROSS_ENTROPY)
    return g, x


def _certain(g, floor: int | None) -> list:
    """The certain reads at ``floor`` (`EVENTUALLY`: `_eventually`'s)."""
    found = _eventually(g, frozenset())[0] if floor is EVENTUALLY else _reads_at(g, frozenset(), floor)
    return [(r.must, r.missing, r.some) for side in found for r in side.values()]


@pytest.mark.parametrize("graph", ["cat", "tail", "causal"])
def test_the_certified_length_is_the_least_floor_the_certain_reads_stay_at(graph):
    """Below `certified_from` the certain reads differ from the eventual ones; from it on, at every floor, they agree."""
    g = {"cat": lambda: _second_read()[0], "tail": lambda: _tail_read()[0], "causal": lambda: _causal((4, 8))}[graph]()
    start, target = certified_from(g), _certain(g, EVENTUALLY)
    assert start > 1 and _certain(g, start - 1) != target
    assert all(_certain(g, floor) == target for floor in range(start, start + 6))


LEAF, OTHER = ("input", "x", 1), ("input", "y", 1)
MOD = ("add", 4, ("mul", -1, ("mod", LEAF, 4)))     # 4 - T % 4: outside the class certainty is derived over


def test_a_causal_read_past_missing_positions_is_free_from_the_length_past_them():
    """A prefix read frees each missing position once a certain one follows: 0 and 1 from three, 3 from five."""
    whole = Reads(None, None, True, missing=frozenset({0, 1, 3}))
    found, thresholds = transfer([_input(Map("prefix"), LEAF)], LEAF, (), whole, EVENTUALLY)
    assert found == [ALL] and sorted(thresholds) == [((LEAF,), 3), ((LEAF,), 3), ((LEAF,), 5)]
    assert _through(Map("prefix"), whole, 3).missing == frozenset({3})


def test_a_threshold_past_any_fixed_cap_is_derived_exactly():
    """x[:, K:] is nonempty from K + 1 positions on, for K past 2^40; a slice to a fixed stop never reaches past it."""
    k = 2 ** 41 + 3
    assert _seed(_Bound(("slice", LEAF, k, None, None)), EVENTUALLY) == (ALL, (((LEAF,), k + 1),))
    capped = ("slice", LEAF, 0, 5, None)
    assert _seed(_Bound(("slice", capped, 5, None, None)), EVENTUALLY) == (replace(ALL, some=False), ())


@pytest.mark.parametrize("index", [slice(None, -1), slice(2, -1), slice(1, None, 2)])
def test_a_slice_without_a_fixed_end_grows_without_bound(index):
    """x[:-1], x[2:-1] and x[1::2] reach 100 positions exactly when dropping their first 99 leaves any."""
    expr = ("slice", LEAF, index.start, index.stop, index.step)
    start = min(n for n in range(1, 400) if len(range(n)[index]) >= 100)
    assert _seed(_Bound(("slice", expr, 99, None, None)), EVENTUALLY) == (ALL, (((LEAF,), start),))


def test_a_join_of_different_positions_at_different_features_keeps_its_blocks():
    """Position 0 read at one half, position 1 at the other: the join keeps both products, its own fields their
    projections, and joining one again changes nothing (pulled per block: the joined pool's test, compression)."""
    from fractions import Fraction
    d = Graph().dim("d", base_size=4)
    halves = [(d, ((Fraction(0), Fraction(1, 2)),)), (d, ((Fraction(1, 2), Fraction(1)),))]
    first, second = (Reads(frozenset({k}), frozenset({k}), True, (half,)) for k, half in enumerate(halves))
    joined = join(first, second)
    assert joined.blocks == (first, second) and joined.must == frozenset({0, 1})
    again = join(joined, first)
    assert set(again.blocks) == set(joined.blocks) and replace(again, blocks=()) == replace(joined, blocks=())


def test_an_extent_outside_the_class_proves_no_position():
    """N = 4 - T % 4 (one at T = 3): no lower bound is proven, so its last position is not certain past a lag of one,
    and a concat's position 1 past a prefix of N may fall on the next part (it does at T = 3)."""
    assert _through(Map(lag=1), exactly(frozenset({-1})), MOD).must == frozenset()
    assert _through_concat(1, exactly(frozenset({1})), (MOD, LEAF)) == TOP
    assert _seed(_Bound(MOD), EVENTUALLY) == (replace(ALL, some=False), ())


class Causal(nn.Module):
    """q, k and v of the input, attended causally over its ``length`` positions."""

    def __init__(self, width, length):
        super().__init__()
        self.length = length
        self.q, self.k, self.v = (nn.Linear(FEATURES, width) for _ in range(3))

    def forward(self, x):
        return F.scaled_dot_product_attention(self.q(x), self.k(x), self.v(x), is_causal=True).sum(-1)


def _causal(lengths):
    return trace(Causal, lambda m: (torch.randn(2, m.length, FEATURES),), None, {"x": "BTF"},
                 axes={"width": (8, 16), "length": lengths}, objective=CROSS_ENTROPY).graph


def test_a_causal_first_row_does_not_block_certification():
    """The first query attends to itself alone, its scores constant through the softmax: a length of one only, so
    from two positions on q and k are certainly read and no edge is unproven."""
    g = _causal((4, 8))
    assert not solve.unproven_edges(g) and certified_from(g, solve._branched(g)) == 2


def test_a_build_below_the_certified_length_states_it():
    """A causal build of one position lies below `certified_from`: the derivation states it; one of four does not."""
    def stated(lengths):
        return {s.name for s in derive_for(_causal(lengths), ADAM).stated}
    assert "build below certified reads" in stated((1, 2))
    assert "build below certified reads" not in stated((4, 8))


class MeanJoined(nn.Module):
    """head(cat([x, x.mean(1, keepdim=True)])[:, 1]) over ``length`` positions."""

    def __init__(self, width, length):
        super().__init__()
        self.length = length
        self.head = nn.Linear(FEATURES, width)

    def forward(self, x):
        return self.head(torch.cat([x, x.mean(1, keepdim=True)], dim=1)[:, 1])


@pytest.mark.parametrize("length", [1, 2])
def test_a_build_below_the_certified_length_states_it_after_a_layout_rewrite(length):
    """The mean rewrites x's layout to its position scale, a count leaf the threshold reads: its build of one position
    (the mean read) lies below two, the length x's position 1 is certain from, and is stated; one of two is not."""
    g = trace(lambda width: MeanJoined(width, length), lambda m: (torch.randn(2, m.length, FEATURES),), None,
              {"x": "BTF"}, axes={"width": (8, 16)}, objective=CROSS_ENTROPY).graph
    assert certified_from(g, solve._branched(g)) == 2
    assert ("build below certified reads" in {s.name for s in derive_for(g, ADAM).stated}) is (length == 1)


def test_an_open_slice_keeps_the_known_position_beside_an_unplaced_one():
    """tail = x[:, 1:] read at tail[:, 0] and tail[:, -1]: empty at one position only, so from two on x's position 1
    and its last are certainly read."""
    g, x = _tail_read()
    assert reads(g)[0][x] == Reads(frozenset({1, -1}), frozenset({1, -1}), True) and certified_from(g) == 2


def test_a_concat_part_past_an_inexact_part_keeps_possible_what_the_missing_may_reach():
    """Missing positions 0 and 1 may reach the next part's first after a prefix of one or more, but not after two.

    The input floor clears `some` when the part may consist of only missing positions.
    """
    whole = Reads(None, None, True, missing=frozenset({0, 1}))
    missing_first = Reads(None, None, True, missing=frozenset({0}))
    assert _through_concat(1, whole, (LEAF, Mono.of(seq=1))) == replace(missing_first, some=False)
    assert _through_concat(1, missing_first, (LEAF, Mono.of(seq=1))) == ALL
    assert _through_concat(0, whole, (1, Mono.of(seq=1))) == replace(whole, some=False)
    assert _through_concat(1, whole, (1, 3)) == missing_first
    assert _through_concat(1, whole, (2, 3)) == ALL
    assert not _through(Map(), missing_first, 1).some
    assert _through(Map(), missing_first, 3).some


class TwoHeads(nn.Module):
    """Heads p and q of five positions each: cat([p, q])[:, :16][:, -1] reads q's last (a read not placed: it may reach
    either head), n^-1 p[:, 0] (or n^-1 p.sum(1)) p's own."""

    def __init__(self, width, own):
        super().__init__()
        self.width, self.own = width, own
        self.p = nn.Linear(FEATURES, width)
        self.q = nn.Linear(FEATURES, width)

    def forward(self, x):
        p, q = self.p(x), self.q(x)
        own = p[:, 0] if self.own == "first" else p.sum(1)
        return (torch.cat([p, q], dim=1)[:, :16][:, -1] + self.width ** -1.0 * own).sum(-1)


@pytest.mark.parametrize("own", ["first", "sum"])
def test_a_read_not_placed_never_sizes_eps_above_a_heads_live_gradient(own):
    """p's live gradient is n^-1 (q alone is read through the concat): the unplaced read's O(1) is not a proven part of
    it, so p's eps reads its placed reads alone, at or below its gradient (no damping)."""
    traced = trace(lambda width: TwoHeads(width, own), lambda m: (torch.randn(4, 5, FEATURES),), None, {"x": "BTF"},
                   axes={"width": (32, 64)})
    rules = parameterize(derive_for(traced.graph, ADAM), ADAM)
    points = []
    for width in (32, 64, 128, 256, 512):
        for seed in range(SEEDS):
            torch.manual_seed(seed)
            model = TwoHeads(width, own).double()
            model(torch.randn(8, 5, FEATURES, dtype=torch.float64)).mean().backward()
            points.append((width, model.p.weight.grad.square().mean().sqrt().item()))
    eps, measured = rules["p.weight"].eps, slope(points)
    assert eps is not None and float(eps.get("width")) < measured + TOLERANCE, (eps, measured)


class GatedHeads(nn.Module):
    """TwoHeads whose own reads pass n^(-3/2) through zero-init r and s (each head's placed path only bounded above)
    besides n^-2 p[:, 1] and q[:, 1]."""

    def __init__(self, width):
        super().__init__()
        self.width = width
        self.p = nn.Linear(FEATURES, width)
        self.q = nn.Linear(FEATURES, width)
        self.r = nn.Linear(width, width, bias=False)
        self.s = nn.Linear(width, width, bias=False)

    def forward(self, x):
        p, q = self.p(x), self.q(x)
        own = self.width ** -1.5 * (self.r(p[:, 0]) + self.s(q[:, 0])) + self.width ** -2.0 * (p[:, 1] + q[:, 1])
        return (torch.cat([p, q], dim=1)[:, :16][:, -1] + own).sum(-1)


def test_a_placed_reading_through_an_upper_only_path_is_not_a_lower_bound():
    """The placed reads' gradient (the unplaced one withheld) is typed on that sweep's own attained paths: led by the
    zero-init path, it is only bounded above, so the gradient scales the eps is sized at are short."""
    traced = trace(GatedHeads, lambda m: (torch.randn(4, 5, FEATURES),), None, {"x": "BTF"}, axes={"width": (32, 64)})
    d = derive_for(traced.graph, ADAM, init={"r.weight": "zero", "s.weight": "zero"})
    r = d.params["p.weight"]
    assert r.reading.bound is Bounds.UPPER and r.reading.lower is None and Cause.UNPLACED in r.reading.causes
    assert {s.scale for s in r.eps_short} >= {"init", "training"}
    assert EPS_UPPER_READING in d.param_stated["p.weight"]


class Split(nn.Module):
    """p reaches the loss on two paths of one order: a clamped slice of p padded at its end (attained; not placed: at
    these lengths it reads the padding) and zero-init r (placed, only bounded above). ``concat``: the slice reads a
    positions concat with q instead (not placed: it reads q's last position; not attained: its slices are not derived,
    `concat.alike_slices`)."""

    def __init__(self, width, concat=False):
        super().__init__()
        self.p = nn.Linear(FEATURES, width)
        self.q = nn.Linear(FEATURES, width) if concat else None
        self.r = nn.Linear(width, width, bias=False)

    def forward(self, x):
        p = self.p(x)
        joined = F.pad(p, (0, 0, 0, 8)) if self.q is None else torch.cat([p, self.q(x)], dim=1)
        return (joined[:, :16][:, -1] + self.r(p[:, 0])).sum(-1)


@pytest.mark.parametrize("concat", [False, True], ids=["padded", "positions_concat"])
def test_a_lower_bound_is_read_on_paths_both_placed_and_attained(concat):
    """Neither of p's paths is both placed and attained, so its gradient is only bounded above, with no lower end: in
    torch it is exactly zero at init. Padded, each sweep alone reaches the full order (the full one attained, the
    placed one through r), so placement is the cause; through a positions concat no attained path reaches it, so
    withholding the unplaced read changes nothing and attainment alone is the cause."""
    build = functools.partial(Split, concat=concat)
    traced = trace(build, lambda m: (torch.randn(4, 5, FEATURES),), None, {"x": "BTF"}, axes={"width": (32, 64)})
    r = derive_for(traced.graph, ADAM, init={"r.weight": "zero"}).params["p.weight"].reading
    assert r.bound is Bounds.UPPER and r.lower is None
    assert r.causes == {Cause.UNATTAINED if concat else Cause.UNPLACED}
    model = build(32).double()
    nn.init.zeros_(model.r.weight)
    model(torch.randn(4, 5, FEATURES, dtype=torch.float64)).sum().backward()
    assert not model.p.weight.grad.any()


class Mixed(nn.Module):
    """p's leading path (n^-1) is a clamped positions concat slice (neither placed nor attained) through softplus (an
    unattained claim), its other (n^-3) placed and attained; r's own gradient is attained."""

    def __init__(self, width):
        super().__init__()
        self.width = width
        self.p = nn.Linear(FEATURES, width)
        self.q = nn.Linear(FEATURES, width)
        self.r = nn.Linear(width, width, bias=False)

    def forward(self, x):
        p, q = self.p(x), self.q(x)
        lead = self.r(F.softplus(torch.cat([q, p], dim=1)[:, :16][:, -1]))
        return (self.width ** -1.5 * lead + self.width ** -3.0 * p[:, 1]).sum(-1)


def test_a_gradient_both_unattained_and_unplaced_names_both_causes():
    """p's reading is an upper bound for both causes (`assumptions.Cause`), its lower end the placed attained n^-3.
    Lint names both, though every parameter of the group is moved by the unplaced read, and p's damped rows name the
    unattained claim and both causes, none replaced by another; r's are determined."""
    example = lambda m: (torch.randn(4, 5, FEATURES),)
    traced = trace(Mixed, example, None, {"x": "BTF"}, axes={"width": (32, 64)})
    d = derive_for(traced.graph, ADAM)
    p, r = d.params["p.weight"].reading, d.params["r.weight"].reading
    assert p.causes == {Cause.UNATTAINED, Cause.UNPLACED} and p.lower == Mono.of(width=-3)
    assert r.bound is Bounds.EXACT
    (finding,) = [f for f in lint(traced, derivation=d) if f.kind == "one_sided"]
    assert finding.params == ("p.bias", "p.weight")
    assert finding.reason.startswith("no attained backward path reaches the order of their gradients (cut at act "
                                     "'softplus', concat 'cat'); no path both placed and attained reaches that of "
                                     "their gradients:")
    rules = _unrefused(parameterize(d, ADAM))
    result = module_conformance(Mixed, example, traced, d, rules, ADAM, ratios={"width": (1, 2, 4)}, seeds=2)
    rows = {c.name: c.undetermined for c in result["width"] if isinstance(c, Check) and c.quantity == "damped"}
    claim = "it rests on the unattained `act_softplus_backward`"
    for name in ("p.weight", "p.bias"):
        assert all(why in rows[name] for why in (claim, CAUSE_TEXTS[Cause.UNATTAINED], CAUSE_TEXTS[Cause.UNPLACED]))
    assert rows["r.weight"] is None


@pytest.mark.parametrize("sized", [True, False], ids=["sized", "unsized"])
def test_a_damped_row_opens_exactly_where_its_run_reads_a_short_state(sized):
    """The production path (`module_conformance`): at init, step 1, GatedHeads' heads read their eps states only by
    upper bounds (`ParamResult.eps_short`), so their damped rows open and name those states; r's and s's are clean and
    determined. A derivation passed unsized (`derive`) is read as the rules render it (`eps_sized_for`)."""
    example = lambda m: (torch.randn(4, 5, FEATURES),)
    init = {"r.weight": "zero", "s.weight": "zero"}
    traced = trace(GatedHeads, example, None, {"x": "BTF"}, axes={"width": (32, 64)})
    rules = _unrefused(parameterize(derive_for(traced.graph, ADAM, init=init), ADAM))
    d = derive_for(traced.graph, ADAM, init=init) if sized else derive(traced.graph, init=init)
    result = module_conformance(GatedHeads, example, traced, d, rules, ADAM, ratios={"width": (1, 2, 4)}, seeds=2)
    rows = {c.name: c.undetermined for c in result["width"] if isinstance(c, Check) and c.quantity == "damped"}
    short = f"{EPS_UPPER_READING.name} at scale=init"
    assert {name for name, why in rows.items()
            if why is not None and why.startswith(UPPER_ONLY_DAMPED) and short in why} == {
        "p.weight", "p.bias", "q.weight", "q.bias"}
    assert rows["r.weight"] is None and rows["s.weight"] is None


def test_an_identity_read_is_sound_through_a_broadcast():
    """A position-wise op's input of exactly one position is read whole wherever its output is (it broadcasts); one of
    the output's extent is read where the output is; one whose extent is not decided reads only what both agree on
    (its one position is anchor 0 and -1 alike)."""
    out, wide = exactly(frozenset({2})), ("input", "x", 1)
    assert _through_broadcast("identity", SOME, ("mul", 1, 1), wide) == ALL
    assert _through_broadcast("identity", TOP, ("mul", 1, 1), wide) == TOP
    assert _through_broadcast("identity", out, wide, wide) == out
    assert _through_broadcast("identity", exactly(frozenset({0, 2})), None, wide) == Reads(
        frozenset({0}), frozenset({0, 2}), True)
    assert _through_broadcast("identity", exactly(frozenset({-1})), None, wide) == exactly(frozenset({-1}))


class BroadcastMean(nn.Module):
    """A residual broadcasting a one-position stream (a keepdim mean) against its branch, read at its first three."""

    def __init__(self, width):
        super().__init__()
        self.emb = nn.Linear(FEATURES, width)
        self.proj = nn.Linear(width, width)
        self.head = nn.Linear(width, CLASSES)

    def forward(self, x):
        h = self.emb(x)
        return self.head((h.mean(1, keepdim=True) + self.proj(h))[:, :3].mean(1))


def test_a_one_position_input_a_residual_broadcasts_is_read_whole():
    """The keepdim mean has exactly one position (its extent derived through the reduction): read at :3 of the add, it
    is read whole, the branch at its first three."""
    from tensor_engine.index_maps import reads
    graph = trace(BroadcastMean, lambda m: (torch.randn(4, 5, FEATURES),), None, {"x": "BTF"},
                  axes={"width": (32, 64)}).graph
    (add,) = [op for op in graph.ops if op.kind in ("add", "residual")]
    (mean,) = [i for i, x in enumerate(add.inputs) if x.producer.kind == "position_reduce"]
    edges = reads(graph)[1]
    assert edges[(id(add), mean)] == ALL
    assert edges[(id(add), 1 - mean)] == exactly(frozenset({0, 1, 2}))


class FeatureHalves(nn.Module):
    """cat([p, q], -1)[..., :w].sum(-1) + w^-1 q.sum(-1), at every position or (``first``) the first only: q reaches the
    loss through its sum alone, n^-1 per entry."""

    def __init__(self, width, first=False):
        super().__init__()
        self.width, self.first = width, first
        self.p = nn.Linear(FEATURES, width)
        self.q = nn.Linear(FEATURES, width)

    def forward(self, x):
        p, q = self.p(x), self.q(x)
        if self.first:      # one selection of a position and a feature part
            return torch.cat([p, q], -1)[:, 0, :self.width].sum(-1) + q[:, 0].sum(-1) / self.width
        return torch.cat([p, q], -1)[..., :self.width].sum(-1) + q.sum(-1) / self.width


@pytest.mark.parametrize("first", [False, True])
def test_a_feature_part_a_slice_drops_sends_none_and_eps_reads_the_live_gradient(first):
    """q's concat part is read at no feature (the slice keeps p's half, with or without a position pick): its eps is its
    live n^-1 gradient's, not the dropped part's O(1), two-sided against the measured slope."""
    traced = trace(lambda width: FeatureHalves(width, first), lambda m: (torch.randn(4, 5, FEATURES),), None,
                   {"x": "BTF"}, axes={"width": (32, 64)})
    rules = parameterize(derive_for(traced.graph, ADAM), ADAM)
    slopes = []
    for seed in range(SEEDS):
        points = []
        for width in (32, 64, 128, 256, 512):
            torch.manual_seed(seed)
            model = FeatureHalves(width, first).double()
            model(torch.randn(8, 5, FEATURES, dtype=torch.float64)).mean().backward()
            points.append((width, model.q.weight.grad.square().mean().sqrt().item()))
        slopes.append(slope(points))
    eps, measured = rules["q.weight"].eps, sum(slopes) / len(slopes)
    assert eps is not None, rules["q.weight"]
    assert abs(float(eps.get("width")) - measured) <= SMALL_SIZES + bands.mean(slopes), (eps, slopes)


def test_a_repeated_dim_is_read_whole_not_by_one_axis():
    """A select of axis 0 of an (n, n) tensor names n on both axes: its kept part is no part of n, so the input reads n
    whole (a part keyed by the dim would narrow the other axis too)."""
    from tensor_engine import Graph
    g = Graph()
    n, quarter = g.dim("n", width=1), g.dim("quarter", width=1)
    x = g.input("x", (n, n), encoding="dense")
    y = g.slice(x, (quarter, n), "taken", select={0: (0, 0.25)})
    take = Map(features=(("take", quarter, n, 0, 0.25),))
    out = Reads(None, None, True, ((quarter, ((0, 0.5),)),))
    assert transfer([_input(take, FREE, x.dims)], FREE, y.dims, out, 1) == ([ALL], ())


def test_a_lag_drops_the_first_positions_and_another_reader_restores_them():
    """A causal softmax's constant first row drops that score read, and another reader restores it.

    The input floor clears `some` for a whole lagged read when the extent may stop at the lag.
    """
    lagged = Map(lag=1)
    every_but_first = _through(lagged, ALL, None)
    assert every_but_first == Reads(None, None, False, missing=frozenset({0}))
    assert _through(lagged, ALL, 4) == replace(every_but_first, some=True)
    assert _through(lagged, exactly(frozenset({0})), None).unread
    assert _through(lagged, exactly(frozenset({0, 3})), None) == Reads(frozenset({3}), frozenset({3}), False)
    assert _through(lagged, exactly(frozenset({0, 3})), 4) == exactly(frozenset({3}))
    assert join(every_but_first, exactly(frozenset({0}))) == ALL
    assert join(every_but_first, _through(Map(lag=2), ALL, None)).missing == {0}


def test_a_blocks_mask_keeps_the_scores_positions_and_places_no_read():
    """A blocks keymask hides every key from its first block's queries: it keeps the scores' positions (its softmax's
    and attention's are the queries', on the sequence) while no read through it is certain."""
    from tensor_engine import Graph
    from tensor_engine.index_maps import TOP, extents, pulled
    g = Graph()
    d, heads, hd, block = g.dim("d", width=1), g.dim("heads", width=1), g.dim("head_dim"), g.dim("block")
    h = g.linear(g.input("x", g.dim("feats"), encoding="dense"), d, "W_in")
    q, kv = g.linear(h, (heads, hd), "W_q"), g.linear(h, (heads, hd), "W_kv")
    scores = g.contract(q, kv, over=hd, name="scores")
    masked = g.keymask(scores, "masked", "blocks", block=block)
    probs = g.softmax(masked, "probs", mask="none")
    out = g.attend(probs, kv, "attn")
    g.loss(g.linear(out, g.dim("out"), "head"))
    spans = extents(g)
    for t in (masked, probs, out):
        assert spans[t] == spans[scores] and spans[t].sequence
    assert pulled(g, masked.producer, ALL) == [TOP]


class PickJoined(nn.Module):
    """Position 2 of two inputs' projections joined along the positions."""

    def __init__(self, width):
        super().__init__()
        self.proj = nn.Linear(FEATURES, width)

    def forward(self, left, right):
        return torch.cat((self.proj(left), self.proj(right)), dim=1)[:, 2].sum(-1)


@pytest.mark.parametrize("lengths", [(2, 3), (5, 2), (3, 4)])
def test_a_joined_index_is_placed_at_no_part_its_runtime_extents_can_move(lengths):
    """Traced at (2, 3), position 2 is the right part's first; run at (5, 2) it is the left part's third. Executed
    (autograd), each part that the read reaches is not read at none, and where every part has the positions the
    certain reads hold from (`certified_from`), none is read certainly at a position autograd does not reach
    (`Concat.run` is this `torch.cat`)."""
    traced = trace(PickJoined, lambda m: (torch.randn(2, 2, FEATURES), torch.randn(2, 3, FEATURES)), None,
                   {"left": "BTF", "right": "BTF"}, axes={"width": (32, 64)})
    from tensor_engine.index_maps import reads
    (concat,) = [op for op in traced.graph.ops if op.kind == "concat"]
    edges = reads(traced.graph)[1]
    parts = [torch.randn(2, n, 32, dtype=torch.float64, requires_grad=True) for n in lengths]
    out = torch.cat(parts, dim=1)[:, 2].sum()
    for i, (part, grad) in enumerate(zip(parts, torch.autograd.grad(out, parts))):
        hit = set((grad != 0).any(-1).any(0).nonzero().flatten().tolist())
        read = edges[(id(concat), i)]
        assert not (hit and read.unread), (i, hit, read)
        certain = min(lengths) >= certified_from(traced.graph)
        assert certain or lengths != (3, 4)         # the containment below runs there
        assert read.must is not None and (not certain or {k % part.shape[1] for k in read.must} <= hit), (i, hit, read)


def _empty_row_read():
    """A fixed table over 8 positions (`test_soundness.POSITION_TABLE`) whose third, empty row alone is read."""
    from tensor_engine import Graph
    from tests.test_soundness import POSITION_TABLE
    g = Graph()
    d = g.dim("d", width=1)
    rows = g.position_reduce(g.linear(g.input("x", d, encoding="dense"), d, "W"), "rows", operation="table",
                             table=POSITION_TABLE)
    g.loss(g.linear(g.slice(rows, (d,), "empty", position_index=(1, 2)), g.dim("out"), "head"))
    return g


def test_an_empty_table_row_read_alone_sends_no_gradient():
    """Executed (autograd through `PositionReduce`'s table), W gets exactly zero gradient; the derivation's sweep sends
    it none either: W reaches the loss only at positions it reads none of."""
    from tensor_engine.primitives.position_reduce import _tabled
    graph = _empty_row_read()
    d = derive_for(graph, ADAM)
    assert "W" not in d.params and "parameter W reaches the loss only at positions or feature parts it reads none of" \
        in d.issues, (d.params.get("W"), d.issues)
    (table,) = [op for op in graph.ops if op.kind == "position_reduce"]
    w = torch.randn(8, 8, dtype=torch.float64, requires_grad=True)
    out = _tabled(table, torch.randn(2, 8, 8, dtype=torch.float64) @ w)[:, 2]
    (grad,) = torch.autograd.grad((out @ torch.randn(8, 8, dtype=torch.float64)).sum(), [w])
    assert not grad.any()


def test_a_feature_concat_records_its_joined_axis_once_even_where_its_dim_repeats():
    """(n, h1) and (n, h2) joined into (n, n): the builder records axis 1 (`dims.index(n)` would say 0), and the axis
    links, the placement and the executor all read that one record."""
    from tensor_engine import Graph
    from tensor_engine.primitives import of
    from tensor_engine.primitives.base import attr_axes
    from tensor_engine.primitives.concat import _placed
    g = Graph()
    n, h1, h2 = g.dim("n", width=1, base_size=3), g.dim("h1", width=1, base_size=2), g.dim("h2", width=1, base_size=1)
    parts = [g.input(name, (n, h), encoding="dense") for name, h in (("a", h1), ("b", h2))]
    op = g.concat(parts, (n, n), "joined").producer
    prim = of(op)
    assert op.attrs["joined"] == 1 and attr_axes(prim, op, None, "axis") == (1,)
    assert [relation[1:3] for relation in _placed(prim, op)] == [(n, h1), (n, h2)]
    xs, checked = [torch.zeros(2, 1, 3, 2), torch.ones(2, 1, 3, 1)], []     # (batch, 1, n, h): the recorded layout
    ctx = SimpleNamespace(size=lambda dim: dim.base_size, guard_shape_counts=True,
                          check_extent=lambda *read: checked.append(read[1:]))
    assert torch.equal(prim.run(op, xs, None, ctx), torch.cat(xs, dim=3))
    assert checked == [("h1", h1, 2), ("h2", h2, 1)]      # each part's extent along the one joined axis


class ScanJoined(nn.Module):
    """Two projections joined along the features, scanned (a cumulative sum) along them, the first half read."""

    def __init__(self, width):
        super().__init__()
        self.left, self.right = nn.Linear(FEATURES, width), nn.Linear(FEATURES, width)

    def forward(self, x):
        return self.read(torch.cat((self.left(x), self.right(x)), dim=-1))

    @staticmethod
    def read(joint):
        return joint.cumsum(-1)[..., :joint.shape[-1] // 2].sum(-1)


class RopeJoined(nn.Module):
    """Two projections joined along the features, rotated (RoPE pairs each feature with the one half a dim away; angles
    scaled by ``scale``), the first half read at positions [start, stop)."""

    def __init__(self, width, start=0, stop=1, scale=1):
        super().__init__()
        self.left, self.right = nn.Linear(FEATURES, width), nn.Linear(FEATURES, width)
        self.start, self.stop, self.scale, self.width = start, stop, scale, width

    def forward(self, x):
        return self.read(torch.cat((self.left(x), self.right(x)), dim=-1))

    def read(self, joint):
        return rotary(joint, position_scale=self.scale)[:, self.start:self.stop, :self.width].sum(-1)


class RopeSpans(RopeJoined):
    """`RopeJoined` read at the joint's feature ``spans`` (fractions of it), at positions [0, 2)."""

    def __init__(self, width, spans):
        super().__init__(width, 0, 2)
        self.spans = spans

    def read(self, joint):
        n, rotated = 2 * self.width, rotary(joint)
        return sum(rotated[:, self.start:self.stop, int(a * n):int(b * n)].sum(-1) for a, b in self.spans)


def _joined_reads(module, *args):
    """Per concat part: whether the derivation reads it at no feature part, the positions it reads it at certainly
    (None: every one), and the positions autograd reaches it at."""
    from tensor_engine.index_maps import reads
    traced = trace(lambda width: module(width, *args), lambda m: (torch.randn(2, 4, FEATURES),), None, {"x": "BTF"},
                   axes={"width": (4, 4)})     # one build: the width held fixed
    built = module(4, *args)
    (concat,) = [op for op in traced.graph.ops if op.kind == "concat"]
    edges = reads(traced.graph)[1]
    parts = [torch.randn(2, 4, 4, dtype=torch.float64, requires_grad=True) for _ in range(2)]
    grads = torch.autograd.grad(built.read(torch.cat(parts, dim=-1)).sum(), parts)
    return [(edges[(id(concat), i)].unread, edges[(id(concat), i)].must, edges[(id(concat), i)].missing,
             set((g != 0).any(-1).any(0).nonzero().flatten().tolist())) for i, g in enumerate(grads)]


@pytest.mark.parametrize("module, args", [(ScanJoined, ()), (RopeJoined, (0, 1)), (RopeJoined, (1, 2)),
                                          (RopeJoined, (0, 2)), (RopeJoined, (0, 2, 0))],
                         ids=["scan", "rope first position", "rope second position", "rope first two positions",
                              "rope at angle zero"])
def test_a_feature_scan_or_rotation_reads_only_the_features_it_reaches(module, args):
    """Executed (autograd), the right part is reached exactly where the derivation does not call it unread: a scan
    along the features reads the prefix of the read half, RoPE a feature's partner only where it rotates (not at the
    first position, the identity there, nor anywhere at angle zero), and at no position certainly that it does not
    reach."""
    found = _joined_reads(module, *args)
    for unread, must, missing, hit in found:
        assert unread == (not hit), found
        certain = set(range(4)) - set(missing) if must is None else {k % 4 for k in must}
        assert unread or certain <= hit, found


@pytest.mark.parametrize("spans, expected", [
    (((0, 1),), [({0, 1}, {0, 1}), ({0, 1}, {0, 1})]),
    (((0, 1 / 4), (1 / 2, 3 / 4)), [({0, 1}, {0, 1}), ({0, 1}, {0, 1})]),
    (((0, 1 / 2),), [({1}, {0, 1}), ({1}, {1})])], ids=["every feature", "two quarters", "first half"])
def test_a_rotation_is_certain_at_its_identity_position_where_its_parts_hold_their_partners(spans, expected):
    """RoPE is the identity at the first position. Read at parts holding their partners (every feature; [0, 1/4) and
    [1/2, 3/4), each the other's), each concat part is read there certainly, as where it rotates; read at the first
    half only, the right part is reached only where it rotates, so the first position is certain of neither (per part:
    certain positions, positions autograd reaches)."""
    found = _joined_reads(RopeSpans, spans)
    for (unread, must, missing, hit), (certain, reached) in zip(found, expected, strict=True):
        assert not unread and hit == reached, found
        assert (set(range(4)) - set(missing) if must is None else {k % 4 for k in must}) == certain, found


# ----- soundness by enumeration: at each concrete extent, certain ⊆ actually read ⊆ possible ---------------------------

def _concrete(read: Reads, n: int) -> tuple[set, set]:
    """(certain, possible) positions of ``read`` on an axis of ``n`` (anchored from the end where negative)."""
    def at(ks):
        return {k % n for k in ks if -n <= k < n}
    possible = set(range(n)) if read.may is None else at(read.may)
    return (set(range(n)) - read.missing if read.must is None else at(read.must)), possible


def _outputs() -> list[Reads]:
    """Output reads: every position but a few, or a few listed (read wherever they exist), certain or not."""
    subsets = [frozenset(s) for r in range(3) for s in itertools.combinations((0, 1, 2, -1), r)]
    whole = [Reads(None, None, some, missing=frozenset(m)) for some in (True, False) for m in subsets if -1 not in m]
    listed = [Reads(m, may, some) for m in subsets for may in (m, None) for some in (True, False) if may]
    return whole + listed + [SOME, TOP]


def _check(found: Reads, out: Reads, n_out: int, pre, n_in: int):
    """Check the input read against every actual output read allowed at these extents."""
    certain, possible = _concrete(out, n_out)
    if not certain <= possible or out.some and not possible:
        return              # ``out`` does not hold at this extent
    sure, maybe = _concrete(found, n_in)
    least_reads = [certain] if certain or not out.some else [{p} for p in possible]
    for actual in least_reads:
        assert sure <= pre(actual) and (pre(actual) or not found.some), (out, found, n_out, n_in, actual)
    assert pre(possible) <= maybe, (out, found, n_out, n_in)


EXTENTS = [(1, [1]), (2, [2]), (4, [4]), (LEAF, range(1, 7)), (MOD, range(1, 5))]
FLOORS = (1, 2, 3)


@pytest.mark.parametrize("floor", FLOORS)
@pytest.mark.parametrize("index", [slice(1, None), slice(2, None), slice(None, 2), slice(-2, None), slice(1, -1),
                                   slice(None, None, 2), slice(-3, -1)])
def test_a_slice_read_is_sound_at_every_extent(index, floor):
    for extent, ns in EXTENTS:
        for out in _outputs():
            found = _through(Map(("slice", index)), out, extent, at=floor)
            for n in (n for n in ns if extent != LEAF or n >= floor):
                kept = range(n)[index]
                _check(found, out, len(kept), lambda ps: {kept[p] for p in ps}, n)


@pytest.mark.parametrize("floor", FLOORS)
@pytest.mark.parametrize("parts", [(1, LEAF), (LEAF, 1), (LEAF, LEAF, 1), (LEAF, OTHER), (2, LEAF, OTHER),
                                   (LEAF, LEAF, ("slice", 1, 1, None, None)), (LEAF, ("floordiv", LEAF, 2), OTHER),
                                   (MOD, LEAF), (LEAF, MOD, OTHER)])
def test_a_positions_concat_read_is_sound_at_every_extent(parts, floor):
    for out in _outputs():
        found, _ = transfer(_concat_inputs(parts), ("add", *parts), (), out, floor)
        for x, y in itertools.product(range(floor, 6), repeat=2):
            sizes = [count_value(p, lambda leaf: {LEAF: x, OTHER: y}[leaf]) for p in parts]
            for i, size in enumerate(sizes):
                offset = sum(sizes[:i])
                _check(found[i], out, sum(sizes), lambda ps: {p - offset for p in ps if offset <= p < offset + size},
                       size)


@pytest.mark.parametrize("floor", FLOORS)
@pytest.mark.parametrize("lag", [1, 2])
def test_a_lagged_read_is_sound_at_every_extent(lag, floor):
    for extent, ns in EXTENTS:
        for out in _outputs():
            found = _through(Map(lag=lag), out, extent, at=floor)
            for n in (n for n in ns if extent != LEAF or n >= floor):
                _check(found, out, n, lambda ps: {p for p in ps if p >= lag}, n)


@pytest.mark.parametrize("kind", ["identity", "prefix"])
@pytest.mark.parametrize("same", [False, True])
def test_a_read_through_a_possible_broadcast_is_sound_at_every_extent(kind, same):
    """An input of the output's positions (``same``), or of one or those (not known which): one broadcasts to every
    output position; "prefix" reads each at or before one read."""
    def pre(ps, n_in):
        ps = {0} if ps and n_in == 1 else ps
        return set(range(max(ps) + 1)) if ps and kind == "prefix" else set(ps)
    for out in _outputs():
        found = _through_broadcast(kind, out, LEAF if same else OTHER, LEAF)
        for n in range(1, 6):
            for n_in in {n} if same else {1, n}:
                _check(found, out, n, lambda ps: pre(ps, n_in), n_in)

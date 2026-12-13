"""A tensor the loss reads at some positions only (`solve.position_reads`): at the others its gradient is what a
stack's branches send, summed over the blocks. A class token prepended to embedded tokens, L attention blocks with
LayerScale, the head on the class token (first, appended last, between a prefix token and the patches, or as the mean
of a one-position slice): the embedding's init gradient (its eps) carries L^-1/2, measured in plain torch at the
engine's inits; read through the mean over positions it carries none (blind wave 7, N3)."""
import itertools
import math
from dataclasses import replace

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from tensor_engine import index_maps
from tensor_engine import ADAM, Graph, Mono, derive_for, parameterize, solve, trace
from tensor_engine.assumptions import BLOCKS_FIT
from tensor_engine.graph import count_value
from tensor_engine.index_maps import (ALL, EVENTUALLY, FREE, SOME, TOP, Input, Map, Reads, _Bound, _Count,
                                      _eventually, _reads_at, _seed, certified_from, exactly, join, pulled, reads,
                                      transfer)
from tensor_engine.objectives import CROSS_ENTROPY
from tensor_engine.primitives.rope import rotary
from tensor_engine.validate import SMALL_SIZES
from tests import bands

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


# a bool bound is not an index: the encoder's only non-int bound (`_bound_token`)
@pytest.mark.parametrize("index", [slice(True, None), slice(1, None, True)])
def test_a_bool_slice_bound_reads_some_position(index):
    """A bool bound places no position: some one is read, not determined which."""
    assert _through(Map(("slice", index)), ALL, None) == SOME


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
    g = Graph()
    n, h1, h2 = g.dim("n", width=1, base_size=3), g.dim("h1", width=1, base_size=2), g.dim("h2", width=1, base_size=1)
    parts = [g.input(name, (n, h), encoding="dense") for name, h in (("a", h1), ("b", h2))]
    op = g.concat(parts, (n, n), "joined").producer
    prim = of(op)
    assert op.attrs["joined"] == 1 and attr_axes(prim, op, None, "axis") == (1,)
    out = prim.defn(op).out
    assert out.ix.out is out.labels[-1] and out.ix.out.dim == n
    assert tuple(l.dim for l in out.ix.axes) == (h1, h2)
    xs = [torch.zeros(2, 3, 2), torch.ones(2, 3, 1)]
    assert torch.equal(prim.run(op, xs, None, None), torch.cat(xs, dim=2))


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


EXACT_BLOCK = 4


def _fitted(read: str):
    """A dense input's values and logits pooled over blocks growing along compression (``exact``: of `EXACT_BLOCK`),
    the loss reading a readout of: the pool (``direct``, ``exact``); a branch of the stream the pool starts, its update
    unread, so the pool reaches the loss through the branch read `position_reads` cuts only (``branched``); there, a
    regrouping of the stream beside one of the input, an underived extent whose floor is bounded from the pool's
    (``regrouped``), or of a second pool's stream, pooling the first (``chained``); the input, the pool reaching no loss
    (``unread``)."""
    g = Graph()
    feats, d = g.dim("feats"), g.dim("d", width=1)
    h = g.linear(g.input("x", feats, encoding="dense"), d, "W_in")
    block = g.dim("block", base_size=EXACT_BLOCK) if read == "exact" else g.dim("block", compression=1)
    y = g.pool(g.linear(h, d, "W_v"), g.linear(h, d, "W_z", zero_init=True), block, "pooled")
    if read == "chained":
        y2 = g.linear(y, d, "W_m")
        y = g.pool(g.linear(y2, d, "W_v2"), g.linear(y2, d, "W_z2", zero_init=True), g.dim("block2", compression=1),
                   "pooled2")
    if read in ("branched", "regrouped", "chained"):
        s = g.stream(y, "s", Mono.of(depth=1))
        y = g.linear(s, d, "W_b") if read == "branched" else g.slice(s, (d,), "regrouped")
        if read == "regrouped":
            y = g.add(y, g.slice(g.linear(h, d, "W_h"), (d,), "beside"), "both")
        g.residual(s, y, "res")
    g.loss(g.linear(h if read == "unread" else y, g.dim("classes"), "W_out"), CROSS_ENTROPY)
    return g


@pytest.mark.parametrize("read, fitted, stated", [("exact", (), False), ("direct", ("pooled",), True),
                                                  ("branched", ("pooled",), True), ("unread", ("pooled",), False),
                                                  ("regrouped", ("pooled",), True),
                                                  ("chained", ("pooled", "pooled2"), True)])
def test_blocks_fit_is_stated_where_a_read_may_rest_on_a_fitted_block(read, fitted, stated):
    """A free block's T // r has no position the core certifies (`index_maps.fitted_blocks`, an exact block's it
    does): its floor is 1 under `BLOCKS_FIT`, stated where a read may rest on it (`index_maps.rests_on_fitted`), past
    the pool or a cut branch read, its floor passed on or bounded from, and nowhere the pool reaches no loss. Every
    edge before the pool is proven read."""
    g = _fitted(read)
    assert tuple(t.name for t in index_maps.fitted_blocks(g)) == fitted
    assert index_maps.rests_on_fitted(g, solve._branched(g)) is stated
    assert (BLOCKS_FIT in derive_for(g, ADAM).stated) is stated
    assert not solve.unproven_edges(g)


def test_a_read_past_a_cut_branch_rests_on_the_fitted_block_it_never_reads():
    """The branch read is cut from the position reads, so the pool itself is unread there, yet the readout the loss
    reads carries its floor: certain only under `BLOCKS_FIT`, which a gate on the pool's own read would not state."""
    g = _fitted("branched")
    found = solve.position_reads(g)[0]
    assert found[g.tensors["pooled"]].unread and found[g.tensors["W_out"]].some


def test_an_exact_blocks_position_is_certified_from_its_size():
    """T // r for a block of fixed size r: certain from T = r on (`certified_from`), with nothing stated."""
    g = _fitted("exact")
    assert certified_from(g, solve._branched(g)) == g.dims["block"].base_size


def test_a_free_blocks_reads_rest_on_blocks_fit(monkeypatch):
    """Without `BLOCKS_FIT`'s floor no position of a free block's T // r is certain: every edge before the pool is
    unproven."""
    monkeypatch.setattr(index_maps, "fitted_blocks", lambda graph: ())
    g = _fitted("direct")
    assert {op.output.name for op in g.ops if (id(op), 0) in solve.unproven_edges(g)} >= {"W_v", "W_z", "pooled"}


@pytest.mark.parametrize("read", ["regrouped", "chained"])
def test_a_floor_bounded_from_a_fitted_ones_rests_on_its_block(read):
    """A regroup's underived extent has at least one position of the pool's (``min``), at least as many as its inputs'
    (``max``): the readout's floor nests the last pool's, and rests on that block alone (a chained pool's floor is its
    own, not bounded from its input pool's)."""
    g = _fitted(read)
    based = index_maps._floors(g, index_maps._spans(g))
    pool = g.tensors["pooled2" if read == "chained" else "pooled"]
    regrouped = ("min", based[pool][0], 1)
    floor = ("max", regrouped, ("min", based[g.tensors["W_h"]][0], 1)) if read == "regrouped" else regrouped
    assert based[g.tensors["W_out"]] == (floor, frozenset({pool}))


def test_softmax_over_logits_preserves_the_selected_head():
    """Selecting the first head after a row softmax cannot make the second head live."""
    g = Graph()
    head, pair, logits = (g.dim(name, base_size=n) for name, n in (("head", 1), ("pair", 2), ("logits", 3)))
    a, b = [g.input(name, (head, logits), encoding="dense") for name in ("left", "right")]
    both = g.concat([a, b], (pair, logits), "both")
    weights = g.feature_softmax(both, logits, "weights")
    result = g.slice(weights, (head, logits), "first", {0: (0., .5)})
    demand = {result: exactly(frozenset({0}))}
    for op in reversed(g.ops):
        demand.update(zip(op.inputs, pulled(g, op, demand[op.output])))
    assert demand[a].some and demand[b].unread


def test_a_fractional_cut_uses_the_executed_cell_boundary():
    from fractions import Fraction

    g = Graph()
    d, out = g.dim("d", base_size=3), g.dim("out", base_size=2)
    x = g.input("x", d, encoding="dense")
    op = g.slice(x, (out,), "take", {0: (0., .5)}).producer
    # round(3 / 2) includes both of the first two cells.
    assert dict(pulled(g, op, ALL)[0].features)[d] == ((0, Fraction(2, 3)),)


def test_underflowing_table_entry_is_not_a_certain_position():
    g = Graph()
    x = g.input("x", g.dim("d"), encoding="dense")
    op = g.position_reduce(x, "pool", operation="table", table=((1.e-12, 1.),)).producer
    value = torch.ones((1, 2, 1), dtype=torch.float16, requires_grad=True)
    from types import SimpleNamespace
    from tensor_engine.primitives import of
    result = of(op).run(op, [value], None, SimpleNamespace(dtype=value.dtype, factor=lambda op: 1.))
    (dx,) = torch.autograd.grad(result.sum(), value)
    assert dx[0, 0].item() == 0
    read, = pulled(g, op, ALL)
    assert read.must is not None and 0 not in read.must and (read.may is None or 0 in read.may)


def test_singleton_normalizers_do_not_require_a_nonzero_adjoint():
    g = Graph()
    d = g.dim("one", base_size=1)
    x = g.input("x", d, encoding="dense")
    feature = g.feature_softmax(x, d, "feature")
    groups = g.group_softmax(x, 1, (0, 1), "groups")
    window = g.keymask(g.contract(x, x, d, "scores"), "window", mode="window", count=1)
    pair = g.softmax(window, "weights", mask="none")
    for output in (feature, groups, pair):
        read, = pulled(g, output.producer, ALL)
        assert not read.some and read.must == frozenset(), output.name


def test_detached_or_unseeded_paths_cannot_certify_a_dense_adjoint():
    from tensor_engine.defn import term
    from tensor_engine.defn.reads import reads as term_reads
    from tensor_engine.exponents import ONE
    from tensor_engine.graph import Op, Tensor

    op = Op("probe", (Tensor("x", ()),), Tensor("out", ()))
    x = term.Input((term.B, term.P), 0)
    q = term.Label("q", term.POSITION, extent=term.P)
    masked = term.Co((term.B, q, term.P), "where", (term.pred(("<=", term.P, q)), x, term.Stop(x)))

    def step(state, v):
        following = term.co("mul", state, v)
        return following, following

    for out in (term.co("add", x, term.Stop(term.red("sum", (term.P,), x))),
                term.red("sum", (term.P,), masked),
                term.recurrence((x,), (term.B,), x.labels, ONE, step, "memory")):
        m, = term_reads(op, term.Defn(out)).index_map.inputs
        assert m.detached or m.unsure or m.kind == "top"


def test_a_key_row_needs_a_key_before_it_certifies_any_operand():
    from tests.defn_corpus import empty_pool

    g = empty_pool()
    pool, contract, weights, attend = g.ops
    first = exactly(frozenset({0}))
    for op in (contract, weights, attend):
        for read in pulled(g, op, first):
            assert not read.some and read.must == frozenset()
    assert certified_from(g) == pool.attrs["block"].base_size
    assert _reads_at(g, frozenset(), 4)[0][contract.inputs[0]].some


def test_a_growing_feature_cut_needs_the_other_tiles_to_place_its_rounded_boundaries():
    from fractions import Fraction

    g = Graph()
    d, piece = g.dim("d", width=1, base_size=12), g.dim("piece", width=1, base_size=4)
    x = g.input("x", d, encoding="dense")

    def cut(i):
        return g.slice(x, (piece,), f"tile{i}", {0: (Fraction(i, 3), Fraction(i + 1, 3))}).producer

    middle = cut(1)
    cut(2)
    assert pulled(g, middle, ALL)[0].unknown
    cut(0)
    read, = pulled(g, middle, ALL)
    assert read.some and dict(read.features)[d] == ((Fraction(1, 3), Fraction(2, 3)),)


def test_a_traced_unequal_feature_split_requires_integral_boundaries_at_execution():
    from fractions import Fraction
    from types import SimpleNamespace
    from tensor_engine.primitives import of
    from tensor_engine.defn.run import interpret

    class Quarter(nn.Module):
        def __init__(self, width):
            super().__init__()
            self.project = nn.Linear(5, width)
            self.head = nn.Linear(width // 4, 3)

        def forward(self, x):
            h = self.project(x)
            return self.head(h[..., :h.shape[-1] // 4])

    g = trace(Quarter, lambda m: (torch.randn(2, 4, 5),), (8, 16), {"x": "BTF"}).graph
    op, = (op for op in g.ops if "select" in op.attrs)
    read, = pulled(g, op, ALL)
    assert read.some and dict(read.features)[op.inputs[0].dims[0]] == ((0, Fraction(1, 4)),)
    x = torch.randn(2, 4, 9)
    ctx = SimpleNamespace(size=lambda d: 2, dtype=x.dtype)
    with pytest.raises(ValueError, match="multiple of 4"):
        of(op).run(op, [x], None, ctx)
    with pytest.raises(ValueError, match="multiple of 4"):
        interpret(of(op).defn(op), op, [x], None, ctx)

"""A tensor the loss reads at some positions only (`solve.position_reads`): at the others its gradient is what a
stack's branches send, summed over the blocks. A class token prepended to embedded tokens, L attention blocks with
LayerScale, the head on the class token (first, appended last, between a prefix token and the patches, or as the mean
of a one-position slice): the embedding's init gradient (its eps) carries L^-1/2, measured in plain torch at the
engine's inits; read through the mean over positions it carries none."""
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
from tensor_engine.errors import FrontendError
from tensor_engine.objectives import CROSS_ENTROPY, MSE
from tensor_engine.primitives.keymask import keymask
from tensor_engine.frontend import objective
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


def _through_broadcast(kind, out, span, out_span, alone=False):
    inputs = [_input(Map(kind), span), *(() if alone else (_input(Map(), out_span),))]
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
    projections (not ``every``), and joining one again changes nothing (pulled per block: the joined pool's test,
    compression)."""
    from fractions import Fraction
    d = Graph().dim("d", base_size=4)
    halves = [(d, ((Fraction(0), Fraction(1, 2)),)), (d, ((Fraction(1, 2), Fraction(1)),))]
    first, second = (Reads(frozenset({k}), frozenset({k}), True, (half,)) for k, half in enumerate(halves))
    joined = join(first, second)
    assert joined.blocks == (first, second) and joined.must == frozenset({0, 1}) and not joined.every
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
    assert transfer([_input(take, FREE, x.dims)], FREE, y.dims, out, 1) == ([replace(ALL, every=False)], ())


def test_a_blocks_mask_of_unknown_ratio_keeps_the_scores_positions_and_places_no_read():
    """Without a fixed block size no query is certain to see a key."""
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


def _pooled_selection():
    g = Graph()
    d, block = g.dim("d"), g.dim("block", base_size=2)
    x = g.input("x", d, encoding="dense")
    keys = g.pool(x, x, block, "pooled", bias=False)
    index = g.keymask(g.contract(x, keys, d, "index"), "selector", "blocks", block=block)
    far = g.keymask(g.contract(x, keys, d, "scores"), "far", "topk", selector=index, count=3)
    g.loss(index, CROSS_ENTROPY)
    g.loss(far, CROSS_ENTROPY)
    return g, index.producer, far.producer


def test_a_selection_reads_scores_only_after_the_first_complete_block():
    g, mask, selection = _pooled_selection()
    tensors, edges = solve.position_reads(g)
    for op in (mask, selection):
        assert tensors[op.output] == replace(ALL, missing=frozenset(range(4)))
        assert edges[id(op), 0] == replace(ALL, missing=frozenset(range(4)))
        assert pulled(g, op, exactly(frozenset({1})), whole_row=True)[0].unread
        assert edges[id(op.inputs[0].producer), 1] == SOME    # the last complete block may never be visible
    assert edges[id(selection), 1].unread
    assert certified_from(g) == 5


def test_selected_rows_match_the_executed_score_pullback():
    from types import SimpleNamespace
    from tensor_engine.primitives import of
    g, mask, selection = _pooled_selection()
    ctx = SimpleNamespace(size=lambda dim: dim.extent)
    index, scores = (torch.randn(1, 8, 4, requires_grad=True) for _ in range(2))
    selector = of(mask).run(mask, (index,), None, ctx)
    selected = of(selection).run(selection, (scores, selector), None, ctx)
    grad, cut = torch.autograd.grad(selected, (scores, index), torch.ones_like(selected), allow_unused=True)
    assert cut is None
    assert torch.equal(grad != 0, selected.isfinite())
    rows = (grad != 0).any(2)[0].nonzero().flatten().tolist()
    assert pulled(g, selection, ALL)[0] == TOP
    assert _concrete(pulled(g, selection, ALL, whole_row=True)[0], 8)[0] == set(rows)


def _hidden_bias(g, x, q, k, d, b, mode):
    heads = g.dim("heads", base_size=3, width=1)
    q, k, v = (g.expand(t, (heads, d), name, new=(0,)) for t, name in ((q, "qh"), (k, "kh"), (x, "v")))
    dot = g.contract(q, k, d, "dot")
    table = [[0 if j >= i // 2 else -1 for j in range(8)] for i in range(8)]
    rows = g.dim("rows", base_size=1)
    biased = g.score_bias(dot, "biased", rows, table, zero_init=False, param_name="W")
    if mode == "tied":
        biased = g.score_bias(biased, "second", rows, table, zero_init=False, param_name="W")
    if mode == "selected":
        selector = g.keymask(dot, "selector", "blocks", block=b)
        part = g.keymask(biased, "part", "topk", selector=selector, count=2)
    else:
        part = g.keymask(biased, "part", "blocks", block=b)
    plain = g.contract(g.linear(x, (heads, d), "P"), v, d, "plain")
    joint = g.concat([plain, part], (heads,), "joint", along="positions")
    probs = g.softmax(joint, "probs", mask="none")
    values = g.concat([v, g.linear(x, (heads, d), "V")], (heads, d), "values", along="positions")
    return g.linear(g.attend(probs, values, "attended"), d, "out")


def _empty_keys(g, x, d, b, select):
    inner = g.contract(g.linear(x, d, "iq"), g.linear(x, d, "ik"), d, "inner")
    earlier = g.keymask(inner, "earlier", "blocks", block=g.dim("four", base_size=4))
    zeros = g.attend(g.sink_softmax(earlier, "sink"), x, "empty")
    heads = g.dim("heads", base_size=3, width=1)
    q, k, v = (g.expand(t, (heads, d), name, new=(0,))
               for t, name in ((g.linear(x, d, "Q"), "qh"), (zeros, "kh"), (x, "v")))
    dot = g.contract(q, k, d, "dot")
    m = g.keymask(dot, "mask", "blocks", block=b)
    if select:
        m = g.keymask(dot, "chosen", "topk", selector=m, count=2)
    plain = g.contract(g.linear(v, v.dims, "P"), v, d, "plain")
    joint = g.concat([plain, m], dot.dims, "joint", along="positions")
    probs = g.softmax(joint, "probs", mask="none")
    values = g.concat([v, g.linear(v, v.dims, "V")], v.dims, "values", along="positions")
    return g.linear(g.attend(probs, values, "attended"), d, "head")


def _masked_path(case):
    g = Graph()
    d, b = g.dim("d", base_size=4), g.dim("b", base_size=2)
    x = g.input("x", d, encoding="dense")
    if case in ("empty", "empty_top"):
        return g, _empty_keys(g, x, d, b, case == "empty_top"), "Q"
    q, k = g.linear(x, d, "Q"), g.linear(x, d, "K")
    if case == "copies":
        first = g.slice(k, (d,), "first", position_index=(1, slice(None, 1)))
        tail = g.slice(k, (d,), "tail", position_index=(1, slice(2, 6)))
        k = g.concat([first, first, tail], (d,), "duplicates", along="positions")
    if case == "empty_queries":
        inner = g.contract(q, x, d, "inner")
        earlier = g.keymask(inner, "earlier", "blocks", block=g.dim("eight", base_size=8))
        q = g.attend(g.sink_softmax(earlier, "sink"), x, "empty")
    if case == "single_sibling":
        first = g.slice(k, (d,), "first", position_index=(1, slice(None, 1)))
        prefix = g.slice(q, (d,), "early", position_index=(1, slice(None, 2)))
        tail = g.slice(x, (d,), "late", position_index=(1, slice(2, None)))
        queries = g.concat([prefix, tail], (d,), "queries", along="positions")
        plain = g.contract(queries, first, d, "plain")
        part = g.keymask(g.contract(x, k, d, "dot"), "mask", "blocks", block=b)
        return g, g.concat([plain, part], (), "joint", along="positions"), "Q"
    if case in ("bias", "tied", "selected"):
        out = _hidden_bias(g, x, q, k, d, b, case)
        g.return_inputs.append(out)
        return g, out, "W"
    if case == "keys":
        k = g.concat([x, k], (d,), "keys", along="positions")
    if case in ("zero_keys", "one_key"):
        k = g.slice(k, (d,), "first", position_index=(1, slice(None, int(case == "one_key"))))
    if case == "short":
        q = g.slice(q, (d,), "first", position_index=(1, slice(None, 4)))
    if case in ("prefix", "softmax", "window"):
        left, right = (x, q) if case == "window" else (q, x)
        prefix = g.slice(left, (d,), "first", position_index=(1, slice(None, 4)))
        tail = g.slice(right, (d,), "last", position_index=(1, slice(4, None)))
        q = g.concat([prefix, tail], (d,), "queries", along="positions")
    if case == "window":
        k = g.pool(k, k, b, "pooled", bias=False)
    dot = g.contract(q, k, d, "dot")
    if case in ("window", "intersection"):
        dot = g.keymask(dot, "window", "window", count=1)
    m = dot if case == "window" else g.keymask(dot, "mask", "blocks", block=b)
    if case == "broadcast":
        first = g.slice(q, (d,), "single", position_index=(1, slice(None, 1)))
        sel = g.keymask(g.contract(first, k, d, "index"), "sel", "blocks", block=b)
        m = g.keymask(dot, "rank", "topk", selector=sel, count=2)
    if case in ("window", "broadcast"):
        m = g.attend(g.sink_softmax(m, "p"), k, "attended")
    if case == "bias_top1":
        top = g.keymask(dot, "top", "topk", count=1, selector=m)
        table = [[int(i == j) for j in range(8)] for i in range(8)]
        return g, g.score_bias(top, "W", g.dim("rows", base_size=2), table, zero_init=False), "W"
    if case in ("top1", "constant"):
        selector = g.keymask(dot, "eligible", "window", count=2) if case == "constant" else m
        m = g.keymask(dot, "top", "topk", count=1, selector=selector)
    if case in ("softmax", "constant"):
        m = g.attend(g.softmax(m, "p", mask="none"), x, "attended")
    if case in ("pick", "slice", "permute", "stride", "last_query", "reshape", "raw_slice"):
        p = m if case == "raw_slice" else g.sink_softmax(m, "p")
        if case == "permute":
            m = g.slice(g.reshape(p, (), "swap", order=(0, 2, 1)), (), "last", position_index=(1, -1))
        else:
            index = {"pick": -1, "stride": slice(4, None)}.get(case, slice(-1, None))
            m = g.slice(p, (), "last", position_index=(2, index))
            if case == "last_query":
                m = g.slice(m, (), "query", position_index=(1, -1))
            if case == "reshape":
                m = g.reshape(m, (), "view", order=(0, 1, 2))
    return g, m, "K" if case in ("keys", "empty_queries") else "Q"


@pytest.mark.parametrize("case", ["bias", "selected", "tied", "prefix", "short", "one_key", "keys", "top1",
                                  "constant", "softmax", "window", "intersection", "pick", "slice", "stride",
                                  "permute", "cotangent", "fractional", "broadcast", "zero_keys",
                                  "last_query", "reshape", "raw_slice", "empty", "empty_top", "copies",
                                  "single_sibling", "bias_top1", "empty_queries"])
def test_a_visible_row_does_not_certify_an_unreached_use(case):
    from tensor_engine.assumptions import AUXILIARY_SELECTOR_OBJECTIVE, EPS_DAMPED_ONSET, Decision
    from tensor_engine.errors import FrontendError
    from tensor_engine.liveness import executed
    from tensor_engine.validate import _objective
    if case == "fractional":
        class Fractional(nn.Module):
            def __init__(self, width):
                super().__init__()
                self.q = nn.Linear(width, width)
                self.ratio = 1.5 if width == 8 else 1

            def forward(self, x):
                objective(keymask(self.q(x) @ x.transpose(-1, -2), "blocks", block=self.ratio))
                return x

        scores = torch.randn(2, 8, 8, requires_grad=True)
        keymask(scores, "blocks", block=1.5)[:, 1].sum().backward()
        assert not scores.grad.any()
        with pytest.raises(FrontendError, match="positive integers"):
            trace(Fractional, lambda m: (torch.randn(2, 8, m.q.in_features),), (4, 8), {"x": "BTF"})
        return

    g, out, name = _masked_path(case)
    g.loss(out, None if case == "cotangent" else CROSS_ENTROPY)
    model, xs = executed(g, seq=6 if case == "copies" else 8)
    (y,), _ = model(None, inputs=xs)
    if case in ("bias", "selected", "tied", "prefix", "short", "one_key", "top1", "keys", "empty", "empty_top",
                "copies", "single_sibling", "bias_top1", "empty_queries"):
        loss = _objective(g, out, y, None, 2)
        assert loss.isfinite()
        loss.backward()
    elif case == "cotangent":
        y[..., -1].sum().backward()
    elif case == "softmax":
        assert y[:, 2:].isfinite().all()
        y[:, 2:].backward(torch.randn_like(y[:, 2:]))
    else:
        y.backward(torch.randn_like(y))
    param = model.params[model.key(name, 0)]
    assert torch.equal(param.grad, torch.zeros_like(param))
    d = derive_for(g, ADAM)
    if case == "constant":
        assert pulled(g, g.tensors["p"].producer, ALL)[0].unread
        assert name not in d.params
    else:
        assert d.params[name].eps_gradient is None
        assert EPS_DAMPED_ONSET in d.param_stated[name]
    if case in ("short", "one_key", "zero_keys", "top1", "bias_top1"):
        assert any(p.name == AUXILIARY_SELECTOR_OBJECTIVE.name and p.outcome is Decision.FAILED for p in d.decided)
    if case in ("pick", "slice", "stride", "permute", "cotangent", "last_query", "reshape", "raw_slice"):
        read = solve.position_reads(g)[0][g.tensors["dot"]]
        assert read.must == frozenset() and not read.some and not read.missing
    if case == "prefix":
        from tensor_engine.calculus import Chain, executed_transforms
        for transform in executed_transforms():
            opt = Chain(transform)
            d = derive_for(g, opt)
            rule = parameterize(d, opt)[name]
            assert d.params[name].eps_gradient is None
            assert rule.eps is None or EPS_DAMPED_ONSET in rule.assumes


def test_masked_reads_size_the_pooled_selection_and_follow_stream_writes():
    from tensor_engine.assumptions import AUXILIARY_SELECTOR_OBJECTIVE
    from tensor_engine.primitives.keymask import conformance_graph
    from tensor_engine.provenance import copy_sum_readers
    d = derive_for(conformance_graph(), ADAM)
    assert all(p.eps_gradient is not None for p in d.params.values())

    g = Graph()
    width = g.dim("width", width=1)
    x = g.linear(g.input("x", g.dim("f"), encoding="dense"), width, "embed")
    s = g.stream(x, "stream", Mono.of(depth=1))
    q = g.linear(s, g.dim("index"), "q")
    g.loss(g.keymask(g.contract(q, q, q.dims, "scores"), "visible", "window", count=2), CROSS_ENTROPY)
    out = g.residual(s, g.linear(s, width, "write"), "out")
    head = g.linear(out, g.dim("classes"), "head")
    g.loss(head, CROSS_ENTROPY)
    g.return_inputs.append(head)
    assert "write" in copy_sum_readers(g, "scores")
    assert AUXILIARY_SELECTOR_OBJECTIVE in derive_for(g, ADAM).param_stated["write"]


@pytest.mark.parametrize("kind", ["bias", "scale", "dropout"])
def test_a_whole_window_read_crosses_entrywise_maps(kind):
    from tensor_engine.liveness import executed
    from tensor_engine.validate import _objective
    g = Graph()
    d = g.dim("d", base_size=4)
    x = g.input("x", d, encoding="dense")
    scores = g.contract(g.linear(x, d, "Q"), g.linear(x, d, "K"), d, "dot")
    m = g.keymask(scores, "window", "window", count=3)
    if kind == "bias":
        table = [[int(i == j) for j in range(8)] for i in range(8)]
        m = g.score_bias(m, "W", g.dim("rows", base_size=2), table, zero_init=False)
    if kind == "scale":
        m = g.scale(m, name="scaled", base_factor=2)
    p = g.softmax(m, "p", mask="none")
    if kind == "dropout":
        p = g.dropout(p, 0.2, "drop")
    head = g.linear(g.attend(p, x, "attended"), d, "head")
    g.loss(head, CROSS_ENTROPY)
    g.return_inputs.append(head)
    torch.manual_seed(343)
    model, inputs = executed(g, seq=8)
    (y,), _ = model(None, inputs=inputs)
    _objective(g, head, y, None, 2).backward()
    result = derive_for(g, ADAM)
    for name in ("Q", "K"):
        assert model.params[model.key(name, 0)].grad.norm() > 0
        assert result.params[name].eps_gradient is not None


@pytest.mark.parametrize("mode", ["token_window", "embedding_dropout", "unmasked_table"])
def test_biased_token_projections_and_an_unmasked_score_table_keep_their_eps(mode):
    from tensor_engine.assumptions import VISIBLE_TOKEN_VARIATION
    g = Graph()
    d, head = g.dim("d", width=1), g.dim("head", base_size=4)
    x = g.linear(g.input("tokens", g.dim("vocab", base_size=32)), d, "embed")
    window = mode != "unmasked_table"
    if mode == "embedding_dropout":
        x = g.dropout(g.offset(x, "shifted", table="positions"), 0.1, "drop")
    q, k = (g.bias(g.linear(x, head, name), name + "b") for name in ("Q", "K"))
    # Rotate after the bias so the key bias is not a common logit shift.
    scores = g.contract(q, g.rope(k, "rotated", over=head), head, "scores")
    if window:
        logits = g.keymask(scores, "window", "window", count=2)
    else:
        table = [[int(i == j) for j in range(8)] for i in range(8)]
        logits = g.score_bias(scores, "W", g.dim("rows", base_size=2), table, zero_init=False)
    weights = g.softmax(logits, "probs", mask="none")
    y = g.attend(weights, g.linear(x, head, "V"), "attended")
    out = g.linear(y, g.dim("classes"), "out")
    g.loss(out, CROSS_ENTROPY)
    g.return_inputs.append(out)
    result = derive_for(g, ADAM)
    rules = parameterize(result, ADAM)
    for name in ("Q", "K", "Qb", "Kb") if window else ("W",):
        assert result.params[name].eps_gradient is not None
        assert (VISIBLE_TOKEN_VARIATION in rules[name].assumes) is window
    assert VISIBLE_TOKEN_VARIATION not in rules["V"].assumes
    if not window:
        assert rules["W"].eps == Mono.of(width="-1/2")


@pytest.mark.parametrize("uses, tokens", [(Mono(), False), (Mono.of(seq=1), False), (Mono(), True)],
                         ids=["fixed uses", "growing uses", "summed with tokens"])
def test_windowed_position_projections_place_their_eps_on_distinct_positions(uses, tokens):
    """A windowed score read over a position table's projections needs two keys' rows to differ: on
    `DISTINCT_POSITIONS` where the uses fit in its rows (`LookupLaw.collision` never), placed and carried by Q and K;
    uses outgrowing its fixed rows repeat them, so nothing places it (eps Theta(1)) and nothing is premised. Summed
    with a token table, the rows differ where either summand's do: the placement rests on both premises jointly."""
    from tensor_engine.assumptions import DISTINCT_POSITIONS, VISIBLE_TOKEN_VARIATION
    g = Graph(seq=uses, uses=uses)
    d, head = g.dim("d", width=1), g.dim("head", base_size=4)
    x = g.linear(g.input("ids", g.dim("rows", base_size=32), encoding="position_index"), d, "embed")
    if tokens:
        x = g.add(x, g.linear(g.input("tokens", g.dim("vocab", base_size=64)), d, "wte"), "summed")
    q, k = (g.bias(g.linear(x, head, name), name + "b") for name in ("Q", "K"))
    scores = g.contract(q, g.rope(k, "rotated", over=head), head, "scores")
    weights = g.softmax(g.keymask(scores, "window", "window", count=2), "probs", mask="none")
    g.loss(g.linear(g.attend(weights, g.linear(x, head, "V"), "attended"), g.dim("classes"), "out"), CROSS_ENTROPY)
    result = derive_for(g, ADAM)
    rules = parameterize(result, ADAM)
    distinct = uses == Mono()
    premised = {DISTINCT_POSITIONS, VISIBLE_TOKEN_VARIATION} if tokens else {DISTINCT_POSITIONS} if distinct else set()
    for name in ("Q", "K"):
        assert (result.params[name].eps_gradient is not None) is distinct
        assert premised <= set(rules[name].assumes) and not ({DISTINCT_POSITIONS} - premised) & set(rules[name].assumes)
        assert rules[name].eps == (Mono.of(width=-1) if distinct else Mono())
    assert not {DISTINCT_POSITIONS, VISIBLE_TOKEN_VARIATION} & set(rules["V"].assumes)


def test_only_a_matching_window_selector_carries_its_support():
    g = Graph()
    d = g.dim("d")
    x, other = (g.input(n, d, encoding="dense") for n in ("x", "other"))
    other.layout = ("batch", ("input", other.name, 1), d)
    index = g.keymask(g.contract(x, x, d, "index"), "window", "window", count=2)
    g.loss(index, CROSS_ENTROPY)
    for name, keys in (("matching", x), ("different", other)):
        dot = g.contract(x, keys, d, name)
        g.loss(g.keymask(dot, name + "_selection", "topk", selector=index, count=3), CROSS_ENTROPY)
    tensors, edges = solve.position_reads(g)
    assert tensors[g.tensors["matching"]] == replace(ALL, missing=frozenset({0}))
    assert tensors[g.tensors["different"]] == TOP
    assert edges[id(g.tensors["index"].producer), 1] == replace(ALL, missing=frozenset({0}))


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
@pytest.mark.parametrize("same, alone", [(False, False), (True, False), (False, True)])
def test_a_read_through_a_possible_broadcast_is_sound_at_every_extent(kind, same, alone):
    """An input of the output's positions (``same``), or of one or those (not known which), also as the only positioned
    input (``alone``): one broadcasts to every output position; "prefix" reads each at or before one read."""
    def pre(ps, n_in):
        ps = {0} if ps and n_in == 1 else ps
        return set(range(max(ps) + 1)) if ps and kind == "prefix" else set(ps)
    for out in _outputs():
        found = _through_broadcast(kind, out, LEAF if same else OTHER, LEAF, alone)
        for n in range(1, 6):
            for n_in in {n} if same else {1, n}:
                _check(found, out, n, lambda ps: pre(ps, n_in), n_in)


EXACT_BLOCK = 4


def _fitted(read: str):
    """A dense input's values and logits pooled over blocks growing along compression (``exact``: of `EXACT_BLOCK`),
    the loss reading a readout of: the pool (``direct``, ``exact``); a branch of the stream the pool starts, its update
    unread, so the pool reaches the loss through the branch read `position_reads` cuts only (``branched``); there, a
    slice of the stream beside a regrouping of the input, an underived extent, their sum's floor bounded from the
    pool's (``regrouped``), or a slice of a second pool's stream, pooling the first (``chained``); the input, the pool
    reaching no loss (``unread``)."""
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
    """A regroup's underived extent has at least one position of its input's (``min``), a sum at least as many as its
    inputs' (``max``); the stream's same-feature slice keeps its recorded extent and so the pool's floor: the readout's
    floor nests the last pool's, and rests on that block alone (a chained pool's floor is its own, not bounded from its
    input pool's)."""
    g = _fitted(read)
    based = index_maps._floors(g, index_maps._spans(g))
    pool = g.tensors["pooled2" if read == "chained" else "pooled"]
    floor = based[pool][0]
    if read == "regrouped":
        floor = ("max", floor, ("min", based[g.tensors["W_h"]][0], 1))
    assert based[g.tensors["W_out"]] == (floor, frozenset({pool}))


# ----- reads against the gradient support of compositions (no kind's term) -----

class _Reads(nn.Module):
    """A position-wise map of the input (B, 6, 4) through ``lins`` matrices, then ``body`` of their outputs (kept, in
    call order, as ``kept``): the graph-level reads of each against the gradient support of its torch tensor."""
    positions, features = 6, 4

    def __init__(self, width, lins=1):
        super().__init__()
        self.lins = nn.ModuleList(nn.Linear(self.features, width) for _ in range(lins))
        self.kept = None

    def probing(self):
        self.kept = []
        return self

    def forward(self, x):
        kept = [lin(x) for lin in self.lins]
        if self.kept is not None:       # a probe run, not a trace: keep each output's gradient
            self.kept[:] = kept
            for h in kept:
                h.retain_grad()
        return self.body(*kept)


def _cat_halves(h, k):
    return torch.cat([h, k], 1)[:, :6].mean(1) + torch.cat([h, k], 1)[:, 6:8].mean(1)


def _regroup(h):
    regrouped = h.reshape(h.shape[0], 3, 2, h.shape[-1]).transpose(1, 2).reshape(h.shape[0], 6, h.shape[-1])
    return regrouped[:, 1].sum(-1, keepdim=True)


READS = {"cat_then_a_slice_of_each_half": (2, _cat_halves),
         "roll_then_one_channel": (1, lambda h: torch.roll(h, 1, 1)[:, 0][..., :h.shape[-1] // 2]),
         "negative_pad_crop": (1, lambda h: F.pad(h, (-2, -1)).sum(-1, keepdim=True)),
         "adaptive_average_pool": (1, lambda h: nn.functional.adaptive_avg_pool1d(h.transpose(1, 2), 2)[..., 0]),
         "halves_after_a_reshape": (1, lambda h: h.reshape(h.shape[0], 6, 2, h.shape[-1] // 2)[:, :, 0]
                                    .sum(-1, keepdim=True)),
         "opposite_stack_slices": (2, lambda h, k: torch.stack([h, k], 2)[:, :, 0].mean(1)),
         "patch_regroup_then_one_row": (1, _regroup)}
REFUSED = ("negative_pad_crop", "adaptive_average_pool", "opposite_stack_slices", "patch_regroup_then_one_row")
"""name -> (matrices, body of their outputs): compositions whose reads are not one kind's term, and those of them the
frontend refuses to trace."""


def reads_case(name: str):
    """``(traced graph, a call returning the gradients of the module's kept tensors)`` of a `READS` case."""
    lins, body = READS[name]
    module = type("Case", (_Reads,), {"body": staticmethod(body)})
    traced = trace(lambda width: module(width, lins), lambda m: (torch.randn(2, module.positions, module.features),),
                   None, {"x": "BTF"}, axes={"width": (16, 32)}, objective=MSE)
    return traced.graph, lambda: _run_case(module(8, lins).double().probing())


def _run_case(model):
    x = torch.randn(3, model.positions, model.features, dtype=torch.float64, generator=torch.Generator().manual_seed(5),
                    requires_grad=True)
    y = model(x)
    cotangent = torch.randn(y.shape, dtype=torch.float64, generator=torch.Generator().manual_seed(6))
    (y * cotangent).sum().backward()
    return [h.grad for h in model.kept]


def _resolved(index, length: int) -> set[int]:
    return set(range(length)) if index is None else {i % length for i in index}


@pytest.mark.parametrize("name", REFUSED)
def test_the_frontend_refuses_a_composition_whose_reads_it_does_not_model(name):
    with pytest.raises(FrontendError):
        reads_case(name)


@pytest.mark.parametrize("name", [name for name in READS if name not in REFUSED])
def test_derived_reads_match_the_gradient_support_of_compositions(name):
    """Through the shipped path (a traced module, `index_maps.reads`): a position a tensor's read says unread has
    exactly zero gradient, one it must read has some; a feature outside the parts read has none."""
    graph, run = reads_case(name)
    found = reads(graph)[0]
    grads = run()
    lins = [op.output for op in graph.ops if op.kind == "linear"]
    for tensor, grad in zip(lins, grads):
        read = found[tensor]
        length, width = grad.shape[1], grad.shape[-1]
        by_position, by_feature = (grad.abs().sum(a) > 0 for a in ((0, 2), (0, 1)))
        may = _resolved(read.may, length)
        must = _resolved(read.must, length) - _resolved(read.missing, length) if read.must is None else \
            _resolved(read.must, length)
        live = {p for p in range(length) if by_position[p]}
        assert live <= may, f"{name}: {tensor.name} has a gradient at an unread position"
        assert must <= live, f"{name}: {tensor.name} reads a position of zero gradient"
        for _, parts in read.features:
            kept = {f for f in range(width) if any(lo * width <= f < hi * width for lo, hi in parts)}
            live_features = {f for f in range(width) if by_feature[f]}
            assert live_features <= kept, f"{name}: {tensor.name} has a gradient at an unread feature"

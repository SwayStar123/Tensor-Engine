"""A tensor the loss reads at some positions only (`solve.position_reads`): at the others its gradient is what a
stack's branches send, summed over the blocks. A class token prepended to embedded tokens, L attention blocks with
LayerScale, the head on the class token (first, appended last, between a prefix token and the patches, or as the mean
of a one-position slice): the embedding's init gradient (its eps) carries L^-1/2, measured in plain torch at the
engine's inits; read through the mean over positions it carries none (blind wave 7, N3)."""
import math

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from tensor_engine import ADAM, Mono, derive, derive_for, lint, parameterize, trace
from tensor_engine.assumptions import CAUSE_TEXTS, EPS_UPPER_READING, Cause
from tensor_engine.claims.core import Bounds
from tensor_engine.index_maps import ALL, SOME, exactly, pulled
from tensor_engine.primitives.rope import rotary
from tensor_engine.validate import SMALL_SIZES, UPPER_ONLY_EPS, Check, _unrefused, module_conformance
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
    """p reaches the loss on two paths of one order: a clamped slice of a concat (attained, not placed: at these
    lengths it reads q's last position) and zero-init r (placed, only bounded above)."""

    def __init__(self, width):
        super().__init__()
        self.p = nn.Linear(FEATURES, width)
        self.q = nn.Linear(FEATURES, width)
        self.r = nn.Linear(width, width, bias=False)

    def forward(self, x):
        p, q = self.p(x), self.q(x)
        return (torch.cat([p, q], dim=1)[:, :16][:, -1] + self.r(p[:, 0])).sum(-1)


def test_a_lower_bound_is_read_on_paths_both_placed_and_attained():
    """Neither of p's paths is both placed and attained, so its gradient is only bounded above, with no lower end: in
    torch it is exactly zero at init (each sweep alone reached the full order and once read it exact)."""
    traced = trace(Split, lambda m: (torch.randn(4, 5, FEATURES),), None, {"x": "BTF"}, axes={"width": (32, 64)})
    r = derive_for(traced.graph, ADAM, init={"r.weight": "zero"}).params["p.weight"].reading
    assert r.bound is Bounds.UPPER and r.lower is None and Cause.UNPLACED in r.causes
    model = Split(32).double()
    nn.init.zeros_(model.r.weight)
    model(torch.randn(4, 5, FEATURES, dtype=torch.float64)).sum().backward()
    assert not model.p.weight.grad.any()


class Mixed(nn.Module):
    """p's leading path n^(-3/2) is a clamped concat slice (not placed) through softplus (unattained claim), its other
    n^-3 placed and attained; r reads the slice, so placement moves only p's (and dead q's) gradients."""

    def __init__(self, width):
        super().__init__()
        self.width = width
        self.p = nn.Linear(FEATURES, width)
        self.q = nn.Linear(FEATURES, width)
        self.r = nn.Linear(width, width, bias=False)

    def forward(self, x):
        p, q = self.p(x), self.q(x)
        lead = F.softplus(self.r(torch.cat([q, p], dim=1)[:, :16][:, -1]))
        return (self.width ** -1.5 * lead + self.width ** -3.0 * p[:, 1]).sum(-1)


def test_a_gradient_both_unattained_and_unplaced_names_both_causes():
    """p's reading is an upper bound for both causes (`assumptions.Cause`), its lower end the placed attained n^-3; r's
    for unattainment alone. Lint names each cause with the parameters it holds for, and p's damped rows name the
    unattained claim, both causes and none replaced by another; r's name no placement."""
    example = lambda m: (torch.randn(4, 5, FEATURES),)
    traced = trace(Mixed, example, None, {"x": "BTF"}, axes={"width": (32, 64)})
    d = derive_for(traced.graph, ADAM)
    p, r = d.params["p.weight"].reading, d.params["r.weight"].reading
    assert p.causes == {Cause.UNATTAINED, Cause.UNPLACED} and p.lower == Mono.of(width=-3)
    assert r.causes == {Cause.UNATTAINED} and r.lower is None
    (finding,) = [f for f in lint(traced, derivation=d) if f.kind == "one_sided"]
    assert finding.params == ("p.bias", "p.weight", "r.weight")
    assert finding.reason.startswith("no attained backward path reaches the order of their gradients (cut at act "
                                     "'softplus'); no path both placed and attained reaches that of p.bias, p.weight:")
    rules = _unrefused(parameterize(d, ADAM))
    result = module_conformance(Mixed, example, traced, d, rules, ADAM, ratios={"width": (1, 2, 4)}, seeds=2)
    rows = {c.name: c.undetermined for c in result["width"] if isinstance(c, Check) and c.quantity == "damped"}
    claim = "it rests on the unattained `act_softplus_backward`"
    for name in ("p.weight", "p.bias"):
        assert all(why in rows[name] for why in (claim, CAUSE_TEXTS[Cause.UNATTAINED], CAUSE_TEXTS[Cause.UNPLACED]))
    assert claim in rows["r.weight"] and CAUSE_TEXTS[Cause.UNPLACED] not in rows["r.weight"]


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
            if why is not None and why.startswith(UPPER_ONLY_EPS) and short in why} == {
        "p.weight", "p.bias", "q.weight", "q.bias"}
    assert rows["r.weight"] is None and rows["s.weight"] is None


def test_an_identity_read_is_sound_through_a_broadcast():
    """A position-wise op's input of exactly one position is read whole wherever its output is (it broadcasts); one of
    the output's extent is read where the output is; one whose extent is not decided reads only what both agree on
    (its one position is anchor 0 and -1 alike)."""
    from tensor_engine.index_maps import TOP, Map, Reads, _positions
    out, wide = exactly(frozenset({2})), ("input", "x", 1)
    assert _positions(Map(), SOME, ("mul", 1, 1), wide, None, False) == ALL
    assert _positions(Map(), TOP, ("mul", 1, 1), wide, None, False) == TOP
    assert _positions(Map(), out, wide, wide, None, False) == out
    assert _positions(Map(), exactly(frozenset({0, 2})), None, wide, None, False) == Reads(
        frozenset({0}), frozenset({0, 2}), True)
    assert _positions(Map(), exactly(frozenset({-1})), None, wide, None, False) == exactly(frozenset({-1}))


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
    from tensor_engine.index_maps import Map, Reads, _features
    g = Graph()
    n, quarter = g.dim("n", width=1), g.dim("quarter", width=1)
    x = g.input("x", (n, n), encoding="dense")
    y = g.slice(x, (quarter, n), "taken", select={0: (0, 0.25)})
    take = Map(features=(("take", quarter, n, 0, 0.25),))
    assert _features(take, Reads(None, None, True, ((quarter, ((0, 0.5),)),)), x, y) == ()


def test_a_lag_drops_the_first_positions_and_another_reader_restores_them():
    """A causal softmax's first row is constant (`Softmax.index_map`'s lag): its scores are read at every position but
    the first, and at none where only the first is; a reader of that position restores it."""
    from tensor_engine.index_maps import _lagged, join
    every_but_first = _lagged(ALL, 1, None)
    assert every_but_first.missing == {0} and every_but_first.some and not every_but_first.exact
    assert _lagged(exactly(frozenset({0})), 1, None).unread
    assert _lagged(exactly(frozenset({0, 3})), 1, None) == exactly(frozenset({3}))
    assert join(every_but_first, exactly(frozenset({0}))) == ALL
    assert join(every_but_first, _lagged(ALL, 2, None)).missing == {0}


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


@pytest.mark.parametrize("lengths", [(2, 3), (5, 2)])
def test_a_joined_index_is_placed_at_no_part_its_runtime_extents_can_move(lengths):
    """Traced at (2, 3), position 2 is the right part's first; run at (5, 2) it is the left part's third. Executed
    (autograd), each part that the read reaches at either length is not read at none, and no part is read certainly at
    a position autograd does not reach (`Concat.run` is this `torch.cat`)."""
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
        assert read.must is not None and all(k in hit or k - part.shape[1] in hit for k in read.must), (i, hit, read)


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

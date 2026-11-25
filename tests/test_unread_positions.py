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

from tensor_engine import ADAM, derive_for, parameterize, primitives, trace
from tensor_engine.primitives.base import SOME_POSITIONS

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


# reads not placed exactly (`SOME_POSITIONS`): their eps the smaller of the direct and branch readings, a bound
BOUNDED = {"slice": ("cls",), "but_last": ("emb.weight", "emb.bias")}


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
        if name in BOUNDED.get(read, ()):     # an eps at or below the gradient damps no step
            assert float(exponent) < measured + TOLERANCE, (name, exponent, measured)
        else:
            assert abs(measured - float(exponent)) < TOLERANCE, (name, exponent, measured)


def test_a_slice_that_may_clamp_places_only_reads_it_cannot_shift():
    """h[:, :16] keeps 1 + TOKENS < 16 positions: its last one is not position 15, so a read from the end (or through a
    slice from the end) is not placed (undetermined); a read from the start is."""
    graph = trace(lambda width, depth: Model(width, depth, "clamped"), lambda m: (torch.randn(4, TOKENS, FEATURES),),
                  None, {"x": "BTF"}, axes={"width": (32, 64), "depth": (1, 2)}).graph
    (op,) = [op for op in graph.ops if op.attrs.get("position_index") == (1, slice(None, 16))]
    rule = primitives.of(op)
    assert rule.read_positions(op, frozenset({-1})) == [SOME_POSITIONS]
    assert rule.read_positions(op, frozenset({0, 2})) == [frozenset({0, 2})]


@pytest.mark.parametrize("read, selector, reads, placed", [
    ("strided", slice(-7, None, 2), None, [SOME_POSITIONS]),     # 1 + TOKENS = 5 < 7: the stride shifts
    ("huge", slice(None, 10 ** 12), frozenset({0}), [frozenset({0})]),     # mapped by index, never listed
    ("huge", slice(None, 10 ** 12), None, [SOME_POSITIONS]),     # more positions than certainly exist
    # the stream's count is its residual's, which may broadcast it against its branch: :1 is not placed through it
    ("slice", slice(None, 1), None, [SOME_POSITIONS])])
def test_a_slice_the_extent_can_move_is_not_placed_and_none_is_listed(read, selector, reads, placed):
    graph = trace(lambda width, depth: Model(width, depth, read), lambda m: (torch.randn(4, TOKENS, FEATURES),),
                  None, {"x": "BTF"}, axes={"width": (32, 64), "depth": (1, 2)}).graph
    (op,) = [op for op in graph.ops if op.attrs.get("position_index") == (1, selector)]
    assert primitives.of(op).read_positions(op, reads) == placed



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

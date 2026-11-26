"""Randomised liveness check: random DAGs composed from every primitive kind, `check`ed against autograd.

A graph is a pool of position-feature tensors (dims ``(d,)``, each with its position count) grown by random blocks,
each one or a few primitives; a random subset of the pool is read by the loss, so dead branches and partly dead slices
occur. Seed ``s`` forces block ``s mod len(BLOCKS)`` first, so the seeds cover every block, hence every kind."""
import random
from typing import NamedTuple

import pytest

from tensor_engine.exponents import Mono
from tensor_engine.graph import Graph, Tensor
from tensor_engine.primitives import KINDS
from tests.test_liveness import BATCH, check, checked_kinds, kinds

pytestmark = pytest.mark.usefixtures("one_thread")

SEQ, D, BLOCK = 6, 4, 2
SEEDS = range(100)
SMOOTH = ("gelu", "tanh", "silu", "sigmoid", "softplus")
SELECTING = ("relu", "hardswish")           # piecewise: the active set depends on the point


class Pos(NamedTuple):
    t: Tensor
    n: int                                  # positions


class Net:
    """The graph under construction: the pool of tensors, fresh names / dims, and whether a value-selecting op is in."""

    def __init__(self, seed: int):
        self.rng, self.g, self.sizes, self.selecting, self.count = random.Random(seed), Graph(), {}, False, 0
        self.d = self.dim("d", D, width=1)
        self.block = self.dim("block", BLOCK)
        x = self.g.linear(self.g.input("x", self.dim("in", D), encoding="dense"), self.d, "W_in")
        self.pool = [Pos(x, SEQ)]

    def dim(self, name: str, size: int, **axes):
        self.sizes[name] = size
        return self.g.dim(name, base_size=size, **axes)

    def fresh(self, prefix: str) -> str:
        self.count += 1
        return f"{prefix}{self.count}"

    def fresh_dim(self, prefix: str, size: int, **axes):
        return self.dim(self.fresh(prefix), size, **axes)

    def pick(self, ok=lambda p: True) -> Pos:
        return self.rng.choice([p for p in self.pool if ok(p)])

    def linear(self, x: Tensor, out, prefix: str = "W", **kwargs) -> Tensor:
        return self.g.linear(x, out if isinstance(out, tuple) else (out,), self.fresh(prefix), **kwargs)

    def act(self, x: Tensor, fn: str) -> Tensor:
        self.selecting |= fn in SELECTING
        return self.g.act(x, fn, self.fresh(fn))

    def norm(self, x: Tensor, **kwargs) -> Tensor:
        return self.g.norm(x, self.fresh("norm"), **kwargs)


# ----- pointwise blocks (positions kept) ---

def linear(net: Net):
    x = net.pick()
    return Pos(net.linear(x.t, net.d), x.n)


def activation(net: Net):
    x = net.pick()
    return Pos(net.act(x.t, net.rng.choice(SMOOTH + SELECTING)), x.n)


def normalise(net: Net):
    x = net.pick()
    kind = net.rng.choice(("rms", "l2", "layer"))
    return Pos(net.norm(x.t, kind=kind, gain=net.rng.random() < 0.5), x.n)


def affine(net: Net):
    """A bias, a gain, a free scale, an offset or a dropout."""
    x, g, name = net.pick(), net.g, net.fresh("aff")
    make = {"bias": lambda: g.bias(x.t, name), "gain": lambda: g.gain(x.t, name, (net.d,)),
            "scale": lambda: g.scale(x.t, None, name), "offset": lambda: g.offset(x.t, name, value=1.0),
            "dropout": lambda: g.dropout(x.t, 0.1, name)}
    return Pos(make[net.rng.choice(sorted(make))](), x.n)


def blocked(net: Net):
    """A constant zero, or a detached copy, of a tensor mixed back in (dead parameters upstream of it)."""
    x, g = net.pick(), net.g
    cut = g.zero(x.t, net.fresh("zero")) if net.rng.random() < 0.5 else g.stop_gradient(x.t, net.fresh("detach"))
    return Pos(g.add(net.linear(cut, net.d), net.pick(lambda p: p.n == x.n).t, net.fresh("sum")), x.n)


def rotary(net: Net):
    x = net.pick()
    return Pos(net.g.rope(x.t, net.fresh("rope"), net.d), x.n)


def partner(net: Net, x: Pos, same_count: bool = True) -> Pos:
    """Another tensor (a fresh map of ``x`` if none), never ``x``: ``lerp(x, x)`` ignores its weight."""
    others = [p for p in net.pool if p.t is not x.t and (p.n == x.n or not same_count)]
    return net.rng.choice(others) if others else Pos(net.linear(x.t, net.d), x.n)


def combine(net: Net):
    """Add, multiply or interpolate two tensors of equal position count."""
    x = net.pick()
    y = partner(net, x)
    g, name = net.g, net.fresh("comb")
    make = {"add": lambda: g.add(x.t, y.t, name), "mul": lambda: g.mul(x.t, y.t, name),
            "lerp": lambda: g.lerp(x.t, y.t, name, net.fresh("lerp_w"), dims=net.rng.choice(((), (net.d,))))}
    return Pos(make[net.rng.choice(sorted(make))](), x.n)


# ----- feature structure ---

def mixture(net: Net):
    """Sigmoid weights over copies (expanded, or each its own linear map) of a tensor, mixed away."""
    x, g = net.pick(), net.g
    copies = net.fresh_dim("copies", 3)
    weights = net.act(net.linear(x.t, copies), "sigmoid")
    values = (g.expand(x.t, (copies, net.d), net.fresh("expand"), new=(0,)) if net.rng.random() < 0.5
              else net.linear(x.t, (copies, net.d)))
    return Pos(g.mix(weights, values, copies, net.fresh("mix")), x.n)


def reduction(net: Net):
    """A feature mean or sum over the features of a tensor whose layout holds them on axis 2 (the builder needs it)."""
    x = net.pick(lambda p: (p.t.physical_layout or ())[2:3] == (net.d,))
    one = net.fresh_dim("one", 1)
    reduced = net.g.feature_reduce(x.t, net.d, one, net.fresh("reduce"), net.rng.choice(("mean", "sum")), (2,), True)
    return Pos(net.linear(reduced, net.d), x.n)


def feature_pieces(net: Net):
    """Two tensors concatenated along features, then a random feature range of the result."""
    x, g = net.pick(), net.g
    y = net.pick(lambda p: p.n == x.n)
    wide, half = net.fresh_dim("wide", 2 * D, width=1), net.fresh_dim("half", D, width=1)
    cat = g.concat([x.t, y.t], (wide,), net.fresh("cat"))
    low, high = net.rng.choice(((0.0, 0.5), (0.5, 1.0), (0.25, 0.75)))
    return Pos(net.linear(g.slice(cat, (half,), net.fresh("range"), select={0: (low, high)}), net.d), x.n)


def hyper_stream(net: Net):
    """Hyper-connections: streams of a tensor (distinct maps: identical streams make the doubly stochastic mixing a
    no-op), learned (sinkhorn) mixing, a branch, a collapse."""
    x, g = net.pick(), net.g
    n = net.fresh_dim("streams", 3)
    stream = g.stream(net.linear(x.t, (n, net.d)), net.fresh("hstream"), Mono.of(depth=1))
    xh = net.norm(stream, gain=False)

    def gate(dims):
        return g.bias(net.linear(xh, dims), net.fresh("S"), zero_init=False)

    read, write = net.act(gate((n,)), "sigmoid"), net.act(gate((n,)), "sigmoid")
    mixing = g.sinkhorn(gate((n, n)), n, n, net.fresh("B"), eps=0)
    branch = net.linear(net.act(net.linear(net.norm(g.mix(read, stream, n, net.fresh("read"))), net.d), "silu"), net.d)
    stream = g.hyper_residual(stream, mixing, write, branch, net.fresh("hres"))
    return Pos(net.norm(g.mix(net.act(net.linear(net.norm(stream, gain=False), (n,)), "sigmoid"), stream, n,
                             net.fresh("collapse"))), x.n)


def residual_stream(net: Net):
    """A residual stream (plain or normalised) of one or two branches, each normalised and read from the stream."""
    x, g = net.pick(), net.g
    stream = g.stream(x.t, net.fresh("stream"), Mono.of(depth=1))
    for _ in range(net.rng.choice((1, 2))):
        branch = net.linear(net.act(net.linear(net.norm(stream), net.d), net.rng.choice(SMOOTH)), net.d)
        normalized = net.rng.choice((None, "step"))
        stream = g.residual(stream, branch, net.fresh("res"), normalized=normalized)
        # a norm mapping the stream after the add (post-norm); a generator seeded by the state (sha512 of its repr, not
        # hash()), so the main draws and the other seeds' graphs stay
        if normalized is None and random.Random(repr(net.rng.getstate())).random() < 0.5:
            stream = g.stream_map(stream, net.norm(stream), net.fresh("map"))
    return Pos(stream, x.n)


def depth_stack(net: Net):
    """A block-attention-residual stack: reads (with and without a partial sum), a push, a final read."""
    x, g = net.pick(), net.g
    stack = g.depth_stack(x.t, net.fresh("stack"), depth=Mono.of(depth=1))
    partial = net.linear(net.norm(g.depth_read(stack, net.fresh("read"))), net.d)
    mid = net.norm(g.depth_read(stack, net.fresh("read"), partial=partial))
    partial = g.add(partial, net.linear(net.act(net.linear(mid, net.d), "gelu"), net.d), net.fresh("sum"))
    return Pos(g.depth_read(g.depth_push(stack, partial, net.fresh("push")), net.fresh("read")), x.n)


# ----- positions ---

def position_slice(net: Net):
    x = net.pick()
    start = net.rng.randrange(x.n)
    step = net.rng.choice((1, 2))
    index = slice(start, None, step) if net.rng.random() < 0.7 else slice(0, start + 1)
    count = len(range(*index.indices(x.n)))
    return Pos(net.g.slice(x.t, (net.d,), net.fresh("positions"), position_index=(1, index)), count)


def position_concat(net: Net):
    """Two tensors of any position counts, concatenated along positions."""
    x = net.pick()
    y = partner(net, x, same_count=False)
    return Pos(net.g.concat([x.t, y.t], (net.d,), net.fresh("stacked"), along="positions"), x.n + y.n)


def pooling(net: Net):
    """Softmax-weighted pooling over blocks of positions, plain or overlapped (doubled channels, halved by a concat)."""
    x, g = net.pick(lambda p: p.n >= BLOCK), net.g
    name = net.fresh("pooled")
    if net.rng.random() < 0.5:
        pooled = g.pool(x.t, net.linear(x.t, net.d), net.block, name, bias=net.rng.random() < 0.5)
    else:
        half = net.fresh_dim("half", D // 2, width=1)
        pooled = g.pool(x.t, net.linear(x.t, net.d), net.block, name, overlap=True, out=(half,))
        pooled = g.concat([pooled, pooled], (net.d,), net.fresh("full"))
    return Pos(pooled, x.n // BLOCK)


def has_reduction(t: Tensor) -> bool:
    return t.producer is not None and (t.producer.kind == "position_reduce"
                                       or any(map(has_reduction, t.producer.inputs)))


def reducible(t: Tensor) -> bool:
    """Whether ``t`` has a verified position axis and no position reduction upstream (the builder rejects a second)."""
    layout = t.physical_layout
    return layout is not None and isinstance(layout[1], Mono) and not has_reduction(t)


def position_reduction(net: Net):
    """The mean or sum over positions of a tensor the builder accepts."""
    x = net.pick(lambda p: reducible(p.t))
    operation = "mean" if net.rng.random() < 0.5 else "sum"
    return Pos(net.g.position_reduce(x.t, net.fresh(operation), keepdim=True, operation=operation), 1)


def short_convolution(net: Net):
    x = net.pick()
    return Pos(net.g.shortconv(x.t, net.fresh_dim("taps", 3), net.fresh("conv")), x.n)


# ----- attention ---

def projections(net: Net, queries: Tensor, keys: Tensor, grouped: bool = False, unit: bool = False,
                rotary: bool = False):
    """q, k, v of (heads, head_dim); with ``grouped`` the keys / values are expanded from fewer heads."""
    heads, hd = net.fresh_dim("heads", 2, width=1), net.fresh_dim("hd", D // 2)
    q = net.linear(queries, (heads, hd))
    if grouped:
        kv = net.fresh_dim("kv", 1, width=1)
        k, v = (net.g.expand(net.linear(keys, (kv, hd)), (heads, hd), net.fresh("shared"), new=()) for _ in "kv")
    else:
        k, v = net.linear(keys, (heads, hd)), net.linear(keys, (heads, hd))
    if unit:
        q, k = (net.norm(t, over=(hd,), kind="l2", gain=False) for t in (q, k))
    if rotary:
        q, k = (net.g.rope(t, net.fresh("rot"), hd) for t in (q, k))
    return q, k, v, heads, hd


def merged(net: Net, out: Tensor, heads, hd) -> Tensor:
    """The attended heads regrouped to the features and projected."""
    return net.linear(net.g.reshape(out, (net.d,), net.fresh("merge")), net.d)


def attention(net: Net):
    """Full attention (causal over equal position counts) or cross attention over any other tensor's positions, with a
    plain or sink softmax, optionally grouped keys / values, unit-norm and rotary queries / keys."""
    x = net.pick()
    other = net.pick() if net.rng.random() < 0.5 else x
    flags = {name: net.rng.random() < 0.5 for name in ("grouped", "unit", "rotary")}
    q, k, v, heads, hd = projections(net, x.t, other.t, **flags)
    scores = net.g.contract(q, k, over=hd, name=net.fresh("scores"))
    if net.rng.random() < 0.5:                  # a learned table read at the buckets min(|key - query|, 2)
        index = [[min(abs(key - query), 2) for key in range(other.n)] for query in range(x.n)]
        scores = net.g.score_bias(scores, net.fresh("score_bias"), net.fresh_dim("rows", 3), index,
                                  net.rng.choice(((), scores.dims[-1:])))
    mask = "causal" if other.n == x.n and net.rng.random() < 0.7 else "none"
    if net.rng.random() < 0.5:
        probs = net.g.softmax(scores, net.fresh("probs"), mask=mask)
    else:
        probs = net.g.sink_softmax(scores, net.fresh("probs"), sink=net.fresh("sink"), mask=mask)
    return Pos(merged(net, net.g.attend(probs, v, net.fresh("attended")), heads, hd), x.n)


def window_attention(net: Net):
    """Attention over a causal window of recent keys."""
    x = net.pick()
    q, k, v, heads, hd = projections(net, x.t, x.t, unit=True)
    near = net.g.keymask(net.g.contract(q, k, over=hd, name=net.fresh("near")), net.fresh("window"), "window",
                         count=net.rng.choice((2, 3)))
    probs = net.g.softmax(near, net.fresh("probs"), mask="none")
    return Pos(merged(net, net.g.attend(probs, v, net.fresh("attended")), heads, hd), x.n)


def blocks_attention(net: Net):
    """A joint softmax over a window of raw keys and the pooled keys of complete earlier blocks."""
    x, g = net.pick(lambda p: p.n >= BLOCK), net.g
    q, k, _, heads, hd = projections(net, x.t, x.t)
    pooled = g.pool(k, net.linear(x.t, (heads, hd)), net.block, net.fresh("pooled"))
    near = g.keymask(g.contract(q, k, over=hd, name=net.fresh("near")), net.fresh("window"), "window", count=3)
    far = g.keymask(g.contract(q, pooled, over=hd, name=net.fresh("far")), net.fresh("blocks"), "blocks",
                    block=net.block)
    probs = g.softmax(g.concat([near, far], (heads,), net.fresh("scores"), along="positions"), net.fresh("probs"),
                      mask="none")
    values = g.concat([k, pooled], (heads, hd), net.fresh("values"), along="positions")
    return Pos(merged(net, g.attend(probs, values, net.fresh("attended")), heads, hd), x.n)


def topk_attention(net: Net):
    """Window attention plus the top blocks an indexer (on the detached tensor) selects."""
    x, g = net.pick(lambda p: p.n >= BLOCK), net.g
    q, kv, _, heads, hd = projections(net, x.t, x.t)
    pooled = g.pool(kv, net.linear(x.t, (heads, hd)), net.block, net.fresh("pooled"))
    near = g.keymask(g.contract(q, kv, over=hd, name=net.fresh("near")), net.fresh("window"), "window", count=3)
    index, detached = net.fresh_dim("index", D), g.stop_gradient(x.t, net.fresh("detached"))
    qi = net.norm(net.linear(detached, index), gain=False)
    ki = net.norm(g.pool(net.linear(detached, index), net.linear(detached, index), net.block, net.fresh("ipooled"),
                         bias=False), gain=False)
    selector = g.keymask(g.contract(qi, ki, over=index, name=net.fresh("index")), net.fresh("selector"), "blocks",
                         block=net.block)
    far = g.keymask(g.contract(q, pooled, over=hd, name=net.fresh("far")), net.fresh("topk"), "topk",
                    selector=selector, count=1)
    probs = g.softmax(g.concat([near, far], (heads,), net.fresh("scores"), along="positions"), net.fresh("probs"),
                      mask="none")
    values = g.concat([kv, pooled], (heads, hd), net.fresh("values"), along="positions")
    net.selecting = True
    return Pos(merged(net, g.attend(probs, values, net.fresh("attended")), heads, hd), x.n)


def delta_rule(net: Net):
    """The gated delta-rule scan with optional decay (per channel or head), write strength and erasure."""
    x, g = net.pick(), net.g
    heads, dk, hv = net.fresh_dim("heads", 2), net.fresh_dim("dk", D), net.fresh_dim("hv", 2 * D)
    q, k, v = (net.linear(x.t, (heads, dk)) for _ in "qkv")
    decay = net.rng.choice((None, (heads, dk), (heads,)))
    decay = None if decay is None else net.act(net.linear(x.t, decay), "sigmoid")
    beta = net.act(net.linear(x.t, (heads,)), "sigmoid") if net.rng.random() < 0.5 else None
    o = g.delta_rule(q, k, v, decay, beta, net.fresh("scan"), erase=net.rng.random() < 0.5)
    return Pos(net.linear(g.reshape(o, (hv,), net.fresh("merge")), net.d), x.n)


def experts(net: Net):
    """Top-k routing over gated experts (broadcast and batched groups) with sigmoid, softplus or softmax scores."""
    x, g = net.pick(), net.g
    members, top, ff = net.fresh_dim("experts", 4), net.fresh_dim("top", 2), net.fresh_dim("ff", D)
    logits, router = net.linear(x.t, members), net.rng.choice(("sigmoid", "softplus", "softmax"))
    scores = g.feature_softmax(logits, members, net.fresh("probs")) if router == "softmax" else net.act(logits, router)
    gate = net.act(g.grouped(x.t, members, ff, net.fresh("W_gate")), "silu")
    up = g.grouped(x.t, members, ff, net.fresh("W_up"))
    down = g.grouped(g.mul(gate, up, net.fresh("glu")), members, net.d, net.fresh("W_down"))
    net.selecting = True
    return Pos(g.route(scores, down, members, top, net.fresh("routed"), normalize=net.rng.random() < 0.5), x.n)


# ----- spatial layouts ---

def image(net: Net, x: Pos):
    """The positions read physically as a (2, n / 2) image of the features."""
    tile = net.g.reshape(x.t, x.t.dims, net.fresh("image"))
    tile.producer.attrs.update(physical_shape=("batch", net.d, 2, x.n // 2), source_batch_axis=0)
    return tile


def tokens(net: Net, grid: Tensor, shape: tuple[int, int]) -> Tensor:
    """A (batch, d, h, w) grid read physically as h * w positions of d features."""
    out = net.g.reshape(grid, grid.dims, net.fresh("tokens"))
    out.producer.attrs.update(physical_shape=("batch", shape[0] * shape[1], net.d), source_batch_axis=0)
    return out


def spatial_pooling(net: Net):
    x = net.pick(lambda p: p.n % 2 == 0 and p.n >= 4)
    kind = net.rng.choice(("avg", "max"))
    net.selecting |= kind == "max"
    pooled = net.g.spatial_pool(image(net, x), net.fresh("spatial_pool"), {"kind": kind, "kernel_size": 2,
                                "stride": 1}, input_sizes=(BATCH, D, 2, x.n // 2))
    return Pos(tokens(net, pooled, (1, x.n // 2 - 1)), x.n // 2 - 1)


def spatial_transform(net: Net):
    """Nearest-neighbour upsampling, then a crop / pad with a constant, then a cyclic roll."""
    x = net.pick(lambda p: p.n % 2 == 0 and p.n >= 2)
    g, (h, w) = net.g, (2, x.n // 2)
    scale = net.rng.choice(((1, 2), (2, 1), (2, 2)))
    up = g.spatial_transform(image(net, x), net.fresh("upsample"), ("interpolate", scale),
                             input_shape=("batch", net.d, h, w), input_sizes=(BATCH, D, h, w))
    h, w = h * scale[0], w * scale[1]
    left, right, top, bottom = net.rng.choice(((-1, 1, 0, 1), (0, 1, 1, 0), (1, 0, -1, 0)))
    out = g.spatial_transform(up, net.fresh("crop_pad"), ("pad", (left, right, top, bottom), 0.25),
                              input_shape=("batch", net.d, h, w), input_sizes=(BATCH, D, h, w))
    h, w = h + top + bottom, w + left + right
    out = g.spatial_transform(out, net.fresh("roll"), ("roll", (1, -1), (2, 3)), input_shape=("batch", net.d, h, w),
                              input_sizes=(BATCH, D, h, w))
    return Pos(tokens(net, out, (h, w)), h * w)


def unfolding(net: Net):
    """The 2x2 windows of the image, one position per window (the taps and features read by a linear map)."""
    x = net.pick(lambda p: p.n % 2 == 0 and p.n >= 4)
    taps = net.fresh_dim("taps", 4)
    windows = net.g.unfold(image(net, x), (net.d, taps), net.fresh("unfold"), {
        "kind": "spatial", "kernel_size": (2, 2), "dilation": (1, 1), "padding": (0, 0), "stride": (1, 1),
        "split_taps": True})
    positions = net.g.reshape(windows, windows.dims, net.fresh("windows"), order=(0, 3, 1, 2))
    return Pos(net.linear(positions, net.d), x.n // 2 - 1)


def scan(net: Net):
    """A prefix sum, or a prefix product of a sigmoid's bounded factors, along the positions; its input is at times
    padded with exact zeros before or after (a sum over leading zeros is zero, a product is zero after a zero)."""
    x, g = net.pick(lambda p: p.t.physical_layout is not None), net.g
    prod = net.rng.random() < 0.5
    t, n = (net.act(x.t, "sigmoid") if prod else x.t), x.n
    if net.rng.random() < 0.5:
        pad = net.pick(lambda p: p.t.physical_layout is not None)
        zeros = g.zero(pad.t, net.fresh("zeros"))
        parts = [zeros, t] if net.rng.random() < 0.5 else [t, zeros]
        t, n = g.concat(parts, (net.d,), net.fresh("padded"), along="positions"), n + pad.n
    return Pos(g.scan(t, net.fresh("cumprod" if prod else "cumsum"), "prod" if prod else "sum", 1), n)


BLOCKS = [linear, activation, normalise, affine, blocked, rotary, combine, mixture, reduction, feature_pieces,
          hyper_stream, residual_stream, depth_stack, position_slice, position_concat, pooling, position_reduction,
          short_convolution, attention, window_attention, blocks_attention, topk_attention, delta_rule, experts,
          spatial_pooling, spatial_transform, unfolding, scan]


def random_graph(seed: int):
    """(graph, sizes, whether a value-selecting op was drawn) of the seed's random DAG."""
    net = Net(seed)
    for step in range(net.rng.randint(8, 14)):
        block = BLOCKS[seed % len(BLOCKS)] if step == 0 else net.rng.choice(BLOCKS)
        net.pool.append(block(net))
    read = net.rng.sample(net.pool, net.rng.randint(1, 3))
    out = net.dim("out", 3)
    for x in read:
        if x.n > 1 and net.rng.random() < 0.4:
            tail = slice(net.rng.randrange(x.n), None)
            x = Pos(net.g.slice(x.t, (net.d,), net.fresh("tail"), position_index=(1, tail)), x.n)
        net.g.loss(net.linear(x.t, out, "W_out"))
    return net.g, net.sizes, net.selecting


@pytest.mark.parametrize("seed", SEEDS)
def test_random_graph_demand_matches_autograd(seed, checked_kinds):
    graph, sizes, selecting = random_graph(seed)
    seen = set()
    check(graph, seed, not selecting, seen=seen, sizes=sizes, seq=SEQ)
    checked_kinds[seed] = seen


def test_every_kind_generated(checked_kinds):
    seen = set()
    for seed in SEEDS:
        if seed in checked_kinds:
            seen.update(checked_kinds[seed])
        else:
            graph, sizes, _ = random_graph(seed)
            seen.update(kinds(graph, sizes=sizes, seq=SEQ))
    assert seen == KINDS, sorted(KINDS - seen)

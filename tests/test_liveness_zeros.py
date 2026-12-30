"""Structural constants (`Primitive.constants`) through every op that declares them: an exact zero entering the op
must make exactly the dependent parameters dead, checked against autograd. Plus the copy guard of the gather rules."""
import copy
import os
from typing import NamedTuple

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "-1")

import pytest
import torch

from tensor_engine.errors import DerivationError
from tensor_engine.exponents import Mono
from tensor_engine.graph import Graph, Tensor
from tensor_engine.primitives.dependence import copies
from tensor_engine.liveness import liveness
from tensor_engine.onset import zero_at_init
from tests.test_liveness import BATCH, autograd_support, check, conv_graph, generic_model, random_roots, rounding

pytestmark = pytest.mark.usefixtures("one_thread")

SEQ, D, BLOCK = 6, 4, 2


class Pos(NamedTuple):
    t: Tensor
    n: int                                  # positions


class Net:
    """The graph under construction: the pool of position-feature tensors, and fresh names / dims."""

    def __init__(self):
        self.g, self.sizes, self.count = Graph(), {}, 0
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

    def linear(self, x: Tensor, out, prefix: str = "W", **kwargs) -> Tensor:
        return self.g.linear(x, out if isinstance(out, tuple) else (out,), self.fresh(prefix), **kwargs)

    def act(self, x: Tensor, fn: str) -> Tensor:
        return self.g.act(x, fn, self.fresh(fn))

    def norm(self, x: Tensor, **kwargs) -> Tensor:
        return self.g.norm(x, self.fresh("norm"), **kwargs)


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


def zero_into(make):
    """``make(net, zero, x)``: an op reading an exact zero (and the live input ``x``), read out by the loss."""
    net = Net()
    x = net.pool[0].t
    out = make(net, net.g.zero(x, "z"), x)
    net.g.loss(net.linear(out, net.dim("out", 3), "W_out"))
    return net.g, net.sizes


def attention(n, q, k, v):
    heads, hd = n.fresh_dim("heads", 2, width=1), n.fresh_dim("hd", D // 2)
    scores = n.g.contract(n.linear(q, (heads, hd)), n.linear(k, (heads, hd)), over=hd, name="scores")
    out = n.g.attend(n.g.softmax(scores, "probs", mask="causal"), n.linear(v, (heads, hd)), "attended")
    return n.g.reshape(out, (n.d,), "merged")


def hyper(which):
    def make(n, z, x):
        g, streams = n.g, n.fresh_dim("streams", 3)
        stream = g.stream(n.linear(x, (streams, n.d)), "stream", Mono.of(depth=1))
        gate = lambda dims: g.bias(n.linear(n.norm(stream, gain=False), dims), n.fresh("S"), zero_init=False)
        write, mixing = n.act(gate((streams,)), "sigmoid"), g.sinkhorn(gate((streams, streams)), streams, streams, "B")
        branch = n.linear(z if which == "branch" else x, n.d)
        out = g.hyper_residual(stream, mixing, write, branch, "hyper")
        return g.mix(n.act(n.linear(x, (streams,)), "sigmoid"), out, streams, "collapse")
    return make


def delta(slot):
    def make(n, z, x):
        heads, dk, hv = n.fresh_dim("heads", 2), n.fresh_dim("dk", D), n.fresh_dim("hv", 2 * D)
        q, k, v = (n.linear(z if c == slot else x, (heads, dk)) for c in "qkv")
        return n.g.reshape(n.g.delta_rule(q, k, v, None, None, "scan"), (hv,), "flat")
    return make


def single_score(n, z, x):
    """Normalised routing over one learned score and constant-zero others: every selected set's weights are 0 or the
    constant 1, so the router never reaches the loss."""
    experts, top, live, rest = (n.fresh_dim(name, size) for name, size in (("experts", 4), ("top", 2), ("live", 1),
                                                                             ("rest", 3)))
    scores = n.g.concat([n.act(n.linear(x, live, "W_router"), "sigmoid"), n.g.zero(n.linear(x, rest), "silent")],
                        (experts,), "s")
    return n.g.route(scores, n.g.grouped(x, experts, n.d, "W_experts"), experts, top, "routed")


def routed(scores_zero: bool):
    def make(n, z, x):
        experts, top = n.fresh_dim("experts", 4), n.fresh_dim("top", 2)
        # a normalised route's sum of selected scores is nonzero only for scores certified positive (`entry_floor`)
        scores = n.act(n.linear(z if scores_zero else x, experts), "sigmoid" if scores_zero else "bounded_decay")
        scores = n.g.zero(scores, "zero_scores") if scores_zero else scores
        values = n.g.grouped(x if scores_zero else z, experts, n.d, "W_experts")
        return n.g.route(scores, values, experts, top, "routed", normalize=not scores_zero)    # no 0 / 0
    return make


CASES = {       # name -> (make, every op analytic)
    "shortconv": (lambda n, z, x: n.g.shortconv(z, n.fresh_dim("taps", 3), "conv"), True),
    "feature_reduce": (lambda n, z, x: n.linear(n.g.feature_reduce(z, n.d, n.fresh_dim("one", 1), "reduce", "mean",
                                                                   (2,), True), n.d), True),
    "rope": (lambda n, z, x: n.g.rope(z, "rotated", n.d), True),
    "mix_values": (lambda n, z, x: n.g.mix(n.act(n.linear(x, (c := n.fresh_dim("c", 3),)), "sigmoid"),
                                           n.g.expand(z, (c, n.d), "copies", new=(0,)), c, "mixed"), True),
    "mix_weights": (lambda n, z, x: n.g.mix(n.g.zero(n.linear(x, (c := n.fresh_dim("c", 3),)), "zero_w"),
                                            n.g.expand(x, (c, n.d), "copies", new=(0,)), c, "mixed"), True),
    "pool_values": (lambda n, z, x: n.g.pool(z, n.linear(x, n.d), n.block, "pooled"), True),
    "grouped": (lambda n, z, x: n.g.mix(n.act(n.linear(x, (e := n.fresh_dim("e", 3),)), "sigmoid"),
                                        n.g.grouped(z, e, n.d, "W_g"), e, "mixed"), True),
    "route_values": (routed(False), False),
    "route_scores": (routed(True), False),
    "attention_q": (lambda n, z, x: attention(n, z, x, x), True),
    "attention_v": (lambda n, z, x: attention(n, x, x, z), True),
    "hyper_branch": (hyper("branch"), True),
    "depth_read_stack": (lambda n, z, x: n.g.depth_read(n.g.depth_stack(z, "stack", depth=Mono.of(depth=1)), "read",
                                                        partial=n.linear(z, n.d)), True),
    "delta_v": (delta("v"), True),
    "delta_q": (delta("q"), True),
    "sinkhorn_1x1": (lambda n, z, x: n.g.sinkhorn(n.linear(x, ((r := n.fresh_dim("r", 1)), (c := n.fresh_dim("k", 1)))),
                                                  r, c, "assigned"), True),
}


@pytest.mark.parametrize("name", sorted(CASES))
def test_zero_through_op(name):
    make, exact = CASES[name]
    graph, sizes = zero_into(make)
    check(graph, 0, exact, sizes=sizes, seq=SEQ)


def test_an_average_pool_of_a_zero_is_refused():
    """Its divisor counts the window's in-range taps, not proven nonzero: 0 or 0 / 0, neither evaluated nor certified."""
    graph, _ = zero_into(lambda n, z, x: tokens(n, n.g.spatial_pool(
        image(n, n.pool[0]._replace(t=z)), "pooled", {"kind": "avg", "kernel_size": 2, "stride": 1},
        input_sizes=(BATCH, D, 2, SEQ // 2)), (1, SEQ // 2 - 1)))
    with pytest.raises(DerivationError, match="pooled: computed from constants at init"):
        zero_at_init(graph)


def test_single_score_route_weights_are_a_cancellation_read_live():
    """The router of `single_score` reaches the loss only through s / s = 1: its gradient is a cancellation, which
    autograd leaves as a rounding residue (a full-size step under a scale-invariant update), so it is live, not dead."""
    graph, sizes = zero_into(single_score)
    model, inputs = generic_model(graph, 0, sizes=sizes, seq=SEQ)
    roots = random_roots(model, inputs, 0)
    live = liveness(model, inputs=inputs, roots=roots)
    _, grads = autograd_support(model, inputs, roots, 0)
    (router,) = [key for key in live.params if key.startswith("W_router")]
    bound = rounding(model, copy.deepcopy(model).float(), inputs, roots, 0, grads)
    assert live.params[router].all() and grads[router].abs().max() <= bound


@pytest.mark.parametrize("rank", [1, 2])
@pytest.mark.parametrize("groups, mode", [(1, "zeros"), (2, "zeros"), (1, "reflect")])
def test_zero_rows_through_convolution(groups, mode, rank):
    """Output pixels whose every window entry is an exact zero are exact zeros (padding or not)."""
    check(conv_graph(groups, mode, zero_rows=True, rank=rank), 0, True, seq=9)


@pytest.mark.parametrize("combine", [lambda xs: (xs[0][:4] + xs[0][2:6]) / 2, lambda xs: xs[0][:4] - xs[0][1:5],
                                     lambda xs: xs[0][:4] * 2])
def test_copies_rejects_combining_maps(combine):
    with pytest.raises(ValueError, match="does not copy its entries"):
        copies(combine, [(8,)])


def test_copies_decodes_a_concatenation():
    index, inserted = copies(lambda xs: torch.cat([xs[0][1:], torch.zeros(1, dtype=xs[0].dtype), xs[1]]), [(3,), (2,)])
    assert index[0].tolist() == [1, 2, -1, -1, -1] and index[1].tolist() == [-1, -1, -1, 0, 1]
    assert inserted.isnan().tolist() == [True, True, False, True, True] and inserted[2] == 0

"""A depth stack read at a zero query is its state (start + entries, a residual stream) over n: one-layer Block AttnRes
derives the coefficients of the pre-norm network it equals up to the reads' 1/n, and a norm reading such a read
vanishes along depth only up to its stated eps crossover."""
import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from tensor_engine import ADAM, MultiplierFree, derive_for, parameterize, trace
from tensor_engine.exponents import Mono
from tensor_engine.graph import Graph
from tensor_engine.primitives.depth_push import depth_push
from tensor_engine.primitives.depth_read import depth_read
from tensor_engine.primitives.depth_stack import depth_stack

VOCAB, SEQ = 64, 8


class MLP(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.w1, self.w2 = nn.Linear(d, 2 * d, bias=False), nn.Linear(2 * d, d, bias=False)

    def forward(self, z):
        return self.w2(F.silu(self.w1(z)))


class Block(nn.Module):
    def __init__(self, d, attnres):
        super().__init__()
        self.attnres, self.norm, self.mlp = attnres, nn.RMSNorm(d), MLP(d)
        self.query = nn.Parameter(torch.zeros(d)) if attnres else None

    def forward(self, x):
        if self.attnres:
            return depth_push(x, self.mlp(self.norm(depth_read(x, self.query))))
        return x + self.mlp(self.norm(x))


class Net(nn.Module):
    """Pre-norm MLP blocks on a residual stream, or the same blocks on a depth stack read at zero queries."""

    def __init__(self, width, depth, attnres):
        super().__init__()
        self.attnres = attnres
        self.embed = nn.Embedding(VOCAB, width)
        self.blocks = nn.ModuleList(Block(width, attnres) for _ in range(depth))
        self.query = nn.Parameter(torch.zeros(width)) if attnres else None
        self.norm, self.head = nn.RMSNorm(width), nn.Linear(width, VOCAB, bias=False)

    def forward(self, idx):
        x = self.embed(idx)
        x = depth_stack(x) if self.attnres else x
        for block in self.blocks:
            x = block(x)
        return self.head(self.norm(depth_read(x, self.query) if self.attnres else x))


def _rules(attnres):
    torch.manual_seed(0)
    traced = trace(lambda width, depth: Net(width, depth, attnres), lambda m: (torch.randint(0, VOCAB, (2, SEQ)),),
                   None, {"idx": "BT"}, axes={"width": (32, 64), "depth": (1, 2)})
    d = derive_for(traced.graph, ADAM)
    assert not d.unresolved, d.unresolved
    return parameterize(d, ADAM, MultiplierFree())


def test_attnres_derives_the_coefficients_of_its_prenorm_twin():
    """Every parameter the two networks share (all but the zero-init queries) gets the same init and lr, the branch
    outputs' depth factor included: what the reads' 1/n changes is removed by the norms after them."""
    stack, stream = _rules(True), _rules(False)
    shared = sorted(stream.keys() & stack.keys())
    assert len(shared) == len(stream), sorted(stream.keys() - stack.keys())
    for name in shared:
        assert (stack[name].init_std, stack[name].lr) == (stream[name].init_std, stream[name].lr), name


def _faded_read(eps: float) -> Graph:
    """embed -> depth stack -> one pushed block -> a zero-query read (L^-1 at a fixed embedding) -> norm(eps) -> loss."""
    g = Graph()
    vocab, d = g.dim("vocab"), g.dim("d_model", width=1)
    stack = g.depth_stack(g.linear(g.input("tokens", vocab), d, "embed"), "stack", depth=Mono.of(depth=1))
    block = g.linear(g.norm(g.depth_read(stack, "read_in"), "ln_in", eps=eps), d, "W")
    stack = g.depth_push(stack, block, "push")
    g.loss(g.linear(g.norm(g.depth_read(stack, "read_out"), "ln_out", eps=eps), vocab, "unembed"))
    return g


@pytest.mark.parametrize("eps", [1e-6, 0.0], ids=["eps", "no-eps"])
def test_a_norm_reading_a_vanishing_read_is_degenerate_only_without_a_stated_eps_crossover(eps):
    """With an eps its crossover along depth is stated and the read is nondegenerate below it; with eps = 0 nothing
    states where the read fades, and it stays reported degenerate (the negative control)."""
    d = derive_for(_faded_read(eps), ADAM)
    assert d.forward["read_out"] == Mono.of(depth=-1)
    crossed = {op for op, axis in d.eps_crossovers() if axis == "depth"}
    degenerate = [issue for issue in d.unresolved if issue.startswith("degenerate")]
    if eps:
        assert {"ln_in", "ln_out"} <= crossed and not degenerate
    else:
        assert not crossed and any("ln_out" in issue for issue in degenerate)

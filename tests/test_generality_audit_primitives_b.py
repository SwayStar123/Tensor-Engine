"""Generality audit 2, primitives_b, ids GA2-Q-n: strict xfails asserting the general behaviour."""
import numpy as np
import pytest
import torch

from tensor_engine import ADAM, Graph, Mono, derive_for
from tensor_engine.graph import Count, Reduction
from tensor_engine.onset import cancelled
from tensor_engine.primitives.pool import conformance_graph, pool

DT = torch.float64


@pytest.mark.xfail(strict=True, raises=AssertionError,
                   reason="GA2-Q-1: the gradient before a pool is read compression^-1 too small")
def test_pool_upstream_gradient_does_not_shrink_with_the_block():
    """With a mean loss over the T / r pooled outputs, every one of W_v's T uses carries g / T: its gradient is compression^0."""
    def gradient_rms(r: int) -> float:
        torch.manual_seed(0)
        batch, seq, feats, width = 64, 32, 8, 16
        x = torch.randn(batch, seq, feats, dtype=DT)
        w_v = torch.randn(feats, width, dtype=DT, requires_grad=True)
        readout = torch.randn(width, dtype=DT)
        v = x @ w_v
        out = pool(v, torch.zeros_like(v), r)                   # zero logits: the conformance graph's uniform pooling
        return torch.autograd.grad((out @ readout).mean(), w_v)[0].square().mean().sqrt().item()

    assert np.allclose([gradient_rms(r) for r in (2, 4, 8)], gradient_rms(1), rtol=1e-9)   # executed: compression^0
    control = Graph()                                           # the same chain without the pool
    d = control.dim("d", width=1)
    h = control.linear(control.input("x", control.dim("feats"), encoding="dense"), d, "W_in")
    control.loss(control.linear(control.linear(h, d, "W_v"), control.dim("classes"), "W_out"))
    expected = derive_for(control, ADAM).params["W_v"].grad
    assert derive_for(conformance_graph(), ADAM).params["W_v"].grad == expected   # today: times compression^-1


@pytest.mark.xfail(strict=True, raises=ValueError,
                   reason="GA2-Q-2: a mean over a growing position axis with upstream parameters is refused")
def test_a_mean_pooled_readout_over_a_growing_sequence_derives():
    """A mean-pooled classifier over a growing sequence (ViT / BERT) derives."""
    g = Graph(seq=Mono.of(seq=1), positions=Mono.of(seq=1))
    d = g.dim("d", width=1)
    h = g.act(g.linear(g.input("x", g.dim("in"), encoding="dense"), d, "W_in"), "relu", "h")
    g.loss(g.linear(g.position_reduce(h, "pooled", keepdim=True), g.dim("out"), "W_out"))
    assert derive_for(g, ADAM).issues == []


def _mixed(batch_statistics: bool, doubled: bool) -> Graph:
    """mix = (sum_i w_i) v, a per-position factor (n copies of v = x W_v weighted by w = x W_w), optionally times a fixed
    multiplier (executed as 2), then a LayerNorm per position or over (batch, positions) (BatchNorm)."""
    g = Graph(seq=Mono.of(seq=1))
    n, d = g.dim("n", base_size=2), g.dim("d", width=1)
    x = g.input("x", g.dim("in"), encoding="dense")
    m = g.mix(g.linear(x, n, "W_w"), g.expand(g.linear(x, d, "W_v"), (n, d), "copies", new=(0,)), n, "mixed")
    if doubled:
        m = g.scale(m, Mono(), "doubled")
    over = (Reduction.of(g, (Count(Mono.of(batch=1), "batch"), Count(g.seq)), "nrm", ((0, 1), 3))
            if batch_statistics else None)
    g.loss(g.linear(g.norm(m, "nrm", kind="layer", over=over), g.dim("out"), "W_out"))
    return g


def _executed_w_w_gradient(batch_statistics: bool) -> float:
    """|dL/dW_w| of `_mixed`'s function executed in float64 (eps 1e-12)."""
    torch.manual_seed(0)
    batch, seq, feats, n, d = 8, 6, 5, 2, 16
    x = torch.randn(batch, seq, feats, dtype=DT)
    w_w = torch.randn(feats, n, dtype=DT, requires_grad=True)
    v = x @ torch.randn(feats, d, dtype=DT)
    m = 2.0 * (x @ w_w).sum(-1, keepdim=True) * v
    axes = (0, 1) if batch_statistics else (-1,)
    centred = m - m.mean(axes, keepdim=True)
    y = centred / (centred.square().mean(axes, keepdim=True) + 1e-12).sqrt()
    loss = (y * torch.randn(batch, seq, d, dtype=DT)).sum()       # a readout varying over positions
    return torch.autograd.grad(loss, w_w)[0].abs().max().item()


@pytest.mark.xfail(strict=True, raises=AssertionError,
                   reason="GA2-Q-3: BatchNorm statistics are declared per-position SCALE invariant, so W_w reads gradient-free")
def test_batch_statistics_are_not_per_position_scale_invariant():
    """BatchNorm's statistic spans positions, so the factor (sum_i w_i) does not cancel (executed gradient O(1)); under LayerNorm it does."""
    assert _executed_w_w_gradient(batch_statistics=False) < 1e-6
    assert _executed_w_w_gradient(batch_statistics=True) > 1e-2
    assert "W_w" in cancelled(_mixed(batch_statistics=False, doubled=False))   # per position: cancels
    assert "W_w" not in cancelled(_mixed(batch_statistics=True, doubled=False))


@pytest.mark.xfail(strict=True, raises=AssertionError,
                   reason="GA2-Q-4: SCALE invariance does not pass through a fixed multiplier, so W_w gets an lr")
def test_scale_invariance_passes_through_a_fixed_multiplier():
    """2 (sum_i w_i) v before a per-position LayerNorm is still a per-position rescaling, so W_w cancels (executed in Q-3)."""
    assert "W_w" in cancelled(_mixed(batch_statistics=False, doubled=True))

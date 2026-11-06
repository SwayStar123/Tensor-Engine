"""Generality audit 2, area primitives_b (findings Q-*): xfail demonstrations of the must-fix findings.

Each test asserts the general (correct) behaviour and fails today for the reason in its marker.
"""
import numpy as np
import pytest
import torch

from tensor_engine import ADAM, Graph, Mono, derive_for
from tensor_engine.graph import Count, Reduction
from tensor_engine.onset import cancelled

DT = torch.float64


@pytest.mark.xfail(strict=True, raises=AssertionError, reason="GA2-Q-1: a parameter before a pool has its gradient read r^-1 too small along "
                                       "compression (the loss's T / r positions are not carried)")
def test_pool_upstream_gradient_does_not_shrink_with_the_block():
    """Theory: with a mean loss over the T / r pooled outputs, dL/dout = (r / T) g and each value entry gets the weight
    1 / r of it, so every one of W_v's T uses carries g / T whatever r: W_v's gradient is compression^0."""
    from tensor_engine.primitives.pool import conformance_graph, pool

    def gradient_rms(r: int) -> float:
        torch.manual_seed(0)
        batch, seq, feats, width = 64, 32, 8, 16
        x = torch.randn(batch, seq, feats, dtype=DT)
        w_v = torch.randn(feats, width, dtype=DT, requires_grad=True)
        readout = torch.randn(width, dtype=DT)
        v = x @ w_v
        out = pool(v, torch.zeros_like(v), r)                   # zero logits: the conformance graph's uniform pooling
        return torch.autograd.grad((out @ readout).mean(), w_v)[0].square().mean().sqrt().item()

    ratios = (1, 2, 4, 8)
    slope = np.polyfit(np.log(ratios), np.log([gradient_rms(r) for r in ratios]), 1)[0]
    assert abs(slope) < 0.1                                     # the executed gradient: compression^0
    control = Graph()                                           # the same chain without the pool
    d = control.dim("d", width=1)
    h = control.linear(control.input("x", control.dim("feats"), encoding="dense"), d, "W_in")
    control.loss(control.linear(control.linear(h, d, "W_v"), control.dim("classes"), "W_out"))
    expected = derive_for(control, ADAM).params["W_v"].grad
    assert derive_for(conformance_graph(), ADAM).params["W_v"].grad == expected   # today: times compression^-1


@pytest.mark.xfail(strict=True, raises=ValueError,
                   reason="GA2-Q-2: a mean over a growing position axis with a trainable parameter upstream is refused "
                          "(parameter-gradient position counts are not represented)")
def test_a_mean_pooled_readout_over_a_growing_sequence_derives():
    """A mean-pooled classifier over a growing sequence (ViT / BERT mean pooling): the derivation should exist."""
    g = Graph(seq=Mono.of(seq=1), positions=Mono.of(seq=1))
    d = g.dim("d", width=1)
    h = g.act(g.linear(g.input("x", g.dim("in"), encoding="dense"), d, "W_in"), "relu", "h")
    g.loss(g.linear(g.position_reduce(h, "pooled", keepdim=True), g.dim("out"), "W_out"))
    assert derive_for(g, ADAM).issues == []


def _mixed(batch_statistics: bool, doubled: bool) -> Graph:
    """Weights w = x W_w mixing n identical copies of v = x W_v (`expand`): mix = (sum_i w_i) v, a per-position factor;
    optionally times a fixed O(1) multiplier (`scale`; executed as 2), then a LayerNorm per position or over (batch, positions) (BatchNorm)."""
    g = Graph(seq=Mono.of(seq=1))
    n, d = g.dim("n", base_size=2), g.dim("d", width=1)
    x = g.input("x", g.dim("in"), encoding="dense")
    m = g.mix(g.linear(x, n, "W_w"), g.expand(g.linear(x, d, "W_v"), (n, d), "copies"), n, "mixed")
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


@pytest.mark.xfail(strict=True, raises=AssertionError, reason="GA2-Q-3: Norm declares per-position SCALE invariance also for statistics over "
                                       "batch / positions (BatchNorm), so W_w is read as gradient-free")
def test_batch_statistics_are_not_per_position_scale_invariant():
    """Theory: BatchNorm's statistic spans positions, so a per-position factor (sum_i w_i) does not cancel and W_w's
    gradient is not zero (the executed one is O(1)); per position (LayerNorm) it cancels exactly. Checks `cancelled` only."""
    assert _executed_w_w_gradient(batch_statistics=False) < 1e-6
    assert _executed_w_w_gradient(batch_statistics=True) > 1e-2
    assert "W_w" in cancelled(_mixed(batch_statistics=False, doubled=False))   # per position: cancels
    assert "W_w" not in cancelled(_mixed(batch_statistics=True, doubled=False))


@pytest.mark.xfail(strict=True, raises=AssertionError, reason="GA2-Q-4: SCALE invariance does not pass through a degree-1 position-wise op "
                                       "(here a fixed multiplier), so a gradient-free W_w gets an lr silently")
def test_scale_invariance_passes_through_a_fixed_multiplier():
    """Theory: 2 (sum_i w_i) v before a per-position LayerNorm is still a per-position rescaling, so W_w's gradient is
    identically zero, as without the multiplier (the executed gradient < 1e-6 is asserted in the Q-3 test)."""
    assert "W_w" in cancelled(_mixed(batch_statistics=False, doubled=True))

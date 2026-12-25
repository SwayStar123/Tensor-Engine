"""Generality audit 2, primitives_b, ids GA2-Q-n: strict xfails asserting the general behaviour."""
from tensor_engine.objectives import CROSS_ENTROPY
import numpy as np
import pytest
import torch

from tensor_engine import ADAM, Graph, Mono, derive_for
from tensor_engine.errors import DerivationError
from tensor_engine.graph import Count, Reduction
from tensor_engine.onset import cancelled
from tensor_engine.primitives.pool import conformance_graph, pool

DT = torch.float64


BATCH, SEQ, FEATS, WIDTH = 64, 32, 8, 16


def _executed_gradients(r: int, joined: bool) -> dict[str, torch.Tensor]:
    """dL/dW of `_pooled_graph`'s function in float64 (zero logits: uniform pooling), L the mean over the loss's
    positions of a fixed readout: the T / r pooled ones, or (``joined``) those and T more of a second map."""
    torch.manual_seed(0)
    x = torch.randn(BATCH, SEQ, FEATS, dtype=DT)
    w = {name: torch.randn(FEATS if name != "W_post" else WIDTH, WIDTH, dtype=DT, requires_grad=True)
         for name in ("W_v", "W_post", "W_full")}
    out = pool(x @ w["W_v"], torch.zeros(BATCH, SEQ, WIDTH, dtype=DT), r) @ w["W_post"]
    if joined:
        out = torch.cat([out, x @ w["W_full"]], dim=1)
    loss = (out @ torch.randn(WIDTH, dtype=DT)).mean()
    return dict(zip(("W_v", "W_post"), torch.autograd.grad(loss, [w["W_v"], w["W_post"]])))


def _pooled_graph(pooled: bool = True, joined: bool = False) -> Graph:
    """x -> W_in -> W_v, pooled over blocks of r (the ``compression`` axis) or not, -> W_post, joined along the
    positions with a second map of the input or not, -> the loss."""
    g = Graph()
    d = g.dim("d", width=1)
    h = g.linear(g.input("x", g.dim("feats"), encoding="dense"), d, "W_in")
    v = g.linear(h, d, "W_v")
    if pooled:
        v = g.pool(v, g.linear(h, d, "W_z", zero_init=True), g.dim("block", compression=1), "pooled", bias=False)
    out = g.linear(v, d, "W_post")
    if joined:
        out = g.concat([out, g.linear(h, d, "W_full")], (d,), "joined", along="positions")
    g.loss(g.linear(out, g.dim("classes"), "W_out"), CROSS_ENTROPY)
    return g


def test_pool_upstream_gradient_does_not_shrink_with_the_block():
    """GA2-Q-1: with a mean loss over the T / r pooled outputs, every one of W_v's T uses carries g / T: its gradient
    is compression^0, the no-pool chain's (`solve.mean_shares`: its T positions over the loss's T / r)."""
    rms = [_executed_gradients(r, joined=False)["W_v"].square().mean().sqrt().item() for r in (1, 2, 4, 8)]
    assert np.allclose(rms[1:], rms[0], rtol=1e-9)   # executed: compression^0
    expected = derive_for(_pooled_graph(pooled=False), ADAM).params["W_v"].grad
    assert derive_for(_pooled_graph(), ADAM).params["W_v"].grad == expected
    assert derive_for(conformance_graph(), ADAM).params["W_v"].grad == expected


def test_a_loss_over_more_positions_than_the_pool_shrinks_its_upstream_gradients():
    """The control, derived and executed: the pooled outputs joined along the positions with T more, the loss's mean
    runs over T + T / r, so every weight reaching it only through the pool gets (T / r) / (T + T / r) = 1 / (r + 1)
    of its gradient: the unjoined graph's times its loss's positions over the joined loss's (`counts.position_counts`),
    where the per-use mean without the lineage reads no change."""
    for r in (1, 2, 4, 8):
        alone, joined = _executed_gradients(r, joined=False), _executed_gradients(r, joined=True)
        for name in ("W_v", "W_post"):
            assert torch.allclose(joined[name], alone[name] / (r + 1), rtol=1e-9, atol=0), (r, name)
    from tensor_engine.counts import position_counts
    graphs = _pooled_graph(), _pooled_graph(joined=True)
    alone, joined = (derive_for(g, ADAM) for g in graphs)
    ratio = [position_counts(g)[g.loss_inputs[0].name].scale for g in graphs]
    assert joined.issues == [] and ratio[0] != ratio[1]
    for name in ("W_v", "W_post"):
        assert joined.params[name].grad == alone.params[name].grad + ratio[0] - ratio[1], name


def test_a_use_reaching_losses_of_different_counts_states_its_positions():
    """Each loss input is its own mean: a use reaching losses at different position counts has a share that differs by
    path, so it is not derived and `USE_POSITIONS` is stated for it; a use reaching one of them derives its share."""
    from tensor_engine.assumptions import USE_POSITIONS
    from tensor_engine.counts import position_counts
    from tensor_engine.solve import mean_shares
    g = _pooled_graph()
    g.loss(g.linear(g.tensors["W_in"], g.dims["classes"], "W_full_out"))
    counts, shares = position_counts(g), mean_shares(g)
    pooled, full = (counts[t.name].scale for t in g.loss_inputs)
    assert pooled != full and shares["W_in"] is None
    assert shares["W_v"] == counts["W_v"].scale - pooled and shares["W_full_out"] == counts["W_full_out"].scale - full
    d = derive_for(g, ADAM)
    assert USE_POSITIONS in d.param_stated["W_in"] and USE_POSITIONS not in d.param_stated.get("W_v", ())


@pytest.mark.xfail(strict=True, raises=DerivationError,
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
    over = (Reduction.of(g, (Count(Mono.of(batch=1), "batch"), Count(g.counts.seq)), "nrm", ((0, 1), 3))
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


def test_batch_statistics_are_not_per_position_scale_invariant():
    """BatchNorm's statistic spans positions, so the factor (sum_i w_i) does not cancel (executed gradient O(1)); under LayerNorm it does."""
    assert _executed_w_w_gradient(batch_statistics=False) < 1e-6
    assert _executed_w_w_gradient(batch_statistics=True) > 1e-2
    assert "W_w" in cancelled(_mixed(batch_statistics=False, doubled=False))   # per position: cancels
    assert "W_w" not in cancelled(_mixed(batch_statistics=True, doubled=False))


def test_scale_invariance_passes_through_a_fixed_multiplier():
    """2 (sum_i w_i) v before a per-position LayerNorm is still a per-position rescaling, so W_w cancels (executed in Q-3)."""
    assert "W_w" in cancelled(_mixed(batch_statistics=False, doubled=True))


def test_along_maps_the_scales_inside_a_layouts_count_expressions():
    """`Graph.along` maps the scales a count expression holds (a concat along positions records the add of its parts'),
    so the joined tensor's recorded count stays its rule's (`counts.position_counts` raises on a mismatch)."""
    from fractions import Fraction
    from tensor_engine.counts import position_counts
    g = Graph(seq=Mono.of(seq=1))
    v = g.linear(g.input("x", g.dim("in"), encoding="dense"), g.dim("h"), "W_v")
    g.loss(g.concat([v, v], v.dims, "joined", along="positions"))
    t = g.along({"seq": Fraction(1)})
    assert t.tensors["joined"].layout[1] == ("add", t.counts.seq, t.counts.seq)
    assert position_counts(t)["joined"].scale == t.counts.seq == Mono.of(t=1)

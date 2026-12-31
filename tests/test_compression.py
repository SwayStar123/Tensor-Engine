"""Compressed / sparse attention primitives: pool (softmax pooling over blocks), keymask (window / block-causal / top-k
key restriction), sink_softmax (a learned sink slot) and stop_gradient; their rules on tiny graphs, their torch
computations against closed forms, the executor (joint softmax over concatenated key sets, auxiliary objectives), and a
DeepSeek-V4-style compressed-attention block traced from plain PyTorch.

"""
from tensor_engine.errors import DerivationError
from tensor_engine.graph import Reduction
from tensor_engine.objectives import CROSS_ENTROPY, seed_attained
from tensor_engine.primitives.attend import attend_moments
from tensor_engine.assumptions import AUXILIARY_SELECTOR_OBJECTIVE, KEY_COUNT_SCORE_RATE, SPREAD_POOLING, Decision
from tensor_engine.claims import CONVEX_COMBINATION_DIAMETER

import math
import re
from dataclasses import replace
from types import SimpleNamespace
from fractions import Fraction as F

import numpy as np
import pytest
import torch
import torch.nn.functional as Fn
from torch import nn

from tensor_engine import ADAM, MUON, Assumptions, Graph, Mono, derive_for, parameterize, rules, validate
from tensor_engine.primitives import of
from tensor_engine.primitives.base import KEPT, MASKED, NARROWED, ZERO, KeyRestriction
from tensor_engine.defn.selection import RESELECTION_UPPER_BOUND, RESELECTION_VALUE_SCALE
from tensor_engine.primitives.keymask import (SELECTION_FIXED,
                                              TYPICAL_MASK_COUNTS, Visibility, keymask, objective, visible)
from tensor_engine.primitives.pool import pool
from tensor_engine.primitives.sink_softmax import sink_softmax
from tensor_engine.primitives.softmax import noted_visibility
from tensor_engine.primitives.stop_gradient import stop_gradient
from tensor_engine.provenance import GIVEN_INPUT, correlated_operands
from tensor_engine.solve import resolve_assumptions

from . import bands
from .slope_checks import ratio_check

R = Mono.of(compression=1)
N = Mono.of(width=1)
T = Mono.of(seq=1)
DT = torch.float64
WEIGHT_DRAWS = 8     # independent weight draws a measured power is averaged over (the batch repeats one draw)


class _Ctx:
    channel = "shared"

    def __init__(self, a=Assumptions()):
        self.assumptions = a
        self.required = []

    def factor(self, op):
        return Mono()

    def saturate(self, op, x, cap):
        return x.min(cap)

    def require_le(self, expr, bound, why):
        self.required.append((expr, why))

    def regime(self, *args):
        pass

    def emit(self, *args):
        pass


def _pool_graph(overlap=False, bias=True):
    g = Graph()
    d, block = g.dim("d", width=1), g.dim("block", compression=1)
    h = g.linear(g.input("x", g.dim("feats"), encoding="dense"), (g.dim("d2", width=1) if overlap else d), "W")
    out = g.pool(h, g.linear(g.input("y", g.dim("feats2"), encoding="dense"), h.dims, "W_z"), block, "pooled",
                 overlap=overlap, bias=bias, out=(d,) if overlap else None)
    g.loss(g.linear(out, g.dim("classes"), "W_out"))
    return g, next(op for op in g.ops if op.kind == "pool")


# ----- pool: torch computation ---------------------------------------------------------------------------------------

def _pool_reference(v, z, r, bias=None, overlap=False):
    """Per-block loop, overlap as DeepSeek-V4's `Compressor.overlap_transform` (current block: second half of the
    channels; previous block: first half; block 0's previous entries: value 0, logit -inf)."""
    B, Tn = v.shape[:2]
    nb = Tn // r
    outs = []
    for i in range(nb):
        zi, vi = z[:, i * r:(i + 1) * r], v[:, i * r:(i + 1) * r]
        if bias is not None:
            zi = zi + bias
        if overlap:
            c = v.shape[-1] // 2
            cur_v, cur_z = vi[..., c:], zi[..., c:]
            if i == 0:
                prev_v, prev_z = torch.zeros_like(cur_v), torch.full_like(cur_z, float("-inf"))
            else:
                zp = z[:, (i - 1) * r:i * r] + (bias if bias is not None else 0)
                prev_v, prev_z = v[:, (i - 1) * r:i * r][..., :c], zp[..., :c]
            vi, zi = torch.cat([prev_v, cur_v], dim=1), torch.cat([prev_z, cur_z], dim=1)
        outs.append((torch.softmax(zi, dim=1) * vi).sum(dim=1))
    return torch.stack(outs, dim=1)


@pytest.mark.parametrize("overlap", [False, True])
@pytest.mark.parametrize("with_bias", [False, True])
def test_pool_matches_the_per_block_reference(overlap, with_bias):
    g = torch.Generator().manual_seed(0)
    v, z = torch.randn(2, 13, 3, 8, generator=g, dtype=DT), torch.randn(2, 13, 3, 8, generator=g, dtype=DT)
    bias = torch.randn(4, 3, 8, generator=g, dtype=DT) if with_bias else None
    got = pool(v, z, 4, bias, overlap)
    want = _pool_reference(v, z, 4, bias, overlap)
    assert got.shape == (2, 3, 3, 4 if overlap else 8)          # 13 // 4 blocks; overlap halves the channels
    assert torch.allclose(got, want, atol=1e-12)


def test_pool_is_a_convex_combination_and_uniform_at_zero_logits():
    v = torch.randn(3, 12, 5, dtype=DT)
    out = pool(v, torch.zeros_like(v), 3)
    assert torch.allclose(out, v.reshape(3, 4, 3, 5).mean(dim=2))     # uniform weights: the block mean
    z = 3 * torch.randn_like(v)
    out = pool(v, z, 3)
    blocks = v.reshape(3, 4, 3, 5)
    assert (out <= blocks.max(dim=2).values + 1e-12).all() and (out >= blocks.min(dim=2).values - 1e-12).all()


# ----- pool: rules -----------------------------------------------------------------------------------------------------

def _shared_pool_graph(own_values: bool) -> Graph:
    """Values and logits of one normed fixed-size input (``own_values``: the values of an input of their own) pooled
    over a block growing along compression."""
    g = Graph()
    feats, d = g.dim("feats"), g.dim("d", width=1)

    def stream(name):
        return g.norm(g.linear(g.input(name, feats, encoding="dense"), d, f"W_{name}"), f"h_{name}")
    h = stream("x")
    pooled = g.pool(g.linear(stream("y") if own_values else h, d, "W_v"), g.linear(h, d, "W_z"),
                    g.dim("block", compression=1), "pooled", bias=False)
    g.loss(g.linear(pooled, g.dim("classes"), "W_out"), CROSS_ENTROPY)
    return g


# blocks of 16..256 positions over a 4-feature input: the 1 / r part of the shared read's mean square fades
SHARED_POOL = dict(ratios=(1, 4, 16), base={"feats": 4, "d": 64, "block": 16, "classes": 4}, seq=256, batch=2)
SHARED_POOL_SEEDS, SHARED_POOL_SIZES = 8, 0.1


def _shared_pool_read(own_values: bool):
    graph = _shared_pool_graph(own_values)
    kw = dict(SHARED_POOL)
    ratios, base = kw.pop("ratios"), kw.pop("base")
    return ratio_check(graph, derive_for(graph, ADAM), ADAM, "compression", ratios, base, "forward", "pooled", "W_v",
                       seeds=SHARED_POOL_SEEDS, **kw)


@pytest.mark.usefixtures("one_thread")
def test_values_and_logits_of_one_normed_input_pool_coherent():
    """Through a norm lineage drops the input, but values and logits of one fixed-size input meet across the block
    (`Dependence.across`): softmax(z) v ~ mean(v) + Cov_j(z_j, v_j), the covariance Theta(1) for Theta(1) logits, so the
    read is coherent; values of their own input average down (CLT). Both conform; the shared read misses the CLT
    reading the engine gave it before (executed: slope -0.04 against its -1/2)."""
    shared, own = _shared_pool_read(False), _shared_pool_read(True)
    assert validate.off([shared, own], SHARED_POOL_SIZES) == []
    assert validate.fired([replace(shared, engine=own.engine)], SHARED_POOL_SIZES)


def test_pool_forward_averages_independent_positions_down_by_the_block():
    g, op = _pool_graph()
    p = rules.ParamScales(Mono(), Mono())
    assert rules.forward(op, [Mono(), Mono()], p, _Ctx()) == [-R / 2]
    # correlated positions (beta = 0): the common part is kept
    assert rules.forward(op, [Mono(), Mono()], p, _Ctx(Assumptions(value_independence="0"))) == [Mono()]
    assert rules.forward(op, [N, Mono()], p, _Ctx()) == [N - R / 2]


def test_pool_requires_bounded_logits_and_bias():
    g, op = _pool_graph()
    ctx = _Ctx()
    rules.forward(op, [Mono(), N], rules.ParamScales(Mono(), Mono()), ctx)
    assert [why for _, why in ctx.required] == ["logits of pool pooled must be O(1)",
                                                "positional bias of pool pooled must be O(1)"]


def test_pool_backward_and_bias_gradient():
    g, op = _pool_graph()
    G, X = Mono.of(width=-1), Mono.of(width=F(1, 2))
    assert rules.backward(op, [X, Mono()], G, None, None, Assumptions()) == [G - R, G + X - R]
    assert rules.param_activation(op, [X, Mono()], Assumptions()) == X - R


def test_pool_delta_channels():
    g, op = _pool_graph()
    p = rules.ParamScales(Mono(), Mono.of(width=-1))
    ctx = _Ctx()
    # the values' change passes (convex over the block, aligned: dx); a logit change moves the weights (dz - r), which
    # act coherently over the r entries (+ r): dz + x
    got = rules.delta(op, [Mono(), Mono()], [Mono.of(width=-1), None], None, ctx)
    assert max(got, key=lambda m: m.get("width")) == Mono.of(width=-1)
    got = rules.delta(op, [Mono(), Mono()], [None, Mono.of(width=-1)], p, ctx)
    assert Mono.of(width=-1) in got and all(t.le(Mono.of(width=-1)) for t in got)
    assert rules.delta(op, [Mono(), Mono()], [None, None], None, ctx) == []


def test_pool_value_change_keeps_the_values_common_part():
    """Without aligned activations the weights average the values' change like the values (beta = 1/2: r^-1/4), not
    as a CLT sum (beta = 1: r^-1/2), and say so."""
    g, op = _pool_graph()
    dx = Mono.of(width=F(-1, 2))
    clt, kept = (rules.delta(op, [Mono(), Mono()], [dx, None], None,
                             _Ctx(Assumptions(activation_alignment="independent", value_independence=beta)))
                 for beta in ("1", "1/2"))
    assert clt == [dx - R / 2] and kept == [dx - R / 4]
    assert of(op).stated(op, Assumptions(activation_alignment="independent", value_independence="1/2"))[-1].name == (
        "value-change coherence")
    # the block grows and the bias trains the logits, so the key-count premise joins the fixed readings
    assert of(op).stated(op, Assumptions(value_independence="1/2")) == of(op).assumes + (KEY_COUNT_SCORE_RATE,)


def test_pool_builder_checks_overlap_dims():
    g = Graph()
    d, d2, block = g.dim("d", width=1), g.dim("d2", width=1), g.dim("block")
    x = g.input("x", d2, encoding="dense")
    with pytest.raises(ValueError, match="give out"):
        g.pool(x, x, block, "p", overlap=True)
    with pytest.raises(ValueError, match="do not fit"):
        g.pool(x, x, block, "q", out=(d,))
    out = g.pool(x, x, block, "r", overlap=True, out=(d,), bias="ape")
    assert out.dims == (d,) and g.params["ape"].shape == (block, d2) and g.params["ape"].zero_init


def test_pool_derivation_states_spread_pooling_and_reads_the_compression_axis():
    from tensor_engine.primitives.pool import conformance_graph
    d = derive_for(conformance_graph(), ADAM)
    assert d.issues == [] and SPREAD_POOLING in d.stated
    r = parameterize(d, ADAM)
    assert r["pooled_bias"].init_std is None and r["pooled_bias"].lr == Mono()
    # a pre-pool weight's T uses each carry g / T of the mean over T / r outputs: its gradient, and Adam's eps, are
    # the same chain's without the pool (executed in `test_pool_upstream_gradient_does_not_shrink_with_the_block`)
    g = Graph()
    d = g.dim("d", width=1)
    h = g.linear(g.input("x", g.dim("feats"), encoding="dense"), d, "W_in")
    g.loss(g.linear(g.linear(h, d, "W_v"), g.dim("classes"), "W_out"))
    assert r["W_v"].eps == parameterize(derive_for(g, ADAM), ADAM)["W_v"].eps


# ----- keymask: torch computation --------------------------------------------------------------------------------------

def test_a_pooled_count_of_a_block_dim_executes_and_predicts():
    """The pooled position lineage (positions // block, the block a `Dim`) evaluates through a later reshape and as a
    predicted count."""
    from tensor_engine.frontend import trace
    from tensor_engine.torch_model import GraphModel, Shape

    class Pooled(nn.Module):
        def __init__(self, width):
            super().__init__()
            self.v = nn.Linear(3, width)
            self.z = nn.Linear(3, width)

        def forward(self, x):
            return pool(self.v(x), self.z(x), 2).unsqueeze(1)

    traced = trace(Pooled, lambda m: (torch.randn(2, 6, 3),), (4, 8), {"x": "BTF"}, check=True, objective=CROSS_ENTROPY)
    (count,) = [extent for op in traced.graph.ops for extent in op.attrs.get("physical_shape", ())
                if isinstance(extent, tuple)]
    assert count[0] == "floordiv"
    d = derive_for(traced.graph, ADAM)
    model = GraphModel(traced.graph, d, parameterize(d, ADAM),
                       Shape(traced.base_sizes, traced.ratios({"width": 8}), {}))
    assert model.ctx.position_count(count) == 3


def test_window_and_block_visibility_by_brute_force():
    w = visible("window", 7, 7, count=3)
    assert all(bool(w[t, s]) == (s <= t < s + 3) for t in range(7) for s in range(7))
    b = visible("blocks", 9, 4, block=2)
    assert all(bool(b[t, i]) == (t // 2 > i) for t in range(9) for i in range(4))


def test_topk_selects_among_finite_selector_entries_and_passes_no_gradient():
    torch.manual_seed(0)
    scores = torch.randn(2, 3, 6, 5, dtype=DT, requires_grad=True)               # (batch, heads, Tq, Tk)
    sel = keymask(torch.randn(2, 6, 5, dtype=DT), "blocks", block=1)             # entry i visible iff t > i
    sel.requires_grad_(True)
    out = keymask(scores, "topk", count=2, selector=sel)
    for t in range(6):
        allowed = [i for i in range(5) if i < t]
        chosen = sorted(sorted(allowed, key=lambda i: -float(sel[0, t, i].detach()))[:2])
        assert [i for i in range(5) if torch.isfinite(out[0, 1, t, i])] == chosen   # shared by every head
    _assert_masked_vjp(scores, out, sel)


def _assert_masked_vjp(scores, out, selector):
    """For a nonuniform cotangent c on the visible scores: their gradient is exactly c, the masked ones' 0, and the
    selector gets none."""
    finite = torch.isfinite(out)
    cotangent = torch.randn_like(out)
    (torch.where(finite, out, 0.0) * cotangent).sum().backward()
    assert torch.equal(scores.grad[finite], cotangent[finite]) and (scores.grad[~finite] == 0).all()
    assert selector.grad is None


def test_grouped_topk_selects_whole_groups_of_keys_and_passes_no_gradient():
    """With a block r, the top groups of the selector (one entry per group of r keys) are expanded to their member keys;
    keys past the last complete group are never selected; the init-time `Visibility` draws whole allowed groups."""
    torch.manual_seed(0)
    r, Tk = 3, 11                                                               # 3 complete groups, a tail of 2
    scores = torch.randn(2, 4, 9, Tk, dtype=DT, requires_grad=True)
    sel = keymask(torch.randn(2, 9, Tk // r, dtype=DT), "blocks", block=r).requires_grad_(True)
    out = keymask(scores, "topk", count=2, block=r, selector=sel)
    for t in range(9):
        allowed = [i for i in range(Tk // r) if i < t // r]
        groups = sorted(allowed, key=lambda i: -float(sel[1, t, i].detach()))[:2]
        assert [s for s in range(Tk) if torch.isfinite(out[1, 2, t, s])] == sorted(s for i in groups
                                                                                   for s in range(i * r, i * r + r))
    _assert_masked_vjp(scores, out, sel)
    grouped = Visibility("topk", count=2, block=r, within=Visibility("blocks", block=r))
    shown = grouped.mask(Tk)                                                    # the scores' full extent, Tk keys
    assert grouped.keys(Tk) == Tk and shown.shape == (Tk, Tk) and not shown[:, Tk // r * r:].any()
    for t in range(Tk):
        groups = {s // r for s in np.flatnonzero(shown[t])}
        assert len(groups) == min(2, t // r) and shown[t].sum() == r * len(groups) and max(groups, default=-1) < t // r


def test_topk_ranks_only_finite_selector_entries():
    """A nonfinite selector entry takes no rank: selector [+inf, 1, 0] at a count of one shows key (group) 1."""
    scores, selector = torch.zeros(1, 1, 1, 6, dtype=DT), torch.tensor([[[float("inf"), 1.0, 0.0]]], dtype=DT)
    assert torch.isfinite(keymask(scores[..., :3], "topk", count=1, selector=selector))[0, 0, 0].tolist() == [
        False, True, False]
    assert torch.isfinite(keymask(scores, "topk", count=1, block=2, selector=selector))[0, 0, 0].tolist() == [
        False, False, True, True, False, False]


def _grouped(**block):
    """(graph, scores, selector, block): pairwise scores and a selector with one entry per complete group of a
    ``block`` dim's keys (an indexer's query against pooled keys)."""
    g = Graph(seq=T)
    hd, block = g.dim("hd"), g.dim("block", **block)
    h = g.input("x", g.dim("d", width=1), encoding="dense")
    scores = g.contract(g.linear(h, hd, "W_q"), g.linear(h, hd, "W_k"), over=hd, name="scores")
    pooled = g.pool(g.linear(h, hd, "W_j"), g.linear(h, hd, "W_z", zero_init=True), block, "pooled")
    return g, scores, g.contract(g.linear(h, hd, "W_i"), pooled, over=hd, name="selector"), block


@pytest.mark.parametrize("scaled", [False, True], ids=["direct", "scaled"])
def test_grouped_topk_visibility_keeps_the_scores_own_mask(scaled):
    """The predicted visibility (`Keymask.predict`) of a grouped top-k over scores masked to a width-one window, also
    through a positive scale between them, is the executed one: both groups selected, one finite key per row."""
    g, scores, selector, block = _grouped(base_size=2)
    window = g.keymask(scores, "window", "window", count=1)
    held = g.scale(window, Mono(), "scaled", base_factor=2.0) if scaled else window
    grouped = g.keymask(held, "grouped", "topk", selector=selector, count=2, block=block)
    ctx = SimpleNamespace(notes={}, size=lambda dim: dim.base_size)
    for op in (window.producer, grouped.producer):
        of(op).predict(op, [None] * len(op.inputs), ctx)
    executed = keymask(keymask(torch.zeros(1, 4, 4, dtype=DT), "window", count=1) * 2.0, "topk", count=2, block=2,
                       selector=torch.zeros(1, 4, 2, dtype=DT))
    assert (ctx.notes[grouped].mask(4) == torch.isfinite(executed)[0].numpy()).all()


def test_grouped_topk_reads_exactly_the_complete_groups():
    """A selector with a group per complete group of r keys: one more (a group over the incomplete tail) is refused."""
    scores = torch.zeros(1, 1, 1, 11, dtype=DT)
    with pytest.raises(ValueError, match="11 keys in groups of 3 has 3 complete groups, not the selector's 4"):
        keymask(scores, "topk", count=4, block=3, selector=torch.zeros(1, 1, 4, dtype=DT))
    shown = torch.isfinite(keymask(scores, "topk", count=3, block=3, selector=torch.zeros(1, 1, 3, dtype=DT)))
    assert shown[0, 0, 0].tolist() == [True] * 9 + [False] * 2


def test_grouped_topk_counts_its_member_keys():
    """The builder's visible count is the selected groups times r, its extent the product; a block groups top-k keys
    only."""
    g, scores, selector, block = _grouped(base_size=4)
    w = g.dim("w", seq=F(1, 2))
    grouped = g.keymask(scores, "grouped", "topk", selector=selector, count=w, block=block)
    assert grouped.producer.attrs["keys"] == w.size + block.size
    assert of(grouped.producer).visible_key_extent(grouped.producer) == ("mul", w, block)
    one = g.keymask(selector, "one", "window", count=1)              # one visible selector entry per query
    confined = g.keymask(scores, "confined", "topk", selector=one, count=w, block=block)
    assert confined.producer.attrs["keys"] == block.size         # the growing count capped by the selector's one
    with pytest.raises(ValueError, match="groups the keys of modes 'blocks' and 'topk' only"):
        g.keymask(scores, "windowed", "window", count=2, block=block)


def _executed_counts(seq: int, r: int) -> tuple[int, int]:
    """(most keys a query sees, most queries seeing a key) of a grouped top-k of one group per query over ``seq``
    positions in groups of ``r``, its selector (one entry per complete group) masked to a width-one window."""
    selector = keymask(torch.randn(1, seq, seq // r, dtype=DT), "window", count=1)
    shown = torch.isfinite(keymask(torch.zeros(1, 1, seq, seq, dtype=DT), "topk", count=1, block=r,
                                   selector=selector))[0, 0]
    return int(shown.sum(1).max()), int(shown.sum(0).max())


def test_grouped_topk_counts_follow_a_restricted_selector():
    """Groups of r = sqrt(T) keys and a selector seen by one query per entry: each query sees r keys and each key one
    query, as executed at T = 16 and 64; the builder's counts carry the executed growth."""
    g, scores, selector, block = _grouped(seq=F(1, 2))
    one = g.keymask(selector, "one", "window", count=1)
    grouped = g.keymask(scores, "grouped", "topk", selector=one, count=1, block=block).producer
    executed = [_executed_counts(seq, int(seq ** 0.5)) for seq in (16, 64)]
    growth = [T * F(math.log(large / small) / math.log(4)).limit_denominator(8)
              for small, large in zip(*executed)]
    assert (grouped.attrs["keys"], grouped.attrs["queries"]) == tuple(growth)


def _read_per_key(seq: int, r: int, seeds: int = 4) -> float:
    """The mean number of queries reading a key read at all, of a grouped top-k of one group (uniform: a random
    selector over the complete groups) over scores under a causal window of r keys, over ``seeds``."""
    counts = []
    for seed in range(seeds):
        torch.manual_seed(seed)
        windowed = keymask(torch.zeros(1, 1, seq, seq, dtype=DT), "window", count=r)
        shown = torch.isfinite(keymask(windowed, "topk", count=1, block=r,
                                       selector=torch.randn(1, seq, seq // r, dtype=DT)))[0, 0].sum(0)
        counts.append(shown[shown > 0].double())
    return float(torch.cat(counts).mean())


def test_grouped_topk_under_a_causal_window_reads_each_key_a_fixed_number_of_times():
    """A causal window of r = sqrt(T) keys and one of the T / r groups selected per query: a key read at all is read by
    Theta(1) queries (executed at T = 64 and 1024): the executed growth is the builder's count's, not the group's r."""
    g, scores, selector, block = _grouped(seq=F(1, 2))
    window = g.keymask(scores, "window", "window", count=block)
    grouped = g.keymask(window, "grouped", "topk", selector=selector, count=1, block=block).producer
    small, large = _read_per_key(64, 8), _read_per_key(1024, 32)
    exponent = math.log(large / small) / math.log(1024 / 64)
    derived, group = float(grouped.attrs["queries"].get("seq")), float(block.size.get("seq"))
    assert abs(exponent - derived) < abs(exponent - group)


def _selected_per_key(seq: int, w: int, seeds: int = 4) -> float:
    """The mean number of queries reading a key read at all, of a top-1 over full scores whose (random) selector is
    masked to a causal window of w keys, over ``seeds``."""
    counts = []
    for seed in range(seeds):
        torch.manual_seed(seed)
        selector = keymask(torch.randn(1, seq, seq, dtype=DT), "window", count=w)
        shown = torch.isfinite(keymask(torch.zeros(1, 1, seq, seq, dtype=DT), "topk", count=1,
                                       selector=selector))[0, 0].sum(0)
        counts.append(shown[shown > 0].double())
    return float(torch.cat(counts).mean())


def test_top_one_under_a_causal_selector_window_reads_each_key_a_fixed_number_of_times():
    """A selector masked to a causal window of w = sqrt(T) keys over full scores: an interior key is eligible for w
    queries, each selecting it with chance 1 / w (executed at T = 64 and 1024): the builder's growth, not w's."""
    g = Graph(seq=T)
    hd, w = g.dim("hd"), g.dim("w", seq=F(1, 2))
    h = g.input("x", g.dim("d", width=1), encoding="dense")
    scores = g.contract(g.linear(h, hd, "W_q"), g.linear(h, hd, "W_k"), over=hd, name="scores")
    selector = g.keymask(g.contract(g.linear(h, hd, "W_i"), g.linear(h, hd, "W_j"), over=hd, name="index"),
                         "selector", "window", count=w)
    top = g.keymask(scores, "top", "topk", selector=selector, count=1).producer
    exponent = math.log(_selected_per_key(1024, 32) / _selected_per_key(64, 8)) / math.log(1024 / 64)
    derived, window = float(top.attrs["queries"].get("seq")), float(w.size.get("seq"))
    assert abs(exponent - derived) < abs(exponent - window)


def test_softmax_of_masked_scores_is_the_restricted_softmax():
    s = torch.randn(4, 5, 5, dtype=DT)
    m = keymask(s, "window", count=2)
    p = torch.softmax(m, dim=-1)
    for t in range(5):
        keys = [k for k in range(5) if k <= t < k + 2]
        ref = torch.softmax(s[:, t, keys], dim=-1)
        assert torch.allclose(p[:, t, keys], ref) and p[:, t].sum(-1).allclose(torch.ones(4, dtype=DT))


# ----- keymask: rules and the visible-key extension point --------------------------------------------------------------

def _keymask_graph(mode, seq=T, count=4):
    """A single attention head whose scores are restricted by ``mode`` ("window", "blocks", "topk" by a selector) or not
    at all ("causal" / "none": the softmax's own mask)."""
    g = Graph(seq=seq)
    d, hd, block = g.dim("d", width=1), g.dim("hd"), g.dim("block", compression=1)
    count = g.dim("w", seq=1) if count == "grown" else count
    h = g.linear(g.input("x", g.dim("feats"), encoding="dense"), d, "W")
    q, k = g.linear(h, hd, "W_q"), g.linear(h, hd, "W_k")
    if mode == "blocks":
        k = g.pool(k, g.linear(h, hd, "W_z"), block, "k_pooled", bias=False)
    scores = g.contract(q, k, over=hd, name="scores")
    if mode in ("window", "blocks", "topk"):
        selector = g.contract(g.linear(h, hd, "W_a"), g.linear(h, hd, "W_b"), over=hd, name="sel")
        scores = g.keymask(scores, "masked", mode, count=None if mode == "blocks" else count,
                           block=block if mode == "blocks" else None, selector=selector if mode == "topk" else None)
    probs = g.softmax(scores, "probs", mask=mode if mode in ("causal", "none") else "none")
    g.loss(g.linear(g.attend(probs, g.linear(h, hd, "W_v") if mode != "blocks" else k, "att"), g.dim("c"), "out"))
    return g, {op.output.name: op for op in g.ops}


def _independent_selector(Tq, Tk):
    """A selector whose rows are independent and exchangeable over the keys: each key is selected at the balanced
    fraction k / K of the queries, independently across queries (BALANCED_EXPOSURE)."""
    return torch.rand(Tq, Tk, generator=torch.Generator().manual_seed(0))


def _largest_column(shown):
    return float(shown.sum(dim=0).max())


def _selected_column_mean(shown):
    """The mean number of queries that select a selected key (claims.ROUTED_EFFECTIVE_POSITIONS' M)."""
    columns = shown.sum(dim=0)
    return float(columns[columns > 0].float().mean())


# case: (graph mode, graph count, executed visibility at the given sizes, the statistic the count states, the axes'
# (small, large) sizes)
ATTENDING_CASES = {
    "none": ("none", 4, lambda seq: torch.ones(seq, seq, dtype=torch.bool), _largest_column, {"seq": (64, 128)}),
    "causal": ("causal", 4, lambda seq: torch.ones(seq, seq, dtype=torch.bool).tril(), _largest_column,
               {"seq": (64, 128)}),
    "window_fixed": ("window", 4, lambda seq: visible("window", seq, seq, count=4), _largest_column,
                     {"seq": (64, 128)}),
    "window_grown": ("window", "grown", lambda seq: visible("window", seq, seq, count=seq // 4), _largest_column,
                     {"seq": (64, 128)}),
    "blocks": ("blocks", 4, lambda seq, compression: visible("blocks", seq, seq // compression, block=compression),
               _largest_column, {"seq": (256, 512), "compression": (2, 4)}),
    "topk_fixed": ("topk", 2, lambda seq: visible("topk", seq, seq, count=2, selector=_independent_selector(seq, seq)),
                   _selected_column_mean, {"seq": (256, 512)}),
    "topk_grown": ("topk", "grown", lambda seq: visible("topk", seq, seq, count=seq // 4,
                                                        selector=_independent_selector(seq, seq)),
                   _selected_column_mean, {"seq": (256, 512)}),
}


def test_visible_keys_reach_the_contraction_softmax_and_attend():
    """The keys each query sees (claims.KEYMASK_VISIBLE_COUNTS): a window of 4 is fixed, block causality sees T / r."""
    for mode, keys in (("window", Mono()), ("blocks", T - R)):
        _, ops = _keymask_graph(mode)
        for name in ("scores", "masked", "probs", "att"):
            assert ops[name].attrs["keys"] == keys, (mode, name)
    _, ops = _keymask_graph("none")
    assert ops["probs"].attrs["keys"] == ops["att"].attrs["keys"] == T


@pytest.mark.parametrize("case", ATTENDING_CASES)
def test_attending_counts_are_the_executed_masks_column_counts(case):
    """The queries that see a key: the exponent of the executed visibility's column count (the largest for a window,
    block causality or no mask, claims.KEYMASK_ATTENDING_COUNTS; a selected key's mean for top-k under balanced
    exposure, claims.ROUTED_EFFECTIVE_POSITIONS), fitted from two sizes per scaling axis, is what the keymask,
    contract, softmax and attend record as ``queries``."""
    mode, count, executed, statistic, axes = ATTENDING_CASES[case]
    base = {axis: sizes[0] for axis, sizes in axes.items()}

    def column(axis=None):
        return statistic(executed(**(base if axis is None else {**base, axis: axes[axis][1]})))

    expected = Mono.from_dict({axis: F(round(4 * math.log(column(axis) / column()) / math.log(sizes[1] / sizes[0])), 4)
                               for axis, sizes in axes.items()})
    _, ops = _keymask_graph(mode, count=count)
    names = ("scores", "probs", "att") + (("masked",) if mode in ("window", "blocks", "topk") else ())
    assert set(names) <= set(ops), sorted(ops)
    for name in names:
        assert ops[name].attrs["queries"] == expected, name


def _masked_then(op, weights=lambda g, p: p):
    """A head over a growing sequence whose scores are masked to a window of 4, then passed through ``op`` before the
    softmax, and its weights through ``weights`` before the attend."""
    g = Graph(seq=T)
    hd = g.dim("hd")
    h = g.input("x", g.dim("feats"), encoding="dense")
    q, k, v = (g.linear(h, hd, name) for name in ("W_q", "W_k", "W_v"))
    masked = g.keymask(g.contract(q, k, over=hd, name="scores"), "masked", "window", count=4)
    g.loss(g.linear(g.attend(weights(g, g.softmax(op(g, masked), "probs", mask="none")), v, "att"), g.dim("c"), "out"),
           CROSS_ENTROPY)
    return g, {o.output.name: o for o in g.ops}


def _window_rms(g):
    from tensor_engine.torch_model import GraphModel, Shape
    d = derive_for(g, ADAM)
    return GraphModel(g, d, parameterize(d, ADAM), Shape({"feats": 8, "hd": 8, "c": 4}, {"width": 1.0}, {}))\
        .predicted_rms(16)["att"][0]


@pytest.mark.parametrize("op", [lambda g, s: g.scale(s, Mono.of(width=-1), "scaled"),
                                lambda g, s: g.reshape(s, s.dims, "regrouped")], ids=["scale", "reshape"])
def test_a_key_restriction_passes_through_ops_that_keep_masked_scores_masked(op):
    """A positive scale or a feature regroup keeps a masked score masked (`Primitive.hidden_after`): the contraction,
    softmax and attend read the window's counts, not the graph's ``seq``, and the prediction reads the window."""
    g, ops = _masked_then(op)
    for name in ("scores", "probs", "att"):
        assert (ops[name].attrs["keys"], ops[name].attrs["queries"]) == (Mono(), Mono()), name
    assert math.isfinite(_window_rms(g))


def test_a_feature_regroup_predicts_the_window_unchanged():
    assert _window_rms(_masked_then(lambda g, s: g.reshape(s, s.dims, "regrouped"))[0]) == \
        pytest.approx(_window_rms(_masked_then(lambda g, s: s)[0]))


@pytest.mark.parametrize("op", [lambda g, s: g.act(s, "tanh", "capped"), lambda g, s: g.dropout(s, 0.1, "dropped")],
                         ids=["tanh", "dropout"])
def test_an_op_that_may_unmask_masked_scores_fails_closed(op):
    """tanh(-inf) = -1 and a dropped -inf (0, NaN as executed) make masked scores visible: no derivable pair counts."""
    with pytest.raises(DerivationError, match="does not keep masked logits at -inf"):
        _masked_then(op)


@pytest.mark.parametrize("weights", [lambda g, p: g.add(p, p, "mixed"),
                                     lambda g, p: g.add(p, g.scale(g.dropout(p, 0.1, "d"), Mono.of(width=-1), "s"),
                                                        "differential")], ids=["sum", "differential"])
def test_attention_weights_combined_elementwise_keep_their_counts(weights):
    """Weights added or rescaled before the attend (two softmaxes in differential attention) keep zero weights zero:
    the attend reads the window's counts (`base.union_restrictions`)."""
    _, ops = _masked_then(lambda g, s: s, weights)
    assert (ops["att"].attrs["keys"], ops["att"].attrs["queries"]) == (Mono(), Mono())


def test_attention_weights_through_an_op_that_may_fill_zeros_fail_closed():
    """sigmoid(0) = 1/2 fills the window's zero weights: the attend's pairs are not derivable."""
    with pytest.raises(DerivationError, match="does not keep zero weights at 0"):
        _masked_then(lambda g, s: s, lambda g, p: g.act(p, "sigmoid", "filled"))


def test_a_softcap_before_the_mask_still_restricts_the_contraction():
    """A pointwise op between the contraction and the mask (Gemma 2's softcap) leaves the contraction's gradient
    masked at the same pairs: it sums over the window."""
    g = Graph(seq=T)
    hd = g.dim("hd")
    h = g.input("x", g.dim("feats"), encoding="dense")
    scores = g.contract(g.linear(h, hd, "W_q"), g.linear(h, hd, "W_k"), over=hd, name="scores")
    g.loss(g.keymask(g.act(g.scale(scores, Mono.of(width=-1), "s"), "tanh", "capped"), "masked", "window", count=4))
    assert (scores.producer.attrs["keys"], scores.producer.attrs["queries"]) == (Mono(), Mono())


def test_a_mask_over_a_mask_restricts_the_contraction_not_the_earlier_mask():
    """A growing window, then a window of 2 on its scaled scores: the contraction sums over the tighter window; the
    first mask keeps its own counts."""
    g = Graph(seq=T)
    hd = g.dim("hd")
    h = g.input("x", g.dim("feats"), encoding="dense")
    scores = g.contract(g.linear(h, hd, "W_q"), g.linear(h, hd, "W_k"), over=hd, name="scores")
    first = g.keymask(scores, "wide", "window", count=g.dim("w", seq=1))
    g.loss(g.keymask(g.scale(first, Mono.of(width=-1), "s"), "narrow", "window", count=2))
    assert (first.producer.attrs["keys"], first.producer.attrs["queries"]) == (T, T)
    assert (scores.producer.attrs["keys"], scores.producer.attrs["queries"]) == (Mono(), Mono())


def test_a_contraction_read_by_several_softmaxes_sums_over_the_union_of_their_pairs():
    """One contraction read by a softmax over a growing window and by one over a window of 2 (in either order): its
    gradient sums over the wider window's pairs."""
    for narrow_first in (True, False):
        g = Graph(seq=T)
        hd = g.dim("hd")
        h = g.input("x", g.dim("feats"), encoding="dense")
        scores = g.contract(g.linear(h, hd, "W_q"), g.linear(h, hd, "W_k"), over=hd, name="scores")
        masks = [("narrow", 2), ("wide", g.dim("w", seq=1))]
        for name, count in masks if narrow_first else masks[::-1]:
            g.softmax(g.keymask(scores, name, "window", count=count), name + "_probs", mask="none")
        assert (scores.producer.attrs["keys"], scores.producer.attrs["queries"]) == (T, T), narrow_first
        assert g.tensors["narrow_probs"].producer.attrs["queries"] == Mono(), narrow_first


def test_every_gradient_reader_of_a_contraction_counts():
    """A key mask read by a loss (an indexer's own objective) still restricts its contraction; a loss on the raw
    scores reads all their pairs, whatever a masked softmax on them reads."""
    g = Graph(seq=T)
    hd = g.dim("hd")
    h = g.input("x", g.dim("feats"), encoding="dense")
    q = g.linear(h, hd, "W_q")
    masked = g.contract(q, g.linear(h, hd, "W_a"), over=hd, name="masked")
    g.loss(g.keymask(masked, "m", "window", count=2))
    assert (masked.producer.attrs["keys"], masked.producer.attrs["queries"]) == (Mono(), Mono())
    raw = g.contract(q, g.linear(h, hd, "W_b"), over=hd, name="raw")
    g.softmax(g.keymask(raw, "n", "window", count=2), "probs", mask="none")
    g.loss(raw)
    assert (raw.producer.attrs["keys"], raw.producer.attrs["queries"]) == (T, T)


@pytest.mark.parametrize("read", [lambda g, s: g.loss(g.stop_gradient(s, "detached")),
                                  lambda g, s: g.softmax(g.stop_gradient(s, "detached"), "target", mask="none")],
                         ids=["loss", "softmax"])
def test_a_detached_read_does_not_widen_a_contraction(read):
    """A read through a stopped gradient (an indexer's target from detached scores) sends the contraction nothing."""
    g = Graph(seq=T)
    hd = g.dim("hd")
    h = g.input("x", g.dim("feats"), encoding="dense")
    scores = g.contract(g.linear(h, hd, "W_q"), g.linear(h, hd, "W_k"), over=hd, name="scores")
    g.softmax(g.keymask(scores, "m", "window", count=2), "probs", mask="none")
    read(g, scores)
    assert (scores.producer.attrs["keys"], scores.producer.attrs["queries"]) == (Mono(), Mono())


def test_a_read_never_widens_a_contraction_past_its_own_pairs():
    """A growing window over one key: the contraction still has one key per query."""
    g = Graph(seq=T)
    hd = g.dim("hd")
    h = g.input("x", g.dim("feats"), encoding="dense")
    scores = g.contract(g.linear(h, hd, "W_q"), g.linear(h, hd, "W_k"), over=hd, name="scores", keys=Mono())
    g.softmax(g.keymask(scores, "m", "window", count=g.dim("w", seq=1)), "probs", mask="none")
    assert scores.producer.attrs["keys"] == Mono()


def test_a_mask_is_capped_by_the_keys_it_restricts():
    """A growing window over one key shows each query one key: the mask, its softmax and the contraction read 1."""
    g = Graph(seq=T)
    hd = g.dim("hd")
    h = g.input("x", g.dim("feats"), encoding="dense")
    scores = g.contract(g.linear(h, hd, "W_q"), g.linear(h, hd, "W_k"), over=hd, name="scores", keys=Mono())
    probs = g.softmax(g.keymask(scores, "m", "window", count=g.dim("w", seq=1)), "probs", mask="none")
    assert scores.producer.attrs["keys"] == probs.producer.attrs["keys"] == g.tensors["m"].producer.attrs["keys"] == Mono()


def test_a_derived_count_growing_along_other_axes_than_its_keys_fails_closed():
    """A window growing with width over keys growing with seq shows min(w, K) keys: no monomial, so a derived count is
    refused; counts the caller gives (a traced mask's) are kept, also through the contraction's read."""
    g = Graph(seq=T)
    hd = g.dim("hd")
    h = g.input("x", g.dim("feats"), encoding="dense")
    scores = g.contract(g.linear(h, hd, "W_q"), g.linear(h, hd, "W_k"), over=hd, name="scores")
    window = g.dim("w", width=1)
    with pytest.raises(DerivationError, match="grow differently by direction"):
        g.keymask(scores, "m", "window", count=window)
    given = g.keymask(scores, "given", "window", count=window, keys=window.size, queries=window.size)
    g.softmax(given, "probs", mask="none")
    assert (scores.producer.attrs["keys"], scores.producer.attrs["queries"]) == (window.size, window.size)


@pytest.mark.parametrize("given", [False, True], ids=["joined", "explicit"])
def test_a_read_is_capped_by_each_contractions_own_pairs(given):
    """A window of seq^1/2 over one key (alone, with explicit keys, or joined with seq memory keys): the one-key
    contraction still reads one key."""
    g = Graph(seq=T)
    hd = g.dim("hd")
    h = g.input("x", g.dim("feats"), encoding="dense")
    q = g.linear(h, hd, "W_q")
    local = g.contract(q, g.linear(h, hd, "W_k"), over=hd, name="local", keys=Mono())
    scores = local if given else g.concat([local, g.contract(q, g.linear(h, hd, "W_m"), over=hd, name="memory")], (),
                                          "joined", along="positions")
    window = g.dim("w", seq=F(1, 2))
    g.softmax(g.keymask(scores, "m", "window", count=window, keys=T if given else None), "probs", mask="none")
    assert local.producer.attrs["keys"] == Mono()


def test_a_given_count_is_trusted_only_where_it_was_given():
    """Given incomparable queries do not lift the cap on comparable keys; given keys do not exempt derived queries."""
    g = Graph(seq=T)
    hd = g.dim("hd")
    h = g.input("x", g.dim("feats"), encoding="dense")
    q = g.linear(h, hd, "W_q")
    one_key = g.contract(q, g.linear(h, hd, "W_k"), over=hd, name="one_key", keys=Mono())
    g.softmax(g.keymask(one_key, "m", "window", count=g.dim("w", seq=F(1, 2)), keys=Mono.of(seq=F(1, 2)),
                        queries=Mono.of(width=1)), "probs", mask="none")
    assert (one_key.producer.attrs["keys"], one_key.producer.attrs["queries"]) == (Mono(), Mono.of(width=1))
    narrow = g.contract(q, g.linear(h, hd, "W_a"), over=hd, name="narrow", queries=Mono.of(width=1))
    joined = g.concat([narrow, g.contract(q, g.linear(h, hd, "W_b"), over=hd, name="wide")], (), "joined",
                      along="positions")
    with pytest.raises(DerivationError, match="grow differently by direction"):
        g.softmax(g.keymask(joined, "n", "window", count=g.dim("v", seq=F(1, 2)), keys=Mono.of(seq=F(1, 2))),
                  "joined_probs", mask="none")


def test_a_mask_over_a_joined_mask_reads_each_parts_fewest_pairs():
    """An outer top-k over a window of seq^1/4 joined with unmasked keys: the window's contraction keeps seq^1/4."""
    g = Graph(seq=T)
    hd = g.dim("hd")
    h = g.input("x", g.dim("feats"), encoding="dense")
    q = g.linear(h, hd, "W_q")
    local = g.contract(q, g.linear(h, hd, "W_k"), over=hd, name="local")
    memory = g.contract(q, g.linear(h, hd, "W_m"), over=hd, name="memory")
    joined = g.concat([g.keymask(local, "w", "window", count=g.dim("w", seq=F(1, 4))), memory], (), "joined",
                      along="positions")
    selector = g.contract(q, q, over=hd, name="sel")
    g.softmax(g.keymask(joined, "k", "topk", selector=selector, count=g.dim("k", seq=F(1, 2))), "probs", mask="none")
    assert local.producer.attrs["keys"] == Mono.of(seq=F(1, 4))


def test_explicit_keys_under_an_earlier_mask_are_kept():
    g = Graph(seq=T)
    hd = g.dim("hd")
    h = g.input("x", g.dim("feats"), encoding="dense")
    scores = g.contract(g.linear(h, hd, "W_q"), g.linear(h, hd, "W_k"), over=hd, name="scores")
    inner = g.keymask(scores, "inner", "window", count=2)
    assert g.keymask(inner, "outer", "window", count=2, keys=T).producer.attrs["keys"] == T


def test_nested_combinations_of_weights_keep_their_counts():
    _, ops = _masked_then(lambda g, s: s, lambda g, p: g.add(g.add(p, p, "pp"), p, "ppp"))
    assert (ops["att"].attrs["keys"], ops["att"].attrs["queries"]) == (Mono(), Mono())


def test_masked_scores_read_as_weights_fail_closed():
    """A masked score is -inf, not a zero weight: adding it to the weights is refused."""
    def weights(g, p):
        return g.add(p, g.tensors["masked"], "with_scores")
    with pytest.raises(DerivationError, match="with_scores: masked logits read as attention weights"):
        _masked_then(lambda g, s: s, weights)


def test_a_window_joined_with_unmasked_keys_counts_both():
    """A softmax over a window of local keys concatenated with unmasked memory keys: each query sees the memory's T
    keys too (the largest part's count), and is not refused."""
    g = Graph(seq=T)
    hd = g.dim("hd")
    h = g.input("x", g.dim("feats"), encoding="dense")
    q, k, m = (g.linear(h, hd, name) for name in ("W_q", "W_k", "W_m"))
    local = g.keymask(g.contract(q, k, over=hd, name="local"), "masked", "window", count=4)
    memory = g.contract(q, m, over=hd, name="memory")
    probs = g.softmax(g.concat([local, memory], (), "joined", along="positions"), "probs", mask="none")
    assert (probs.producer.attrs["keys"], probs.producer.attrs["queries"]) == (T, T)


def test_a_concat_of_unrestricted_scores_has_no_pair_counts():
    from tensor_engine.primitives.base import visible_keys
    g = Graph(seq=T)
    hd = g.dim("hd")
    h = g.input("x", g.dim("feats"), encoding="dense")
    q = g.linear(h, hd, "W_q")
    parts = [g.contract(q, g.linear(h, hd, name), over=hd, name=name + "_s") for name in ("W_a", "W_b")]
    assert visible_keys(g.concat(parts, (), "joined", along="positions")) is None


def test_a_top_k_mask_states_its_selection_and_a_fixed_mask_its_typical_counts():
    """A top-k mask selects (fixed selection, balanced exposure); a window or block causality reads its counts at a
    typical query and key."""
    from tensor_engine.assumptions import BALANCED_EXPOSURE
    for mode in ("window", "blocks", "topk"):
        _, ops = _keymask_graph(mode)
        stated = of(ops["masked"]).stated(ops["masked"])
        assert set(stated) == ({SELECTION_FIXED, BALANCED_EXPOSURE} if mode == "topk" else {TYPICAL_MASK_COUNTS}), mode


def _window_graph(seq=T):
    """A window key mask (4 keys) over ``seq`` positions (growing), an unrestricted score tensor and values."""
    g = Graph(seq=seq, positions=seq)
    d, hd, heads, feats = g.dim("d", width=1), g.dim("hd"), g.dim("heads"), g.dim("feats")
    h = g.linear(g.input("x", feats, encoding="dense"), d, "W")
    project = lambda name: g.linear(h, (heads, hd), name)         # noqa: E731
    masked = g.keymask(g.contract(project("W_q"), project("W_k"), over=hd, name="scores"), "masked", "window", count=4)
    other = g.contract(project("W_c"), project("W_e"), over=hd, name="other")
    # values of their own input: weights over all T keys and values of one fixed-size input refuse (`test_lineage`)
    values = g.linear(g.linear(g.input("y", feats, encoding="dense"), d, "W_y"), (heads, hd), "W_v")
    return g, masked, other, values, heads


def _shifted_window(shift):
    """The softmax's keys behind the window key mask followed by ``shift``."""
    g, masked, other, _, heads = _window_graph()
    shifted = {"bias": lambda: g.bias(masked, "b"), "offset": lambda: g.offset(masked, "o", value=1.0),
               "inf_offset": lambda: g.offset(masked, "o", value=float("inf")),
               "scale": lambda: g.scale(masked, Mono(), "s"), "free_scale": lambda: g.scale(masked, None, "s"),
               "add": lambda: g.add(masked, other, "a"), "add_masked": lambda: g.add(masked, masked, "a"),
               "gain": lambda: g.gain(masked, "g", (heads,)), "mul": lambda: g.mul(masked, other, "m"),
               "dropout": lambda: g.dropout(masked, 0.1, "drop")}[shift]()
    return g.softmax(shifted, "probs", mask="none").producer.attrs["keys"]


@pytest.mark.parametrize("shift", ["bias", "offset", "scale", "free_scale", "add"])
def test_a_finite_shift_or_positive_scaling_keeps_masked_logits(shift):
    assert _shifted_window(shift) == Mono()                # the window's 4 keys, not the growing sequence


@pytest.mark.parametrize("shift", ["inf_offset", "gain", "mul", "dropout"])
def test_a_softmax_refuses_masked_logits_an_op_does_not_keep(shift):
    # -inf + inf and -inf 0 are NaN; -inf g has g's sign: neither the window's keys nor all of them
    with pytest.raises(DerivationError, match=f"the keys of .* are needed: {'offset' if shift == 'inf_offset' else shift} "
                                         ".* does not keep masked logits at -inf"):
        _shifted_window(shift)


def _joined_window(join, seq=T):
    """The window's masked logits through ``join`` (the graph and the joined logits)."""
    g, masked, other, _, heads = _window_graph(seq)
    rows = g.dim("rows", base_size=2)
    table = [[min(abs(key - query), 1) for key in range(4)] for query in range(4)]
    return g, masked, {
        "concat": lambda: g.concat([masked, other], (heads,), "joined", along="positions"),
        "mul": lambda: g.mul(masked, other, "joined"), "gain": lambda: g.gain(masked, "joined", (heads,)),
        "bias": lambda: g.bias(masked, "joined"), "offset": lambda: g.offset(masked, "joined", value=1.0),
        "scale": lambda: g.scale(masked, Mono(), "joined"),
        "score_bias": lambda: g.score_bias(masked, "joined", rows, table, (heads,))}[join]()


@pytest.mark.parametrize("builder", ["softmax", "sink_softmax"])
@pytest.mark.parametrize("join", ["mul", "gain"])
def test_given_keys_do_not_stand_in_for_an_underived_restriction(join, builder):
    # the -inf logits take an unknown sign (a concat with plain keys counts both:
    # `test_a_window_joined_with_unmasked_keys_counts_both`)
    g, _, joined = _joined_window(join)
    with pytest.raises(DerivationError, match=f"the keys of joined are needed: {join} joined "):
        getattr(g, builder)(joined, "probs", mask="none", keys=g.counts.seq)


@pytest.mark.parametrize("join,kept", [("concat", False), ("mul", False), ("gain", False), ("bias", True),
                                       ("offset", True), ("scale", True), ("score_bias", True)])
def test_a_noted_visibility_is_read_only_through_ops_keeping_masked_logits(join, kept):
    g, masked, joined = _joined_window(join, Mono())
    note = Visibility("window", count=4)
    assert noted_visibility(joined, SimpleNamespace(notes={masked: note})) == (note if kept else None)


def test_a_score_bias_keeps_masked_logits():
    g, masked, _, _, heads = _window_graph(Mono())
    biased = g.score_bias(masked, "sb", g.dim("rows", base_size=2), [[min(abs(key - query), 1) for key in range(4)]
                                                                     for query in range(4)], (heads,))
    assert of(biased.producer).visible_keys(biased.producer) == of(masked.producer).visible_keys(masked.producer)


def test_a_score_bias_over_growing_positions_is_refused():
    g, masked, _, _, heads = _window_graph()
    with pytest.raises(DerivationError,
                       match="a fixed index table over growing positions .* needs its row-exposure law"):
        g.score_bias(masked, "sb", g.dim("rows", base_size=2), [[0, 1], [1, 0]], (heads,))


@pytest.mark.parametrize("dims", ["shared", "suffix"])
def test_a_score_bias_table_lands_on_its_own_dims(dims):
    """Executed scores (batch, query, key, groups, heads): a table over the heads, or shared by every dim."""
    g = Graph()
    d, groups, heads, hd = g.dim("d", width=1), g.dim("groups"), g.dim("heads"), g.dim("hd")
    h = g.linear(g.input("x", g.dim("feats"), encoding="dense"), d, "W")
    scores = g.contract(g.linear(h, (groups, heads, hd), "W_q"), g.linear(h, (groups, heads, hd), "W_k"), over=hd,
                        name="scores")
    index = [[min(abs(key - query), 3) for key in range(5)] for query in range(5)]
    op = g.score_bias(scores, "sb", g.dim("rows", base_size=4), index, () if dims == "shared" else (heads,)).producer
    table = torch.arange(4.0) if dims == "shared" else torch.arange(8.0).reshape(4, 2)
    out = of(op).run(op, [torch.zeros(2, 5, 5, 3, 2)], table, None)
    expected = (torch.tensor(index, dtype=torch.float)[:, :, None, None].expand(5, 5, 3, 2) if dims == "shared" else
                torch.stack([2 * torch.tensor(index), 2 * torch.tensor(index) + 1], -1)[:, :, None].expand(5, 5, 3, 2))
    assert torch.equal(out, expected.expand(2, 5, 5, 3, 2).to(out.dtype))


def test_two_masked_logits_added_are_not_combined_where_a_softmax_reads_them():
    with pytest.raises(DerivationError, match="the keys of a are needed: add a combines 2 key restrictions"):
        _shifted_window("add_masked")


def _attended(weights):
    """The keys an attend sums over, its weights ``weights(s)`` of ``s``: the graph ``g``, the window's softmax
    ``window`` (zero weights), an unrestricted softmax ``full``, the masked logits ``masked``, unrestricted scores
    ``other`` and the ``heads`` dim."""
    g, masked, other, v, heads = _window_graph()
    s = SimpleNamespace(g=g, masked=masked, other=other, heads=heads, window=g.softmax(masked, "window", mask="none"),
                        full=g.softmax(other, "full", mask="none"))
    return g.attend(weights(s), v, "att").producer.attrs["keys"]


@pytest.mark.parametrize("weights,keys", [
    (lambda s: s.g.add(s.window, s.full, "sum"), T),                                 # zero outside the union
    (lambda s: s.g.add(s.window, s.g.scale(s.window, Mono(), "w2"), "sum"), Mono()),
    (lambda s: s.g.scale(s.window, Mono(), "w2"), Mono()),                           # a positive scale keeps zeros
    (lambda s: s.g.gain(s.window, "g", (s.heads,)), Mono()),                         # 0 g = 0
    (lambda s: s.g.mul(s.window, s.g.offset(s.full, "o", value=1.0), "prod"), Mono()),
    (lambda s: s.g.dropout(s.window, 0.1, "drop"), Mono()),                          # a kept or dropped 0 stays 0
    (lambda s: s.g.act(s.window, "relu"), Mono()),                                   # phi(0) = 0
    (lambda s: s.g.stop_gradient(s.window), Mono()),                                 # the identity forward
    (lambda s: s.g.reshape(s.window, (s.heads,), "regrouped"), Mono()),              # moves feature entries only
    (lambda s: s.g.add(s.window, s.other, "sum"), T),                                # 0 + y is not 0
    (lambda s: s.g.offset(s.window, "o", value=1.0), T),                             # a shifted zero is not zero
    (lambda s: s.g.bias(s.window, "b"), T),
])
def test_zero_weights_pass_only_through_maps_keeping_zeros(weights, keys):
    assert _attended(weights) == keys


@pytest.mark.parametrize("weights,op", [
    (lambda s: s.g.act(s.window, "hardsigmoid"), "act hardsigmoid(window)"),         # phi(0) = 1/2: the zeros move
    (lambda s: s.g.norm(s.window, "normed", over=Reduction((s.heads,), rank=4)),  # no rule says it keeps zeros
     "norm normed"),
])
def test_zero_weights_through_an_op_not_known_to_keep_or_move_them_are_underived(weights, op):
    with pytest.raises(DerivationError, match=f"the keys of .* are needed: {re.escape(op)} does not keep zero weights at 0"):
        _attended(weights)


def test_weights_carrying_masked_logits_are_refused():
    """-inf weights carry no zeros: the pairs an attend sums over are not derivable."""
    with pytest.raises(DerivationError, match="prod: masked logits read as attention weights"):
        _attended(lambda s: s.g.mul(s.window, s.masked, "prod"))


def test_a_restriction_is_consumed_by_the_attend_that_sums_over_its_keys():
    """Window attention, its residual stream and norm, then a second layer gating its own window weights with a value
    derived from the stream: the first layer's restriction ends at its attend, the second's count is its window."""
    g = Graph(seq=T, positions=T)
    d, hd, heads = g.dim("d", width=1), g.dim("hd"), g.dim("heads")
    h = g.linear(g.input("x", g.dim("feats"), encoding="dense"), d, "W")

    def layer(x, tag):
        scores = g.contract(g.linear(x, (heads, hd), f"Wq{tag}"), g.linear(x, (heads, hd), f"Wk{tag}"), over=hd,
                            name=f"s{tag}")
        window = g.softmax(g.keymask(scores, f"m{tag}", "window", count=4), f"p{tag}", mask="none")
        return window, g.linear(x, (heads, hd), f"Wv{tag}")

    window1, v1 = layer(h, 1)
    first = g.attend(window1, v1, "att1")
    assert first.producer.attrs["keys"] == Mono()
    normed = g.norm(g.add(g.linear(first, d, "Wo1"), h, "stream"), "n1")
    window2, v2 = layer(normed, 2)
    gated = g.mul(window2, g.linear(normed, (heads,), "Wgate"), "gated")
    assert of(first.producer).visible_keys(first.producer) is None
    assert g.attend(gated, v2, "att2").producer.attrs["keys"] == Mono()


def test_position_reduce_over_the_keys_releases_zero_weights_but_over_the_queries_does_not():
    """Layer 1 returns the weights' mass over the keys; layer 2 gates its window weights by it. Summed over the
    queries instead, the key axis stays and the restriction is underived."""
    def gated(axis):
        g, masked, other, v, heads = _window_graph(Mono())
        w1 = g.softmax(masked, "w1", mask="none")
        w1.layout = ("batch", Mono(), Mono(), heads)
        mass = g.position_reduce(w1, "mass", axes=(axis,), operation="sum")
        w2 = g.softmax(g.keymask(other, "m2", "window", count=4), "w2", mask="none")
        return g, g.mul(w2, mass, "gated"), v
    g, product, v = gated(2)
    assert g.attend(product, v, "att").producer.attrs["keys"] == Mono()
    g, product, v = gated(1)
    with pytest.raises(DerivationError, match="the keys of gated are needed: mul gated combines 2 key restrictions"):
        g.attend(product, v, "att")


def test_feature_slices_and_copies_keep_zero_weights_but_position_slices_do_not():
    g, masked, _, _, heads = _window_graph()
    window = g.softmax(masked, "window", mask="none")
    restriction = of(window.producer).visible_keys(window.producer)
    half = g.slice(window, (g.dim("half"),), "half", select={0: (F(0), F(1, 2))})
    copies = g.expand(window, (g.dim("copies", width=1), heads), "copies", new=(0,))
    first = g.slice(window, (heads,), "first_position", position_index=(1, slice(0, 1)))
    assert [of(x.producer).visible_keys(x.producer) for x in (half, copies)] == [restriction, restriction]
    assert of(first.producer).visible_keys(first.producer) == KeyRestriction(
        None, ZERO, "reshape first_position does not keep zero weights at 0")


def test_an_offset_by_zero_keeps_zero_weights_and_a_nonzero_one_shifts_them():
    g, masked, _, _, _ = _window_graph()
    window = g.softmax(masked, "window", mask="none")
    keys = lambda value: of(g.offset(window, f"o{value}", value=value).producer).visible_keys(  # noqa: E731
        g.offset(window, f"p{value}", value=value).producer)
    assert keys(0.0) == of(window.producer).visible_keys(window.producer)
    assert keys(1.0) is None


def test_zero_weights_shifted_by_a_bias_or_a_summand_state_the_assumption():
    from tensor_engine import derive
    from tensor_engine.assumptions import SHIFTED_ZEROS
    stated = {}
    for shift in ("bias", "plain"):
        g, masked, other, v, heads = _window_graph()
        window = g.softmax(masked, "window", mask="none")
        weights = g.bias(window, "b") if shift == "bias" else window
        g.loss(g.linear(g.attend(weights, v, "att"), g.dim("c"), "out"), CROSS_ENTROPY)
        stated[shift] = SHIFTED_ZEROS in derive(g).stated
    assert stated == {"bias": True, "plain": False}


def test_zero_weights_joined_with_an_unrestricted_part_along_positions_show_every_key():
    g, masked, other, _, heads = _window_graph()
    window = g.softmax(masked, "window", mask="none")
    mixed = g.concat([window, other], (heads,), "mixed", along="positions")     # ``other``: no restriction at all
    assert of(mixed.producer).visible_keys(mixed.producer) is None


def test_masked_logits_through_an_activation_are_underived():
    g, masked, _, _, _ = _window_graph()
    activated = g.act(masked, "relu")                   # relu(-inf) = 0: the masked keys would become visible
    assert of(activated.producer).visible_keys(activated.producer) == KeyRestriction(
        None, MASKED, "act relu(masked) does not keep masked logits at -inf")


def test_zero_weights_concatenated_along_features_are_not_derived():
    g = Graph(seq=T, positions=T)
    d, hd = g.dim("d", width=1), g.dim("hd")
    a, b, both = g.dim("a", base_size=2), g.dim("b", base_size=3), g.dim("both", base_size=5)
    h = g.linear(g.input("x", g.dim("feats"), encoding="dense"), d, "W")

    def window_weights(heads, name):
        scores = g.contract(g.linear(h, (heads, hd), f"q{name}"), g.linear(h, (heads, hd), f"k{name}"), over=hd,
                            name=f"s{name}")
        return g.softmax(g.keymask(scores, f"m{name}", "window", count=4), f"p{name}", mask="none")
    joined = g.concat([window_weights(a, "a"), window_weights(b, "b")], (both,), "joined", along="features")
    restriction = of(joined.producer).visible_keys(joined.producer)
    assert restriction.keys is None and restriction.hidden == ZERO and "along features" in restriction.why


def test_zero_weights_summed_with_an_underived_restriction_stay_underived():
    with pytest.raises(DerivationError, match="the keys of sum are needed: mul prod combines 2 key restrictions"):
        _attended(lambda s: s.g.add(s.g.mul(s.window, s.full, "prod"), s.window, "sum"))


def test_masked_logits_concatenated_with_other_parts_are_not_derived():
    g, masked, other, _, heads = _window_graph()
    window = g.softmax(masked, "window", mask="none")
    mixed = g.concat([masked, window], (heads,), "mixed", along="positions")
    restriction = of(mixed.producer).visible_keys(mixed.producer)
    assert restriction.keys is None and restriction.hidden == MASKED


def test_only_a_positive_finite_recorded_scaling_keeps_a_restriction():
    """Base kept masked logits under an inf factor (``c > 0`` only), though finite logits times inf are +-inf or NaN."""
    g, ops = _keymask_graph("window")
    scale = g.scale(ops["masked"].output, Mono(), "scaled").producer
    keeps = lambda: of(scale).hidden_after(scale, MASKED) == KEPT    # noqa: E731
    assert keeps()
    scale.attrs["base_factor"] = -1.0                       # -inf becomes +inf: no restriction is claimed
    assert not keeps()
    scale.attrs["base_factor"] = float("inf")
    assert not keeps()
    scale.attrs["base_factor"] = 1.0
    scale.attrs["table_value"] = [[0.5, 2.0]]
    assert keeps()
    scale.attrs["table_value"] = [[0.5, 0.0]]
    assert not keeps()
    del scale.attrs["table_value"]
    scale.attrs["buffer"] = "factors"                       # a buffer's entries (and signs) are not recorded
    assert not keeps()


def test_a_finite_recorded_scaling_holds_zero_weights_and_a_zero_one_narrows_them():
    g, masked, _, _, _ = _window_graph()
    scale = g.scale(g.softmax(masked, "window", mask="none"), Mono(), "scaled").producer
    after = lambda: of(scale).hidden_after(scale, ZERO)      # noqa: E731
    scale.attrs["base_factor"] = -1.0                       # 0 times a finite factor of either sign stays 0
    assert after() == KEPT
    scale.attrs["table_value"] = [[0.5, 0.0]]               # a zero factor holds the zeros and may zero others
    assert after() == NARROWED
    del scale.attrs["table_value"]
    scale.attrs["base_factor"] = float("inf")               # 0 inf is NaN
    assert after() is None
    scale.attrs["base_factor"] = 1.0
    scale.attrs["table_value"] = [[0.5, float("nan")]]
    assert after() is None


def test_hidden_transfer_uses_the_executed_product_and_divisor():
    """Gain.Valid.compose and gain_action_sound cover the sign cases; check the table and factor wiring."""
    g, masked, _, _, _ = _window_graph()
    scale = g.scale(masked, Mono(), "scaled", base_factor=-1.).producer
    ctx = SimpleNamespace(dtype=DT, factor=lambda op: op.attrs["base_factor"])
    scale.attrs["table_value"] = [-2.]
    p = of(scale)
    data = torch.tensor([float("-inf"), 0., 1.], dtype=DT)
    assert p.hidden_after(scale, MASKED) == p.hidden_after(scale, ZERO) == KEPT
    assert torch.equal(p.run(scale, [data], None, ctx), 2 * data)
    scale.attrs.update(table_value=[0.], table_divide=True)
    assert p.hidden_after(scale, ZERO) is None and p.run(scale, [data], None, ctx)[1].isnan()


def test_concatenating_weight_rows_uses_the_executed_join_axis():
    """The first half witnesses a key for every query only when joining keys, even after normalisation."""
    g, masked, _, _, heads = _window_graph()
    weights = g.softmax(masked, "p", mask="none")
    dropped = g.dropout(weights, 0.2, "drop")
    x = torch.eye(2).reshape(1, 2, 2, 1)
    for name, axis in (("default", None), ("queries", 1), ("keys", 2)):
        op = g.concat([weights, dropped], (heads,), name, along="positions", physical_axis=axis).producer
        actual = of(op).run(op, [x, torch.zeros_like(x)], None, None)
        assert of(op).visible_keys(op).empty == bool((actual == 0).all(2).any())


def test_a_sink_can_leave_no_ordinary_weight_even_with_a_visible_key():
    g, masked, _, _, _ = _window_graph()
    op = g.sink_softmax(masked, "p").producer
    row = torch.tensor([[[[0.], [float("-inf")]]]])
    assert not of(op).run(op, [row], torch.tensor([1000.]), None).any()
    assert of(op).visible_keys(op).empty


def test_a_score_bias_refuses_scores_in_a_physical_layout():
    g, masked, _, _, heads = _window_graph(Mono())
    masked.layout = ("batch", Mono(), heads)                 # a recorded executor order other than the pairwise one
    with pytest.raises(DerivationError, match="scores in the physical layout"):
        g.score_bias(masked, "sb", g.dim("rows", base_size=2), [[0, 1], [1, 0]], (heads,))


@pytest.mark.parametrize("rows,index,message,error", [
    ("fixed", [], "an empty index table", ValueError),
    ("growing", [[0]], "its rows .* must be a fixed count, not scale", DerivationError),
    ("fixed", [[0, 1], [0]], "index must be a rectangular", ValueError),
    ("fixed", [[0, 2]], "index must be a rectangular", ValueError),            # row 2 of 2 rows
    ("fixed", [[0, -2]], "index must be a rectangular", ValueError),
])
def test_score_bias_builder_refuses_malformed_tables(rows, index, message, error):
    g, masked, _, _, heads = _window_graph(Mono())
    table = g.dim("rows", base_size=2) if rows == "fixed" else g.dim("rows", width=1)
    with pytest.raises(error, match=message):
        g.score_bias(masked, "sb", table, index, (heads,))


def test_a_restricted_softmax_takes_no_mask_of_its_own():
    g, ops = _keymask_graph("window")
    with pytest.raises(ValueError, match="mask='none'"):
        g.softmax(ops["masked"].output, "again")


def test_keymask_rules_are_the_identity_and_the_selector_gets_nothing():
    g = Graph()
    d, hd = g.dim("d", width=1), g.dim("hd")
    h = g.linear(g.input("x", g.dim("feats"), encoding="dense"), d, "W")
    s = g.contract(g.linear(h, hd, "W_q"), g.linear(h, hd, "W_k"), over=hd, name="s")
    sel = g.contract(g.linear(h, hd, "W_a"), g.linear(h, hd, "W_b"), over=hd, name="sel")
    op = g.keymask(s, "m", "topk", selector=sel, count=2).producer
    X, G = Mono.of(width=F(-1, 2)), Mono.of(width=-1)
    assert rules.forward(op, [X, Mono()], None, _Ctx()) == [X]
    assert rules.delta(op, [X, Mono()], [G, Mono()], None, _Ctx()) == [G]
    assert rules.backward(op, [X, Mono()], G, None, None, Assumptions()) == [G]        # nothing for the selector
    assert of(op).backward_zero(op, [False, False], None) == ([False, True], None)
    with pytest.raises(ValueError, match="selector"):
        g.keymask(s, "bad", "window", selector=sel, count=2)
    with pytest.raises(ValueError, match="prefix"):
        heads = g.dim("heads")
        g.keymask(sel, "bad2", "topk", selector=g.contract(g.linear(h, (heads, hd), "W_c"),
                                                           g.linear(h, (heads, hd), "W_e"), over=hd, name="s2"),
                  count=2)


def test_a_topk_selector_without_an_objective_leaves_its_parameters_untrained():
    from tensor_engine.onset import onset
    g = Graph()
    d, hd = g.dim("d", width=1), g.dim("hd")
    h = g.linear(g.input("x", g.dim("feats"), encoding="dense"), d, "W")
    s = g.contract(g.linear(h, hd, "W_q"), g.linear(h, hd, "W_k"), over=hd, name="s")
    sel = g.contract(g.linear(h, hd, "W_a"), g.linear(h, hd, "W_b"), over=hd, name="sel")
    probs = g.softmax(g.keymask(s, "m", "topk", selector=sel, count=2), "p", mask="none")
    g.loss(g.linear(g.attend(probs, g.linear(h, hd, "W_v"), "att"), g.dim("c"), "out"))
    assert set(onset(g).unused) == {"W_a", "W_b"}
    g.loss(sel)                                                      # its own objective trains it
    assert onset(g).unused == []


def _reselection_decision(d):
    assert SELECTION_FIXED in d.stated
    assert all(item.name != SELECTION_FIXED.name for item in d.decided)
    decision, = (item for item in d.decided if item.name == RESELECTION_UPPER_BOUND.name)
    return decision


def _assert_selection_upper_bound(d, attend):
    decision = _reselection_decision(d)
    assert decision.outcome is Decision.DERIVED
    assert attend in decision.reason and CONVEX_COMBINATION_DIAMETER.name in decision.reason
    assert "convex combinations over fixed key counts" in decision.reason
    assert "held change reaching the values' scale" in decision.reason
    return decision


def test_conformance_refuses_the_selection_bound_without_a_sink_even_with_a_joined_window():
    from tensor_engine.primitives.keymask import conformance_graph
    d = derive_for(conformance_graph(), ADAM)
    assert AUXILIARY_SELECTOR_OBJECTIVE in d.stated
    decision = _reselection_decision(d)
    assert decision.outcome is Decision.FAILED
    assert "probs (softmax)" in decision.reason and "guaranteed finite slot" in decision.reason


def _selector_boundary_graph(seq=Mono(), window=None, auxiliary=True, *, score_window=False, sink=True,
                             growing_window=False, growing_topk=False, topk_keys=None, objective_top1=False,
                             sink_zero=True, independent_selector=False):
    g = Graph(seq=seq)
    f, h, i = g.dim("features", width=1), g.dim("head"), g.dim("selector")
    x = g.input("x", f, encoding="dense")
    q, v = g.linear(x, h, "W_q"), g.linear(x, h, "W_v")
    if independent_selector:
        index_q = index_k = g.input("selector_input", f, encoding="dense")
    else:
        index_q, index_k = g.stop_gradient(q, "q_detached"), g.stop_gradient(v, "v_detached")
    iq = g.linear(index_q, i, "W_iq")
    ik = g.linear(index_k, i, "W_ik")
    index = g.contract(iq, ik, over=i, name="index")
    if window is not None:
        index = g.keymask(index, "index_window", "window", count=window)
    if auxiliary:
        objective_scores = g.keymask(index, "index_top1", "topk", count=1, selector=index) if objective_top1 else index
        g.loss(objective_scores, CROSS_ENTROPY)        # a pairwise cross-entropy over its keys
    scores = g.contract(q, v, over=h, name="scores")
    masked = g.keymask(scores, "score_window", "window", count=1) if score_window else scores
    count = g.dim("topk", seq=1) if growing_topk else (1 if score_window else 2)
    selected = g.keymask(masked, "selected", "topk", count=count, keys=topk_keys, selector=index)
    logits = selected
    if growing_window:
        near = g.keymask(scores, "near", "window", count=g.dim("near_width", seq=1))
        logits = g.concat([near, selected], selected.dims, "joint_scores", along="positions")
        v = g.concat([v, v], v.dims, "joint_values", along="positions")
    probs = g.sink_softmax(logits, "probs", sink="sink", zero_init=sink_zero) if sink else g.softmax(logits, "probs", mask="none")
    output = g.attend(probs, v, "attended")
    g.loss(output, CROSS_ENTROPY)
    g.return_inputs.append(output)
    return g, selected


@pytest.mark.parametrize("independent", [False, True], ids=["detached_values", "independent_selector"])
def test_only_a_selector_sharing_sources_with_values_states_the_value_scale(independent):
    g, _ = _selector_boundary_graph(independent_selector=independent)
    d = derive_for(g, ADAM)
    assert AUXILIARY_SELECTOR_OBJECTIVE in d.stated
    decision = _assert_selection_upper_bound(d, "attended")
    assert (RESELECTION_VALUE_SCALE in d.stated) is not independent
    assert (RESELECTION_VALUE_SCALE.name in decision.reason) is not independent
    assert ("disjoint upstream sources" in decision.reason) is independent


@pytest.mark.parametrize("sink", [False, True])
def test_reselection_can_empty_a_one_key_window_without_a_sink(sink):
    g, _ = _selector_boundary_graph(score_window=True, sink=sink)
    d = derive_for(g, ADAM)
    if sink:
        _assert_selection_upper_bound(d, "attended")
    else:
        decision = _reselection_decision(d)
        assert decision.outcome is Decision.FAILED
        assert "probs (softmax)" in decision.reason and "guaranteed finite slot" in decision.reason


def test_reselection_upper_bound_requires_a_fixed_attended_count():
    g, _ = _selector_boundary_graph(seq=T, growing_window=True)
    decision = _reselection_decision(derive_for(g, ADAM))
    assert decision.outcome is Decision.FAILED and "attended key count seq is not fixed" in decision.reason


def test_reselection_upper_bound_refuses_growing_topk_even_with_a_fixed_attended_count():
    g, selected = _selector_boundary_graph(growing_topk=True)
    assert selected.producer.attrs["keys"] == g.tensors["attended"].producer.attrs["keys"] == Mono()
    decision = _reselection_decision(derive_for(g, ADAM))
    assert decision.outcome is Decision.FAILED and "top-k count seq is not fixed" in decision.reason


def test_reselection_upper_bound_refuses_a_growing_declared_keymask_count():
    g, _ = _selector_boundary_graph(seq=T, topk_keys=T)
    decision = _reselection_decision(derive_for(g, ADAM))
    assert decision.outcome is Decision.FAILED and "top-k declared key count seq is not fixed" in decision.reason


def test_selection_stays_stated_when_only_the_selector_moves():
    g, _ = _selector_boundary_graph(sink_zero=False)       # a frozen sink must not be identically zero
    g.freeze("W_q", "W_v", "sink")
    d = derive_for(g, ADAM)
    assert {"W_iq", "W_ik"} <= d.stepped
    assert d.delta["attended"] is None
    decision = _reselection_decision(d)
    assert decision.outcome is Decision.FAILED and "attended: no held change" in decision.reason


def test_selection_stays_stated_with_another_first_consumer():
    g, selected = _selector_boundary_graph(auxiliary=False)
    g.return_inputs.append(g.stop_gradient(selected, "exposed"))
    d = derive_for(g, ADAM)
    assert AUXILIARY_SELECTOR_OBJECTIVE not in d.stated
    decision = _reselection_decision(d)
    assert decision.outcome is Decision.FAILED and "exposed (stop_gradient)" in decision.reason


@pytest.mark.parametrize("window", [None, 2])
def test_the_selector_loss_seed_uses_the_visible_count(window):
    g, _ = _selector_boundary_graph(seq=T, window=window)
    d = derive_for(g, ADAM)
    failures = [item for item in d.decided if item.name == AUXILIARY_SELECTOR_OBJECTIVE.name]
    if window is None:
        assert AUXILIARY_SELECTOR_OBJECTIVE not in d.stated
        failure, = failures
        assert failure.outcome is Decision.FAILED
        assert "under the cross-entropy reading" in failure.reason and "seq" in failure.reason and "1/keys" in failure.reason
    else:
        assert AUXILIARY_SELECTOR_OBJECTIVE in d.stated and not failures


@pytest.mark.parametrize("seq,window,top1", [(T, None, False), (T, 2, False), (T, 1, False), (T, None, True),
                                              (Mono(), None, False)])
def test_a_key_reading_seed_is_attained_exactly_where_the_selector_premise_holds(seq, window, top1):
    """`seed_attained` reads a key-reading cross-entropy's classes as its visible keys, as the selector premise does."""
    g, _ = _selector_boundary_graph(seq=seq, window=window, objective_top1=top1)
    (t,) = [t for t in g.loss_inputs if t not in g.return_inputs]
    assert seed_attained(g, t) is (AUXILIARY_SELECTOR_OBJECTIVE in derive_for(g, ADAM).stated)


@pytest.mark.parametrize("window,top1,name", [(1, False, "index_window"), (None, True, "index_top1")])
def test_single_visible_key_refuses_the_unit_selector_loss_seed(window, top1, name):
    g, _ = _selector_boundary_graph(seq=T, window=window, objective_top1=top1)
    d = derive_for(g, ADAM)
    assert AUXILIARY_SELECTOR_OBJECTIVE not in d.stated
    failure, = (item for item in d.decided if item.name == AUXILIARY_SELECTOR_OBJECTIVE.name)
    assert failure.outcome is Decision.FAILED
    assert f"{name}: a visible key count capped at one" in failure.reason
    assert "zero gradient on nonempty rows under the cross-entropy reading" in failure.reason


@pytest.mark.parametrize("masked", [False, True], ids=["contraction", "mask"])
def test_the_loss_seed_detects_a_singleton_dim(masked):
    from tensor_engine.solve import _auxiliary_loss_premises

    g = Graph()
    one = g.dim("one_key", base_size=1)
    features = g.dim("features")
    x = g.input("x", features, encoding="dense")
    count = {} if masked else {"key_count": one}
    scores = g.contract(x, x, over=features, name="scores", **count)
    loss = g.keymask(scores, "window", "window", count=one) if masked else scores
    g.loss(loss)
    d = SimpleNamespace(graph=g, stated=(), decided=())
    _auxiliary_loss_premises(d)
    assert AUXILIARY_SELECTOR_OBJECTIVE not in d.stated
    failure, = d.decided
    assert failure.name == AUXILIARY_SELECTOR_OBJECTIVE.name and failure.outcome is Decision.FAILED
    assert f"{loss.name}: a visible key count capped at one" in failure.reason


@pytest.mark.parametrize("pairwise", [True, False], ids=["inferred_count", "unknown_layout"])
def test_the_selector_loss_reports_an_underived_visible_count(pairwise):
    from tensor_engine.solve import _auxiliary_loss_premises

    g = Graph()
    scores = g.input("selector", (), encoding="dense")
    if pairwise:
        scores.layout = ("batch", g.counts.seq, "infer")
    g.loss(scores)
    d = SimpleNamespace(graph=g, stated=(), decided=())
    _auxiliary_loss_premises(d)
    assert AUXILIARY_SELECTOR_OBJECTIVE not in d.stated
    failure, = d.decided
    assert failure.name == AUXILIARY_SELECTOR_OBJECTIVE.name
    assert failure.outcome is Decision.FAILED and "selector: visible key count not derived" in failure.reason


@pytest.mark.parametrize("shared_ranking", [True, False])
def test_executed_topk_attention_flip_bound(shared_ranking):
    from tensor_engine.validate import HeldSelection

    rng = torch.Generator().manual_seed(23)
    batch, heads, queries, near_keys, far_keys, width = 128, 2, 4, 4, 7, 5

    def normal(*shape):
        return torch.randn(*shape, dtype=DT, generator=rng)

    def draw():
        selector = normal(batch, queries, far_keys)
        near = normal(batch, heads, queries, near_keys)
        far = normal(batch, heads, queries, far_keys)
        values = normal(batch, 1, near_keys + far_keys, width)
        return selector, near, far, values, normal(heads)

    def attend(selector, near, far, values, sink):
        if shared_ranking:
            far = selector[:, None].expand_as(far)
        near = keymask(near, "window", count=3)
        far = keymask(far, "topk", count=2, selector=selector)
        weights = sink_softmax(torch.cat([near, far], dim=-1), sink)
        return weights @ values, weights, far.isfinite()

    before = draw()
    after = tuple(x + 0.75 * step for x, step in zip(before, draw()))
    with HeldSelection() as held:
        y0, _, old = attend(*before)
        held.rewind()
        yh, ph, held_mask = attend(*after)
    y1, p1, new = attend(*after)
    assert torch.equal(old, held_mask)
    changed = (old != new).any(dim=-1)
    assert changed.any() and (~changed).any()

    values = after[3]
    flip = (p1 - ph) @ values
    torch.testing.assert_close(y1 - y0, (yh - y0) + flip, atol=1e-14, rtol=1e-14)
    flip_norm = torch.linalg.vector_norm(y1 - yh, dim=-1)
    with_sink = torch.cat([values, torch.zeros_like(values[..., :1, :])], dim=-2)
    pairs = with_sink.unsqueeze(-2) - with_sink.unsqueeze(-3)
    visible = (ph > 0) | (p1 > 0)
    support = torch.cat([visible, torch.ones_like(visible[..., :1])], dim=-1)
    supported_pairs = support.unsqueeze(-1) & support.unsqueeze(-2)
    distances = torch.linalg.vector_norm(pairs, dim=-1).unsqueeze(-3)
    diameter = distances.masked_fill(~supported_pairs, 0).amax(dim=(-2, -1))
    assert (flip_norm <= diameter).all()
    entering = (p1[..., near_keys:] * (new & ~old)).sum(dim=-1)
    leaving = (ph[..., near_keys:] * (old & ~new)).sum(dim=-1)
    assert (flip_norm <= diameter * torch.maximum(entering, leaving)).all()
    assert (flip_norm[changed] > 0).all()  # a zero gate mass fails the bound on every changed row
    if shared_ranking:
        assert (flip_norm <= diameter * entering).all()
    else:
        assert (flip_norm > diameter * entering).any()


# ----- concat along keys, executed -----------------------------------------------------------------------------------

def test_concat_along_positions_runs_on_activations_and_on_keys():
    from tensor_engine.primitives.keymask import conformance_graph
    g = conformance_graph()
    ops = {op.output.name: op for op in g.ops}
    restriction = of(ops["scores"]).visible_keys(ops["scores"])
    assert ops["scores"].kind == "concat" and (restriction.keys, restriction.queries, restriction.hidden) == (
        Mono(), Mono(), MASKED)
    run = of(ops["scores"]).run
    a, b = torch.randn(2, 6, 6, 4), torch.randn(2, 6, 3, 4)            # pairwise: (batch, queries, keys, heads)
    assert run(ops["scores"], [a, b], None, None).shape == (2, 6, 9, 4)
    a, b = torch.randn(2, 6, 4, 8), torch.randn(2, 3, 4, 8)            # activations: (batch, positions, heads, hd)
    assert run(ops["values"], [a, b], None, None).shape == (2, 9, 4, 8)


def test_the_v4_style_graph_executes_with_its_objective():
    """One forward / backward / step of the keymask conformance graph: the joint softmax over the window and the
    selected compressed keys, the indexer trained only by its objective (detached input)."""
    from tensor_engine.primitives.keymask import conformance_graph
    from tensor_engine.validate import measure, seed_mean
    base = {"feats": 16, "d": 32, "heads": 4, "head_dim": 8, "index_dim": 8, "block": 2, "classes": 8}
    _, _, data, _ = measure(conformance_graph(), ADAM, "width", (1, 2), base, {}, seq=8, batch=2, seeds=1)
    for key in [("forward", "far"), ("grad", "selector"), ("param", "W_qi"), ("delta", "attended"),
                ("forward", "probs")]:
        assert math.isfinite(seed_mean(key[0], data[2][key])) and seed_mean(key[0], data[2][key]) > 0, key


# ----- sink_softmax ---------------------------------------------------------------------------------------------------

def test_sink_softmax_weights_sum_to_one_minus_the_sink():
    torch.manual_seed(0)
    s, b = torch.randn(2, 3, 5, 7, dtype=DT), torch.randn(3, dtype=DT)
    p = sink_softmax(s, b)
    p_sink = 1 / (1 + (s - b.view(1, 3, 1, 1)).exp().sum(-1))
    assert torch.allclose(p.sum(-1), 1 - p_sink)
    full = torch.softmax(torch.cat([s, b.view(1, 3, 1, 1).expand(2, 3, 5, 1)], -1), -1)
    assert torch.allclose(p, full[..., :-1])
    pc = sink_softmax(s, b, causal=True)
    assert (pc[..., 0, 1:] == 0).all() and torch.allclose(pc[..., 0, 0], 1 / (1 + (b.view(1, 3) - s[..., 0, 0]).exp()))


def test_sink_gradient_is_minus_p_sink_times_the_weighted_mean():
    torch.manual_seed(1)
    s, g = torch.randn(1, 4, 6, dtype=DT), torch.randn(1, 4, 6, dtype=DT)       # (batch, queries, keys), no heads
    b = torch.tensor(0.3, dtype=DT, requires_grad=True)
    weights = sink_softmax(s, b)
    (weights * g).sum().backward()
    p = weights.detach()
    p_sink = 1 - p.sum(-1)
    assert torch.allclose(b.grad, (-(p_sink * (p * g).sum(-1))).sum())


@pytest.mark.parametrize("keys", [Mono.of(q=2), Mono.of(mem=1)], ids=["comparable", "incomparable"])
def test_blocks_count_the_scores_queries(keys):
    """Block causality shows a query about Q / r entries, Q the scores' own query count (their contraction's given
    count, not the graph's seq); within the keys the scores show, else refused where the two are incomparable."""
    g = Graph()
    d, hd, r = g.dim("d", width=1), g.dim("hd"), g.dim("r", base_size=4)
    x = g.linear(g.input("x", g.dim("f")), (d, hd), "W")
    scores = g.contract(x, x, over=hd, name="s", keys=keys, queries=Mono.of(q=1))
    if keys == Mono.of(mem=1):
        with pytest.raises(DerivationError, match="give keys"):
            g.keymask(scores, "m", "blocks", block=r)
    else:
        assert g.keymask(scores, "m", "blocks", block=r).producer.attrs["keys"] == Mono.of(q=1)


class SinkHead(nn.Module):
    """Two heads of sink attention over a growing sequence."""
    def __init__(self, width, seq):
        super().__init__()
        self.width, self.seq = width, seq
        self.q, self.k, self.v = (nn.Linear(width, 16, bias=False) for _ in range(3))
        self.sink = nn.Parameter(torch.zeros(2))

    def forward(self, x):
        B, T, _ = x.shape
        q, k, v = (w(x).view(B, T, 2, 8).transpose(1, 2) for w in (self.q, self.k, self.v))
        probs = sink_softmax(q @ k.transpose(-1, -2) * 8 ** -0.5, self.sink, causal=True)
        return (probs @ v).transpose(1, 2).reshape(B, T, 16)


def test_a_traced_sink_is_used_once_per_row():
    """The sink logit enters each (batch, query) row's normaliser once, as the Graph builder counts it: its uses grow
    as the queries' projection's (per position), not with the keys too."""
    from tensor_engine.frontend import trace
    g = trace(SinkHead, lambda m: (torch.randn(2, m.seq, m.width),), widths=None,
              axes={"width": (8, 16), "seq": (6, 12)}, layouts={"x": "BTF"}, objective=CROSS_ENTROPY).graph
    sink, = (op for op in g.ops if op.kind == "sink_softmax")
    query, = (op for op in g.ops if op.param is not None and op.param.name == "q.weight")
    assert sink.attrs["uses"] == query.attrs["uses"] == Mono.of(seq=1)



class RectangularSinkHead(SinkHead):
    """`SinkHead`'s causal sink, its queries and keys from inputs of independently scaled lengths."""
    def __init__(self, width, query, key):
        super().__init__(width, key)
        self.queries = query

    def forward(self, query, memory):
        (B, Q, _), K = query.shape, memory.shape[1]
        q = self.q(query).view(B, Q, 2, 8).transpose(1, 2)
        k, v = (w(memory).view(B, K, 2, 8).transpose(1, 2) for w in (self.k, self.v))
        probs = sink_softmax(q @ k.transpose(-1, -2) * 8 ** -0.5, self.sink, causal=True)
        return (probs @ v).transpose(1, 2).reshape(B, Q, 16)


def test_a_traced_causal_sink_row_sees_the_fewer_queries_keys():
    """A causal (top-left) row sees min(queries, keys) keys: the queries where every build has fewer, as on the other
    traced attention routes."""
    from tensor_engine.frontend import trace
    g = trace(RectangularSinkHead, lambda m: (torch.randn(2, m.queries, m.width), torch.randn(2, m.seq, m.width)),
              widths=None, axes={"width": (8, 16), "query": (2, 4), "key": (16, 32)}, layouts={"query": "BTF", "memory": "BTF"},
              objective=CROSS_ENTROPY).graph
    sink, = (op for op in g.ops if op.kind == "sink_softmax")
    assert (sink.attrs["mask"], sink.attrs["keys"]) == ("causal", Mono.of(query=1))

def test_sink_rules():
    g = Graph(seq=T)
    d, heads, hd = g.dim("d", width=1), g.dim("heads", width=1), g.dim("hd")
    h = g.linear(g.input("x", g.dim("feats"), encoding="dense"), d, "W")
    s = g.contract(g.linear(h, (heads, hd), "W_q"), g.linear(h, (heads, hd), "W_k"), over=hd, name="s")
    probs = g.sink_softmax(s, "p", mask="causal")
    op = probs.producer
    att = g.attend(probs, g.linear(h, (heads, hd), "W_v"), "att")
    assert g.params["p_sink"].shape == (heads,) and att.producer.attrs["keys"] == T
    p = rules.ParamScales(None, Mono(), Mono())
    assert rules.forward(op, [Mono()], p, _Ctx()) == [-T]
    G = Mono.of(width=-1)
    assert rules.backward(op, [Mono()], G, p, None, Assumptions()) == [G - T]
    assert rules.delta(op, [Mono()], [None], p, _Ctx()) == [-T * 2]                     # -p_k p_sink db
    training = resolve_assumptions(g, Assumptions())
    assert rules.param_activation(op, [Mono()], training) == -T                         # training: aligned mean
    init = resolve_assumptions(g, Assumptions(gradient_scale="init"))
    assert rules.param_activation(op, [Mono()], init) == -T * F(3, 2)


# ----- stop_gradient ---------------------------------------------------------------------------------------------------

def test_stop_gradient_blocks_the_gradient_only():
    from tensor_engine.primitives.stop_gradient import conformance_graph
    g = conformance_graph()
    d = derive_for(g, ADAM)
    assert d.issues == []
    op = next(o for o in g.ops if o.kind == "stop_gradient")
    assert rules.backward(op, [Mono()], Mono(), None, None, Assumptions()) == []
    # the trunk's gradient is the main loss's only: the same as without the auxiliary head
    g2 = Graph()
    feats, dd = g2.dim("feats"), g2.dim("d", width=1)
    h = g2.act(g2.linear(g2.input("x", feats, encoding="dense"), dd, "W_in"), "relu", "h")
    g2.loss(g2.linear(g2.linear(h, dd, "W_hidden"), g2.dim("classes"), "W_out"))
    d2 = derive_for(g2, ADAM)
    assert d.grad["h"] == d2.grad["h"] and d.params["W_in"].grad == d2.params["W_in"].grad
    x = torch.randn(3, requires_grad=True)
    assert stop_gradient(x).requires_grad is False


# ----- predictions (unit scaling) --------------------------------------------------------------------------------------

def test_visibility_moments_read_each_rows_visible_keys():
    S, M, _ = attend_moments(6, 6, 0.0, Visibility("causal"))
    assert all(abs(S[t] - 1 / (t + 1)) < 1e-12 for t in range(6)) and M[1, 4] == 1 / 5     # rows 1, 4 share 2 of 2 x 5
    S, M, _ = attend_moments(6, 6, 0.0, Visibility("window", count=2))
    assert S[0] == 1.0 and abs(S[3] - 0.5) < 1e-12 and M[0, 3] == 0      # 1 then 2 equal keys; disjoint windows
    joint = Visibility.join([Visibility("window", count=2), Visibility("blocks", block=2)])
    assert joint.keys(8) == 8 + 4 and joint.mask(8)[5].sum() == 2 + 2


def test_a_topk_part_over_declared_keys_is_laid_out_over_them():
    """A top-k over T // 2 pooled keys, its selector not keymasked: `Keymask.predict` notes the scores' declared key
    count, so the joint visibility lays the part over 4 keys, not T = 8 (its selections' row overlap), and refuses a
    key count its parts do not sum to."""
    g = Graph()
    hd, block = g.dim("head_dim"), g.dim("block", base_size=2)
    q, kv = g.input("q", hd), g.input("kv", hd)
    pooled = g.contract(q, kv, over=hd, name="scores_far", key_count=("floordiv", None, block))
    far = g.keymask(pooled, "far", "topk", selector=g.contract(g.input("qi", hd), g.input("ki", hd), over=hd,
                                                               name="index"), count=2).producer
    ctx = SimpleNamespace(notes={}, position_count=lambda expr: 8 // 2)
    of(far).predict(far, [(1.0, 0.0), (1.0, 0.0)], ctx)
    joint = Visibility.join([Visibility("window", count=4), ctx.notes[far.output]])
    shown = joint.mask(8, 8 + 4)
    assert shown.shape == (8, 12) and (shown[:, 8:].sum(axis=1) == 2).all()
    with pytest.raises(ValueError, match=r"joint visibility over 16 keys: its parts have \[8, 4\]"):
        joint.mask(8, 16)


def test_predicted_rms_rejects_attention_whose_values_are_its_keys():
    """Values = keys (V4's shared K = V head): the attention weights are not independent of the values, which the
    attend's init moment reads them as (claims.ATTEND_MEAN_PLUS_NOISE). The fixed-size input's norm also couples the
    top-k selector with the scores it masks (findings 2026-11-01), which rejects first."""
    from tensor_engine.primitives.keymask import conformance_graph
    from tensor_engine.torch_model import GraphModel, Shape
    g = conformance_graph()
    assert [str(c) for c in correlated_operands(g)[0]] == [
        "far: keymask reads scores_far and selector as independent at init, but both read 'x' at the same coordinates",
        "grouped: keymask reads scores_grouped and selector as independent at init, but both read 'x' at the same "
        "coordinates",
        "attended: attend reads probs and values as independent at init, but both read 'W_kv', 'W_z' at the same "
        "coordinates"]
    d = derive_for(g, ADAM)
    base = {"feats": 16, "d": 32, "heads": 4, "head_dim": 8, "index_dim": 8, "block": 2, "classes": 8}
    model = GraphModel(g, d, parameterize(d, ADAM), Shape(base, {"width": 1.0}, {}))
    with pytest.raises(DerivationError, match="^far: keymask .*: its init moment has no rule for correlated "
                                                  "operands$"):
        model.predicted_rms(8)


def test_predicted_rms_rejects_attention_whose_values_are_its_keys_at_attend():
    """From i.i.d. input coordinates no fixed-size norm couples the selector with its scores: the shared K = V head is
    the only correlated read, and attend's own init moment rejects it."""
    from tensor_engine.torch_model import GraphModel, Shape
    g = _v4_graph(True, separate_values=False)
    assert [c.op for c in correlated_operands(g)[0]] == ["attended"]
    d = derive_for(g, ADAM)
    base = {"feats": 16, "d": 32, "heads": 4, "head_dim": 8, "index_dim": 8, "block": 2, "classes": 8}
    model = GraphModel(g, d, parameterize(d, ADAM), Shape(base, {"width": 1.0}, {}))
    with pytest.raises(DerivationError, match="^attended: attend .*: its init moment has no rule for correlated "
                                                  "operands$"):
        model.predicted_rms(8)


def _v4_graph(growing_input: bool, separate_values: bool = True) -> Graph:
    """`keymask.conformance_graph` from a fixed-size input or (``growing_input``) one of the width's i.i.d.
    coordinates, with the values projected apart from the keys (their own block pooling) or (not
    ``separate_values``) equal to them."""
    g = Graph()
    feats, d, heads, hd = g.dim("feats"), g.dim("d", width=1), g.dim("heads", width=1), g.dim("head_dim")
    di, block = g.dim("index_dim"), g.dim("block")
    h = g.linear(g.input("x", d if growing_input else feats, encoding="dense"), d, "W_in")
    q, kv = g.linear(h, (heads, hd), "W_q"), g.linear(h, (heads, hd), "W_kv")
    kv_pooled = g.pool(kv, g.linear(h, (heads, hd), "W_z", zero_init=True), block, "kv_pooled")
    values = [kv, kv_pooled]
    if separate_values:
        v = g.linear(h, (heads, hd), "W_v")
        values = [v, g.pool(v, g.linear(h, (heads, hd), "W_zv", zero_init=True), block, "v_pooled")]
    near = g.keymask(g.contract(q, kv, over=hd, name="scores_near"), "near", "window", count=4)
    detached = g.stop_gradient(h, "h_detached")
    qi = g.norm(g.linear(detached, di, "W_qi"), "qi", gain=False)
    ki = g.norm(g.pool(g.linear(detached, di, "W_ki"), g.linear(detached, di, "W_zi", zero_init=True), block,
                       "ki_pooled", bias=False), "ki", gain=False)
    selector = g.keymask(g.contract(qi, ki, over=di, name="index"), "selector", "blocks", block=block)
    g.loss(selector)
    pooled_keys = ("floordiv", None, block)          # the executed key counts: T // block pooled, T + T // block joined
    far = g.keymask(g.contract(q, kv_pooled, over=hd, name="scores_far", key_count=pooled_keys), "far", "topk",
                    selector=selector, count=2)
    keys = ("add", None, pooled_keys)
    probs = g.softmax(g.concat([near, far], (heads,), "scores", along="positions"), "probs", mask="none",
                      key_count=keys)
    values = g.concat(values, (heads, hd), "values", along="positions")
    g.loss(g.linear(g.attend(probs, values, "attended", key_count=keys), g.dim("classes"), "W_out"))
    return g


def test_predicted_rms_runs_through_the_new_primitives():
    """From i.i.d. input coordinates nothing is read through a shared fixed-size norm: the prediction runs; from a
    fixed-size input the selector and its scores share its norm (findings 2026-11-01) and reject."""
    from tensor_engine.torch_model import GraphModel, Shape
    found, stated = correlated_operands(_v4_graph(False))
    assert [c.op for c in found] == ["far"]
    # the values read x only through a random map of its fixed features: attend reads them given x
    assert "attended" in next(s.at for s in stated if s.name == GIVEN_INPUT.name)
    g = _v4_graph(True)
    assert correlated_operands(g)[0] == []
    d = derive_for(g, ADAM)
    base = {"feats": 16, "d": 32, "heads": 4, "head_dim": 8, "index_dim": 8, "block": 2, "classes": 8}
    ratios = []
    for seed in range(WEIGHT_DRAWS):
        torch.manual_seed(seed)
        model = GraphModel(g, d, parameterize(d, ADAM), Shape(base, {"width": 1.0}, {}))
        rms = model.predicted_rms(8)
        assert all(math.isfinite(v[0]) for name, v in rms.items() if name not in ("probs",)), rms
        # the pooled values: an average of 2 independent positions at uniform weights (zero-init logits)
        _, rec = model(None, record=True, inputs={"x": torch.randn(64, 8, 32)})
        ratios.append(rec["kv_pooled"][0].pow(2).mean().sqrt().item() / rms["kv_pooled"][0])
    assert abs(np.mean(ratios) - 1) < bands.mean(ratios), ratios


def _random_bias_pool(overlap: bool, seed: int = 0):
    from tensor_engine.torch_model import GraphModel, Shape
    g = Graph()
    d, d2, block = g.dim("d", width=1), g.dim("d2", width=1), g.dim("block")
    values = g.linear(g.input("x", g.dim("feats"), encoding="dense"), d2 if overlap else d, "W")
    pooled = g.pool(values, g.linear(g.input("y", g.dim("feats2"), encoding="dense"), values.dims, "W_z", zero_init=True),
                    block, "pooled", overlap=overlap, out=(d,) if overlap else None, zero_init=False)
    g.loss(g.linear(pooled, g.dim("classes"), "W_out"))
    derivation = derive_for(g, ADAM)
    torch.manual_seed(seed)
    base = {"feats": 16, "feats2": 16, "d": 256, "d2": 512, "block": 4, "classes": 8}
    return GraphModel(g, derivation, parameterize(derivation, ADAM), Shape(base, {"width": 1.0}, {}))


def _pooled_rms_over_predicted(overlap: bool, positions: int, interior: slice) -> tuple[float, list[float]]:
    """The prediction and, per weight draw, the executed pooled rms over it (``interior``: the positions read)."""
    ratios = []
    for seed in range(WEIGHT_DRAWS):
        model = _random_bias_pool(overlap, seed)
        with torch.no_grad():
            _, rec = model(None, record=True,
                           inputs={"x": torch.randn(256, positions, 16), "y": torch.randn(256, positions, 16)})
        predicted = model.predicted_rms(positions)["pooled"][0]
        ratios.append(rec["pooled"][0][:, interior].pow(2).mean().sqrt().item() / predicted)
    return predicted, ratios


def test_a_random_pooling_bias_widens_the_logits_of_the_prediction():
    """The bias differs between a block's slots and is independent of the zero-init logits: i.i.d. logits of its std, so the
    weights spread and the pooled power rises above the uniform average's (x^2 / n)."""
    predicted, ratios = _pooled_rms_over_predicted(overlap=False, positions=16, interior=slice(None))
    assert predicted > 0.5 * 1.01
    assert np.mean(ratios) == pytest.approx(1, abs=bands.mean(ratios))


def test_a_random_bias_on_overlapped_pooling_widens_its_2r_logits():
    """With overlap an output pools 2r slots whose bias entries are distinct (the two blocks read its two channel halves):
    i.i.d. logits again, so interior outputs match; the first output (no previous block) pools r and is left out."""
    _, ratios = _pooled_rms_over_predicted(overlap=True, positions=32, interior=slice(1, None))
    assert np.mean(ratios) == pytest.approx(1, abs=bands.mean(ratios))


# ----- the frontend: a DeepSeek-V4-style compressed-attention block ----------------------------------------------------

class CompressedAttention(nn.Module):
    """V4-style core attention in miniature: queries from a low-rank latent with a parameterless per-head RMSNorm,
    one shared K = V head (RMSNorm), a causal window over the raw keys, block-pooled (overlapped, positional-bias)
    compressed keys selected by a top-k over a one-head indexer (detached input, RMS-normalised, its scores masked to
    complete earlier blocks and trained by an objective of its own), one softmax over both key sets with a per-head
    sink, scale head_dim^-1/2."""

    def __init__(self, width, head_dim=8, ratio=2, window=4, topk=2, index_dim=8):
        super().__init__()
        self.heads, self.hd, self.ratio, self.window, self.topk, self.di = width // head_dim, head_dim, ratio, \
            window, topk, index_dim
        latent = width // 2
        self.wq_a, self.q_norm = nn.Linear(width, latent, bias=False), nn.RMSNorm(latent)
        self.wq_b = nn.Linear(latent, self.heads * head_dim, bias=False)
        self.wkv, self.kv_norm = nn.Linear(width, head_dim, bias=False), nn.RMSNorm(head_dim)
        self.wkv_c = nn.Linear(width, 2 * head_dim, bias=False)
        self.wgate_c = nn.Linear(width, 2 * head_dim, bias=False)
        self.ape = nn.Parameter(torch.zeros(ratio, 2 * head_dim))
        self.c_norm = nn.RMSNorm(head_dim)
        self.wq_i = nn.Linear(latent, index_dim, bias=False)
        self.wk_i = nn.Linear(width, index_dim, bias=False)
        self.wgate_i = nn.Linear(width, index_dim, bias=False)
        self.sink = nn.Parameter(torch.zeros(self.heads))
        self.wo = nn.Linear(self.heads * head_dim, width, bias=False)

    def forward(self, x):
        B, Tn, C = x.shape
        qr = self.q_norm(self.wq_a(x))
        q = Fn.rms_norm(self.wq_b(qr).view(B, Tn, self.heads, self.hd), (self.hd,)).transpose(1, 2)
        kv = self.kv_norm(self.wkv(x))
        kv_c = self.c_norm(pool(self.wkv_c(x), self.wgate_c(x), self.ratio, self.ape, overlap=True))
        scale = self.hd ** -0.5
        near = keymask(q @ kv[:, None].transpose(-1, -2) * scale, "window", count=self.window)
        xd = x.detach()
        qi = Fn.rms_norm(self.wq_i(qr.detach()), (self.di,))
        ki = Fn.rms_norm(pool(self.wk_i(xd), self.wgate_i(xd), self.ratio), (self.di,))
        index = objective(keymask((qi @ ki.transpose(-1, -2) * self.di ** -0.5).relu(), "blocks", block=self.ratio))
        far = keymask(q @ kv_c[:, None].transpose(-1, -2) * scale, "topk", count=self.topk, selector=index)
        probs = sink_softmax(torch.cat([near, far], dim=-1), self.sink)
        values = torch.cat([kv, kv_c], dim=1)[:, None]
        return self.wo((probs @ values).transpose(1, 2).reshape(B, Tn, self.heads * self.hd)), index


class Block(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.attn_norm, self.attn = nn.RMSNorm(width), CompressedAttention(width)
        self.mlp_norm = nn.RMSNorm(width)
        self.w1, self.w2 = nn.Linear(width, 4 * width, bias=False), nn.Linear(4 * width, width, bias=False)

    def forward(self, x):
        y, _ = self.attn(self.attn_norm(x))
        x = x + y
        return x + self.w2(Fn.gelu(self.w1(self.mlp_norm(x))))


class CompressedLM(nn.Module):
    def __init__(self, width, depth=1, vocab=64):
        super().__init__()
        self.tok = nn.Embedding(vocab, width)
        self.blocks = nn.ModuleList([Block(width) for _ in range(depth)])
        self.norm, self.out = nn.RMSNorm(width), nn.Linear(width, vocab, bias=False)

    def forward(self, idx):
        x = self.tok(idx)
        for block in self.blocks:
            x = block(x)
        return self.out(self.norm(x))


TOKENS = lambda m: (torch.randint(0, 64, (2, 16)),)  # noqa: E731


@pytest.fixture(scope="module")
def traced():
    from tensor_engine.frontend import trace
    return trace(lambda width, depth: CompressedLM(width, depth), TOKENS, None, {"idx": "BT"},
                 axes={"width": (32, 64), "depth": (1, 2)})


def test_the_compressed_block_runs_and_trains_its_indexer_only_by_its_objective():
    torch.manual_seed(0)
    attn = CompressedAttention(32)
    x = torch.randn(2, 16, 32)
    y, index = attn(x)
    y.pow(2).sum().backward()
    assert attn.wq_i.weight.grad is None and attn.wk_i.weight.grad is None       # the LM loss cannot reach it
    assert attn.wq_b.weight.grad.abs().sum() > 0 and attn.sink.grad.abs().sum() > 0
    attn.zero_grad()
    finite = torch.isfinite(index)
    index[finite].sum().backward()
    assert attn.wq_i.weight.grad.abs().sum() > 0 and attn.wkv.weight.grad is None


def test_the_compressed_block_traces_along_width_and_depth(traced):
    g = traced.graph
    kinds = [op.kind for op in g.ops]
    assert kinds.count("pool") == 2 and kinds.count("keymask") == 3 and kinds.count("sink_softmax") == 1
    assert kinds.count("stop_gradient") == 2 and kinds.count("expand") == 3      # shared K = V head: MQA copies
    assert [op.attrs.get("along") for op in g.ops if op.kind == "concat"] == ["positions", "positions"]
    assert len(g.loss_inputs) == 2 and traced.stacks == {"blocks": "depth"}
    sink = next(op for op in g.ops if op.kind == "sink_softmax")
    assert sink.param.name == "blocks.0.attn.sink" and sink.attrs["keys"] == Mono() and sink.attrs["mask"] == "none"
    pooled = [op for op in g.ops if op.kind == "pool"]
    assert pooled[0].attrs["overlap"] and pooled[0].param.name == "blocks.0.attn.ape" and pooled[0].param.zero_init
    assert not pooled[1].attrs["overlap"] and pooled[1].param is None
    assert {op.attrs["mode"] for op in g.ops if op.kind == "keymask"} == {"window", "blocks", "topk"}


@pytest.mark.parametrize("optimizer", [ADAM, MUON], ids=["adam", "muon"])
def test_the_compressed_block_derives_without_issues(traced, optimizer):
    """No issue; only the norms on the low-rank latents (init n^-1/2) carry an eps crossover: their fixed eps outgrows
    the moment."""
    d = derive_for(traced.graph, optimizer)          # plain x + f(x): the branch inits carry the depth scaling
    assert d.issues == []
    assert d.eps_crossovers() == {("blocks.0.attn.kv_norm.weight", "width"), ("blocks.0.attn.c_norm.weight", "width")}
    assert {SPREAD_POOLING, AUXILIARY_SELECTOR_OBJECTIVE} <= set(d.stated)
    attend, = (op.output.name for op in d.graph.ops if op.kind == "attend")
    _assert_selection_upper_bound(d, attend)
    assert RESELECTION_VALUE_SCALE in d.stated
    r = parameterize(d, optimizer)
    assert set(r) == {traced.engine_name(n) for n, _ in CompressedLM(32).named_parameters()}
    # the sink, the positional bias and the norms' gains are vector parameters: a width-independent lr under Adam
    for name in ("blocks.0.attn.sink", "blocks.0.attn.ape"):
        assert r[name].init_std is None and r[name].lr.get("width") == 0


def _scaled_window_attention(scaled: bool):
    g = Graph()
    d, hd = g.dim("d", width=1), g.dim("hd")
    h = g.linear(g.input("x", g.dim("feats"), encoding="dense"), d, "W")
    masked = g.keymask(g.contract(g.linear(h, hd, "W_q"), g.linear(h, hd, "W_k"), over=hd, name="scores"), "masked",
                       "window", count=2)
    if scaled:
        masked = g.scale(masked, Mono(), "scaled")
    probs = g.softmax(masked, "probs", mask="none")
    g.loss(g.linear(g.attend(probs, g.linear(h, hd, "W_v"), "att"), g.dim("c"), "out"))
    return g


def test_a_softmax_reads_the_key_mask_visibility_through_ops_that_keep_masked_logits():
    """The visibility the key mask notes reaches the softmax through a positive scale (`Primitive.hidden_after` KEPT,
    `softmax.noted_visibility`): at a unit factor the attention's prediction is the unscaled one's."""
    from tensor_engine.torch_model import GraphModel, Shape
    predicted = []
    for scaled in (False, True):
        g = _scaled_window_attention(scaled)
        d = derive_for(g, ADAM)
        model = GraphModel(g, d, parameterize(d, ADAM), Shape({"feats": 8, "d": 16, "hd": 8, "c": 4}, {"width": 1.0}, {}))
        predicted.append(model.predicted_rms(6)["att"])
    assert predicted[0] == predicted[1]

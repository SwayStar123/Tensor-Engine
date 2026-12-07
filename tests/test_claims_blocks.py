"""Area Blocks (tensor_engine/claims/blocks.py): the NETSOR⊤+ master theorem with several dimension classes and
fixed-size per-head blocks. The Lean theorems are checked by tests/test_claims.py; none has an exponent reading, so the
numerical Monte Carlo of the theorems is not kept here, only what reads the shipped engine:
  * `test_transpose_reuse_rectangular`: the engine's `TRANSPOSE_REUSE_ACTION` ratio m²/p + m against the finite Wishart
    value, and its width exponents;
  * `test_tp_limit_with_expansion_matches_finite_width`: the TP calculator on a rectangular (expansion) MLP against
    finite-width training;
  * `test_engine_agrees_with_tp_when_heads_grow_at_fixed_head_dim`: the engine's exponents against the TP limit's orders;
  * `test_unit_scaling_attention_constant_at_fixed_head_dim`: `mean_sum_p2` against the executed head's softmax energy."""
from __future__ import annotations


from tensor_engine.objectives import CROSS_ENTROPY
from tensor_engine.primitives.softmax import mean_sum_p2

import math
from fractions import Fraction

import numpy as np
import pytest
import torch

from tensor_engine import Mono
from tensor_engine.claims import (BLOCK_ATTENTION_BACKWARD, BLOCK_ATTENTION_HEADS, BLOCK_ATTENTION_WITNESS,
                                  BLOCK_EMBEDDING_EXACT, BLOCK_MASTER_FREE, BLOCK_MASTER_THEOREM, BLOCK_MOE_EXPERTS,
                                  BLOCK_MOE_GROUP, BLOCK_MOE_NORM, BLOCK_MOMENTS, BLOCK_MQA, BLOCK_RESAMPLE_LAW,
                                  BLOCK_SQUARE_CASE, BLOCK_CLASS_ZDOT, BLOCK_CLASS_ZDOT_EXPANSION, BLOCK_GQA_GROUPS, BLOCK_GQA_WITNESS, BLOCK_MQA_KEY_GROUPS, BLOCK_RANDOM_KERNEL, BLOCK_RANDOM_OUT, BLOCK_RANDOM_STREAM, BLOCK_RANDOM_STREAM_GENERAL, BLOCK_TRAIN_ALL_ONE, BLOCK_TRAIN_EXEC, BLOCK_TRAIN_GRAD, BLOCK_TRAIN_LIMIT, BLOCK_TRAIN_WITNESS, BLOCK_ZDOT_RATIO,
                                  BLOCK_ZDOT_STEIN, TRANSPOSE_REUSE_ACTION, BLOCK_MASTER_PIECEWISE, BLOCK_SINGLE_USE,
                                  BLOCK_TOPK_GATES, BLOCK_MOE_TOPK, BLOCK_MOE_TOPK_WITNESS, BLOCK_MOE_SHARED_ROUTER,
                                  BLOCK_MOE_EXPERT_WITNESS, BLOCK_MASTER_STAT_PIECEWISE, BLOCK_MOE_TRAIN_STEP,
                                  BLOCK_MOE_TRAIN_EXEC, BLOCK_MOE_TRAIN_GRAD, BLOCK_RAY_TRANSFER, BLOCK_RAY_WITNESS,
                                  BLOCK_RECT_ZDOT, BLOCK_RECT_ZDOT_WITNESS)
from tensor_engine.claims import blocks as blocks_area

from . import bands

pytestmark = pytest.mark.usefixtures("one_thread")
D = torch.float64
ALL = (BLOCK_EMBEDDING_EXACT, BLOCK_RESAMPLE_LAW, BLOCK_MASTER_THEOREM, BLOCK_MOMENTS, BLOCK_MASTER_FREE,
       BLOCK_SQUARE_CASE, BLOCK_ZDOT_RATIO, BLOCK_ATTENTION_HEADS, BLOCK_MOE_EXPERTS, BLOCK_ATTENTION_WITNESS,
       BLOCK_MQA, BLOCK_ATTENTION_BACKWARD, BLOCK_ZDOT_STEIN, BLOCK_TRAIN_EXEC, BLOCK_TRAIN_LIMIT, BLOCK_TRAIN_ALL_ONE, BLOCK_TRAIN_GRAD, BLOCK_TRAIN_WITNESS,
       BLOCK_MOE_GROUP, BLOCK_MOE_NORM, BLOCK_CLASS_ZDOT, BLOCK_CLASS_ZDOT_EXPANSION, BLOCK_GQA_WITNESS, BLOCK_GQA_GROUPS, BLOCK_MQA_KEY_GROUPS, BLOCK_RANDOM_STREAM,
       BLOCK_RANDOM_STREAM_GENERAL, BLOCK_RANDOM_KERNEL, BLOCK_RANDOM_OUT, BLOCK_MASTER_PIECEWISE, BLOCK_SINGLE_USE,
       BLOCK_TOPK_GATES, BLOCK_MOE_TOPK, BLOCK_MOE_TOPK_WITNESS, BLOCK_MOE_SHARED_ROUTER, BLOCK_MOE_EXPERT_WITNESS,
       BLOCK_MASTER_STAT_PIECEWISE, BLOCK_MOE_TRAIN_STEP, BLOCK_MOE_TRAIN_EXEC, BLOCK_MOE_TRAIN_GRAD,
       BLOCK_RECT_ZDOT, BLOCK_RECT_ZDOT_WITNESS, BLOCK_RAY_WITNESS, BLOCK_RAY_TRANSFER)


def gen(seed: int) -> torch.Generator:
    return torch.Generator().manual_seed(seed)


def test_claims_present_and_honest():
    assert blocks_area.AREA == "Blocks"
    assert blocks_area.CLAIMS == ALL
    for claim in ALL:
        assert claim.terms == ()
        assert "sorry" not in claim.statement
        assert claim.lean_identity.strip().startswith("∀") or claim.lean_identity.strip().startswith("(")
    # what is not covered is named in the statements
    assert "NOT covered" in BLOCK_ATTENTION_HEADS.statement and "multi-query" in BLOCK_ATTENTION_HEADS.statement
    assert "top-k" in BLOCK_MOE_EXPERTS.statement and "softmax-normalised" in BLOCK_MOE_EXPERTS.statement
    assert "tau != 0" in BLOCK_ATTENTION_WITNESS.statement
    assert "NOT covered" in BLOCK_MOE_TOPK.statement and "shared" in BLOCK_MOE_TOPK.statement
    assert "not proved" in BLOCK_MOE_TOPK_WITNESS.statement            # the exact value k/N is numerical only
    assert "one step only" in BLOCK_MOE_TRAIN_STEP.statement and "selection held fixed" in BLOCK_MOE_TRAIN_STEP.statement
    assert "almost every initialisation" in BLOCK_MOE_TRAIN_GRAD.statement


# ---------------------------------------------------------------------------------------------------------------------
# rectangular Ż witness


@pytest.mark.parametrize("m,p", [(16, 64), (64, 16), (32, 32)])
def test_transpose_reuse_rectangular(m, p):
    # z = W W^T dy, W p x m iid N(0, 1): E ms(z) / ms(dx) = m^2/p + m + (mu4/s^4 - 2) m / p with mu4 = 3
    g = gen(m * 1000 + p)
    dy = torch.randn(p, generator=g, dtype=D)
    ms_z, ms_dx = [], []
    for _ in range(3000):
        w = torch.randn(p, m, generator=g, dtype=D)
        dx = w.T @ dy
        z = w @ dx
        ms_z.append((z ** 2).mean().item())
        ms_dx.append((dx ** 2).mean().item())
    # the ratio of the expectations: a mean of per-draw ratios carries the O(1/m) Jensen bias of the random ms(dx)
    ms_z, ms_dx, expected = np.array(ms_z), np.array(ms_dx), m * m / p + m + m / p
    assert ms_z.mean() / ms_dx.mean() == pytest.approx(expected, rel=bands.ratio_rel(ms_z, ms_dx, expected))
    # the engine's exponents: the coherent part fan_in - fan_out/2 and the CLT part fan_in/2 (one width axis n; the
    # ratio p/m is a constant and does not enter the exponent)
    n = Mono.of(n=1)
    coherent, clt = TRANSPOSE_REUSE_ACTION.exponent(sigma=Mono(), fan_in=n, fan_out=n, dx=Mono(), factor=Mono())
    assert coherent == Mono.of(n=1) + Mono.of(n=Fraction(-1, 2))
    assert clt == Mono.of(n=Fraction(1, 2))


# ---------------------------------------------------------------------------------------------------------------------
# per-head attention at fixed head_dim


# ---------------------------------------------------------------------------------------------------------------------
# MoE experts


# ---------------------------------------------------------------------------------------------------------------------
# the TP calculator with two dimension classes (MLP expansion 4, backprop transposes the rectangular matrices)


def _expansion_mlp():
    from tensor_engine import Graph
    g = Graph()
    d_in, d_model, d_ff, d_out = g.dim("in"), g.dim("d_model", width=1), g.dim("d_ff", width=1), g.dim("out")
    h = g.input("x", d_in)
    h = g.act(g.linear(h, d_model, "W_emb"), "relu", name="h0")
    h = g.act(g.linear(h, d_ff, "W_up"), "relu", name="h1")           # d_ff = 4 d_model: a 4n x n matrix
    h = g.act(g.linear(h, d_model, "W_down"), "relu", name="h2")      # n x 4n
    g.loss(g.linear(h, d_out, "W_out"), CROSS_ENTROPY)
    return g


@pytest.mark.parametrize("opt, lr", [("sgd", 0.5), ("adam", 0.02)])
def test_tp_limit_with_expansion_matches_finite_width(opt, lr):
    """Two growing dimensions with a fixed ratio 4: the TP limit (`GaussianMatrix(rho)` for every use of every
    rectangular matrix, forward and transposed) against finite-width training at width ratio 64."""
    from tensor_engine import ADAM, SGD, derive_for, parameterize
    from tensor_engine.tp.finite import finite_trace, rms
    from tensor_engine.tp.program import LimitModel
    optimizer = {"sgd": SGD, "adam": ADAM}[opt]
    base = {"in": 8, "d_model": 8, "d_ff": 32, "out": 8}
    tokens, targets = torch.tensor([[0], [3], [5], [6]]), torch.tensor([[1], [2], [4], [7]])
    g = _expansion_mlp()
    d = derive_for(g, optimizer)
    rules = parameterize(d, optimizer)
    eps = 1e-12
    seeds = 8
    traces = [LimitModel(g, d, rules, optimizer, base, base_lr=lr, base_eps=eps, virtual=256, sample=1024, seed=s)
              .train(tokens, targets, 2) for s in range(seeds)]
    fins = [finite_trace(g, d, rules, optimizer, base, {"width": 64.0}, tokens, targets, 2, base_lr=lr,
                         base_eps=eps, seed=s)
            for s in range(seeds)]
    keys = [("h0", 0), ("h1", 0), ("h2", 0), ("W_out", 0)]
    for key in keys:
        lim = np.array([(t.values[2][key] - t.values[0][key]).value_rms(64) ** 2 for t in traces])
        fin = np.array([rms(f["values"][2][key] - f["values"][0][key]) ** 2 for f in fins])
        # the mean squares of the independent seeds (two independent samples): their ratio is 1 when the finite model
        # follows the limit
        assert abs(fin.mean() / lim.mean() - 1) < bands.ratio(fin, lim, 1.0, tests=len(keys)), (key, fin.mean(), lim.mean())


@pytest.mark.parametrize("opt_name, lr", [("sgd", 0.5), ("adam", 0.02)])
def test_engine_agrees_with_tp_when_heads_grow_at_fixed_head_dim(opt_name, lr):
    """The engine's exponents for a transformer layer whose head COUNT grows (head_dim fixed: the regime of
    `block_attention_heads`) against the TP limit's orders: every compared quantity agrees (no engine/limit
    disagreement; a graph input's gradient is a convention row), including the softmax weights (spread over the keys,
    O(1) score range: SPREAD_ATTENTION)."""
    from tensor_engine import ADAM, SGD, derive_for, parameterize
    from tensor_engine.tp.compare import compare
    from tests.tp_models import attention_graph
    opt = {"sgd": SGD, "adam": ADAM}[opt_name]
    base = {"vocab": 16, "d_model": 16, "heads": 2, "head_dim": 8, "d_ff": 32, "ctx": 4}
    g = torch.Generator().manual_seed(5)
    tokens, targets = torch.randint(0, 16, (2, 4), generator=g), torch.randint(0, 16, (2, 4), generator=g)
    graph = attention_graph(scale_heads=True)
    d = derive_for(graph, opt)
    rows = compare(graph, d, parameterize(d, opt), opt, base, tokens, targets, 1, base_depth=None, base_lr=lr,
                   virtual=64, sample=256)
    assert len(rows) >= 60
    assert {r.kind for r in rows} <= {"agree", "convention"}
    assert all(graph.tensors[r.name].producer is None for r in rows if r.kind == "convention")   # graph inputs only
    assert all(r.verdict == "agree" for r in rows if r.kind == "agree")
    assert any(r.name == "probs" for r in rows)


# ---------------------------------------------------------------------------------------------------------------------
# training at fixed head_dim: T SGD steps of one attention layer as a block program (block_train_limit)


# ---------------------------------------------------------------------------------------------------------------------
# audit: the engine's unit-scaling attention constants at fixed head_dim


@pytest.mark.parametrize("dh, tol", [(2, 0.07), (8, 0.03), (64, 0.01)])
def test_unit_scaling_attention_constant_at_fixed_head_dim(dh, tol):
    """`attend_moments` models the scores of a unit-scaled head as iid N(0, score_rms^2) over the keys (it does NOT
    assume uniform attention: the weights are the softmax of O(1) scores). At fixed head_dim the true scores are
    s_k = q.k_k / sqrt(dh), iid over keys only given q (a scale mixture, excess kurtosis 6/dh): the constants E sum_k p_k^2
    differ from the engine's by a relative error that is O(1/dh) (here <= 5% at dh = 2, < 1% at dh = 64), so they are
    consistent with the block limit's Gaussian-bilinear weights up to that approximation, and exact as dh -> infinity."""
    rng = np.random.default_rng(1)
    for keys in (2, 4):
        N = 150000
        q = rng.standard_normal((N, dh))
        energy = np.empty(N)
        for start in range(0, N, 8192):
            stop = min(start + 8192, N)
            k = rng.standard_normal((stop - start, keys, dh))
            s = np.einsum("nd,nkd->nk", q[start:stop], k) / math.sqrt(dh)
            del k
            p = np.exp(s - s.max(1, keepdims=True))
            p /= p.sum(1, keepdims=True)
            energy[start:stop] = (p ** 2).sum(1)
        true = energy.mean()
        eng = mean_sum_p2(keys, 1.0, samples=150000)
        assert abs(true / eng - 1) < tol, (dh, keys, true, eng)


# ---------------------------------------------------------------------------------------------------------------------
# MoE: gate normalised by a moment (growing number of experts) and softmax gates over a fixed group of N experts per block


# ---------------------------------------------------------------------------------------------------------------------
# Round 4: top-k routing (piecewise block nonlinearities), a router shared over a fixed number of experts, and the
# growing-expert witness


# ---------------------------------------------------------------------------------------------------------------------
# Round 4: one SGD step of the top-k MoE layer


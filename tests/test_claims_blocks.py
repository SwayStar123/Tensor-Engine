"""Area Blocks (tensor_engine/claims/blocks.py): the NETSOR⊤+ master theorem with several dimension classes and
fixed-size per-head blocks. The Lean theorems are checked by tests/test_claims.py; none has an exponent reading, so the
numerical Monte Carlo of the theorems is not kept here, only what reads the shipped engine:
  * `test_transpose_reuse_rectangular`: the engine's `TRANSPOSE_REUSE_ACTION` ratio m²/p + m against the finite Wishart
    value, and its width exponents;
  * `test_tp_limit_with_expansion_matches_finite_width`: the TP calculator on a rectangular (expansion) MLP against
    finite-width training;
  * `test_engine_agrees_with_tp_when_heads_grow_at_fixed_head_dim`: the engine's exponents against the TP limit's orders;
  * `test_unit_scaling_attention_constant_at_fixed_head_dim`: `mean_sum_p2` against the executed head's softmax energy;
  * `test_adjoint_identity_exact`, `test_class_adjoint_identity_exact_general_program`: the rectangular and class-level
    adjoint identities (`block_zdot_ratio`, `block_class_zdot`) on executed programs, exactly in float64;
  * `test_backward_program_is_the_gradient`: the instruction structure of `Blocks.backSpec` against torch autograd;
  * `test_moe_topk_selection_frequency`: top-k routing through the shipped `torch_ops.route`: selection frequency, routed
    and output energies against the one-group Gaussian expectation;
  * `test_moe_train_exec_matches_torch`: one torch-autograd SGD step of the top-k MoE layer equals the block-local step
    maps exactly."""
from __future__ import annotations


from tensor_engine.objectives import CROSS_ENTROPY
from tensor_engine.primitives.softmax import causal_softmax, mean_sum_p2
from tensor_engine.primitives.attend import attend

import math
from fractions import Fraction

import numpy as np
import pytest
import torch

from tensor_engine import Mono, torch_ops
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
from .slope_null import Mean
from .gaussian_blocks import randn_blocks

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
# exact identities and executed block programs against torch


def _expansion_run(d: int, m: int, g: torch.Generator):
    u = torch.randn(d * m, m, generator=g, dtype=D)
    g1 = u @ torch.ones(m, dtype=D) / math.sqrt(m)
    g2 = u.T @ g1 / math.sqrt(m)
    return g1, g2


@pytest.mark.parametrize("d", [1, 2, 4, 7])
@pytest.mark.parametrize("m", [3, 16, 100])
def test_adjoint_identity_exact(d, m):
    g1, g2 = _expansion_run(d, m, gen(1000 * d + m))
    assert g2.mean().item() == pytest.approx(d * (g1 ** 2).mean().item(), rel=1e-10)


@pytest.mark.parametrize("d_out,d_in", [(3, 2), (2, 5), (4, 4)])
def test_class_adjoint_identity_exact_general_program(d_out, d_in):
    m = 7
    g = gen(31 * d_out + d_in)
    w = torch.randn(m * d_out, m * d_in, generator=g, dtype=D)
    k = 1 / math.sqrt(m * d_in)                                  # the fused factor, used in both orientations
    x_t = torch.tanh(torch.randn(m, d_in, generator=g, dtype=D))  # forward input: a nonlinear function of earlier blocks
    forward = (k * (w @ x_t.reshape(-1))).reshape(m, d_out)       # x~ at the forward use (output side, dO channels)
    y_in = torch.sin(torch.randn(m, d_out, generator=g, dtype=D)) # transposed input of the later use
    backward = (k * (w.T @ y_in.reshape(-1))).reshape(m, d_in)    # y~ at the transposed use (input side, dI channels)
    left = (backward * x_t).sum().item()
    right = (y_in * forward).sum().item()
    assert left == pytest.approx(right, rel=1e-10, abs=1e-12)


def _heads_forward(x, wq, wk, wv, wo, g, dh, tau):
    """Executed forward of the Lean program `headsSpec`: x (S, n), n = m g dh; Q (n x n), K, V (n/g x n), O (n x n),
    all with the fused factor 1/sqrt(n). Returns y (S, n)."""
    n = x.shape[1]
    m = n // (g * dh)
    S = x.shape[0]
    q = (x @ wq.T / math.sqrt(n)).reshape(1, S, m * g, dh)
    k = (x @ wk.T / math.sqrt(n)).reshape(1, S, m, dh).repeat_interleave(g, dim=2)
    v = (x @ wv.T / math.sqrt(n)).reshape(1, S, m, dh).repeat_interleave(g, dim=2)
    p = causal_softmax(torch_ops.contract(q, k, 1, factor=tau))
    o = attend(p, v)                                             # (1, S, m g, dh)
    return o.reshape(S, n) @ wo.T / math.sqrt(n), (q, k, v)


@pytest.mark.parametrize("g", [1, 2])
def test_backward_program_is_the_gradient(g):
    S, dh, m, tau = 3, 3, 4, 1.3
    n = m * g * dh
    gg = gen(60 + g)
    x = torch.randn(S, n, generator=gg, dtype=D, requires_grad=True)
    wq, wo = (torch.randn(n, n, generator=gg, dtype=D) for _ in range(2))
    wk, wv = (torch.randn(n // g, n, generator=gg, dtype=D) for _ in range(2))
    y, _ = _heads_forward(x, wq, wk, wv, wo, g, dh, tau)
    (0.5 * (y ** 2).sum()).backward()                                      # autograd: the true gradient at the stream
    # the program: dy = y; do = W_O^T y / sqrt(n) (instructions 5S + p); per-head backward ops (autograd of the head
    # on its block, the executed ops of Ops/Attention.lean); W_Q^T dQ, W_K^T dK, W_V^T dV (instructions 6S.. 8S)
    xd = x.detach()
    qh = (xd @ wq.T / math.sqrt(n)).reshape(1, S, m * g, dh).requires_grad_(True)
    kh = (xd @ wk.T / math.sqrt(n)).reshape(1, S, m, dh).repeat_interleave(g, dim=2).detach().requires_grad_(True)
    vh = (xd @ wv.T / math.sqrt(n)).reshape(1, S, m, dh).repeat_interleave(g, dim=2).detach().requires_grad_(True)
    o = attend(causal_softmax(torch_ops.contract(qh, kh, 1, factor=tau)), vh)
    yd = o.reshape(S, n) @ wo.T / math.sqrt(n)
    do = yd.detach() @ wo / math.sqrt(n)                                   # W_O transposed on its own output
    dq, dk, dv = torch.autograd.grad(o, (qh, kh, vh), grad_outputs=do.reshape(1, S, m * g, dh))
    dk = dk.reshape(1, S, m, g, dh).sum(3)                                 # the g heads sharing a key head
    dv = dv.reshape(1, S, m, g, dh).sum(3)
    dx = (dq.reshape(S, n) @ wq + dk.reshape(S, n // g) @ wk + dv.reshape(S, n // g) @ wv) / math.sqrt(n)
    assert torch.allclose(dx, x.grad, rtol=1e-9, atol=1e-10)


def _difference_band(a, b, tests):
    """Half-width of mean(a) - mean(b), a and b independent samples of independent replicates (SE from the draws)."""
    diff = Mean.of(np.asarray(a)) - Mean.of(np.asarray(b))
    return bands.t(diff.df, tests) * diff.se


def _topk_groups(ds, df, N, k, m, gen_, *, project_down=True):
    """Executed `Blocks.moeTopSpec` groups: stream x (iid N(0, 1)), router logits r (m, N), hidden u (m, N, df); the gated
    hidden of the selected experts through the shipped `torch_ops.route` (softmax scores normalised over the selected
    set = softmax over the selected logits) and, when requested, the output y = W_down ĝ (m, ds)."""
    n = m * ds
    x = torch.randn(n, m, generator=gen_, dtype=D).sum(-1) / math.sqrt(m)
    r = (torch.cat([w @ x for w in randn_blocks(m * N, (n,), 1024, gen_, D)]) / math.sqrt(n)).reshape(m, N)
    u = (torch.cat([w @ x for w in randn_blocks(m * N * df, (n,), 1024, gen_, D)]) / math.sqrt(n)).reshape(m, N, df)
    sel = torch.zeros(m, N, dtype=D).scatter(1, r.topk(k, dim=-1).indices, 1.0)
    gate = sel * torch.softmax(r, -1) / (sel * torch.softmax(r, -1)).sum(-1, keepdim=True)
    ghat = gate[:, :, None] * torch.tanh(u)
    routed = torch_ops.route(torch.softmax(r, -1), torch.tanh(u), k)       # sum over the selected experts, (m, df)
    assert torch.allclose(routed, ghat.sum(1), atol=1e-12)
    if not project_down:
        return sel, ghat, None
    h = ghat.reshape(-1)
    y = torch.cat([w @ h for w in randn_blocks(n, (m * N * df,), 1024, gen_, D)]) / math.sqrt(m * N * df)
    y = y.reshape(m, ds)
    return sel, ghat, y


def test_moe_topk_selection_frequency():
    """`block_moe_topk`, `block_moe_topk_witness`: the executed fraction of groups selecting expert 0 tends to the limit
    probability (k/N by exchangeability; Lean proves only that it is strictly between 0 and 1), the dense mixture (k = N)
    gives 1, and per-group statistics of the routed layer (the routed output energy, the output energy y_0²) match the
    one-group Gaussian expectation with iid N(0, 1) logits and pre-activations (the limit row of `bell_router`)."""
    ds, df, N, k, m = 2, 2, 4, 2, 3000
    sel, ghat, _ = _topk_groups(ds, df, N, k, m, gen(201))
    freq = sel[:, 0].mean().item()
    assert abs(freq - k / N) < bands.proportion(m, k / N, tests=3)
    assert 0 < freq < 1
    sel_dense, _, _ = _topk_groups(ds, df, N, N, 200, gen(202), project_down=False)
    assert sel_dense[:, 0].mean().item() == 1.0
    # Gaussian one-group limit
    z = torch.randn(400000, N, generator=gen(203), dtype=D)
    w = torch.randn(400000, N, df, generator=gen(204), dtype=D)
    zsel = torch.zeros_like(z).scatter(1, z.topk(k, dim=-1).indices, 1.0)
    zgate = zsel * torch.softmax(z, -1) / (zsel * torch.softmax(z, -1)).sum(-1, keepdim=True)
    lim_routed = ((zgate[:, :, None] * torch.tanh(w)).sum(1)[:, 0] ** 2)
    stat = ghat.sum(1)[:, 0] ** 2
    assert abs(stat.mean().item() - lim_routed.mean().item()) < _difference_band(stat, lim_routed, tests=3)
    # output energy: E y_0^2 -> E[sum_e gate_e^2] E[tanh(u)^2] / N
    lim_y = (zgate ** 2).sum(-1).mean().item() * (torch.tanh(w) ** 2).mean().item() / N
    ys = [(_topk_groups(ds, df, N, k, 1500, gen(210 + s))[2][:, 0] ** 2).mean().item() for s in range(10)]
    # the seeds' spread (the groups of one run share ms of the hidden vector), and the limit's two independent means
    gate, hidden = (zgate ** 2).sum(-1).numpy(), (torch.tanh(w) ** 2).reshape(-1).numpy()
    lim_rel = math.hypot(bands.mean_rel(gate, gate.mean(), tests=3), bands.mean_rel(hidden, hidden.mean(), tests=3))
    assert np.mean(ys) == pytest.approx(lim_y, abs=math.hypot(bands.mean(np.array(ys), tests=3), lim_y * lim_rel))


def _topk_gate(r, k):
    """Softmax over the top-k logits (0 elsewhere), the selection held fixed (torch's autograd through topk)."""
    sel = torch.zeros_like(r).scatter(-1, r.detach().topk(k, dim=-1).indices, 1.0)
    w = sel * torch.exp(r - r.detach().max(-1, keepdim=True).values)
    return w / w.sum(-1, keepdim=True)


def _moe_train_run(ds, df, N, k, m, eta, ystar, g):
    """`Blocks.mtSpec` executed with torch autograd: frozen stream x = W_0 1/sqrt(m), router R, W_up, W_down, readout
    f = mean(y), loss (f - y*)^2/2, one SGD step with lr eta n on R, W_up, W_down. Returns step-0 and step-1 quantities."""
    n, nh = m * ds, m * N * df
    x = torch.randn(n, m, generator=g, dtype=D).sum(-1) / math.sqrt(m)
    R = torch.randn(m * N, n, generator=g, dtype=D).requires_grad_()
    U = torch.randn(nh, n, generator=g, dtype=D).requires_grad_()
    W = torch.randn(n, nh, generator=g, dtype=D).requires_grad_()

    def forward(R, U, W):
        r = (R @ x / math.sqrt(n)).reshape(m, N)
        u = (U @ x / math.sqrt(n)).reshape(m, N, df)
        gate = _topk_gate(r, k)
        ghat = gate[:, :, None] * torch.tanh(u)
        y = W @ ghat.reshape(-1) / math.sqrt(nh)
        return r, u, gate, y.mean()

    r0, u0, g0, f0 = forward(R, U, W)
    ((f0 - ystar) ** 2 / 2).backward()
    with torch.no_grad():
        a0 = (W.sum(0) / math.sqrt(nh)).reshape(m, N, df)
        R1, U1, W1 = (P - eta * n * P.grad for P in (R, U, W))
        r1, u1, _, f1 = forward(R1, U1, W1)
        a1 = (W1.sum(0) / math.sqrt(nh)).reshape(m, N, df)
    return x.reshape(m, ds), r0.detach(), u0.detach(), g0.detach(), a0, f0.item(), r1, u1, a1, f1.item()


def _step_maps(cx, f0, r0, u0, a0, k, ds, df, N, eta, ystar):
    """The block-local step maps of `MoeTrain.lean`: r1v, u1v, a1v and the block contribution to f1 (f1v)."""
    g0 = _topk_gate(r0, k)
    sel = (g0 > 0).to(D)
    w = (a0 * torch.tanh(u0)).sum(-1)                                          # w_e = sum_c a act(u0)
    jac = sel[:, :, None] * sel[:, None, :] * g0[:, :, None] * (torch.eye(N, dtype=D) - g0[:, None, :])   # [e', e]
    dF = eta * (f0 - ystar) * cx
    r1 = r0 - dF * torch.einsum("jpe,jp->je", jac, w)
    u1 = u0 - dF * a0 * g0[:, :, None] * (1 - torch.tanh(u0) ** 2)
    a1 = a0 - eta * (f0 - ystar) * (ds / (N * df)) * g0[:, :, None] * torch.tanh(u0)
    g1 = _topk_gate(r1, k)
    f1v = (a1 * g1[:, :, None] * torch.tanh(u1)).sum((1, 2)) / ds
    return r1, u1, a1, f1v


def test_moe_train_exec_matches_torch():
    """`block_moe_train_exec` (`Blocks.mt_exec_r1`, `mt_exec_u1`, `mt_exec_a1`, `mt_exec_f1`) and `block_moe_train_grad`:
    one torch-autograd SGD step of the top-k MoE layer (selection held fixed by topk, as `Blocks.mxGrad`) gives step-1
    logits, pre-activations, readout adjoint and output EQUAL to the block-local maps at (c_x, f0) and the step-0 rows,
    at every width."""
    ds, df, N, k, eta, ystar = 2, 3, 4, 2, 0.7, 1.3
    for m in (1, 5, 40):
        x, r0, u0, g0, a0, f0, r1, u1, a1, f1 = _moe_train_run(ds, df, N, k, m, eta, ystar, gen(800 + m))
        cx = (x ** 2).mean().item()
        assert f0 == pytest.approx(((a0 * g0[:, :, None] * torch.tanh(u0)).sum((1, 2)) / ds).mean().item(), abs=1e-12)
        r1m, u1m, a1m, f1v = _step_maps(cx, f0, r0, u0, a0, k, ds, df, N, eta, ystar)
        assert torch.allclose(r1, r1m, atol=1e-10)
        assert torch.allclose(u1, u1m, atol=1e-10)
        assert torch.allclose(a1, a1m, atol=1e-10)
        assert f1 == pytest.approx(f1v.mean().item(), abs=1e-10)
        assert (r1 - r0).abs().max().item() > 1e-3                           # the router moved

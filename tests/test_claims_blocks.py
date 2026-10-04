"""Area Blocks (tensor_engine/claims/blocks.py): the NETSOR⊤+ master theorem with several dimension classes
(rectangular matrices, MLP expansion) and with fixed-size per-head coordinate blocks (H ∝ n heads of fixed head_dim,
GQA with a fixed group size, MoE experts). The Lean theorems are checked by tests/test_claims.py (stale files, the axiom
scan); this file validates what they say against executed torch programs, the TP calculator and the engine's rules.

  * `test_adjoint_identity_exact`: the rectangular Ż witness (`block_zdot_ratio`): U (d m x m) iid N(0, 1), g1 = U 1/√m,
    g2 = Uᵀ g1/√m; the average of g2 is d · ms(g1) EXACTLY at every width (float64);
  * `test_ratio_limit_and_chebyshev`: E (ms(g1) − 1)² = 2/(d m) and the average of g2 → d, within the proved Chebyshev
    bound 2d/(ε² m); the gradient-independence prediction (fresh matrix for the transposed use) would be 0;
  * `test_tp_gaussian_matrix_ratio`: the TP calculator's `GaussianMatrix(rho)` (rho = n_out / n_in) reproduces the
    same Ż coefficient (mean rho, second moment rho + rho²) as the finite-width execution, for rho = 1/4, 1, 4;
  * `test_transpose_reuse_rectangular`: the engine's `TRANSPOSE_REUSE_ACTION` ratio m²/p + m (coherent + CLT) against
    the finite Wishart value for expansion and contraction, and its width exponents (a constant ratio does not change
    exponents: the engine is blind to rho only through constants, which the Lean ratio theorem pins down);
  * `test_attention_witness_matches_limit`: `Blocks.attnWit`: m heads of fixed head_dim, two positions, deterministic
    orthogonal inputs; the executed head average of (w − 1/2)² equals the one-head Gaussian expectation (and the
    per-head Gaussian rows are iid N(0, 1)), positive for τ ≠ 0 and 0 for τ = 0 (the theorem's hypothesis τ ≠ 0 is sharp);
  * `test_gqa_shared_keys`: grouped-query attention with a fixed group size g = 2, S = 2, iid stream vectors: the executed
    group average of (w_0 − 1/2)² (w_1 − 1/2)² of the two heads sharing a key head equals the one-group Gaussian
    expectation and differs from the multi-head (independent heads) prediction (E (w − 1/2)²)²;
  * `test_moe_expert_average`: m experts of fixed size, smooth gate: the executed expert average of a pseudo-Lipschitz
    statistic converges to its one-expert Gaussian expectation, with the dense down-projection reading ALL experts.
"""
from __future__ import annotations

import math
from fractions import Fraction

import numpy as np
import pytest
import torch

from tensor_engine import Mono, torch_ops
from tensor_engine.claims import (BLOCK_ATTENTION_HEADS, BLOCK_ATTENTION_WITNESS, BLOCK_EMBEDDING_EXACT,
                                  BLOCK_MASTER_FREE, BLOCK_MASTER_THEOREM, BLOCK_MOE_EXPERTS, BLOCK_MOMENTS,
                                  BLOCK_RESAMPLE_LAW, BLOCK_SQUARE_CASE, BLOCK_ZDOT_RATIO, TRANSPOSE_REUSE_ACTION)
from tensor_engine.claims import blocks as blocks_area
from tensor_engine.tp.gaussian import GaussianMatrix

torch.set_num_threads(1)
D = torch.float64
ALL = (BLOCK_EMBEDDING_EXACT, BLOCK_RESAMPLE_LAW, BLOCK_MASTER_THEOREM, BLOCK_MOMENTS, BLOCK_MASTER_FREE,
       BLOCK_SQUARE_CASE, BLOCK_ZDOT_RATIO, BLOCK_ATTENTION_HEADS, BLOCK_MOE_EXPERTS, BLOCK_ATTENTION_WITNESS)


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


# ---------------------------------------------------------------------------------------------------------------------
# rectangular Ż witness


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


@pytest.mark.parametrize("d", [1, 4])
def test_ratio_limit_and_chebyshev(d):
    m, trials = 64, 4000
    g = gen(7 + d)
    ms, avg = [], []
    for _ in range(trials):
        g1, g2 = _expansion_run(d, m, g)
        ms.append((g1 ** 2).mean().item())
        avg.append(g2.mean().item())
    ms, avg = np.array(ms), np.array(avg)
    # E (ms - 1)^2 = 2/(d m): the Lean statement `Limits.layer_concentration`, rectangular
    var = np.mean((ms - 1) ** 2)
    assert var == pytest.approx(2 / (d * m), rel=0.08)
    assert avg.mean() == pytest.approx(d, rel=0.02)            # the limit is d, the independent-matrix prediction is 0
    for eps in (0.5, 1.0):
        bound = 2 * d / (eps ** 2 * m)                         # proved: P(|avg - d| >= eps) <= 2 d / (eps^2 m)
        assert np.mean(np.abs(avg - d) >= eps) <= bound + 3 * math.sqrt(bound / trials)


@pytest.mark.parametrize("rho", [0.25, 1.0, 4.0])
def test_tp_gaussian_matrix_ratio(rho):
    n_in, seeds = 3000, 8
    n_out = int(rho * n_in)
    mean, second, hidden = [], [], []
    for s in range(seeds):
        w = GaussianMatrix("w", n_in, n_out, rho, gen(s))
        y, par = w.apply(torch.ones(n_in, 1, dtype=D), {})
        z, _ = w.apply_t(y, par)
        mean.append(z.mean().item())
        second.append((z ** 2).mean().item())
        hidden.append((y ** 2).mean().item())
    # finite execution of the same program: x = 1, y = W 1 (W n_out x n_in, N(0, 1/n_in)), z = W^T y
    fm, fs = [], []
    for s in range(seeds):
        w = torch.randn(n_out, n_in, generator=gen(100 + s), dtype=D) / math.sqrt(n_in)
        z = w.T @ (w @ torch.ones(n_in, dtype=D))
        fm.append(z.mean().item())
        fs.append((z ** 2).mean().item())
    assert np.mean(hidden) == pytest.approx(1.0, rel=0.05)
    assert np.mean(mean) == pytest.approx(rho, rel=0.05)               # the Ż coefficient is the ratio
    assert np.mean(second) == pytest.approx(rho + rho ** 2, rel=0.08)  # Ż part rho, Gaussian part rho (1 + rho) ...
    assert np.mean(fm) == pytest.approx(np.mean(mean), rel=0.06)
    assert np.mean(fs) == pytest.approx(np.mean(second), rel=0.1)


@pytest.mark.parametrize("m,p", [(16, 64), (64, 16), (32, 32)])
def test_transpose_reuse_rectangular(m, p):
    # z = W W^T dy, W p x m iid N(0, 1): E ms(z) / ms(dx) = m^2/p + m + (mu4/s^4 - 2) m / p with mu4 = 3
    g = gen(m * 1000 + p)
    dy = torch.randn(p, generator=g, dtype=D)
    ratios = []
    for _ in range(3000):
        w = torch.randn(p, m, generator=g, dtype=D)
        dx = w.T @ dy
        z = w @ dx
        ratios.append(((z ** 2).mean() / (dx ** 2).mean()).item())
    assert np.mean(ratios) == pytest.approx(m * m / p + m + m / p, rel=0.1)
    # the engine's exponents: the coherent part fan_in - fan_out/2 and the CLT part fan_in/2 (one width axis n; the
    # ratio p/m is a constant and does not enter the exponent)
    n = Mono.of(n=1)
    coherent, clt = TRANSPOSE_REUSE_ACTION.exponent(sigma=Mono(), fan_in=n, fan_out=n, dx=Mono(), factor=Mono())
    assert coherent == Mono.of(n=1) + Mono.of(n=Fraction(-1, 2))
    assert clt == Mono.of(n=Fraction(1, 2))


# ---------------------------------------------------------------------------------------------------------------------
# per-head attention at fixed head_dim


def _one_head_samples(dh: int, tau: float, count: int, g: torch.Generator, groups: int = 1):
    """Gaussian one-group rows: S = 2 positions, `groups` query heads per key head, all vectors iid N(0, I_dh)."""
    q = torch.randn(count, groups, 2, dh, generator=g, dtype=D)
    k = torch.randn(count, 2, dh, generator=g, dtype=D)
    v = torch.randn(count, 2, dh, generator=g, dtype=D)
    scores = torch.einsum("bhpc,bkc->bhpk", q, k) * tau
    w = torch.softmax(scores[:, :, 1, :], dim=-1)[:, :, 0]            # position 1 attends to keys 0, 1 (causal: both)
    return w, v


def _head_weights(q, k, tau):
    """Executed per-head attention weights: q, k (1, S, H, dh): causal softmax of the fixed-scale scores."""
    return torch_ops.causal_softmax(torch_ops.contract(q, k, 1, factor=tau))


@pytest.mark.parametrize("dh,tau", [(3, 1.5), (4, 0.7)])
def test_attention_witness_matches_limit(dh, tau):
    m = 4000
    g = gen(11)
    wq, wk, wv = (torch.randn(m * dh, m * dh, generator=g, dtype=D) for _ in range(3))
    # deterministic orthogonal inputs x_p = sqrt(dh) e_p repeated in every block, linear factor 1/sqrt(m dh)
    x = torch.zeros(2, m, dh, dtype=D)
    for p in range(2):
        x[p, :, p] = math.sqrt(dh)
    x = x.reshape(2, m * dh)
    q, k = (x @ w.T / math.sqrt(m * dh) for w in (wq, wk))
    # per-head rows are iid N(0, 1)
    rows = torch.cat([q.reshape(2, m, dh), k.reshape(2, m, dh)], 0).reshape(-1)
    assert abs(rows.mean().item()) < 0.03 and rows.var().item() == pytest.approx(1.0, rel=0.03)
    pw = _head_weights(q.reshape(1, 2, m, dh), k.reshape(1, 2, m, dh), tau)   # (1, S, S, m)
    stat = (pw[0, 1, 0, :] - 0.5) ** 2
    # the limit: one-head Gaussian expectation (Monte Carlo)
    w_mc, _ = _one_head_samples(dh, tau, 400000, gen(12))
    limit = ((w_mc[:, 0] - 0.5) ** 2).mean().item()
    se = math.sqrt(stat.var().item() / m + ((w_mc[:, 0] - 0.5) ** 2).var().item() / 400000)
    assert limit > 1e-3                                             # positive limit (attnWit_limit_pos)
    assert abs(stat.mean().item() - limit) < 5 * se
    # tau = 0: all weights are exactly uniform, the statistic and its limit vanish (so tau != 0 is needed)
    pw0 = _head_weights(q.reshape(1, 2, m, dh), k.reshape(1, 2, m, dh), 0.0)
    assert float(((pw0[0, 1, 0, :] - 0.5) ** 2).max()) < 1e-30


def test_gqa_shared_keys():
    gsz, dh, m, tau = 2, 4, 250, 1.5
    n = m * gsz * dh
    g = gen(21)
    x = torch.randn(2, n, generator=g, dtype=D)                       # iid N(0, 1) stream vector of each position
    wq = torch.randn(n, n, generator=g, dtype=D)
    wk = torch.randn(n // gsz, n, generator=g, dtype=D)               # rectangular: one key head per group
    q = (x @ wq.T / math.sqrt(n)).reshape(1, 2, m * gsz, dh)
    k = (x @ wk.T / math.sqrt(n)).reshape(1, 2, m, dh)
    k = k.repeat_interleave(gsz, dim=2)                               # head j g + h reads key head j
    pw = _head_weights(q, k, tau)[0, 1, 0, :].reshape(m, gsz)         # position 1, key 0, head h of group j
    stat = ((pw[:, 0] - 0.5) ** 2) * ((pw[:, 1] - 0.5) ** 2)
    w_mc, _ = _one_head_samples(dh, tau, 600000, gen(22), groups=gsz)
    pair = ((w_mc[:, 0] - 0.5) ** 2) * ((w_mc[:, 1] - 0.5) ** 2)
    single = ((w_mc[:, 0] - 0.5) ** 2).mean().item()
    se = math.sqrt(stat.var().item() / m + pair.var().item() / 600000)
    assert abs(stat.mean().item() - pair.mean().item()) < 5 * se
    # heads sharing a key head are correlated: the pair expectation differs from the independent-heads value
    sq = (w_mc[:, 0] - 0.5) ** 2
    se_diff = math.sqrt(pair.var().item() / 600000 + (2 * single) ** 2 * sq.var().item() / 600000)
    assert pair.mean().item() - single ** 2 > 10 * se_diff


# ---------------------------------------------------------------------------------------------------------------------
# MoE experts


def test_moe_expert_average():
    ds, df, m = 3, 5, 600
    n, h = m * ds, m * df
    g = gen(31)
    x = torch.randn(n, generator=g, dtype=D)                               # the token's stream vector
    router = torch.randn(m, n, generator=g, dtype=D) / math.sqrt(n)
    up = torch.randn(h, n, generator=g, dtype=D) / math.sqrt(n)
    down = torch.randn(n, h, generator=g, dtype=D) / math.sqrt(h)
    r = router @ x                                                          # one scalar logit per expert
    u = (up @ x).reshape(m, df)
    hat = torch.sigmoid(r)[:, None] * torch.tanh(u)                         # gated expert hidden (smooth gate)
    y = down @ hat.reshape(-1)                                              # dense down projection: sum over ALL experts
    stat = (hat ** 2).sum(1)                                                # per-expert statistic, pseudo-Lipschitz
    # one-expert Gaussian limit: r ~ N(0, 1), u ~ N(0, I_df) (the stream vector has ms 1)
    rr = torch.randn(500000, generator=gen(32), dtype=D)
    uu = torch.randn(500000, df, generator=gen(33), dtype=D)
    lim = ((torch.sigmoid(rr)[:, None] * torch.tanh(uu)) ** 2).sum(1)
    se = math.sqrt(stat.var().item() / m + lim.var().item() / 500000)
    assert abs(stat.mean().item() - lim.mean().item()) < 5 * se
    # the down projection reads every expert: ms(y) = ms(hidden) (down iid N(0, 1/h), ms of hat = mean over experts)
    assert (y ** 2).mean().item() == pytest.approx((hat ** 2).mean().item() * 1.0, rel=0.15)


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
    g.loss(g.linear(h, d_out, "W_out"))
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
    traces = [LimitModel(g, d, rules, optimizer, base, base_lr=lr, virtual=256, sample=1024, seed=s)
              .train(tokens, targets, 2) for s in range(2)]
    fins = [finite_trace(g, d, rules, optimizer, base, {"width": 64.0}, tokens, targets, 2, base_lr=lr, seed=s)
            for s in range(3)]
    for key in [("h0", 0), ("h1", 0), ("h2", 0), ("W_out", 0)]:
        lim = math.sqrt(sum((t.values[2][key] - t.values[0][key]).value_rms(64) ** 2 for t in traces) / 2)
        fin = math.sqrt(sum(rms(f["values"][2][key] - f["values"][0][key]) ** 2 for f in fins) / 3)
        assert abs(fin / lim - 1) < 0.08, (key, fin, lim)

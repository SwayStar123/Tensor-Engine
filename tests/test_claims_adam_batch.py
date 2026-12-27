"""Area AdamBatch (tensor_engine/claims/adam_batch.py): T executed muP Adam steps of an MLP with an n x n hidden matrix
on a batch of B > 1 training inputs.

Network x -> <v, tanh(W tanh(U x)/sqrt(n))>_n (readout multiplier 1/n; U: n x d), trained on the fixed batch x_0, x_1 in
R^d with the batch-mean logistic loss (1/B) sum_b log(1 + exp(-y_b f(x_b))) by the shipped `EngineOptimizer` Adam
(lr eta, eps eps0/n on U and v; lr eta/sqrt(n), eps eps0/(n sqrt(n)) on W), float64.
  * the executed program (transcribed below: G-vars by the executed op, events = exact outer averages over the n
    rows of the batch-mean gradient histories), the harness of the limit tests, equals the shipped optimizer's run at
    finite width (outputs f_(t,b), first-layer pre-activations h1_(t,b), readout weights after each step);
  * `adam_batch_gradient`: the batch-mean backward formulas are autograd's gradient of the batch-mean loss;
  * the engine's muP Adam rules for mlp(depth=2) are this network in another gauge (same run on the batch);
  * `adam_batch_limit` (tanh, logistic loss; no pivot hypothesis): the executed outputs
    f_(t,b) approach the limit of the IDEAL program (outer averages replaced by their expectations over the limit rows),
    computed by Monte Carlo over the limit row map (`_limit_m`, the NETSOR+ limit with Gram-Schmidt / Z-dot
    coefficients; outer expectations by sample averages over the same limit rows, i.e. the consistent pair), the error
    shrinking with the width.
"""
from __future__ import annotations

import math
import sys
from functools import partial

import numpy as np
import pytest
import torch

from tensor_engine import ADAM, derive_for, parameterize, torch_ops
from tensor_engine.claims import (ADAM_BATCH_CANCEL_PIVOT_ZERO, ADAM_BATCH_GRADIENT, ADAM_BATCH_LIMIT,
                                  ADAM_BATCH_PW_LIMIT, ADAM_BATCH_RELU_LIMIT, ADAM_BATCH_RELU_LIMIT_DISJOINT,
                                  ADAM_BATCH_RELU_NULL_TOP, ADAM_BATCH_RELU_WITNESS, ADAM_BATCH_DEDUP_QUANTITIES, ADAM_BATCH_DIAG_PIVOTS, ADAM_BATCH_GRAM_PIVOTS, ADAM_BATCH_OUTER_CONSISTENT,
                                  ADAM_BATCH_PIVOTS, ADAM_BATCH_SEP_PIVOTS, ADAM_BATCH_TANH_DEPENDENT,
                                  ADAM_BATCH_TANH_LOGISTIC,
                                  ADAM_BATCH_TANH_WEIGHTED, ADAM_BATCH_TANH_WEIGHTED_LIMIT)
from tensor_engine.torch_optim import EngineOptimizer

from .adam_programs import (BETAS, D, EPS0, ETA, T, adam_hist, check_concentration, groups, outer_avg, outer_avg_T,
                            run_program)
from tensor_engine.model_zoo.models import mlp
from .tp_helpers import _limit_m


B, DIM = 2, 2                                     # batch size, input dimension
XS = ((1.0, 0.5), (-0.4, 1.2))                    # the training inputs x_b
YS = (1.0, -1.0)                                  # labels: loss_b(f) = log(1 + exp(-y_b f))
OM = DIM + 1                                      # omega: the first slot instruction


def _fns(lib):
    tanh = torch.tanh if lib is torch else np.tanh
    return tanh, (lambda v: 1 - tanh(v) ** 2), (lambda b, f: -YS[b] / (1.0 + math.exp(YS[b] * f)))


def _prods(a_hist, b_hist, lib, i0, i1):
    """The batch-mean gradient history of the entries (rows i0:i1, all columns): (1/B) sum_b a_(r,b) (x) b_(r,b)."""
    outer = torch.outer if lib is torch else np.outer
    return [sum(outer(a[bb][i0:i1], b[bb]) for bb in range(B)) / B for a, b in zip(a_hist, b_hist)]


# the outer events over the batch-mean gradient histories (forward use, transposed use)
_outer_avg = partial(outer_avg, prods=_prods)
_outer_avg_T = partial(outer_avg_T, prods=_prods)


def _f(p):
    return OM + 3 * p


def _o(p):
    return OM + 3 * p + 1


def _b(p):
    return OM + 3 * p + 2


def _steps(g, m, lib, cache=None):
    """The row trajectory (`hh`, `h1`, `x1`, `h2`, `vv`, `dd`, `d1`) as far as the available G-vars g and moments m
    allow, the outer events computed as averages over the given rows (the executed program on the n rows; the ideal
    program's limit on the limit samples). ``cache``: one dict per run (an outer event, once computed, depends only
    on earlier G-vars and moments, so a run may reuse it at later instructions)."""
    def cached(key, fn):
        if cache is None:
            return fn()
        if key not in cache:
            cache[key] = fn()
        return cache[key]

    act, dact, dl = _fns(lib)
    K = len(g)
    st, gu, gv = [], [[] for _ in range(DIM)], []
    hh, vsum, t = [g[j] for j in range(DIM)], 0.0, 0
    while True:
        h1 = [sum(XS[b][j] * hh[j] for j in range(DIM)) for b in range(B)]
        s = {"hh": hh, "h1": h1, "x1": [act(x) for x in h1], "h2": [None] * B, "f": [None] * B,
             "dd": [None] * B, "yB": [None] * B, "d1": [None] * B, "v": None}
        st.append(s)
        if _f(t * B) >= K:
            return st
        # Every x1 is available before the first forward slot. Apply each block of the same Adam
        # history to all B columns once. The transposed slots still need their own later moments.
        s["yF"] = cached(("F", t), lambda: _outer_avg([st[r]["dd"] for r in range(t)],
                                                      [st[r]["x1"] for r in range(t)], lib.stack(s["x1"]).T, lib).T)
        for b in range(B):
            p = t * B + b
            if _f(p) >= K:
                return st
            s["h2"][b] = g[_f(p)] - ETA * s["yF"][b]
            s["v"] = g[DIM] - ETA * vsum
            if _o(p) >= len(m):
                return st
            s["f"][b] = m[_o(p)]
            s["dd"][b] = dl(b, s["f"][b]) * s["v"] * dact(s["h2"][b])
            if _b(p) >= K:
                return st
            s["yB"][b] = cached(("B", t, b), lambda: _outer_avg_T([st[r]["dd"] for r in range(t)],
                                                                  [st[r]["x1"] for r in range(t)], s["dd"][b], lib))
            s["d1"][b] = g[_b(p)] - ETA * s["yB"][b]
        gv.append(sum(dl(b, s["f"][b]) * act(s["h2"][b]) for b in range(B)) / B)
        vsum = vsum + adam_hist(gv, lib)
        for j in range(DIM):
            gu[j].append(sum(s["d1"][b] * dact(s["h1"][b]) * XS[b][j] for b in range(B)) / B)
        hh = [hh[j] - ETA * adam_hist(gu[j], lib) for j in range(DIM)]
        t += 1


def _prog():
    """`aMat`, `aTr`, sigma = 1, the inputs phiRow (x1_(t,b) at fI, delta h2_(t,b) at bI, 1 otherwise) and the moments
    psiRow (v_t tanh(h2_(t,b)) at oI). One program per run: its closures share that run's cache of outer events."""
    K = OM + 3 * B * (T + 1)
    cache: dict = {}                                       # the outer events of this run
    mat = tuple(0 if (k >= OM and (k - OM) % 3 != 1) else k + 1 for k in range(K))
    tr = tuple(k >= OM and (k - OM) % 3 == 2 for k in range(K))

    def inputs(g, m, k, n, lib):
        if k >= OM and (k - OM) % 3 in (0, 2):
            t, b = divmod((k - OM) // 3, B)
            s = _steps(g, m, lib, cache)[t]
            return s["x1"][b] if (k - OM) % 3 == 0 else s["dd"][b]
        return torch.ones(n, dtype=D) if lib is torch else np.ones(n)

    def moments(g, m, k, lib):
        if k >= OM and (k - OM) % 3 == 1:
            t, b = divmod((k - OM) // 3, B)
            s = _steps(g, m, lib, cache)[t]
            return s["v"] * _fns(lib)[0](s["h2"][b])
        return None
    return mat, tr, (1.0,) * K, inputs, moments


def _run_exec(n, gen):
    g, m, (W0,) = run_program(_prog(), n, gen)
    return g, m, W0


def _net(U, W, v, act=torch.tanh):
    n = v.shape[0]
    h1s, fs = [], []
    for x in XS:
        h1 = torch_ops.linear(torch.tensor(x, dtype=D), U, 1, 1)
        h2 = torch_ops.linear(act(h1), W, 1, 1, factor=1 / math.sqrt(n))
        h1s.append(h1)
        fs.append(torch_ops.linear(act(h2), v.reshape(1, n), 1, 1, factor=1 / n)[0])
    return h1s, fs


def _batch_loss(fs):
    return sum(torch.log1p(torch.exp(-y * f)) for y, f in zip(YS, fs)) / B


def _train(U, W, v, group_list, act=torch.tanh):
    """T steps of the shipped optimizer on the batch-mean loss; returns f_(t,b), h1_(t,b) and v_t for t = 0..T."""
    params = [p.clone().requires_grad_(True) for p in (U, W, v)]
    opt = EngineOptimizer([dict(g, optimizer=ADAM, params=[p], direction="adam", betas=BETAS) for g, p in zip(group_list, params)])
    fs, h1s, vs = [], [], []
    for t in range(T + 1):
        h1, f = _net(*params, act)
        fs.append([float(x.detach()) for x in f])
        h1s.append([x.detach().clone() for x in h1])
        vs.append(params[2].detach().clone())
        if t == T:
            break
        opt.zero_grad()
        _batch_loss(f).backward()
        opt.step()
    return fs, h1s, vs


def test_claims_have_no_exponent_reading():
    for claim in (ADAM_BATCH_GRADIENT, ADAM_BATCH_OUTER_CONSISTENT, ADAM_BATCH_PW_LIMIT,
                  ADAM_BATCH_LIMIT, ADAM_BATCH_RELU_LIMIT, ADAM_BATCH_RELU_NULL_TOP, ADAM_BATCH_RELU_LIMIT_DISJOINT,
                  ADAM_BATCH_RELU_WITNESS, ADAM_BATCH_PIVOTS, ADAM_BATCH_TANH_LOGISTIC, ADAM_BATCH_DEDUP_QUANTITIES,
                  ADAM_BATCH_DIAG_PIVOTS, ADAM_BATCH_GRAM_PIVOTS, ADAM_BATCH_SEP_PIVOTS, ADAM_BATCH_TANH_DEPENDENT,
                  ADAM_BATCH_TANH_WEIGHTED, ADAM_BATCH_TANH_WEIGHTED_LIMIT, ADAM_BATCH_CANCEL_PIVOT_ZERO):
        assert claim.terms == () and claim.lean_scaling is None


def test_weighted_claim_uses_normalized_unequal_multiplicities():
    identity = ADAM_BATCH_TANH_WEIGHTED.lean_identity
    assert "(B' : ℝ) * mult u / B" in identity
    assert "filter fun b => σ b = u ∧ s b ≠ 0" in identity
    assert "run (Programs.AdamBatch.weightedTanhCfg" in identity


SIGMA, WEIGHTS = (0, 0, 1), (4 / 3, 2 / 3)     # multiplicities 2, 1: B' m_u / B with B' = len(YS), B = len(SIGMA)


def _weighted_init(n):
    gen = torch.Generator().manual_seed(5)
    return (torch.randn(n, DIM, generator=gen, dtype=D), torch.randn(n, n, generator=gen, dtype=D),
            torch.randn(n, generator=gen, dtype=D))


def _run(init, loss, steps, *, record=False):
    """Run shipped Adam and return the final weights or a snapshot after every update."""
    params = [p.clone().requires_grad_(True) for p in init]
    opt = EngineOptimizer([dict(g, optimizer=ADAM, params=[p], direction="adam", betas=BETAS)
                           for g, p in zip(groups(init[2].shape[0]), params)])
    snapshots = []
    for _ in range(steps):
        opt.zero_grad()
        loss(*params).backward()
        opt.step()
        if record:
            snapshots.append([p.detach().clone() for p in params])
    return snapshots if record else [p.detach() for p in params]


def _expanded_loss(U, W, v):
    f = _net(U, W, v)[1]
    return sum(torch.log1p(torch.exp(-YS[u] * f[u])) for u in SIGMA) / len(SIGMA)


def _weighted_loss(U, W, v):
    f = _net(U, W, v)[1]
    return sum(w * torch.log1p(torch.exp(-y * fu)) for w, y, fu in zip(WEIGHTS, YS, f)) / len(YS)


def _quantities(U, W, v, x, dl):
    """h1, tanh(h1), h2, v, δh2 = ℓ'(f) v tanh'(h2) of one sample (`netQState`)."""
    n = v.shape[0]
    h1 = U @ torch.tensor(x, dtype=D)
    h2 = W @ torch.tanh(h1) / math.sqrt(n)
    f = (v * torch.tanh(h2)).sum() / n
    return h1, torch.tanh(h1), h2, v, dl(f) * v * (1 - torch.tanh(h2) ** 2)


@pytest.fixture(scope="module")
def weighted_trajectories():
    init = _weighted_init(32)
    return init, _run(init, _expanded_loss, T, record=True), _run(init, _weighted_loss, T, record=True)


def test_weighted_limit_quantities_are_the_weighted_class_quantities(weighted_trajectories):
    """`adam_batch_tanh_weighted_limit` (3): after k shipped Adam steps the expanded sample b has the h1, tanh(h1), h2, v
    of its class σ b in the weighted distinct run, and its δh2 is the weighted class's δh2 divided by the class weight
    (`sCoef` with s_b = 1)."""
    _, expanded, weighted = weighted_trajectories
    for (U, W, v), (Uw, Ww, vw) in zip(expanded, weighted):
        for b, u in enumerate(SIGMA):
            q = _quantities(U, W, v, XS[u], lambda f: -YS[u] / (1 + torch.exp(YS[u] * f)))
            qw = _quantities(Uw, Ww, vw, XS[u], lambda f: -WEIGHTS[u] * YS[u] / (1 + torch.exp(YS[u] * f)))
            for a, c in zip(q[:4], qw[:4]):
                assert torch.allclose(a, c, rtol=0, atol=1e-12)
            assert torch.allclose(q[4], qw[4] / WEIGHTS[u], rtol=0, atol=1e-12)
            assert float(q[4].abs().max()) > 1e-3


def test_unequal_multiplicities_train_like_the_weighted_distinct_batch(weighted_trajectories):
    """`adam_batch_tanh_weighted` on the shipped optimizer: the batch (x_0, x_0, x_1) (multiplicities 2, 1) and the
    distinct batch (x_0, x_1) with loss weights B' m_u / B = 4/3, 2/3 give the same Adam run."""
    init, expanded_steps, weighted_steps = weighted_trajectories
    expanded, weighted = expanded_steps[-1], weighted_steps[-1]
    moved = max(float((p - q).abs().max()) for p, q in zip(weighted, init))
    assert moved > 1e-3
    for p, q in zip(expanded, weighted):
        assert torch.allclose(p, q, rtol=0, atol=1e-12)


def test_dedup_quantities_includes_loss_dependent_backward_signal():
    """The exact deduplication claim includes δh2, rather than only the loss-independent forward quantities."""
    identity = ADAM_BATCH_DEDUP_QUANTITIES.lean_identity
    assert "BatchLimit.netDelta2 c'.act c'.dact (c'.dl (σ b))" in identity
    assert "c.dl b (s b * f) = s b * r * c'.dl (σ b) f" in identity


def test_executed_program_is_the_shipped_adam_run():
    """The program's moments f_(t,b), rows h1_(t,b) and v_t are the shipped optimizer's run."""
    n = 64
    gen = torch.Generator().manual_seed(3)
    g, m, W0 = _run_exec(n, gen)
    U = torch.stack([g[j] for j in range(DIM)], dim=1)
    fs, h1s, vs = _train(U, W0, g[DIM], groups(n))
    st = _steps(g, m, torch)
    for t in range(T + 1):
        for b in range(B):
            assert abs(fs[t][b] - m[_o(t * B + b)]) < 1e-11, (t, b, fs[t][b], m[_o(t * B + b)])
            assert torch.allclose(h1s[t][b], st[t]["h1"][b], rtol=1e-10, atol=1e-12)
        assert torch.allclose(vs[t], st[t]["v"], rtol=1e-10, atol=1e-12)
    assert max(abs(fs[T][b] - fs[0][b]) for b in range(B)) > 0.05     # the run moves the outputs by Theta(1)


def test_batch_mean_gradient_is_autograd():
    """`adam_batch_gradient`: the batch-mean backward formulas (gradV/gradW/gradU) are the gradient of the batch-mean
    loss through the executed ops (autograd)."""
    n = 16
    gen = torch.Generator().manual_seed(11)
    U = torch.randn(n, DIM, generator=gen, dtype=D)
    W = torch.randn(n, n, generator=gen, dtype=D)
    v = torch.randn(n, generator=gen, dtype=D)
    params = [p.clone().requires_grad_(True) for p in (U, W, v)]
    _, fs = _net(*params)
    _batch_loss(fs).backward()
    rn = math.sqrt(n)
    gU, gW, gv = torch.zeros(n, DIM, dtype=D), torch.zeros(n, n, dtype=D), torch.zeros(n, dtype=D)
    for b in range(B):
        x = torch.tensor(XS[b], dtype=D)
        h1 = U @ x
        h2 = (W @ torch.tanh(h1)) / rn
        f = (v * torch.tanh(h2)).sum() / n
        dl = -YS[b] / (1.0 + math.exp(YS[b] * float(f)))
        delta2 = dl * v * (1 - torch.tanh(h2) ** 2)                      # netDelta2
        dx1 = (W.T @ delta2) / rn                                        # netDx1
        gv += dl * (1 / n) * torch.tanh(h2) / B
        gW += (1 / n) * torch.outer(delta2, torch.tanh(h1)) / rn / B
        gU += (1 / n) * torch.outer(dx1 * (1 - torch.tanh(h1) ** 2), x) / B
    assert torch.allclose(params[0].grad, gU, rtol=1e-10, atol=1e-14)
    assert torch.allclose(params[1].grad, gW, rtol=1e-10, atol=1e-14)
    assert torch.allclose(params[2].grad, gv, rtol=1e-10, atol=1e-14)


def test_engine_adam_rules_are_this_network():
    """The engine's muP Adam rules for mlp(depth=2) (W_in: lr Theta(1), eps ~ 1/n; W_h1: init n^-1/2, lr ~ 1/n,
    eps ~ 1/n; W_out: init 1/n, lr ~ 1/n, eps Theta(1)) rendered in their gauge run the same steps on the batch.
    (That these are the derived exponents is asserted once, for the same graph and optimizer, in
    tests/test_claims_adam_limit.py.)"""
    d = derive_for(mlp(depth=2, act="tanh", biases=False), ADAM)
    rules = parameterize(d, ADAM)
    val = lambda mono, n: mono.value({"width": float(n)})
    n = 128
    gen = torch.Generator().manual_seed(5)
    U = torch.randn(n, DIM, generator=gen, dtype=D)
    W = torch.randn(n, n, generator=gen, dtype=D)
    v = torch.randn(n, generator=gen, dtype=D)
    ref_f, _, _ = _train(U, W, v, groups(n))
    # the engine's gauge: w_in = U, w_h = W/sqrt(n) (init n^-1/2), w_out = v/n (init 1/n), no multipliers
    params = [U.clone().requires_grad_(True), (W / math.sqrt(n)).requires_grad_(True),
              (v / n).reshape(1, n).requires_grad_(True)]
    engine_groups = [{"optimizer": ADAM, "params": [params[i]], "lr": ETA * val(rules[name].lr, n), "eps": EPS0 * val(rules[name].eps, n)}
                     for i, name in enumerate(("W_in", "W_h1", "W_out"))]
    opt = EngineOptimizer([dict(g, direction="adam", betas=BETAS) for g in engine_groups])
    for t in range(T + 1):
        fs = []
        for x in XS:
            h1 = torch_ops.linear(torch.tensor(x, dtype=D), params[0], 1, 1)
            h2 = torch_ops.linear(torch.tanh(h1), params[1], 1, 1)
            fs.append(torch_ops.linear(torch.tanh(h2), params[2], 1, 1)[0])
        for b in range(B):
            assert abs(float(fs[b].detach()) - ref_f[t][b]) < 1e-10, (t, b, float(fs[b].detach()), ref_f[t][b])
        if t == T:
            break
        opt.zero_grad()
        _batch_loss(fs).backward()
        opt.step()


def test_adam_batch_limit():
    """`adam_batch_limit`: f_(t,b) at widths 128..1024 approach the ideal program's Monte Carlo limit."""
    lim = _limit_m(_prog(), samples=5000, seed=0)[3]
    pairs = [(t, b) for t in (1, 2) for b in range(B)]
    f_lim = [lim[_o(t * B + b)] for t, b in pairs]
    assert max(abs(lim[_o(2 * B + b)] - lim[_o(b)]) for b in range(B)) > 0.05   # Theta(1) change along training
    widths, errs = (128, 256, 512, 1024), []
    for n in widths:
        sq = []
        for seed in range(6):
            _, m, _ = _run_exec(n, torch.Generator().manual_seed(1000 * n + seed))
            sq.append([(m[_o(t * B + b)] - f_lim[i]) ** 2 for i, (t, b) in enumerate(pairs)])
        errs.append(np.sqrt(np.mean(sq, axis=0)))
    errs = np.array(errs)
    assert np.all(errs[-1] < errs[0]), errs
    slope = np.polyfit(np.log(widths), np.log(np.sqrt(np.mean(errs ** 2, axis=1))), 1)[0]
    assert -0.9 < slope < -0.2, (errs, slope)              # ~ n^(-1/2), plus the limit's Monte Carlo error
    assert np.all(errs[-1] < 0.06), (errs, f_lim)


def _rms_outputs(n, seeds):
    """Root mean square over seeds of the executed outputs f_(t,b), t = 1, 2, at width n."""
    runs = [_run_exec(n, torch.Generator().manual_seed(1000 * n + seed))[1] for seed in range(seeds)]
    outs = [[m[_o(t * B + b)] for t in (1, 2) for b in range(B)] for m in runs]
    return np.sqrt(np.mean(np.square(outs), axis=0))


def test_cancelling_batch_has_a_limit(monkeypatch):
    """`adam_batch_limit` without pivots: the batch (x, 1), (−x, 1) cancels (signed labels 1 − 1), so the
    moment-reading ideal program is not rank stable (`adam_batch_cancel_pivot_zero`). Its limit is the trivial f* ≡ 0:
    f*_0 = 0 (`mom_out0`) and the aggregated ℓ̃' vanishes at 0, so every limit gradient is 0 and nothing moves; at
    width n the gradient is O(n^(-1/2)) and ε > 0 keeps Adam's update of that size. The executed outputs approach 0
    like test_adam_batch_limit (error ~ n^(-1/2)); positive control: the non-cancelling batch of this file stays
    Θ(1) away from 0 at the largest width."""
    widths = (128, 512, 2048)
    _set_batch(monkeypatch, ((1.0, 0.5), (-1.0, -0.5)), (1.0, 1.0))
    errs = np.array([_rms_outputs(n, 6) for n in widths])
    assert np.all(errs[-1] < errs[0]), errs
    slope = np.polyfit(np.log(widths), np.log(np.sqrt(np.mean(errs ** 2, axis=1))), 1)[0]
    assert -0.9 < slope < -0.2, (errs, slope)
    assert np.all(errs[-1] < 0.01), errs
    monkeypatch.undo()                                     # back to the batch of this file
    control = _rms_outputs(widths[-1], 3)
    assert np.all(control > 5 * errs[-1].max()) and np.all(control > 0.05), (control, errs)


def test_diag_pivots_are_nonzero(monkeypatch):
    """`adam_batch_diag_pivots`: for diagonal inputs x_b = lambda_b e_(sigma b) every use of W
    (forward and transposed, all slots) has a nonzero limit pivot (the Cholesky diagonal of the limit Gram matrix of
    its class, from the Monte Carlo limit row map)."""
    import sys
    monkeypatch.setattr(sys.modules[__name__], "XS", ((1.0, 0.0), (0.0, -0.7)))
    mat, tr, _, _, _ = _prog()
    _, L, _, _ = _limit_m(_prog(), samples=3000, seed=1)
    for k in range(OM, len(mat)):
        if (k - OM) % 3 != 1:                              # forward or transposed use of W
            assert L[k, k] > 1e-3, (k, L[k, k])


def test_gram_pivots_are_nonzero():
    """`adam_batch_gram_pivots`: for the batch of this file (non-diagonal inputs, nonsingular Gram
    matrix) every use of W (forward and transposed, all slots) has a nonzero limit pivot (Cholesky diagonal of the limit Gram
    matrix of its class, from the Monte Carlo limit row map)."""
    import sys
    gram = np.array([[sum(a * b for a, b in zip(x, y)) for y in XS] for x in XS])
    assert abs(np.linalg.det(gram)) > 0.1
    mat, _, _, _, _ = _prog()
    _, L, _, _ = _limit_m(_prog(), samples=3000, seed=2)
    for k in range(OM, len(mat)):
        if (k - OM) % 3 != 1:                              # forward or transposed use of W
            assert L[k, k] > 1e-3, (k, L[k, k])


def _w_pivots(seed):
    """The limit pivots of every use of W (forward and transposed), from the Monte Carlo limit row map."""
    prog = _prog()
    _, L, _, _ = _limit_m(prog, samples=3000, seed=seed)
    return np.array([L[k, k] for k in range(OM, len(prog[0])) if (k - OM) % 3 != 1])


def _set_batch(monkeypatch, xs, ys):
    mod = sys.modules[__name__]
    for name, value in (("B", len(xs)), ("DIM", len(xs[0])), ("OM", len(xs[0]) + 1), ("XS", xs), ("YS", ys)):
        monkeypatch.setattr(mod, name, value)


def test_dependent_pivots_are_nonzero(monkeypatch):
    """`adam_batch_sep_pivots` / `adam_batch_tanh_dependent`: every use of W has a nonzero limit pivot for linearly
    dependent inputs, both B = 3 > d = 2 ((1, 0), (0, 1), (1, 1)) and the Lean witness d = 1, x_b = b + 1. Thresholds
    come from two nulls: the Monte Carlo noise (two seeds; each pivot must exceed 5 times their difference) and exact
    dependence (x_1 = −x_0: tanh(h1_(0,1)) = −tanh(h1_(0,0)), whose zero pivots must sit at roundoff, and the witness'
    pivots 10^4 times above it)."""
    _set_batch(monkeypatch, ((1.0, 0.5), (-1.0, -0.5)), (1.0, -1.0))
    null = abs(_w_pivots(3)[2])                            # the forward use of slot (0, 1)
    assert null < 1e-8, null
    floor = max(null, np.finfo(float).eps)
    for xs, ys in ((((1.0, 0.0), (0.0, 1.0), (1.0, 1.0)), (1.0, -1.0, 1.0)), (((1.0,), (2.0,)), (1.0, -1.0))):
        _set_batch(monkeypatch, xs, ys)
        gram = np.array([[np.dot(x, y) for y in xs] for x in xs])
        assert abs(np.linalg.det(gram)) < 1e-12           # singular: beyond `adam_batch_gram_pivots`
        p1, p2 = _w_pivots(3), _w_pivots(4)
        assert np.all(np.minimum(p1, p2) > 5 * np.abs(p1 - p2)), (p1, p2)
        assert np.all(np.minimum(p1, p2) > 1e4 * floor), (p1, floor)


def _ylog(y, f):
    return -y / (1.0 + math.exp(y * f))


def _bI0_pivots(monkeypatch, xs, dls, b):
    """The limit pivot of the step-0 transposed use bI(0, b) for classes x_u with aggregated loss derivatives dls[u],
    at two Monte Carlo seeds."""
    import sys
    _set_batch(monkeypatch, xs, (1.0,) * len(xs))
    # The prefix through bI(0, b) has identical Gaussian rows and never reads a later instruction.
    monkeypatch.setattr(sys.modules[__name__], "T", 0)
    monkeypatch.setattr(sys.modules[__name__], "_fns", lambda lib: (
        torch.tanh if lib is torch else np.tanh, lambda v: 1 - (torch.tanh if lib is torch else np.tanh)(v) ** 2,
        lambda u, f: dls[u](f)))
    return np.array([_w_pivots(seed)[2 * b + 1] for seed in (3, 4)])


def _cancel(f):
    return (_ylog(1.0, f) + _ylog(-1.0, f)) / 2


def test_cancelling_class_kills_the_transposed_pivot(monkeypatch):
    """`adam_batch_cancel_pivot_zero`: the class (x, 1), (−x, 1) deduplicates (`aggTanhCfg`) to ℓ̃'(f) =
    (ℓ'_1(f) + ℓ'_(−1)(f))/2, which vanishes at 0, and the bI(0, 0) Monte Carlo pivot is the predicted null
    |ℓ̃'(f̂_(0,0))| / |ℓ'_1(f̂_(0,0))| times the consistent class's pivot (f̂_(0,0) is 0 within its standard error,
    `test_step0_outputs_vanish`). Positive controls: the consistent class (x, 1), (−x, −1) (ℓ̃' = ℓ'_1) and the
    non-cancelling inconsistent class (x, 1), (x, 1), (−x, 1) (ℓ̃' = (2 ℓ'_1 + ℓ'_(−1))/3) stay 10 seed differences
    above 0."""
    one = ((1.0, 0.5),)
    cancel = _bI0_pivots(monkeypatch, one, (_cancel,), 0)
    consistent = _bI0_pivots(monkeypatch, one, (lambda f: _ylog(1.0, f),), 0)
    unequal = _bI0_pivots(monkeypatch, one, (lambda f: (2 * _ylog(1.0, f) + _ylog(-1.0, f)) / 3,), 0)
    f00 = np.array([_outputs(seed)[0][0][0][0] for seed in (3, 4)])
    null = np.abs([_cancel(f) / _ylog(1.0, f) for f in f00]) * consistent
    assert np.allclose(cancel, null, rtol=1e-6, atol=1e-12), (cancel, null)
    noise = max(abs(consistent[0] - consistent[1]), abs(unequal[0] - unequal[1]))
    assert np.all(cancel < 0.01 * consistent), (cancel, consistent)
    assert np.all(consistent > 10 * noise) and np.all(unequal > 10 * noise), (consistent, unequal, noise)


def _outputs(seed):
    """The Monte Carlo limit outputs f̂_(t,b) (b < B) of the current batch and their standard errors, for each step
    t = 0..T, and the limit rows."""
    prog = _prog()
    _, _, z, m = _limit_m(prog, samples=3000, seed=seed)
    return [[(m[k], float(np.std(prog[4](z[:k], m[:k], k, np))) / math.sqrt(3000))
             for k in (_o(t * B + b) for b in range(B))] for t in range(T + 1)], z


def test_step0_outputs_vanish(monkeypatch):
    """`adam_batch_cancel_pivot_zero` (1), `mom_out0`: every step-0 limit output is 0, so |f̂_(0,b)| stays within 4
    Monte Carlo standard errors, for two batches and two seeds. The detector fires (|f̂| > 10 SE) on the step-1
    outputs of the same runs and on a perturbed step-0 output, readout mean 0.5 and act = tanh(· + 0.5), on the same
    samples."""
    monkeypatch.setattr(sys.modules[__name__], "T", 1)  # only the step-0 null and step-1 control are read
    for xs, ys in ((XS, YS), (((1.0, 0.5), (0.5, -1.0)), (1.0, 1.0))):
        _set_batch(monkeypatch, xs, ys)
        for seed in (3, 4):
            (out0, out1, *_), z = _outputs(seed)
            assert all(abs(f) < 4 * se for f, se in out0), out0
            assert all(abs(f) > 10 * se for f, se in out1), out1
            for b in range(B):
                w = (z[DIM] + 0.5) * np.tanh(z[_f(b)] + 0.5)
                assert abs(w.mean()) > 10 * w.std() / math.sqrt(w.size), (b, w.mean())


def test_cancelling_class_in_place(monkeypatch):
    """`adam_batch_cancel_pivot_zero` (2): a cancelling class u = 1 after a consistent class 0 (two classes in ℝ², the
    Lean witness's pattern) has a zero bI(0, 1) pivot in the given class order. Its Monte Carlo pivot is the predicted
    null |ℓ̃'_1(f̂_(0,1))| / |ℓ'_1(f̂_(0,1))| times the pivot with class 1 consistent (the step-0 rows do not read ℓ',
    and f̂_(0,1) is 0 within its standard error, `test_step0_outputs_vanish`); the consistent pivot stays above 0.1."""
    two = ((1.0, 0.5), (0.5, -1.0))
    cancel = _bI0_pivots(monkeypatch, two, (lambda f: _ylog(1.0, f), _cancel), 1)
    consistent = _bI0_pivots(monkeypatch, two, (lambda f: _ylog(1.0, f), lambda f: _ylog(1.0, f)), 1)
    f01 = np.array([_outputs(seed)[0][0][1][0] for seed in (3, 4)])
    null = np.abs([_cancel(f) / _ylog(1.0, f) for f in f01]) * consistent
    assert np.allclose(cancel, null, rtol=1e-6, atol=1e-12), (cancel, null)
    assert np.all(consistent > 0.1) and np.all(cancel < 0.01 * consistent), (cancel, consistent)


# signed expanded batch: (class, sign) per sample: x_0, its antipode (signed label kept), a zero input, x_1
SIGNED = ((0, 1.0), (0, -1.0), (0, 0.0), (1, 1.0))
SIGNED_WEIGHTS = (1.0, 0.5)                      # B' m_u / B with m = (2, 1) nonzero signs, B' = 2, B = 4


def _signed_inputs():
    return [tuple(s * a for a in XS[u]) for u, s in SIGNED]


def _signed_labels():
    return [s * YS[u] if s != 0 else 1.0 for u, s in SIGNED]


def _signed_loss(U, W, v):
    return sum(torch.log1p(torch.exp(-y * _out(U, W, v, x)))
               for x, y in zip(_signed_inputs(), _signed_labels())) / len(SIGNED)


def _signed_class_loss(U, W, v):
    return sum(w * torch.log1p(torch.exp(-YS[u] * _out(U, W, v, XS[u])))
               for u, w in enumerate(SIGNED_WEIGHTS)) / len(SIGNED_WEIGHTS)


def _out(U, W, v, x):
    h2 = _quantities(U, W, v, x, lambda f: f)[2]
    return (v * torch.tanh(h2)).sum() / v.shape[0]


def test_signed_batch_trains_like_the_weighted_distinct_batch():
    """`adam_batch_tanh_weighted` with signs on the shipped optimizer: the batch x_0, −x_0 (signed label consistent), 0,
    x_1 trains exactly like the distinct batch x_0, x_1 with weights 1, 1/2; after k steps the output on −x_0 is minus
    the output on x_0, the zero sample's output is 0, and its δh2 is ℓ'_b(0) tanh'(0) v (`qCoef`, `qIdx`)."""
    init = _weighted_init(32)
    for k in range(1, T + 1):
        signed = _run(init, _signed_loss, k)
        weighted = _run(init, _signed_class_loss, k)
        assert max(float((p - q).abs().max()) for p, q in zip(weighted, init)) > 1e-3
        for p, q in zip(signed, weighted):
            assert torch.allclose(p, q, rtol=0, atol=1e-12)
        U, W, v = signed
        assert abs(float(_out(U, W, v, _signed_inputs()[1]) + _out(U, W, v, XS[0]))) < 1e-12
        zero = _quantities(U, W, v, _signed_inputs()[2], lambda f: -1.0 / (1 + torch.exp(f)))
        assert float(_out(U, W, v, _signed_inputs()[2])) == 0.0
        assert torch.allclose(zero[4], -0.5 * v, rtol=0, atol=1e-12)


def _relu_fns(lib):
    relu = torch.relu if lib is torch else (lambda v: np.maximum(v, 0))
    return relu, (lambda v: (v > 0) * 1.0), (lambda b, f: -YS[b] / (1.0 + math.exp(YS[b] * f)))


def test_relu_batch_outputs_concentrate(monkeypatch):
    """`adam_batch_relu_limit_disjoint` / `adam_batch_relu_witness` on the shipped optimizer: relu, the one-hot batch
    x_b = e_b with labels (1, -1) (the witness' inputs and loss), the outputs f_(T,b) after T shipped Adam steps
    (a) concentrate as the width grows: their spread across seeds falls at the slope of `check_concentration` (null:
    spread independent of the width; control: a hidden coordinate h1_(T,0), whose spread is width independent), and
    (b) approach the Monte Carlo limit of the frozen ideal program, the NETSOR+ limit row map of `_limit_m` with
    act' = 1[. > 0] (the root mean square error over seeds falls with the width like n^(-1/2), plus the limit's Monte
    Carlo error; the limit has moved from f_0)."""
    _set_batch(monkeypatch, ((1.0, 0.0), (0.0, 1.0)), (1.0, -1.0))
    monkeypatch.setattr(sys.modules[__name__], "_fns", _relu_fns)
    lim = _limit_m(_prog(), samples=5000, seed=0)[3]
    f_lim = np.array([lim[_o(T * B + b)] for b in range(B)])
    assert np.all(np.abs(f_lim) > 0.1), f_lim
    cache = {}

    def run(n, seed):
        if (n, seed) not in cache:
            gen = torch.Generator().manual_seed(1000 * n + seed)
            U, W, v = (torch.randn(shape, generator=gen, dtype=D) for shape in ((n, DIM), (n, n), (n,)))
            fs, h1s, _ = _train(U, W, v, groups(n), torch.relu)
            cache[n, seed] = (np.array(fs[T]), float(h1s[T][0][0]))
        return cache[n, seed]

    widths, seeds = (128, 512, 2048), 16
    check_concentration(lambda n, s: run(n, s)[0], widths, seeds, lambda n, s: run(n, s)[1])
    errs = np.array([np.sqrt(np.mean([(run(n, s)[0] - f_lim) ** 2 for s in range(seeds)], axis=0)) for n in widths])
    assert np.all(errs[-1] < errs[0]), errs
    slope = np.polyfit(np.log(widths), np.log(np.sqrt(np.mean(errs ** 2, axis=1))), 1)[0]
    assert -0.9 < slope < -0.3, (errs, slope)
    # heuristic: the slope window brackets −1/2; the bound extrapolates n^(-1/2) from the smallest width,
    # with a factor 2 for the seed noise of the RMS estimates and the Monte Carlo error of the limit
    assert np.all(errs[-1] < 2 * errs[0] * np.sqrt(widths[0] / widths[-1])), (errs, f_lim)

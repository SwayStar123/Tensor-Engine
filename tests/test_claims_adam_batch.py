"""Area AdamBatch (tensor_engine/claims/adam_batch.py): T executed muP Adam steps of an MLP with an n x n hidden matrix
on a batch of B > 1 training inputs.

Network x -> <v, tanh(W tanh(U x)/sqrt(n))>_n (readout multiplier 1/n; U: n x d), trained on the fixed batch x_0, x_1 in
R^d with the batch-mean logistic loss (1/B) sum_b log(1 + exp(-y_b f(x_b))) by the shipped `EngineOptimizer` Adam
(lr eta, eps eps0/n on U and v; lr eta/sqrt(n), eps eps0/(n sqrt(n)) on W), float64.
  * `adam_batch_gradient`: the batch-mean backward formulas are autograd's gradient of the batch-mean loss;
  * the engine's muP Adam rules for mlp(depth=2) are this network in another gauge (same run on the batch);
  * duplicated, weighted and signed batches train as their weighted distinct batch.
The limit and pivot claims are Lean-proved and read by no engine rule, so they have no Monte Carlo test.
"""
from __future__ import annotations

import math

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

from tensor_engine.model_zoo.models import mlp
from .adam_programs import BETAS, D, EPS0, ETA, T, groups


B, DIM = 2, 2                                     # batch size, input dimension
XS = ((1.0, 0.5), (-0.4, 1.2))                    # the training inputs x_b
YS = (1.0, -1.0)                                  # labels: loss_b(f) = log(1 + exp(-y_b f))


def _net(U, W, v):
    n = v.shape[0]
    fs = []
    for x in XS:
        h1 = torch_ops.linear(torch.tensor(x, dtype=D), U, 1, 1)
        h2 = torch_ops.linear(torch.tanh(h1), W, 1, 1, factor=1 / math.sqrt(n))
        fs.append(torch_ops.linear(torch.tanh(h2), v.reshape(1, n), 1, 1, factor=1 / n)[0])
    return fs


def _batch_loss(fs):
    return sum(torch.log1p(torch.exp(-y * f)) for y, f in zip(YS, fs)) / B


def _train(U, W, v, group_list):
    """T steps of the shipped optimizer on the batch-mean loss; returns f_(t,b) for t = 0..T."""
    params = [p.clone().requires_grad_(True) for p in (U, W, v)]
    opt = EngineOptimizer([dict(g, optimizer=ADAM, params=[p], direction="adam", betas=BETAS)
                           for g, p in zip(group_list, params)])
    fs = []
    for t in range(T + 1):
        f = _net(*params)
        fs.append([float(x.detach()) for x in f])
        if t == T:
            break
        opt.zero_grad()
        _batch_loss(f).backward()
        opt.step()
    return fs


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
    f = _net(U, W, v)
    return sum(torch.log1p(torch.exp(-YS[u] * f[u])) for u in SIGMA) / len(SIGMA)


def _weighted_loss(U, W, v):
    f = _net(U, W, v)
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


def test_batch_mean_gradient_is_autograd():
    """`adam_batch_gradient`: the batch-mean backward formulas (gradV/gradW/gradU) are the gradient of the batch-mean
    loss through the executed ops (autograd)."""
    n = 16
    gen = torch.Generator().manual_seed(11)
    U = torch.randn(n, DIM, generator=gen, dtype=D)
    W = torch.randn(n, n, generator=gen, dtype=D)
    v = torch.randn(n, generator=gen, dtype=D)
    params = [p.clone().requires_grad_(True) for p in (U, W, v)]
    fs = _net(*params)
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
    ref_f = _train(U, W, v, groups(n))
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



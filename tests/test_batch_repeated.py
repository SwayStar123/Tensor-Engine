"""Repeated inputs in a batch (a singular input Gram matrix): the shipped `EngineOptimizer` on the batch-mean loss of a
repeated batch is the same run as on the distinct samples with weights m_u / B (`claims.adam_batch`,
`claims.muon_batch`), float64. Unequal Adam multiplicities and the network's gauge: tests/test_claims_adam_batch.py."""
from __future__ import annotations

import math

import torch

from tensor_engine import torch_ops
from tensor_engine.torch_optim import EngineOptimizer
from tensor_engine import ADAM
from tests.tp_helpers import MUON_HIDDEN_SGD_EDGES


D = torch.float64
ETA, EPS0, BETAS, T = 0.5, 0.3, (0.9, 0.99), 4
DIM = 3
XU = ((1.0, 0.5, 0.0), (-0.4, 1.2, 0.3), (0.2, -0.9, 1.1))      # distinct inputs, nonsingular Gram
YU = (1.0, -1.0, 1.0)


def _net(U, W, v, x):
    n = v.shape[0]
    h1 = torch_ops.linear(torch.tensor(x, dtype=D), U, 1, 1)
    h2 = torch_ops.linear(torch.tanh(h1), W, 1, 1, factor=1 / math.sqrt(n))
    return h1, torch_ops.linear(torch.tanh(h2), v.reshape(1, n), 1, 1, factor=1 / n)[0]


def _groups(n):
    return [{"lr": ETA, "eps": EPS0 / n}, {"lr": ETA / math.sqrt(n), "eps": EPS0 / (n * math.sqrt(n))},
            {"lr": ETA, "eps": EPS0 / n}]


def _train(inputs, labels, weights, init, n):
    """T shipped Adam steps on sum_s weights[s] log(1 + exp(-y_s f(x_s))); returns the outputs / h1 / weights per step."""
    U, W, v = (p.clone().requires_grad_(True) for p in init)
    opt = EngineOptimizer([dict(g, optimizer=ADAM, params=[p], direction="adam", betas=BETAS) for g, p in zip(_groups(n), (U, W, v))])
    record = []
    for t in range(T + 1):
        outs = [_net(U, W, v, x) for x in inputs]
        record.append(([float(f.detach()) for _, f in outs], [h.detach().clone() for h, _ in outs],
                       [p.detach().clone() for p in (U, W, v)]))
        if t == T:
            break
        opt.zero_grad()
        sum(w * torch.log1p(torch.exp(-y * f)) for w, y, (_, f) in zip(weights, labels, outs)).backward()
        opt.step()
    return record


def _init(n, seed):
    gen = torch.Generator().manual_seed(seed)
    return (torch.randn(n, DIM, generator=gen, dtype=D), torch.randn(n, n, generator=gen, dtype=D),
            torch.randn(n, generator=gen, dtype=D))


def test_equal_repetition_is_the_unweighted_batch_of_distinct_samples():
    """m copies of every sample: the aggregated weights are all 1/B' (`Programs.agg_rep`: B'/(m B') m = 1)."""
    n, m = 32, 3
    inputs = [x for x in XU for _ in range(m)]
    labels = [y for y in YU for _ in range(m)]
    init = _init(n, 7)
    rep = _train(inputs, labels, [1 / len(inputs)] * len(inputs), init, n)
    dedup = _train(XU, YU, [1 / len(XU)] * len(XU), init, n)
    for (f_r, _, w_r), (f_d, _, w_d) in zip(rep, dedup):
        assert all(abs(f_r[u * m] - f_d[u]) < 1e-12 for u in range(len(XU)))
        assert all(torch.allclose(a, b, atol=1e-12) for a, b in zip(w_r, w_d))


# ----- Muon (`claims.muon_batch.MUON_BATCH_REPEATED`) ---------------------------------------------------------------

MU, ETA_M, LAM, EPS0_M = 0.5, 0.5, 0.5, 0.05
XM = ((1.0, 0.3, -0.2), (-0.4, 0.9, 0.5), (0.3, -0.7, 1.1))        # distinct inputs, nonsingular Gram (d = 3 = B')


def _train_muon(inputs, init, n, steps=3, weights=None):
    """Shipped EngineOptimizer: Muon on W (lr lam sqrt(n), eps eps0/sqrt(n), Nesterov mu), SGD on U and v (lr eta n), on the
    loss sum_b weights[b] softplus(-f(x_b)) (default: the batch mean); returns the outputs and weights after each step."""
    weights = weights or [1 / len(inputs)] * len(inputs)
    U, W, v = (p.clone().requires_grad_(True) for p in init)
    opt = EngineOptimizer([dict(optimizer=MUON_HIDDEN_SGD_EDGES, params=[W], lr=LAM * math.sqrt(n), direction="muon", eps=EPS0_M / math.sqrt(n),
                                momentum=MU, betas=(0.9, 0.99)),
                           dict(optimizer=MUON_HIDDEN_SGD_EDGES, params=[U, v], lr=ETA_M * n, direction="sgd", betas=(0.0, 0.0))])
    record = []
    for t in range(steps + 1):
        outs = [_net(U, W, v, x) for x in inputs]
        record.append(([float(f.detach()) for _, f in outs], [p.detach().clone() for p in (U, W, v)]))
        if t == steps:
            break
        opt.zero_grad()
        sum(w * torch.nn.functional.softplus(-f) for w, (_, f) in zip(weights, outs)).backward()
        opt.step()
    return record


def test_muon_repeated_batch_equals_the_distinct_batch():
    n, m = 16, 3
    inputs = [x for x in XM for _ in range(m)]
    for seed in (0, 1, 2):
        init = _init(n, seed)
        rep = _train_muon(inputs, init, n)
        dist = _train_muon(XM, init, n)
        for (f_r, w_r), (f_d, w_d) in zip(rep, dist):
            assert all(abs(f_r[u * m + j] - f_d[u]) < 1e-9 for u in range(len(XM)) for j in range(m))
            for a, b in zip(w_r, w_d):
                assert torch.allclose(a, b, atol=1e-9, rtol=1e-8)


def test_muon_unequal_multiplicities_equal_the_weighted_distinct_batch():
    """`muon_batch_tanh_weighted` (1): multiplicities (1, 2, 3) train like the distinct batch with loss weights m_u / B."""
    n, mult = 16, (1, 2, 3)
    inputs = [x for x, m in zip(XM, mult) for _ in range(m)]
    weights = [m / len(inputs) for m in mult]
    for seed in (0, 1, 2):
        init = _init(n, seed)
        rep = _train_muon(inputs, init, n)
        dist = _train_muon(XM, init, n, weights=weights)
        moved = max(float((a - b).abs().max()) for a, b in zip(dist[-1][1], init))
        assert moved > 1e-3
        for (_, w_r), (_, w_d) in zip(rep, dist):
            for a, b in zip(w_r, w_d):
                assert torch.allclose(a, b, atol=1e-9, rtol=1e-8)

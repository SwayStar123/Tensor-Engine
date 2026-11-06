"""Area HyperDepth: the claims in tensor_engine/claims/hyper_depth.py.

(a) names and Lean templates;
(b) the executed `torch_ops.sinkhorn` (float64): column sums at most n / (n + eps) for iters >= 2, which iters = 1
    can exceed (so the hypothesis is needed);
(c) the sup-norm bound on executed `torch_ops.sinkhorn` mixers run through the executed `torch_ops.hyper_update`;
(d) the abstract-mixer bounds (disagreement per block and summed over depth, summed feedback) on the executed
    `torch_ops.hyper_update` with doubly stochastic mixings whose contraction rho is measured as the largest singular
    value of M^T on zero-sum vectors.
"""
from __future__ import annotations

import pytest
import torch

from tensor_engine.claims.hyper_depth import (AREA, CLAIMS, HYPER_CONSENSUS_FEEDBACK, SINKHORN_LEAKAGE,
                                              SINKHORN_STACK_SUP)
from tensor_engine.torch_ops import hyper_update, sinkhorn

DT = torch.float64
SLACK = 1 + 1e-12


# ----- (a) names and templates ---------------------------------------------------------------------------------------

def test_area_and_claim_names():
    assert AREA == "HyperDepth"
    assert [c.name for c in CLAIMS] == ["sinkhorn_leakage", "sinkhorn_stack_sup", "hyper_consensus_feedback"]
    assert all(not c.terms and not c.facts for c in CLAIMS)


def test_lean_templates_fill_and_name_the_executed_ops():
    for claim in CLAIMS:
        assert "{c" not in claim._fill(claim.lean_identity)
        assert f"def {claim.name}_identity : Prop" in claim.lean()
    assert "Ops.sinkhorn iters eps" in SINKHORN_LEAKAGE.lean()
    assert "Ops.hyperUpdate σ (X l) (Ops.sinkhorn iters eps (Z l))" in SINKHORN_STACK_SUP.lean()
    assert "Ops.hyperUpdate" in HYPER_CONSENSUS_FEEDBACK.lean()


# ----- (b) the executed Sinkhorn leaks mass --------------------------------------------------------------------------

def _logits(n, scale, seed, batch=20):
    g = torch.Generator().manual_seed(seed)
    return torch.randn(batch, n, n, generator=g, dtype=DT) * scale


@pytest.mark.parametrize("n", [1, 2, 4, 16])
@pytest.mark.parametrize("eps", [1e-3, 0.1, 1.0])
@pytest.mark.parametrize("iters", [2, 3, 20])
@pytest.mark.parametrize("scale", [1.0, 100.0])
def test_column_sums_and_defect_follow_the_leakage_bound(n, eps, iters, scale):
    out = sinkhorn(_logits(n, scale, n), iters, eps)
    columns = out.sum(-2)
    bound = n / (n + eps)
    assert (columns <= bound * SLACK).all()
    assert (1 - columns >= eps / (n + eps) / SLACK).all()


def test_one_iteration_can_exceed_the_bound():
    # n = 1 is excluded: with one stream the proposed and actual bounds coincide in the sharp-logit limit.
    for n in (2, 4, 16):
        for eps in (1e-3, 0.1, 1.0):
            # If every row concentrates on column zero, its column sum tends to
            # n(1+eps)/(n(1+eps)+eps), strictly above n/(n+eps) by cross multiplication.
            logits = torch.zeros(8, n, n, dtype=DT)
            logits[:, :, 0] = 1000.0
            columns = sinkhorn(logits, 1, eps).sum(-2)
            assert columns.max().item() > n / (n + eps)


# ----- (c) the executed Sinkhorn stack contracts in the sup norm -----------------------------------------------------

@pytest.mark.parametrize("n,d,L,iters,eps,scale", [(2, 3, 40, 2, 0.1, 1.0), (4, 5, 60, 3, 0.01, 10.0),
                                                   (16, 2, 30, 20, 1.0, 100.0)])
def test_executed_sinkhorn_stack_sup_norm_upper_bound(n, d, L, iters, eps, scale):
    g = torch.Generator().manual_seed(n * L)
    sigma = 0.3
    q = n / (n + eps)
    x = [torch.randn(n, d, generator=g, dtype=DT)]
    writes = []
    for _ in range(L):
        mixing = sinkhorn(torch.randn(n, n, generator=g, dtype=DT) * scale, iters, eps)
        c, b = torch.randn(n, generator=g, dtype=DT), torch.randn(d, generator=g, dtype=DT)
        writes.append((sigma * torch.outer(c, b)).abs().max().item())
        x.append(hyper_update(x[-1], mixing, c, b, sigma))
    for l in range(L + 1):
        bound = q ** l * x[0].abs().max().item() + sum(q ** (l - 1 - j) * writes[j] for j in range(l))
        assert x[l].abs().max().item() <= bound * SLACK


# ----- (d) abstract doubly stochastic mixers on the executed update ------------------------------------------------

def _frob(x):
    return x.norm()


def _dev(x):
    return x - x.mean(0, keepdim=True)


def _doubly_stochastic(n, g):
    """(1 - s) times a convex combination of permutations plus s times the uniform matrix."""
    weights = torch.rand(n, generator=g, dtype=DT)
    weights /= weights.sum()
    perms = sum(w * torch.eye(n, dtype=DT)[torch.randperm(n, generator=g)] for w in weights)
    s = 0.2 + 0.5 * torch.rand(1, generator=g, dtype=DT).item()
    return (1 - s) * perms + s * torch.ones(n, n, dtype=DT) / n


def _rho(m):
    """Largest singular value of M^T on the zero-sum vectors."""
    n = m.shape[0]
    return torch.linalg.matrix_norm(m.T @ (torch.eye(n, dtype=DT) - torch.ones(n, n, dtype=DT) / n), ord=2).item()


@pytest.mark.parametrize("n,d,L,beta,gamma", [(2, 3, 12, 1.0, 1.0), (4, 5, 30, 0.5, 1.0), (6, 2, 60, 1.0, 0.7)])
def test_disagreement_and_feedback_obey_the_r1_bounds(n, d, L, beta, gamma):
    g = torch.Generator().manual_seed(n * L)
    h_beta = (1.0 / L) ** beta
    h_gamma = (1.0 / L) ** gamma
    sigma = 0.7
    mixings = [_doubly_stochastic(n, g) for _ in range(L)]
    writes = [torch.randn(n, generator=g, dtype=DT) for _ in range(L)]
    branches = [torch.randn(d, generator=g, dtype=DT) for _ in range(L)]
    derivs = [torch.randn(n, n, generator=g, dtype=DT) for _ in range(L)]
    derivs = [m - m.mean(0, keepdim=True) for m in derivs]          # zero column sums
    rho = max(_rho(m) for m in mixings)
    assert 0 < rho < 1
    coupling = (1 - rho) / h_beta  # g, from g h^beta = 1 - rho
    w0 = max(abs(sigma) * (c - c.mean()).norm().item() * b.norm().item() for c, b in zip(writes, branches)) / h_gamma
    dm_alpha = max(torch.linalg.matrix_norm(m, ord=2).item() for m in derivs) / h_beta
    x = [torch.randn(n, d, generator=g, dtype=DT)]
    for m, c, b in zip(mixings, writes, branches):
        x.append(hyper_update(x[-1], m, c, b, sigma))
    y = [_frob(_dev(s)).item() for s in x]
    for l in range(L + 1):
        assert y[l] <= (rho ** l * y[0] + w0 / coupling * (h_gamma / h_beta)) * SLACK  # disagreement per block
    assert h_beta * sum(y[:L]) <= (y[0] + w0 * L * h_gamma) / coupling * SLACK  # summed over depth
    feedback = sum(_frob(dm.T @ s).item() for dm, s in zip(derivs, x))
    assert feedback <= dm_alpha / coupling * (y[0] + w0 * L * h_gamma) * SLACK  # summed feedback
    assert feedback > 0

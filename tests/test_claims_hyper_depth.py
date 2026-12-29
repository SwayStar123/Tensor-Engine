"""Area HyperDepth: the claims in tensor_engine/claims/hyper_depth.py.

(a) names and Lean templates;
(b) the executed `torch_ops.sinkhorn` (float64): column sums at most 1 / (1 + eps/n + eps^2) for iters >= 2, which iters = 1
    can exceed (so the hypothesis is needed); under bounded logits within 4 exp(8 H) eps of one; at zero logits
    a constant matrix with defect at least eps / (n + eps) (the witness);
(c) the sup-norm bounds (discounted and geometric) on executed `torch_ops.sinkhorn` mixers run through the executed
    `torch_ops.hyper_update`;
(d) the disagreement (per block and summed over depth) and conditional feedback bounds on the executed stack at
    h_beta = h_gamma = 1, the mixers' contraction rho measured as the largest singular value of M^T on zero-sum
    vectors and R as the largest sup norm of the run; the random zero-column-sum Dm are unrelated to the mixers, so
    this checks the inequality, not a derivative.
"""
from __future__ import annotations

import math

import pytest
import torch

from tensor_engine.claims.hyper_depth import (AREA, CLAIMS, SINKHORN_LEAKAGE, SINKHORN_STACK_CONSENSUS,
                                              SINKHORN_STACK_SUP)
from tensor_engine.torch_ops import hyper_update, sinkhorn

DT = torch.float64
SLACK = 1 + 1e-12


# ----- (a) names and templates ---------------------------------------------------------------------------------------

def test_area_and_claim_names():
    assert AREA == "HyperDepth"
    assert [c.name for c in CLAIMS] == ["sinkhorn_leakage", "sinkhorn_stack_sup", "sinkhorn_stack_consensus",
                                        "sinkhorn_row_defect", "stream_mean_retention"]
    assert all(not c.terms and not c.facts for c in CLAIMS)


def test_lean_templates_fill_and_name_the_executed_ops():
    for claim in CLAIMS:
        assert "{c" not in claim._fill(claim.lean_identity)
        assert f"def {claim.name}_identity : Prop" in claim.lean()
    assert "Ops.sinkhorn iters eps" in SINKHORN_LEAKAGE.lean()
    assert "Ops.hyperUpdate σ (X l) (Ops.sinkhorn iters eps (Z l))" in SINKHORN_STACK_SUP.lean()
    assert "Ops.hyperUpdate σ (X l) (Ops.sinkhorn iters eps (Z l))" in SINKHORN_STACK_CONSENSUS.lean()


# ----- (b) the executed Sinkhorn leaks mass --------------------------------------------------------------------------

def _logits(n, scale, seed, batch=20):
    g = torch.Generator().manual_seed(seed)
    return torch.randn(batch, n, n, generator=g, dtype=DT) * scale


@pytest.mark.parametrize("n", [1, 2, 4, 16])
@pytest.mark.parametrize("eps", [1e-3, 0.1, 1.0])
@pytest.mark.parametrize("iters", [2, 3, 20])
@pytest.mark.parametrize("scale", [1.0, 100.0])
def test_column_sums_follow_the_leakage_bound(n, eps, iters, scale):
    columns = sinkhorn(_logits(n, scale, n), iters, eps).sum(-2)
    assert (columns <= 1 / (1 + eps / n + eps ** 2) * SLACK).all()


@pytest.mark.parametrize("n", [1, 2, 4, 16])
@pytest.mark.parametrize("h", [0.0, 0.1, 0.4])
@pytest.mark.parametrize("iters", [2, 3, 20])
def test_bounded_logit_column_defect(n, h, iters):
    eps = 1 / (4 * math.exp(8 * h))  # the largest eps the hypothesis allows
    logits = (2 * torch.rand(20, n, n, generator=torch.Generator().manual_seed(n), dtype=DT) - 1) * h
    defect = (sinkhorn(logits, iters, eps).sum(-2) - 1).abs()
    assert (defect <= 4 * math.exp(8 * h) * eps * SLACK).all()
    assert (defect > 0).all()


def test_one_iteration_can_exceed_the_bound():
    # n = 1 is excluded: with one stream the proposed and actual bounds coincide in the sharp-logit limit.
    for n in (2, 4, 16):
        for eps in (1e-3, 0.1, 1.0):
            # If every row concentrates on column zero, its column sum tends to
            # n(1+eps)/(n(1+eps)+eps), strictly above n/(n+eps) by cross multiplication.
            logits = torch.zeros(8, n, n, dtype=DT)
            logits[:, :, 0] = 1000.0
            columns = sinkhorn(logits, 1, eps).sum(-2)
            assert columns.max().item() > n / (n + eps) > 1 / (1 + eps / n + eps ** 2)


@pytest.mark.parametrize("n", [2, 4, 16])
@pytest.mark.parametrize("eps", [1e-3, 0.1, 0.25])
@pytest.mark.parametrize("iters", [2, 3, 20])
def test_zero_logit_witness(n, eps, iters):
    # HyperDepth.sinkhorn_zero_logit_witness: equal entries, zero-sum vectors annihilated, defect >= eps/(n+eps)
    mixing = sinkhorn(torch.zeros(n, n, dtype=DT), iters, eps)
    assert torch.allclose(mixing, mixing[0, 0].expand(n, n), rtol=0, atol=1e-15)
    v = torch.randn(n, generator=torch.Generator().manual_seed(n), dtype=DT)
    assert (mixing.T @ (v - v.mean())).abs().max() < 1e-14
    assert ((1 - mixing.sum(-2)) >= eps / (n + eps) / SLACK).all()


# ----- (c) the executed Sinkhorn stack contracts in the sup norm -----------------------------------------------------

@pytest.mark.parametrize("n,d,L,iters,eps,scale", [(2, 3, 40, 2, 0.1, 1.0), (4, 5, 60, 3, 0.01, 10.0),
                                                   (16, 2, 30, 20, 1.0, 100.0)])
def test_executed_sinkhorn_stack_sup_norm_upper_bound(n, d, L, iters, eps, scale):
    g = torch.Generator().manual_seed(n * L)
    sigma = 0.3
    q = 1 / (1 + eps / n + eps ** 2)
    x = [torch.randn(n, d, generator=g, dtype=DT)]
    writes = []
    for _ in range(L):
        mixing = sinkhorn(torch.randn(n, n, generator=g, dtype=DT) * scale, iters, eps)
        c, b = torch.randn(n, generator=g, dtype=DT), torch.randn(d, generator=g, dtype=DT)
        writes.append((sigma * torch.outer(c, b)).abs().max().item())
        x.append(hyper_update(x[-1], mixing, c, b, sigma))
    for l in range(L + 1):
        bound = q ** l * x[0].abs().max().item() + sum(q ** (l - 1 - j) * writes[j] for j in range(l))
        geometric = q ** l * x[0].abs().max().item() + max(writes) / (1 - q)
        assert x[l].abs().max().item() <= min(bound, geometric) * SLACK
        assert bound <= geometric * SLACK


# ----- (d) disagreement and feedback on the executed Sinkhorn stack -------------------------------------------------

def _frob(x):
    return x.norm()


def _dev(x):
    return x - x.mean(0, keepdim=True)


def _rho(m):
    """Largest singular value of M^T on the zero-sum vectors."""
    n = m.shape[0]
    return torch.linalg.matrix_norm(m.T @ (torch.eye(n, dtype=DT) - torch.ones(n, n, dtype=DT) / n), ord=2).item()


@pytest.mark.parametrize("n,d,L,iters,h", [(2, 3, 12, 2, 0.1), (4, 5, 30, 3, 0.3), (6, 2, 60, 20, 0.2)])
def test_disagreement_and_feedback_on_the_executed_stack(n, d, L, iters, h):
    g = torch.Generator().manual_seed(n * L)
    eps = 1 / (4 * math.exp(8 * h))
    delta = 4 * math.exp(8 * h) * eps
    sigma = 0.7
    mixings = [sinkhorn((2 * torch.rand(n, n, generator=g, dtype=DT) - 1) * h, iters, eps) for _ in range(L)]
    writes = [torch.randn(n, generator=g, dtype=DT) for _ in range(L)]
    branches = [torch.randn(d, generator=g, dtype=DT) for _ in range(L)]
    derivs = [torch.randn(n, n, generator=g, dtype=DT) for _ in range(L)]
    derivs = [m - m.mean(0, keepdim=True) for m in derivs]          # zero column sums
    rho = max(_rho(m) for m in mixings)
    assert 0 < rho < 1
    coupling = 1 - rho
    w0 = max(abs(sigma) * (c - c.mean()).norm().item() * b.norm().item() for c, b in zip(writes, branches))
    dm_alpha = max(torch.linalg.matrix_norm(m, ord=2).item() for m in derivs)
    x = [torch.randn(n, d, generator=g, dtype=DT)]
    for m, c, b in zip(mixings, writes, branches):
        x.append(hyper_update(x[-1], m, c, b, sigma))
    radius = max(s.abs().max().item() for s in x)
    forcing = w0 + math.sqrt(n * d) * delta * radius
    y = [_frob(_dev(s)).item() for s in x]
    for l in range(L + 1):
        assert y[l] <= (rho ** l * y[0] + forcing / coupling) * SLACK  # disagreement per block
    assert sum(y[:L]) <= (y[0] + L * forcing) / coupling * SLACK  # summed over depth
    feedback = sum(_frob(dm.T @ s).item() for dm, s in zip(derivs, x))
    assert feedback <= dm_alpha / coupling * (y[0] + L * forcing) * SLACK  # summed feedback given hop
    assert feedback > 0

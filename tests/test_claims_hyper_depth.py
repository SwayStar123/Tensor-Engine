"""Area HyperDepth: claim names, Lean templates and the tightened Sinkhorn leakage and stack bounds."""
from __future__ import annotations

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

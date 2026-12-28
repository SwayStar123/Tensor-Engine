"""Area HyperDepth (tensor_engine/claims/hyper_depth.py): claim names and Lean templates. The bounds are Lean-proved and
the executed `torch_ops.sinkhorn` / `hyper_update` are checked against their Lean ops (`test_lean_differential_*`)."""
from __future__ import annotations

from tensor_engine.claims.hyper_depth import (AREA, CLAIMS, SINKHORN_LEAKAGE, SINKHORN_STACK_CONSENSUS,
                                              SINKHORN_STACK_SUP)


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

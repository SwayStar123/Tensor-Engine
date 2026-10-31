"""Area DepthRay (tensor_engine/claims/depth_ray.py): the engine's rules the joint width-depth limit proofs rest on."""
from __future__ import annotations

from fractions import Fraction

import pytest

from tensor_engine import SGD, Mono, claims, derive_for, parameterize
from tensor_engine.model_zoo.models import prenorm_mlp_stack

from .test_claims_prenorm_limit import _engine_rules

EXPONENTS = claims.DEPTH_RAY_SGD_EXPONENTS
ALPHAS = {"one": (None, Fraction(1)), "half": (Mono.of(depth="-1/2"), Fraction(1, 2))}


def _hidden_lr_and_residual_depth(rules, graph, d, imposed):
    """Depth exponent of the residual factor (derived, or the imposed ``branch_scale``) and the hidden matrices' lr."""
    res = next(op for op in graph.ops if op.kind == "residual")
    factor = d.factors["res"] if imposed is None else res.attrs["factor"]
    for name in ("W_a", "W_b"):
        assert rules[name].lr.get("width") == 0
        assert rules[name].lr.get("depth") == rules["W_a"].lr.get("depth")
    return factor.get("depth"), rules["W_a"].lr.get("depth")


@pytest.mark.parametrize("which", ["one", "half"])
def test_engine_sgd_exponents(which):
    """`depth_ray_sgd_exponents`: the engine's SGD rules on the pre-norm stack (the derived alpha = 1, the imposed
    alpha = 1/2) and on the single-matrix graph give the claim's residual and lr depth exponents (lr width exponent 0)."""
    imposed, alpha = ALPHAS[which]
    graph = prenorm_mlp_stack(imposed)
    d = derive_for(graph, SGD)
    assert d.issues == []
    res, lr = _hidden_lr_and_residual_depth(parameterize(d, SGD), graph, d, imposed)
    assert (res, lr) == (EXPONENTS.value(f"res_{which}"), EXPONENTS.value(f"lr_{which}"))
    assert (res, lr) == (-alpha, 2 * alpha - 1)

    g, d1, rules = _engine_rules(alpha)
    assert d1.issues == []
    assert next(op for op in g.ops if op.kind == "residual").attrs["factor"].get("depth") == EXPONENTS.value(f"res_{which}")
    assert rules["W"].lr.get("width") == 0
    assert rules["W"].lr.get("depth") == EXPONENTS.value(f"lr_{which}")


def test_claim_registered():
    assert claims.CLAIMS["depth_ray_sgd_exponents"] is EXPONENTS
    assert EXPONENTS in claims.depth_ray.CLAIMS
    assert EXPONENTS.terms == ()

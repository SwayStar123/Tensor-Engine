"""Area DepthRay (tensor_engine/claims/depth_ray.py): the engine's rules the joint width-depth limit proofs rest on."""
from __future__ import annotations

from fractions import Fraction

import pytest

from tensor_engine import ADAM, SGD, Mono, claims, derive_for, parameterize
from tensor_engine.model_zoo.models import prenorm_mlp_stack

from .test_claims_prenorm_limit import _engine_rules

EXPONENTS = claims.DEPTH_RAY_SGD_EXPONENTS
ALPHAS = {"one": (None, Fraction(1)), "half": (Mono.of(depth="-1/2"), Fraction(1, 2))}


def _hidden_lr_depth(rules):
    """The hidden matrices' lr depth exponent (both depth-wise equal, width exponent 0)."""
    for name in ("W_a", "W_b"):
        assert rules[name].lr.get("width") == 0
        assert rules[name].lr.get("depth") == rules["W_a"].lr.get("depth")
    return rules["W_a"].lr.get("depth")


@pytest.mark.parametrize("which", ["one", "half"])
def test_engine_sgd_exponents(which):
    """`depth_ray_sgd_exponents`: the engine's SGD hidden-matrix lr depth exponent on the pre-norm stack and on the
    single-matrix graph at the imposed alpha = 1/2 (the lazy regime, no desiderata) and at the derived alpha = 1 (the
    default derivation, also the residual factor's exponent -1) is the claim's 2 alpha - 1."""
    imposed, alpha = ALPHAS[which]
    assert EXPONENTS.value(f"res_{which}") == -alpha                      # the claim's own residual exponent
    graph = prenorm_mlp_stack(imposed)
    d = derive_for(graph, SGD)
    assert d.issues == []
    lr = _hidden_lr_depth(parameterize(d, SGD))
    assert lr == EXPONENTS.value(f"lr_{which}") == 2 * alpha - 1
    if imposed is None:
        assert d.factors["res"].get("depth") == EXPONENTS.value("res_one")

    _, d1, rules = _engine_rules(alpha)                                   # alpha imposed, desiderata=()
    assert d1.issues == []
    assert rules["W"].lr.get("width") == 0
    assert rules["W"].lr.get("depth") == EXPONENTS.value(f"lr_{which}")


def test_single_matrix_graph_derives_alpha_one_under_the_defaults():
    """The default derivation (assumptions and desiderata) of the single-matrix graph is the claims' alpha = 1."""
    g, _, _ = _engine_rules(None)
    d = derive_for(g, SGD)
    assert d.issues == []
    assert d.factors["res"].get("depth") == EXPONENTS.value("res_one")
    rules = parameterize(d, SGD)
    assert rules["W"].lr.get("width") == 0
    assert rules["W"].lr.get("depth") == EXPONENTS.value("lr_one")


def test_ngpt_rows_are_derived_for_the_normalized_stream_under_adam():
    """`ngpt_mlp_transport`'s engine rows: the learned step's init and lr depth exponents are -1 at the derived alpha = 1."""
    graph = prenorm_mlp_stack(stream="normalized")
    d = derive_for(graph, ADAM)
    assert d.issues == []
    step = parameterize(d, ADAM)["step"]
    assert (step.init_std.get("depth"), step.lr.get("depth")) == (-1, -1)


def test_claim_registered():
    assert claims.CLAIMS["depth_ray_sgd_exponents"] is EXPONENTS
    assert EXPONENTS in claims.depth_ray.CLAIMS
    assert EXPONENTS.terms == ()

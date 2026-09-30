"""Geometry: update spectral structure and fixed-radius (hypersphere) optimizers (HyperP / MuonH)."""
from tensor_engine import Adam, Mono, Muon, Sphere, derive, derive_for, evaluate, parameterize
from tensor_engine.rules import ParamScales

from .models import deep_transformer, mlp

MATRICES = ["embed", "W_q", "W_k", "W_v", "W_o", "W_up", "W_down", "unembed"]


def test_muon_rule_is_the_same_under_either_update_structure():
    aligned = parameterize(derive(mlp()), Muon())
    flat = parameterize(derive_for(mlp(), Muon()), Muon())
    for name in ("W_in", "W_h1", "W_out"):
        assert aligned[name].lr == flat[name].lr


def test_muonh_relative_step_is_width_independent_for_every_matrix():
    """HyperP Thm 2: weight and update both normalised => one relative lr for all widths."""
    d = derive_for(deep_transformer(), Sphere(Muon()), init_independent_of=("depth",))
    rules = parameterize(d, Sphere(Muon()))
    assert d.issues == []
    for name in MATRICES:
        assert rules[name].lr.get("width") == 0, name
        assert rules[name].weight_decay is None and rules[name].eps is None


def test_muonh_depth_rule_matches_hyperp():
    """HyperP Thm 3 case 2: normalised updates with branch scale L^-1/2 need lr ~ L^-1/2."""
    d = derive_for(deep_transformer(branch_scale=Mono.of(depth="-1/2")), Sphere(Muon()),
                   init_independent_of=("depth",))
    rules = parameterize(d, Sphere(Muon()))
    for name in ("W_q", "W_up", "W_down"):
        assert rules[name].lr == Mono.of(depth="-1/2")
    assert rules["embed"].lr == Mono()   # outside the residual stack: no depth factor


def test_sphere_with_rank_one_updates_needs_a_width_factor():
    """Adam-direction updates are rank-one-like, so on a sphere hidden matrices need n^-1/2."""
    rules = parameterize(derive_for(deep_transformer(), Sphere(Adam()), init_independent_of=("depth",)), Sphere(Adam()))
    assert rules["W_up"].lr == Mono.of(width="-1/2")
    assert rules["unembed"].lr == Mono()


def test_audit_hyperp_head_init_makes_logits_grow_with_width():
    """ArchScale inits the LM head with std 0.02 independent of width and no output multiplier
    (MuonH run): initial logits then grow as sqrt(width)."""
    g = deep_transformer()
    d = derive_for(g, Sphere(Muon()), init_independent_of=("depth",))
    scales = {name: ParamScales(r.sigma, r.mu) for name, r in d.params.items()}
    scales["unembed"] = ParamScales(Mono(), Mono())    # width-independent init, constant relative step
    audit = evaluate(g, scales, d.assumptions, d.factors)
    assert any("unembed is O(1) at init" in issue and "n^(1/2)" in issue for issue in audit.issues)

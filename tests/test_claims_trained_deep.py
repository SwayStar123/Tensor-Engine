"""Area TrainedDeep (tensor_engine/claims/trained_deep.py): rule-level soundness of the engine's exponents for a TRAINED
pre-norm residual relu-MLP stack with depth as a growing axis (no gradient independence).

Numerical validation (float64, CPU, one thread) of what the Lean theorems state, on the real stack trained by the shipped
Adam (`EngineOptimizer`) with the engine's derived parameterization (`derive_for` / `parameterize` of
`tensor_engine/model_zoo/models.py:prenorm_mlp_stack`), alpha = 1 (derived) and alpha = 1/2 (imposed, init independent of depth):
  * the claims' scales are the engine's rules, and the alpha statement (`rules.depth_coherence`): the coherent prop
    reading gives the same rules at alpha = 1 and none at alpha = 1/2;
  * the alpha = 1/2 hypothesis HDEPTH (aggregate cross terms of different blocks' PROP changes, through their init
    maps, small next to their diagonal): near 0 for independently initialised blocks, of order L - 1 for tied blocks.
"""
from __future__ import annotations

import numpy as np
import pytest

from tensor_engine import DerivationError, Mono
from .patching import patch_depth_coherence
from .prenorm_scaffolding import PrenormStack, adam_rules, derive_adam, mean_square


pytestmark = pytest.mark.usefixtures("one_thread")


def test_claims_registered():
    from tensor_engine.claims import trained_deep
    claims = trained_deep.CLAIMS
    assert claims, "the area registers its claims"
    assert len({c.name for c in claims}) == len(claims)
    for c in claims:
        assert c.lean_identity.strip() and len(c.statement) > 200, c.name
    names = {c.name for c in claims}
    assert {"prenorm_prop_alpha", "prenorm_adam_trained_alpha_one", "prenorm_adam_trained_alpha_half",
            "prenorm_stream_uniform_alpha_one", "prenorm_stream_uniform_alpha_half",
            "prenorm_trained_nonvacuous", "prenorm_trained_nonvacuous_history"} <= names, names


def test_claim_scales_are_the_derived_rules():
    """The scales the Lean theorems are stated with (`Rules/PreNormStack.lean`): init W_e 1, W_a / W_b width^-1/2,
    W_out width^-1; Adam lr W_e 1, blocks width^-1 (times depth^-1/2 at alpha = 1/2), W_out width^-1; branch multiplier
    depth^-1 derived at alpha = 1."""
    for alpha, block_lr_depth in (("1", 0), ("1/2", -0.5)):
        rules, d = adam_rules(alpha)
        val = lambda m, n, L: m.value({"width": float(n), "depth": float(L)})       # noqa: E731
        for name, init_w, lr_w, lr_d in (("W_e", 0, 0, 0), ("W_a", -0.5, -1, block_lr_depth),
                                         ("W_b", -0.5, -1, block_lr_depth), ("W_out", -1, -1, 0)):
            r = rules[name]
            assert np.isclose(val(r.init_std, 64, 16), 64.0 ** init_w), name
            assert np.isclose(val(r.lr, 64, 16), 64.0 ** lr_w * 16.0 ** lr_d), (alpha, name)
        if alpha == "1":
            assert d.factors["res"] == Mono.of(depth=-1)


def test_prop_alignment_alpha_statement(monkeypatch):
    """Python side of `prenorm_prop_alpha`: the coherent prop reading leaves the alpha = 1 rules unchanged and admits no
    stable parameterization at alpha = 1/2 (the Lean model rejects the tied forward bound there)."""
    r2 = {k: (v.lr, v.eps, v.init_std) for k, v in adam_rules("1")[0].items()}
    patch_depth_coherence(monkeypatch, prop="aligned")
    r1 = {k: (v.lr, v.eps, v.init_std) for k, v in derive_adam("1")[0].items()}
    assert r1 == r2
    with pytest.raises(DerivationError):
        derive_adam("1/2")


def _cross(n, L, alpha, seeds=2, steps=3, tied=False):
    """The relative cross terms of the blocks' prop changes, per seed."""
    cross = []
    for seed in range(seeds):
        net = PrenormStack(n, L, alpha, seed, tied=tied)
        P = [db[2] for db in net.decomposition(net.train(steps))["db"]]
        diag = sum(mean_square(p) for p in P)
        cross.append((mean_square(sum(P)) - diag) / diag)
    return cross


def test_propagated_change_cross_terms():
    """The alpha = 1/2 hypothesis of `prenorm_adam_trained_alpha_half`: the aggregate cross terms of the blocks'
    prop changes over their diagonal, (ms(Σ P_l) - Σ ms P_l) / Σ ms P_l, is small for independently initialised
    blocks and of order L - 1 (the coherent reading) for tied blocks."""
    L = 8
    for alpha in ("1", "1/2"):
        indep = np.mean(_cross(64, L, alpha))
        tied = np.mean(_cross(64, L, alpha, tied=True))
        assert abs(indep) < 0.25 * (L - 1), (alpha, indep)
        assert tied > 0.5 * (L - 1), (alpha, tied)
        assert tied > 4 * abs(indep), (alpha, indep, tied)

"""Area TrainedDeep (tensor_engine/claims/trained_deep.py): rule-level soundness of the engine's exponents for a TRAINED
pre-norm residual relu-MLP stack with depth as a growing axis (no gradient independence).

Numerical validation (float64, CPU, one thread) of what the Lean theorems state, on the real stack trained by the shipped
Adam (`EngineOptimizer`) with the engine's derived parameterization (`derive_for` / `parameterize` of
`tensor_engine/model_zoo/models.py:prenorm_mlp_stack`), alpha = 1 (derived) and alpha = 1/2 (imposed, init independent of depth):
  * the claims' scales are the engine's rules, and the alpha statement (`rules.depth_coherence`): the coherent prop
    reading gives the same rules at alpha = 1 and none at alpha = 1/2;
  * the model's channel decomposition of the trained network (exactly the Lean definitions `PNNet.state`, `db`, ...:
    base point = init, the last step and the grown part of every block) has the engine's exponents: the stream's change
    and every block change stay O(1) as width and depth grow (the blocks' own changes L^-1/2 per step at alpha = 1/2);
  * the alpha = 1/2 hypothesis HDEPTH (aggregate cross terms of different blocks' PROP changes, through their init
    maps, small next to their diagonal): near 0 for independently initialised blocks, of order L - 1 for tied blocks.
"""
from __future__ import annotations

import numpy as np
import pytest

from tensor_engine import ADAM, Assumptions, Coherence, DerivationError, Mono, derive_for, parameterize
from tensor_engine.model_zoo.models import prenorm_mlp_stack
from tensor_engine.solve import MAX_STREAM_ITERATIONS
from .lean_runner import requires_lean
from .patching import patch_depth_coherence
from .prenorm_scaffolding import PrenormStack, adam_rules, derive_adam, loglog_slope, mean_square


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


INDEPENDENT_END = Assumptions(depth_coherence=Coherence.INDEPENDENT)


def test_independent_end_scales_are_the_derived_rules():
    """The scales `prenorm_independent_end_coherent_own` is stated with (`Rules/PreNormInd.lean`, `cohNet_base0`) are
    the engine's at `Coherence.INDEPENDENT` under Adam: branch multiplier depth^-1/2 derived, the blocks' lr width^-1
    with no depth factor, and the final stream's change depth^0, the exponent the claim's witness exceeds."""
    from .rulecheck_differential_shared import final_values
    d = derive_for(prenorm_mlp_stack(None), ADAM, INDEPENDENT_END)
    assert d.unresolved == [] and d.factors["res"] == Mono.of(depth="-1/2")
    rules = parameterize(d, ADAM)
    assert [rules[name].lr for name in ("W_a", "W_b")] == [Mono.of(width=-1)] * 2
    assert final_values(prenorm_mlp_stack(None), ADAM, INDEPENDENT_END)["res"] == [Mono(), None, None, Mono(), Mono()]


@requires_lean
def test_independent_end_evaluation_is_the_lean_models():
    """`PreNorm.opsInd` evaluates (`rulecheck`'s `sweep_builtin`) to the evaluation `derive_for` ends with at the
    independent end, tensor by tensor."""
    from .lean_runner import build_exe, run_exe
    from .rulecheck_differential_shared import _parse_opt, final_values
    (answer,) = run_exe(build_exe("rulecheck"),
                        [f"sweep_builtin name=prenorm_stack_ind_adam strict=0 cap={MAX_STREAM_ITERATIONS}"])
    assert answer.startswith("ok "), answer
    fields = dict(tok.split("=", 1) for tok in answer[3:].split(" "))
    lean = [[_parse_opt(v) for v in t.split("~")] for t in fields["vals"].split(";")]
    assert lean == list(final_values(prenorm_mlp_stack(None), ADAM, INDEPENDENT_END).values())


def test_independent_end_witness_stream_grows_with_depth():
    """The witness `cohNet` of `prenorm_independent_end_coherent_own` (width = depth = L, first matrices L^-1/2 Z, every
    block reading the normed all-ones stream, own change -(mean relu) 1, branch multiplier L^-1/2): every block's
    amplitude is above the event's 1/64 and ms(s_L) = (sum_l amp_l)^2 / L grows like L."""
    rng = np.random.default_rng(0)
    depths = (32, 64, 128, 256)
    change = []
    for L in depths:
        u0 = np.full(L, 2 ** -0.5)
        amp = np.array([np.maximum(L ** -0.5 * rng.standard_normal((L, L)) @ u0, 0).mean() for _ in range(L)])
        assert amp.min() > 1 / 64, (L, amp.min())
        change.append(amp.sum() ** 2 / L)
    assert abs(loglog_slope(depths, change) - 1) < 0.1, change


def _measure(n, L, alpha, seeds=2, steps=3, tied=False):
    rows = []
    for seed in range(seeds):
        net = PrenormStack(n, L, alpha, seed, tied=tied)
        dec = net.decomposition(net.train(steps))
        P = [db[2] for db in dec["db"]]
        diag = sum(mean_square(p) for p in P)
        rows.append({"sL": mean_square(dec["sL"]), "s_avg": np.mean([mean_square(s) for s in dec["s"]]),
                     "xL": mean_square(dec["xL"]), "s_max": max(mean_square(s) for s in dec["s"]),
                     "x_max": max(mean_square(x) for x in dec["x"]),
                     "db0": np.mean([mean_square(db[0]) for db in dec["db"]]),
                     "db1": np.mean([mean_square(db[1]) for db in dec["db"]]),
                     "db2": np.mean([mean_square(p) for p in P]),
                     "cross": (mean_square(sum(P)) - diag) / diag})
    return {k: float(np.mean([r[k] for r in rows])) for k in rows[0]}


@pytest.mark.parametrize("alpha", ["1", "1/2"])
def test_trained_stack_has_the_engine_exponents(alpha):
    """The engine's exponents (`PreNorm.vals` / `valsHalf`) for the trained stack: the stream's change (average over the
    blocks and final), the base-point stream and the blocks' prop changes are O(1) in width and in depth; the blocks' own
    (shared, local) changes are O(1) at alpha = 1 and O(L^-1) in mean square at alpha = 1/2."""
    widths, depths = (32, 64, 128), (2, 4, 8, 16)
    by_w = [_measure(n, 4, alpha) for n in widths]
    by_d = [_measure(64, L, alpha) for L in depths]
    for key in ("sL", "s_avg", "xL", "db2", "s_max", "x_max"):
        assert abs(loglog_slope(widths, [r[key] for r in by_w])) < 0.5, (key, by_w)
        assert abs(loglog_slope(depths, [r[key] for r in by_d])) < 0.5, (key, by_d)
    own_depth = -1.0 if alpha == "1/2" else 0.0
    for key in ("db0", "db1"):
        assert abs(loglog_slope(widths, [r[key] for r in by_w])) < 0.5, (key, by_w)
        assert abs(loglog_slope(depths, [r[key] for r in by_d]) - own_depth) < 0.4, (key, by_d)


def test_propagated_change_cross_terms():
    """The alpha = 1/2 hypothesis of `prenorm_adam_trained_alpha_half`: the aggregate cross terms of the blocks'
    prop changes over their diagonal, (ms(Σ P_l) - Σ ms P_l) / Σ ms P_l, is small for independently initialised
    blocks and of order L - 1 (the coherent reading) for tied blocks."""
    L = 8
    for alpha in ("1", "1/2"):
        indep = _measure(64, L, alpha)["cross"]
        tied = _measure(64, L, alpha, tied=True)["cross"]
        assert abs(indep) < 0.25 * (L - 1), (alpha, indep)
        assert tied > 0.5 * (L - 1), (alpha, tied)
        assert tied > 4 * abs(indep), (alpha, indep, tied)

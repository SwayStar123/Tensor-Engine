"""Moving-centre obstructions for the executed VarDim refocusing chains (P479 §2)."""
from __future__ import annotations

from .core import Bounds, Claim, claim_exports

AREA = "DyckConverse"
LEAN_IMPORTS: tuple[str, ...] = ("TensorEngine.Proofs.DyckConverse.Walk",)
LEAN_OPENS: tuple[str, ...] = (
    "TensorEngine.BorelFeedback.VarDim", "TensorEngine.Programs", "TensorEngine.VardimReal",
    "TensorEngine.VardimReal.Forward", "MeasureTheory", "ProbabilityTheory", "Filter", "Topology",
)
EXTRA_THEOREMS: tuple[str, ...] = ()

_TREE = """
∀ {C : Type} [Fintype C] [DecidableEq C] [Nonempty C] {M : ℕ} (U : Usage C M) {k r : ℕ}
    (T : Refocusing U k r)"""
_CUT = """
    (_ : ∀ j ∈ T.derive.chain.tail, U.skeleton.mat j ≠ U.skeleton.mat r)
    (u : ℕ), u ∈ T.derive.chain →"""
_POWER = """
    ∀ (δ : ℝ) (p : ℕ), 1 ≤ 2 * δ * p →"""

VARDIM_STEIN_INNER_VARIANCE = Claim(
    name="vardim_stein_inner_variance",
    bounds=Bounds.LOWER,
    used_by="No rule reads it: a finite-width fluctuation floor for refocusing chains",
    statement="P479 Lemma 2c: Var(chain mean) ≥ 2M²/n at any proper cut if the root matrix is unused inside.",
    terms=(),
    lean_identity=_TREE + _CUT + """
    ∀ n : PosProfile C, 2 * (T.monomial U n)^2 / n.1 (U.skeleton.outputClass u) ≤
      Var[chainMean U T.chain k n; matsLaw M (Width n)]
""",
)

VARDIM_STEIN_DOWNSTREAM_CONVERSE = Claim(
    name="vardim_stein_downstream_converse",
    used_by="No rule reads it: a downstream obstruction to VarDim tracking",
    statement="P479 Theorem 2b: M ≥ n^δ infinitely often defeats tracking of power p (2δp ≥ 1) on any downstream path.",
    terms=(),
    lean_identity=_TREE + """
    (t : List ℕ) (a : ℕ), (k :: (t ++ [a])).IsChain (fun i j => i ∈ U.reads j) →""" + _POWER + """
    ChainAdmissible U ((T.chain ++ t) ++ [a]) a ∧
    ∀ n : ℕ → PosProfile C, (∃ᶠ j in atTop,
      ((n j).1 (U.skeleton.outputClass a) : ℝ)^δ ≤ T.monomial U (n j)) → ∀ L : ℕ → ℝ,
      ¬ Tendsto (fun j => matsLaw M (Width (n j))
        {W | 1/2 ≤ |chainPower U ((T.chain ++ t) ++ [a]) a p (n j) W - L j|}) atTop (𝓝 0)
""",
)

VARDIM_STEIN_MOVING_CENTRE_CONVERSE = Claim(
    name="vardim_stein_moving_centre_converse",
    used_by="No rule reads it: a closing-class obstruction to VarDim tracking",
    statement="P479 Theorem 2: M ≥ n^δ infinitely often at closure defeats tracking of power p+1 (2δp ≥ 1).",
    terms=(),
    lean_identity=_TREE + "," + _POWER + """
    ChainAdmissible U T.chain k ∧
    ∀ n : ℕ → PosProfile C, (∃ᶠ j in atTop,
      ((n j).1 (U.skeleton.outputClass k) : ℝ)^δ ≤ T.monomial U (n j)) → ∀ L : ℕ → ℝ,
      ¬ Tendsto (fun j => matsLaw M (Width (n j))
        {W | 1/2 ≤ |chainPower U T.chain k (p+1) (n j) W - L j|}) atTop (𝓝 0)
""",
)

VARDIM_STEIN_INNER_CONVERSE = Claim(
    name="vardim_stein_inner_converse",
    used_by="No rule reads it: an inner-class obstruction to VarDim tracking",
    statement="P479 Theorem 2c: M ≥ n^δ infinitely often at a cut defeats power p (2δp ≥ 1) if root unused inside.",
    terms=(),
    lean_identity=_TREE + _CUT + _POWER + """
    ChainAdmissible U T.chain k ∧
    ∀ n : ℕ → PosProfile C, (∃ᶠ j in atTop,
      ((n j).1 (U.skeleton.outputClass u) : ℝ)^δ ≤ T.monomial U (n j)) → ∀ L : ℕ → ℝ,
      ¬ Tendsto (fun j => matsLaw M (Width (n j))
        {W | 1/2 ≤ |chainPower U T.chain k p (n j) W - L j|}) atTop (𝓝 0)
""",
)

CLAIMS = (
    VARDIM_STEIN_INNER_VARIANCE,
    VARDIM_STEIN_DOWNSTREAM_CONVERSE,
    VARDIM_STEIN_MOVING_CENTRE_CONVERSE,
    VARDIM_STEIN_INNER_CONVERSE,
)

__all__ = claim_exports(globals())

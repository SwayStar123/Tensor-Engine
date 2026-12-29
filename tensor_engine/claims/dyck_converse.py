"""Moving-centre obstructions for the executed VarDim refocusing chains."""
from __future__ import annotations

from .core import Bounds, Claim, claim_exports

AREA = "DyckConverse"
LEAN_IMPORTS: tuple[str, ...] = ("TensorEngine.Proofs.BorelFeedback.VarDim.Refocusing",)
LEAN_OPENS: tuple[str, ...] = (
    "TensorEngine.BorelFeedback.VarDim", "TensorEngine.Programs", "TensorEngine.VardimReal",
    "TensorEngine.VardimReal.Forward", "MeasureTheory", "ProbabilityTheory", "Filter", "Topology",
)
EXTRA_THEOREMS = ("vardim_stein_inner_witness",)

_TREE = """
∀ {C : Type} [Fintype C] [DecidableEq C] [Nonempty C] {M : ℕ} (U : Usage C M 0) {k r : ℕ}
    (T : Refocusing U k r)"""
_CUT = """
    (_ : ∀ j ∈ T.derive.chain.tail, U.skeleton.mat j ≠ U.skeleton.mat r)
    (u : ℕ), u ∈ T.derive.chain →"""


def _failure(chain: str, end: str, cut: str, power: str, floor: str, guard: str = "0 < p → ") -> str:
    """The same admissibility, hypothesis-free deviation and schedule obstruction at each class."""
    return f"""
    ChainAdmissible U {chain} {end} ∧
    (∀ p : ℕ, {guard}∀ (n : PosProfile C) (L : ℝ),
      ENNReal.ofReal ((3/4)^2 / 9^({chain}.length * {power})) ≤
        matsLaw M (Width n) {{W | √({floor}) / 2 ≤ |chainPower U {chain} {end} {power} n W - L|}}) ∧
    ∀ (δ : ℝ) (p : ℕ), 1 ≤ 2 * δ * p →
    (∀ n : PosProfile C, (n.1 (U.skeleton.outputClass {cut}) : ℝ)^δ ≤ T.monomial U n → ∀ L : ℝ,
      ENNReal.ofReal ((3/4)^2 / 9^({chain}.length * {power})) ≤
        matsLaw M (Width n) {{W | 1/2 ≤ |chainPower U {chain} {end} {power} n W - L|}}) ∧
    ∀ n : ℕ → PosProfile C, (∃ᶠ j in atTop,
      ((n j).1 (U.skeleton.outputClass {cut}) : ℝ)^δ ≤ T.monomial U (n j)) → ∀ L : ℕ → ℝ,
      ¬ Tendsto (fun j => matsLaw M (Width (n j))
        {{W | 1/2 ≤ |chainPower U {chain} {end} {power} (n j) W - L j|}}) atTop (𝓝 0)
"""


VARDIM_STEIN_INNER_VARIANCE = Claim(
    name="vardim_stein_inner_variance",
    bounds=Bounds.LOWER,
    used_by="No rule reads it: a finite-width fluctuation floor for refocusing chains",
    statement=("For a refocusing tree with monomial M: Var(chain mean) ≥ 2M²/n for cut output width n if the root "
               "matrix is unused inside."),
    terms=(),
    lean_identity=_TREE + _CUT + """
    ∀ n : PosProfile C, 2 * (T.monomial U n)^2 / n.1 (U.skeleton.outputClass u) ≤
      Var[chainMean U T.chain k n; matsLaw M (Width n)]
""",
)

VARDIM_STEIN_DOWNSTREAM_CONVERSE = Claim(
    name="vardim_stein_downstream_converse",
    bounds=Bounds.LOWER,
    used_by="No rule reads it: a downstream obstruction to VarDim tracking",
    statement=("Tree monomial M ≥ n^δ: admissible downstream power p (2δp ≥ 1), for every deterministic centre L, "
               "fails to track L at tolerance ½."),
    terms=(),
    lean_identity=_TREE + """
    (t : List ℕ) (a : ℕ), (k :: (t ++ [a])).IsChain (fun i j => i ∈ U.reads j) →""" + _failure(
        "((T.chain ++ t) ++ [a])", "a", "a", "p",
        "((T.monomial U n)^2)^p / n.1 (U.skeleton.outputClass a)"),
)

VARDIM_STEIN_MOVING_CENTRE_CONVERSE = Claim(
    name="vardim_stein_moving_centre_converse",
    bounds=Bounds.LOWER,
    used_by="No rule reads it: a closing-class obstruction to VarDim tracking",
    statement=("Tree monomial M ≥ n^δ: admissible closing power p+1 (2δp ≥ 1), for every deterministic centre L, "
               "fails to track L at tolerance ½."),
    terms=(),
    lean_identity=_TREE + "," + _failure(
        "T.chain", "k", "k", "(p+1)", "((T.monomial U n)^2)^p / n.1 (U.skeleton.outputClass k)", ""),
)

VARDIM_STEIN_INNER_CONVERSE = Claim(
    name="vardim_stein_inner_converse",
    bounds=Bounds.LOWER,
    used_by="No rule reads it: an inner-cut obstruction to VarDim tracking",
    statement=("Tree monomial M ≥ n^δ, root unused inside: admissible power p (2δp ≥ 1), for every deterministic "
               "centre L, fails to track L at tolerance ½."),
    terms=(),
    lean_identity=_TREE + _CUT + _failure(
        "T.chain", "k", "u", "p", "2 * ((T.monomial U n)^p)^2 / n.1 (U.skeleton.outputClass u)"),
)

CLAIMS = (
    VARDIM_STEIN_INNER_VARIANCE,
    VARDIM_STEIN_DOWNSTREAM_CONVERSE,
    VARDIM_STEIN_MOVING_CENTRE_CONVERSE,
    VARDIM_STEIN_INNER_CONVERSE,
)

__all__ = claim_exports(globals())

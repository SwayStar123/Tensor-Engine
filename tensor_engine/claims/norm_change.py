"""The change of a normalised vector (P448 T3 R5): Lemma N in any real normed space, and the executed RMSNorm's change
bounded through a lower bound on either input.

Lean: statements generated into `formal/TensorEngine/Generated/NormChange.lean`; proofs in
`formal/TensorEngine/Proofs/NormChange.lean`."""
from __future__ import annotations

from .core import Bounds, Claim, claim_exports

AREA = "NormChange"
LEAN_IMPORTS: tuple[str, ...] = ("Mathlib.Analysis.Normed.Module.Basic", "TensorEngine.OpsReal")
EXTRA_THEOREMS: tuple[str, ...] = ()

NORMALIZE_SUB_LE = Claim(
    name="normalize_sub_le",
    bounds=Bounds.UPPER,
    used_by="Norm.rule_set (the norm's change rule, through rms_norm_change_either_input)",
    statement=("Lemma N: in any real normed space, ||a/||a|| - b/||b|||| <= 2 ||a - b|| / max(||a||, ||b||). No "
               "nonzero hypothesis is needed (with 0^-1 = 0 and x / 0 = 0 both sides vanish at a = b = 0, and one "
               "zero vector gives 1 <= 2)."),
    terms=(),
    lean_identity="""
∀ {E : Type} [NormedAddCommGroup E] [NormedSpace ℝ E] (a b : E),
  ‖‖a‖⁻¹ • a - ‖b‖⁻¹ • b‖ ≤ 2 * ‖a - b‖ / max ‖a‖ ‖b‖
""",
)

RMS_NORM_CHANGE_EITHER_INPUT = Claim(
    name="rms_norm_change_either_input",
    bounds=Bounds.UPPER,
    used_by=("Norm.rule_set (its delta: the relative change dx - x saturated at the output, T3 R5 "
             "u_dN <= min(0, u_dx - max(l_x, l_x', e/2))) and the RuleCheck norm change link (NormLip.lean)"),
    statement=("On the executed RMSNorm (`Ops.rmsnorm eps`, eps >= 0) the change between any two inputs x, x' "
               "satisfies ms(N(x) - N(x')) <= min(4, 4 ms(x - x') / max(ms(x) + eps, ms(x') + eps)), with no "
               "positivity hypothesis: rms dN <= min(2, 2 rms dx / max(rho, rho')) through the lift (x, sqrt(n eps)) "
               "and Lemma N. New against RuleCheck's `rmsnorm_change_le`: the divisor is the larger of the two "
               "inputs' scales, so a lower bound on either the old or the new input suffices, and the saturated "
               "bound 4 holds unconditionally."),
    terms=(),
    lean_identity="""
∀ (n : ℕ) (eps : ℝ) (x x' : Fin n → ℝ), 0 ≤ eps →
  Ops.meanSquare n (fun i => Ops.rmsnorm eps x i - Ops.rmsnorm eps x' i) ≤
    min 4 (4 * Ops.meanSquare n (fun i => x i - x' i) /
      max (Ops.meanSquare n x + eps) (Ops.meanSquare n x' + eps))
""",
)

CLAIMS = (NORMALIZE_SUB_LE, RMS_NORM_CHANGE_EITHER_INPUT)

__all__ = claim_exports(globals())

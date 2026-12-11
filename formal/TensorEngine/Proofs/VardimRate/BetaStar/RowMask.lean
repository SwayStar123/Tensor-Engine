-- owner: S-G9
import TensorEngine.Proofs.VardimRate.BetaStar.Empirical

open MeasureTheory

noncomputable section

namespace TensorEngine.VardimReal.BetaStar.Program

variable {C : Type} [DecidableEq C] (P : Program C)

theorem mask_measurable (c : C) : Measurable (P.mask c) := by
  apply Measurable.of_eval
  intro i
  by_cases hi : P.spec.outputClass i = c
  · simpa only [mask,if_pos hi] using measurable_pi_apply i
  · simp [mask,hi]

/-- Masking an abstract Gaussian row only removes coordinates. -/
theorem norm_mask_le (c : C) (z : Fin P.T → ℝ) : ‖P.mask c z‖ ≤ ‖z‖ := by
  apply (pi_norm_le_iff_of_nonneg (norm_nonneg z)).2
  intro i
  by_cases h : P.spec.outputClass i = c
  · simpa only [mask, ite_eq_left h] using norm_le_pi_norm z i
  · simp [mask,h]

end TensorEngine.VardimReal.BetaStar.Program

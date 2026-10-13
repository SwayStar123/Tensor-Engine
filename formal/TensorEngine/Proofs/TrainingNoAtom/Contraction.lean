/- Nonsingularity of perturbations of the identity by contractions (area TrainingNoAtom).

   If e is L-Lipschitz with L < 1 (sup norm on ℝ^k), then F = id + e is antilipschitz (‖x − y‖ ≤ ‖F x − F y‖/(1 − L)),
   so preimages of Lebesgue-null sets are null (antilipschitz maps do not decrease Hausdorff measure, and Hausdorff
   measure of dimension k is Lebesgue measure on ℝ^k). Together with `NS.comp_family`-style unions this handles the
   Adam steps, whose pieces are no longer linear. -/
import Mathlib.Probability.Moments.Basic
import Mathlib.MeasureTheory.Measure.Hausdorff
import TensorEngine.Proofs.TrainingNoAtom.Measure

open MeasureTheory ProbabilityTheory Finset
open scoped NNReal

noncomputable section

namespace TensorEngine.Programs.TrainNoAtom

/-- Antilipschitz maps pull back Lebesgue-null sets of ℝ^k to null sets. -/
lemma volume_preimage_null_of_antilipschitz {k : ℕ} {F : (Fin k → ℝ) → (Fin k → ℝ)} {K : ℝ≥0}
    (hF : AntilipschitzWith K F) {N : Set (Fin k → ℝ)} (hN : volume N = 0) : volume (F ⁻¹' N) = 0 := by
  have h := hF.hausdorffMeasure_preimage_le (d := (k : ℝ)) (Nat.cast_nonneg k) N
  have hH : (μH[(k : ℝ)] : Measure (Fin k → ℝ)) = volume := by
    simpa using (hausdorffMeasure_pi_real (ι := Fin k))
  rw [hH, hN, mul_zero] at h
  exact nonpos_iff_eq_zero.1 h

/-- **A perturbation of the identity by a contraction is nonsingular for N(0, I_k).** -/
theorem NS_of_contraction {k : ℕ} {e : (Fin k → ℝ) → (Fin k → ℝ)} {L : ℝ} (hL : L < 1)
    (he : ∀ x y, ‖e x - e y‖ ≤ L * ‖x - y‖) : NS (fun x => x + e x) := by
  intro N hN
  set L' : ℝ := max L 0
  have hL'0 : 0 ≤ L' := le_max_right _ _
  have hL'1 : L' < 1 := max_lt hL one_pos
  have he' : ∀ x y, ‖e x - e y‖ ≤ L' * ‖x - y‖ := fun x y =>
    (he x y).trans (mul_le_mul_of_nonneg_right (le_max_left _ _) (norm_nonneg _))
  have hpos : 0 < 1 - L' := by linarith
  set K : ℝ≥0 := Real.toNNReal (1 - L')⁻¹
  have hanti : AntilipschitzWith K (fun x => x + e x) := by
    refine AntilipschitzWith.of_le_mul_dist fun x y => ?_
    simp only [dist_eq_norm, K, Real.coe_toNNReal _ (inv_nonneg.2 hpos.le)]
    have h1 : ‖x - y‖ ≤ ‖(x + e x) - (y + e y)‖ + L' * ‖x - y‖ := by
      calc ‖x - y‖ = ‖((x + e x) - (y + e y)) - (e x - e y)‖ := by congr 1; abel
        _ ≤ ‖(x + e x) - (y + e y)‖ + ‖e x - e y‖ := norm_sub_le _ _
        _ ≤ _ := add_le_add le_rfl (he' x y)
    rw [inv_mul_eq_div, le_div_iff₀ hpos]
    nlinarith
  have hv : (volume : Measure (Fin k → ℝ)) N = 0 := (stdPi_ac k).2 hN
  exact (stdPi_ac k).1 (volume_preimage_null_of_antilipschitz hanti hv)

end TensorEngine.Programs.TrainNoAtom

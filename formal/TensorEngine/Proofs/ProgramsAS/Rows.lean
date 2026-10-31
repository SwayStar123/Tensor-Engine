/- The law of large numbers for the rows of an iid Gaussian array with the rate n⁻² (`lln_rows_rate`) and its
   membership in a rate ideal (`lln_rows_I`): the in-probability `lln_rows` (Programs/Master) with the fourth-moment
   bound of Fourth.lean in place of Chebyshev. -/
import Mathlib.MeasureTheory.Function.L2Space
import TensorEngine.Proofs.Programs.Master
import TensorEngine.Proofs.ProgramsAS.CvI
import TensorEngine.Proofs.ProgramsAS.Fourth

open MeasureTheory
open scoped ENNReal

noncomputable section

namespace TensorEngine.ProgramsAS

open Limits (PseudoLipschitz)
open Programs (stdPi weightLaw_eq_pi)

/-- A pseudo-Lipschitz function has four moments under the standard Gaussian. -/
lemma memLp_four_of_pl {k : ℕ} {f : (Fin k → ℝ) → ℝ} {L : ℝ} {p : ℕ} (hf : PseudoLipschitz f L p) :
    MemLp f 4 (stdPi k) := by
  have hint : Integrable (fun u => ‖f u‖ ^ (4 : ℝ≥0∞).toReal) (stdPi k) := by
    refine (Limits.integrable_pi_gaussian hf.sq.sq (fun _ => 1)).congr (Filter.Eventually.of_forall fun u => ?_)
    simp only [ENNReal.toReal_ofNat, Real.norm_eq_abs]
    rw [show (4 : ℝ) = ((4 : ℕ) : ℝ) by norm_num, Real.rpow_natCast, pow_abs, abs_of_nonneg (by positivity)]
    ring
  refine (memLp_norm_rpow_iff (q := 4) hf.continuous.aestronglyMeasurable (by simp) (by simp)).1 ?_
  rw [ENNReal.div_self (by simp) (by simp), memLp_one_iff_integrable]
  exact hint

/-- The bad-event probabilities of the rows LLN are O(n⁻²). -/
lemma lln_rows_rate {k : ℕ} {f : (Fin k → ℝ) → ℝ} {L : ℝ} {p : ℕ} (hf : PseudoLipschitz f L p) {ε : ℝ}
    (hε : 0 < ε) : ∃ C : ℝ, ∀ n : ℕ, 0 < n →
      Limits.weightLaw n k {E | ε ≤ |(∑ i, f (E i)) / n - ∫ ξ, f ξ ∂(stdPi k)|} ≤ ENNReal.ofReal (C / (n : ℝ) ^ 2) := by
  obtain ⟨C, -, h⟩ := lln_pi_fourth_le (stdPi k) (memLp_four_of_pl hf) hε
  exact ⟨C, fun n hn => by rw [weightLaw_eq_pi]; exact h n hn⟩

/-- The rows LLN with bad events in any rate ideal. -/
theorem lln_rows_I {I : (ℕ → ENNReal) → Prop} (hI : RateIdeal I) {k : ℕ} {f : (Fin k → ℝ) → ℝ} {L : ℝ} {p : ℕ}
    (hf : PseudoLipschitz f L p) :
    CvI I (fun n => Limits.weightLaw n k) (fun n E => (∑ i, f (E i)) / n) (∫ ξ, f ξ ∂(stdPi k)) := by
  intro ε hε
  obtain ⟨C, h⟩ := lln_rows_rate hf hε
  exact hI.ofReal_inv_sq (fun n => prob_le_one) h

end TensorEngine.ProgramsAS

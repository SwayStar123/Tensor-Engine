import TensorEngine.Proofs.Programs.Rate.MomentLLN

open MeasureTheory
open scoped ENNReal

noncomputable section

namespace TensorEngine.Rate

open Limits (PseudoLipschitz)
open Programs (stdPi)

/-- A pseudo-Lipschitz function has four moments under the standard Gaussian. -/
lemma memLp_four_of_pl {k : ℕ} {f : (Fin k → ℝ) → ℝ} {L : ℝ} {p : ℕ} (hf : PseudoLipschitz f L p) :
    MemLp f 4 (stdPi k) := by
  simpa using Programs.memLp_stdPi_of_growth (by decide : 0 < 4) hf.continuous.measurable hf.growth

/-- The rows LLN with bad events in any rate ideal. -/
theorem lln_rows_I {I : (ℕ → ENNReal) → Prop} {s : ℕ} (hI : RateIdeal I s) {k : ℕ} {f : (Fin k → ℝ) → ℝ} {L : ℝ} {p : ℕ}
    (hf : PseudoLipschitz f L p) :
    CvI I (fun n => Limits.weightLaw n k) (fun n E => (∑ i, f (E i)) / n) (∫ ξ, f ξ ∂(stdPi k)) := by
  intro ε hε
  obtain ⟨D, hD, h⟩ := avg_tail_pow hf.continuous.measurable hf.growth hε s
  exact hI.of_le_div_pow (fun _ => prob_le_one) hD h

end TensorEngine.Rate

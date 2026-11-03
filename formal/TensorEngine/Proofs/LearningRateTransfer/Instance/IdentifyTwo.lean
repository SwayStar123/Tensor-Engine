import TensorEngine.Proofs.LearningRateTransfer.Instance.TwoStep
import TensorEngine.Proofs.Programs.General.X.MCalc
import TensorEngine.Proofs.Programs.General.X.MlpT

/-! Identification of the literal two-step training program at target 1 with the closed law `f2`. -/

open MeasureTheory ProbabilityTheory
open TensorEngine.Programs TensorEngine.Programs.GenX

noncomputable section

namespace TensorEngine.LearningRateTransfer.Instance

namespace IdentifyTwo

variable (η : ℝ)

/-! ### The program's inputs and moments -/

/-- The input map of the two-step program. -/
abbrev φ2 : (k : ℕ) → (Fin k → ℝ) → (Fin k → ℝ) → ℝ := tPhi Real.tanh d (fun f => f - 1) η 2

/-- The moment map of the two-step program. -/
abbrev ψ2 : (k : ℕ) → (Fin k → ℝ) → (Fin k → ℝ) → ℝ := tPsi Real.tanh d (fun f => f - 1) η 2

lemma h2F_zero (u m : ℕ → ℝ) : h2F Real.tanh d (fun f => f - 1) η 2 u m 0 = u 4 := by
  rw [h2F]
  simp [fIdx, bsz]

lemma h2F_one (u m : ℕ → ℝ) : h2F Real.tanh d (fun f => f - 1) η 2 u m 1 =
    u 11 - η * (m 9 * ((m 5 - 1) * u 1 * d (u 4))) := by
  rw [h2F]
  simp [fIdx, pIdx, outIdx, bsz, h2F_zero]

lemma h2F_two (u m : ℕ → ℝ) : h2F Real.tanh d (fun f => f - 1) η 2 u m 2 =
    u 18 - η * (m 16 * ((m 5 - 1) * u 1 * d (u 4)) + m 17 * ((m 12 - 1) *
      (u 1 - η * ((m 5 - 1) * Real.tanh (u 4))) * d (h2F Real.tanh d (fun f => f - 1) η 2 u m 1))) := by
  rw [h2F]
  simp [fIdx, pIdx, outIdx, bsz, h2F_zero, Fin.sum_univ_succ]

/-- h1_1 from the G-vars. -/
lemma h1F_one (u m : ℕ → ℝ) : h1F Real.tanh d η 2 u m 1 = u 0 - η * u 8 * d (u 0) := by
  simp [h1F, bIdx, bsz]

lemma h1F_two (u m : ℕ → ℝ) : h1F Real.tanh d η 2 u m 2 =
    h1F Real.tanh d η 2 u m 1 - η * (u 15 - η * (m 13 * Real.tanh (u 0))) * d (h1F Real.tanh d η 2 u m 1) := by
  rw [h1F]
  simp [h1F, bIdx, qIdx, bsz]

lemma vF_zero (u m : ℕ → ℝ) : vF Real.tanh d (fun f => f - 1) η 2 u m 0 = u 1 := by
  simp [vF]

lemma vF_one (u m : ℕ → ℝ) : vF Real.tanh d (fun f => f - 1) η 2 u m 1 =
    u 1 - η * ((m 5 - 1) * Real.tanh (u 4)) := by
  simp [vF, outIdx, bsz, h2F_zero]

lemma vF_two (u m : ℕ → ℝ) : vF Real.tanh d (fun f => f - 1) η 2 u m 2 =
    u 1 - η * ((m 5 - 1) * Real.tanh (u 4) +
      (m 12 - 1) * Real.tanh (h2F Real.tanh d (fun f => f - 1) η 2 u m 1)) := by
  simp [vF, outIdx, bsz, h2F_zero, Fin.sum_univ_succ]

variable {η} {a : ℕ} (m u : Fin a → ℝ)

lemma phi_four (ha : a = 4) : φ2 η a m u = Real.tanh (eg u 0) := by
  subst ha
  simp [tPhi, posOf, stepOf, bsz, h1F]

lemma phi_eight (ha : a = 8) : φ2 η a m u = (eg m 5 - 1) * eg u 1 * d (eg u 4) := by
  subst ha
  simp [tPhi, posOf, stepOf, bsz, d2F, vF_zero, h2F_zero, outIdx]

lemma phi_eleven (ha : a = 11) : φ2 η a m u = Real.tanh (eg u 0 - η * eg u 8 * d (eg u 0)) := by
  subst ha
  simp [tPhi, posOf, stepOf, bsz, h1F_one]

end IdentifyTwo

end TensorEngine.LearningRateTransfer.Instance

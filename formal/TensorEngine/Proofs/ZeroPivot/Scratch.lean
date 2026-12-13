import TensorEngine.Proofs.ZeroPivot.NoGoTransfer
open Filter MeasureTheory
namespace TensorEngine.BorelFeedback
open TensorEngine.Programs
variable {M L : ℕ} {P : Program M L}
variable {φ' : (k : ℕ) → Row k × ({j : Fin L // P.time j ≤ k} → ℝ) → ℝ}
example {k : ℕ} (μ : Measure (Row k)) (t : Row L) : (P.withInput φ').popScalars μ t = P.popScalars μ t := by
  unfold Program.popScalars Program.lawFold
  rfl
example {k : ℕ} (μ : Measure (Row k)) (t : Row L) : (P.withInput φ').popScalars μ t = P.popScalars μ t := by
  simp only [Program.popScalars, Program.lawFold, Program.withInput]
example {k : ℕ} (μ : Measure (Row k)) (t : Row L) : (P.withInput φ').popScalars μ t = P.popScalars μ t := by
  cases P
  rfl
end TensorEngine.BorelFeedback

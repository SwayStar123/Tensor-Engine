/- Exact resampling without transposes, as the row-wise GenX law at `tr = false`: no projection survives, and an answer
   zeroed by a zero residual only meets zero Cholesky coefficients. -/
import TensorEngine.Proofs.Programs.General.X.LawG
import TensorEngine.Proofs.Programs.General.X.RowWise

open MeasureTheory

noncomputable section

namespace TensorEngine.Programs

variable {M : ℕ} (mat : ℕ → Fin M) (σ : ℕ → ℝ) {φ : (k : ℕ) → (Fin k → ℝ) → ℝ}

/-- Without transposes the GenX resampled program is `resG`, pointwise. -/
theorem resGen_false {n : ℕ} (k : ℕ) (E : Fin n → Fin k → ℝ) :
    GenX.resGen mat (fun _ => false) (rowX σ φ) k E = resG mat σ φ n k E := by
  sorry

end TensorEngine.Programs

/- Exact resampling for one forward then one transposed use per matrix, as the row-wise GenX law: the only projection is
   onto the partner's direction x̃^s / (√n ‖x̃^s‖_n), which turns the answers into â_k e^k + b̂_k x̃^s. -/
import TensorEngine.Proofs.Programs.General.X.LawG
import TensorEngine.Proofs.Programs.General.X.RowWise

open MeasureTheory

noncomputable section

namespace TensorEngine.Programs

variable {M : ℕ} (mat : ℕ → Fin M) (tr : ℕ → Bool) (σ : ℕ → ℝ) {φ : (k : ℕ) → (Fin k → ℝ) → ℝ}

/-- In the class `FwdThenBwd` the GenX resampled program is `resT`, pointwise. -/
theorem resGen_fwdThenBwd {n : ℕ} (k : ℕ) (hFB : FwdThenBwd mat tr k) (E : Fin n → Fin k → ℝ) :
    GenX.resGen mat tr (rowX σ φ) k E = resT mat tr σ φ n k E := by
  sorry

end TensorEngine.Programs

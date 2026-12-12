/- Exact resampling for one forward and one transposed use per matrix. -/
import TensorEngine.Proofs.Programs.General.X.FwdThenBwd

open MeasureTheory ProbabilityTheory Finset

noncomputable section

namespace TensorEngine.Programs

variable {M : ℕ} (mat : ℕ → Fin M) (tr : ℕ → Bool) (σ : ℕ → ℝ) (φ : (k : ℕ) → (Fin k → ℝ) → ℝ) {n : ℕ}

variable {mat tr σ φ}
variable (hφ : ∀ k, Measurable (φ k))
include hφ

/-- **Exact resampling with transposes.** For programs in which every matrix is used at most once forward and at
    most once transposed (forward first), the law of the G-vars at every width n is the law of the resampled
    program `resT`. -/
theorem resampleT_law (k : ℕ) (hFB : FwdThenBwd mat tr k) :
    (matsLaw M n).map (gvarsT mat tr σ φ n k) = (Limits.weightLaw n k).map (resT mat tr σ φ n k) := by
  rw [gvarsT_eq_rowX, ← funext (resGen_fwdThenBwd mat tr σ k hFB)]
  exact GenX.resampleGen_law mat tr _ (meas_rowX hφ) k

end TensorEngine.Programs

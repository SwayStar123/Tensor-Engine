/- Exact resampling for programs without transposes. -/
import TensorEngine.Proofs.Programs.General.X.Reuse

open MeasureTheory ProbabilityTheory Finset

noncomputable section

namespace TensorEngine.Programs

variable {M : ℕ} (mat : ℕ → Fin M) (σ : ℕ → ℝ) {φ : (k : ℕ) → (Fin k → ℝ) → ℝ} {n : ℕ}

lemma measurable_resG (hφ : ∀ k, Measurable (φ k)) (k : ℕ) : Measurable (resG mat σ φ n k) := by
  rw [← funext (resGen_false mat σ k)]
  exact GenX.measurable_resGen mat _ _ (meas_rowX hφ) k

/-- **Exact resampling.** The law of the G-vars of the executed program (matrices reused) equals the law of
    the resampled program driven by an iid N(0, 1) array. -/
theorem resample_law (hφ : ∀ k, Measurable (φ k)) (k : ℕ) :
    (matsLaw M n).map (gvarsR mat σ φ n k) = (Limits.weightLaw n k).map (resG mat σ φ n k) := by
  rw [← gvarsT_false, gvarsT_eq_rowX, ← funext (resGen_false mat σ k)]
  exact GenX.resampleGen_law mat _ _ (meas_rowX hφ) k

end TensorEngine.Programs

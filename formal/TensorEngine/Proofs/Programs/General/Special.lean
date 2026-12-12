/- Class invariance of the limit. -/
import TensorEngine.Proofs.Programs.Chol

noncomputable section

namespace TensorEngine.Programs

variable (σ : ℕ → ℝ) (φ : (k : ℕ) → (Fin k → ℝ) → ℝ)

lemma limStage_classmap {N N' : ℕ} (c : ℕ → Fin N) (c' : ℕ → Fin N') (hc : ∀ s t, c s = c t ↔ c' s = c' t) :
    ∀ k, limStage c σ φ k = limStage c' σ φ k
  | 0 => funext fun a => a.elim0
  | k + 1 => by
      funext a t
      simp only [limStage, limStage_classmap c c' hc k, cholRec_classmap c c' hc]

end TensorEngine.Programs

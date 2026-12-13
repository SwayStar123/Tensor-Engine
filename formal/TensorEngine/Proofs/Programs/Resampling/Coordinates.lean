/- Coordinatewise convergence when a parameter array grows by one row. -/
import TensorEngine.Proofs.Programs.Resampling.Arrays
import TensorEngine.Proofs.Programs.Resampling.Spec

open MeasureTheory
open scoped ENNReal

noncomputable section

namespace TensorEngine.Programs.GenX.ParamControlled

variable {order : ℕ}

open Rate

variable {M : ℕ} (p : Spec M) (I : (ℕ → ℝ≥0∞) → Prop)

/-- Resampled parameters of one prefix. -/
abbrev Spec.hat (k n : ℕ) (E : Fin n → Fin k → ℝ) : ParG k :=
  thetaHatG p.mat p.tr p.σ p.φ p.ψ p.K k E

/-- Assemble the old entries, the new row, and zero padding under any width laws. -/
lemma cvI_growP {Ω : ℕ → Type*} [∀ n, MeasurableSpace (Ω n)]
    {μ : ∀ n, Measure (Ω n)} (hI : RateIdeal I order) {k : ℕ}
    {T : ∀ n, Ω n → ParG k} {T₀ : ParG k}
    {R : ∀ n, Ω n → Fin (k+1) → Fin 5 → ℝ} {R₀ : Fin (k+1) → Fin 5 → ℝ}
    (h : ∀ s t q, CvI I μ (fun n E => T n E s t q) (T₀ s t q))
    (hr : ∀ t q, CvI I μ (fun n E => R n E t q) (R₀ t q)) :
    ∀ s t q, CvI I μ (fun n E => growP (T n E) (R n E) s t q) (growP T₀ R₀ s t q) := by
  intro s t q
  refine Fin.lastCases ?_ (fun s' => ?_) s
  · simp only [growP_lastM]
    exact hr t q
  · refine Fin.lastCases ?_ (fun t' => ?_) t
    · simp only [growP_padM]
      exact CvI.const hI 0
    · simp only [growP_oldM]
      exact h s' t' q

end TensorEngine.Programs.GenX.ParamControlled

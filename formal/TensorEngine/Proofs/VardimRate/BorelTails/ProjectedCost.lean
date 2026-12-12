import TensorEngine.Proofs.GaussPi

open MeasureTheory ProbabilityTheory Finset
open scoped ENNReal

noncomputable section

namespace TensorEngine.VardimReal.BorelTails

open Programs

open Matrix

/-- Uniform conditional bound for a single past. -/
def TrialBound {k n : ℕ} (r : ℕ) (H : (Fin k → ℝ) × ℝ → ℝ) (D δ : ℝ)
    (e : Fin n → Fin k → ℝ) (U : ℝ≥0∞) : Prop :=
  ∀ P : Matrix (Fin n) (Fin n) ℝ, P.transpose = P → P * P = P →
    (∀ i, P i i ≤ 1/4) → P.trace ≤ D →
    ∀ F : Fin n → ℝ → ℝ, (∀ i, Measurable (F i)) → (∀ i y, |F i y| ≤ if i.val < r then H (e i,y) else 0) →
      stdPi n {w | δ ≤ |(∑ i, (F i (w i - (P *ᵥ w) i) -
        ∫ y, F i y ∂gaussianReal 0 1)) / r|} ≤ U

end TensorEngine.VardimReal.BorelTails

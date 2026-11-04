/- Definitions for the Gaussian Poincare inequality in Lipschitz form: Euclidean
   Lipschitz continuity, coordinate partials. -/
import Mathlib.Probability.Distributions.Gaussian.Real

open MeasureTheory ProbabilityTheory

noncomputable section

namespace TensorEngine.Poincare

/-- `F` is `K`-Lipschitz for the Euclidean (ℓ²) norm. -/
def EuclLip {n : ℕ} (K : ℝ) (F : (Fin n → ℝ) → ℝ) : Prop :=
  ∀ x y, |F x - F y| ≤ K * Real.sqrt (∑ i, (x i - y i) ^ 2)

/-- The `i`-th coordinate partial derivative. -/
def coordPartial {n : ℕ} (F : (Fin n → ℝ) → ℝ) (i : Fin n) (x : Fin n → ℝ) : ℝ :=
  fderiv ℝ F x (Pi.single i 1)

end TensorEngine.Poincare

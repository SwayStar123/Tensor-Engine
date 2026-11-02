/- Definitions for the Gaussian Poincare inequality in Lipschitz form (Mathlib-level, no repo imports):
   the standard Gaussian product law, Euclidean Lipschitz continuity, coordinate partials, variance. -/
import Mathlib.Probability.Distributions.Gaussian.Real
import Mathlib.MeasureTheory.Constructions.Pi
import Mathlib.Analysis.Calculus.FDeriv.Basic

open MeasureTheory ProbabilityTheory

noncomputable section

namespace TensorEngine.Poincare

/-- The standard Gaussian product law on `Fin n → ℝ`. -/
def gaussPi (n : ℕ) : Measure (Fin n → ℝ) := Measure.pi fun _ => gaussianReal 0 1

instance (n : ℕ) : IsProbabilityMeasure (gaussPi n) := by
  unfold gaussPi
  infer_instance

/-- `F` is `K`-Lipschitz for the Euclidean (ℓ²) norm. -/
def EuclLip {n : ℕ} (K : ℝ) (F : (Fin n → ℝ) → ℝ) : Prop :=
  ∀ x y, |F x - F y| ≤ K * Real.sqrt (∑ i, (x i - y i) ^ 2)

/-- The `i`-th coordinate partial derivative. -/
def coordPartial {n : ℕ} (F : (Fin n → ℝ) → ℝ) (i : Fin n) (x : Fin n → ℝ) : ℝ :=
  fderiv ℝ F x (Pi.single i 1)

/-- The variance of `F` under `μ`, as an explicit integral. -/
def gvar {Ω : Type*} [MeasurableSpace Ω] (μ : Measure Ω) (F : Ω → ℝ) : ℝ :=
  ∫ x, (F x - ∫ y, F y ∂μ) ^ 2 ∂μ

end TensorEngine.Poincare

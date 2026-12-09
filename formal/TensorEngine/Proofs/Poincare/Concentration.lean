/- Gaussian concentration for Euclidean-Lipschitz functions (Maurey–Pisier). For smooth `G` and independent standard
   `X, Y`, `G X - G Y = ∫₀^{π/2} ⟨∇G (X sin θ + Y cos θ), X cos θ - Y sin θ⟩ dθ`; Jensen in `θ`, rotation invariance
   and the Gaussian MGF of the linear form give `E exp (t (G - E G)) ≤ exp (π² K² t² / 8)`; mollification passes to
   Lipschitz `F`. Mathlib has the sub-Gaussian calculus (`HasSubgaussianMGF`) but not this inequality. -/
import Mathlib.Probability.Moments.SubGaussian
import TensorEngine.Proofs.Poincare.StdGaussian

open MeasureTheory ProbabilityTheory
open scoped NNReal ContDiff

noncomputable section

namespace TensorEngine.Poincare

open Programs (stdPi)

variable {n : ℕ} {K : ℝ}

/-- Maurey–Pisier for smooth Euclidean `K`-Lipschitz `G`. -/
theorem integral_exp_centered_le_of_smooth {G : (Fin n → ℝ) → ℝ} (hG : ContDiff ℝ ∞ G) (hL : EuclLip K G) (t : ℝ) :
    ∫ x, Real.exp (t * (G x - ∫ y, G y ∂stdPi n)) ∂stdPi n ≤ Real.exp (Real.pi ^ 2 * K ^ 2 * t ^ 2 / 8) := by
  sorry

/-- **Gaussian concentration**: a Euclidean `K`-Lipschitz `F` is sub-Gaussian around its mean with variance proxy
    `π² K² / 4`, independent of dimension. -/
theorem hasSubgaussianMGF_of_euclLip {F : (Fin n → ℝ) → ℝ} (hF : EuclLip K F) :
    HasSubgaussianMGF (fun x => F x - ∫ y, F y ∂stdPi n) (Real.pi ^ 2 * K ^ 2 / 4).toNNReal (stdPi n) := by
  sorry

/-- Two-sided Gaussian tail of a Euclidean `K`-Lipschitz function, `K > 0`. -/
theorem euclLip_tail {F : (Fin n → ℝ) → ℝ} (hF : EuclLip K F) (hK : 0 < K) {u : ℝ} (hu : 0 ≤ u) :
    stdPi n {x | u ≤ |F x - ∫ y, F y ∂stdPi n|} ≤
      ENNReal.ofReal (2 * Real.exp (-(2 * u ^ 2 / (Real.pi ^ 2 * K ^ 2)))) := by
  sorry

variable {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E] [FiniteDimensional ℝ E]
  [MeasurableSpace E] [BorelSpace E] {f : E → ℝ}

/-- The Gaussian tail of a `K`-Lipschitz function under `stdGaussian E`, `K > 0`. -/
theorem lipschitzWith_tail {K : ℝ≥0} (hf : LipschitzWith K f) (hK : 0 < K) {u : ℝ} (hu : 0 ≤ u) :
    stdGaussian E {x | u ≤ |f x - ∫ y, f y ∂stdGaussian E|} ≤
      ENNReal.ofReal (2 * Real.exp (-(2 * u ^ 2 / (Real.pi ^ 2 * (K : ℝ) ^ 2)))) := by
  sorry

end TensorEngine.Poincare

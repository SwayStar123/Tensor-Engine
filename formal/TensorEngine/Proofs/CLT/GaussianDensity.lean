/- A nondegenerate multivariate Gaussian has the Lebesgue density exp(−½ yᵀS⁻¹y), normalised by its mass. -/
import Mathlib.Probability.Distributions.Gaussian.Multivariate

open MeasureTheory ProbabilityTheory Matrix

noncomputable section

namespace TensorEngine.CLT

variable {ι : Type*} [Fintype ι] [DecidableEq ι]

/-- exp(−½ yᵀ S⁻¹ y): the N(0, S) density up to its normalising constant. -/
def gaussExp (S : Matrix ι ι ℝ) (y : EuclideanSpace ℝ ι) : ℝ :=
  Real.exp (-(y.ofLp ⬝ᵥ (S⁻¹ *ᵥ y.ofLp)) / 2)

/-- The Lebesgue mass of `gaussExp S`. -/
def gaussNorm (S : Matrix ι ι ℝ) : ℝ := ∫ y, gaussExp S y

theorem gaussNorm_pos {S : Matrix ι ι ℝ} (hS : S.PosDef) : 0 < gaussNorm S := by
  sorry

theorem multivariateGaussian_eq_withDensity {S : Matrix ι ι ℝ} (hS : S.PosDef) :
    multivariateGaussian 0 S =
      volume.withDensity (fun y => ENNReal.ofReal (gaussExp S y / gaussNorm S)) := by
  sorry

theorem integral_multivariateGaussian_eq {S : Matrix ι ι ℝ} (hS : S.PosDef)
    (g : EuclideanSpace ℝ ι → ℝ) :
    ∫ y, g y ∂multivariateGaussian 0 S = (∫ y, g y * gaussExp S y) / gaussNorm S := by
  sorry

/-- A nondegenerate Gaussian charges every open set: a continuous nonnegative function that is
    positive somewhere has positive mean. -/
theorem integral_multivariateGaussian_pos {S : Matrix ι ι ℝ} (hS : S.PosDef)
    {g : EuclideanSpace ℝ ι → ℝ} (hg : Continuous g) (h0 : ∀ y, 0 ≤ g y) (hpos : ∃ y, 0 < g y)
    (hint : Integrable g (multivariateGaussian 0 S)) :
    0 < ∫ y, g y ∂multivariateGaussian 0 S := by
  sorry

end TensorEngine.CLT

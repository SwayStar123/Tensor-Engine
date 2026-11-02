/- E ψ(X), X ~ N(0, S), is differentiable in a nondegenerate covariance S, with
   ∂/∂S_ab = ½ Cov(ψ(X), (S⁻¹X)_a (S⁻¹X)_b). -/
import TensorEngine.Proofs.CLT.GaussianDensity
import Mathlib.Analysis.Calculus.Gradient.Basic

open MeasureTheory ProbabilityTheory Matrix
open scoped InnerProductSpace

noncomputable section

namespace TensorEngine.CLT

variable {ι : Type*} [Fintype ι] [DecidableEq ι]

/-- The symmetric matrix with entries read from a vector over index pairs. -/
def covMat (v : EuclideanSpace ℝ (ι × ι)) : Matrix ι ι ℝ :=
  Matrix.of fun a b => (v (a, b) + v (b, a)) / 2

/-- A matrix as a vector over index pairs. -/
def covVec (S : Matrix ι ι ℝ) : EuclideanSpace ℝ (ι × ι) :=
  WithLp.toLp 2 fun ab => S ab.1 ab.2

lemma covMat_covVec {S : Matrix ι ι ℝ} (hS : S.IsSymm) : covMat (covVec S) = S := by
  sorry

lemma continuous_covMat : Continuous (covMat : EuclideanSpace ℝ (ι × ι) → Matrix ι ι ℝ) := by
  sorry

/-- E ψ(X) for X ~ N(0, S). -/
def gaussMean (ψ : (ι → ℝ) → ℝ) (S : Matrix ι ι ℝ) : ℝ :=
  ∫ y, ψ y.ofLp ∂multivariateGaussian 0 S

/-- The gradient of S ↦ E ψ(X) over index pairs: ½ Cov(ψ(X), (S⁻¹X)_a (S⁻¹X)_b), X ~ N(0, S). -/
def gaussCovGrad (ψ : (ι → ℝ) → ℝ) (S : Matrix ι ι ℝ) : EuclideanSpace ℝ (ι × ι) :=
  WithLp.toLp 2 fun ab =>
    ((∫ y, ψ y.ofLp * ((S⁻¹ *ᵥ y.ofLp) ab.1 * (S⁻¹ *ᵥ y.ofLp) ab.2) ∂multivariateGaussian 0 S) -
      gaussMean ψ S * ∫ y, (S⁻¹ *ᵥ y.ofLp) ab.1 * (S⁻¹ *ᵥ y.ofLp) ab.2 ∂multivariateGaussian 0 S) / 2

/-- Differentiability of a Gaussian mean in its (symmetrised) covariance, at a nondegenerate one. The
    test need only be measurable with polynomial growth. -/
theorem gaussMean_hasGradientAt {ψ : (ι → ℝ) → ℝ} (hψm : Measurable ψ) {C : ℝ} {p : ℕ}
    (hψ : ∀ u, |ψ u| ≤ C * (1 + ‖u‖ ^ p)) {S : Matrix ι ι ℝ} (hS : S.PosDef) :
    HasGradientAt (fun v => gaussMean ψ (covMat v)) (gaussCovGrad ψ S) (covVec S) := by
  sorry

end TensorEngine.CLT

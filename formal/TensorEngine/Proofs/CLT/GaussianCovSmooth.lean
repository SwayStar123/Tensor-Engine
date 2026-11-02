/- For a test with two polynomially bounded derivatives, E ψ(N(0, S)) is differentiable along positive
   semidefinite covariances, singular ones included, with gradient ½ E ∂_a∂_b ψ (heat equation). -/
import TensorEngine.Proofs.CLT.GaussianCovDerivative

open MeasureTheory ProbabilityTheory Matrix
open scoped InnerProductSpace

noncomputable section

namespace TensorEngine.CLT

variable {ι : Type*} [Fintype ι] [DecidableEq ι]

/-- Twice continuously differentiable with the function and its first two derivatives polynomially bounded. -/
def SmoothGrowth (ψ : (ι → ℝ) → ℝ) (C : ℝ) (p : ℕ) : Prop :=
  ContDiff ℝ 2 ψ ∧ ∀ u, |ψ u| ≤ C * (1 + ‖u‖ ^ p) ∧ ‖fderiv ℝ ψ u‖ ≤ C * (1 + ‖u‖ ^ p) ∧
    ‖fderiv ℝ (fderiv ℝ ψ) u‖ ≤ C * (1 + ‖u‖ ^ p)

/-- ½ E ∂_a ∂_b ψ(X), X ~ N(0, S), over index pairs. -/
def gaussHessGrad (ψ : (ι → ℝ) → ℝ) (S : Matrix ι ι ℝ) : EuclideanSpace ℝ (ι × ι) :=
  WithLp.toLp 2 fun ab =>
    gaussMean (fun u => fderiv ℝ (fderiv ℝ ψ) u (Pi.single ab.1 1) (Pi.single ab.2 1)) S / 2

/-- **Heat equation along the PSD cone.** Differentiability of a Gaussian mean in its covariance within
    positive semidefinite matrices, at every positive semidefinite one (singular included). -/
theorem gaussMean_hasGradientWithinAt_smooth {ψ : (ι → ℝ) → ℝ} {C : ℝ} {p : ℕ} (hψ : SmoothGrowth ψ C p)
    {S : Matrix ι ι ℝ} (hS : S.PosSemidef) :
    HasGradientWithinAt (fun v => gaussMean ψ (covMat v)) (gaussHessGrad ψ S)
      {v | (covMat v).PosSemidef} (covVec S) := by
  sorry

/-- At a nondegenerate covariance the two gradient formulas agree (Stein's identity). -/
theorem gaussHessGrad_eq_gaussCovGrad {ψ : (ι → ℝ) → ℝ} {C : ℝ} {p : ℕ} (hψ : SmoothGrowth ψ C p)
    {S : Matrix ι ι ℝ} (hS : S.PosDef) : gaussHessGrad ψ S = gaussCovGrad ψ S := by
  sorry

end TensorEngine.CLT

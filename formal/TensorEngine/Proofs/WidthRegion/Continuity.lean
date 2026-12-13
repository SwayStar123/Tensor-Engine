import TensorEngine.Proofs.WidthRegion.Statement
import TensorEngine.Proofs.Limits.Gaussian

open MeasureTheory ProbabilityTheory
open scoped ENNReal NNReal

noncomputable section

namespace TensorEngine.WidthRegion

/-- Gaussian average E v(m + √σ² G). -/
def Psi (v : ℝ → ℝ) (m : ℝ) (σ2 : ℝ≥0) : ℝ := ∫ x, v x ∂gaussianReal m σ2

/-- A density ratio between two non-degenerate Gaussians transfers integrals. -/
lemma gaussian_density_transfer {m m' : ℝ} {σ2 σ2' : ℝ≥0} (h : σ2 ≠ 0) (h' : σ2' ≠ 0) {ρ : ℝ → ℝ}
    (hρ : ∀ x, gaussianPDFReal m' σ2' x = gaussianPDFReal m σ2 x * ρ x) (f : ℝ → ℝ) :
    ∫ x, f x ∂gaussianReal m' σ2' = ∫ x, ρ x * f x ∂gaussianReal m σ2 := by
  rw [integral_gaussianReal_eq_integral_smul h', integral_gaussianReal_eq_integral_smul h]
  refine integral_congr_ae (Filter.Eventually.of_forall fun x => ?_)
  simp only [smul_eq_mul, hρ]
  ring

/-- Cauchy-Schwarz for a probability measure. -/
lemma integral_mul_le_sqrt {μ : Measure ℝ} {f g : ℝ → ℝ} (hf : MemLp f 2 μ) (hg : MemLp g 2 μ) :
    |∫ x, f x * g x ∂μ| ≤ √(∫ x, f x ^ 2 ∂μ) * √(∫ x, g x ^ 2 ∂μ) := by
  sorry

end TensorEngine.WidthRegion

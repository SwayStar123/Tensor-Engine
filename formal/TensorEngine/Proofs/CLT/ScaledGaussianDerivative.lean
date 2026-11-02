/- Variance differentiation of the Gaussian mean used by a random hidden-layer scale. -/
import TensorEngine.Proofs.CLT.GaussianMeanDerivative
import TensorEngine.Proofs.CLT.GaussL2

open MeasureTheory ProbabilityTheory Filter Topology

noncomputable section

namespace TensorEngine.CLT

open Limits

/-- The response of a Gaussian test mean to the feature-energy parameter. -/
def scaledGaussianSlope (ψ : ℝ → ℝ) (σ q : ℝ) : ℝ :=
  ∫ x, ψ (σ * x) * (x ^ 2 - q) / (2 * q ^ 2) ∂gaussianReal 0 q.toNNReal

lemma scaledGaussianMean_eq {ψ : ℝ → ℝ} (hm : Measurable ψ) (σ v : ℝ) :
    (∫ z, ψ (σ * Real.sqrt v * z) ∂gaussianReal 0 1) =
      gaussAvg (fun x => ψ (σ * x)) v.toNNReal := by
  have hmf : Measurable (fun x => ψ (σ * x)) := hm.comp (measurable_const_mul σ)
  rw [gaussAvg_eq_std _ hmf]
  congr 1
  funext z
  simp only [Real.sqrt, mul_assoc]

/-- No derivative of the test or nonzero multiplier is needed at positive feature energy. -/
theorem scaledGaussian_hasDerivAt {ψ : ℝ → ℝ} (hm : Measurable ψ) {C : ℝ} {p : ℕ}
    (hψ : ∀ x, |ψ x| ≤ C * (1 + |x| ^ p)) (σ : ℝ) {q : ℝ} (hq : 0 < q) :
    HasDerivAt (fun v : ℝ => ∫ z, ψ (σ * Real.sqrt v * z) ∂gaussianReal 0 1)
      (scaledGaussianSlope ψ σ q) q := by
  have h := gaussAvg_hasDerivAt (hm.comp (measurable_const_mul σ))
    (gaussian_scaled_growth_bound hψ (abs_nonneg σ) le_rfl) hq
  convert h using 1
  · funext v
    exact scaledGaussianMean_eq hm σ v
  · rfl

#print axioms scaledGaussian_hasDerivAt

end TensorEngine.CLT

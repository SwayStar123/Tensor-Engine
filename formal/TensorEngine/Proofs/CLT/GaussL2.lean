import TensorEngine.Proofs.Limits.Gaussian

open MeasureTheory ProbabilityTheory Filter Topology

noncomputable section

namespace TensorEngine.CLT

open Limits

lemma gaussian_scaled_growth_bound {ψ : ℝ → ℝ} {C : ℝ} {p : ℕ}
    (hψ : ∀ x, |ψ x| ≤ C * (1 + |x| ^ p)) {R a : ℝ} (hR : 0 ≤ R) (ha : |a| ≤ R) :
    ∀ z, |ψ (a * z)| ≤ (C * (1 + R ^ p)) * (1 + |z| ^ p) := by
  intro z
  have hC := growth_const_nonneg hψ
  calc |ψ (a * z)| ≤ C * (1 + |a * z| ^ p) := hψ _
    _ ≤ C * (1 + R ^ p * |z| ^ p) := by
      rw [abs_mul, mul_pow]
      gcongr
    _ ≤ (C * (1 + R ^ p)) * (1 + |z| ^ p) := by
      have hRp : 0 ≤ R ^ p := pow_nonneg hR p
      have hzp : 0 ≤ |z| ^ p := by positivity
      nlinarith

/-- Every Gaussian slice has a finite second moment, including zero and negative variance arguments. -/
theorem scaledGaussian_memLp {ψ : ℝ → ℝ} (hψm : Measurable ψ) {C : ℝ} {p : ℕ}
    (hψ : ∀ x, |ψ x| ≤ C * (1 + |x| ^ p)) (σ v : ℝ) :
    MemLp (fun z => ψ (σ * Real.sqrt v * z)) 2 (gaussianReal 0 1) :=
  memLp_two_of_growth (hψm.comp (measurable_const_mul _))
    (gaussian_scaled_growth_bound hψ (abs_nonneg (σ * Real.sqrt v)) le_rfl) 1

#print axioms scaledGaussian_memLp

end TensorEngine.CLT

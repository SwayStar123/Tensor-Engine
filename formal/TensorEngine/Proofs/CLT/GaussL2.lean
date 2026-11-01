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

lemma continuous_gaussian_scale_mean {ψ : ℝ → ℝ} (hψc : Continuous ψ) {C : ℝ} {p : ℕ}
    (hψ : ∀ x, |ψ x| ≤ C * (1 + |x| ^ p)) :
    Continuous (fun a : ℝ => ∫ z, ψ (a * z) ∂gaussianReal 0 1) := by
  rw [continuous_iff_continuousAt]
  intro a0
  let R : ℝ := |a0| + 1
  let K : ℝ := C * (1 + R ^ p)
  have hR : 0 ≤ R := by
    dsimp [R]
    positivity
  refine continuousAt_of_dominated (bound := fun z => K * (1 + |z| ^ p)) ?_ ?_ ?_ ?_
  · exact Eventually.of_forall fun a =>
      (hψc.measurable.comp (measurable_const_mul a)).aestronglyMeasurable
  · have hn : {a : ℝ | |a| < R} ∈ 𝓝 a0 :=
      (continuous_abs.isOpen_preimage _ isOpen_Iio).mem_nhds (by
        change |a0| < |a0| + 1
        linarith)
    filter_upwards [hn] with a ha
    exact Eventually.of_forall fun z => by
      simpa only [Real.norm_eq_abs] using gaussian_scaled_growth_bound hψ hR ha.le z
  · exact ((integrable_const 1).add (integrable_abs_pow_gaussian p 1)).const_mul K
  · exact Eventually.of_forall fun z => (hψc.comp (continuous_id.mul_const z)).continuousAt

/-- Gaussian expectations vary continuously with the variance parameter. -/
theorem continuous_scaledGaussian_mean {ψ : ℝ → ℝ} (hψc : Continuous ψ) {C : ℝ} {p : ℕ}
    (hψ : ∀ x, |ψ x| ≤ C * (1 + |x| ^ p)) (σ : ℝ) :
    Continuous (fun v : ℝ => ∫ z, ψ (σ * Real.sqrt v * z) ∂gaussianReal 0 1) :=
  (continuous_gaussian_scale_mean hψc hψ).comp (continuous_const.mul Real.continuous_sqrt)

lemma continuous_gaussian_scale_L2 {ψ : ℝ → ℝ} (hψc : Continuous ψ) {C : ℝ} {p : ℕ}
    (hψ : ∀ x, |ψ x| ≤ C * (1 + |x| ^ p)) (b : ℝ) :
    Continuous (fun a : ℝ => ∫ z, (ψ (a * z) - ψ (b * z)) ^ 2 ∂gaussianReal 0 1) := by
  rw [continuous_iff_continuousAt]
  intro a0
  let R : ℝ := |a0| + |b| + 1
  let K : ℝ := C * (1 + R ^ p)
  have hR : 0 ≤ R := by
    dsimp [R]
    positivity
  have hb : |b| ≤ R := by
    dsimp [R]
    nlinarith [abs_nonneg a0]
  refine continuousAt_of_dominated
    (bound := fun z => (2 * (2 * K) ^ 2) * (1 + |z| ^ (2 * p))) ?_ ?_ ?_ ?_
  · exact Eventually.of_forall fun a =>
      (((hψc.measurable.comp (measurable_const_mul a)).sub
        (hψc.measurable.comp (measurable_const_mul b))).pow_const 2).aestronglyMeasurable
  · have hn : {a : ℝ | |a| < R} ∈ 𝓝 a0 :=
      (continuous_abs.isOpen_preimage _ isOpen_Iio).mem_nhds
        (by
          change |a0| < |a0| + |b| + 1
          nlinarith [abs_nonneg b])
    filter_upwards [hn] with a ha
    have hd : ∀ z, |ψ (a * z) - ψ (b * z)| ≤ (2 * K) * (1 + |z| ^ p) := by
      intro z
      have h1 := gaussian_scaled_growth_bound hψ hR ha.le z
      have h2 := gaussian_scaled_growth_bound hψ hR hb z
      change |ψ (a * z)| ≤ K * (1 + |z| ^ p) at h1
      change |ψ (b * z)| ≤ K * (1 + |z| ^ p) at h2
      linarith [abs_sub (ψ (a * z)) (ψ (b * z))]
    exact Eventually.of_forall fun z => by
      simpa only [Real.norm_eq_abs] using growth_sq hd z
  · exact ((integrable_const 1).add (integrable_abs_pow_gaussian (2 * p) 1)).const_mul (2 * (2 * K) ^ 2)
  · exact Eventually.of_forall fun z =>
      (((hψc.comp (continuous_id.mul_const z)).sub continuous_const).pow 2).continuousAt

/-- Nearby Gaussian scales give nearby observations in L² for continuous polynomially bounded tests. -/
theorem continuous_scaledGaussian_L2 {ψ : ℝ → ℝ} (hψc : Continuous ψ) {C : ℝ} {p : ℕ}
    (hψ : ∀ x, |ψ x| ≤ C * (1 + |x| ^ p)) (σ q : ℝ) :
    Continuous (fun v : ℝ => ∫ z,
      (ψ (σ * Real.sqrt v * z) - ψ (σ * Real.sqrt q * z)) ^ 2 ∂gaussianReal 0 1) :=
  (continuous_gaussian_scale_L2 hψc hψ (σ * Real.sqrt q)).comp
    (continuous_const.mul Real.continuous_sqrt)

#print axioms scaledGaussian_memLp
#print axioms continuous_scaledGaussian_mean
#print axioms continuous_scaledGaussian_L2

end TensorEngine.CLT

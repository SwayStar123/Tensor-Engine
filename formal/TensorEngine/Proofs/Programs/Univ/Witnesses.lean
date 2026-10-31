/- Non-vacuity witnesses for `Std ∧ SubG` (task 41): the uniform law on [-√3, √3], the Rademacher law, and the
   standard normal truncated to [-a, a] and standardised by `std_map_div_sqrt`. -/
import TensorEngine.Proofs.Programs.Univ.Laws

open MeasureTheory ProbabilityTheory Filter Topology

noncomputable section

namespace TensorEngine.Programs.Univ

/-! ### Uniform -/

/-- The uniform law on [-s, s]. -/
abbrev uniformLaw (s : ℝ) : Measure ℝ := ProbabilityTheory.cond volume (Set.Icc (-s) s)

theorem uniformLaw_prob {s : ℝ} (hs : 0 < s) : IsProbabilityMeasure (uniformLaw s) := by
  refine cond_isProbabilityMeasure_of_finite ?_ ?_
  · simp [Real.volume_Icc]
    linarith
  · simp [Real.volume_Icc]

/-- The mean over the uniform law is the normalised interval integral. -/
theorem integral_uniformLaw {s : ℝ} (hs : 0 < s) (f : ℝ → ℝ) :
    ∫ x, f x ∂uniformLaw s = (2 * s)⁻¹ * ∫ x in (-s)..s, f x := by
  rw [uniformLaw, ProbabilityTheory.cond, integral_smul_measure, Real.volume_Icc, intervalIntegral.integral_of_le (by linarith),
    ← integral_Icc_eq_integral_Ioc]
  rw [ENNReal.toReal_inv, ENNReal.toReal_ofReal (by linarith), smul_eq_mul]
  ring_nf


theorem integral_uniformLaw_id {s : ℝ} (hs : 0 < s) : ∫ x, x ∂uniformLaw s = 0 := by
  rw [integral_uniformLaw hs]
  simp

theorem integral_uniformLaw_sq {s : ℝ} (hs : 0 < s) : ∫ x, x ^ 2 ∂uniformLaw s = s ^ 2 / 3 := by
  rw [integral_uniformLaw hs]
  simp [integral_pow]
  field_simp
  ring


/-- The uniform law on [-√3, √3] is standardised and sub-Gaussian. -/
theorem std_subG_uniform : Std (uniformLaw (√3)) ∧ SubG (uniformLaw (√3)) := by
  have hs : 0 < √3 := by positivity
  have := uniformLaw_prob hs
  have hb : ∀ᵐ x ∂uniformLaw (√3), x ∈ Set.Icc (-√3) (√3) := ae_cond_mem measurableSet_Icc
  exact ⟨⟨this, integrable_pow_of_bounded hb 2, integral_uniformLaw_id hs, by
    rw [integral_uniformLaw_sq hs, Real.sq_sqrt (by norm_num)]
    norm_num⟩, subG_of_bounded hb (integral_uniformLaw_id hs)⟩

/-- The Rademacher law: ±1 with probability 1/2. -/
def rademacher : Measure ℝ := (2⁻¹ : ENNReal) • Measure.dirac 1 + (2⁻¹ : ENNReal) • Measure.dirac (-1)

instance : IsProbabilityMeasure rademacher :=
  ⟨by simp [rademacher, ENNReal.inv_two_add_inv_two]⟩

/-- The Rademacher expectation is the average of f at ±1. -/
theorem integral_rademacher (f : ℝ → ℝ) :
    ∫ x, f x ∂rademacher = (f 1 + f (-1)) / 2 := by
  have h1 : Integrable f (Measure.dirac 1) := integrable_dirac enorm_lt_top
  have h2 : Integrable f (Measure.dirac (-1)) := integrable_dirac enorm_lt_top
  rw [rademacher, integral_add_measure (h1.smul_measure (by simp)) (h2.smul_measure (by simp)),
    integral_smul_measure, integral_smul_measure, integral_dirac, integral_dirac]
  simp
  ring

theorem rademacher_ae : ∀ᵐ x ∂rademacher, x ∈ Set.Icc (-1 : ℝ) 1 := by
  simp [rademacher, ae_iff]


/-- The Rademacher law is standardised and sub-Gaussian. -/
theorem std_subG_rademacher : Std rademacher ∧ SubG rademacher :=
  have hmean : ∫ x, x ∂rademacher = 0 := by
    rw [integral_rademacher _]
    norm_num
  ⟨⟨inferInstance, integrable_pow_of_bounded rademacher_ae 2, hmean, by
    rw [integral_rademacher (fun x => x ^ 2)]
    norm_num⟩, subG_of_bounded rademacher_ae hmean⟩

/-! ### Truncated Gaussian -/

/-- A sign-symmetric law has mean 0. -/
theorem integral_eq_zero_of_map_neg {ρ : Measure ℝ} (h : ρ.map (fun x => -x) = ρ) : ∫ x, x ∂ρ = 0 := by
  have : ∫ x, x ∂ρ = -∫ x, x ∂ρ := by
    conv_lhs => rw [← h, integral_map (by fun_prop) (by fun_prop)]
    exact integral_neg _
  linarith

/-- Conditioning a sign-symmetric law on a sign-symmetric set keeps it sign-symmetric. -/
theorem cond_map_neg {μ : Measure ℝ} {S : Set ℝ} (hμ : μ.map (fun x => -x) = μ) (hS : MeasurableSet S)
    (hSn : (fun x => -x) ⁻¹' S = S) : (ProbabilityTheory.cond μ S).map (fun x => -x) = ProbabilityTheory.cond μ S := by
  have := Measure.restrict_map (μ := μ) (by fun_prop : Measurable fun x : ℝ => -x) hS
  rw [hμ, hSn] at this
  rw [ProbabilityTheory.cond, Measure.map_smul, ← this]
  fun_prop


/-- The standard normal conditioned on [-a, a]. -/
abbrev truncGaussRaw (a : ℝ) : Measure ℝ := ProbabilityTheory.cond (gaussianReal 0 1) (Set.Icc (-a) a)

/-- The truncated Gaussian standardised to variance 1 (`std_map_div_sqrt`). -/
abbrev truncGauss (a : ℝ) : Measure ℝ := (truncGaussRaw a).map (· / √(∫ x, x ^ 2 ∂truncGaussRaw a))

theorem truncGaussRaw_prob {a : ℝ} (ha : 0 < a) : IsProbabilityMeasure (truncGaussRaw a) := by
  refine cond_isProbabilityMeasure ?_
  intro h
  have := gaussianReal_absolutelyContinuous' 0 (one_ne_zero (α := NNReal)) h
  simp [Real.volume_Icc] at this
  linarith

theorem truncGaussRaw_singleton (a x : ℝ) : truncGaussRaw a {x} = 0 :=
  (cond_absolutelyContinuous.trans (gaussianReal_absolutelyContinuous 0 one_ne_zero)) Real.volume_singleton

theorem truncGaussRaw_sq_pos {a : ℝ} (ha : 0 < a) : 0 < ∫ x, x ^ 2 ∂truncGaussRaw a := by
  have := truncGaussRaw_prob ha
  have hb : ∀ᵐ x ∂truncGaussRaw a, x ∈ Set.Icc (-a) a := ae_cond_mem measurableSet_Icc
  rw [integral_pos_iff_support_of_nonneg (fun x => sq_nonneg x) (integrable_pow_of_bounded hb 2)]
  have : Function.support (fun x : ℝ => x ^ 2) = {0}ᶜ := by
    ext x
    simp
  rw [this, prob_compl_eq_one_sub₀ (measurableSet_singleton 0).nullMeasurableSet, truncGaussRaw_singleton, tsub_zero]
  exact one_pos

theorem integral_truncGaussRaw {a : ℝ} : ∫ x, x ∂truncGaussRaw a = 0 :=
  integral_eq_zero_of_map_neg (cond_map_neg (by simpa using gaussianReal_map_neg (μ := 0) (v := 1))
    measurableSet_Icc (by simp))

/-- The standardised truncated Gaussian is standardised and sub-Gaussian, for every truncation level a > 0. -/
theorem std_subG_truncGauss {a : ℝ} (ha : 0 < a) : Std (truncGauss a) ∧ SubG (truncGauss a) := by
  have := truncGaussRaw_prob ha
  have hb : ∀ᵐ x ∂truncGaussRaw a, x ∈ Set.Icc (-a) a := ae_cond_mem measurableSet_Icc
  exact ⟨std_map_div_sqrt hb integral_truncGaussRaw (truncGaussRaw_sq_pos ha),
    subG_map_div_sqrt hb integral_truncGaussRaw⟩

end TensorEngine.Programs.Univ

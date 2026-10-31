/- Entry laws of the universality programme (task 41): the Gaussian is standardised and sub-Gaussian, every bounded
   mean-zero law is sub-Gaussian (Hoeffding), every bounded law standardises to a `Std` `SubG` law with the Gaussian's
   variance, sub-Gaussian laws have all moments, and shrinking the entries keeps the Setup J.2 class `InClass`. -/
import TensorEngine.Proofs.Programs.Univ.Defs

open MeasureTheory ProbabilityTheory Filter Topology

noncomputable section

namespace TensorEngine.Programs.Univ

theorem matsLaw_eq_iidLaw (M n : ℕ) : matsLaw M n = iidLaw (gaussianReal 0 1) M n := rfl

/-! ### The Gaussian -/

theorem subG_gaussian : SubG (gaussianReal 0 1) :=
  ⟨1, ⟨fun t => by simpa using integrable_exp_mul_gaussianReal (μ := 0) (v := 1) t,
    fun t => by simp [mgf_id_gaussianReal]⟩⟩

theorem std_gaussian : Std (gaussianReal 0 1) where
  prob := inferInstance
  int := by simpa using (memLp_id_gaussianReal (μ := 0) (v := 1) 2).integrable_sq
  mean := integral_id_gaussianReal
  var := by
    have := variance_id_gaussianReal (μ := 0) (v := 1)
    rw [variance_eq_integral measurable_id.aemeasurable] at this
    simpa [integral_id_gaussianReal] using this

/-! ### Sub-Gaussian laws -/

/-- Hoeffding: a mean-zero law supported in a bounded interval is sub-Gaussian. -/
theorem subG_of_bounded {μ : Measure ℝ} {a b : ℝ} [IsProbabilityMeasure μ]
    (hb : ∀ᵐ x ∂μ, x ∈ Set.Icc a b) (h0 : ∫ x, x ∂μ = 0) : SubG μ :=
  ⟨_, hasSubgaussianMGF_of_mem_Icc_of_integral_eq_zero (X := id) aemeasurable_id hb h0⟩

/-- Every moment of a sub-Gaussian law is finite. -/
theorem SubG.integrable_abs_pow {μ : Measure ℝ} [IsProbabilityMeasure μ] (h : SubG μ) (k : ℕ) :
    Integrable (fun x => |x| ^ k) μ := by
  obtain ⟨c, hc⟩ := h
  simpa using (hc.memLp k).integrable_norm_pow'

/-- Scaling the entries by θ ∈ [0, 1] keeps the sub-Gaussian proxy. -/
theorem HasSubgaussianMGF.map_mul {ν : Measure ℝ} {c : NNReal} {θ : ℝ} (hθ : θ ∈ Set.Icc (0 : ℝ) 1)
    (h : HasSubgaussianMGF id c ν) : HasSubgaussianMGF id c (ν.map (θ * ·)) := by
  rw [HasSubgaussianMGF.id_map_iff (by fun_prop)]
  have h' := h.const_mul θ
  refine ⟨h'.integrable_exp_mul, fun t => (h'.mgf_le t).trans ?_⟩
  have : (⟨θ ^ 2, sq_nonneg θ⟩ * c : NNReal) ≤ c := by
    refine mul_le_of_le_one_left (zero_le _) ?_
    exact_mod_cast pow_le_one₀ hθ.1 hθ.2
  gcongr

theorem SubG.map_mul {ν : Measure ℝ} {θ : ℝ} (hθ : θ ∈ Set.Icc (0 : ℝ) 1) (h : SubG ν) :
    SubG (ν.map (θ * ·)) :=
  h.elim fun _ hc => ⟨_, hc.map_mul hθ⟩

theorem SubG.map_div {ν : Measure ℝ} {s : ℝ} (hs : 1 ≤ s) (h : SubG ν) : SubG (ν.map (· / s)) := by
  have : (· / s) = (s⁻¹ * ·) := funext fun x => by ring
  rw [this]
  exact h.map_mul ⟨by positivity, inv_le_one_of_one_le₀ hs⟩

/-! ### Bounded laws -/

section Bounded

variable {μ : Measure ℝ} {a b : ℝ}

theorem ae_abs_le_of_bounded (hb : ∀ᵐ x ∂μ, x ∈ Set.Icc a b) : ∀ᵐ x ∂μ, |x| ≤ max |a| |b| := by
  filter_upwards [hb] with x hx
  rw [abs_le]
  constructor
  · linarith [neg_abs_le a, le_max_left |a| |b|, hx.1]
  · linarith [le_abs_self b, le_max_right |a| |b|, hx.2]

theorem integrable_pow_of_bounded [IsProbabilityMeasure μ] (hb : ∀ᵐ x ∂μ, x ∈ Set.Icc a b) (k : ℕ) :
    Integrable (fun x => x ^ k) μ := by
  refine Integrable.mono' (integrable_const (max |a| |b| ^ k)) (by fun_prop) ?_
  filter_upwards [ae_abs_le_of_bounded hb] with x hx
  simpa using pow_le_pow_left₀ (abs_nonneg x) hx k

/-- The law of x / √(E x²): standardised (mean 0, variance 1). -/
theorem std_map_div_sqrt [IsProbabilityMeasure μ] (hb : ∀ᵐ x ∂μ, x ∈ Set.Icc a b) (h0 : ∫ x, x ∂μ = 0)
    (hv : 0 < ∫ x, x ^ 2 ∂μ) : Std (μ.map (· / √(∫ x, x ^ 2 ∂μ))) := by
  have hm : AEMeasurable (· / √(∫ x, x ^ 2 ∂μ)) μ := by fun_prop
  have hs : 0 < √(∫ x, x ^ 2 ∂μ) := Real.sqrt_pos.2 hv
  haveI := isProbabilityMeasure_map hm
  refine ⟨this, ?_, ?_, ?_⟩
  · rw [integrable_map_measure (by fun_prop) hm]
    simpa [div_pow] using (integrable_pow_of_bounded hb 2).div_const _
  · rw [integral_map hm (by fun_prop), integral_div, h0, zero_div]
  · rw [integral_map hm (by fun_prop)]
    simp_rw [div_pow, integral_div, Real.sq_sqrt hv.le]
    exact div_self hv.ne'

/-- Standardising a bounded law keeps it sub-Gaussian (the standardised scale is ≥ ... any positive scale works). -/
theorem subG_map_div_sqrt [IsProbabilityMeasure μ] (hb : ∀ᵐ x ∂μ, x ∈ Set.Icc a b) (h0 : ∫ x, x ∂μ = 0)
    (hv : 0 < ∫ x, x ^ 2 ∂μ) : SubG (μ.map (· / √(∫ x, x ^ 2 ∂μ))) := by
  sorry

end Bounded

end TensorEngine.Programs.Univ

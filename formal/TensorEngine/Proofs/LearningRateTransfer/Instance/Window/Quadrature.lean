import Mathlib.Analysis.Complex.ExponentialBounds
import TensorEngine.Proofs.ErfBridge.Total
import TensorEngine.Proofs.LearningRateTransfer.Instance.Window.Basic

/-! Quadrature inputs of the order-one window certificate: the Gaussian tail beyond 8 (`gaussian_tail`) and the
regularity of every integrand the certificate integrates (`integrand_regular`). -/

open MeasureTheory ProbabilityTheory Set
open TensorEngine.Ops TensorEngine.Gelu

noncomputable section

namespace TensorEngine.LearningRateTransfer.Instance.Window

/-! ### The Gaussian tail -/

lemma gaussianPDFReal_eq_normPdf : gaussianPDFReal 0 1 = normPdf :=
  funext fun x => (normPdf_eq_gaussianPDFReal x).symm

/-- φ(x) → 0 at +∞. -/
lemma tendsto_normPdf : Filter.Tendsto normPdf Filter.atTop (nhds 0) := by
  have h : Filter.Tendsto (fun x : ℝ => -x ^ 2 / 2) Filter.atTop Filter.atBot := by
    have := Filter.tendsto_neg_atTop_atBot.comp
      (Filter.Tendsto.atTop_div_const (r := 2) (by norm_num) (Filter.tendsto_pow_atTop (α := ℝ) two_ne_zero))
    simpa [Function.comp_def, neg_div] using this
  have := (Real.tendsto_exp_atBot.comp h).const_mul (Real.sqrt (2 * Real.pi))⁻¹
  rwa [mul_zero] at this

/-- Mills' ratio in integral form: ∫_{R}^∞ x φ(x) dx = φ(R) for R ≥ 0, with the integrand integrable. -/
lemma integral_mul_normPdf_Ioi {R : ℝ} (hR : 0 ≤ R) :
    IntegrableOn (fun x => x * normPdf x) (Ioi R) ∧ ∫ x in Ioi R, x * normPdf x = normPdf R := by
  have hd : ∀ x ∈ Ici R, HasDerivAt (fun y => -normPdf y) (x * normPdf x) x := fun x _ => by
    have h := (gaussian_density_deriv x).neg
    rw [gaussianPDFReal_eq_normPdf] at h
    exact h.congr_deriv (by ring)
  have hpos : ∀ x ∈ Ioi R, 0 ≤ x * normPdf x := fun x hx =>
    mul_nonneg (hR.trans (le_of_lt hx)) (normPdf_nonneg x)
  have ht : Filter.Tendsto (fun y => -normPdf y) Filter.atTop (nhds 0) := by
    simpa using tendsto_normPdf.neg
  refine ⟨integrableOn_Ioi_deriv_of_nonneg' hd hpos ht, ?_⟩
  rw [integral_Ioi_of_hasDerivAt_of_nonneg' hd hpos ht]
  simp

/-- The numeric tail constant: 8 φ(8) ≤ 2^−44 (8 φ(8) ≈ 4.04·10⁻¹⁴). -/
lemma normPdf_eight_le : 8 * normPdf 8 ≤ 2 ^ (-44 : ℤ) := by
  have hexp : (2 : ℝ) ^ 46 ≤ Real.exp 32 := by
    have h1 : (2718 / 1000 : ℝ) ≤ Real.exp 1 := by
      have := Real.exp_one_gt_d9
      norm_num at this ⊢
      linarith
    calc (2 : ℝ) ^ 46 ≤ (2718 / 1000) ^ 32 := by norm_num
      _ ≤ Real.exp 1 ^ 32 := pow_le_pow_left₀ (by norm_num) h1 32
      _ = Real.exp 32 := by
        rw [← Real.exp_nat_mul]
        norm_num
  have hinv : Real.exp (-8 ^ 2 / 2) ≤ 1 / 2 ^ 46 := by
    rw [show (-8 ^ 2 / 2 : ℝ) = -32 by norm_num, Real.exp_neg, inv_eq_one_div]
    exact one_div_le_one_div_of_le (by positivity) hexp
  have hs : (Real.sqrt (2 * Real.pi))⁻¹ ≤ 2 / 5 := by
    rw [inv_le_comm₀ (by positivity) (by norm_num)]
    simpa using sqrt_two_pi_ge
  unfold normPdf
  calc 8 * ((Real.sqrt (2 * Real.pi))⁻¹ * Real.exp (-8 ^ 2 / 2)) ≤ 8 * (2 / 5 * (1 / 2 ^ 46)) := by
        gcongr
    _ ≤ 2 ^ (-44 : ℤ) := by norm_num

/-- The Gaussian tail (§4.3): an even continuous integrand bounded by 32 loses at most 2^−40 outside [−8, 8]. -/
theorem gaussian_tail : GaussianTail := by
  intro g hc he hb
  rw [integral_gaussianReal_eq_integral_smul one_ne_zero]
  simp only [smul_eq_mul, gaussianPDFReal_eq_normPdf]
  have hI : Integrable (fun x => normPdf x * g x) :=
    ((integrable_normPdf.const_mul 32)).mono' (continuous_normPdf.mul hc).aestronglyMeasurable
      (Filter.Eventually.of_forall fun x => by
        rw [Real.norm_eq_abs, abs_mul, abs_of_nonneg (normPdf_nonneg x)]
        nlinarith [hb x, normPdf_nonneg x])
  have hev : ∀ x, normPdf (-x) * g (-x) = normPdf x * g x := fun x => by rw [he, normPdf_neg]
  have hneg : ∫ x in Iic (0 : ℝ), normPdf x * g x = ∫ x in Ioi (0 : ℝ), normPdf x * g x := by
    simpa [hev] using integral_comp_neg_Iic (0 : ℝ) (fun x => normPdf x * g x)
  have hall : ∫ x, normPdf x * g x = 2 * ∫ x in Ioi (0 : ℝ), normPdf x * g x := by
    rw [← integral_add_compl measurableSet_Iic hI, compl_Iic, hneg]
    ring
  have hsplit : ∫ x in Ioi (0 : ℝ), normPdf x * g x =
      (∫ x in (0 : ℝ)..8, g x * normPdf x) + ∫ x in Ioi (8 : ℝ), normPdf x * g x := by
    rw [← Ioc_union_Ioi_eq_Ioi (by norm_num : (0 : ℝ) ≤ 8),
      setIntegral_union Ioc_disjoint_Ioi_same measurableSet_Ioi hI.integrableOn hI.integrableOn,
      intervalIntegral.integral_of_le (by norm_num)]
    simp_rw [mul_comm (g _)]
  have hm := integral_mul_normPdf_Ioi (R := 8) (by norm_num)
  have htail : |∫ x in Ioi (8 : ℝ), normPdf x * g x| ≤ 4 * normPdf 8 := by
    calc |∫ x in Ioi (8 : ℝ), normPdf x * g x| = ‖∫ x in Ioi (8 : ℝ), normPdf x * g x‖ := rfl
      _ ≤ ∫ x in Ioi (8 : ℝ), ‖normPdf x * g x‖ := norm_integral_le_integral_norm _
      _ ≤ ∫ x in Ioi (8 : ℝ), 4 * (x * normPdf x) :=
        setIntegral_mono_on hI.norm.integrableOn (hm.1.const_mul 4) measurableSet_Ioi fun x hx => by
          have hx8 : (8 : ℝ) < x := hx
          rw [Real.norm_eq_abs, abs_mul, abs_of_nonneg (normPdf_nonneg x)]
          nlinarith [hb x, normPdf_nonneg x, abs_nonneg (g x)]
      _ = 4 * normPdf 8 := by rw [integral_const_mul, hm.2]
  rw [hall, hsplit]
  have h2 : 2 * ((∫ x in (0 : ℝ)..8, g x * normPdf x) + ∫ x in Ioi (8 : ℝ), normPdf x * g x) -
      2 * ∫ x in (0 : ℝ)..8, g x * normPdf x = 2 * ∫ x in Ioi (8 : ℝ), normPdf x * g x := by ring
  rw [h2, abs_mul, abs_two]
  linarith [normPdf_eight_le, show (2 : ℝ) ^ (-44 : ℤ) ≤ 2 ^ (-40 : ℤ) by norm_num]

/-! ### Regularity of the integrands -/

/-- The mixture coefficient a_j = 2 w_j κ_j / √π. -/
private def coef (j : Fin 3) : ℝ := 2 * (mixW j : ℝ) * mixK j / Real.sqrt Real.pi

private lemma coef_nonneg (j : Fin 3) : 0 ≤ coef j :=
  div_nonneg (mul_nonneg (mul_nonneg two_pos.le (mix_facts.1 j).le) (mixK_pos j).le) (Real.sqrt_nonneg _)

/-- Σ a_j κ_j^k ≤ 3/2 for k ≤ 2 (the exact values are about 1). -/
private lemma sum_coef_le (k : ℕ) (hk : k ≤ 2) : ∑ j, coef j * (mixK j : ℝ) ^ k ≤ 3 / 2 := by
  have h : ∑ j, coef j * (1 * (mixK j : ℝ) ^ k) ≤ 2 * 1 / Real.sqrt Real.pi := by
    refine mix_sum_le zero_le_one ?_
    interval_cases k
    · simpa using mix_facts.2.2.2.1
    · simpa using mix_facts.2.2.2.2.1
    · simpa using mix_facts.2.2.2.2.2
  have hπ := sqrt_pi_gt
  calc ∑ j, coef j * (mixK j : ℝ) ^ k = ∑ j, coef j * (1 * (mixK j : ℝ) ^ k) := by simp
    _ ≤ 2 * 1 / Real.sqrt Real.pi := h
    _ ≤ 3 / 2 := by
        rw [div_le_iff₀ (by linarith)]
        linarith

private lemma abs_mul_exp_le (t : ℝ) : |t * Real.exp (-t ^ 2)| ≤ 1 / 2 := by
  have h := abs_two_mul_exp_le t
  rw [abs_mul, abs_two] at h
  rw [abs_mul, abs_of_pos (Real.exp_pos _)]
  linarith

private lemma abs_two_sq_sub_one_mul_exp_le (t : ℝ) : |(2 * t ^ 2 - 1) * Real.exp (-t ^ 2)| ≤ 1 := by
  have hu : 0 ≤ t ^ 2 := sq_nonneg t
  have he : Real.exp (-t ^ 2) ≤ 1 := Real.exp_le_one_iff.mpr (by linarith)
  have hq := Real.quadratic_le_exp_of_nonneg hu
  have hpos := Real.exp_pos (-t ^ 2)
  have hmul : t ^ 2 * Real.exp (-t ^ 2) ≤ 1 / 2 := by
    have : Real.exp (-t ^ 2) * Real.exp (t ^ 2) = 1 := by
      rw [← Real.exp_add]
      simp
    nlinarith [sq_nonneg (t ^ 2 - 1)]
  rw [abs_le]
  constructor <;> nlinarith

private lemma one_le_sqrt_mixR {v : ℝ} (hv : 0 ≤ v) (j : Fin 3) : 1 ≤ Real.sqrt (mixR j v) :=
  Real.one_le_sqrt.mpr (mixR_ge_one hv j)

private lemma gj_nonneg_le {c κ μ ρ r : ℝ} (hc : 0 ≤ c) (hρ : 1 ≤ ρ) (hr : ρ ^ 2 = r) :
    0 ≤ c / ρ * Real.exp (-(κ ^ 2 * μ ^ 2 / r)) ∧ c / ρ * Real.exp (-(κ ^ 2 * μ ^ 2 / r)) ≤ c := by
  have hρ0 : 0 < ρ := by linarith
  have he : Real.exp (-(κ ^ 2 * μ ^ 2 / r)) ≤ 1 := by
    refine Real.exp_le_one_iff.mpr ?_
    rw [← hr]
    have : 0 ≤ κ ^ 2 * μ ^ 2 / ρ ^ 2 := by positivity
    linarith
  refine ⟨by positivity, ?_⟩
  calc c / ρ * Real.exp (-(κ ^ 2 * μ ^ 2 / r)) ≤ c / ρ * 1 := by gcongr
    _ ≤ c := by
        rw [mul_one]
        exact div_le_self hc hρ

private lemma gj_mul_le {c κ μ ρ r : ℝ} (hc : 0 ≤ c) (hκ : 0 < κ) (hρ : 1 ≤ ρ) (hr : ρ ^ 2 = r) :
    |c / ρ * Real.exp (-(κ ^ 2 * μ ^ 2 / r)) * (κ ^ 2 * μ / r)| ≤ c * κ / 2 := by
  subst hr
  have hρ0 : 0 < ρ := by linarith
  have e : c / ρ * Real.exp (-(κ ^ 2 * μ ^ 2 / ρ ^ 2)) * (κ ^ 2 * μ / ρ ^ 2) =
      c * κ / ρ ^ 2 * ((κ * μ / ρ) * Real.exp (-(κ * μ / ρ) ^ 2)) := by
    rw [div_pow, mul_pow]
    field_simp
  rw [e, abs_mul, abs_of_nonneg (by positivity)]
  have h1 : c * κ / ρ ^ 2 ≤ c * κ := div_le_self (by positivity) (by nlinarith)
  calc c * κ / ρ ^ 2 * |κ * μ / ρ * Real.exp (-(κ * μ / ρ) ^ 2)|
      ≤ c * κ * (1 / 2) := mul_le_mul h1 (abs_mul_exp_le _) (abs_nonneg _) (by positivity)
    _ = c * κ / 2 := by ring

private lemma gj_sq_le {c κ μ ρ r : ℝ} (hc : 0 ≤ c) (hκ : 0 < κ) (hρ : 1 ≤ ρ) (hr : ρ ^ 2 = r) :
    |c / ρ * Real.exp (-(κ ^ 2 * μ ^ 2 / r)) * (2 * κ ^ 4 * μ ^ 2 / r ^ 2 - κ ^ 2 / r)| ≤ c * κ ^ 2 := by
  subst hr
  have hρ0 : 0 < ρ := by linarith
  have e : c / ρ * Real.exp (-(κ ^ 2 * μ ^ 2 / ρ ^ 2)) * (2 * κ ^ 4 * μ ^ 2 / (ρ ^ 2) ^ 2 - κ ^ 2 / ρ ^ 2) =
      c * κ ^ 2 / ρ ^ 3 * ((2 * (κ * μ / ρ) ^ 2 - 1) * Real.exp (-(κ * μ / ρ) ^ 2)) := by
    rw [div_pow, mul_pow]
    field_simp
  rw [e, abs_mul, abs_of_nonneg (by positivity)]
  have h1 : c * κ ^ 2 / ρ ^ 3 ≤ c * κ ^ 2 := div_le_self (by positivity) (one_le_pow₀ hρ)
  calc c * κ ^ 2 / ρ ^ 3 * |(2 * (κ * μ / ρ) ^ 2 - 1) * Real.exp (-(κ * μ / ρ) ^ 2)|
      ≤ c * κ ^ 2 * 1 := mul_le_mul h1 (abs_two_sq_sub_one_mul_exp_le _) (abs_nonneg _) (by positivity)
    _ = c * κ ^ 2 := mul_one _

private lemma sq_sqrt_mixR {v : ℝ} (hv : 0 ≤ v) (j : Fin 3) : Real.sqrt (mixR j v) ^ 2 = mixR j v :=
  Real.sq_sqrt (by linarith [mixR_ge_one hv j])

private lemma mixGj_nonneg_le {v : ℝ} (hv : 0 ≤ v) (j : Fin 3) (μ : ℝ) :
    0 ≤ mixGj j μ v ∧ mixGj j μ v ≤ coef j :=
  gj_nonneg_le (coef_nonneg j) (one_le_sqrt_mixR hv j) (sq_sqrt_mixR hv j)

private lemma abs_mixG_le {v : ℝ} (hv : 0 ≤ v) (μ : ℝ) : |mixG μ v| ≤ 3 / 2 := by
  calc |mixG μ v| ≤ ∑ j, |mixGj j μ v| := Finset.abs_sum_le_sum_abs _ _
    _ ≤ ∑ j, coef j * (mixK j : ℝ) ^ 0 := Finset.sum_le_sum fun j _ => by
        rw [abs_of_nonneg (mixGj_nonneg_le hv j μ).1, pow_zero, mul_one]
        exact (mixGj_nonneg_le hv j μ).2
    _ ≤ 3 / 2 := sum_coef_le 0 (by norm_num)

private lemma abs_mixMv_le {v : ℝ} (hv : 0 ≤ v) (μ : ℝ) : |mixMv μ v| ≤ 3 / 4 := by
  have h : ∑ j, coef j * (mixK j : ℝ) ^ 1 ≤ 3 / 2 := sum_coef_le 1 (by norm_num)
  unfold mixMv
  rw [abs_neg]
  calc |∑ j, mixGj j μ v * ((mixK j : ℝ) ^ 2 * μ / mixR j v)|
      ≤ ∑ j, |mixGj j μ v * ((mixK j : ℝ) ^ 2 * μ / mixR j v)| := Finset.abs_sum_le_sum_abs _ _
    _ ≤ ∑ j, coef j * (mixK j : ℝ) ^ 1 / 2 := Finset.sum_le_sum fun j _ => by
        rw [pow_one]
        exact gj_mul_le (coef_nonneg j) (mixK_pos j) (one_le_sqrt_mixR hv j) (sq_sqrt_mixR hv j)
    _ ≤ 3 / 4 := by
        rw [← Finset.sum_div]
        linarith

private lemma abs_mixGv_le {v : ℝ} (hv : 0 ≤ v) (μ : ℝ) : |mixGv μ v| ≤ 3 / 2 := by
  calc |mixGv μ v| ≤ ∑ j, |mixGj j μ v *
        (2 * (mixK j : ℝ) ^ 4 * μ ^ 2 / mixR j v ^ 2 - (mixK j : ℝ) ^ 2 / mixR j v)| :=
        Finset.abs_sum_le_sum_abs _ _
    _ ≤ ∑ j, coef j * (mixK j : ℝ) ^ 2 := Finset.sum_le_sum fun j _ =>
        gj_sq_le (coef_nonneg j) (mixK_pos j) (one_le_sqrt_mixR hv j) (sq_sqrt_mixR hv j)
    _ ≤ 3 / 2 := sum_coef_le 2 (by norm_num)

lemma abs_mixM_le (μ v : ℝ) : |mixM μ v| ≤ 1 := by
  calc |mixM μ v| ≤ ∑ j, |(mixW j : ℝ) * ScalarErf.erf ((mixK j : ℝ) * μ / Real.sqrt (mixR j v))| :=
        Finset.abs_sum_le_sum_abs _ _
    _ ≤ ∑ j, (mixW j : ℝ) := Finset.sum_le_sum fun j _ => by
        rw [abs_mul, abs_of_nonneg (mix_facts.1 j).le]
        exact mul_le_of_le_one_right (mix_facts.1 j).le (Core.Interval.abs_erf_le_one _)
    _ = 1 := mix_facts.2.2.1

lemma mixG_neg (μ v : ℝ) : mixG (-μ) v = mixG μ v := by
  simp [mixG, mixGj]

lemma mixGv_neg (μ v : ℝ) : mixGv (-μ) v = mixGv μ v := by
  simp [mixGv, mixGj]

lemma mixM_neg (μ v : ℝ) : mixM (-μ) v = -mixM μ v := by
  simp [mixM, ErfBridge.erf_neg, neg_div, Finset.sum_neg_distrib]

lemma mixMv_neg (μ v : ℝ) : mixMv (-μ) v = -mixMv μ v := by
  simp [mixMv, mixGj, neg_div, Finset.sum_neg_distrib]

section Continuity

variable {α : Type*} [TopologicalSpace α] {μ v : α → ℝ} (hμ : Continuous μ) (hv : Continuous v)
  (h0 : ∀ x, 0 ≤ v x) (j : Fin 3)

include hv in
lemma continuous_mixR : Continuous fun x => mixR j (v x) := by
  unfold mixR
  fun_prop

include hv in
lemma continuous_sqrt_mixR : Continuous fun x => Real.sqrt (mixR j (v x)) :=
  Real.continuous_sqrt.comp (continuous_mixR hv j)

include hμ hv h0 in
lemma continuous_mixGj : Continuous fun x => mixGj j (μ x) (v x) := by
  unfold mixGj
  exact (continuous_const.div (continuous_sqrt_mixR hv j) fun x =>
      (Real.sqrt_pos.mpr (by linarith [mixR_ge_one (h0 x) j])).ne').mul
    (Real.continuous_exp.comp ((continuous_const.mul (hμ.pow 2)).div (continuous_mixR hv j) fun x =>
      (by linarith [mixR_ge_one (h0 x) j] : (0 : ℝ) < mixR j (v x)).ne').neg)

include hμ hv h0 in
lemma continuous_mixG : Continuous fun x => mixG (μ x) (v x) :=
  continuous_finsetSum _ fun j _ => continuous_mixGj hμ hv h0 j

include hμ hv h0 in
lemma continuous_mixM : Continuous fun x => mixM (μ x) (v x) :=
  continuous_finsetSum _ fun j _ => continuous_const.mul (Core.Interval.continuous_erf.comp
    ((continuous_const.mul hμ).div (continuous_sqrt_mixR hv j) fun x =>
      (Real.sqrt_pos.mpr (by linarith [mixR_ge_one (h0 x) j])).ne'))

include hμ hv h0 in
lemma continuous_mixMv : Continuous fun x => mixMv (μ x) (v x) :=
  (continuous_finsetSum _ fun j _ => (continuous_mixGj hμ hv h0 j).mul
    ((continuous_const.mul hμ).div (continuous_mixR hv j) fun x =>
      (by linarith [mixR_ge_one (h0 x) j] : (0 : ℝ) < mixR j (v x)).ne')).neg

include hμ hv h0 in
lemma continuous_mixGv : Continuous fun x => mixGv (μ x) (v x) :=
  continuous_finsetSum _ fun j _ => (continuous_mixGj hμ hv h0 j).mul
    ((((continuous_const.mul (hμ.pow 2)).div ((continuous_mixR hv j).pow 2) fun x =>
        (pow_pos (mixR_pos j (h0 x)) 2).ne')).sub
      (continuous_const.div (continuous_mixR hv j) fun x =>
        (by linarith [mixR_ge_one (h0 x) j] : (0 : ℝ) < mixR j (v x)).ne'))

end Continuity

private lemma abs_sq_d_le (x : ℝ) : |d x ^ 2| ≤ 1 := by
  rw [abs_pow]
  exact pow_le_one₀ (abs_nonneg _) (abs_d_le x)

private lemma continuous_innerV (b s : ℝ) : Continuous (innerV b s) := by
  unfold innerV
  have := continuous_d
  fun_prop

private lemma continuous_innerV' (b s : ℝ) : Continuous (innerV' b s) := by
  unfold innerV'
  have := continuous_d
  fun_prop

private lemma innerV_neg (b s u : ℝ) : innerV b s (-u) = innerV b s u := by
  simp [innerV, d_neg]

private lemma innerV'_neg (b s u : ℝ) : innerV' b s (-u) = innerV' b s u := by
  simp [innerV', d_neg]

private lemma abs_innerV'_le {b s : ℝ} (hb0 : 0 ≤ b) (hb1 : b ≤ 1) (hs : |s| ≤ 5) (u : ℝ) :
    |innerV' b s u| ≤ 10 := by
  have h2b : |2 * b| ≤ 2 := by
    rw [abs_of_nonneg (by linarith)]
    linarith
  have := abs_mul_le_mul (abs_mul_le_mul h2b hs) (abs_sq_d_le u)
  unfold innerV'
  linarith

/-- Every integrand the certificate integrates is `Regular` on the parameter region it is evaluated on. -/
theorem integrand_regular : IntegrandRegular := by
  refine ⟨⟨continuous_tanh'.pow 2, fun u => by simp [Real.tanh_neg], fun u => ?_⟩, fun p => ⟨?_, ?_, ?_⟩, ?_,
    ?_⟩
  · rw [abs_of_nonneg (sq_nonneg _)]
    linarith [(Real.tanh_sq_lt_one u).le]
  · exact (continuous_d.comp (continuous_const.mul continuous_id)).pow 2
  · intro z
    simp [mul_neg, d_neg]
  · intro z
    exact (abs_sq_d_le _).trans (by norm_num)
  · intro b s hb0 hb1 hs
    have hv := continuous_innerV b s
    have h0 := innerV_nonneg hb0 s
    have hM := continuous_mixM continuous_id hv h0
    have hG := continuous_mixG continuous_id hv h0
    have hMv := continuous_mixMv continuous_id hv h0
    have hGv := continuous_mixGv continuous_id hv h0
    have hi := abs_innerV'_le hb0 hb1 hs
    refine ⟨⟨continuous_tanh'.mul hM, fun u => ?_, fun u => ?_⟩, ⟨hG, fun u => ?_, fun u => ?_⟩,
      ⟨continuous_d.mul hG, fun u => ?_, fun u => ?_⟩,
      ⟨(continuous_tanh'.mul hMv).mul (continuous_innerV' b s), fun u => ?_, fun u => ?_⟩,
      ⟨(hGv.mul (continuous_innerV' b s)).neg, fun u => ?_, fun u => ?_⟩,
      ⟨(continuous_d.mul hGv).mul (continuous_innerV' b s), fun u => ?_, fun u => ?_⟩⟩
    · simp [cInt, innerV_neg, mixM_neg, Real.tanh_neg]
    · exact (abs_mul_le_mul ((Real.abs_tanh_lt_one _).le) (abs_mixM_le _ _)).trans (by norm_num)
    · simp [qInt, innerV_neg, mixG_neg]
    · exact (abs_mixG_le (h0 u) u).trans (by norm_num)
    · simp [dInt, innerV_neg, mixG_neg, d_neg]
    · exact (abs_mul_le_mul (abs_d_le u) (abs_mixG_le (h0 u) u)).trans (by norm_num)
    · simp [cInt', innerV_neg, innerV'_neg, mixMv_neg, Real.tanh_neg]
    · exact (abs_mul_le_mul (abs_mul_le_mul (Real.abs_tanh_lt_one _).le (abs_mixMv_le (h0 u) u)) (hi u)).trans
        (by norm_num)
    · simp [qInt', innerV_neg, innerV'_neg, mixGv_neg]
    · unfold qInt'
      rw [abs_neg]
      exact (abs_mul_le_mul (abs_mixGv_le (h0 u) u) (hi u)).trans (by norm_num)
    · simp [dInt', innerV_neg, innerV'_neg, mixGv_neg, d_neg]
    · exact (abs_mul_le_mul (abs_mul_le_mul (abs_d_le u) (abs_mixGv_le (h0 u) u)) (hi u)).trans (by norm_num)
  · intro s p c dd e hs hc hd0 hd1 he
    have hJ : |s * (c + dd)| ≤ 10 := by
      have : |c + dd| ≤ 2 := by
        calc |c + dd| ≤ |c| + |dd| := abs_add_le _ _
          _ ≤ 2 := by
            rw [abs_of_nonneg hd0]
            linarith
      exact (abs_mul_le_mul hs this).trans (by norm_num)
    have hh : Continuous fun x : ℝ => Real.sqrt p * x := continuous_const.mul continuous_id
    have hμ : Continuous fun x : ℝ => c / p * (Real.sqrt p * x) := continuous_const.mul hh
    have hv : Continuous fun x : ℝ => e + (s * (c + dd)) ^ 2 * d (Real.sqrt p * x) ^ 2 :=
      continuous_const.add (continuous_const.mul ((continuous_d.comp hh).pow 2))
    have h0 : ∀ x : ℝ, 0 ≤ e + (s * (c + dd)) ^ 2 * d (Real.sqrt p * x) ^ 2 := fun x => by positivity
    refine ⟨?_, fun x => ?_, fun x => ?_⟩
    · exact ((continuous_const.mul (continuous_d.comp hh)).mul (continuous_mixG hμ hv h0)).add
        ((continuous_const.mul (continuous_tanh'.comp hh)).mul (continuous_mixM hμ hv h0))
    · simp [outerInt, mul_neg, d_neg, mixG_neg, mixM_neg, Real.tanh_neg]
    · unfold outerInt
      have h1 := abs_mul_le_mul (abs_mul_le_mul hJ (abs_d_le (Real.sqrt p * x)))
        (abs_mixG_le (h0 x) (c / p * (Real.sqrt p * x)))
      have h2 := abs_mul_le_mul (abs_mul_le_mul hs ((Real.abs_tanh_lt_one (Real.sqrt p * x)).le))
        (abs_mixM_le (c / p * (Real.sqrt p * x)) (e + (s * (c + dd)) ^ 2 * d (Real.sqrt p * x) ^ 2))
      refine (abs_add_le _ _).trans ?_
      have e1 : (10 : ℝ) * 1 * (3 / 2) = 15 := by norm_num
      have e2 : (5 : ℝ) * 1 * 1 = 5 := by norm_num
      linarith

end TensorEngine.LearningRateTransfer.Instance.Window

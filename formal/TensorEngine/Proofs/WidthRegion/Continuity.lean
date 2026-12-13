import TensorEngine.Proofs.WidthRegion.Statement
import TensorEngine.Proofs.Limits.Gaussian
import TensorEngine.Proofs.GaussMoments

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

/-- Cauchy-Schwarz for square integrable functions. -/
lemma integral_mul_le_sqrt {μ : Measure ℝ} {f g : ℝ → ℝ} (hf : MemLp f 2 μ) (hg : MemLp g 2 μ) :
    |∫ x, f x * g x ∂μ| ≤ √(∫ x, f x ^ 2 ∂μ) * √(∫ x, g x ^ 2 ∂μ) := by
  have hfa : MemLp (fun x => |f x|) (ENNReal.ofReal 2) μ := by
    rw [show ENNReal.ofReal 2 = 2 by norm_num]
    exact hf.abs
  have hga : MemLp (fun x => |g x|) (ENNReal.ofReal 2) μ := by
    rw [show ENNReal.ofReal 2 = 2 by norm_num]
    exact hg.abs
  have h := integral_mul_le_Lp_mul_Lq_of_nonneg Real.HolderConjugate.two_two
    (Filter.Eventually.of_forall fun x => abs_nonneg (f x))
    (Filter.Eventually.of_forall fun x => abs_nonneg (g x)) hfa hga
  calc |∫ x, f x * g x ∂μ| ≤ ∫ x, |f x * g x| ∂μ := abs_integral_le_integral_abs
    _ = ∫ x, |f x| * |g x| ∂μ := by simp only [abs_mul]
    _ ≤ _ := h
    _ = _ := by
      simp only [Real.rpow_two, sq_abs, one_div]
      rw [Real.sqrt_eq_rpow, Real.sqrt_eq_rpow]
      simp [one_div]


lemma gauss_exp_integrable (α β m : ℝ) (σ2 : ℝ≥0) :
    Integrable (fun x => Real.exp (α * x + β)) (gaussianReal m σ2) := by
  have := (integrable_exp_mul_gaussianReal (μ := m) (v := σ2) α).mul_const (Real.exp β)
  simpa [Real.exp_add] using this

lemma gauss_exp_integral (α β m : ℝ) (σ2 : ℝ≥0) :
    ∫ x, Real.exp (α * x + β) ∂gaussianReal m σ2 = Real.exp (β + α * m + σ2 * α ^ 2 / 2) := by
  have h := congrFun (mgf_fun_id_gaussianReal (μ := m) (v := σ2)) α
  simp only [mgf] at h
  have e : ∀ x : ℝ, Real.exp (α * x + β) = Real.exp (α * x) * Real.exp β := fun x => Real.exp_add _ _
  simp_rw [e]
  rw [integral_mul_const, h, ← Real.exp_add]
  congr 1
  ring

/-- The exponential tilt with φ_{m+δ} = φ_m · tilt. -/
def tilt (m δ : ℝ) (σ2 : ℝ≥0) (x : ℝ) : ℝ :=
  Real.exp (δ / σ2 * x + (-(δ / σ2) * m - δ ^ 2 / (2 * σ2)))

lemma tilt_sq (m δ : ℝ) (σ2 : ℝ≥0) (x : ℝ) :
    tilt m δ σ2 x ^ 2 =
      Real.exp (2 * (δ / σ2) * x + 2 * (-(δ / σ2) * m - δ ^ 2 / (2 * σ2))) := by
  unfold tilt
  rw [sq, ← Real.exp_add]
  congr 1
  ring

lemma measurable_tilt (m δ : ℝ) (σ2 : ℝ≥0) : Measurable (tilt m δ σ2) := by
  unfold tilt
  fun_prop

lemma tilt_integral (m δ : ℝ) {σ2 : ℝ≥0} (hσ : σ2 ≠ 0) : ∫ x, tilt m δ σ2 x ∂gaussianReal m σ2 = 1 := by
  have hσ' : (σ2 : ℝ) ≠ 0 := NNReal.coe_ne_zero.2 hσ
  unfold tilt
  rw [gauss_exp_integral, ← Real.exp_zero]
  congr 1
  field_simp
  ring

lemma tilt_sq_integral (m δ : ℝ) {σ2 : ℝ≥0} (hσ : σ2 ≠ 0) :
    ∫ x, tilt m δ σ2 x ^ 2 ∂gaussianReal m σ2 = Real.exp (δ ^ 2 / σ2) := by
  have hσ' : (σ2 : ℝ) ≠ 0 := NNReal.coe_ne_zero.2 hσ
  simp_rw [tilt_sq]
  rw [gauss_exp_integral]
  congr 1
  field_simp
  ring

lemma tilt_integrable (m δ : ℝ) (σ2 : ℝ≥0) : Integrable (tilt m δ σ2) (gaussianReal m σ2) :=
  gauss_exp_integrable _ _ _ _

lemma tilt_sq_integrable (m δ : ℝ) (σ2 : ℝ≥0) : Integrable (fun x => tilt m δ σ2 x ^ 2) (gaussianReal m σ2) := by
  simp_rw [tilt_sq]
  exact gauss_exp_integrable _ _ _ _

lemma tilt_memLp (m δ : ℝ) (σ2 : ℝ≥0) : MemLp (tilt m δ σ2) 2 (gaussianReal m σ2) :=
  (memLp_two_iff_integrable_sq (measurable_tilt m δ σ2).aestronglyMeasurable).2 (tilt_sq_integrable m δ σ2)

lemma tilt_pdf (m δ : ℝ) {σ2 : ℝ≥0} (hσ : σ2 ≠ 0) (x : ℝ) :
    gaussianPDFReal (m + δ) σ2 x = gaussianPDFReal m σ2 x * tilt m δ σ2 x := by
  have hσ' : (σ2 : ℝ) ≠ 0 := NNReal.coe_ne_zero.2 hσ
  have hexp : Real.exp (-(x - (m + δ)) ^ 2 / (2 * σ2)) = Real.exp (-(x - m) ^ 2 / (2 * σ2)) *
      Real.exp (δ / σ2 * x + (-(δ / σ2) * m - δ ^ 2 / (2 * σ2))) := by
    rw [← Real.exp_add]
    congr 1
    field_simp
    ring
  unfold gaussianPDFReal tilt
  rw [hexp]
  ring

/-- The Gaussian average moves by at most the second moment times √(e^{δ²/σ²} - 1) under a mean shift δ. -/
lemma psi_mean_shift {v : ℝ → ℝ} {m δ : ℝ} {σ2 : ℝ≥0} (hσ : σ2 ≠ 0)
    (hv : MemLp v 2 (gaussianReal m σ2)) :
    |Psi v (m + δ) σ2 - Psi v m σ2| ≤
      √(∫ x, v x ^ 2 ∂gaussianReal m σ2) * √(Real.exp (δ ^ 2 / σ2) - 1) := by
  have htr := gaussian_density_transfer hσ hσ (tilt_pdf m δ hσ) v
  unfold Psi
  rw [htr]
  have hρv : Integrable (fun x => tilt m δ σ2 x * v x) (gaussianReal m σ2) :=
    (tilt_memLp m δ σ2).integrable_mul hv
  have hvi : Integrable v (gaussianReal m σ2) := hv.integrable one_le_two
  have hdiff : ∫ x, tilt m δ σ2 x * v x ∂gaussianReal m σ2 - ∫ x, v x ∂gaussianReal m σ2 =
      ∫ x, (tilt m δ σ2 x - 1) * v x ∂gaussianReal m σ2 := by
    rw [← integral_sub hρv hvi]
    congr 1
    funext x
    ring
  rw [hdiff]
  have hsq : ∫ x, (tilt m δ σ2 x - 1) ^ 2 ∂gaussianReal m σ2 = Real.exp (δ ^ 2 / σ2) - 1 := by
    have e : ∀ x, (tilt m δ σ2 x - 1) ^ 2 = tilt m δ σ2 x ^ 2 - 2 * tilt m δ σ2 x + 1 := fun x => by ring
    simp_rw [e]
    have h2 : Integrable (fun x => 2 * tilt m δ σ2 x) (gaussianReal m σ2) :=
      (tilt_integrable m δ σ2).const_mul 2
    have h1 : Integrable (fun x => tilt m δ σ2 x ^ 2 - 2 * tilt m δ σ2 x) (gaussianReal m σ2) :=
      (tilt_sq_integrable m δ σ2).sub h2
    rw [integral_add h1 (integrable_const 1), integral_sub (tilt_sq_integrable m δ σ2) h2,
      integral_const_mul, tilt_sq_integral m δ hσ, tilt_integral m δ hσ]
    simp
    ring
  have hcs := integral_mul_le_sqrt (f := fun x => tilt m δ σ2 x - 1) (g := v)
    ((tilt_memLp m δ σ2).sub (memLp_const 1)) hv
  rw [hsq, mul_comm] at hcs
  exact hcs


/-- The density ratio of N(m, σ2') to the wider N(m, σ2). -/
def stilt (m : ℝ) (σ2 σ2' : ℝ≥0) (x : ℝ) : ℝ :=
  √((σ2 : ℝ) / σ2') * Real.exp (-((x - m) ^ 2 * (1 / σ2' - 1 / σ2) / 2))

lemma stilt_pdf (m : ℝ) {σ2 σ2' : ℝ≥0} (hσ : σ2 ≠ 0) (hσ' : σ2' ≠ 0) (x : ℝ) :
    gaussianPDFReal m σ2' x = gaussianPDFReal m σ2 x * stilt m σ2 σ2' x := by
  have h2 : (0 : ℝ) < σ2 := NNReal.coe_pos.2 (pos_iff_ne_zero.2 hσ)
  have h2' : (0 : ℝ) < σ2' := NNReal.coe_pos.2 (pos_iff_ne_zero.2 hσ')
  have e1 : ∀ w : ℝ, 0 ≤ w → √(2 * Real.pi * w) = √(2 * Real.pi) * √w := fun w hw =>
    Real.sqrt_mul (by positivity) w
  have hexp : Real.exp (-(x - m) ^ 2 / (2 * σ2')) =
      Real.exp (-(x - m) ^ 2 / (2 * σ2)) * Real.exp (-((x - m) ^ 2 * (1 / σ2' - 1 / σ2) / 2)) := by
    rw [← Real.exp_add]
    congr 1
    field_simp
    ring
  unfold gaussianPDFReal stilt
  rw [hexp, e1 _ h2.le, e1 _ h2'.le, Real.sqrt_div h2.le]
  have : 0 < √(2 * Real.pi) := Real.sqrt_pos.2 (by positivity)
  have : 0 < √(σ2 : ℝ) := Real.sqrt_pos.2 h2
  have : 0 < √(σ2' : ℝ) := Real.sqrt_pos.2 h2'
  field_simp

lemma measurable_stilt (m : ℝ) (σ2 σ2' : ℝ≥0) : Measurable (stilt m σ2 σ2') := by
  unfold stilt
  fun_prop

lemma stilt_abs_sub_one (m : ℝ) {σ2 σ2' : ℝ≥0} (hσ' : σ2' ≠ 0) (hle : σ2' ≤ σ2) (x : ℝ) :
    |stilt m σ2 σ2' x - 1| ≤ ((σ2 / σ2' - 1) / 2) * (1 + (x - m) ^ 2 / σ2) := by
  have h2' : (0 : ℝ) < σ2' := NNReal.coe_pos.2 (pos_iff_ne_zero.2 hσ')
  have hle' : (σ2' : ℝ) ≤ σ2 := hle
  have h2 : (0 : ℝ) < σ2 := lt_of_lt_of_le h2' hle'
  set r : ℝ := σ2 / σ2' with hr
  have hr1 : 1 ≤ r := by
    rw [hr, le_div_iff₀ h2']
    linarith
  set w : ℝ := (x - m) ^ 2 * (1 / σ2' - 1 / σ2) / 2 with hw
  have hw0 : 0 ≤ w := by
    have : 0 ≤ 1 / (σ2' : ℝ) - 1 / σ2 := sub_nonneg.2 (one_div_le_one_div_of_le h2' hle')
    positivity
  have hwr : w = (r - 1) * ((x - m) ^ 2 / σ2) / 2 := by
    rw [hw, hr]
    field_simp
  have hsq : √r - 1 ≤ (r - 1) / 2 := by
    have h1 : 1 ≤ √r := Real.one_le_sqrt.2 hr1
    have h2 : √r * √r = r := Real.mul_self_sqrt (by linarith)
    nlinarith
  have hsq0 : 0 ≤ √r - 1 := by linarith [Real.one_le_sqrt.2 hr1]
  have he : Real.exp (-w) ≤ 1 := Real.exp_le_one_iff.2 (by linarith)
  have he0 : 0 < Real.exp (-w) := Real.exp_pos _
  have he1 : 1 - w ≤ Real.exp (-w) := by linarith [Real.add_one_le_exp (-w)]
  unfold stilt
  rw [← hr, ← hw]
  rw [abs_le]
  constructor
  · nlinarith [mul_nonneg hsq0 he0.le]
  · nlinarith [mul_nonneg hsq0 (sub_nonneg.2 he)]


lemma integral_centred_poly (m : ℝ) (σ2 : ℝ≥0) :
    ∫ x, (1 + (x - m) ^ 2 / σ2) ^ 2 ∂gaussianReal m σ2 = if σ2 = 0 then 1 else 6 := by
  split_ifs with h0
  · subst h0
    simp [gaussianReal_zero_var]
  have hσ' : (σ2 : ℝ) ≠ 0 := NNReal.coe_ne_zero.2 h0
  have hmap : gaussianReal m σ2 = (gaussianReal 0 σ2).map (fun y => y + m) := by
    rw [gaussianReal_map_add_const, zero_add]
  rw [hmap, integral_map (by fun_prop) (by fun_prop)]
  simp only [add_sub_cancel_right]
  have i2 : Integrable (fun y : ℝ => y ^ 2) (gaussianReal 0 σ2) :=
    Limits.integrable_of_growth (by fun_prop) (C := 1) (p := 2) (fun y => by simp [abs_pow]) σ2
  have i4 : Integrable (fun y : ℝ => y ^ 4) (gaussianReal 0 σ2) :=
    Limits.integrable_of_growth (by fun_prop) (C := 1) (p := 4) (fun y => by simp [abs_pow]) σ2
  have e : ∀ y : ℝ, (1 + y ^ 2 / σ2) ^ 2 = 1 + (2 / σ2) * y ^ 2 + (1 / (σ2 : ℝ) ^ 2) * y ^ 4 := by
    intro y
    field_simp
    ring
  simp_rw [e]
  have j1 : Integrable (fun y : ℝ => 1 + (2 / (σ2 : ℝ)) * y ^ 2) (gaussianReal 0 σ2) :=
    (integrable_const 1).add (i2.const_mul _)
  rw [integral_add j1 (i4.const_mul _),
    integral_add (integrable_const 1) (i2.const_mul _), integral_const_mul, integral_const_mul,
    TensorEngine.integral_sq_gaussianReal_zero, Limits.integral_pow_four_gaussianReal]
  simp
  field_simp
  norm_num


lemma centred_poly_integrable (m : ℝ) (σ2 : ℝ≥0) :
    Integrable (fun x => (1 + (x - m) ^ 2 / σ2) ^ 2) (gaussianReal m σ2) := by
  have hmap : gaussianReal m σ2 = (gaussianReal 0 σ2).map (fun y => y + m) := by
    rw [gaussianReal_map_add_const, zero_add]
  rw [hmap]
  refine (integrable_map_measure ?_ (by fun_prop)).2 ?_
  · exact (by fun_prop : Measurable fun x : ℝ => (1 + (x - m) ^ 2 / σ2) ^ 2).aestronglyMeasurable
  · have i2 : Integrable (fun y : ℝ => y ^ 2) (gaussianReal 0 σ2) :=
      Limits.integrable_of_growth (by fun_prop) (C := 1) (p := 2) (fun y => by simp [abs_pow]) σ2
    have i4 : Integrable (fun y : ℝ => y ^ 4) (gaussianReal 0 σ2) :=
      Limits.integrable_of_growth (by fun_prop) (C := 1) (p := 4) (fun y => by simp [abs_pow]) σ2
    have e : ∀ y : ℝ, (1 + y ^ 2 / σ2) ^ 2 = 1 + (2 / (σ2 : ℝ)) * y ^ 2 + (1 / (σ2 : ℝ) ^ 2) * y ^ 4 := by
      intro y
      by_cases h : (σ2 : ℝ) = 0
      · simp [h]
      · field_simp
        ring
    simp only [Function.comp_def, add_sub_cancel_right, e]
    exact ((integrable_const 1).add (i2.const_mul _)).add (i4.const_mul _)

lemma stilt_sq_integral_le (m : ℝ) {σ2 σ2' : ℝ≥0} (hσ' : σ2' ≠ 0) (hle : σ2' ≤ σ2) :
    ∫ x, (stilt m σ2 σ2' x - 1) ^ 2 ∂gaussianReal m σ2 ≤ 3 / 2 * ((σ2 : ℝ) / σ2' - 1) ^ 2 := by
  have hσ : σ2 ≠ 0 := fun h0 => hσ' (le_antisymm (h0 ▸ hle) bot_le)
  have hpoly := integral_centred_poly m σ2
  rw [if_neg hσ] at hpoly
  have hbd : ∀ x, (stilt m σ2 σ2' x - 1) ^ 2 ≤
      (((σ2 : ℝ) / σ2' - 1) / 2) ^ 2 * (1 + (x - m) ^ 2 / σ2) ^ 2 := by
    intro x
    rw [← mul_pow]
    exact sq_le_sq' (by linarith [(abs_le.1 (stilt_abs_sub_one m hσ' hle x)).1, abs_nonneg (stilt m σ2 σ2' x - 1)])
      (le_trans (le_abs_self _) (stilt_abs_sub_one m hσ' hle x))
  have hint1 : Integrable (fun x => (stilt m σ2 σ2' x - 1) ^ 2) (gaussianReal m σ2) := by
    refine Integrable.mono' ((centred_poly_integrable m σ2).const_mul ((((σ2 : ℝ) / σ2' - 1) / 2) ^ 2))
      (((measurable_stilt m σ2 σ2').sub_const 1).pow_const 2).aestronglyMeasurable
      (Filter.Eventually.of_forall fun x => ?_)
    rw [Real.norm_eq_abs, abs_of_nonneg (sq_nonneg _)]
    exact hbd x
  calc ∫ x, (stilt m σ2 σ2' x - 1) ^ 2 ∂gaussianReal m σ2
      ≤ ∫ x, (((σ2 : ℝ) / σ2' - 1) / 2) ^ 2 * (1 + (x - m) ^ 2 / σ2) ^ 2 ∂gaussianReal m σ2 :=
        integral_mono hint1 ((centred_poly_integrable m σ2).const_mul _) hbd
    _ = 3 / 2 * ((σ2 : ℝ) / σ2' - 1) ^ 2 := by
        rw [integral_const_mul, hpoly]
        ring


/-- Shrinking the variance moves the Gaussian average by at most √(3/2)(σ²/σ'² - 1) times the second moment
    taken under the wider law. -/
lemma psi_scale {v : ℝ → ℝ} {m : ℝ} {σ2 σ2' : ℝ≥0} (hσ' : σ2' ≠ 0) (hle : σ2' ≤ σ2)
    (hv : MemLp v 2 (gaussianReal m σ2)) :
    |Psi v m σ2' - Psi v m σ2| ≤
      √(∫ x, v x ^ 2 ∂gaussianReal m σ2) * (√(3 / 2) * ((σ2 : ℝ) / σ2' - 1)) := by
  have hσ : σ2 ≠ 0 := fun h0 => hσ' (le_antisymm (h0 ▸ hle) bot_le)
  have h2' : (0 : ℝ) < σ2' := NNReal.coe_pos.2 (pos_iff_ne_zero.2 hσ')
  have hle' : (σ2' : ℝ) ≤ σ2 := hle
  have htr := gaussian_density_transfer hσ hσ' (stilt_pdf m hσ hσ') v
  unfold Psi
  rw [htr]
  have hbound : ∀ x, ‖stilt m σ2 σ2' x‖ ≤ √((σ2 : ℝ) / σ2') := by
    intro x
    have hb : Real.exp (-((x - m) ^ 2 * (1 / (σ2' : ℝ) - 1 / σ2) / 2)) ≤ 1 := by
      apply Real.exp_le_one_iff.2
      have : 0 ≤ 1 / (σ2' : ℝ) - 1 / σ2 := sub_nonneg.2 (one_div_le_one_div_of_le h2' hle')
      have : 0 ≤ (x - m) ^ 2 * (1 / (σ2' : ℝ) - 1 / σ2) / 2 := by positivity
      linarith
    unfold stilt
    rw [Real.norm_eq_abs, abs_of_nonneg (by positivity)]
    calc √((σ2 : ℝ) / σ2') * Real.exp _ ≤ √((σ2 : ℝ) / σ2') * 1 :=
          mul_le_mul_of_nonneg_left hb (Real.sqrt_nonneg _)
      _ = _ := mul_one _
  have hSm : MemLp (stilt m σ2 σ2') 2 (gaussianReal m σ2) :=
    MemLp.of_bound (measurable_stilt m σ2 σ2').aestronglyMeasurable _
      (Filter.Eventually.of_forall hbound)
  have hρv : Integrable (fun x => stilt m σ2 σ2' x * v x) (gaussianReal m σ2) := hSm.integrable_mul hv
  have hvi : Integrable v (gaussianReal m σ2) := hv.integrable one_le_two
  have hdiff : ∫ x, stilt m σ2 σ2' x * v x ∂gaussianReal m σ2 - ∫ x, v x ∂gaussianReal m σ2 =
      ∫ x, (stilt m σ2 σ2' x - 1) * v x ∂gaussianReal m σ2 := by
    rw [← integral_sub hρv hvi]
    congr 1
    funext x
    ring
  rw [hdiff]
  have hcs := integral_mul_le_sqrt (f := fun x => stilt m σ2 σ2' x - 1) (g := v)
    (hSm.sub (memLp_const 1)) hv
  refine hcs.trans ?_
  rw [mul_comm]
  refine mul_le_mul_of_nonneg_left ?_ (Real.sqrt_nonneg _)
  have hr : 0 ≤ (σ2 : ℝ) / σ2' - 1 := by
    have : 1 ≤ (σ2 : ℝ) / σ2' := by
      rw [le_div_iff₀ h2']
      linarith
    linarith
  calc √(∫ x, (stilt m σ2 σ2' x - 1) ^ 2 ∂gaussianReal m σ2)
      ≤ √(3 / 2 * ((σ2 : ℝ) / σ2' - 1) ^ 2) := Real.sqrt_le_sqrt (stilt_sq_integral_le m hσ' hle)
    _ = √(3 / 2) * ((σ2 : ℝ) / σ2' - 1) := by
        rw [Real.sqrt_mul (by norm_num), Real.sqrt_sq hr]

end TensorEngine.WidthRegion

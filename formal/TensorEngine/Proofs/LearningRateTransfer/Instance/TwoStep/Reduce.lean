import TensorEngine.Proofs.LearningRateTransfer.Instance.TwoStep
import TensorEngine.Proofs.LearningRateTransfer.Instance.Window.Ledger

/-! The exact reductions (34) and (35) of the two-step law to two-dimensional Gaussian integrals of the smoothings
`mS` (Ψ) and `kS` (Θ). (34): conditioning on (U, Y), u₂ = m_c + j_c N, so the second-column moments are
column-law integrals of mS(m_c, j_c²), kS(m_c, j_c²) (Stein in N for m_N). (35): conditioning on x, the rotation
(z, R₀) ↦ (E, V) = (ν z − t R₀, t z + ν R₀) of γ ⊗ γ makes the first forward H₊ = Y(x, z), so the final row is
H₂ = μ + λ R₀ + √v₂ Z and f₂ is a column-law integral (Stein in R₀). These, the envelopes and v₂ ≥ 0 are the analytic
inputs of the two-step certificate's Lean checker (`TwoStep.Check.two_step_bounds`). -/

open MeasureTheory ProbabilityTheory Complex

noncomputable section

namespace TensorEngine.LearningRateTransfer.Instance

open Window

attribute [local fun_prop] continuous_tanh' continuous_H continuous_d continuous_u continuous_X continuous_Hplus

/-! ### Gaussian smoothings with a signed scale -/

/-- A signed scale c smooths like √(c²) (reflection z ↦ −z). -/
lemma integral_signed_scale (g : ℝ → ℝ) (a c : ℝ) :
    ∫ z, g (a + c * z) ∂γ = ∫ z, g (a + Real.sqrt (c ^ 2) * z) ∂γ := by
  rw [Real.sqrt_sq_eq_abs]
  rcases le_total 0 c with hc | hc
  · rw [abs_of_nonneg hc]
  · rw [abs_of_nonpos hc]
    exact integral_reflect fun z => by rw [mul_neg, neg_mul]

lemma abs_smooth_le {g : ℝ → ℝ} (hg : ∀ x, |g x| ≤ 1) (μ v : ℝ) : |∫ z, g (μ + Real.sqrt v * z) ∂γ| ≤ 1 := by
  have h := norm_integral_le_of_norm_le_const (μ := γ) (f := fun z => g (μ + Real.sqrt v * z)) (C := 1)
    (ae_of_all _ fun z => by simpa only [Real.norm_eq_abs] using hg (μ + Real.sqrt v * z))
  simpa only [Real.norm_eq_abs, probReal_univ, mul_one] using h

lemma abs_mS_le (μ v : ℝ) : |mS μ v| ≤ 1 := abs_smooth_le (fun x => (Real.abs_tanh_lt_one x).le) μ v

lemma abs_kS_le (μ v : ℝ) : |kS μ v| ≤ 1 := abs_smooth_le abs_d_le μ v

/-! ### (34): the second column -/

/-- M_c = (κ₀ + sϱ) tanh U + κ₁ X + (ϱ/β) B. -/
def Mc (s : ℝ) (w : ℝ × ℝ) : ℝ :=
  (kappa0 s + s * rho s) * Real.tanh w.1 + kappa1 s * X s w + rho s / beta * (Real.sqrt beta * w.2)

/-- The conditional mean m_c = u₁ + α d(u₁) M_c of u₂ given (U, Y). -/
def mc (s : ℝ) (w : ℝ × ℝ) : ℝ := u s w + disp2 s * d (u s w) * Mc s w

/-- The conditional scale j_c = α d(u₁) √ω of u₂ in N. -/
def jc (s : ℝ) (w : ℝ × ℝ) : ℝ := disp2 s * d (u s w) * Real.sqrt (omega s)

lemma u2_eq (s : ℝ) (w : (ℝ × ℝ) × ℝ) : u2 s w = mc s w.1 + jc s w.1 * w.2 := by
  simp only [u2, b1, mc, Mc, jc]
  ring

lemma continuous_u2 (s : ℝ) : Continuous (u2 s) := by
  unfold u2 b1
  fun_prop

lemma integrable_column3 {ω : ℝ × ℝ → ℝ} (hω : Integrable ω columnLaw) {g : ℝ → ℝ} (hg : Continuous g)
    (hb : ∀ x, |g x| ≤ 1) (s : ℝ) : Integrable (fun w => ω w.1 * g (u2 s w)) columnLaw3 :=
  (hω.comp_fst γ).mul_bdd (hg.comp (continuous_u2 s)).aestronglyMeasurable
    (ae_of_all _ fun w => by simpa only [Real.norm_eq_abs] using hb _)

lemma inner_column3 (ω : ℝ × ℝ → ℝ) (g : ℝ → ℝ) (s : ℝ) (w : ℝ × ℝ) :
    ∫ n, ω (w, n).1 * g (u2 s (w, n)) ∂γ = ω w * ∫ z, g (mc s w + Real.sqrt (jc s w ^ 2) * z) ∂γ := by
  simp only [u2_eq]
  rw [integral_const_mul, integral_signed_scale]

/-- Conditioning on (U, Y): a weighted column moment of g(u₂) is a column integral of the smoothing of g. -/
lemma column3_reduce {ω : ℝ × ℝ → ℝ} (hω : Integrable ω columnLaw) {g : ℝ → ℝ} (hg : Continuous g)
    (hb : ∀ x, |g x| ≤ 1) (s : ℝ) :
    ∫ w, ω w.1 * g (u2 s w) ∂columnLaw3 =
      ∫ w, ω w * ∫ z, g (mc s w + Real.sqrt (jc s w ^ 2) * z) ∂γ ∂columnLaw := by
  rw [integral_prod _ (integrable_column3 hω hg hb s)]
  exact integral_congr_ae (ae_of_all _ (inner_column3 ω g s))

/-- The (34) integrands of k₀, k_h, m_B (g = tanh) and Q₂ (ω = 1, g = d) are integrable. -/
lemma integrable_column3_reduce {ω : ℝ × ℝ → ℝ} (hω : Integrable ω columnLaw) {g : ℝ → ℝ} (hg : Continuous g)
    (hb : ∀ x, |g x| ≤ 1) (s : ℝ) :
    Integrable (fun w => ω w * ∫ z, g (mc s w + Real.sqrt (jc s w ^ 2) * z) ∂γ) columnLaw :=
  (integrable_column3 hω hg hb s).integral_prod_left.congr (ae_of_all _ (inner_column3 ω g s))

lemma integrable_tanh_fst : Integrable (fun w : ℝ × ℝ => Real.tanh w.1) columnLaw :=
  integrable_bounded (by fun_prop) fun _ => (Real.abs_tanh_lt_one _).le

lemma integrable_X (s : ℝ) : Integrable (X s) columnLaw :=
  integrable_bounded (continuous_X s).aestronglyMeasurable fun _ => (Real.abs_tanh_lt_one _).le

lemma integrable_B : Integrable (fun w : ℝ × ℝ => Real.sqrt beta * w.2) columnLaw :=
  (integrable_id_gaussian.const_mul _).comp_snd γ

/-- (34) for k₀. -/
theorem k0_eq (s : ℝ) : k0 s = ∫ w, Real.tanh w.1 * mS (mc s w) (jc s w ^ 2) ∂columnLaw :=
  column3_reduce integrable_tanh_fst continuous_tanh' (fun x => (Real.abs_tanh_lt_one x).le) s

/-- (34) for k_h. -/
theorem kh_eq (s : ℝ) : kh s = ∫ w, X s w * mS (mc s w) (jc s w ^ 2) ∂columnLaw :=
  column3_reduce (integrable_X s) continuous_tanh' (fun x => (Real.abs_tanh_lt_one x).le) s

/-- (34) for m_B. -/
theorem mB_eq (s : ℝ) : mB s = ∫ w, Real.sqrt beta * w.2 * mS (mc s w) (jc s w ^ 2) ∂columnLaw :=
  column3_reduce integrable_B continuous_tanh' (fun x => (Real.abs_tanh_lt_one x).le) s

/-- (34) for Q₂, from tanh² = 1 − d. -/
theorem Q2_eq (s : ℝ) : Q2 s = 1 - ∫ w, kS (mc s w) (jc s w ^ 2) ∂columnLaw := by
  have h := column3_reduce (integrable_const (1 : ℝ)) continuous_d abs_d_le s
  simp only [one_mul] at h
  have hi := integrable_column3 (integrable_const (1 : ℝ)) continuous_d abs_d_le s
  simp only [one_mul] at hi
  have he : Q2 s = ∫ w, (1 - d (u2 s w)) ∂columnLaw3 := by
    simp only [Q2, d, sub_sub_cancel]
  rw [he, integral_sub (integrable_const 1) hi, h]
  simp only [integral_const, probReal_univ, one_smul]
  rfl

lemma integrable_mN3 (s : ℝ) : Integrable (fun w : (ℝ × ℝ) × ℝ => w.2 * Real.tanh (u2 s w)) columnLaw3 :=
  (integrable_id_gaussian.comp_snd columnLaw).mul_bdd (continuous_tanh'.comp (continuous_u2 s)).aestronglyMeasurable
    (ae_of_all _ fun _ => by simpa only [Real.norm_eq_abs] using (Real.abs_tanh_lt_one _).le)

/-- Stein's identity in N. -/
lemma inner_mN (s : ℝ) (w : ℝ × ℝ) :
    ∫ n, (w, n).2 * Real.tanh (u2 s (w, n)) ∂γ = jc s w * kS (mc s w) (jc s w ^ 2) := by
  simp only [u2_eq]
  rw [gaussian_stein_tanh, integral_signed_scale]
  rfl

/-- (34) for m_N. -/
theorem mN_eq (s : ℝ) : mN s = ∫ w, jc s w * kS (mc s w) (jc s w ^ 2) ∂columnLaw := by
  rw [mN, integral_prod _ (integrable_mN3 s)]
  exact integral_congr_ae (ae_of_all _ (inner_mN s))

/-- The (34) integrand of m_N is integrable. -/
lemma integrable_mN_reduce (s : ℝ) : Integrable (fun w => jc s w * kS (mc s w) (jc s w ^ 2)) columnLaw :=
  (integrable_mN3 s).integral_prod_left.congr (ae_of_all _ (inner_mN s))

/-- Envelopes of the (34) integrands. -/
theorem column_envelope (s : ℝ) (w : ℝ × ℝ) :
    |Real.tanh w.1 * mS (mc s w) (jc s w ^ 2)| ≤ 1 ∧ |X s w * mS (mc s w) (jc s w ^ 2)| ≤ 1 ∧
      |Real.sqrt beta * w.2 * mS (mc s w) (jc s w ^ 2)| ≤ |w.2| ∧ |kS (mc s w) (jc s w ^ 2)| ≤ 1 ∧
      |jc s w * kS (mc s w) (jc s w ^ 2)| ≤ |disp2 s| * Real.sqrt (omega s) := by
  have hm := abs_mS_le (mc s w) (jc s w ^ 2)
  have hk := abs_kS_le (mc s w) (jc s w ^ 2)
  have hB : |Real.sqrt beta * w.2| ≤ |w.2| := by
    rw [abs_mul, abs_of_nonneg sqrt_beta_bounds.1]
    exact mul_le_of_le_one_left (abs_nonneg _) sqrt_beta_bounds.2
  have hj : |jc s w| ≤ |disp2 s| * Real.sqrt (omega s) := by
    rw [jc, abs_mul, abs_mul, abs_of_nonneg (Real.sqrt_nonneg _), abs_of_nonneg (d_bounds _).1]
    exact mul_le_mul_of_nonneg_right (mul_le_of_le_one_right (abs_nonneg _) (d_bounds _).2) (Real.sqrt_nonneg _)
  refine ⟨?_, ?_, ?_, hk, ?_⟩
  all_goals rw [abs_mul]
  · exact (mul_le_of_le_one_left (abs_nonneg _) (Real.abs_tanh_lt_one _).le).trans hm
  · exact (mul_le_of_le_one_left (abs_nonneg _) (Real.abs_tanh_lt_one _).le).trans hm
  · exact (mul_le_of_le_one_right (abs_nonneg _) hm).trans hB
  · exact (mul_le_of_le_one_right (abs_nonneg _) hk).trans hj

/-! ### The residual variance v₂ -/

/-- v₂ ≥ 0: it is E(h₂ − a h₀ − b h₁)² at the projection coefficients b = k_⊥/v₀, a = k₀/q − bC/q. -/
theorem v2_nonneg (s : ℝ) : 0 ≤ v2 s := by
  have hu := continuous_u2 s
  have pair {f g : (ℝ × ℝ) × ℝ → ℝ} (hf : Continuous f) (hg : Continuous g) :
      Integrable (fun w => Real.tanh (f w) * Real.tanh (g w)) columnLaw3 :=
    integrable_bounded (by fun_prop) fun w => tanh_pair_bound _ _
  have i00 := pair (f := fun w => w.1.1) (g := fun w => w.1.1) (by fun_prop) (by fun_prop)
  have i11 := pair (f := fun w => u s w.1) (g := fun w => u s w.1) (by fun_prop) (by fun_prop)
  have i22 := pair (f := u2 s) (g := u2 s) hu hu
  have i02 := pair (f := fun w => w.1.1) (g := u2 s) (by fun_prop) hu
  have i12 := pair (f := fun w => u s w.1) (g := u2 s) (by fun_prop) hu
  have i01 := pair (f := fun w => w.1.1) (g := fun w => u s w.1) (by fun_prop) (by fun_prop)
  have fst {f : ℝ × ℝ → ℝ} : ∫ w, f w.1 ∂columnLaw3 = ∫ w, f w ∂columnLaw := by
    rw [integral_fun_fst (μ := columnLaw) (ν := γ) f]
    simp only [probReal_univ, one_smul]
  have e00 : ∫ w, Real.tanh w.1.1 * Real.tanh w.1.1 ∂columnLaw3 = q := by
    rw [fst (f := fun w => Real.tanh w.1 * Real.tanh w.1),
      integral_fun_fst (μ := γ) (ν := γ) (fun x => Real.tanh x * Real.tanh x)]
    simp only [probReal_univ, one_smul, q, sq]
  have e11 : ∫ w, Real.tanh (u s w.1) * Real.tanh (u s w.1) ∂columnLaw3 = Q s := by
    rw [fst (f := fun w => Real.tanh (u s w) * Real.tanh (u s w))]
    simp only [Q, X, sq]
  have e01 : ∫ w, Real.tanh w.1.1 * Real.tanh (u s w.1) ∂columnLaw3 = C s :=
    fst (f := fun w => Real.tanh w.1 * Real.tanh (u s w))
  set v0 := sigmaSq s
  set b := kperp s / v0 with hb
  set a := k0 s / q - b * (C s / q) with ha
  have hρ : 0 ≤ ∫ w, (Real.tanh (u2 s w) - a * Real.tanh w.1.1 - b * Real.tanh (u s w.1)) ^ 2 ∂columnLaw3 :=
    integral_nonneg fun w => sq_nonneg _
  have hexp : ∫ w, (Real.tanh (u2 s w) - a * Real.tanh w.1.1 - b * Real.tanh (u s w.1)) ^ 2 ∂columnLaw3 =
      Q2 s + a ^ 2 * q + b ^ 2 * Q s - 2 * a * k0 s - 2 * b * kh s + 2 * a * b * C s := by
    rw [integral_congr_ae (g := fun w => Real.tanh (u2 s w) * Real.tanh (u2 s w) +
        a ^ 2 * (Real.tanh w.1.1 * Real.tanh w.1.1) +
        b ^ 2 * (Real.tanh (u s w.1) * Real.tanh (u s w.1)) - 2 * a * (Real.tanh w.1.1 * Real.tanh (u2 s w)) -
        2 * b * (Real.tanh (u s w.1) * Real.tanh (u2 s w)) + 2 * a * b * (Real.tanh w.1.1 * Real.tanh (u s w.1)))
      (ae_of_all _ fun w => by ring)]
    rw [integral_add ?_ (i01.const_mul _), integral_sub ?_ (i12.const_mul _), integral_sub ?_ (i02.const_mul _),
      integral_add ?_ (i11.const_mul _), integral_add i22 (i00.const_mul _)]
    · simp only [integral_const_mul, e00, e11, e01]
      simp only [Q2, k0, kh, X, sq]
    all_goals first
      | exact i22.add (i00.const_mul _)
      | exact (i22.add (i00.const_mul _)).add (i11.const_mul _)
      | exact ((i22.add (i00.const_mul _)).add (i11.const_mul _)).sub (i02.const_mul _)
      | exact (((i22.add (i00.const_mul _)).add (i11.const_mul _)).sub (i02.const_mul _)).sub (i12.const_mul _)
  rw [hexp] at hρ
  have hq := q_pos.ne'
  have hQ : Q s = v0 + C s ^ 2 / q := by
    simp only [v0, sigmaSq]
    ring
  have hkh : kh s = kperp s + C s / q * k0 s := by
    simp only [kperp]
    ring
  have hkey : Q2 s + a ^ 2 * q + b ^ 2 * Q s - 2 * a * k0 s - 2 * b * kh s + 2 * a * b * C s =
      Q2 s - k0 s ^ 2 / q + (b ^ 2 * v0 - 2 * b * kperp s) := by
    rw [hQ, hkh, ha]
    field_simp
    ring
  have hbb : b ^ 2 * v0 - 2 * b * kperp s = -(kperp s ^ 2 / v0) := by
    by_cases hv : v0 = 0
    · simp [hb, hv]
    · rw [hb]
      field_simp
      ring
  rw [hkey, hbb] at hρ
  simpa only [v2, sub_eq_add_neg] using hρ

/-! ### (35): the final row -/

/-- The rotation (z, r) ↦ (ν z − t r, t z + ν r). -/
def planeRot (t ν : ℝ) : ℝ × ℝ →L[ℝ] ℝ × ℝ :=
  (ν • ContinuousLinearMap.fst ℝ ℝ ℝ - t • ContinuousLinearMap.snd ℝ ℝ ℝ).prod
    (t • ContinuousLinearMap.fst ℝ ℝ ℝ + ν • ContinuousLinearMap.snd ℝ ℝ ℝ)

lemma planeRot_apply (t ν : ℝ) (p : ℝ × ℝ) : planeRot t ν p = (ν * p.1 - t * p.2, t * p.1 + ν * p.2) := rfl

lemma charFunDual_gamma (L : StrongDual ℝ ℝ) : charFunDual γ L = cexp (-(L 1 : ℂ) ^ 2 / 2) := by
  have hL : ∀ v : ℝ, L v = L 1 * v := fun v => by
    rw [mul_comm, ← smul_eq_mul, ← L.map_smul, smul_eq_mul, mul_one]
  have h := charFun_gaussianReal (μ := 0) (v := 1) (L 1)
  rw [charFun_apply_real] at h
  rw [charFunDual_apply, integral_congr_ae (Filter.Eventually.of_forall fun v => by rw [hL v])]
  convert h using 1
  · push_cast
    rfl
  · push_cast
    ring_nf

/-- A rotation preserves the standard Gaussian on ℝ². -/
lemma planeRot_measurePreserving {t ν : ℝ} (h : t ^ 2 + ν ^ 2 = 1) :
    MeasurePreserving (planeRot t ν) columnLaw columnLaw := by
  refine ⟨(planeRot t ν).continuous.measurable, ?_⟩
  apply Measure.ext_of_charFunDual
  funext L
  rw [charFunDual_map, charFunDual_prod, charFunDual_prod, charFunDual_gamma, charFunDual_gamma,
    charFunDual_gamma, charFunDual_gamma, ← Complex.exp_add, ← Complex.exp_add]
  have h1 : (L.comp (planeRot t ν)).comp (.inl ℝ ℝ ℝ) 1 = ν * L (1, 0) + t * L (0, 1) := by
    simp only [ContinuousLinearMap.comp_apply, ContinuousLinearMap.inl_apply, planeRot_apply]
    rw [show ((ν * 1 - t * 0, t * 1 + ν * 0) : ℝ × ℝ) = ν • (1, 0) + t • (0, 1) by ext <;> simp,
      map_add, map_smul, map_smul, smul_eq_mul, smul_eq_mul]
  have h2 : (L.comp (planeRot t ν)).comp (.inr ℝ ℝ ℝ) 1 = -t * L (1, 0) + ν * L (0, 1) := by
    simp only [ContinuousLinearMap.comp_apply, ContinuousLinearMap.inr_apply, planeRot_apply]
    rw [show ((ν * 0 - t * 1, t * 0 + ν * 1) : ℝ × ℝ) = (-t) • (1, 0) + ν • (0, 1) by ext <;> simp,
      map_add, map_smul, map_smul, smul_eq_mul, smul_eq_mul]
  rw [h1, h2]
  simp only [ContinuousLinearMap.comp_apply, ContinuousLinearMap.inl_apply, ContinuousLinearMap.inr_apply]
  congr 1
  have hc : ((t : ℂ) ^ 2 + (ν : ℂ) ^ 2) = 1 := by exact_mod_cast h
  push_cast
  linear_combination (-(L (1, 0) : ℂ) ^ 2 / 2 - (L (0, 1) : ℂ) ^ 2 / 2) * hc

/-- t = J d(H)/σ, with σ = √R the scale of the first forward given H. -/
def rotT (s x : ℝ) : ℝ := J s * d (H x) / Real.sqrt (R s (H x))

/-- ν = √v₀/σ. -/
def rotN (s x : ℝ) : ℝ := Real.sqrt (sigmaSq s) / Real.sqrt (R s (H x))

lemma rot_unit {s : ℝ} (hs : 0 < sigmaSq s) (x : ℝ) : rotT s x ^ 2 + rotN s x ^ 2 = 1 := by
  have hR := R_pos hs (H x)
  rw [rotT, rotN, div_pow, div_pow, Real.sq_sqrt hR.le, Real.sq_sqrt hs.le, ← add_div, div_eq_one_iff_eq hR.ne']
  simp only [R]
  ring

lemma measurable_rotT (s : ℝ) : Measurable (rotT s) := by
  unfold rotT R
  fun_prop

lemma measurable_rotN (s : ℝ) : Measurable (rotN s) := by
  unfold rotN R
  fun_prop

/-- The rotated row coordinates ((x, z), (R₀, Z)) ↦ (((x, E), V), Z), E = ν z − t R₀, V = t z + ν R₀. -/
def rowRot (s : ℝ) (w : (ℝ × ℝ) × (ℝ × ℝ)) : ((ℝ × ℝ) × ℝ) × ℝ :=
  (((w.1.1, rotN s w.1.1 * w.1.2 - rotT s w.1.1 * w.2.1), rotT s w.1.1 * w.1.2 + rotN s w.1.1 * w.2.1), w.2.2)

/-- The x-dependent rotation is measure-preserving from (γ ⊗ γ) ⊗ (γ ⊗ γ) to the row law. -/
lemma rowRot_measurePreserving {s : ℝ} (hs : 0 < sigmaSq s) :
    MeasurePreserving (rowRot s) (columnLaw.prod columnLaw) rowLaw4 := by
  have hS : MeasurePreserving
      (fun p : ℝ × (ℝ × (ℝ × ℝ)) => (p.1, (planeRot (rotT s p.1) (rotN s p.1) (p.2.1, p.2.2.1), p.2.2.2)))
      (γ.prod (γ.prod columnLaw)) (γ.prod (columnLaw.prod γ)) := by
    refine (MeasurePreserving.id γ).skew_product
      (g := fun (x : ℝ) (p : ℝ × (ℝ × ℝ)) => (planeRot (rotT s x) (rotN s x) (p.1, p.2.1), p.2.2)) ?_
      (ae_of_all _ fun x => ?_)
    · simp only [Function.uncurry_def, planeRot_apply]
      have := measurable_rotT s
      have := measurable_rotN s
      fun_prop
    · exact (((planeRot_measurePreserving (rot_unit hs x)).prod (MeasurePreserving.id γ)).comp
        (measurePreserving_prodAssoc γ γ γ).symm).map_eq
  exact ((measurePreserving_prodAssoc γ γ γ).symm.prod (MeasurePreserving.id γ)).comp
    ((measurePreserving_prodAssoc γ columnLaw γ).symm.comp (hS.comp (measurePreserving_prodAssoc γ γ columnLaw)))

/-- A_r = t z + s tanh H. -/
def Ar (s : ℝ) (w : ℝ × ℝ) : ℝ := rotT s w.1 * w.2 + s * Real.tanh (H w.1)

/-- μ = (k₀/q) H + (k_⊥/√v₀) ν z + ℓ₀ e t z + ℓ₁ A_r d(Y). -/
def mu2 (s : ℝ) (w : ℝ × ℝ) : ℝ :=
  k0 s / q * H w.1 + kperp s / Real.sqrt (sigmaSq s) * rotN s w.1 * w.2 +
    ell0 s * d (H w.1) * rotT s w.1 * w.2 + ell1 s * Ar s w * d (Y s w)

/-- λ = −(k_⊥/√v₀) t + ℓ₀ e ν + ℓ₁ ν d(Y). -/
def lam2 (s : ℝ) (w : ℝ × ℝ) : ℝ :=
  -(kperp s / Real.sqrt (sigmaSq s)) * rotT s w.1 + ell0 s * d (H w.1) * rotN s w.1 +
    ell1 s * rotN s w.1 * d (Y s w)

/-- The integrand of (35). -/
def f2Int (s : ℝ) (w : ℝ × ℝ) : ℝ :=
  (Ar s w + disp2 s * Real.tanh (Y s w)) * mS (mu2 s w) (v2 s + lam2 s w ^ 2) +
    rotN s w.1 * lam2 s w * kS (mu2 s w) (v2 s + lam2 s w ^ 2)

/-- In rotated coordinates the first forward is H₊ = Y(x, z). -/
lemma Hplus_rowRot {s : ℝ} (hs : 0 < sigmaSq s) (w : (ℝ × ℝ) × (ℝ × ℝ)) :
    Hplus s (rowRot s w).1 = Y s w.1 := by
  have hR := R_pos hs (H w.1.1)
  have hσ := (Real.sqrt_pos.2 hR).ne'
  have e1 := Real.mul_self_sqrt hs.le
  have e2 := Real.mul_self_sqrt hR.le
  have e3 : R s (H w.1.1) = sigmaSq s + J s ^ 2 * d (H w.1.1) ^ 2 := rfl
  simp only [rowRot, Hplus, G, Y, rotT, rotN]
  change C s / q * H w.1.1 + Real.sqrt (sigmaSq s) * _ + _ = _
  field_simp
  linear_combination w.1.2 * e1 - w.1.2 * e2 - w.1.2 * e3

lemma H2_rowRot {s : ℝ} (hs : 0 < sigmaSq s) (w : (ℝ × ℝ) × (ℝ × ℝ)) :
    H2 s (rowRot s w) = mu2 s w.1 + lam2 s w.1 * w.2.1 + Real.sqrt (v2 s) * w.2.2 := by
  rw [H2, p1, Hplus_rowRot hs]
  simp only [a1, mu2, lam2, Ar, rowRot]
  ring

lemma out_rowRot {s : ℝ} (hs : 0 < sigmaSq s) (w : (ℝ × ℝ) × (ℝ × ℝ)) :
    a1 s (rowRot s w).1 + disp2 s * Real.tanh (Hplus s (rowRot s w).1) =
      Ar s w.1 + disp2 s * Real.tanh (Y s w.1) + rotN s w.1.1 * w.2.1 := by
  rw [Hplus_rowRot hs]
  simp only [a1, Ar, rowRot]
  ring

/-- The inner (R₀, Z) integral: a Gaussian convolution and Stein's identity in R₀. -/
lemma inner_row (c ν μ l : ℝ) {v : ℝ} (hv : 0 ≤ v) :
    ∫ w, (c + ν * w.1) * Real.tanh (μ + l * w.1 + Real.sqrt v * w.2) ∂columnLaw =
      c * mS μ (v + l ^ 2) + ν * l * kS μ (v + l ^ 2) := by
  have hc : Continuous fun w : ℝ × ℝ => μ + l * w.1 + Real.sqrt v * w.2 := by fun_prop
  have ht : Integrable (fun w : ℝ × ℝ => Real.tanh (μ + l * w.1 + Real.sqrt v * w.2)) columnLaw :=
    integrable_bounded (by fun_prop) fun _ => (Real.abs_tanh_lt_one _).le
  have hd : Integrable (fun w : ℝ × ℝ => d (μ + l * w.1 + Real.sqrt v * w.2)) columnLaw :=
    integrable_bounded (by fun_prop) fun _ => abs_d_le _
  have hrt : Integrable (fun w : ℝ × ℝ => w.1 * Real.tanh (μ + l * w.1 + Real.sqrt v * w.2)) columnLaw :=
    (integrable_id_gaussian.comp_fst γ).mul_bdd (continuous_tanh'.comp hc).aestronglyMeasurable
      (ae_of_all _ fun w => by simpa only [Real.norm_eq_abs] using (Real.abs_tanh_lt_one _).le)
  have hsq : Real.sqrt (l ^ 2 + Real.sqrt v ^ 2) = Real.sqrt (v + l ^ 2) := by
    rw [Real.sq_sqrt hv, add_comm]
  have hstein : ∫ w, w.1 * Real.tanh (μ + l * w.1 + Real.sqrt v * w.2) ∂columnLaw =
      l * ∫ w, d (μ + l * w.1 + Real.sqrt v * w.2) ∂columnLaw := by
    rw [integral_prod_symm _ hrt, integral_prod_symm _ hd, ← integral_const_mul]
    congr 1
    funext y
    rw [← integral_const_mul]
    have h := gaussian_stein_tanh (μ + Real.sqrt v * y) l
    rw [← integral_const_mul] at h
    convert h using 3 <;> ring_nf
  rw [integral_congr_ae (g := fun w : ℝ × ℝ => c * Real.tanh (μ + l * w.1 + Real.sqrt v * w.2) +
      ν * (w.1 * Real.tanh (μ + l * w.1 + Real.sqrt v * w.2))) (ae_of_all _ fun w => by ring),
    integral_add (ht.const_mul c) (hrt.const_mul ν), integral_const_mul, integral_const_mul, hstein,
    gaussian_affine_integral μ l (Real.sqrt v) Real.tanh continuous_tanh',
    gaussian_affine_integral μ l (Real.sqrt v) d continuous_d, hsq]
  simp only [mS, kS]
  ring

/-- The integrand of f₂ on the row law. -/
def rowInt (s : ℝ) (w : ((ℝ × ℝ) × ℝ) × ℝ) : ℝ :=
  (a1 s w.1 + disp2 s * Real.tanh (Hplus s w.1)) * Real.tanh (H2 s w)

lemma continuous_rowInt (s : ℝ) : Continuous (rowInt s) := by
  unfold rowInt a1 H2 p1 a1
  fun_prop

lemma integrable_rowInt (s : ℝ) : Integrable (rowInt s) rowLaw4 := by
  have hv : Integrable (fun w : ((ℝ × ℝ) × ℝ) × ℝ => |w.1.2|) rowLaw4 :=
    (integrable_id_gaussian.abs.comp_snd (γ.prod γ)).comp_fst γ
  refine (hv.add (integrable_const (|s| + |disp2 s|))).mono' (continuous_rowInt s).aestronglyMeasurable
    (ae_of_all _ fun w => ?_)
  change |rowInt s w| ≤ |w.1.2| + (|s| + |disp2 s|)
  rw [rowInt, abs_mul]
  refine (mul_le_of_le_one_right (abs_nonneg _) (Real.abs_tanh_lt_one _).le).trans ?_
  have h1 : |s * Real.tanh (H w.1.1.1)| ≤ |s| := by
    rw [abs_mul]
    exact mul_le_of_le_one_right (abs_nonneg _) (Real.abs_tanh_lt_one _).le
  have h2 : |disp2 s * Real.tanh (Hplus s w.1)| ≤ |disp2 s| := by
    rw [abs_mul]
    exact mul_le_of_le_one_right (abs_nonneg _) (Real.abs_tanh_lt_one _).le
  simp only [a1]
  linarith [abs_add_le (w.1.2 + s * Real.tanh (H w.1.1.1)) (disp2 s * Real.tanh (Hplus s w.1)),
    abs_add_le w.1.2 (s * Real.tanh (H w.1.1.1))]

/-- The inner integral of the rotated row integrand is the (35) integrand. -/
lemma inner_rowRot {s : ℝ} (hs : 0 < sigmaSq s) (p : ℝ × ℝ) :
    ∫ y, rowInt s (rowRot s (p, y)) ∂columnLaw = f2Int s p := by
  simp only [rowInt, out_rowRot hs, H2_rowRot hs]
  exact inner_row _ _ _ _ (v2_nonneg s)

/-- (35): the two-step law as a column-law integral, for s ≠ 0 (so that v₀ > 0 and the rotation exists). -/
theorem f2_eq {s : ℝ} (hs : s ≠ 0) : f2 s = ∫ w, f2Int s w ∂columnLaw := by
  have hv := residual_variance_pos hs
  have hT := rowRot_measurePreserving hv
  have hFT := hT.integrable_comp_of_integrable (integrable_rowInt s)
  have h := integral_map (μ := columnLaw.prod columnLaw) hT.measurable.aemeasurable
    (continuous_rowInt s).aestronglyMeasurable
  rw [hT.map_eq] at h
  change ∫ w, rowInt s w ∂rowLaw4 = _
  rw [h]
  exact (integral_prod _ hFT).trans (integral_congr_ae (ae_of_all _ (inner_rowRot hv)))

/-- The (35) integrand is integrable. -/
theorem integrable_f2Int {s : ℝ} (hs : s ≠ 0) : Integrable (f2Int s) columnLaw :=
  ((rowRot_measurePreserving (residual_variance_pos hs)).integrable_comp_of_integrable
    (integrable_rowInt s)).integral_prod_left.congr (ae_of_all _ (inner_rowRot (residual_variance_pos hs)))

/-- Envelope of the (35) integrand: |f2Int| ≤ c₀ + |z| with c₀ = |s| + |α| + |k_⊥|/√v₀ + |ℓ₀| + |ℓ₁|. -/
theorem f2Int_envelope {s : ℝ} (hs : 0 < sigmaSq s) (w : ℝ × ℝ) :
    |f2Int s w| ≤ |s| + |disp2 s| + |kperp s| / Real.sqrt (sigmaSq s) + |ell0 s| + |ell1 s| + |w.2| := by
  have hu := rot_unit hs w.1
  have ht : |rotT s w.1| ≤ 1 := (sq_le_one_iff_abs_le_one _).1 (by nlinarith [sq_nonneg (rotN s w.1)])
  have hn : |rotN s w.1| ≤ 1 := (sq_le_one_iff_abs_le_one _).1 (by nlinarith [sq_nonneg (rotT s w.1)])
  have hk : |kperp s / Real.sqrt (sigmaSq s)| = |kperp s| / Real.sqrt (sigmaSq s) := by
    rw [abs_div, abs_of_nonneg (Real.sqrt_nonneg _)]
  have hl : |lam2 s w| ≤ |kperp s| / Real.sqrt (sigmaSq s) + |ell0 s| + |ell1 s| := by
    have h1 : |-(kperp s / Real.sqrt (sigmaSq s)) * rotT s w.1| ≤ |kperp s| / Real.sqrt (sigmaSq s) := by
      rw [abs_mul, abs_neg, hk]
      exact mul_le_of_le_one_right (div_nonneg (abs_nonneg _) (Real.sqrt_nonneg _)) ht
    have h2 := abs_mul_mul_le (c := ell0 s) (abs_d_le (H w.1)) hn
    have h3 := abs_mul_mul_le (c := ell1 s) hn (abs_d_le (Y s w))
    rw [mul_one] at h2 h3
    exact (abs_add_le _ _).trans (add_le_add ((abs_add_le _ _).trans (add_le_add h1 h2)) h3)
  have hA : |Ar s w + disp2 s * Real.tanh (Y s w)| ≤ |w.2| + |s| + |disp2 s| := by
    have h1 : |rotT s w.1 * w.2| ≤ |w.2| := by
      rw [abs_mul]
      exact mul_le_of_le_one_left (abs_nonneg _) ht
    have h2 : |s * Real.tanh (H w.1)| ≤ |s| := by
      rw [abs_mul]
      exact mul_le_of_le_one_right (abs_nonneg _) (Real.abs_tanh_lt_one _).le
    have h3 : |disp2 s * Real.tanh (Y s w)| ≤ |disp2 s| := by
      rw [abs_mul]
      exact mul_le_of_le_one_right (abs_nonneg _) (Real.abs_tanh_lt_one _).le
    exact (abs_add_le _ _).trans (add_le_add ((abs_add_le _ _).trans (add_le_add h1 h2)) h3)
  have hB : |rotN s w.1 * lam2 s w * kS (mu2 s w) (v2 s + lam2 s w ^ 2)| ≤ |lam2 s w| := by
    rw [abs_mul, abs_mul]
    exact (mul_le_of_le_one_right (by positivity) (abs_kS_le _ _)).trans
      (mul_le_of_le_one_left (abs_nonneg _) hn)
  have hC : |(Ar s w + disp2 s * Real.tanh (Y s w)) * mS (mu2 s w) (v2 s + lam2 s w ^ 2)| ≤
      |w.2| + |s| + |disp2 s| := by
    rw [abs_mul]
    exact (mul_le_of_le_one_right (abs_nonneg _) (abs_mS_le _ _)).trans hA
  rw [f2Int]
  linarith [abs_add_le ((Ar s w + disp2 s * Real.tanh (Y s w)) * mS (mu2 s w) (v2 s + lam2 s w ^ 2))
    (rotN s w.1 * lam2 s w * kS (mu2 s w) (v2 s + lam2 s w ^ 2))]

#print axioms k0_eq
#print axioms kh_eq
#print axioms mB_eq
#print axioms Q2_eq
#print axioms mN_eq
#print axioms column_envelope
#print axioms integrable_column3_reduce
#print axioms integrable_mN_reduce
#print axioms v2_nonneg
#print axioms planeRot_measurePreserving
#print axioms f2_eq
#print axioms integrable_f2Int
#print axioms f2Int_envelope

end TensorEngine.LearningRateTransfer.Instance

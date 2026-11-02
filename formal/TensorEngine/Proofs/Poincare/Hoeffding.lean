/- One-dimensional Gaussian Poincare inequality with the sharp constant 1 (Hoeffding covariance kernel):
   Var g = ½ E (g X - g Y)² ≤ ½ E (X - Y) ∫_Y^X g'² = E g'², since ½ E[kern s X Y] = φ(s). -/
import Mathlib.MeasureTheory.Integral.IntegralEqImproper
import TensorEngine.Proofs.Poincare.Defs
open MeasureTheory ProbabilityTheory
noncomputable section
namespace TensorEngine.Poincare

/-- The standard Gaussian density. -/
abbrev phi : ℝ → ℝ := gaussianPDFReal 0 1

/-- The density in closed form. -/
lemma phi_eq : phi = fun x => (√(2 * Real.pi))⁻¹ * Real.exp (-(x ^ 2 / 2)) := by
  simp [phi, gaussianPDFReal_def, neg_div]

/-- `φ' = -x φ`. -/
lemma hasDerivAt_phi (x : ℝ) : HasDerivAt phi (-x * phi x) x := by
  have h : HasDerivAt (fun x : ℝ => -(x ^ 2 / 2)) (-x) x := by
    convert ((hasDerivAt_pow 2 x).div_const 2).neg using 1
    simp
  rw [phi_eq]
  convert (h.exp).const_mul (√(2 * Real.pi))⁻¹ using 1
  ring

/-- `φ(x) → 0` as `x → ∞`. -/
lemma tendsto_phi : Filter.Tendsto phi Filter.atTop (nhds 0) := by
  have h : Filter.Tendsto (fun x : ℝ => -(x ^ 2 / 2)) Filter.atTop Filter.atBot :=
    Filter.tendsto_neg_atTop_atBot.comp
      ((Filter.tendsto_pow_atTop two_ne_zero).atTop_div_const (by norm_num))
  simpa [phi_eq] using (Real.tendsto_exp_atBot.comp h).const_mul (√(2 * Real.pi))⁻¹

/-- Gaussian integrability, as integrability against the density. -/
lemma integrable_phi_mul {f : ℝ → ℝ} (hf : Integrable f (gaussianReal 0 1)) :
    Integrable (fun x => phi x * f x) := by
  rw [gaussianReal_of_var_ne_zero _ one_ne_zero,
    integrable_withDensity_iff_integrable_smul' (measurable_gaussianPDF _ _)
      (ae_of_all _ fun _ => gaussianPDF_lt_top)] at hf
  simpa [toReal_gaussianPDF] using hf

/-- `E[X 1[X ≥ s]] = φ(s)`. -/
lemma integral_mul_indicator (s : ℝ) :
    ∫ x, x * (if s ≤ x then 1 else 0) ∂gaussianReal 0 1 = phi s := by
  rw [integral_gaussianReal_eq_integral_smul one_ne_zero]
  have h : ∀ x : ℝ, phi x • (x * (if s ≤ x then 1 else 0)) =
      (Set.Ici s).indicator (fun x => x * phi x) x := by
    intro x
    by_cases hx : s ≤ x <;> simp [hx, mul_comm]
  simp_rw [h]
  rw [integral_indicator measurableSet_Ici, integral_Ici_eq_integral_Ioi]
  have hint : Integrable (fun x => x * phi x) := by
    simpa [mul_comm] using integrable_phi_mul (f := id)
      (MemLp.integrable le_rfl (memLp_id_gaussianReal (μ := 0) (v := 1) 1))
  have := integral_Ioi_of_hasDerivAt_of_tendsto' (a := s) (f := fun x => -phi x) (f' := fun x => x * phi x)
    (fun x _ => (hasDerivAt_phi x).neg.congr_deriv (by ring)) hint.integrableOn
    (by simpa using tendsto_phi.neg)
  simpa using this

/-- `(x - y) (1[s ≤ x] - 1[s ≤ y])`: nonnegative, supported where `s` lies between `x` and `y`. -/
def kern (s x y : ℝ) : ℝ := (x - y) * ((if s ≤ x then 1 else 0) - (if s ≤ y then 1 else 0))

lemma kern_nonneg (s x y : ℝ) : 0 ≤ kern s x y := by
  unfold kern
  split_ifs <;> simp <;> linarith

lemma integral_kern (s : ℝ) :
    ∫ p, kern s p.1 p.2 ∂((gaussianReal 0 1).prod (gaussianReal 0 1)) = 2 * phi s := by
  set γ := gaussianReal 0 1
  set A : ℝ → ℝ := fun x => if s ≤ x then 1 else 0 with hA
  have hAm : Measurable A := Measurable.ite measurableSet_Ici measurable_const measurable_const
  have hid : Integrable (fun x : ℝ => x) γ :=
    MemLp.integrable le_rfl (memLp_id_gaussianReal (μ := 0) (v := 1) 1)
  have hAi : Integrable A γ :=
    Integrable.of_bound hAm.aestronglyMeasurable 1 (ae_of_all _ fun x => by
      simp only [hA]
      split_ifs <;> simp)
  have hxA : Integrable (fun x => x * A x) γ :=
    Integrable.mono' hid.norm (measurable_id.mul hAm).aestronglyMeasurable
      (ae_of_all _ fun x => by
        simp only [hA, norm_mul]
        split_ifs <;> simp)
  have h1 : Integrable (fun _ : ℝ => (1 : ℝ)) γ := integrable_const 1
  have key : ∀ p : ℝ × ℝ, kern s p.1 p.2 =
      ((p.1 * A p.1) * 1 - p.1 * A p.2) - (A p.1 * p.2 - 1 * (p.2 * A p.2)) := by
    intro p
    simp only [kern, hA]
    ring
  have i1 : Integrable (fun p : ℝ × ℝ => p.1 * A p.1 * 1) (γ.prod γ) :=
    Integrable.mul_prod (f := fun x => x * A x) (g := fun _ => (1 : ℝ)) hxA h1
  have i2 : Integrable (fun p : ℝ × ℝ => p.1 * A p.2) (γ.prod γ) :=
    Integrable.mul_prod (f := fun x => x) (g := A) hid hAi
  have i3 : Integrable (fun p : ℝ × ℝ => A p.1 * p.2) (γ.prod γ) :=
    Integrable.mul_prod (f := A) (g := fun x => x) hAi hid
  have i4 : Integrable (fun p : ℝ × ℝ => 1 * (p.2 * A p.2)) (γ.prod γ) :=
    Integrable.mul_prod (f := fun _ => (1 : ℝ)) (g := fun x => x * A x) h1 hxA
  have e1 : ∫ p : ℝ × ℝ, p.1 * A p.1 * 1 ∂γ.prod γ = (∫ x, x * A x ∂γ) * ∫ _ : ℝ, (1 : ℝ) ∂γ :=
    integral_prod_mul (fun x => x * A x) (fun _ => 1)
  have e2 : ∫ p : ℝ × ℝ, p.1 * A p.2 ∂γ.prod γ = (∫ x, x ∂γ) * ∫ x, A x ∂γ :=
    integral_prod_mul (fun x => x) A
  have e3 : ∫ p : ℝ × ℝ, A p.1 * p.2 ∂γ.prod γ = (∫ x, A x ∂γ) * ∫ x, x ∂γ :=
    integral_prod_mul A (fun x => x)
  have e4 : ∫ p : ℝ × ℝ, 1 * (p.2 * A p.2) ∂γ.prod γ = (∫ _ : ℝ, (1 : ℝ) ∂γ) * ∫ x, x * A x ∂γ :=
    integral_prod_mul (fun _ => 1) (fun x => x * A x)
  have hx0 : ∫ x, x ∂γ = 0 := integral_id_gaussianReal
  have hJ : ∫ x, x * A x ∂γ = phi s := integral_mul_indicator s
  simp_rw [key]
  rw [integral_sub (f := fun p : ℝ × ℝ => p.1 * A p.1 * 1 - p.1 * A p.2)
      (g := fun p : ℝ × ℝ => A p.1 * p.2 - 1 * (p.2 * A p.2)) (i1.sub i2) (i3.sub i4),
    integral_sub i1 i2, integral_sub i3 i4, e1, e2, e3, e4, hx0, hJ]
  simp
  ring
lemma kern_comm (s x y : ℝ) : kern s x y = kern s y x := by
  unfold kern
  ring

/-- Cauchy-Schwarz on `[y, x]` for the increment of `g`. -/
lemma sq_le_integral {g g' : ℝ → ℝ} (hg : ∀ x, HasDerivAt g (g' x) x) (hg' : Continuous g') {y x : ℝ}
    (h : y ≤ x) : (g x - g y) ^ 2 ≤ (x - y) * ∫ s in y..x, g' s ^ 2 := by
  have hD : ∫ s in y..x, g' s = g x - g y :=
    intervalIntegral.integral_eq_sub_of_hasDerivAt (fun x _ => hg x) (hg'.intervalIntegrable _ _)
  rcases h.eq_or_lt with rfl | hlt
  · simp
  set c := (g x - g y) / (x - y)
  have hL : 0 < x - y := sub_pos.2 hlt
  have hnn : 0 ≤ ∫ s in y..x, (g' s - c) ^ 2 :=
    intervalIntegral.integral_nonneg h fun s _ => sq_nonneg _
  have hexp : ∫ s in y..x, (g' s - c) ^ 2 =
      (∫ s in y..x, g' s ^ 2) - 2 * c * (g x - g y) + c ^ 2 * (x - y) := by
    have e : ∀ s, (g' s - c) ^ 2 = g' s ^ 2 - 2 * c * g' s + c ^ 2 := fun s => by ring
    have i1 : IntervalIntegrable (fun s => g' s ^ 2) volume y x := (hg'.pow 2).intervalIntegrable _ _
    have i2 : IntervalIntegrable (fun s => 2 * c * g' s) volume y x :=
      (continuous_const.mul hg').intervalIntegrable _ _
    simp_rw [e]
    rw [intervalIntegral.integral_add (i1.sub i2) intervalIntegrable_const,
      intervalIntegral.integral_sub i1 i2, intervalIntegral.integral_const_mul, hD]
    simp
    ring
  rw [hexp] at hnn
  have : c * (x - y) = g x - g y := by
    simp only [c]
    field_simp
  nlinarith [this]

lemma ofReal_sq_le {g g' : ℝ → ℝ} (hg : ∀ x, HasDerivAt g (g' x) x) (hg' : Continuous g') (x y : ℝ) :
    ENNReal.ofReal ((g x - g y) ^ 2) ≤ ∫⁻ s, ENNReal.ofReal (g' s ^ 2) * ENNReal.ofReal (kern s x y) := by
  wlog h : y ≤ x generalizing x y
  · rw [show (g x - g y) ^ 2 = (g y - g x) ^ 2 by ring]
    simp_rw [kern_comm _ x y]
    exact this y x (not_le.1 h).le
  have hk : ∀ s, ENNReal.ofReal (g' s ^ 2) * ENNReal.ofReal (kern s x y) =
      (Set.Ioc y x).indicator (fun s => ENNReal.ofReal (g' s ^ 2) * ENNReal.ofReal (x - y)) s := by
    intro s
    by_cases hs : s ∈ Set.Ioc y x
    · have : kern s x y = x - y := by
        simp [kern, hs.2, not_le.2 hs.1]
      simp [hs, this]
    · have : kern s x y = 0 := by
        by_cases h1 : s ≤ y
        · simp [kern, h1, h1.trans h]
        · have h2 : x < s := lt_of_not_ge fun h2 => hs ⟨not_le.1 h1, h2⟩
          simp [kern, not_le.2 h2, not_le.2 (h2.trans_le' h)]
      simp [hs, this]
  simp_rw [hk]
  have hGi : IntegrableOn (fun s => g' s ^ 2) (Set.Ioc y x) := (hg'.pow 2).integrableOn_Ioc
  rw [lintegral_indicator measurableSet_Ioc, lintegral_mul_const _ (by fun_prop),
    ← ofReal_integral_eq_lintegral_ofReal hGi (ae_of_all _ fun s => sq_nonneg _),
    ← ENNReal.ofReal_mul (by positivity), ← intervalIntegral.integral_of_le h, mul_comm]
  exact ENNReal.ofReal_le_ofReal (sq_le_integral hg hg' h)
lemma measurable_kern : Measurable fun q : ℝ × ℝ × ℝ => kern q.1 q.2.1 q.2.2 := by
  unfold kern
  have hA : ∀ f g : ℝ × ℝ × ℝ → ℝ, Measurable f → Measurable g →
      Measurable fun q => if f q ≤ g q then (1 : ℝ) else 0 := fun f g hf hg =>
    Measurable.ite (measurableSet_le hf hg) measurable_const measurable_const
  exact (measurable_snd.fst.sub measurable_snd.snd).mul
    ((hA _ _ measurable_fst measurable_snd.fst).sub (hA _ _ measurable_fst measurable_snd.snd))

lemma integrable_kern (s : ℝ) :
    Integrable (fun p : ℝ × ℝ => kern s p.1 p.2) ((gaussianReal 0 1).prod (gaussianReal 0 1)) := by
  set γ := gaussianReal 0 1
  have hid : Integrable (fun x : ℝ => |x|) γ :=
    (MemLp.integrable le_rfl (memLp_id_gaussianReal (μ := 0) (v := 1) 1)).norm
  have h1 : Integrable (fun _ : ℝ => (1 : ℝ)) γ := integrable_const 1
  have hb : Integrable (fun p : ℝ × ℝ => |p.1| * 1 + 1 * |p.2|) (γ.prod γ) :=
    (Integrable.mul_prod (f := fun x => |x|) (g := fun _ => (1 : ℝ)) hid h1).add
      (Integrable.mul_prod (f := fun _ => (1 : ℝ)) (g := fun x => |x|) h1 hid)
  refine hb.mono' ((measurable_kern.comp (measurable_const.prodMk measurable_id)).aestronglyMeasurable)
    (ae_of_all _ fun p => ?_)
  simp only [kern, norm_mul, Real.norm_eq_abs, mul_one, one_mul]
  have hi : |(if s ≤ p.1 then (1 : ℝ) else 0) - if s ≤ p.2 then 1 else 0| ≤ 1 := by
    split_ifs <;> simp
  exact (mul_le_of_le_one_right (abs_nonneg _) hi).trans (abs_sub _ _)
/-- `Var g = ½ E (g X - g Y)²` for independent copies. -/
lemma gvar_eq_half {g : ℝ → ℝ} (h2 : MemLp g 2 (gaussianReal 0 1)) :
    gvar (gaussianReal 0 1) g =
      (∫ p : ℝ × ℝ, (g p.1 - g p.2) ^ 2 ∂(gaussianReal 0 1).prod (gaussianReal 0 1)) / 2 := by
  set γ := gaussianReal 0 1
  have hg : Integrable g γ := h2.integrable (by norm_num)
  have hg2 : Integrable (fun x => g x ^ 2) γ := h2.integrable_sq
  have h1 : Integrable (fun _ : ℝ => (1 : ℝ)) γ := integrable_const 1
  set m := ∫ y, g y ∂γ
  have hv : gvar γ g = (∫ x, g x ^ 2 ∂γ) - m ^ 2 := by
    have e : ∀ x, (g x - m) ^ 2 = g x ^ 2 - 2 * m * g x + m ^ 2 := fun x => by ring
    unfold gvar
    show ∫ x, (g x - m) ^ 2 ∂γ = _
    simp_rw [e]
    rw [integral_add (f := fun x => g x ^ 2 - 2 * m * g x) (g := fun _ => m ^ 2)
        (hg2.sub (hg.const_mul (2 * m))) (integrable_const _),
      integral_sub hg2 (hg.const_mul (2 * m)), integral_const_mul]
    simp
    ring
  have i1 : Integrable (fun p : ℝ × ℝ => g p.1 ^ 2 * 1) (γ.prod γ) :=
    Integrable.mul_prod (f := fun x => g x ^ 2) (g := fun _ => (1 : ℝ)) hg2 h1
  have i2 : Integrable (fun p : ℝ × ℝ => 1 * g p.2 ^ 2) (γ.prod γ) :=
    Integrable.mul_prod (f := fun _ => (1 : ℝ)) (g := fun x => g x ^ 2) h1 hg2
  have i3 : Integrable (fun p : ℝ × ℝ => 2 * (g p.1 * g p.2)) (γ.prod γ) :=
    (Integrable.mul_prod (f := g) (g := g) hg hg).const_mul 2
  have e1 : ∫ p : ℝ × ℝ, g p.1 ^ 2 * 1 ∂γ.prod γ = (∫ x, g x ^ 2 ∂γ) * ∫ _ : ℝ, (1 : ℝ) ∂γ :=
    integral_prod_mul (fun x => g x ^ 2) (fun _ => 1)
  have e2 : ∫ p : ℝ × ℝ, 1 * g p.2 ^ 2 ∂γ.prod γ = (∫ _ : ℝ, (1 : ℝ) ∂γ) * ∫ x, g x ^ 2 ∂γ :=
    integral_prod_mul (fun _ => 1) (fun x => g x ^ 2)
  have e3 : ∫ p : ℝ × ℝ, g p.1 * g p.2 ∂γ.prod γ = m * m := integral_prod_mul g g
  have e : ∀ p : ℝ × ℝ,
      (g p.1 - g p.2) ^ 2 = g p.1 ^ 2 * 1 + 1 * g p.2 ^ 2 - 2 * (g p.1 * g p.2) := fun p => by ring
  simp_rw [e]
  rw [integral_sub (f := fun p : ℝ × ℝ => g p.1 ^ 2 * 1 + 1 * g p.2 ^ 2)
      (g := fun p : ℝ × ℝ => 2 * (g p.1 * g p.2)) (i1.add i2) i3, integral_add i1 i2, e1, e2, integral_const_mul, e3, hv]
  simp
  ring

lemma lintegral_kern (s : ℝ) :
    ∫⁻ p : ℝ × ℝ, ENNReal.ofReal (kern s p.1 p.2) ∂(gaussianReal 0 1).prod (gaussianReal 0 1) =
      ENNReal.ofReal (2 * phi s) := by
  rw [← ofReal_integral_eq_lintegral_ofReal (integrable_kern s) (ae_of_all _ fun p => kern_nonneg _ _ _),
    integral_kern]

/-- **Gaussian Poincaré inequality** in one dimension, with the sharp constant 1. -/
theorem gaussian_poincare_one {g g' : ℝ → ℝ} (hg : ∀ x, HasDerivAt g (g' x) x) (hg' : Continuous g')
    (h2 : MemLp g 2 (gaussianReal 0 1)) (h2' : MemLp g' 2 (gaussianReal 0 1)) :
    gvar (gaussianReal 0 1) g ≤ ∫ x, (g' x) ^ 2 ∂gaussianReal 0 1 := by
  set γ := gaussianReal 0 1
  have hG : Integrable (fun x => g' x ^ 2) γ := h2'.integrable_sq
  have hgc : Continuous g := continuous_iff_continuousAt.2 fun x => (hg x).continuousAt
  have hF : Measurable fun p : ℝ × ℝ => (g p.1 - g p.2) ^ 2 := by fun_prop
  have hlin : ∫⁻ s, ENNReal.ofReal (g' s ^ 2) * ENNReal.ofReal (2 * phi s) =
      2 * ENNReal.ofReal (∫ x, g' x ^ 2 ∂γ) := by
    rw [ofReal_integral_eq_lintegral_ofReal hG (ae_of_all _ fun x => sq_nonneg _),
      show γ = volume.withDensity (gaussianPDF 0 1) from gaussianReal_of_var_ne_zero _ one_ne_zero,
      lintegral_withDensity_eq_lintegral_mul _ (measurable_gaussianPDF _ _) (by fun_prop),
      ← lintegral_const_mul' _ _ (by norm_num)]
    refine lintegral_congr fun s => ?_
    simp only [Pi.mul_apply, gaussianPDF_def, ENNReal.ofReal_mul zero_le_two, ENNReal.ofReal_ofNat]
    ring
  have hle : ∫⁻ p : ℝ × ℝ, ENNReal.ofReal ((g p.1 - g p.2) ^ 2) ∂γ.prod γ ≤
      2 * ENNReal.ofReal (∫ x, g' x ^ 2 ∂γ) := by
    calc _ ≤ ∫⁻ p : ℝ × ℝ, (∫⁻ s, ENNReal.ofReal (g' s ^ 2) * ENNReal.ofReal (kern s p.1 p.2)) ∂γ.prod γ :=
          lintegral_mono fun p => ofReal_sq_le hg hg' p.1 p.2
      _ = ∫⁻ s, ∫⁻ p : ℝ × ℝ, ENNReal.ofReal (g' s ^ 2) * ENNReal.ofReal (kern s p.1 p.2) ∂γ.prod γ := by
          refine lintegral_lintegral_swap ?_
          exact (((hg'.measurable.pow_const 2).ennreal_ofReal.comp measurable_snd).mul
            ((measurable_kern.comp (measurable_snd.prodMk measurable_fst)).ennreal_ofReal)).aemeasurable
      _ = ∫⁻ s, ENNReal.ofReal (g' s ^ 2) * ENNReal.ofReal (2 * phi s) := by
          refine lintegral_congr fun s => ?_
          have hm : Measurable fun p : ℝ × ℝ => ENNReal.ofReal (kern s p.1 p.2) :=
            (measurable_kern.comp (measurable_const.prodMk measurable_id)).ennreal_ofReal
          rw [lintegral_const_mul _ hm, lintegral_kern]
      _ = _ := hlin
  have hint : ∫ p : ℝ × ℝ, (g p.1 - g p.2) ^ 2 ∂γ.prod γ ≤ 2 * ∫ x, g' x ^ 2 ∂γ := by
    rw [integral_eq_lintegral_of_nonneg_ae (ae_of_all _ fun p => sq_nonneg _) hF.aestronglyMeasurable]
    have := ENNReal.toReal_mono (by finiteness) hle
    rwa [ENNReal.toReal_mul, ENNReal.toReal_ofReal (integral_nonneg fun x => sq_nonneg _)] at this
  rw [gvar_eq_half h2]
  linarith
end TensorEngine.Poincare

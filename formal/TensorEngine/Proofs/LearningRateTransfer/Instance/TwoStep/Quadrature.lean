import TensorEngine.Proofs.LearningRateTransfer.Instance.Window.Quadrature

/-! Quadrature inputs of the two-step certificate: Simpson's rule with a fourth-derivative bound (`simpson_rule`), its
tensor product on a rectangle (`simpson_rule₂`), the flat rule on a rectangle (`flat_rule₂`), and Gaussian tails of
integrands with quadratic envelopes in one and two dimensions (`gaussian_tail_poly`, `gaussian_tail_poly₂`). -/

open MeasureTheory ProbabilityTheory Set
open TensorEngine.Ops TensorEngine.Gelu

noncomputable section

namespace TensorEngine.LearningRateTransfer.Instance.TwoStep

open Window

/-! ### Simpson's rule -/

/-- Integrating a derivative bound c sᵏ from a zero at 0. -/
lemma abs_le_of_hasDerivAt {G G' : ℝ → ℝ} {h c t : ℝ} {k : ℕ} (h0 : G 0 = 0)
    (hd : ∀ s ∈ Icc 0 h, HasDerivAt G (G' s) s) (hb : ∀ s ∈ Icc 0 h, |G' s| ≤ c * s ^ k)
    (ht : t ∈ Icc 0 h) : |G t| ≤ c * t ^ (k + 1) / (k + 1) := by
  have hB : ∀ s, HasDerivAt (fun s => c * s ^ (k + 1) / (k + 1)) (c * s ^ k) s := fun s => by
    refine (((hasDerivAt_pow (k + 1) s).const_mul c).div_const _).congr_deriv ?_
    push_cast
    field_simp
  have := image_norm_le_of_norm_deriv_right_le_deriv_boundary' (a := 0) (b := t) (f := G) (f' := G')
    (fun s hs => (hd s ⟨hs.1, hs.2.trans ht.2⟩).continuousAt.continuousWithinAt)
    (fun s hs => (hd s ⟨hs.1, hs.2.le.trans ht.2⟩).hasDerivWithinAt)
    (B := fun s => c * s ^ (k + 1) / (k + 1)) (B' := fun s => c * s ^ k) (by simp [h0])
    (fun s _ => (hB s).continuousAt.continuousWithinAt) (fun s _ => (hB s).hasDerivWithinAt)
    (fun s hs => by simpa [Real.norm_eq_abs] using hb s ⟨hs.1, hs.2.le.trans ht.2⟩) ⟨ht.1, le_rfl⟩
  simpa [Real.norm_eq_abs] using this

/-- Simpson's rule with a fourth-derivative bound, by the symmetric error E(t) on [m − t, m + t]:
    E(0) = E′(0) = E″(0) = 0 and |E‴(t)| ≤ 2M t²/3. -/
theorem simpson_rule {f f₁ f₂ f₃ f₄ : ℝ → ℝ} {l r M : ℝ} (hlr : l ≤ r)
    (h₁ : ∀ x ∈ Icc l r, HasDerivAt f (f₁ x) x) (h₂ : ∀ x ∈ Icc l r, HasDerivAt f₁ (f₂ x) x)
    (h₃ : ∀ x ∈ Icc l r, HasDerivAt f₂ (f₃ x) x) (h₄ : ∀ x ∈ Icc l r, HasDerivAt f₃ (f₄ x) x)
    (hM : ∀ x ∈ Icc l r, |f₄ x| ≤ M) :
    |(∫ x in l..r, f x) - (r - l) / 6 * (f l + 4 * f ((l + r) / 2) + f r)| ≤ M * (r - l) ^ 5 / 2880 := by
  set m := (l + r) / 2 with hm
  set h := (r - l) / 2 with hh
  have hp : ∀ t ∈ Icc 0 h, m + t ∈ Icc l r := fun t ht => ⟨by linarith [ht.1], by linarith [ht.2]⟩
  have hn : ∀ t ∈ Icc 0 h, m - t ∈ Icc l r := fun t ht => ⟨by linarith [ht.2], by linarith [ht.1]⟩
  have dp : ∀ {g g' : ℝ → ℝ}, (∀ x ∈ Icc l r, HasDerivAt g (g' x) x) → ∀ t ∈ Icc 0 h,
      HasDerivAt (fun t => g (m + t)) (g' (m + t)) t := fun hg t ht => (hg _ (hp t ht)).comp_const_add m t
  have dn : ∀ {g g' : ℝ → ℝ}, (∀ x ∈ Icc l r, HasDerivAt g (g' x) x) → ∀ t ∈ Icc 0 h,
      HasDerivAt (fun t => g (m - t)) (-g' (m - t)) t := fun hg t ht => (hg _ (hn t ht)).comp_const_sub m t
  -- f extended continuously off [l, r], so that its primitive Φ is differentiable everywhere
  have hfc : ContinuousOn f (Icc l r) := fun x hx => (h₁ x hx).continuousAt.continuousWithinAt
  set fe := IccExtend hlr ((Icc l r).domRestrict f)
  have hfe : Continuous fe := continuous_IccExtend_iff.mpr (continuousOn_iff_continuous_domRestrict.mp hfc)
  have hfe_eq : ∀ x ∈ Icc l r, fe x = f x := fun x hx => IccExtend_of_mem hlr _ hx
  set Φ := fun u => ∫ x in m..u, fe x
  have hΦ : ∀ u, HasDerivAt Φ (fe u) u := fun u => (hfe.integral_hasStrictDerivAt m u).hasDerivAt
  set E := fun t => Φ (m + t) - Φ (m - t) - t / 3 * (f (m - t) + 4 * f m + f (m + t))
  set E₁ := fun t => 2 / 3 * (f (m + t) + f (m - t)) - 4 / 3 * f m - t / 3 * (f₁ (m + t) - f₁ (m - t))
  set E₂ := fun t => 1 / 3 * (f₁ (m + t) - f₁ (m - t)) - t / 3 * (f₂ (m + t) + f₂ (m - t))
  set E₃ := fun t => -(t / 3 * (f₃ (m + t) - f₃ (m - t)))
  have hE : ∀ t ∈ Icc 0 h, HasDerivAt E (E₁ t) t := fun t ht => by
    have := (((hΦ (m + t)).comp_const_add m t).sub ((hΦ (m - t)).comp_const_sub m t)).sub
      (((hasDerivAt_id t).div_const 3).mul (((dn h₁ t ht).add_const (4 * f m)).add (dp h₁ t ht)))
    refine this.congr_deriv ?_
    simp only [E₁, id, Pi.add_apply, hfe_eq _ (hp t ht), hfe_eq _ (hn t ht)]
    ring
  have hE₁ : ∀ t ∈ Icc 0 h, HasDerivAt E₁ (E₂ t) t := fun t ht => by
    have := ((((dp h₁ t ht).add (dn h₁ t ht)).const_mul (2 / 3)).sub_const (4 / 3 * f m)).sub
      (((hasDerivAt_id t).div_const 3).mul ((dp h₂ t ht).sub (dn h₂ t ht)))
    refine this.congr_deriv ?_
    simp only [E₂, id, Pi.sub_apply]
    ring
  have hE₂ : ∀ t ∈ Icc 0 h, HasDerivAt E₂ (E₃ t) t := fun t ht => by
    have := (((dp h₂ t ht).sub (dn h₂ t ht)).const_mul (1 / 3)).sub
      (((hasDerivAt_id t).div_const 3).mul ((dp h₃ t ht).add (dn h₃ t ht)))
    refine this.congr_deriv ?_
    simp only [E₃, id, Pi.add_apply]
    ring
  have hb₃ : ∀ t ∈ Icc 0 h, |E₃ t| ≤ 2 * M / 3 * t ^ 2 := fun t ht => by
    have hmvt := (convex_Icc l r).norm_image_sub_le_of_norm_hasDerivWithin_le (f := f₃) (f' := f₄) (C := M)
      (fun z hz => (h₄ z hz).hasDerivWithinAt) (fun z hz => by simpa using hM z hz) (hn t ht) (hp t ht)
    have e : m + t - (m - t) = 2 * t := by ring
    rw [Real.norm_eq_abs, Real.norm_eq_abs, e, abs_of_nonneg (by linarith [ht.1] : (0 : ℝ) ≤ 2 * t)] at hmvt
    simp only [E₃, abs_neg, abs_mul, abs_div, abs_of_nonneg ht.1, abs_of_pos (by norm_num : (0 : ℝ) < 3)]
    nlinarith [ht.1]
  have hb₂ : ∀ t ∈ Icc 0 h, |E₂ t| ≤ 2 * M / 9 * t ^ 3 := fun t ht => by
    refine (abs_le_of_hasDerivAt (k := 2) (by simp [E₂]) hE₂ hb₃ ht).trans_eq ?_
    push_cast
    ring
  have hE₁0 : E₁ 0 = 0 := by
    simp only [E₁, add_zero, sub_zero]
    ring
  have hb₁ : ∀ t ∈ Icc 0 h, |E₁ t| ≤ M / 18 * t ^ 4 := fun t ht => by
    refine (abs_le_of_hasDerivAt (k := 3) hE₁0 hE₁ hb₂ ht).trans_eq ?_
    push_cast
    ring
  have hh0 : h ∈ Icc 0 h := ⟨by linarith, le_rfl⟩
  have hb := abs_le_of_hasDerivAt (k := 4) (by simp [E]) hE hb₁ hh0
  have el : m - h = l := by
    rw [hm, hh]
    ring
  have er : m + h = r := by
    rw [hm, hh]
    ring
  have hint : (∫ x in l..r, f x) = Φ r - Φ l := by
    rw [intervalIntegral.integral_interval_sub_left (hfe.intervalIntegrable _ _) (hfe.intervalIntegrable _ _)]
    exact intervalIntegral.integral_congr fun x hx => (hfe_eq x (by rwa [uIcc_of_le hlr] at hx)).symm
  have hEh : E h = (∫ x in l..r, f x) - (r - l) / 6 * (f l + 4 * f m + f r) := by
    simp only [E, el, er, hint]
    rw [hh]
    ring
  rw [← hEh]
  refine hb.trans_eq ?_
  rw [hh]
  push_cast
  ring

/-! ### The tensor-product Simpson rule and the flat rule on a rectangle -/

/-- The Simpson weights (r − l)/6 · (1, 4, 1). -/
def simpsonW (l r : ℝ) : Fin 3 → ℝ := ![(r - l) / 6, 2 * (r - l) / 3, (r - l) / 6]

/-- The Simpson nodes l, (l + r)/2, r. -/
def simpsonX (l r : ℝ) : Fin 3 → ℝ := ![l, (l + r) / 2, r]

lemma simpsonW_nonneg {l r : ℝ} (hlr : l ≤ r) (i : Fin 3) : 0 ≤ simpsonW l r i := by
  have : 0 ≤ r - l := sub_nonneg.mpr hlr
  fin_cases i <;> simp [simpsonW] <;> linarith

lemma sum_simpsonW (l r : ℝ) : ∑ i, simpsonW l r i = r - l := by
  simp [simpsonW, Fin.sum_univ_three]
  ring

lemma simpsonX_mem {l r : ℝ} (hlr : l ≤ r) (i : Fin 3) : simpsonX l r i ∈ Icc l r := by
  fin_cases i <;> simp [simpsonX, hlr]
  constructor <;> linarith

lemma simpson_sum (g : ℝ → ℝ) (l r : ℝ) :
    ∑ i, simpsonW l r i * g (simpsonX l r i) = (r - l) / 6 * (g l + 4 * g ((l + r) / 2) + g r) := by
  simp [simpsonW, simpsonX, Fin.sum_univ_three]
  ring

/-- g has a HasDerivAt chain g₁ … g₄ on [l, r] with |g₄| ≤ M. -/
def Deriv4Bound (g : ℝ → ℝ) (l r M : ℝ) : Prop :=
  ∃ g₁ g₂ g₃ g₄ : ℝ → ℝ, (∀ x ∈ Icc l r, HasDerivAt g (g₁ x) x) ∧ (∀ x ∈ Icc l r, HasDerivAt g₁ (g₂ x) x) ∧
    (∀ x ∈ Icc l r, HasDerivAt g₂ (g₃ x) x) ∧ (∀ x ∈ Icc l r, HasDerivAt g₃ (g₄ x) x) ∧ ∀ x ∈ Icc l r, |g₄ x| ≤ M

lemma Deriv4Bound.continuousOn {g : ℝ → ℝ} {l r M : ℝ} (h : Deriv4Bound g l r M) : ContinuousOn g (Icc l r) := by
  obtain ⟨g₁, -, -, -, h₁, -⟩ := h
  exact fun x hx => (h₁ x hx).continuousAt.continuousWithinAt

lemma Deriv4Bound.simpson {g : ℝ → ℝ} {l r M : ℝ} (h : Deriv4Bound g l r M) (hlr : l ≤ r) :
    |(∫ x in l..r, g x) - ∑ i, simpsonW l r i * g (simpsonX l r i)| ≤ M * (r - l) ^ 5 / 2880 := by
  obtain ⟨g₁, g₂, g₃, g₄, h₁, h₂, h₃, h₄, hM⟩ := h
  rw [simpson_sum]
  exact simpson_rule hlr h₁ h₂ h₃ h₄ hM

/-- The tensor-product Simpson rule, via (I_x − Q_x) ⊗ I_y + Q_x ⊗ (I_y − Q_y) in the order x outer, y inner. -/
theorem simpson_rule₂ {f : ℝ → ℝ → ℝ} {a b c d Mx My : ℝ} (hab : a ≤ b) (hcd : c ≤ d)
    (hf : IntegrableOn (fun w : ℝ × ℝ => f w.1 w.2) (Icc a b ×ˢ Icc c d))
    (hx : ∀ y ∈ Icc c d, Deriv4Bound (fun x => f x y) a b Mx) (hy : ∀ x ∈ Icc a b, Deriv4Bound (f x) c d My) :
    |(∫ w in Icc a b ×ˢ Icc c d, f w.1 w.2) -
        ∑ i, ∑ j, simpsonW a b i * simpsonW c d j * f (simpsonX a b i) (simpsonX c d j)| ≤
      (b - a) * (d - c) * (Mx * (b - a) ^ 4 + My * (d - c) ^ 4) / 2880 := by
  have hIcc : ∀ {l r : ℝ} (g : ℝ → ℝ), l ≤ r → ∫ y in Icc l r, g y = ∫ y in l..r, g y := fun g hlr => by
    rw [intervalIntegral.integral_of_le hlr, integral_Icc_eq_integral_Ioc]
  set Iy := fun x => ∫ y in c..d, f x y
  set Sy := fun x => ∑ j, simpsonW c d j * f x (simpsonX c d j)
  have hfub : (∫ w in Icc a b ×ˢ Icc c d, f w.1 w.2) = ∫ x in a..b, Iy x := by
    rw [Measure.volume_eq_prod, setIntegral_prod _ hf, hIcc _ hab]
    simp only [Iy, hIcc _ hcd]
  have hIy : IntervalIntegrable Iy volume a b := by
    have h := hf
    rw [IntegrableOn, Measure.volume_eq_prod, ← Measure.prod_restrict] at h
    have := h.integral_prod_left
    simp only [hIcc _ hcd] at this
    exact (intervalIntegrable_iff_integrableOn_Icc_of_le hab).mpr this
  have hcol : ∀ j, IntervalIntegrable (fun x => f x (simpsonX c d j)) volume a b := fun j =>
    (hx _ (simpsonX_mem hcd j)).continuousOn.intervalIntegrable_of_Icc hab
  have hSy : IntervalIntegrable Sy volume a b := by
    convert IntervalIntegrable.sum Finset.univ fun j _ => (hcol j).const_mul (simpsonW c d j) using 1
    funext x
    simp [Sy]
  have hswap : ∑ i, ∑ j, simpsonW a b i * simpsonW c d j * f (simpsonX a b i) (simpsonX c d j) =
      ∑ j, simpsonW c d j * ∑ i, simpsonW a b i * f (simpsonX a b i) (simpsonX c d j) := by
    rw [Finset.sum_comm]
    refine Finset.sum_congr rfl fun j _ => ?_
    rw [Finset.mul_sum]
    exact Finset.sum_congr rfl fun i _ => by ring
  have hSint : ∫ x in a..b, Sy x = ∑ j, simpsonW c d j * ∫ x in a..b, f x (simpsonX c d j) := by
    rw [intervalIntegral.integral_finsetSum fun j _ => (hcol j).const_mul _]
    simp_rw [intervalIntegral.integral_const_mul]
  have hsplit : (∫ x in a..b, Iy x) -
      ∑ i, ∑ j, simpsonW a b i * simpsonW c d j * f (simpsonX a b i) (simpsonX c d j) =
      (∫ x in a..b, (Iy x - Sy x)) + ∑ j, simpsonW c d j *
        ((∫ x in a..b, f x (simpsonX c d j)) - ∑ i, simpsonW a b i * f (simpsonX a b i) (simpsonX c d j)) := by
    rw [intervalIntegral.integral_sub hIy hSy, hSint, hswap]
    simp_rw [mul_sub, Finset.sum_sub_distrib]
    ring
  have hinner : |∫ x in a..b, (Iy x - Sy x)| ≤ My * (d - c) ^ 5 / 2880 * (b - a) := by
    have := intervalIntegral.norm_integral_le_of_norm_le_const (a := a) (b := b) (f := fun x => Iy x - Sy x)
      (C := My * (d - c) ^ 5 / 2880) fun x hx => by
        rw [uIoc_of_le hab] at hx
        simpa [Real.norm_eq_abs] using (hy x ⟨hx.1.le, hx.2⟩).simpson hcd
    rwa [Real.norm_eq_abs, abs_of_nonneg (sub_nonneg.mpr hab)] at this
  have houter : |∑ j, simpsonW c d j *
      ((∫ x in a..b, f x (simpsonX c d j)) - ∑ i, simpsonW a b i * f (simpsonX a b i) (simpsonX c d j))| ≤
      (d - c) * (Mx * (b - a) ^ 5 / 2880) := by
    rw [← sum_simpsonW c d, Finset.sum_mul]
    refine (Finset.abs_sum_le_sum_abs _ _).trans (Finset.sum_le_sum fun j _ => ?_)
    rw [abs_mul, abs_of_nonneg (simpsonW_nonneg hcd j)]
    exact mul_le_mul_of_nonneg_left ((hx _ (simpsonX_mem hcd j)).simpson hab) (simpsonW_nonneg hcd j)
  rw [hfub, hsplit]
  refine (abs_add_le _ _).trans ((add_le_add hinner houter).trans_eq ?_)
  ring

/-- The flat rule on a rectangle: |f − v| ≤ ρ there gives |∫ f − area · v| ≤ area · ρ. -/
theorem flat_rule₂ {f : ℝ → ℝ → ℝ} {a b c d v ρ : ℝ} (hab : a ≤ b) (hcd : c ≤ d)
    (hf : IntegrableOn (fun w : ℝ × ℝ => f w.1 w.2) (Icc a b ×ˢ Icc c d))
    (hb : ∀ w ∈ Icc a b ×ˢ Icc c d, |f w.1 w.2 - v| ≤ ρ) :
    |(∫ w in Icc a b ×ˢ Icc c d, f w.1 w.2) - (b - a) * (d - c) * v| ≤ (b - a) * (d - c) * ρ := by
  have hvol : volume (Icc a b ×ˢ Icc c d) = ENNReal.ofReal ((b - a) * (d - c)) := by
    rw [Measure.volume_eq_prod, Measure.prod_prod, Real.volume_Icc, Real.volume_Icc,
      ENNReal.ofReal_mul (sub_nonneg.mpr hab)]
  have hreal : volume.real (Icc a b ×ˢ Icc c d) = (b - a) * (d - c) := by
    rw [measureReal_def, hvol, ENNReal.toReal_ofReal (mul_nonneg (sub_nonneg.mpr hab) (sub_nonneg.mpr hcd))]
  have hfin : volume (Icc a b ×ˢ Icc c d) < ⊤ := by
    rw [hvol]
    exact ENNReal.ofReal_lt_top
  have hsub : (∫ w in Icc a b ×ˢ Icc c d, f w.1 w.2) - (b - a) * (d - c) * v =
      ∫ w in Icc a b ×ˢ Icc c d, (f w.1 w.2 - v) := by
    rw [integral_sub hf (integrableOn_const hfin.ne), setIntegral_const, hreal, smul_eq_mul]
  rw [hsub]
  have := norm_setIntegral_le_of_norm_le_const hfin (f := fun w : ℝ × ℝ => f w.1 w.2 - v)
    fun w hw => by simpa [Real.norm_eq_abs] using hb w hw
  rw [Real.norm_eq_abs, hreal] at this
  linarith

/-! ### Gaussian tails with quadratic envelopes -/

/-- The tail constant 2 (R + 2/R) φ(R), an upper bound on E[(1 + Z²) 1{|Z| > R}]. -/
def tailC (R : ℝ) : ℝ := 2 * (R + 2 / R) * normPdf R

lemma tailC_eight_le : tailC 8 ≤ 2 ^ (-38 : ℤ) := by
  have h := normPdf_eight_le
  have e : tailC 8 = 33 / 16 * (8 * normPdf 8) := by
    unfold tailC
    ring
  rw [e]
  calc 33 / 16 * (8 * normPdf 8) ≤ 33 / 16 * 2 ^ (-40 : ℤ) := by gcongr
    _ ≤ 2 ^ (-38 : ℤ) := by norm_num

/-- (x + 2/x) φ(x) → 0 at +∞, squeezed by 4/x. -/
lemma tendsto_mills_two : Filter.Tendsto (fun x => (x + 2 / x) * normPdf x) Filter.atTop (nhds 0) := by
  have hc : (Real.sqrt (2 * Real.pi))⁻¹ ≤ 1 := inv_le_one_of_one_le₀ (by linarith [sqrt_two_pi_ge])
  have hle : ∀ x : ℝ, 1 ≤ x → (x + 2 / x) * normPdf x ≤ 4 / x := fun x hx => by
    have hx0 : 0 < x := by linarith
    have he := Real.add_one_le_exp (x ^ 2 / 2)
    have hpos := Real.exp_pos (-x ^ 2 / 2)
    have hmul : Real.exp (-x ^ 2 / 2) * Real.exp (x ^ 2 / 2) = 1 := by
      rw [← Real.exp_add, show -x ^ 2 / 2 + x ^ 2 / 2 = 0 by ring, Real.exp_zero]
    have hsq : x ^ 2 * Real.exp (-x ^ 2 / 2) ≤ 2 := by nlinarith
    have hle1 : Real.exp (-x ^ 2 / 2) ≤ 1 := Real.exp_le_one_iff.mpr (by nlinarith)
    have hval : (x + 2 / x) * Real.exp (-x ^ 2 / 2) ≤ 4 / x := by
      rw [le_div_iff₀ hx0]
      have : (x + 2 / x) * Real.exp (-x ^ 2 / 2) * x = x ^ 2 * Real.exp (-x ^ 2 / 2) + 2 * Real.exp (-x ^ 2 / 2) := by
        field_simp
      rw [this]
      linarith
    unfold normPdf
    calc (x + 2 / x) * ((Real.sqrt (2 * Real.pi))⁻¹ * Real.exp (-x ^ 2 / 2))
        = (Real.sqrt (2 * Real.pi))⁻¹ * ((x + 2 / x) * Real.exp (-x ^ 2 / 2)) := by ring
      _ ≤ 1 * (4 / x) := mul_le_mul hc hval (by positivity) zero_le_one
      _ = 4 / x := one_mul _
  have hnn : ∀ x : ℝ, 1 ≤ x → 0 ≤ (x + 2 / x) * normPdf x := fun x hx => by
    have : 0 < x := by linarith
    exact mul_nonneg (by positivity) (normPdf_nonneg x)
  exact tendsto_of_tendsto_of_tendsto_of_le_of_le' tendsto_const_nhds
    (tendsto_const_nhds.div_atTop Filter.tendsto_id) (Filter.eventually_atTop.mpr ⟨1, hnn⟩)
    (Filter.eventually_atTop.mpr ⟨1, hle⟩)

/-- ∫_R^∞ (x² + 1 + 2/x²) φ = (R + 2/R) φ(R) for R > 0, the integrand being −((x + 2/x) φ)′. -/
lemma integral_mills_two {R : ℝ} (hR : 0 < R) :
    IntegrableOn (fun x => (x ^ 2 + 1 + 2 / x ^ 2) * normPdf x) (Ioi R) ∧
      ∫ x in Ioi R, (x ^ 2 + 1 + 2 / x ^ 2) * normPdf x = (R + 2 / R) * normPdf R := by
  have hd : ∀ x ∈ Ici R, HasDerivAt (fun y => -((y + 2 / y) * normPdf y))
      ((x ^ 2 + 1 + 2 / x ^ 2) * normPdf x) x := fun x hx => by
    have hx0 : x ≠ 0 := (hR.trans_le hx).ne'
    have hφ := gaussian_density_deriv x
    rw [gaussianPDFReal_eq_normPdf] at hφ
    have := (((hasDerivAt_id x).add ((hasDerivAt_inv hx0).const_mul 2)).mul hφ).neg
    refine (this.congr_deriv ?_).congr_of_eventuallyEq (Filter.Eventually.of_forall fun y => by simp [div_eq_mul_inv])
    simp only [id, Pi.add_apply]
    field_simp
    ring
  have hpos : ∀ x ∈ Ioi R, 0 ≤ (x ^ 2 + 1 + 2 / x ^ 2) * normPdf x := fun x _ =>
    mul_nonneg (by positivity) (normPdf_nonneg x)
  have ht : Filter.Tendsto (fun y => -((y + 2 / y) * normPdf y)) Filter.atTop (nhds 0) := by
    simpa using tendsto_mills_two.neg
  refine ⟨integrableOn_Ioi_deriv_of_nonneg' hd hpos ht, ?_⟩
  rw [integral_Ioi_of_hasDerivAt_of_nonneg' hd hpos ht]
  simp

/-- A set integral against γ as a Lebesgue integral against its density. -/
lemma setIntegral_gamma (f : ℝ → ℝ) {s : Set ℝ} (hs : MeasurableSet s) :
    ∫ x in s, f x ∂γ = ∫ x in s, gaussianPDFReal 0 1 x * f x := by
  rw [← integral_indicator hs, ← integral_indicator hs, integral_gaussianReal_eq_integral_smul one_ne_zero]
  congr 1
  funext x
  by_cases hx : x ∈ s <;> simp [indicator, hx]

/-- The envelope 1 + x². -/
private def env (x : ℝ) : ℝ := 1 + x ^ 2

private lemma env_pos (x : ℝ) : 0 < env x := by
  unfold env
  positivity

private lemma continuous_env : Continuous env := by
  unfold env
  fun_prop

private lemma env_neg (x : ℝ) : env (-x) = env x := by
  simp [env]

private lemma integrable_env : Integrable env γ :=
  (integrable_const 1).add (by simpa using (memLp_id_gaussianReal' (μ := 0) (v := 1) 2 (by norm_num)).integrable_sq)

private lemma integral_env : ∫ x, env x ∂γ = 2 := by
  have h := variance_eq_integral (μ := γ) (X := id) measurable_id.aemeasurable
  simp only [variance_id_gaussianReal, id, integral_id_gaussianReal, sub_zero] at h
  unfold env
  rw [integral_add (integrable_const 1) (by simpa using (memLp_id_gaussianReal' (μ := 0) (v := 1) 2
    (by norm_num)).integrable_sq), ← h]
  simp
  norm_num

/-- E[(1 + Z²) 1{|Z| > R}] ≤ tailC R. -/
private lemma tail_env_le {R : ℝ} (hR : 0 < R) : ∫ x in (Icc (-R) R)ᶜ, env x ∂γ ≤ tailC R := by
  have hc : (Icc (-R) R)ᶜ = Iio (-R) ∪ Ioi R := by
    ext x
    simp only [mem_compl_iff, mem_Icc, mem_union, mem_Iio, mem_Ioi, not_and_or, not_le]
  have hdisj : Disjoint (Iio (-R)) (Ioi R) :=
    Set.disjoint_left.mpr fun x h1 h2 => by linarith [mem_Iio.mp h1, mem_Ioi.mp h2]
  have hpre : (fun x : ℝ => -x) ⁻¹' Iio (-R) = Ioi R := by
    ext x
    simp
  have hrefl : ∫ x in Iio (-R), env x ∂γ = ∫ x in Ioi R, env x ∂γ := by
    rw [← gamma_reflection.setIntegral_preimage_emb measurableEmbedding_neg env (Iio (-R)), hpre]
    simp_rw [env_neg]
  have hm := integral_mills_two hR
  have hright : ∫ x in Ioi R, env x ∂γ ≤ (R + 2 / R) * normPdf R := by
    have hpt : ∀ x ∈ Ioi R, gaussianPDFReal 0 1 x * env x ≤ (x ^ 2 + 1 + 2 / x ^ 2) * normPdf x := fun x _ => by
      rw [← normPdf_eq_gaussianPDFReal, mul_comm]
      unfold env
      have : 0 ≤ 2 / x ^ 2 := by positivity
      exact mul_le_mul_of_nonneg_right (by linarith) (normPdf_nonneg x)
    have hint : IntegrableOn (fun x => gaussianPDFReal 0 1 x * env x) (Ioi R) :=
      hm.1.mono' ((measurable_gaussianPDFReal 0 1).mul continuous_env.measurable).aestronglyMeasurable
        (ae_restrict_of_forall_mem measurableSet_Ioi fun x hx => by
          rw [Real.norm_eq_abs, abs_of_nonneg (mul_nonneg (gaussianPDFReal_nonneg 0 1 x) (env_pos x).le)]
          exact hpt x hx)
    rw [setIntegral_gamma _ measurableSet_Ioi, ← hm.2]
    exact setIntegral_mono_on hint hm.1 measurableSet_Ioi hpt
  rw [hc, setIntegral_union hdisj measurableSet_Ioi integrable_env.integrableOn integrable_env.integrableOn, hrefl]
  unfold tailC
  linarith

/-- ∫ over [−R, R] of an even integrand against γ is twice ∫ over [0, R]. -/
private lemma setIntegral_Icc_even {g : ℝ → ℝ} (he : ∀ x, g (-x) = g x) (hg : Integrable g γ) {R : ℝ}
    (hR : 0 ≤ R) : ∫ x in Icc (-R) R, g x ∂γ = 2 * ∫ x in Icc 0 R, g x ∂γ := by
  have := nullSingletonClass_gaussianReal (μ := 0) (v := 1) one_ne_zero
  have hpre : (fun x : ℝ => -x) ⁻¹' Ico (-R) 0 = Ioc 0 R := by
    ext x
    simp only [mem_preimage, mem_Ico, mem_Ioc]
    constructor <;> rintro ⟨h1, h2⟩ <;> constructor <;> linarith
  have hneg : ∫ x in Ico (-R) 0, g x ∂γ = ∫ x in Icc 0 R, g x ∂γ := by
    rw [← gamma_reflection.setIntegral_preimage_emb measurableEmbedding_neg g, hpre]
    simp_rw [he]
    exact setIntegral_congr_set Ioc_ae_eq_Icc
  have hdisj : Disjoint (Ico (-R) 0) (Icc 0 R) :=
    Set.disjoint_left.mpr fun x h1 h2 => by linarith [h1.2, h2.1]
  rw [← Ico_union_Icc_eq_Icc (by linarith) hR,
    setIntegral_union hdisj measurableSet_Icc hg.integrableOn hg.integrableOn, hneg]
  ring

/-- The one-dimensional tail: an even continuous g with |g| ≤ A (1 + x²) loses at most A · tailC R outside
    [−R, R]. -/
theorem gaussian_tail_poly {g : ℝ → ℝ} {A R : ℝ} (hc : Continuous g) (he : ∀ x, g (-x) = g x)
    (hb : ∀ x, |g x| ≤ A * (1 + x ^ 2)) (hR : 0 < R) :
    |(∫ x, g x ∂γ) - 2 * ∫ x in (0 : ℝ)..R, g x * gaussianPDFReal 0 1 x| ≤ A * tailC R := by
  have hA : 0 ≤ A := by simpa using (abs_nonneg _).trans (hb 0)
  have hg : Integrable g γ := (integrable_env.const_mul A).mono' hc.aestronglyMeasurable
    (Filter.Eventually.of_forall fun x => by simpa [env, Real.norm_eq_abs] using hb x)
  have hI : ∫ x in (0 : ℝ)..R, g x * gaussianPDFReal 0 1 x = ∫ x in Icc 0 R, g x ∂γ := by
    rw [setIntegral_gamma _ measurableSet_Icc, integral_Icc_eq_integral_Ioc,
      ← intervalIntegral.integral_of_le hR.le]
    simp_rw [mul_comm (g _)]
  have htail : |∫ x in (Icc (-R) R)ᶜ, g x ∂γ| ≤ A * tailC R :=
    calc |∫ x in (Icc (-R) R)ᶜ, g x ∂γ| ≤ ∫ x in (Icc (-R) R)ᶜ, |g x| ∂γ := abs_integral_le_integral_abs
      _ ≤ ∫ x in (Icc (-R) R)ᶜ, A * env x ∂γ :=
        setIntegral_mono_on hg.abs.integrableOn (integrable_env.const_mul A).integrableOn
          measurableSet_Icc.compl fun x _ => hb x
      _ = A * ∫ x in (Icc (-R) R)ᶜ, env x ∂γ := integral_const_mul _ _
      _ ≤ A * tailC R := mul_le_mul_of_nonneg_left (tail_env_le hR) hA
  rw [hI, ← setIntegral_Icc_even he hg hR.le, ← integral_add_compl measurableSet_Icc hg, add_sub_cancel_left]
  exact htail

/-- An integral against γ ⊗ γ as a Lebesgue integral against φ ⊗ φ. -/
lemma integral_gamma_prod (h : ℝ × ℝ → ℝ) :
    ∫ w, h w ∂(γ.prod γ) = ∫ w, h w * (gaussianPDFReal 0 1 w.1 * gaussianPDFReal 0 1 w.2) := by
  have hm := measurable_gaussianPDF 0 1
  rw [show γ = volume.withDensity (gaussianPDF 0 1) from gaussianReal_of_var_ne_zero 0 one_ne_zero,
    prod_withDensity hm hm, integral_withDensity_eq_integral_toReal_smul
      (show Measurable fun z : ℝ × ℝ => gaussianPDF 0 1 z.1 * gaussianPDF 0 1 z.2 from
        (hm.comp measurable_fst).mul (hm.comp measurable_snd))
      (ae_of_all _ fun w => ENNReal.mul_lt_top gaussianPDF_lt_top gaussianPDF_lt_top),
    ← Measure.volume_eq_prod]
  congr 1
  funext w
  rw [ENNReal.toReal_mul, smul_eq_mul, mul_comm]
  simp [gaussianPDF, ENNReal.toReal_ofReal (gaussianPDFReal_nonneg 0 1 _)]

lemma setIntegral_gamma_prod (h : ℝ × ℝ → ℝ) {s : Set (ℝ × ℝ)} (hs : MeasurableSet s) :
    ∫ w in s, h w ∂(γ.prod γ) = ∫ w in s, h w * (gaussianPDFReal 0 1 w.1 * gaussianPDFReal 0 1 w.2) := by
  rw [← integral_indicator hs, ← integral_indicator hs, integral_gamma_prod]
  congr 1
  funext w
  by_cases hw : w ∈ s <;> simp [indicator, hw]

/-- ∫ over [−R, R]² of an integrand even under w ↦ −w is twice ∫ over [0, R] × [−R, R]. -/
private lemma setIntegral_square_even {g : ℝ × ℝ → ℝ} (he : ∀ w, g (-w) = g w) (hg : Integrable g (γ.prod γ))
    {R : ℝ} (hR : 0 ≤ R) :
    ∫ w in Icc (-R) R ×ˢ Icc (-R) R, g w ∂(γ.prod γ) = 2 * ∫ w in Icc 0 R ×ˢ Icc (-R) R, g w ∂(γ.prod γ) := by
  have := nullSingletonClass_gaussianReal (μ := 0) (v := 1) one_ne_zero
  have hP := gamma_reflection.prod gamma_reflection
  have hpre : Prod.map (fun z : ℝ => -z) (fun z : ℝ => -z) ⁻¹' (Ico (-R) 0 ×ˢ Icc (-R) R) =
      Ioc 0 R ×ˢ Icc (-R) R := by
    ext ⟨x, y⟩
    simp only [mem_preimage, Prod.map_apply, mem_prod, mem_Ico, mem_Ioc, mem_Icc]
    constructor <;> rintro ⟨⟨h1, h2⟩, h3, h4⟩ <;> refine ⟨⟨?_, ?_⟩, ?_, ?_⟩ <;> linarith
  have hneg : ∫ w in Ico (-R) 0 ×ˢ Icc (-R) R, g w ∂(γ.prod γ) =
      ∫ w in Icc 0 R ×ˢ Icc (-R) R, g w ∂(γ.prod γ) := by
    rw [← hP.setIntegral_preimage_emb (measurableEmbedding_neg.prodMap measurableEmbedding_neg) g, hpre]
    have hg' : ∀ w : ℝ × ℝ, g (Prod.map (fun z : ℝ => -z) (fun z : ℝ => -z) w) = g w := fun w => he w
    simp_rw [hg']
    exact setIntegral_congr_set (Measure.set_prod_ae_eq Ioc_ae_eq_Icc (ae_eq_refl _))
  have hdisj : Disjoint (Ico (-R) 0) (Icc 0 R) :=
    Set.disjoint_left.mpr fun x h1 h2 => by linarith [h1.2, h2.1]
  have hsplit : Icc (-R) R ×ˢ Icc (-R) R = Ico (-R) 0 ×ˢ Icc (-R) R ∪ Icc 0 R ×ˢ Icc (-R) R := by
    rw [← union_prod, Ico_union_Icc_eq_Icc (by linarith) hR]
  rw [hsplit, setIntegral_union (hdisj.set_prod_left _ _) (measurableSet_Icc.prod measurableSet_Icc) hg.integrableOn
      hg.integrableOn, hneg]
  ring

/-- The two-dimensional tail: a continuous g on ℝ² with g(−w) = g(w) and |g(x, y)| ≤ A (1 + x² + y²) loses at most
    A · 4 tailC R outside [−R, R]², via 1 + x² + y² ≤ (1 + x²)(1 + y²) and a union bound over the two coordinates. -/
theorem gaussian_tail_poly₂ {g : ℝ × ℝ → ℝ} {A R : ℝ} (hc : Continuous g) (he : ∀ w, g (-w) = g w)
    (hb : ∀ w, |g w| ≤ A * (1 + w.1 ^ 2 + w.2 ^ 2)) (hR : 0 < R) :
    |(∫ w, g w ∂(γ.prod γ)) -
        2 * ∫ w in Icc 0 R ×ˢ Icc (-R) R, g w * (gaussianPDFReal 0 1 w.1 * gaussianPDFReal 0 1 w.2)| ≤
      A * (4 * tailC R) := by
  have hA : 0 ≤ A := by simpa using (abs_nonneg _).trans (hb 0)
  set I := Icc (-R) R
  set k := Iᶜ.indicator env
  have hk : Integrable k γ := integrable_env.indicator measurableSet_Icc.compl
  have hk0 : ∀ x, 0 ≤ k x := fun x => indicator_nonneg (fun y _ => (env_pos y).le) x
  have hkk : ∀ w : ℝ × ℝ, A * (1 + w.1 ^ 2 + w.2 ^ 2) ≤ A * (env w.1 * env w.2) := fun w => by
    refine mul_le_mul_of_nonneg_left ?_ hA
    unfold env
    nlinarith [mul_nonneg (sq_nonneg w.1) (sq_nonneg w.2)]
  have hg : Integrable g (γ.prod γ) :=
    ((integrable_env.mul_prod integrable_env).const_mul A).mono' hc.aestronglyMeasurable
      (Filter.Eventually.of_forall fun w => by simpa [Real.norm_eq_abs] using (hb w).trans (hkk w))
  set B := fun w : ℝ × ℝ => A * (k w.1 * env w.2 + env w.1 * k w.2)
  have hB0 : ∀ w, 0 ≤ B w := fun w =>
    mul_nonneg hA (add_nonneg (mul_nonneg (hk0 _) (env_pos _).le) (mul_nonneg (env_pos _).le (hk0 _)))
  have hB : Integrable B (γ.prod γ) := ((hk.mul_prod integrable_env).add (integrable_env.mul_prod hk)).const_mul A
  have hBint : ∫ w, B w ∂(γ.prod γ) = A * (4 * ∫ x in Iᶜ, env x ∂γ) := by
    simp only [B]
    rw [integral_const_mul, integral_add (hk.mul_prod integrable_env) (integrable_env.mul_prod hk),
      integral_prod_mul, integral_prod_mul, integral_env, integral_indicator measurableSet_Icc.compl]
    ring
  have hpt : ∀ w ∈ (I ×ˢ I)ᶜ, |g w| ≤ B w := fun w hw => by
    refine (hb w).trans ((hkk w).trans (mul_le_mul_of_nonneg_left ?_ hA))
    rw [mem_compl_iff, mem_prod, not_and_or] at hw
    rcases hw with hx | hy
    · rw [show k w.1 = env w.1 from indicator_of_mem (mem_compl hx) env]
      nlinarith [mul_nonneg (env_pos w.1).le (hk0 w.2)]
    · rw [show k w.2 = env w.2 from indicator_of_mem (mem_compl hy) env]
      nlinarith [mul_nonneg (hk0 w.1) (env_pos w.2).le]
  have hQ : MeasurableSet (I ×ˢ I) := measurableSet_Icc.prod measurableSet_Icc
  have htail : |∫ w in (I ×ˢ I)ᶜ, g w ∂(γ.prod γ)| ≤ A * (4 * tailC R) :=
    calc |∫ w in (I ×ˢ I)ᶜ, g w ∂(γ.prod γ)| ≤ ∫ w in (I ×ˢ I)ᶜ, |g w| ∂(γ.prod γ) :=
          abs_integral_le_integral_abs
      _ ≤ ∫ w in (I ×ˢ I)ᶜ, B w ∂(γ.prod γ) :=
          setIntegral_mono_on hg.abs.integrableOn hB.integrableOn hQ.compl hpt
      _ ≤ ∫ w, B w ∂(γ.prod γ) := setIntegral_le_integral hB (ae_of_all _ hB0)
      _ = A * (4 * ∫ x in Iᶜ, env x ∂γ) := hBint
      _ ≤ A * (4 * tailC R) := mul_le_mul_of_nonneg_left (by linarith [tail_env_le hR]) hA
  rw [← setIntegral_gamma_prod g (measurableSet_Icc.prod measurableSet_Icc), ← setIntegral_square_even he hg hR.le,
    ← integral_add_compl hQ hg, add_sub_cancel_left]
  exact htail

end TensorEngine.LearningRateTransfer.Instance.TwoStep


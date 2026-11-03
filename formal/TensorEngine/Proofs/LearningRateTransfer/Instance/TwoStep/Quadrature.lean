import TensorEngine.Proofs.LearningRateTransfer.Instance.Window.Quadrature

/-! Quadrature inputs of the two-step certificate: Simpson's rule with a fourth-derivative bound (`simpson_rule`), its
tensor product on a rectangle (`simpson_rule₂`), the flat rule on a rectangle (`flat_rule₂`), and Gaussian tails of
integrands with quadratic envelopes in one and two dimensions (`gaussian_tail_poly`, `gaussian_tail_poly₂`). -/

open MeasureTheory ProbabilityTheory Set
open TensorEngine.Ops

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

end TensorEngine.LearningRateTransfer.Instance.TwoStep

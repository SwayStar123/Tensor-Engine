import TensorEngine.Proofs.LearningRateTransfer.Instance.Window.Quadrature

/-! Quadrature inputs of the two-step certificate: two-point Gauss–Legendre with a fourth-derivative bound
(`gauss_legendre_rule`), the tensor product of any such rule on a rectangle (`Rule4.tensor`, for Gauss–Legendre
`gauss_legendre_rule₂`), the flat rule on a rectangle (`flat_rule₂`; on an interval it is `Core.Interval.flatOf_mem`),
and Gaussian tails of integrands with quadratic envelopes in one and two dimensions (`gaussian_tail_poly`,
`gaussian_tail_poly₂`) with their constants at radius 8 and envelope 32 (`tail_poly_eight_le`,
`tail_poly₂_eight_le`). -/

open MeasureTheory ProbabilityTheory Set
open TensorEngine.Ops TensorEngine.Gelu

noncomputable section

namespace TensorEngine.LearningRateTransfer.Instance.TwoStep

open Window TensorEngine.Core.Interval

/-! ### Two-point Gauss–Legendre -/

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

/-- Two-point Gauss–Legendre with a fourth-derivative bound, by the symmetric error E(t) on [m − t, m + t] with nodes
    m ∓ t/√3: E(0) = E′(0) = E″(0) = 0 and |E‴(t)| ≤ 4M t²/9, from one-sided Taylor remainders of f″ at m ± t/√3. -/
theorem gauss_legendre_rule {f f₁ f₂ f₃ f₄ : ℝ → ℝ} {l r M : ℝ} (hlr : l ≤ r)
    (h₁ : ∀ x ∈ Icc l r, HasDerivAt f (f₁ x) x) (h₂ : ∀ x ∈ Icc l r, HasDerivAt f₁ (f₂ x) x)
    (h₃ : ∀ x ∈ Icc l r, HasDerivAt f₂ (f₃ x) x) (h₄ : ∀ x ∈ Icc l r, HasDerivAt f₃ (f₄ x) x)
    (hM : ∀ x ∈ Icc l r, |f₄ x| ≤ M) :
    |(∫ x in l..r, f x) - (r - l) / 2 * (f ((l + r) / 2 - (r - l) / (2 * Real.sqrt 3)) +
      f ((l + r) / 2 + (r - l) / (2 * Real.sqrt 3)))| ≤ M * (r - l) ^ 5 / 4320 := by
  set m := (l + r) / 2 with hm
  set h := (r - l) / 2 with hh
  set c := (Real.sqrt 3)⁻¹ with hc
  have hc0 : 0 < c := by positivity
  have hc2 : c ^ 2 = 1 / 3 := by
    rw [hc, inv_pow, Real.sq_sqrt (by norm_num)]
    norm_num
  have hc1 : c ≤ 3 / 4 := by nlinarith
  have hct : ∀ t ∈ Icc 0 h, 0 ≤ c * t ∧ c * t ≤ t := fun t ht =>
    ⟨mul_nonneg hc0.le ht.1, by nlinarith [mul_nonneg (by linarith : (0 : ℝ) ≤ 1 - c) ht.1]⟩
  have hp : ∀ t ∈ Icc 0 h, m + t ∈ Icc l r := fun t ht => ⟨by linarith [ht.1], by linarith [ht.2]⟩
  have hn : ∀ t ∈ Icc 0 h, m - t ∈ Icc l r := fun t ht => ⟨by linarith [ht.2], by linarith [ht.1]⟩
  have hpc : ∀ t ∈ Icc 0 h, m + c * t ∈ Icc l r := fun t ht =>
    ⟨by linarith [ht.1, (hct t ht).1], by linarith [ht.2, (hct t ht).2]⟩
  have hnc : ∀ t ∈ Icc 0 h, m - c * t ∈ Icc l r := fun t ht =>
    ⟨by linarith [ht.2, (hct t ht).2], by linarith [ht.1, (hct t ht).1]⟩
  have dp : ∀ {g g' : ℝ → ℝ}, (∀ x ∈ Icc l r, HasDerivAt g (g' x) x) → ∀ t ∈ Icc 0 h,
      HasDerivAt (fun t => g (m + t)) (g' (m + t)) t := fun hg t ht => (hg _ (hp t ht)).comp_const_add m t
  have dn : ∀ {g g' : ℝ → ℝ}, (∀ x ∈ Icc l r, HasDerivAt g (g' x) x) → ∀ t ∈ Icc 0 h,
      HasDerivAt (fun t => g (m - t)) (-g' (m - t)) t := fun hg t ht => (hg _ (hn t ht)).comp_const_sub m t
  have dpc : ∀ {g g' : ℝ → ℝ}, (∀ x ∈ Icc l r, HasDerivAt g (g' x) x) → ∀ t ∈ Icc 0 h,
      HasDerivAt (fun t => g (m + c * t)) (c * g' (m + c * t)) t := fun hg t ht =>
    ((hg _ (hpc t ht)).comp t (((hasDerivAt_id t).const_mul c).const_add m)).congr_deriv (by simp [mul_comm])
  have dnc : ∀ {g g' : ℝ → ℝ}, (∀ x ∈ Icc l r, HasDerivAt g (g' x) x) → ∀ t ∈ Icc 0 h,
      HasDerivAt (fun t => g (m - c * t)) (-(c * g' (m - c * t))) t := fun hg t ht =>
    ((hg _ (hnc t ht)).comp t (((hasDerivAt_id t).const_mul c).const_sub m)).congr_deriv (by simp [mul_comm])
  -- f extended continuously off [l, r], so that its primitive Φ is differentiable everywhere
  have hfc : ContinuousOn f (Icc l r) := fun x hx => (h₁ x hx).continuousAt.continuousWithinAt
  set fe := IccExtend hlr ((Icc l r).domRestrict f)
  have hfe : Continuous fe := continuous_IccExtend_iff.mpr (continuousOn_iff_continuous_domRestrict.mp hfc)
  have hfe_eq : ∀ x ∈ Icc l r, fe x = f x := fun x hx => IccExtend_of_mem hlr _ hx
  set Φ := fun u => ∫ x in m..u, fe x
  have hΦ : ∀ u, HasDerivAt Φ (fe u) u := fun u => (hfe.integral_hasStrictDerivAt m u).hasDerivAt
  set E := fun t => Φ (m + t) - Φ (m - t) - t * (f (m - c * t) + f (m + c * t))
  set E₁ := fun t => f (m + t) + f (m - t) - (f (m - c * t) + f (m + c * t)) -
    t * (c * f₁ (m + c * t) - c * f₁ (m - c * t))
  set E₂ := fun t => f₁ (m + t) - f₁ (m - t) - 2 * c * (f₁ (m + c * t) - f₁ (m - c * t)) -
    t * c ^ 2 * (f₂ (m + c * t) + f₂ (m - c * t))
  set E₃ := fun t => f₂ (m + t) + f₂ (m - t) - 3 * c ^ 2 * (f₂ (m + c * t) + f₂ (m - c * t)) -
    t * c ^ 3 * (f₃ (m + c * t) - f₃ (m - c * t))
  have hE : ∀ t ∈ Icc 0 h, HasDerivAt E (E₁ t) t := fun t ht => by
    have := (((hΦ (m + t)).comp_const_add m t).sub ((hΦ (m - t)).comp_const_sub m t)).sub
      ((hasDerivAt_id t).mul ((dnc h₁ t ht).add (dpc h₁ t ht)))
    refine this.congr_deriv ?_
    simp only [E₁, id, Pi.add_apply, hfe_eq _ (hp t ht), hfe_eq _ (hn t ht)]
    ring
  have hE₁ : ∀ t ∈ Icc 0 h, HasDerivAt E₁ (E₂ t) t := fun t ht => by
    have := (((dp h₁ t ht).add (dn h₁ t ht)).sub ((dnc h₁ t ht).add (dpc h₁ t ht))).sub
      ((hasDerivAt_id t).mul (((dpc h₂ t ht).const_mul c).sub ((dnc h₂ t ht).const_mul c)))
    refine this.congr_deriv ?_
    simp only [E₂, id, Pi.sub_apply]
    ring
  have hE₂ : ∀ t ∈ Icc 0 h, HasDerivAt E₂ (E₃ t) t := fun t ht => by
    have := (((dp h₂ t ht).sub (dn h₂ t ht)).sub (((dpc h₂ t ht).sub (dnc h₂ t ht)).const_mul (2 * c))).sub
      (((hasDerivAt_id t).mul_const (c ^ 2)).mul ((dpc h₃ t ht).add (dnc h₃ t ht)))
    refine this.congr_deriv ?_
    simp only [E₃, id, Pi.add_apply]
    ring
  have hb₃ : ∀ t ∈ Icc 0 h, |E₃ t| ≤ 4 * M / 9 * t ^ 2 := fun t ht => by
    have hA := taylor_remainder (f := f₂) (f₁ := f₃) (f₂ := f₄) (b := r) (x := m + t)
      (fun y hy => h₃ y ⟨(hpc t ht).1.trans hy.1, hy.2⟩) (fun y hy => h₄ y ⟨(hpc t ht).1.trans hy.1, hy.2⟩)
      (fun y hy => hM y ⟨(hpc t ht).1.trans hy.1, hy.2⟩) ⟨by linarith [(hct t ht).2], (hp t ht).2⟩
    have hB := taylor_remainder_left (f := f₂) (f₁ := f₃) (f₂ := f₄) (l := l) (x := m - t)
      (fun y hy => h₃ y ⟨hy.1, hy.2.trans (hnc t ht).2⟩) (fun y hy => h₄ y ⟨hy.1, hy.2.trans (hnc t ht).2⟩)
      (fun y hy => hM y ⟨hy.1, hy.2.trans (hnc t ht).2⟩) ⟨(hn t ht).1, by linarith [(hct t ht).2]⟩
    have hD := (convex_Icc l r).norm_image_sub_le_of_norm_hasDerivWithin_le (f := f₃) (f' := f₄) (C := M)
      (fun z hz => (h₄ z hz).hasDerivWithinAt) (fun z hz => by simpa using hM z hz) (hnc t ht) (hpc t ht)
    have e : m + c * t - (m - c * t) = 2 * c * t := by ring
    rw [Real.norm_eq_abs, Real.norm_eq_abs, e, abs_of_nonneg (show 0 ≤ 2 * c * t by linarith [(hct t ht).1])] at hD
    have hk : 0 ≤ (1 - c - c ^ 3) * t := mul_nonneg (by nlinarith) ht.1
    have key : E₃ t = (f₂ (m + t) - f₂ (m + c * t) - f₃ (m + c * t) * (m + t - (m + c * t))) +
        (f₂ (m - t) - f₂ (m - c * t) - f₃ (m - c * t) * (m - t - (m - c * t))) +
        (1 - c - c ^ 3) * t * (f₃ (m + c * t) - f₃ (m - c * t)) := by
      simp only [E₃]
      linear_combination (-3 * (f₂ (m + c * t) + f₂ (m - c * t))) * hc2
    have hsum : M * (m + t - (m + c * t)) ^ 2 / 2 + M * (m - t - (m - c * t)) ^ 2 / 2 +
        (1 - c - c ^ 3) * t * (M * (2 * c * t)) = 4 * M / 9 * t ^ 2 := by
      linear_combination (-M * t ^ 2 * (5 / 3 + 2 * c ^ 2)) * hc2
    rw [key, ← hsum]
    refine (abs_add_three _ _ _).trans (add_le_add (add_le_add hA hB) ?_)
    rw [abs_mul, abs_of_nonneg hk]
    exact mul_le_mul_of_nonneg_left hD hk
  have hb₂ : ∀ t ∈ Icc 0 h, |E₂ t| ≤ 4 * M / 27 * t ^ 3 := fun t ht => by
    refine (abs_le_of_hasDerivAt (k := 2) (by simp [E₂]) hE₂ hb₃ ht).trans_eq ?_
    push_cast
    ring
  have hE₁0 : E₁ 0 = 0 := by
    simp only [E₁, add_zero, sub_zero, mul_zero, zero_mul]
    ring
  have hb₁ : ∀ t ∈ Icc 0 h, |E₁ t| ≤ M / 27 * t ^ 4 := fun t ht => by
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
  have hch : c * h = (r - l) / (2 * Real.sqrt 3) := by
    rw [hc, hh]
    ring
  have hint : (∫ x in l..r, f x) = Φ r - Φ l := by
    rw [intervalIntegral.integral_interval_sub_left (hfe.intervalIntegrable _ _) (hfe.intervalIntegrable _ _)]
    exact intervalIntegral.integral_congr fun x hx => (hfe_eq x (by rwa [uIcc_of_le hlr] at hx)).symm
  have hEh : E h = (∫ x in l..r, f x) -
      h * (f (m - (r - l) / (2 * Real.sqrt 3)) + f (m + (r - l) / (2 * Real.sqrt 3))) := by
    simp only [E, el, er, hint, hch]
  rw [← hEh]
  refine hb.trans_eq ?_
  rw [hh]
  push_cast
  ring

/-! ### Tensor products of a rule on a rectangle, and the flat rule -/

/-- g has a HasDerivAt chain g₁ … g₄ on [l, r] with |g₄| ≤ M. -/
def Deriv4Bound (g : ℝ → ℝ) (l r M : ℝ) : Prop :=
  ∃ g₁ g₂ g₃ g₄ : ℝ → ℝ, (∀ x ∈ Icc l r, HasDerivAt g (g₁ x) x) ∧ (∀ x ∈ Icc l r, HasDerivAt g₁ (g₂ x) x) ∧
    (∀ x ∈ Icc l r, HasDerivAt g₂ (g₃ x) x) ∧ (∀ x ∈ Icc l r, HasDerivAt g₃ (g₄ x) x) ∧ ∀ x ∈ Icc l r, |g₄ x| ≤ M

lemma Deriv4Bound.continuousOn {g : ℝ → ℝ} {l r M : ℝ} (h : Deriv4Bound g l r M) : ContinuousOn g (Icc l r) := by
  obtain ⟨g₁, -, -, -, h₁, -⟩ := h
  exact fun x hx => (h₁ x hx).continuousAt.continuousWithinAt

/-- An n-point rule on intervals: nonnegative weights summing to the length, nodes inside, and the error
    E·(r − l)⁵·M under a fourth-derivative bound M. -/
structure Rule4 (n : ℕ) where
  w : ℝ → ℝ → Fin n → ℝ
  x : ℝ → ℝ → Fin n → ℝ
  E : ℝ
  w_nonneg : ∀ {l r : ℝ}, l ≤ r → ∀ i, 0 ≤ w l r i
  sum_w : ∀ l r : ℝ, ∑ i, w l r i = r - l
  x_mem : ∀ {l r : ℝ}, l ≤ r → ∀ i, x l r i ∈ Icc l r
  err : ∀ {g : ℝ → ℝ} {l r M : ℝ}, l ≤ r → Deriv4Bound g l r M →
    |(∫ t in l..r, g t) - ∑ i, w l r i * g (x l r i)| ≤ E * (r - l) ^ 5 * M

/-- The tensor-product rule, via (I_x − Q_x) ⊗ I_y + Q_x ⊗ (I_y − Q_y) in the order x outer, y inner. -/
theorem Rule4.tensor {n : ℕ} (Q : Rule4 n) {f : ℝ → ℝ → ℝ} {a b c d Mx My : ℝ} (hab : a ≤ b) (hcd : c ≤ d)
    (hf : IntegrableOn (fun w : ℝ × ℝ => f w.1 w.2) (Icc a b ×ˢ Icc c d))
    (hx : ∀ y ∈ Icc c d, Deriv4Bound (fun x => f x y) a b Mx) (hy : ∀ x ∈ Icc a b, Deriv4Bound (f x) c d My) :
    |(∫ w in Icc a b ×ˢ Icc c d, f w.1 w.2) - ∑ i, ∑ j, Q.w a b i * Q.w c d j * f (Q.x a b i) (Q.x c d j)| ≤
      (b - a) * (d - c) * Q.E * (Mx * (b - a) ^ 4 + My * (d - c) ^ 4) := by
  have hIcc : ∀ {l r : ℝ} (g : ℝ → ℝ), l ≤ r → ∫ y in Icc l r, g y = ∫ y in l..r, g y := fun g hlr => by
    rw [intervalIntegral.integral_of_le hlr, integral_Icc_eq_integral_Ioc]
  set Iy := fun x => ∫ y in c..d, f x y
  set Sy := fun x => ∑ j, Q.w c d j * f x (Q.x c d j)
  have hfub : (∫ w in Icc a b ×ˢ Icc c d, f w.1 w.2) = ∫ x in a..b, Iy x := by
    rw [Measure.volume_eq_prod, setIntegral_prod _ hf, hIcc _ hab]
    simp only [Iy, hIcc _ hcd]
  have hIy : IntervalIntegrable Iy volume a b := by
    have h := hf
    rw [IntegrableOn, Measure.volume_eq_prod, ← Measure.prod_restrict] at h
    have := h.integral_prod_left
    simp only [hIcc _ hcd] at this
    exact (intervalIntegrable_iff_integrableOn_Icc_of_le hab).mpr this
  have hcol : ∀ j, IntervalIntegrable (fun x => f x (Q.x c d j)) volume a b := fun j =>
    (hx _ (Q.x_mem hcd j)).continuousOn.intervalIntegrable_of_Icc hab
  have hSy : IntervalIntegrable Sy volume a b := by
    convert IntervalIntegrable.sum Finset.univ fun j _ => (hcol j).const_mul (Q.w c d j) using 1
    funext x
    simp [Sy]
  have hswap : ∑ i, ∑ j, Q.w a b i * Q.w c d j * f (Q.x a b i) (Q.x c d j) =
      ∑ j, Q.w c d j * ∑ i, Q.w a b i * f (Q.x a b i) (Q.x c d j) := by
    rw [Finset.sum_comm]
    refine Finset.sum_congr rfl fun j _ => ?_
    rw [Finset.mul_sum]
    exact Finset.sum_congr rfl fun i _ => by ring
  have hSint : ∫ x in a..b, Sy x = ∑ j, Q.w c d j * ∫ x in a..b, f x (Q.x c d j) := by
    rw [intervalIntegral.integral_finsetSum fun j _ => (hcol j).const_mul _]
    simp_rw [intervalIntegral.integral_const_mul]
  have hsplit : (∫ x in a..b, Iy x) - ∑ i, ∑ j, Q.w a b i * Q.w c d j * f (Q.x a b i) (Q.x c d j) =
      (∫ x in a..b, (Iy x - Sy x)) + ∑ j, Q.w c d j *
        ((∫ x in a..b, f x (Q.x c d j)) - ∑ i, Q.w a b i * f (Q.x a b i) (Q.x c d j)) := by
    rw [intervalIntegral.integral_sub hIy hSy, hSint, hswap]
    simp_rw [mul_sub, Finset.sum_sub_distrib]
    ring
  have hinner : |∫ x in a..b, (Iy x - Sy x)| ≤ Q.E * (d - c) ^ 5 * My * (b - a) := by
    have := intervalIntegral.norm_integral_le_of_norm_le_const (a := a) (b := b) (f := fun x => Iy x - Sy x)
      (C := Q.E * (d - c) ^ 5 * My) fun x hx => by
        rw [uIoc_of_le hab] at hx
        simpa [Real.norm_eq_abs] using Q.err hcd (hy x ⟨hx.1.le, hx.2⟩)
    rwa [Real.norm_eq_abs, abs_of_nonneg (sub_nonneg.mpr hab)] at this
  have houter : |∑ j, Q.w c d j *
      ((∫ x in a..b, f x (Q.x c d j)) - ∑ i, Q.w a b i * f (Q.x a b i) (Q.x c d j))| ≤
      (d - c) * (Q.E * (b - a) ^ 5 * Mx) := by
    rw [← Q.sum_w c d, Finset.sum_mul]
    refine (Finset.abs_sum_le_sum_abs _ _).trans (Finset.sum_le_sum fun j _ => ?_)
    rw [abs_mul, abs_of_nonneg (Q.w_nonneg hcd j)]
    exact mul_le_mul_of_nonneg_left (Q.err hab (hx _ (Q.x_mem hcd j))) (Q.w_nonneg hcd j)
  rw [hfub, hsplit]
  refine (abs_add_le _ _).trans ((add_le_add hinner houter).trans_eq ?_)
  ring

/-- Two-point Gauss–Legendre as a `Rule4`: weights (r − l)/2, nodes (l + r)/2 ∓ (r − l)/(2√3), E = 1/4320. -/
def gaussLegendre : Rule4 2 where
  w l r := ![(r - l) / 2, (r - l) / 2]
  x l r := ![(l + r) / 2 - (r - l) / (2 * Real.sqrt 3), (l + r) / 2 + (r - l) / (2 * Real.sqrt 3)]
  E := 1 / 4320
  w_nonneg {l r} hlr i := by
    fin_cases i <;> simp <;> linarith
  sum_w l r := by
    simp [Fin.sum_univ_two]
  x_mem {l r} hlr i := by
    have h3 : 1 ≤ Real.sqrt 3 := Real.one_le_sqrt.mpr (by norm_num)
    have ho : 0 ≤ (r - l) / (2 * Real.sqrt 3) := div_nonneg (by linarith) (by positivity)
    have hle : (r - l) / (2 * Real.sqrt 3) ≤ (r - l) / 2 :=
      div_le_div_of_nonneg_left (by linarith) two_pos (by linarith)
    fin_cases i <;> simp <;> constructor <;> linarith
  err {g l r M} hlr hg := by
    obtain ⟨g₁, g₂, g₃, g₄, h₁, h₂, h₃, h₄, hM⟩ := hg
    have := gauss_legendre_rule hlr h₁ h₂ h₃ h₄ hM
    simp only [Fin.sum_univ_two, Matrix.cons_val_zero, Matrix.cons_val_one]
    convert this using 2 <;> ring

/-- The tensor-product two-point Gauss–Legendre rule on a rectangle (four nodes). -/
theorem gauss_legendre_rule₂ {f : ℝ → ℝ → ℝ} {a b c d Mx My : ℝ} (hab : a ≤ b) (hcd : c ≤ d)
    (hf : IntegrableOn (fun w : ℝ × ℝ => f w.1 w.2) (Icc a b ×ˢ Icc c d))
    (hx : ∀ y ∈ Icc c d, Deriv4Bound (fun x => f x y) a b Mx) (hy : ∀ x ∈ Icc a b, Deriv4Bound (f x) c d My) :
    |(∫ w in Icc a b ×ˢ Icc c d, f w.1 w.2) -
        ∑ i, ∑ j, gaussLegendre.w a b i * gaussLegendre.w c d j * f (gaussLegendre.x a b i) (gaussLegendre.x c d j)| ≤
      (b - a) * (d - c) * (Mx * (b - a) ^ 4 + My * (d - c) ^ 4) / 4320 :=
  (gaussLegendre.tensor hab hcd hf hx hy).trans_eq (by
    simp only [gaussLegendre]
    ring)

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

lemma tailC_eight_le : tailC 8 ≤ 2 ^ (-42 : ℤ) := by
  have h := normPdf_eight_le
  have e : tailC 8 = 33 / 16 * (8 * normPdf 8) := by
    unfold tailC
    ring
  rw [e]
  calc 33 / 16 * (8 * normPdf 8) ≤ 33 / 16 * 2 ^ (-44 : ℤ) := by gcongr
    _ ≤ 2 ^ (-42 : ℤ) := by norm_num

/-- The one-dimensional tail at radius 8 of an envelope 32 (1 + x²) (`two_step.TAIL2`). -/
lemma tail_poly_eight_le : 32 * tailC 8 ≤ 2 ^ (-32 : ℤ) := by
  have := tailC_eight_le
  calc 32 * tailC 8 ≤ 32 * 2 ^ (-42 : ℤ) := by gcongr
    _ ≤ 2 ^ (-32 : ℤ) := by norm_num

/-- The two-dimensional tail at radius 8 of an envelope 32 (1 + x² + y²) (`two_step.TAIL2`). -/
lemma tail_poly₂_eight_le : 32 * (4 * tailC 8) ≤ 2 ^ (-32 : ℤ) := by
  have := tailC_eight_le
  calc 32 * (4 * tailC 8) ≤ 32 * (4 * 2 ^ (-42 : ℤ)) := by gcongr
    _ ≤ 2 ^ (-32 : ℤ) := by norm_num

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


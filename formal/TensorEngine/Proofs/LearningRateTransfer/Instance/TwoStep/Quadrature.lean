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

end TensorEngine.LearningRateTransfer.Instance.TwoStep

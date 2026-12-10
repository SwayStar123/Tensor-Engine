import Mathlib.Analysis.SpecialFunctions.Integrals.Basic

/-! The midpoint rule with a second-derivative bound (`midpoint_rule`). -/

open MeasureTheory Set

noncomputable section

namespace TensorEngine.Core.Interval

/-- The midpoint rule with a second-derivative bound. -/
def MidpointRule : Prop :=
  ∀ (f f₁ f₂ : ℝ → ℝ) (l r M : ℝ), l ≤ r →
    (∀ x ∈ Icc l r, HasDerivAt f (f₁ x) x) → (∀ x ∈ Icc l r, HasDerivAt f₁ (f₂ x) x) →
    (∀ x ∈ Icc l r, |f₂ x| ≤ M) →
    |(∫ x in l..r, f x) - (r - l) * f ((l + r) / 2)| ≤ M * (r - l) ^ 3 / 24

/-- Second-order Taylor remainder on `[a, b]` to the right of the base point `a`. -/
lemma taylor_remainder {f f₁ f₂ : ℝ → ℝ} {a b M x : ℝ}
    (h₁ : ∀ y ∈ Icc a b, HasDerivAt f (f₁ y) y) (h₂ : ∀ y ∈ Icc a b, HasDerivAt f₁ (f₂ y) y)
    (hM : ∀ y ∈ Icc a b, |f₂ y| ≤ M) (hx : x ∈ Icc a b) :
    |f x - f a - f₁ a * (x - a)| ≤ M * (x - a) ^ 2 / 2 := by
  have ha : a ∈ Icc a b := ⟨le_rfl, hx.1.trans hx.2⟩
  have hsub : Icc a x ⊆ Icc a b := Icc_subset_Icc_right hx.2
  have hslope : ∀ y ∈ Icc a x, ‖f₁ y - f₁ a‖ ≤ M * (y - a) := by
    intro y hy
    have hy' : y ∈ Icc a b := hsub hy
    have := (convex_Icc a b).norm_image_sub_le_of_norm_hasDerivWithin_le (f := f₁) (f' := f₂) (C := M)
      (fun z hz => (h₂ z hz).hasDerivWithinAt) (fun z hz => by simpa using hM z hz) ha hy'
    simpa [Real.norm_eq_abs, abs_of_nonneg (sub_nonneg.mpr hy.1)] using this
  have hG : ∀ y ∈ Icc a x, HasDerivAt (fun t => f t - f a - f₁ a * (t - a)) (f₁ y - f₁ a) y := by
    intro y hy
    exact (((h₁ y (hsub hy)).sub_const (f a)).sub (((hasDerivAt_id' y).sub_const a).const_mul (f₁ a))).congr_deriv
      (by ring)
  have hB : ∀ y, HasDerivAt (fun t => M * (t - a) ^ 2 / 2) (M * (y - a)) y := by
    intro y
    refine ((((hasDerivAt_id' y).sub_const a).pow 2).const_mul M |>.div_const 2).congr_deriv ?_
    norm_num
    ring
  have := image_norm_le_of_norm_deriv_right_le_deriv_boundary' (a := a) (b := x)
    (f := fun t => f t - f a - f₁ a * (t - a)) (f' := fun y => f₁ y - f₁ a)
    (fun y hy => (hG y hy).continuousAt.continuousWithinAt)
    (fun y hy => (hG y ⟨hy.1, hy.2.le⟩).hasDerivWithinAt) (B := fun t => M * (t - a) ^ 2 / 2)
    (B' := fun y => M * (y - a)) (by simp) (fun y _ => (hB y).continuousAt.continuousWithinAt)
    (fun y _ => (hB y).hasDerivWithinAt) (fun y hy => hslope y ⟨hy.1, hy.2.le⟩) ⟨hx.1, le_rfl⟩
  simpa using this

/-- The same remainder to the left of the base point `a`, by reflection. -/
lemma taylor_remainder_left {f f₁ f₂ : ℝ → ℝ} {l a M x : ℝ}
    (h₁ : ∀ y ∈ Icc l a, HasDerivAt f (f₁ y) y) (h₂ : ∀ y ∈ Icc l a, HasDerivAt f₁ (f₂ y) y)
    (hM : ∀ y ∈ Icc l a, |f₂ y| ≤ M) (hx : x ∈ Icc l a) :
    |f x - f a - f₁ a * (x - a)| ≤ M * (x - a) ^ 2 / 2 := by
  have hmem : ∀ y ∈ Icc a (2 * a - l), 2 * a - y ∈ Icc l a := fun y hy =>
    ⟨by linarith [hy.2], by linarith [hy.1]⟩
  have hr : ∀ y, HasDerivAt (fun t => 2 * a - t) (-1) y := fun y => (hasDerivAt_id y).const_sub (2 * a)
  have h := taylor_remainder (f := fun t => f (2 * a - t)) (f₁ := fun t => -f₁ (2 * a - t))
    (f₂ := fun t => f₂ (2 * a - t)) (a := a) (b := 2 * a - l) (M := M) (x := 2 * a - x)
    (fun y hy => ((h₁ _ (hmem y hy)).comp y (hr y)).congr_deriv (by ring))
    (fun y hy => (((h₂ _ (hmem y hy)).comp y (hr y)).neg).congr_deriv (by ring))
    (fun y hy => hM _ (hmem y hy)) ⟨by linarith [hx.2], by linarith [hx.1]⟩
  have e : 2 * a - (2 * a - x) = x := by ring
  simp only [e] at h
  convert h using 2 <;> ring_nf

/-- The midpoint rule (23) with a second-derivative bound. -/
theorem midpoint_rule : MidpointRule := by
  intro f f₁ f₂ l r M hlr h₁ h₂ hM
  set m := (l + r) / 2 with hm
  have hlm : m ∈ Icc l r := ⟨by linarith, by linarith⟩
  have hg : ∀ x ∈ Icc l r, |f x - f m - f₁ m * (x - m)| ≤ M * (x - m) ^ 2 / 2 := by
    intro x hx
    rcases le_total x m with h | h
    · exact taylor_remainder_left (fun y hy => h₁ y ⟨hy.1, hy.2.trans hlm.2⟩)
        (fun y hy => h₂ y ⟨hy.1, hy.2.trans hlm.2⟩) (fun y hy => hM y ⟨hy.1, hy.2.trans hlm.2⟩) ⟨hx.1, h⟩
    · exact taylor_remainder (fun y hy => h₁ y ⟨hlm.1.trans hy.1, hy.2⟩)
        (fun y hy => h₂ y ⟨hlm.1.trans hy.1, hy.2⟩) (fun y hy => hM y ⟨hlm.1.trans hy.1, hy.2⟩) ⟨h, hx.2⟩
  have hfc : ContinuousOn f (Icc l r) := fun x hx => (h₁ x hx).continuousAt.continuousWithinAt
  have hfi : IntervalIntegrable f volume l r := hfc.intervalIntegrable_of_Icc hlr
  have hlin : ∫ x in l..r, (x - m) = 0 := by
    simp [integral_id, hm]
    ring
  have h1 : IntervalIntegrable (fun x => f x - f m) volume l r := hfi.sub intervalIntegrable_const
  have h2 : IntervalIntegrable (fun x => f₁ m * (x - m)) volume l r :=
    (continuous_const.mul (continuous_id.sub continuous_const)).intervalIntegrable _ _
  have hint : (∫ x in l..r, f x) - (r - l) * f m =
      ∫ x in l..r, (f x - f m - f₁ m * (x - m)) := by
    rw [intervalIntegral.integral_sub h1 h2, intervalIntegral.integral_sub hfi intervalIntegrable_const,
      intervalIntegral.integral_const_mul, hlin]
    simp
  have hsq : ∫ x in l..r, M * (x - m) ^ 2 / 2 = M * (r - l) ^ 3 / 24 := by
    simp_rw [mul_div_assoc, intervalIntegral.integral_const_mul]
    rw [intervalIntegral.integral_div, intervalIntegral.integral_comp_sub_right (fun x => x ^ 2), integral_pow]
    simp only [hm]
    ring
  rw [hint, ← hsq]
  have := intervalIntegral.norm_integral_le_of_norm_le hlr
    (μ := volume) (f := fun x => f x - f m - f₁ m * (x - m)) (g := fun x => M * (x - m) ^ 2 / 2)
    (Filter.Eventually.of_forall fun x hx => by simpa [Real.norm_eq_abs] using hg x ⟨hx.1.le, hx.2⟩)
    (Continuous.intervalIntegrable (by fun_prop) _ _)
  simpa [Real.norm_eq_abs] using this

end TensorEngine.Core.Interval

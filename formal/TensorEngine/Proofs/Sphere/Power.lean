import TensorEngine.Proofs.Sphere.Defs
import Mathlib.Analysis.SpecialFunctions.Pow.Deriv

/-! The two errors are evaluations of the same scalar function at reciprocal ratios. -/
noncomputable section
namespace TensorEngine.Sphere
variable {d ε s p z : ℝ}

lemma rate_pos (he : 0 < ε) (hs : 0 ≤ s) (d : ℝ) : 0 < rate d ε s := by
  unfold rate
  positivity

lemma low (he : 0 < ε) (hs : 0 ≤ s) (d : ℝ) :
    rate d ε s = decay d (s ^ d / ε) * ε ^ (-d⁻¹) := by
  unfold rate decay
  rw [← Real.mul_rpow (by positivity) he.le, add_mul, div_mul_cancel₀ _ he.ne', one_mul, add_comm]

lemma high (hd : 0 < d) (he : 0 < ε) (hs : 0 < s) :
    damp d ε s = decay d (ε / s ^ d) := by
  have hp : 0 < s ^ d := by positivity
  unfold damp rate decay
  rw [show s ^ d + ε = (1 + ε / s ^ d) * s ^ d by field_simp,
    Real.mul_rpow (by positivity) hp.le, Real.rpow_neg hp.le,
    Real.rpow_rpow_inv hs.le hd.ne']
  field_simp

/-- High-branch interpolation, also with the executable ops' zero-division convention. -/
lemma damp_weight (hd : 0 < d) (he : 0 ≤ ε) (hs : 0 ≤ s) :
    damp d ε s = weight d ε s ^ d⁻¹ := by
  have ht := Real.rpow_nonneg hs d
  rw [weight, Real.div_rpow ht (add_nonneg ht he), Real.rpow_rpow_inv hs hd.ne', damp, rate,
    Real.rpow_neg (add_nonneg ht he), div_eq_mul_inv]

lemma weights (hd : 0 < d) (he : 0 < ε) (hs : 0 ≤ s) :
    damp d ε s = weight d ε s ^ d⁻¹ ∧
    decay d (s ^ d / ε) = (1 - weight d ε s) ^ d⁻¹ ∧
    0 ≤ weight d ε s ∧ weight d ε s < 1 := by
  have hs' := Real.rpow_nonneg hs d
  have h : 0 < s ^ d + ε := by positivity
  refine ⟨damp_weight hd he.le hs, ?_, div_nonneg hs' h.le, (div_lt_one h).mpr (by linarith)⟩
  have eq : 1 - weight d ε s = (1 + s ^ d / ε)⁻¹ := by
    unfold weight
    field_simp
    ring
  rw [eq, decay, Real.rpow_neg_eq_inv_rpow]

lemma decay_mono (hd : 0 < d) (hs : 0 ≤ s) (h : s ≤ p) : decay d p ≤ decay d s :=
  Real.rpow_le_rpow_of_nonpos (by positivity) (by linarith) (by simp [hd.le])

lemma decay_diff (hd : 0 < d) (hs : 0 ≤ s) (h : s ≤ p) :
    decay d s - decay d p ≤ (p - s) / d := by
  rcases h.eq_or_lt with rfl | lt
  · simp
  let f' (x : ℝ) := 1 * -d⁻¹ * (1 + x) ^ (-d⁻¹ - 1)
  have diff (x) (hx : s ≤ x) : HasDerivAt (decay d) (f' x) x :=
    ((hasDerivAt_id' x).const_add 1).rpow_const (Or.inl (by linarith))
  obtain ⟨x, hx, eq⟩ := exists_hasDerivAt_eq_slope (decay d) f' lt
    (fun x hx => (diff x hx.1).continuousAt.continuousWithinAt) (fun x hx => diff x hx.1.le)
  have b : -f' x ≤ 1 / d := by
    have := Real.rpow_le_one_of_one_le_of_nonpos (show 1 ≤ 1 + x by linarith [hx.1])
      (show -d⁻¹ - 1 ≤ 0 by linarith [inv_pos.mpr hd])
    unfold f'
    rw [one_div]
    linarith only [mul_le_mul_of_nonneg_left this (inv_pos.mpr hd).le]
  rw [eq, ← neg_div, neg_sub, div_le_iff₀ (sub_pos.mpr lt)] at b
  simpa [div_eq_mul_inv, mul_comm] using b

lemma decay_error (hd : 0 < d) (hz : 0 ≤ z) :
    0 < decay d z ∧ decay d z ≤ 1 ∧ 1 - decay d z ≤ min 1 (z / d) ∧
    1 - decay d z ^ 2 ≤ min 1 (2 * z / d) := by
  have hp : 0 < decay d z := by
    unfold decay
    positivity
  have h : decay d z ≤ 1 := by simpa [decay] using decay_mono hd le_rfl hz
  have e : 1 - decay d z ≤ z / d := by simpa [decay] using decay_diff hd le_rfl hz
  refine ⟨hp, h, le_min (by linarith) e, le_min (by nlinarith) ?_⟩
  rw [mul_div_assoc]
  linarith only [e, sq_nonneg (1 - decay d z)]

lemma rate_anti (hd : 0 < d) (he : 0 < ε) (hs : 0 ≤ s) (h : s ≤ p) :
    rate d ε p ≤ rate d ε s :=
  Real.rpow_le_rpow_of_nonpos (by positivity)
    (add_le_add_left (Real.rpow_le_rpow hs h hd.le) _) (by simp [hd.le])

lemma damp_step (hd : 0 < d) (he : 0 < ε) (hs : 0 ≤ s) (h : s ≤ p) :
    rate d ε p * (1 - weight d ε p) * (p - s) ≤ damp d ε p - damp d ε s ∧
    damp d ε p - damp d ε s ≤ rate d ε p * (p - s) := by
  refine ⟨?_, by
    unfold damp
    linarith only [mul_le_mul_of_nonneg_left (rate_anti hd he hs h) hs]⟩
  rcases h.eq_or_lt with rfl | lt
  · simp
  let f' (x : ℝ) := rate d ε x * (1 - weight d ε x)
  have cont : ContinuousOn (damp d ε) (Set.Icc s p) := by
    intro x hx
    have hx' := hs.trans hx.1
    exact (continuousAt_id.mul (((Real.continuous_rpow_const hd.le).continuousAt.add
      (continuousAt_const (y := ε))).rpow_const (Or.inl (show x ^ d + ε ≠ 0 by positivity)))).continuousWithinAt
  have diff (x) (hx : x ∈ Set.Ioo s p) : HasDerivAt (damp d ε) (f' x) x := by
    have hpos := hs.trans_lt hx.1
    have hpow : 0 < x ^ d + ε := by positivity
    convert! (hasDerivAt_id' x).mul ((((hasDerivAt_id' x).rpow_const (p := d)
      (Or.inl hpos.ne')).add_const ε).rpow_const (p := -d⁻¹) (Or.inl hpow.ne')) using 1
    unfold f' rate weight
    rw [Real.rpow_sub_one hpos.ne', Real.rpow_sub_one hpow.ne']
    field_simp
    ring
  obtain ⟨x, hx, eq⟩ := exists_hasDerivAt_eq_slope _ _ lt cont diff
  rw [← le_div_iff₀ (sub_pos.mpr lt), ← eq]
  have hx' := hs.trans_lt hx.1
  have hp := hx.2.le
  have hw : weight d ε x ≤ weight d ε p := by
    have := Real.rpow_le_rpow hx'.le hp hd.le
    have := hx'.le.trans hp
    unfold weight
    rw [div_le_div_iff₀ (by positivity) (by positivity)]
    nlinarith
  exact mul_le_mul (rate_anti hd he hx'.le hp) (by linarith)
    (sub_nonneg.mpr (weights hd he (hs.trans h)).2.2.2.le) (rate_pos he hx'.le d).le

lemma high_step (hd : 0 < d) (he : 0 < ε) (hs : 0 < s) (h : s ≤ p) :
    damp d ε p - damp d ε s ≤ (ε / s ^ d) * max 1 d⁻¹ * ((p - s) / p) := by
  have hp := hs.trans_le h
  have hs' : 0 < s ^ d := by positivity
  have hp' : 0 < p ^ d := by positivity
  have ratio := div_le_div_of_nonneg_left he.le hs' (Real.rpow_le_rpow hs.le h hd.le)
  rw [high hd he hp, high hd he hs]
  apply (decay_diff hd (by positivity) ratio).trans
  have b : ∀ z : ℝ, 0 < z → z ≤ 1 → 1 - z ^ d ≤ max 1 d * (1 - z) := by
    intro z hz hz'
    rcases le_total d 1 with h₁ | h₁
    · rw [max_eq_left h₁, one_mul]
      exact sub_le_sub_left (Real.self_le_rpow_of_le_one hz.le hz' h₁) _
    rw [max_eq_right h₁]
    rcases hz'.eq_or_lt with rfl | lt
    · simp
    obtain ⟨x, hx, eq⟩ := exists_hasDerivAt_eq_slope (fun x => x ^ d)
      (fun x => d * x ^ (d - 1)) lt (Real.continuous_rpow_const hd.le).continuousOn
      (fun _ _ => Real.hasDerivAt_rpow_const (Or.inr h₁))
    rw [Real.one_rpow, eq_div_iff (by linarith : 1 - z ≠ 0)] at eq
    have b' := Real.rpow_le_one (hz.trans hx.1).le hx.2.le (sub_nonneg.mpr h₁)
    linarith only [eq, mul_le_mul_of_nonneg_right (mul_le_mul_of_nonneg_left b' hd.le)
      (sub_nonneg.mpr hz')]
  have m : max 1 d⁻¹ = max 1 d / d := by
    rw [← max_div_div_right hd.le, one_div, div_self hd.ne', max_comm]
  rw [m]
  have t := b (s / p) (by positivity) ((div_le_one hp).mpr h)
  rw [Real.div_rpow hs.le hp.le] at t
  field_simp at t ⊢
  exact t

end TensorEngine.Sphere

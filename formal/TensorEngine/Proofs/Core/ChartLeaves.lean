import TensorEngine.Proofs.Core.ChartPoly
import TensorEngine.Proofs.Core.Program

/-! Scalar substitutions. The softplus branch is the executed threshold, not a smooth surrogate. -/
namespace TensorEngine.Core.Chart
noncomputable section

open TensorEngine.Core.Interval Ops

def soft (x : ℝ) := if 20 < x then x else softplusR x

lemma soft_nn (x : ℝ) : 0 ≤ soft x := by
  unfold soft
  split
  · linarith
  exact Real.log_nonneg (by linarith [Real.exp_pos x])

lemma soft_error (x : ℝ) : |soft x - max x 0| ≤ 1 := by
  unfold soft
  split
  · rw [max_eq_left (by linarith : 0 ≤ x)]
    norm_num
  rw [Ival.softplusR_eq, add_sub_cancel_left, abs_of_nonneg (Real.log_nonneg
    (by linarith [Real.exp_pos (-|x|)] : 1 ≤ 1 + Real.exp (-|x|)))]
  linarith [Real.log_le_sub_one_of_pos (by positivity : 0 < 1 + Real.exp (-|x|)),
    Real.exp_le_one_iff.mpr (neg_nonpos.mpr (abs_nonneg x))]

lemma cdf_tail {x : ℝ} (hx : 0 < x) : x * (1 - normCdf x) ≤ 1 := by
  have ht : 0 < x / Real.sqrt 2 := by positivity
  have h := (ErfBridge.one_sub_erf_bounds _ ht).2
  rw [ErfBridge.erf_eq, mul_div_cancel₀ _ (by positivity : Real.sqrt 2 ≠ 0)] at h
  have hp : Real.sqrt 2 ≤ Real.sqrt Real.pi := Real.sqrt_le_sqrt (by linarith [Real.pi_gt_three])
  have he := Real.exp_le_one_iff.mpr (neg_nonpos.mpr (sq_nonneg (x / Real.sqrt 2)))
  have hh := h.trans (div_le_div₀ (by norm_num : (0:ℝ) ≤ 1) he hx
    (show x ≤ Real.sqrt Real.pi * (x / Real.sqrt 2) by
      simpa only [mul_div_cancel₀ _ (show Real.sqrt 2 ≠ 0 by positivity)] using mul_le_mul_of_nonneg_right hp ht.le))
  rw [le_div_iff₀ hx] at hh
  nlinarith

lemma gelu_error (x : ℝ) : |x * normCdf x - max x 0| ≤ 1 := by
  rcases lt_trichotomy 0 x with h|h|h
  · rw [max_eq_left h.le, abs_of_nonpos (sub_nonpos.mpr (mul_le_of_le_one_right h.le
      (Gelu.normCdf_le_one _)))]
    linarith [cdf_tail h]
  · subst x
    norm_num
  · rw [max_eq_right h.le, sub_zero, abs_of_nonpos (mul_nonpos_of_nonpos_of_nonneg h.le
      (Gelu.normCdf_nonneg _))]
    have hh := cdf_tail (neg_pos.mpr h)
    rw [Gelu.normCdf_neg] at hh
    linarith

lemma sin_error (x : ℝ) : |Real.sin x - (x + (-1/6) * x^3)| ≤ |3 * x^4| := by
  have hx := abs_nonneg x
  rw [abs_mul, abs_pow, abs_of_pos (by norm_num : (0:ℝ) < 3)]
  have hp (i : ℕ) : -|x|^i ≤ x^i ∧ x^i ≤ |x|^i := by
    simpa [abs_pow] using abs_le.mp (le_refl |x^i|)
  rw [abs_le]
  rcases le_total |x| 1 with h|h
  · have hh := abs_le.mp (Ival.sinCos_taylor h).1
    have H (i : ℕ) (hi : 4 ≤ i) := pow_le_pow_of_le_one hx h hi
    constructor <;> linarith [hp 5, hp 7, H 5 (by decide), H 7 (by decide), H 8 (by decide)]
  · have H (i : ℕ) (hi : i ≤ 4) := pow_le_pow_right₀ h hi
    constructor <;> linarith [abs_le.mp (Real.abs_sin_le_one x), hp 3, neg_abs_le x,
      le_abs_self x, H 1 (by decide), H 3 (by decide)]

lemma tanh_error (x : ℝ) : |Real.tanh x - x| ≤ |x^2| := by
  have aux (y : ℝ) (hy : 0 ≤ y) : |Real.tanh y - y| ≤ |y^2| := by
    have h := self_div_le_tanh hy
    rw [div_le_iff₀ (by linarith : 0 < 1+y)] at h
    rw [abs_of_nonpos (sub_nonpos.mpr (tanh_le_self hy)), abs_of_nonneg (sq_nonneg _)]
    nlinarith [tanh_le_self hy]
  rcases le_total 0 x with h|h
  · exact aux x h
  · have H := aux (-x) (neg_nonneg.mpr h)
    rw [Real.tanh_neg, neg_sub_neg, abs_sub_comm, neg_sq] at H
    exact H

lemma tanh_sat {x : ℝ} (hx : 0 < x) : |Real.tanh x - 1| ≤ (x^2)⁻¹ := by
  have he := Real.quadratic_le_exp_of_nonneg (show 0 ≤ 2*x by positivity)
  have hu := (le_abs_self _).trans (Real.abs_tanh_lt_one x).le
  rw [abs_of_nonpos (sub_nonpos.mpr hu), neg_sub,← one_div, le_div_iff₀ (by positivity)]
  have heq : 1 - Real.tanh x = 2 / (1 + Real.exp (2*x)) := by
    rw [sub_eq_add_neg, ← Real.tanh_neg, Ival.tanh_eq, neg_mul_neg]
    ring
  rw [heq, div_mul_eq_mul_div, div_le_iff₀ (by positivity)]
  nlinarith

lemma gelu_local (u : ℝ) : |u * normCdf u - 1/2*u| ≤ |u^2| := by
  have hp (t : ℝ) : |normPdf t| ≤ 1 := by
    rw [abs_of_nonneg (Gelu.normPdf_nonneg t), normPdf,← div_eq_inv_mul]
    rw [div_le_one (by positivity)]
    linarith [Gelu.sqrt_two_pi_ge, Real.exp_le_one_iff.mpr (show -t^2/2 ≤ 0 by nlinarith)]
  have h := abs_sub_le_of_deriv Gelu.hasDerivAt_normCdf hp u 0
  rw [Gelu.normCdf_zero, sub_zero, one_mul] at h
  rw [mul_comm (1/2:ℝ),← mul_sub, abs_mul, pow_two, abs_mul]
  exact mul_le_mul_of_nonneg_left h (abs_nonneg _)

lemma soft_local (u : ℝ) : |soft u - Real.log 2| ≤ |u| := by
  unfold soft
  split
  · rw [abs_of_pos (by linarith [Real.log_two_lt_d9]), abs_of_pos (by linarith)]
    linarith [Real.log_two_gt_d9]
  have h (z : ℝ) : |sigmoidR z| ≤ 1 :=
    (abs_of_pos (Real.sigmoid_pos z)).trans_le (Real.sigmoid_le_one z)
  have H := abs_sub_le_of_deriv hasDerivAt_softplusR h u 0
  simpa [show softplusR 0 = Real.log 2 by norm_num [softplusR]] using H

variable {x : Patch} {t u : ℝ}

lemma unit_has (h : |u| ≤ 1) (ht : 1 ≤ t) : unitBall.Has t u :=
  fun _ => noise_has ht (by simpa using h)

lemma Patch.Has.sin (hx : x.Has t u) (ht : 1 ≤ t) : x.sin.Has t (Real.sin u) := by
  unfold Patch.sin
  split
  · have h := hx.add ((point_has (-1/6)).mul (hx.pow ht 3) ht) ht
    have r := (point_has 3).mul (hx.pow ht 4) ht
    push_cast at h r
    simpa using h.add (r.bound ht (sin_error u)) ht
  exact unit_has (Real.abs_sin_le_one _) ht

lemma Patch.Has.tanh (hx : x.Has t u) (ht : 1 ≤ t) : x.tanh.Has t (Real.tanh u) := by
  unfold Patch.tanh
  split
  · simpa using hx.add ((hx.pow ht 2).bound ht (tanh_error u)) ht
  split
  · exact hx.bound ht (abs_tanh_facts _).1
  split
  · exact unit_has (Real.abs_tanh_lt_one _).le ht
  next k hk =>
    let c : Rat := if k.positive then 1 else -1
    have hh : ({ noise (-(k.h+k.h)) (k.lo⁻¹^2) with r := k.r } : Patch).Has t (Real.tanh u - c) := by
      intro r
      have hb := (hx.peak ht hk r).2
      have hs := hb.sign
      apply noise_has ht
      have hs' : scale t (-(k.h+k.h)) = ((scale t k.h)^2)⁻¹ := by
        rw [pow_two,← scale_add ht]
        simp only [scale, Rat.cast_neg, Real.rpow_neg (by linarith : 0 ≤ t)]
      rw [Rat.cast_pow, Rat.cast_inv, hs', inv_pow, ← mul_inv,← mul_pow]
      have hpos := mul_pos hb.pos (scale_pos ht k.h)
      apply le_trans _ (inv_anti₀ (pow_pos hpos 2) (pow_le_pow_left₀ hpos.le hb.low 2))
      unfold c
      split
      next h =>
        rw [ite_eq_left h] at hs
        simpa [abs_of_pos hs] using tanh_sat hs
      next h =>
        rw [ite_eq_right h] at hs
        rw [abs_of_neg hs]
        have H := tanh_sat (neg_pos.mpr hs)
        rw [Real.tanh_neg, show -Real.tanh u - 1 = -(Real.tanh u - -1) by ring, abs_neg] at H
        simpa using H
    simpa [c] using (point_has c).add hh ht

lemma Patch.Has.sigmoid (hx : x.Has t u) (ht : 1 ≤ t) : x.sigmoid.Has t (Real.sigmoid u) := by
  have h := point_has (t := t) (1/2)
  rw [sigmoid_eq_tanh]
  simpa [div_eq_mul_inv, mul_comm, Patch.sigmoid] using
    h.add (h.mul ((h.mul hx ht).tanh ht) ht) ht

lemma Patch.Has.cos (hx : x.Has t u) (ht : 1 ≤ t) : x.cos.Has t (Real.cos u) := by
  unfold Patch.cos
  split
  · have h : |Real.cos u - 1| ≤ |u| := by simpa using Real.abs_cos_sub_cos_le u 0
    simpa using (point_has 1).add (hx.bound ht h) ht
  exact unit_has (Real.abs_cos_le_one _) ht

lemma Patch.Has.gelu (hx : x.Has t u) (ht : 1 ≤ t) : x.gelu.Has t (u * normCdf u) := by
  unfold Patch.gelu
  split
  · have h := (point_has (1/2)).mul hx ht
    push_cast at h
    simpa using h.add ((hx.pow ht 2).bound ht (gelu_local u)) ht
  simpa [rect] using (hx.rectify ht false).add (unit_has (gelu_error u) ht) ht

lemma Patch.Has.softplus (hx : x.Has t u) (ht : 1 ≤ t) : x.softplus.Has t (soft u) := by
  unfold Patch.softplus
  split
  · have hh : (window 0 (1/2) 1 {}).Has t (Real.log 2) := by
      intro _
      apply window_has ht <;> norm_num <;> linarith [Real.log_two_gt_d9, Real.log_two_lt_d9]
    simpa using hh.add (hx.bound ht (soft_local u)) ht
  simpa [rect] using (hx.rectify ht false).add (unit_has (soft_error u) ht) ht

lemma Patch.Has.exp {y : Patch} (hx : x.Has t u) (ht : 1 ≤ t) (hy : x.exp = some y) :
    y.Has t (Real.exp u) := by
  unfold Patch.exp at hy
  split at hy
  next e =>
    simp at hy e
    subst y
    intro hr
    specialize hx hr
    simp [e, Encloses] at hx
    simpa [hx] using (point_has (t := t) 1 (by simpa [point, Radius.At] using ht))
  split at hy
  · simp at hy
    subst y
    intro hr
    obtain ⟨hz, he⟩ := Radius.parts hr ht
    have hu : |u| ≤ 1 := by
      apply (hx.upper ht (Radius.parts (Radius.parts hz ht).2 ht).2).trans
      unfold Radius.At at he
      simp only [scale, Rat.cast_neg, Real.rpow_neg (by linarith : 0 ≤ t)] at he
      rw [← one_div] at he
      exact (le_div_iff₀ (scale_pos ht x.order)).mp he
    have h : |(Real.exp u - 1)/2| ≤ |u| := by
      rw [abs_div, abs_of_pos (by norm_num : (0:ℝ) < 2), div_le_iff₀ (by norm_num)]
      linarith [Real.abs_exp_sub_one_le hu]
    have H := (point_has 1).add ((point_has 2).mul (hx.bound ht h) ht) ht hz
    push_cast at H
    rwa [show 1 + 2 * ((Real.exp u - 1)/2) = Real.exp u by ring] at H
  simp only [bind, Option.bind_eq_some_iff, Option.guard_eq_some', pure, Option.some.injEq, Bool.not_eq_true'] at hy
  obtain ⟨k, hk, _, hneg, rfl⟩ := hy
  intro r
  have hs := (hx.peak ht hk r).2.sign
  simp [hneg] at hs
  apply window_has ht
  · simpa using (Real.exp_pos u).le
  · simpa using Real.exp_le_one_iff.mpr hs.le

end
end TensorEngine.Core.Chart

import Mathlib.Analysis.SpecialFunctions.Arsinh
import TensorEngine.Proofs.Core.ChartLeaves
import TensorEngine.Proofs.ErfBridge.Total

/-! The odd leaves (erf, asinh) by one patch law (`Patch.odd`), erf's slope, and log by its two elementary
bounds. -/
namespace TensorEngine.Core.Chart
noncomputable section

open TensorEngine.Core.Interval Ops

/-- The facts `Patch.odd φ` reads of an odd function f with derivative f'. -/
structure Odd.Real (φ : Odd) (f f' : ℝ → ℝ) : Prop where
  deriv : ∀ s, HasDerivAt f (f' s) s
  zero : f 0 = 0
  odd : ∀ u, f (-u) = -f u
  slope : ∀ {t : ℝ}, 1 ≤ t → φ.slope.Has t (f' 0)
  curve : ∀ s, |f' s - f' 0| ≤ φ.curve * min 1 (s ^ 2)
  lip : ∀ s, |f' s| ≤ φ.lip
  far : ∀ {level g}, φ.far = some (level, g) →
    ∃ L : ℝ, (∀ {t : ℝ}, 1 ≤ t → level.Has t L) ∧ ∀ u : ℝ, 0 < u → |f u - L| ≤ (u ^ g)⁻¹

lemma near_of_slope {f f' : ℝ → ℝ} {c k : ℝ} (hd : ∀ s, HasDerivAt f (f' s) s) (h0 : f 0 = 0)
    (hc : ∀ s, |f' s - c| ≤ k * min 1 (s ^ 2)) (u : ℝ) : |f u - c * u| ≤ k * u ^ 2 := by
  have hk : 0 ≤ k := by simpa using (abs_nonneg _).trans (hc 1)
  have hb : ∀ s ∈ Set.uIcc 0 u, ‖f' s - c‖ ≤ k * min 1 (u ^ 2) := by
    intro s hs
    have hsu : s ^ 2 ≤ u ^ 2 := by
      rw [Set.mem_uIcc] at hs
      rcases hs with h | h <;> nlinarith [h.1, h.2]
    exact (hc s).trans (mul_le_mul_of_nonneg_left (min_le_min le_rfl hsu) hk)
  have h := Convex.norm_image_sub_le_of_norm_hasDerivWithin_le (f := fun s => f s - c * s)
    (fun s _ => (((hd s).sub ((hasDerivAt_id s).const_mul c)).congr_deriv (by simp)).hasDerivWithinAt) hb
    (convex_uIcc 0 u) Set.left_mem_uIcc Set.right_mem_uIcc
  simp only [h0, mul_zero, sub_zero, Real.norm_eq_abs] at h
  refine h.trans ?_
  rw [mul_assoc]
  apply mul_le_mul_of_nonneg_left _ hk
  rcases le_total |u| 1 with hu | hu
  · rw [min_eq_right (by nlinarith [abs_nonneg u, sq_abs u])]
    nlinarith [abs_nonneg u, sq_abs u]
  · rw [min_eq_left (by nlinarith [sq_abs u])]
    nlinarith [sq_abs u]

variable {x : Patch} {t u : ℝ}

lemma Patch.Has.odd {φ : Odd} {f f' : ℝ → ℝ} (hφ : φ.Real f f') (hx : x.Has t u) (ht : 1 ≤ t) :
    (x.odd φ).Has t (f u) := by
  have hlip : |f u| ≤ |(φ.lip : ℝ) * u| := by
    have h := abs_sub_le_of_deriv hφ.deriv hφ.lip u 0
    rw [hφ.zero, sub_zero, sub_zero] at h
    exact h.trans ((le_abs_self _).trans_eq (by rw [abs_mul, abs_mul, abs_abs]))
  have bounded : (((point φ.lip).mul x).bound).Has t (f u) :=
    ((point_has φ.lip).mul hx ht).bound ht hlip
  unfold Patch.odd
  split
  · have hn := near_of_slope hφ.deriv hφ.zero hφ.curve u
    have hk : (0 : ℝ) ≤ φ.curve := by simpa using (abs_nonneg _).trans (hφ.curve 1)
    have hr := ((point_has φ.curve).mul (hx.pow ht 2) ht).bound ht
      (show |f u - f' 0 * u| ≤ |(φ.curve : ℝ) * u ^ 2| by rwa [abs_of_nonneg (mul_nonneg hk (sq_nonneg u))])
    simpa using ((hφ.slope ht).mul hx ht).add hr ht
  split
  next level g k hf hk ho =>
    obtain ⟨L, hL, hu⟩ := hφ.far hf
    let c : ℝ := if k.positive then L else -L
    have hc : (if k.positive then level else level.neg).Has t c := by
      unfold c
      split
      · exact hL ht
      · exact (hL ht).neg ht
    have hh : ({ noise (-(k.h * g)) (k.lo⁻¹ ^ g) with r := k.r } : Patch).Has t (f u - c) := by
      intro r
      have hb := (hx.peak ht hk r).2
      apply noise_has ht
      have hp : 0 < (k.lo : ℝ) * scale t k.h := mul_pos hb.pos (scale_pos ht k.h)
      have hs : scale t (-(k.h * g)) = ((scale t k.h) ^ g)⁻¹ := by
        simp only [scale, Rat.cast_neg, Rat.cast_mul, Rat.cast_natCast,
          Real.rpow_neg (by linarith : 0 ≤ t), Real.rpow_mul_natCast (by linarith : 0 ≤ t)]
      rw [Rat.cast_pow, Rat.cast_inv, hs, inv_pow, ← mul_inv, ← mul_pow]
      have hl : ((|u|) ^ g)⁻¹ ≤ (((k.lo : ℝ) * scale t k.h) ^ g)⁻¹ :=
        inv_anti₀ (pow_pos hp g) (pow_le_pow_left₀ hp.le hb.low g)
      refine le_trans ?_ hl
      have hs' := hb.sign
      unfold c
      split
      next hpos =>
        rw [ite_eq_left hpos] at hs'
        simpa [abs_of_pos hs'] using hu u hs'
      next hneg =>
        rw [ite_eq_right hneg] at hs'
        have H := hu (-u) (neg_pos.mpr hs')
        rw [hφ.odd, show -f u - L = -(f u - -L) by ring, abs_neg] at H
        simpa [abs_of_neg hs'] using H
    simpa [c] using hc.add hh ht
  · exact bounded

lemma erfSlope_le (s : ℝ) : |RJ.erf1 s - RJ.erf1 0| ≤ 2 * min 1 (s ^ 2) ∧ 0 < RJ.erf1 s ∧ RJ.erf1 s ≤ 2 := by
  have hp : 1 ≤ Real.sqrt Real.pi := by rw [Real.one_le_sqrt]; linarith [Real.pi_gt_three]
  have hc : 2 / Real.sqrt Real.pi ≤ 2 := div_le_self (by norm_num) hp
  have hc0 : 0 < 2 / Real.sqrt Real.pi := by positivity
  have he := Real.exp_le_one_iff.mpr (neg_nonpos.mpr (sq_nonneg s))
  have he' : 1 - s ^ 2 ≤ Real.exp (-s ^ 2) := by linarith [Real.add_one_le_exp (-s ^ 2)]
  have hpos := Real.exp_pos (-s ^ 2)
  simp only [RJ.erf1, neg_zero, zero_pow two_ne_zero, Real.exp_zero, mul_one]
  refine ⟨?_, by positivity, by nlinarith⟩
  rw [show 2 / Real.sqrt Real.pi * Real.exp (-s ^ 2) - 2 / Real.sqrt Real.pi =
    -(2 / Real.sqrt Real.pi * (1 - Real.exp (-s ^ 2))) by ring, abs_neg,
    abs_of_nonneg (by nlinarith)]
  apply mul_le_mul hc (le_min (by linarith) (by linarith)) (by linarith) (by norm_num)

lemma twoDivSqrtPi_mem : (112837 / 100000 : ℝ) ≤ 2 / Real.sqrt Real.pi ∧
    2 / Real.sqrt Real.pi ≤ 112839 / 100000 := by
  have hp := Real.sqrt_pos.mpr Real.pi_pos
  have hsq := Real.sq_sqrt Real.pi_pos.le
  constructor
  · rw [le_div_iff₀ hp]
    nlinarith [Real.pi_lt_d6, Real.sqrt_nonneg Real.pi]
  · rw [div_le_iff₀ hp]
    nlinarith [Real.pi_gt_d6, Real.sqrt_nonneg Real.pi]

lemma exp_neg_sq_mul_le (u : ℝ) : Real.exp (-u ^ 2) * (1 + u ^ 2) ≤ 1 := by
  have h := Real.add_one_le_exp (u ^ 2)
  have h' : Real.exp (-u ^ 2) * Real.exp (u ^ 2) = 1 := by rw [← Real.exp_add]; simp
  nlinarith [Real.exp_pos (-u ^ 2)]

lemma erf_real : erf.Real (ScalarErf.erf ·) RJ.erf1 := by
  have h0 := ErfBridge.erf_neg 0
  rw [neg_zero] at h0
  refine ⟨hasDerivAt_erf, by linarith, ErfBridge.erf_neg, ?_,
    fun s => (erfSlope_le s).1, fun s => by simpa [erf, abs_of_pos (erfSlope_le s).2.1] using (erfSlope_le s).2.2,
    ?_⟩
  · intro t ht _
    have h := twoDivSqrtPi_mem
    apply window_has ht <;> simp only [RJ.erf1, scale_zero, mul_one, neg_zero, zero_pow two_ne_zero,
      Real.exp_zero] <;> push_cast <;> linarith [h.1, h.2]
  · intro level g h
    simp only [erf, Option.some.injEq, Prod.mk.injEq] at h
    obtain ⟨rfl, rfl⟩ := h
    refine ⟨1, fun ht => by simpa using point_has (t := _) 1, fun u hu => ?_⟩
    obtain ⟨h0, h1⟩ := ErfBridge.one_sub_erf_bounds u hu
    rw [abs_sub_comm, abs_of_nonneg h0]
    refine h1.trans ?_
    have hp : 1 ≤ Real.sqrt Real.pi := by rw [Real.one_le_sqrt]; linarith [Real.pi_gt_three]
    have he := exp_neg_sq_mul_le u
    have hE := Real.exp_pos (-u ^ 2)
    rw [div_le_iff₀ (by positivity), inv_mul_eq_div, le_div_iff₀ (by positivity)]
    rcases le_total u 1 with h | h
    · nlinarith [mul_le_mul_of_nonneg_left h hu.le]
    · nlinarith

/-- 1/√(1 + s²) is within min(1, s²) of 1 (asinh's slope). -/
lemma asinh_slope (s : ℝ) : |(Real.sqrt (1 + s ^ 2))⁻¹ - 1| ≤ min 1 (s ^ 2) := by
  have h1 : 1 ≤ 1 + s ^ 2 := by nlinarith [sq_nonneg s]
  have hw : 1 ≤ Real.sqrt (1 + s ^ 2) := Real.one_le_sqrt.mpr h1
  have hsq := Real.sq_sqrt (show 0 ≤ 1 + s ^ 2 by linarith)
  have hi := inv_le_one_of_one_le₀ hw
  have hp : 0 < (Real.sqrt (1 + s ^ 2))⁻¹ := by positivity
  have he : Real.sqrt (1 + s ^ 2) * (Real.sqrt (1 + s ^ 2))⁻¹ = 1 := mul_inv_cancel₀ (by linarith)
  rw [abs_of_nonpos (by linarith)]
  exact le_min (by linarith) (by nlinarith)

lemma asinh_real : asinh.Real Real.arsinh (fun s => (Real.sqrt (1 + s ^ 2))⁻¹) := by
  refine ⟨fun s => by simpa [add_comm] using Real.hasDerivAt_arsinh s, Real.arsinh_zero, Real.arsinh_neg,
    fun ht => by simpa [asinh] using point_has (t := _) 1, fun s => by simpa [asinh] using asinh_slope s,
    fun s => ?_, fun h => by simp [asinh] at h⟩
  have hr : 1 ≤ Real.sqrt (1 + s ^ 2) := Real.one_le_sqrt.mpr (by nlinarith [sq_nonneg s])
  simpa [asinh, abs_of_pos (show (0:ℝ) < (Real.sqrt (1 + s ^ 2))⁻¹ by positivity)] using inv_le_one_of_one_le₀ hr

/-- 1/(1 + s²) is within min(1, s²) of 1 (atan's slope). -/
lemma atan_slope (s : ℝ) : |(1 + s ^ 2)⁻¹ - 1| ≤ min 1 (s ^ 2) := by
  have h1 : (0 : ℝ) < 1 + s ^ 2 := by positivity
  have hi : (1 + s ^ 2)⁻¹ ≤ 1 := inv_le_one_of_one_le₀ (by nlinarith [sq_nonneg s])
  have hp : 0 < (1 + s ^ 2)⁻¹ := by positivity
  have he : (1 + s ^ 2) * (1 + s ^ 2)⁻¹ = 1 := mul_inv_cancel₀ h1.ne'
  rw [abs_of_nonpos (by linarith)]
  exact le_min (by linarith) (by nlinarith [sq_nonneg s])

lemma halfPi_mem : (157079 / 100000 : ℝ) ≤ Real.pi / 2 ∧ Real.pi / 2 ≤ 157080 / 100000 := by
  constructor <;> linarith [Real.pi_gt_d6, Real.pi_lt_d6]

lemma atan_real : atan.Real Real.arctan (fun s => (1 + s ^ 2)⁻¹) := by
  have hlip : ∀ s : ℝ, |(1 + s ^ 2)⁻¹| ≤ 1 := fun s => by
    rw [abs_of_pos (by positivity)]
    exact inv_le_one_of_one_le₀ (by nlinarith [sq_nonneg s])
  refine ⟨Real.hasDerivAt_arctan', Real.arctan_zero, Real.arctan_neg,
    fun ht => by simpa [atan] using point_has (t := _) 1, fun s => by simpa [atan] using atan_slope s,
    fun s => by simpa [atan] using hlip s, ?_⟩
  intro level g h
  simp only [atan, Option.some.injEq, Prod.mk.injEq] at h
  obtain ⟨rfl, rfl⟩ := h
  refine ⟨Real.pi / 2, fun ht _ => ?_, fun u hu => ?_⟩
  · have hm := halfPi_mem
    apply window_has ht <;> simp only [scale_zero, mul_one] <;> push_cast <;> linarith [hm.1, hm.2]
  · have hi := Real.arctan_inv_of_pos hu
    have hb := abs_sub_le_of_deriv Real.hasDerivAt_arctan' hlip u⁻¹ 0
    rw [Real.arctan_zero, sub_zero, sub_zero, one_mul] at hb
    rw [show Real.arctan u - Real.pi / 2 = -Real.arctan u⁻¹ by rw [hi]; ring, abs_neg, pow_one]
    exact hb.trans_eq (abs_of_pos (inv_pos.mpr hu))

lemma Patch.Has.erfSlope (hx : x.Has t u) (ht : 1 ≤ t) : x.erfSlope.Has t (RJ.erf1 u) := by
  obtain ⟨hc, hp, h2⟩ := erfSlope_le u
  unfold Patch.erfSlope
  split
  · have hw : twoDivSqrtPi.Has t (RJ.erf1 0) := erf_real.slope ht
    have hr := ((point_has 2).mul (hx.pow ht 2) ht).bound ht
      (show |RJ.erf1 u - RJ.erf1 0| ≤ |(2 : ℝ) * u ^ 2| from
        hc.trans (by rw [abs_of_nonneg (by positivity)]; nlinarith [min_le_right (1 : ℝ) (u ^ 2)]))
    simpa using hw.add hr ht
  split
  next k hk ho =>
    intro r
    have hb := (hx.peak ht hk r).2
    apply noise_has ht
    have hq : 0 < (k.lo : ℝ) * scale t k.h := mul_pos hb.pos (scale_pos ht k.h)
    have hs : scale t (-(k.h + k.h)) = ((scale t k.h) ^ 2)⁻¹ := by
      rw [pow_two, ← scale_add ht]
      simp only [scale, Rat.cast_neg, Real.rpow_neg (by linarith : 0 ≤ t)]
    rw [Rat.cast_mul, Rat.cast_pow, Rat.cast_inv, hs, mul_assoc, inv_pow, ← mul_inv, ← mul_pow, Rat.cast_ofNat]
    have hl : (|u| ^ 2)⁻¹ ≤ (((k.lo : ℝ) * scale t k.h) ^ 2)⁻¹ :=
      inv_anti₀ (pow_pos hq 2) (pow_le_pow_left₀ hq.le hb.low 2)
    refine le_trans ?_ (mul_le_mul_of_nonneg_left hl (by norm_num))
    have he := exp_neg_sq_mul_le u
    have hc0 : 2 / Real.sqrt Real.pi ≤ 2 :=
      div_le_self (by norm_num) (by rw [Real.one_le_sqrt]; linarith [Real.pi_gt_three])
    have hu2 : 0 < u ^ 2 := by nlinarith [hq.trans_le hb.low, sq_abs u]
    rw [abs_of_pos hp, sq_abs, le_mul_inv_iff₀ hu2]
    simp only [RJ.erf1]
    nlinarith [Real.exp_pos (-u ^ 2), show 0 < 2 / Real.sqrt Real.pi by positivity]
  · intro _
    apply noise_has ht
    simpa [abs_of_pos hp] using h2

/-- log v = (v - 1/v)/2 ± (v + 1/v - 2)/2 from 1 - 1/v ≤ log v ≤ v - 1 at v > 0. -/
lemma Patch.Has.log {y : Patch} (hx : x.Has t u) (ht : 1 ≤ t) (hu : 0 < u) (he : x.log = some y) :
    y.Has t (Real.log u) := by
  simp only [Patch.log, bind, Option.bind_eq_some_iff, pure, Option.some.injEq] at he
  obtain ⟨z, hz, rfl⟩ := he
  have hi := hx.inv ht hz
  have hm := (point_has (1/2)).mul (hx.add (hi.neg ht) ht) ht
  have hw := (point_has (1/2)).mul ((hx.add hi ht).add (point_has (-2)) ht) ht
  have hl := Real.log_le_sub_one_of_pos hu
  have hg := Real.one_sub_inv_le_log_of_pos hu
  have hb : |Real.log u - ((1/2 : Rat) : ℝ) * (u + -u⁻¹)| ≤ |((1/2 : Rat) : ℝ) * (u + u⁻¹ + ((-2 : Rat) : ℝ))| := by
    push_cast
    rw [abs_le, abs_of_nonneg (by linarith)]
    constructor <;> linarith
  have h := hm.add (hw.bound ht hb) ht
  push_cast at h
  simpa using h

end
end TensorEngine.Core.Chart

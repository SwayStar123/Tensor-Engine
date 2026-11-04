/- Scalar uniform-integrability bounds on the growing ray n = L⁴. -/
import Mathlib.Algebra.Order.Ring.Star
import Mathlib.Analysis.SpecialFunctions.Log.Basic

open Filter Topology

noncomputable section

namespace TensorEngine.BlockDepthTwo

/-- A quartic Gaussian tail dominates any fixed cubic exponential growth, with a polynomial prefactor. -/
theorem cubic_quartic_exp_tendsto (C : ℝ) :
    Tendsto (fun L : ℕ => 4 * (L : ℝ) * Real.exp (C * (L : ℝ) ^ 3 - (L : ℝ) ^ 4 / 2))
      atTop (𝓝 0) := by
  have ht : Tendsto (fun L : ℕ => 4 * ((L : ℝ) * Real.exp (-(L : ℝ)))) atTop (𝓝 0) := by
    simpa only [pow_one, mul_zero, Function.comp_apply] using
      (Real.tendsto_pow_mul_exp_neg_atTop_nhds_zero 1 |>.comp
        (tendsto_natCast_atTop_atTop (R := ℝ))).const_mul 4
  apply tendsto_of_tendsto_of_tendsto_of_le_of_le' tendsto_const_nhds ht
    (Eventually.of_forall fun L => by positivity) ?_
  have hlarge : ∀ᶠ L : ℕ in atTop, max (4 * C) 2 ≤ (L : ℝ) :=
    (tendsto_natCast_atTop_atTop (R := ℝ)).eventually (eventually_ge_atTop _)
  filter_upwards [hlarge] with L hL
  have h2 : (2 : ℝ) ≤ L := (le_max_right _ _).trans hL
  have hC : 4 * C ≤ (L : ℝ) := (le_max_left _ _).trans hL
  have h0 : (0 : ℝ) ≤ L := Nat.cast_nonneg L
  have hcubic : C * (L : ℝ) ^ 3 ≤ (L : ℝ) ^ 4 / 4 := by
    have h := mul_le_mul_of_nonneg_right hC (pow_nonneg h0 3)
    nlinarith only [h]
  have hquad : (4 : ℝ) ≤ (L : ℝ) ^ 2 := by nlinarith
  have hcube : (4 : ℝ) ≤ (L : ℝ) ^ 3 := by
    have h := mul_le_mul_of_nonneg_right hquad h0
    nlinarith only [h, h2]
  have hquartic : (L : ℝ) ≤ (L : ℝ) ^ 4 / 4 := by
    have h := mul_le_mul_of_nonneg_right hcube h0
    nlinarith only [h]
  have he : C * (L : ℝ) ^ 3 - (L : ℝ) ^ 4 / 2 ≤ -(L : ℝ) := by linarith
  calc 4 * (L : ℝ) * Real.exp (C * (L : ℝ) ^ 3 - (L : ℝ) ^ 4 / 2)
      ≤ 4 * (L : ℝ) * Real.exp (-(L : ℝ)) := by gcongr
    _ = 4 * ((L : ℝ) * Real.exp (-(L : ℝ))) := by ring

/-- Coarse but explicit moment growth; the constants do not depend on the width or depth. -/
theorem gaussian_degree_moment_sqrt_bound {L : ℕ} (hL : 0 < L) :
    let d := (8 * L + 3) * L
    Real.sqrt ((2 : ℝ) ^ (2 * d) *
      (2 * Real.exp (1 / 2) * (2 * (L : ℝ) * ((L : ℝ) ^ 4) * ((L : ℝ) ^ 4) + 1) ^ (2 * d) *
        (4 * d : ℝ) ^ (4 * d))) ≤ 2 * Real.exp (127919 * (L : ℝ) ^ 3) := by
  let d := (8 * L + 3) * L
  let D : ℝ := 2 * (L : ℝ) * ((L : ℝ) ^ 4) * ((L : ℝ) ^ 4) + 1
  let B : ℝ := 2 * D * (4 * d : ℝ) ^ 2
  have hLr : (1 : ℝ) ≤ L := by exact_mod_cast hL
  have hL0 : (0 : ℝ) < L := Nat.cast_pos.mpr hL
  have hd : (d : ℝ) ≤ 11 * (L : ℝ) ^ 2 := by
    dsimp [d]
    push_cast
    nlinarith
  have hd0 : 0 < d := by dsimp [d]; positivity
  have hD0 : 0 ≤ D := by dsimp [D]; positivity
  have hB0 : 0 ≤ B := by dsimp [B]; positivity
  have he : Real.exp (1 / 2) ≤ 2 := by
    have h := Real.exp_bound_div_one_sub_of_interval (by norm_num : (0 : ℝ) ≤ 1 / 2)
      (by norm_num : (1 / 2 : ℝ) < 1)
    norm_num at h
    exact h
  have hD : D ≤ 3 * (L : ℝ) ^ 9 := by
    have hp : (1 : ℝ) ≤ (L : ℝ) ^ 9 := one_le_pow₀ hLr
    dsimp [D]
    nlinarith only [hp]
  have hB : B ≤ 11616 * (L : ℝ) ^ 13 := by
    have h4d : (4 * d : ℝ) ≤ 44 * (L : ℝ) ^ 2 := by nlinarith [hd]
    calc B = 2 * D * (4 * d : ℝ) ^ 2 := rfl
      _ ≤ 2 * (3 * (L : ℝ) ^ 9) * (44 * (L : ℝ) ^ 2) ^ 2 := by gcongr
      _ = 11616 * (L : ℝ) ^ 13 := by ring
  have hlog : Real.log (11616 * (L : ℝ) ^ 13) ≤ 11629 * (L : ℝ) := by
    rw [Real.log_mul (by norm_num : (11616 : ℝ) ≠ 0) (pow_ne_zero _ hL0.ne'), Real.log_pow]
    have h1 := Real.log_le_sub_one_of_pos (by norm_num : (0 : ℝ) < 11616)
    have h2 := Real.log_le_sub_one_of_pos hL0
    norm_num only [Nat.cast_ofNat]
    nlinarith
  have hbase : 11616 * (L : ℝ) ^ 13 ≤ Real.exp (11629 * (L : ℝ)) :=
    (Real.log_le_iff_le_exp (by positivity)).mp hlog
  have hp : B ^ d ≤ Real.exp (127919 * (L : ℝ) ^ 3) := by
    calc B ^ d ≤ (Real.exp (11629 * (L : ℝ))) ^ d :=
        pow_le_pow_left₀ hB0 (hB.trans hbase) d
      _ = Real.exp ((d : ℝ) * (11629 * (L : ℝ))) := by rw [← Real.exp_nat_mul]
      _ ≤ Real.exp (127919 * (L : ℝ) ^ 3) := by
        apply Real.exp_le_exp.mpr
        have h := mul_le_mul_of_nonneg_right hd (show 0 ≤ 11629 * (L : ℝ) by positivity)
        nlinarith only [h]
  have hm : (2 : ℝ) ^ (2 * d) * (2 * Real.exp (1 / 2) * D ^ (2 * d) * (4 * d : ℝ) ^ (4 * d))
      ≤ (2 * B ^ d) ^ 2 := by
    have hfactor : (2 : ℝ) ^ (2 * d) * (2 * Real.exp (1 / 2) * D ^ (2 * d) * (4 * d : ℝ) ^ (4 * d)) =
        2 * Real.exp (1 / 2) * B ^ (2 * d) := by
      dsimp [B]
      simp only [mul_pow, ← pow_mul]
      rw [show 2 * (2 * d) = 4 * d by omega]
      ring
    rw [hfactor]
    have h := mul_le_mul_of_nonneg_right he (pow_nonneg hB0 (2 * d))
    have hsq : (2 * B ^ d) ^ 2 = 4 * B ^ (2 * d) := by
      calc (2 * B ^ d) ^ 2 = 4 * (B ^ d) ^ 2 := by ring
        _ = 4 * B ^ (2 * d) := by rw [← pow_mul, show d * 2 = 2 * d by omega]
    rw [hsq]
    nlinarith only [h]
  dsimp only
  change Real.sqrt ((2 : ℝ) ^ (2 * d) * (2 * Real.exp (1 / 2) * D ^ (2 * d) * (4 * d : ℝ) ^ (4 * d))) ≤ _
  calc _ ≤ Real.sqrt ((2 * B ^ d) ^ 2) := Real.sqrt_le_sqrt hm
    _ = 2 * B ^ d := Real.sqrt_sq (by positivity)
    _ ≤ 2 * Real.exp (127919 * (L : ℝ) ^ 3) := by gcongr

lemma gaussian_tail_decay : (1 : ℝ) ≤ 8 - Real.log 81 := by
  have he : (81 : ℝ) ≤ Real.exp 7 := by
    calc (81 : ℝ) ≤ 2 ^ 7 := by norm_num
      _ ≤ Real.exp 1 ^ 7 := pow_le_pow_left₀ (by norm_num) (by linarith [Real.add_one_le_exp (1 : ℝ)]) 7
      _ = Real.exp 7 := by rw [← Real.exp_nat_mul]; norm_num
  have hlog := (Real.log_le_iff_le_exp (by norm_num : (0 : ℝ) < 81)).mpr he
  linarith

lemma gaussian_operator_tail_sqrt_bound {L : ℕ} (hL : 0 < L) :
    Real.sqrt (4 * (L : ℝ) * Real.exp (-(8 - Real.log 81) * (L : ℝ) ^ 4)) ≤
      2 * (L : ℝ) * Real.exp (-(L : ℝ) ^ 4 / 2) := by
  have hLr : (1 : ℝ) ≤ L := by exact_mod_cast hL
  have h0 : (0 : ℝ) ≤ L := Nat.cast_nonneg L
  have he : -(8 - Real.log 81) * (L : ℝ) ^ 4 ≤ -(L : ℝ) ^ 4 := by
    have h := mul_le_mul_of_nonneg_right gaussian_tail_decay (pow_nonneg h0 4)
    nlinarith only [h]
  have hsq : (2 * (L : ℝ) * Real.exp (-(L : ℝ) ^ 4 / 2)) ^ 2 =
      4 * (L : ℝ) ^ 2 * Real.exp (-(L : ℝ) ^ 4) := by
    have heq : Real.exp (-(L : ℝ) ^ 4 / 2) ^ 2 = Real.exp (-(L : ℝ) ^ 4) := by
      rw [← Real.exp_nat_mul]
      congr 1
      ring
    rw [mul_pow, heq]
    ring
  have hb : 4 * (L : ℝ) * Real.exp (-(8 - Real.log 81) * (L : ℝ) ^ 4) ≤
      (2 * (L : ℝ) * Real.exp (-(L : ℝ) ^ 4 / 2)) ^ 2 := by
    rw [hsq]
    apply mul_le_mul
    · nlinarith
    · exact Real.exp_le_exp.mpr he
    · exact (Real.exp_pos _).le
    · positivity
  calc Real.sqrt (4 * (L : ℝ) * Real.exp (-(8 - Real.log 81) * (L : ℝ) ^ 4)) ≤
      Real.sqrt ((2 * (L : ℝ) * Real.exp (-(L : ℝ) ^ 4 / 2)) ^ 2) := Real.sqrt_le_sqrt hb
    _ = _ := Real.sqrt_sq (by positivity)

/-- Cauchy--Schwarz's entire polynomial-moment times operator-tail factor vanishes on n = L⁴. -/
theorem gaussian_polynomial_tail_ui :
    Tendsto (fun L : ℕ =>
      let d := (8 * L + 3) * L
      Real.sqrt ((2 : ℝ) ^ (2 * d) *
        (2 * Real.exp (1 / 2) * (2 * (L : ℝ) * ((L : ℝ) ^ 4) * ((L : ℝ) ^ 4) + 1) ^ (2 * d) *
          (4 * d : ℝ) ^ (4 * d))) *
      Real.sqrt (4 * (L : ℝ) * Real.exp (-(8 - Real.log 81) * (L : ℝ) ^ 4))) atTop (𝓝 0) := by
  apply tendsto_of_tendsto_of_tendsto_of_le_of_le' tendsto_const_nhds
    (cubic_quartic_exp_tendsto 127919) (Eventually.of_forall fun L => by positivity) ?_
  filter_upwards [eventually_gt_atTop 0] with L hL
  have hm := gaussian_degree_moment_sqrt_bound hL
  have hp := gaussian_operator_tail_sqrt_bound hL
  dsimp only at hm ⊢
  calc _ ≤ (2 * Real.exp (127919 * (L : ℝ) ^ 3)) *
      (2 * (L : ℝ) * Real.exp (-(L : ℝ) ^ 4 / 2)) := by
        apply mul_le_mul hm hp (Real.sqrt_nonneg _) (by positivity)
    _ = 4 * (L : ℝ) * Real.exp (127919 * (L : ℝ) ^ 3 - (L : ℝ) ^ 4 / 2) := by
      calc (2 * Real.exp (127919 * (L : ℝ) ^ 3)) *
          (2 * (L : ℝ) * Real.exp (-(L : ℝ) ^ 4 / 2)) =
          4 * (L : ℝ) * (Real.exp (127919 * (L : ℝ) ^ 3) * Real.exp (-(L : ℝ) ^ 4 / 2)) := by ring
        _ = _ := by rw [← Real.exp_add]; congr 2; ring

end TensorEngine.BlockDepthTwo

#print axioms TensorEngine.BlockDepthTwo.cubic_quartic_exp_tendsto
#print axioms TensorEngine.BlockDepthTwo.gaussian_degree_moment_sqrt_bound

#print axioms TensorEngine.BlockDepthTwo.gaussian_polynomial_tail_ui

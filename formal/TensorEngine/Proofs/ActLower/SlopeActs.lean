/- The declared Lipschitz constants of silu, gelu_tanh and bounded_decay (`Activation.lipschitz`, what `OpBound`
   reads): sup |φ′| on [−16, 16] by the certified bisection of `Slope.lean`, the tails by hand. Proves
   `act_lipschitz_declared` (`Proofs/ActLower.lean`). -/
import TensorEngine.OpsReal.Gates
import TensorEngine.OpsReal.GeluTanh
import TensorEngine.Proofs.ActLower.Pointwise
import TensorEngine.Proofs.ActLower.Slope
import TensorEngine.Proofs.ElementwiseBasic

namespace TensorEngine.ActLower

open TensorEngine.Core.Interval

/-! ### Tails -/

lemma sigmoid_le_exp (t : ℝ) : Real.sigmoid t ≤ Real.exp t := by
  rw [Real.sigmoid_def]
  calc (1 + Real.exp (-t))⁻¹ ≤ (Real.exp (-t))⁻¹ := inv_anti₀ (Real.exp_pos _) (by linarith [Real.exp_pos (-t)])
    _ = Real.exp t := by rw [Real.exp_neg, inv_inv]

lemma exp_neg_sixteen : Real.exp (-16) ≤ 1 / 4000000 := by
  have h : (4000000 : ℝ) ≤ Real.exp 16 := by
    have h1 : (2.7 : ℝ) ≤ Real.exp 1 := by linarith [Real.exp_one_gt_d9]
    have h2 := pow_le_pow_left₀ (by norm_num) h1 16
    rw [Real.exp_one_pow] at h2
    norm_num at h2 ⊢
    linarith
  rw [Real.exp_neg, one_div]
  exact inv_anti₀ (by norm_num) h

/-- yⁿ e^{−y} decreases beyond n. -/
lemma pow_mul_exp_neg_le (n : ℕ) {R y : ℝ} (hn : (n : ℝ) ≤ R) (hR : 0 < R) (hy : R ≤ y) :
    y ^ n * Real.exp (-y) ≤ R ^ n * Real.exp (-R) := by
  have h1 : y / R ≤ Real.exp (y / R - 1) := by linarith [Real.add_one_le_exp (y / R - 1)]
  have h2 : (y / R) ^ n ≤ Real.exp (y - R) := by
    refine (pow_le_pow_left₀ (div_nonneg (hR.le.trans hy) hR.le) h1 n).trans ?_
    rw [← Real.exp_nat_mul]
    refine Real.exp_le_exp.2 ?_
    have h3 : (n : ℝ) * (y / R - 1) = n / R * (y - R) := by field_simp
    rw [h3]
    calc n / R * (y - R) ≤ 1 * (y - R) :=
        mul_le_mul_of_nonneg_right ((div_le_one hR).2 hn) (sub_nonneg.2 hy)
      _ = y - R := one_mul _
  have h4 : y ^ n = R ^ n * (y / R) ^ n := by
    rw [div_pow, mul_div_cancel₀ _ (pow_pos hR n).ne']
  calc y ^ n * Real.exp (-y) = R ^ n * ((y / R) ^ n * Real.exp (-y)) := by rw [h4, mul_assoc]
    _ ≤ R ^ n * (Real.exp (y - R) * Real.exp (-y)) :=
      mul_le_mul_of_nonneg_left (mul_le_mul_of_nonneg_right h2 (Real.exp_pos _).le) (pow_pos hR n).le
    _ = R ^ n * Real.exp (-R) := by rw [← Real.exp_add]; ring_nf

lemma one_sub_tanh_sq_le (u : ℝ) : 1 - Real.tanh u ^ 2 ≤ 4 * Real.exp (-(2 * |u|)) := by
  have hc : Real.exp |u| / 2 ≤ Real.cosh u := by
    rw [← Real.cosh_abs, Real.cosh_eq]
    linarith [Real.exp_pos (-|u|)]
  have hc0 : 0 < Real.cosh u := Real.cosh_pos u
  have he : 0 < Real.exp |u| := Real.exp_pos _
  have h2 : Real.exp (-(2 * |u|)) = 1 / Real.exp |u| ^ 2 := by
    rw [Real.exp_neg, one_div, ← Real.exp_nat_mul]
    norm_num
  rw [one_sub_tanh_sq, h2, div_le_iff₀ (pow_pos hc0 2)]
  have h3 : Real.exp |u| ^ 2 ≤ 4 * Real.cosh u ^ 2 := by nlinarith
  calc (1 : ℝ) = 4 * (1 / Real.exp |u| ^ 2) * (Real.exp |u| ^ 2 / 4) := by field_simp
    _ ≤ 4 * (1 / Real.exp |u| ^ 2) * Real.cosh u ^ 2 :=
      mul_le_mul_of_nonneg_left (by linarith) (by positivity)

lemma grid_lo : (((-16 * Ival.pow2 P : ℤ)) : ℝ) / 2 ^ P = -16 := by
  push_cast [pow2_cast]
  field_simp

lemma grid_hi : (((16 * Ival.pow2 P : ℤ)) : ℝ) / 2 ^ P = 16 := by
  push_cast [pow2_cast]
  field_simp

/-- σ(1 − σ) is below e^{−16} beyond ±16. -/
lemma sigmoid_var_tail {x : ℝ} (hx : 16 ≤ |x|) :
    Real.sigmoid x * (1 - Real.sigmoid x) ≤ Real.exp (-16) := by
  have h0 := Real.sigmoid_pos x
  have h1 := Real.sigmoid_lt_one x
  rcases le_abs.1 hx with h | h
  · have := (sigmoid_le_exp (-x)).trans (Real.exp_le_exp.2 (by linarith : -x ≤ -16))
    rw [Real.sigmoid_neg] at this
    nlinarith
  · have := (sigmoid_le_exp x).trans (Real.exp_le_exp.2 (by linarith : x ≤ -16))
    nlinarith

/-! ### SiLU -/

/-- silu′ = σ (1 + x (1 − σ)), slot 9. -/
def siluD : List Instr := [.var, .neg 0, .exp 1, .rat 1, .add 3 2, .inv 4, .sub 3 5, .mul 0 6, .add 3 7, .mul 5 8]

theorem siluD_ok : slopeOk siluD 9 10998399 10000000 40 (-16 * Ival.pow2 P) (16 * Ival.pow2 P) = true := by
  decide +kernel

theorem silu_slope (x : ℝ) : |Real.sigmoid x * (1 + x * (1 - Real.sigmoid x))| ≤ 10998399 / 10000000 := by
  have h0 := Real.sigmoid_pos x
  have h1 := Real.sigmoid_lt_one x
  have he := exp_neg_sixteen
  rcases le_or_gt |x| 16 with h | h
  · have := slopeOk_sound (by norm_num) 40 siluD_ok (x := x) (by
      rw [grid_lo, grid_hi]
      exact abs_le.1 h)
    have hd : denote siluD 9 noParams x = Real.sigmoid x * (1 + x * (1 - Real.sigmoid x)) := by
      dsimp_denote [siluD]
      simp [Real.sigmoid_def]
    rw [hd] at this
    exact_mod_cast this
  have hv := sigmoid_var_tail h.le
  have ht := pow_mul_exp_neg_le 1 (R := 16) (y := |x|) (by norm_num) (by norm_num) h.le
  rw [pow_one, pow_one] at ht
  have hq : 0 ≤ Real.sigmoid x * (1 - Real.sigmoid x) := mul_nonneg h0.le (by linarith)
  have hxs : |x * (Real.sigmoid x * (1 - Real.sigmoid x))| ≤ 16 * Real.exp (-16) := by
    rw [abs_mul, abs_of_nonneg hq]
    rcases lt_abs.1 h with h' | h'
    · have := (sigmoid_le_exp (-x)).trans_eq (by rw [abs_of_pos (by linarith : 0 < x)] : _ = Real.exp (-|x|))
      rw [Real.sigmoid_neg] at this
      calc |x| * (Real.sigmoid x * (1 - Real.sigmoid x)) ≤ |x| * Real.exp (-|x|) :=
          mul_le_mul_of_nonneg_left (by nlinarith) (abs_nonneg x)
        _ ≤ _ := ht
    · have := (sigmoid_le_exp x).trans_eq (by rw [abs_of_neg (by linarith : x < 0), neg_neg] : _ = Real.exp (-|x|))
      calc |x| * (Real.sigmoid x * (1 - Real.sigmoid x)) ≤ |x| * Real.exp (-|x|) :=
          mul_le_mul_of_nonneg_left (by nlinarith) (abs_nonneg x)
        _ ≤ _ := ht
  have hsplit : Real.sigmoid x * (1 + x * (1 - Real.sigmoid x)) =
      Real.sigmoid x + x * (Real.sigmoid x * (1 - Real.sigmoid x)) := by ring
  rw [hsplit]
  refine (abs_add_le _ _).trans ?_
  rw [abs_of_pos h0]
  linarith

/-- `Ops.silu` is 1.0998399-Lipschitz (below the float 1.09984). -/
theorem silu_lipschitz_declared (x y : ℝ) : |Ops.silu x - Ops.silu y| ≤ 10998399 / 10000000 * |x - y| := by
  simp only [Ops.silu_real]
  exact abs_sub_le_of_deriv (f := fun z => z * Real.sigmoid z)
    (f' := fun z => 1 * Real.sigmoid z + z * (Real.sigmoid z * (1 - Real.sigmoid z)))
    (fun z => (hasDerivAt_id' z).mul (Real.hasDerivAt_sigmoid z))
    (fun z => by
      have he : 1 * Real.sigmoid z + z * (Real.sigmoid z * (1 - Real.sigmoid z)) =
          Real.sigmoid z * (1 + z * (1 - Real.sigmoid z)) := by ring
      rw [he]
      exact silu_slope z) x y

/-! ### bounded_decay -/

/-- (e^{−5σ})′ = −5 σ (1 − σ) e^{−5σ}, slot 12. -/
def decayD : List Instr := [.var, .neg 0, .exp 1, .rat 1, .add 3 2, .inv 4, .sub 3 5, .rat (-5), .mul 7 5, .exp 8,
  .mul 5 6, .mul 10 9, .mul 7 11]

theorem decayD_ok : slopeOk decayD 12 30197 100000 40 (-16 * Ival.pow2 P) (16 * Ival.pow2 P) = true := by
  decide +kernel

theorem decay_slope (x : ℝ) :
    |-5 * (Real.sigmoid x * (1 - Real.sigmoid x) * Real.exp (-5 * Real.sigmoid x))| ≤ 30197 / 100000 := by
  have h0 := Real.sigmoid_pos x
  have h1 := Real.sigmoid_lt_one x
  rcases le_or_gt |x| 16 with h | h
  · have := slopeOk_sound (by norm_num) 40 decayD_ok (x := x) (by
      rw [grid_lo, grid_hi]
      exact abs_le.1 h)
    have hd : denote decayD 12 noParams x =
        -5 * (Real.sigmoid x * (1 - Real.sigmoid x) * Real.exp (-5 * Real.sigmoid x)) := by
      dsimp_denote [decayD]
      simp [Real.sigmoid_def]
    rw [hd] at this
    exact_mod_cast this
  have hv := sigmoid_var_tail h.le
  have hq : 0 ≤ Real.sigmoid x * (1 - Real.sigmoid x) := mul_nonneg h0.le (by linarith)
  have he1 : Real.exp (-5 * Real.sigmoid x) ≤ 1 := Real.exp_le_one_iff.2 (by linarith)
  have he0 := Real.exp_pos (-5 * Real.sigmoid x)
  have h5 : |(-5 : ℝ)| = 5 := by norm_num
  rw [abs_mul, h5, abs_of_nonneg (mul_nonneg hq he0.le)]
  have : Real.sigmoid x * (1 - Real.sigmoid x) * Real.exp (-5 * Real.sigmoid x) ≤ Real.exp (-16) :=
    (mul_le_of_le_one_right hq he1).trans hv
  linarith [exp_neg_sixteen]

/-- `Ops.boundedDecay` is 0.30197-Lipschitz (a min with a constant keeps the constant). -/
theorem boundedDecay_lipschitz_declared (x y : ℝ) :
    |Ops.boundedDecay x - Ops.boundedDecay y| ≤ 30197 / 100000 * |x - y| := by
  rw [Ops.boundedDecay_real, Ops.boundedDecay_real]
  refine (abs_min_sub_min_le_max _ _ _ _).trans ?_
  simp only [sub_self, abs_zero, Ops.sigmoid_real]
  refine max_le ?_ (by positivity)
  exact abs_sub_le_of_deriv (f := fun z => Real.exp (-5 * Real.sigmoid z))
    (f' := fun z => Real.exp (-5 * Real.sigmoid z) * (-5 * (Real.sigmoid z * (1 - Real.sigmoid z))))
    (fun z => ((Real.hasDerivAt_sigmoid z).const_mul (-5)).exp)
    (fun z => by
      have he : Real.exp (-5 * Real.sigmoid z) * (-5 * (Real.sigmoid z * (1 - Real.sigmoid z))) =
          -5 * (Real.sigmoid z * (1 - Real.sigmoid z) * Real.exp (-5 * Real.sigmoid z)) := by ring
      rw [he]
      exact decay_slope z) x y

/-! ### tanh-approximated GELU -/

/-- ATen's kBeta and kKappa as executed. -/
noncomputable def gtArg (x : ℝ) : ℝ := 7978845608028654 / 10000000000000000 * (x + 44715 / 1000000 * (x * x * x))

/-- gelu_tanh′, as `Ops.geluTanhVjp 1`. -/
noncomputable def gtSlope (x : ℝ) : ℝ :=
  (1 + Real.tanh (gtArg x)) / 2 + x / 2 * ((1 - Real.tanh (gtArg x) ^ 2)
    * (7978845608028654 / 10000000000000000 * (1 + 44715 / 1000000 * (3 * x ^ 2))))

/-- `gtSlope`, slot 23. -/
def gtD : List Instr := [.var, .sq 0, .mul 0 1, .rat (44715 / 1000000), .mul 3 2, .add 0 4,
  .rat (7978845608028654 / 10000000000000000), .mul 6 5, .tanh 7, .rat 1, .add 9 8, .rat (1 / 2), .mul 11 10,
  .sq 8, .sub 9 13, .rat 3, .mul 15 1, .mul 3 16, .add 9 17, .mul 6 18, .mul 14 19, .mul 0 20, .mul 11 21,
  .add 12 22]

theorem gtD_ok : slopeOk gtD 23 112900 100000 40 (-16 * Ival.pow2 P) (16 * Ival.pow2 P) = true := by
  decide +kernel

theorem gt_slope (x : ℝ) : |gtSlope x| ≤ 112900 / 100000 := by
  rcases le_or_gt |x| 16 with h | h
  · have := slopeOk_sound (by norm_num) 40 gtD_ok (x := x) (by
      rw [grid_lo, grid_hi]
      exact abs_le.1 h)
    have hd : denote gtD 23 noParams x = gtSlope x := by
      dsimp_denote [gtD, gtSlope, gtArg]
      push_cast
      ring_nf
    rw [hd] at this
    exact_mod_cast this
  set T := Real.tanh (gtArg x) with hT
  have hT1 : T < 1 := Real.tanh_lt_one _
  have hT0 : -1 < T := Real.neg_one_lt_tanh _
  have hy : 0 ≤ |x| := abs_nonneg x
  have hsq : x ^ 2 = |x| ^ 2 := (sq_abs x).symm
  have harg : |x| ≤ 2 * |gtArg x| := by
    have hfac : gtArg x = 7978845608028654 / 10000000000000000 * (1 + 44715 / 1000000 * x ^ 2) * x := by
      unfold gtArg
      ring
    have hc : (1 : ℝ) / 2 ≤ 7978845608028654 / 10000000000000000 * (1 + 44715 / 1000000 * x ^ 2) := by
      nlinarith [sq_nonneg x]
    rw [hfac, abs_mul, abs_of_nonneg (by linarith :
      (0 : ℝ) ≤ 7978845608028654 / 10000000000000000 * (1 + 44715 / 1000000 * x ^ 2))]
    nlinarith [mul_le_mul_of_nonneg_right hc hy]
  have hsech : 1 - T ^ 2 ≤ 4 * Real.exp (-|x|) :=
    (one_sub_tanh_sq_le _).trans (mul_le_mul_of_nonneg_left (Real.exp_le_exp.2 (by linarith)) (by norm_num))
  have hsech0 : 0 ≤ 1 - T ^ 2 := by nlinarith
  have hpoly : 7978845608028654 / 10000000000000000 * (1 + 44715 / 1000000 * (3 * x ^ 2)) ≤ 2 * |x| ^ 2 := by
    rw [hsq]
    nlinarith
  have hpoly0 : (0 : ℝ) ≤ 7978845608028654 / 10000000000000000 * (1 + 44715 / 1000000 * (3 * x ^ 2)) := by
    positivity
  have ht := pow_mul_exp_neg_le 3 (R := 16) (y := |x|) (by norm_num) (by norm_num) h.le
  have hsecond : |x / 2 * ((1 - T ^ 2) *
      (7978845608028654 / 10000000000000000 * (1 + 44715 / 1000000 * (3 * x ^ 2))))| ≤
      4 * (|x| ^ 3 * Real.exp (-|x|)) := by
    rw [abs_mul, abs_div, abs_of_pos (by norm_num : (0 : ℝ) < 2), abs_of_nonneg (mul_nonneg hsech0 hpoly0)]
    calc |x| / 2 * ((1 - T ^ 2) *
          (7978845608028654 / 10000000000000000 * (1 + 44715 / 1000000 * (3 * x ^ 2))))
        ≤ |x| / 2 * (4 * Real.exp (-|x|) * (2 * |x| ^ 2)) :=
          mul_le_mul_of_nonneg_left (mul_le_mul hsech hpoly hpoly0 (by positivity)) (by positivity)
      _ = 4 * (|x| ^ 3 * Real.exp (-|x|)) := by ring
  have hfirst : |(1 + T) / 2| ≤ 1 := by
    rw [abs_le]
    constructor <;> linarith
  unfold gtSlope
  refine (abs_add_le _ _).trans ?_
  have he := exp_neg_sixteen
  nlinarith

theorem geluTanh_hasDerivAt (y : ℝ) : HasDerivAt (fun z => z / 2 * (1 + Real.tanh (gtArg z))) (gtSlope y) y := by
  have h3 : HasDerivAt (fun z : ℝ => z * z * z) (3 * y ^ 2) y := by
    convert hasDerivAt_pow 3 y using 1
    funext z
    ring
  have hin : HasDerivAt gtArg (7978845608028654 / 10000000000000000 * (1 + 44715 / 1000000 * (3 * y ^ 2))) y :=
    (((hasDerivAt_id' y).add (h3.const_mul _)).const_mul _).congr_deriv (by ring)
  have ht := (hasDerivAt_tanh' (gtArg y)).comp y hin
  refine (((hasDerivAt_id' y).div_const 2).mul (ht.const_add 1)).congr_deriv ?_
  unfold gtSlope
  simp only [Function.comp_apply]
  ring

/-- `Ops.geluTanh` is 1.129-Lipschitz. -/
theorem geluTanh_lipschitz_declared (x y : ℝ) :
    |Ops.geluTanh x - Ops.geluTanh y| ≤ 112900 / 100000 * |x - y| := by
  rw [Ops.geluTanh_real, Ops.geluTanh_real]
  exact abs_sub_le_of_deriv geluTanh_hasDerivAt gt_slope x y

end TensorEngine.ActLower

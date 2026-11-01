/- Pointwise inequalities for the executed activations (`Ops.tanhAct`, `Ops.sigmoid`, `Ops.silu` and their backward maps
   `Ops.tanhVjp`, `Ops.sigmoidVjp`, `Ops.siluVjp`, `Ops.reluVjp`, at dy = 1), the deterministic half of the ActLower
   brackets: integrated against a Gaussian (or any law with the stated moments) in `Proofs/ActLower/Gaussian.lean`.

   * tanh: x² ≤ tanh² x (1 + x²) (from |sinh x| ≥ |x|), hence the quadratic minorant
     (1 + 2u₀) x² − x⁴ ≤ (1 + u₀)² tanh² x for every u₀ (tangent at x² = u₀; the gap is x² (x² − u₀)² / (1 + x²));
     1 − tanh² x = 1 / cosh² x ≥ exp(−x²) (cosh x ≤ exp(x²/2)).
   * sigmoid: σ(x) = 1/2 + tanh(x/2)/2 and σ(x)(1 − σ(x)) = (1 − tanh²(x/2))/4.
   * silu: silu(x)² + silu(−x)² = x² (σ² + (1 − σ)²) ∈ [x²/2, x²]; silu'(x)² + silu'(−x)² ≥ 1/4 (silu' ≥ σ ≥ 1/2 on
     x ≥ 0) and |silu'| ≤ 3/2.
   * relu: relu'(x)² + relu'(−x)² = 1 for x ≠ 0.
   Helpers live in namespace `TensorEngine.ActLower` (no clash with other areas' lemma names). -/
import Mathlib.Analysis.SpecialFunctions.Trigonometric.Series
import Mathlib.Analysis.SpecialFunctions.Trigonometric.DerivHyp
import Mathlib.Analysis.SpecialFunctions.Sigmoid
import TensorEngine.OpsReal.Elementwise

namespace TensorEngine.ActLower

open Ops

/-! ### tanh -/

lemma sq_le_sinh_sq (x : ℝ) : x ^ 2 ≤ Real.sinh x ^ 2 := by
  rcases le_total 0 x with h | h
  · have := Real.self_le_sinh_iff.mpr h
    nlinarith
  · have := Real.sinh_le_self_iff.mpr h
    nlinarith

@[fun_prop] lemma continuous_tanh : Continuous Real.tanh := by
  have : Real.tanh = fun x => Real.sinh x / Real.cosh x := funext Real.tanh_eq_sinh_div_cosh
  rw [this]
  exact Real.continuous_sinh.div Real.continuous_cosh fun x => (Real.cosh_pos x).ne'

lemma tanh_eq_div (x : ℝ) : Real.tanh x = Real.sinh x / Real.cosh x := Real.tanh_eq_sinh_div_cosh x

/-- tanh² x = sinh² x / (sinh² x + 1). -/
lemma tanh_sq_eq (x : ℝ) : Real.tanh x ^ 2 = Real.sinh x ^ 2 / (Real.sinh x ^ 2 + 1) := by
  rw [tanh_eq_div, div_pow, Real.cosh_sq]

/-- 1 − tanh² x = 1 / cosh² x. -/
lemma one_sub_tanh_sq (x : ℝ) : 1 - Real.tanh x ^ 2 = 1 / Real.cosh x ^ 2 := by
  have hc : 0 < Real.cosh x := Real.cosh_pos x
  rw [tanh_eq_div, div_pow, Real.cosh_sq]
  have : 0 < Real.sinh x ^ 2 + 1 := by positivity
  field_simp
  ring

lemma tanh_sq_le_one (x : ℝ) : Real.tanh x ^ 2 ≤ 1 :=
  (sq_le_one_iff_abs_le_one _).2 (Real.abs_tanh_lt_one x).le

/-- x² ≤ tanh² x · (1 + x²), i.e. tanh² x ≥ x² / (1 + x²). -/
lemma sq_le_tanh_sq_mul (x : ℝ) : x ^ 2 ≤ Real.tanh x ^ 2 * (1 + x ^ 2) := by
  rw [tanh_sq_eq]
  have hs := sq_le_sinh_sq x
  have hpos : 0 < Real.sinh x ^ 2 + 1 := by positivity
  rw [div_mul_eq_mul_div, le_div_iff₀ hpos]
  nlinarith

/-- |tanh y| ≥ 1/2 for |y| ≥ 1 (from y² ≤ tanh² y (1 + y²)). -/
lemma half_le_abs_tanh {y : ℝ} (hy : 1 ≤ |y|) : 1 / 2 ≤ |Real.tanh y| := by
  have h := sq_le_tanh_sq_mul y
  have hy2 : 1 ≤ y ^ 2 := by nlinarith [sq_abs y, abs_nonneg y]
  by_contra hge
  have h2 : Real.tanh y ^ 2 < 1 / 4 := by
    nlinarith [abs_nonneg (Real.tanh y), sq_abs (Real.tanh y), lt_of_not_ge hge]
  nlinarith

/-- The quadratic minorant of tanh² tangent at x² = u₀: (1 + 2u₀) x² − x⁴ ≤ (1 + u₀)² tanh² x (any real u₀). -/
lemma tanh_sq_quad (x u0 : ℝ) : (1 + 2 * u0) * x ^ 2 - x ^ 4 ≤ (1 + u0) ^ 2 * Real.tanh x ^ 2 := by
  have h := sq_le_tanh_sq_mul x
  set u := x ^ 2 with hu
  have hu0 : 0 ≤ u := sq_nonneg x
  have hx4 : x ^ 4 = u ^ 2 := by rw [hu]; ring
  rw [hx4]
  set T := Real.tanh x ^ 2
  have hpos : 0 < 1 + u := by linarith
  -- multiply the goal by 1 + u > 0
  have key : ((1 + 2 * u0) * u - u ^ 2) * (1 + u) ≤ (1 + u0) ^ 2 * T * (1 + u) := by
    have e : ((1 + 2 * u0) * u - u ^ 2) * (1 + u) = (1 + u0) ^ 2 * u - u * (u - u0) ^ 2 := by ring
    rw [e]
    have : (1 + u0) ^ 2 * u ≤ (1 + u0) ^ 2 * (T * (1 + u)) := mul_le_mul_of_nonneg_left h (sq_nonneg _)
    nlinarith [mul_nonneg hu0 (sq_nonneg (u - u0))]
  exact le_of_mul_le_mul_right key hpos

/-- exp(−x²) ≤ 1 − tanh² x (cosh x ≤ exp(x²/2)). -/
lemma exp_neg_sq_le_sech_sq (x : ℝ) : Real.exp (-x ^ 2) ≤ 1 - Real.tanh x ^ 2 := by
  rw [one_sub_tanh_sq]
  have hc : 0 < Real.cosh x := Real.cosh_pos x
  have h1 : Real.cosh x ^ 2 ≤ Real.exp (x ^ 2) := by
    have := pow_le_pow_left₀ hc.le (Real.cosh_le_exp_half_sq x) 2
    calc Real.cosh x ^ 2 ≤ Real.exp (x ^ 2 / 2) ^ 2 := this
      _ = Real.exp (x ^ 2) := by rw [← Real.exp_nat_mul]; ring_nf
  rw [Real.exp_neg, ← one_div]
  exact one_div_le_one_div_of_le (by positivity) h1

lemma sech_sq_nonneg (x : ℝ) : 0 ≤ 1 - Real.tanh x ^ 2 := by linarith [tanh_sq_le_one x]

lemma sech_sq_le_one (x : ℝ) : 1 - Real.tanh x ^ 2 ≤ 1 := by linarith [sq_nonneg (Real.tanh x)]

/-- The executed tanh backward at dy = 1, squared: (1 − tanh² x)². -/
lemma tanhVjp_one_sq (x : ℝ) : (tanhVjp 1 x) ^ 2 = (1 - Real.tanh x ^ 2) ^ 2 := by
  rw [tanhVjp_real]; ring

/-- exp(−2x²) ≤ (1 − tanh² x)². -/
lemma exp_neg_two_sq_le_sech_four (x : ℝ) : Real.exp (-(2 * x ^ 2)) ≤ (1 - Real.tanh x ^ 2) ^ 2 := by
  have h := exp_neg_sq_le_sech_sq x
  have e : Real.exp (-(2 * x ^ 2)) = Real.exp (-x ^ 2) ^ 2 := by
    rw [← Real.exp_nat_mul]; ring_nf
  rw [e]
  exact pow_le_pow_left₀ (Real.exp_pos _).le h 2

/-- (1 − tanh² x)² ≤ 1 − tanh² x. -/
lemma sech_four_le_sech_sq (x : ℝ) : (1 - Real.tanh x ^ 2) ^ 2 ≤ 1 - Real.tanh x ^ 2 := by
  have h0 := sech_sq_nonneg x
  have h1 := sech_sq_le_one x
  nlinarith

/-! ### sigmoid -/

lemma sigmoid_eq_tanh_half (z : ℝ) : Real.sigmoid z = 1 / 2 + Real.tanh (z / 2) / 2 := by
  have ha : 0 < Real.exp (z / 2) := Real.exp_pos _
  have h1 : Real.exp (-z) = (Real.exp (z / 2) ^ 2)⁻¹ := by
    rw [← Real.exp_nat_mul, ← Real.exp_neg]
    congr 1; push_cast; ring
  have h2 : Real.exp (-(z / 2)) = (Real.exp (z / 2))⁻¹ := Real.exp_neg _
  rw [Real.sigmoid_def, Real.tanh_eq, h1, h2]
  field_simp
  ring

/-- σ(x)² = 1/4 + tanh(x/2)/2 + tanh²(x/2)/4. -/
lemma sigmoid_sq_eq (x : ℝ) :
    (sigmoid x) ^ 2 = 1 / 4 + Real.tanh (x / 2) / 2 + Real.tanh (x / 2) ^ 2 / 4 := by
  rw [sigmoid_real, sigmoid_eq_tanh_half]; ring

/-- The executed sigmoid backward at dy = 1, squared: (σ(1 − σ))² = (1 − tanh²(x/2))² / 16. -/
lemma sigmoidVjp_one_sq (x : ℝ) : (sigmoidVjp 1 x) ^ 2 = (1 - Real.tanh (x / 2) ^ 2) ^ 2 / 16 := by
  rw [sigmoidVjp_real, sigmoid_eq_tanh_half]; ring

/-! ### SiLU -/

lemma silu_sq_add (x : ℝ) :
    (silu x) ^ 2 + (silu (-x)) ^ 2 = x ^ 2 * (Real.sigmoid x ^ 2 + (1 - Real.sigmoid x) ^ 2) := by
  rw [silu_real, silu_real, Real.sigmoid_neg]; ring

lemma silu_sq_add_ge (x : ℝ) : x ^ 2 / 2 ≤ (silu x) ^ 2 + (silu (-x)) ^ 2 := by
  rw [silu_sq_add]
  have : 1 / 2 ≤ Real.sigmoid x ^ 2 + (1 - Real.sigmoid x) ^ 2 := by
    nlinarith [sq_nonneg (2 * Real.sigmoid x - 1)]
  nlinarith [sq_nonneg x]

lemma silu_sq_add_le (x : ℝ) : (silu x) ^ 2 + (silu (-x)) ^ 2 ≤ x ^ 2 := by
  rw [silu_sq_add]
  have h0 := Real.sigmoid_nonneg x
  have h1 := Real.sigmoid_le_one x
  have : Real.sigmoid x ^ 2 + (1 - Real.sigmoid x) ^ 2 ≤ 1 := by nlinarith
  nlinarith [sq_nonneg x]

lemma silu_sq_le (x : ℝ) : (silu x) ^ 2 ≤ x ^ 2 := by
  have := silu_sq_add_le x
  nlinarith [sq_nonneg (silu (-x))]

lemma one_half_le_sigmoid {x : ℝ} (hx : 0 ≤ x) : 1 / 2 ≤ Real.sigmoid x := by
  have := Real.sigmoid_le hx
  rw [Real.sigmoid_zero] at this
  linarith

/-- The executed SiLU backward at dy = 1: σ (1 + x (1 − σ)). -/
lemma siluVjp_one (x : ℝ) : siluVjp 1 x = Real.sigmoid x * (1 + x * (1 - Real.sigmoid x)) := by
  rw [siluVjp_real]; ring

lemma one_half_le_siluVjp {x : ℝ} (hx : 0 ≤ x) : 1 / 2 ≤ siluVjp 1 x := by
  rw [siluVjp_one]
  have hs := one_half_le_sigmoid hx
  have h1 := Real.sigmoid_le_one x
  have : 1 ≤ 1 + x * (1 - Real.sigmoid x) := by nlinarith
  nlinarith

/-- silu'(x)² + silu'(−x)² ≥ 1/4. -/
lemma siluVjp_sq_add_ge (x : ℝ) : 1 / 4 ≤ (siluVjp 1 x) ^ 2 + (siluVjp 1 (-x)) ^ 2 := by
  rcases le_total 0 x with h | h
  · have := one_half_le_siluVjp h
    nlinarith [sq_nonneg (siluVjp 1 (-x))]
  · have := one_half_le_siluVjp (neg_nonneg.mpr h)
    nlinarith [sq_nonneg (siluVjp 1 x)]

lemma sigmoid_mul_one_sub_le (x : ℝ) : Real.sigmoid x * (1 - Real.sigmoid x) ≤ Real.exp (-|x|) := by
  have key : ∀ y : ℝ, 0 ≤ y → Real.sigmoid y * (1 - Real.sigmoid y) ≤ Real.exp (-y) := by
    intro y hy
    have h1 : 1 - Real.sigmoid y = Real.sigmoid y * Real.exp (-y) := by
      rw [← Real.sigmoid_neg, Real.sigmoid_mul_rexp_neg]
    rw [h1]
    have hs0 := Real.sigmoid_pos y
    have hs1 := Real.sigmoid_le_one y
    have he := Real.exp_pos (-y)
    nlinarith [mul_pos hs0 he, mul_le_mul_of_nonneg_left hs1 (mul_pos hs0 he).le]
  rcases le_total 0 x with h | h
  · rw [abs_of_nonneg h]; exact key x h
  · rw [abs_of_nonpos h]
    have := key (-x) (neg_nonneg.mpr h)
    rwa [Real.sigmoid_neg, mul_comm, sub_sub_cancel] at this

lemma abs_mul_exp_neg_abs_le (x : ℝ) : |x| * Real.exp (-|x|) ≤ 1 / 2 := by
  have h1 : |x| ≤ Real.exp (|x| - 1) := by linarith [Real.add_one_le_exp (|x| - 1)]
  have h2 : Real.exp (|x| - 1) = Real.exp |x| * Real.exp (-1) := by rw [← Real.exp_add]; ring_nf
  have h3 : Real.exp |x| * Real.exp (-|x|) = 1 := by rw [← Real.exp_add]; simp
  have h4 : Real.exp (-1) ≤ 1 / 2 := by
    have := Real.add_one_le_exp (1 : ℝ)
    rw [Real.exp_neg, inv_eq_one_div]
    exact one_div_le_one_div_of_le (by norm_num) (by linarith)
  calc |x| * Real.exp (-|x|) ≤ Real.exp |x| * Real.exp (-1) * Real.exp (-|x|) := by
        rw [← h2]; exact mul_le_mul_of_nonneg_right h1 (Real.exp_pos _).le
    _ = Real.exp (-1) := by rw [mul_right_comm, h3, one_mul]
    _ ≤ 1 / 2 := h4

/-- |silu'(x)| ≤ 3/2 (the true supremum is about 1.1). -/
lemma abs_siluVjp_le (x : ℝ) : |siluVjp 1 x| ≤ 3 / 2 := by
  rw [siluVjp_one]
  have hs0 := Real.sigmoid_pos x
  have hs1 := Real.sigmoid_le_one x
  have hss := sigmoid_mul_one_sub_le x
  have hxe := abs_mul_exp_neg_abs_le x
  have hq : |x * (Real.sigmoid x * (1 - Real.sigmoid x))| ≤ 1 / 2 := by
    rw [abs_mul, abs_of_nonneg (mul_nonneg hs0.le (by linarith))]
    calc |x| * (Real.sigmoid x * (1 - Real.sigmoid x)) ≤ |x| * Real.exp (-|x|) :=
          mul_le_mul_of_nonneg_left hss (abs_nonneg _)
      _ ≤ 1 / 2 := hxe
  have : Real.sigmoid x * (1 + x * (1 - Real.sigmoid x))
      = Real.sigmoid x + x * (Real.sigmoid x * (1 - Real.sigmoid x)) := by ring
  rw [this, abs_le] at *
  obtain ⟨hq1, hq2⟩ := hq
  constructor <;> linarith

lemma siluVjp_sq_le (x : ℝ) : (siluVjp 1 x) ^ 2 ≤ 9 / 4 := by
  have h := abs_siluVjp_le x
  have : (siluVjp 1 x) ^ 2 = |siluVjp 1 x| ^ 2 := (sq_abs _).symm
  rw [this]
  nlinarith [abs_nonneg (siluVjp 1 x)]

/-! ### ReLU -/

lemma reluVjp_one_sq (x : ℝ) : (reluVjp 1 x) ^ 2 = if 0 < x then 1 else 0 := by
  rw [reluVjp_real]; split_ifs <;> norm_num

lemma reluVjp_sq_add {x : ℝ} (hx : x ≠ 0) : (reluVjp 1 x) ^ 2 + (reluVjp 1 (-x)) ^ 2 = 1 := by
  rw [reluVjp_one_sq, reluVjp_one_sq]
  rcases lt_or_gt_of_ne hx with h | h
  · have : 0 < -x := by linarith
    simp [this, not_lt.mpr h.le]
  · have : ¬ (0 < -x) := by linarith
    simp [h, this]

end TensorEngine.ActLower

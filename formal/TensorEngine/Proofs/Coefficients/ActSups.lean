/- The elementary suprema of the four smooth activations' derivatives (claim `activation_derivative_sups`), behind the
   readout certificates' `smooth_shift_lower` (hypotheses: F' differentiable-derivative of F, |F'| <= sup1, F' is
   S2-Lipschitz) and their E|phi'| >= E phi'^2 / sup|phi'| steps:
   * tanh:    F' = 1 - tanh^2,          |F'| <= 1,    |F''| = |2 t (1 - t^2)| <= 4/5   (true max 0.7698);
   * sigmoid: F' = s (1 - s),           |F'| <= 1/4,  |F''| = |s (1 - s) (1 - 2 s)| <= 1/10   (true max 0.0962);
   * silu:    F' = s (1 + x (1 - s)),   |F'| <= 5/4,  |F''| = |s' (2 + x (1 - 2 s))| <= 1/2   (true: 1.0998, 1/2);
   * gelu:    F' = Phi + x phi,         |F'| <= 5/4,  |F''| = |phi (2 - x^2)| <= 4/5   (true: 1.129, 0.7979).
   Lipschitz bounds come from the mean value theorem on |F''|. -/
import Mathlib.Analysis.Real.Sqrt
import Mathlib.Analysis.SpecialFunctions.Exponential
import Mathlib.Analysis.SpecialFunctions.Sigmoid
import Mathlib.Basic.Real.Sign
import Mathlib.Basic.Real.Basic
import Mathlib.Tactic.Ring
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Positivity
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.NormNum
import TensorEngine.Proofs.ElementwiseBasic
import TensorEngine.Proofs.Gelu.Pointwise

open Set

namespace TensorEngine.Coefficients

open Ops

/-- The mean value theorem in the form used throughout: a bounded derivative makes f Lipschitz. -/
lemma lip_of_deriv {f f' : ℝ → ℝ} {C : ℝ} (hf : ∀ y, HasDerivAt f (f' y) y) (hb : ∀ y, |f' y| ≤ C)
    (a b : ℝ) : |f a - f b| ≤ C * |a - b| := by
  have := Convex.norm_image_sub_le_of_norm_deriv_le (f := f) (C := C) (s := Set.univ) (x := b) (y := a)
    (fun y _ => (hf y).differentiableAt) (fun y _ => by rw [(hf y).deriv]; simpa using hb y) convex_univ
    (Set.mem_univ _) (Set.mem_univ _)
  simpa [Real.norm_eq_abs] using this

/-- t (1 - t^2) <= 2/5 on [0, 1] (the true maximum, at t = 1/sqrt 3, is 0.3849): the tangent-at-4/7 bound. -/
lemma cubic_le (t : ℝ) (h0 : 0 ≤ t) (h1 : t ≤ 1) : t * (1 - t ^ 2) ≤ 2 / 5 := by
  nlinarith [mul_nonneg (sq_nonneg (t - 4 / 7)) (by linarith : 0 ≤ t + 8 / 7)]

/-- |t (1 - t^2)| <= 2/5 for |t| <= 1. -/
lemma abs_cubic_le (t : ℝ) (h : |t| ≤ 1) : |t * (1 - t ^ 2)| ≤ 2 / 5 := by
  have h1 := (abs_le.1 h).2
  have h2 := (abs_le.1 h).1
  rw [abs_le]
  rcases le_total 0 t with ht | ht
  · have := cubic_le t ht h1
    constructor <;> nlinarith [mul_nonneg ht (by nlinarith : (0 : ℝ) ≤ 1 - t ^ 2)]
  · have := cubic_le (-t) (by linarith) (by linarith)
    constructor <;> nlinarith [mul_nonneg (by linarith : (0 : ℝ) ≤ -t) (by nlinarith : (0 : ℝ) ≤ 1 - t ^ 2)]

/-! ### tanh -/

lemma tanh_deriv2 (x : ℝ) :
    HasDerivAt (fun y => 1 - Real.tanh y ^ 2) (-(2 * Real.tanh x * (1 - Real.tanh x ^ 2))) x := by
  have h := ((hasDerivAt_tanh' x).pow 2).const_sub 1
  refine h.congr_deriv ?_
  simp

theorem tanh_sups :
    (∀ x : ℝ, HasDerivAt (fun y : ℝ => Ops.tanhAct y) (Ops.tanhVjp 1 x) x) ∧
    (∀ x : ℝ, |Ops.tanhVjp 1 x| ≤ 1) ∧
    (∀ x y : ℝ, |Ops.tanhVjp 1 x - Ops.tanhVjp 1 y| ≤ 4 / 5 * |x - y|) := by
  have hF' : ∀ x : ℝ, Ops.tanhVjp 1 x = 1 - Real.tanh x ^ 2 := fun x => by rw [tanhVjp_real]; ring
  have hlt : ∀ x : ℝ, Real.tanh x ^ 2 < 1 := Real.tanh_sq_lt_one
  refine ⟨fun x => ?_, fun x => ?_, fun x y => ?_⟩
  · rw [hF']
    simpa using hasDerivAt_tanh' x
  · rw [hF', abs_le]
    have := hlt x
    constructor <;> nlinarith [sq_nonneg (Real.tanh x)]
  · simp only [hF']
    refine lip_of_deriv (f := fun y => 1 - Real.tanh y ^ 2)
      (f' := fun y => -(2 * Real.tanh y * (1 - Real.tanh y ^ 2))) tanh_deriv2 (fun y => ?_) x y
    have hy : |Real.tanh y| ≤ 1 := (abs_lt.2 ⟨by nlinarith [hlt y], by nlinarith [hlt y]⟩ : |Real.tanh y| < 1).le
    have := abs_cubic_le _ hy
    have e : |-(2 * Real.tanh y * (1 - Real.tanh y ^ 2))| = 2 * |Real.tanh y * (1 - Real.tanh y ^ 2)| := by
      rw [abs_neg, show 2 * Real.tanh y * (1 - Real.tanh y ^ 2) = 2 * (Real.tanh y * (1 - Real.tanh y ^ 2)) by ring,
        abs_mul, abs_two]
    rw [e]
    linarith

/-! ### sigmoid -/

lemma sigmoid_deriv2 (x : ℝ) :
    HasDerivAt (fun y => (1 - Real.sigmoid y) * Real.sigmoid y)
      (Real.sigmoid x * (1 - Real.sigmoid x) * (1 - 2 * Real.sigmoid x)) x := by
  have hs := Real.hasDerivAt_sigmoid x
  have h := (hs.const_sub 1).mul hs
  refine h.congr_deriv ?_
  ring

theorem sigmoid_sups :
    (∀ x : ℝ, HasDerivAt (fun y : ℝ => Ops.sigmoid y) (Ops.sigmoidVjp 1 x) x) ∧
    (∀ x : ℝ, |Ops.sigmoidVjp 1 x| ≤ 1 / 4) ∧
    (∀ x y : ℝ, |Ops.sigmoidVjp 1 x - Ops.sigmoidVjp 1 y| ≤ 1 / 10 * |x - y|) := by
  have hF' : ∀ x : ℝ, Ops.sigmoidVjp 1 x = (1 - Real.sigmoid x) * Real.sigmoid x := fun x => by
    rw [sigmoidVjp_real]; ring
  refine ⟨fun x => ?_, fun x => ?_, fun x y => ?_⟩
  · rw [hF']
    have : (fun y : ℝ => Ops.sigmoid y) = Real.sigmoid := funext sigmoid_real
    rw [this]
    simpa [mul_comm] using Real.hasDerivAt_sigmoid x
  · rw [hF']
    have h0 := Real.sigmoid_pos x
    have h1 := Real.sigmoid_lt_one x
    rw [abs_of_nonneg (by nlinarith)]
    nlinarith [sq_nonneg (Real.sigmoid x - 1 / 2)]
  · simp only [hF']
    refine lip_of_deriv (f := fun y => (1 - Real.sigmoid y) * Real.sigmoid y)
      (f' := fun y => Real.sigmoid y * (1 - Real.sigmoid y) * (1 - 2 * Real.sigmoid y)) sigmoid_deriv2
      (fun y => ?_) x y
    have h0 := Real.sigmoid_pos y
    have h1 := Real.sigmoid_lt_one y
    -- with w = 1 - 2 s: s (1 - s) (1 - 2 s) = w (1 - w^2) / 4
    have hw : |1 - 2 * Real.sigmoid y| ≤ 1 := abs_le.2 ⟨by linarith, by linarith⟩
    have key := abs_cubic_le _ hw
    have e : Real.sigmoid y * (1 - Real.sigmoid y) * (1 - 2 * Real.sigmoid y) =
        (1 - 2 * Real.sigmoid y) * (1 - (1 - 2 * Real.sigmoid y) ^ 2) / 4 := by ring
    rw [e, abs_div, abs_of_pos (by norm_num : (0 : ℝ) < 4), div_le_iff₀ (by norm_num)]
    linarith

/-! ### silu -/

lemma silu_deriv2 (x : ℝ) :
    HasDerivAt (fun y => Real.sigmoid y * (1 + y * (1 - Real.sigmoid y)))
      (2 * (Real.sigmoid x * (1 - Real.sigmoid x)) +
        x * (Real.sigmoid x * (1 - Real.sigmoid x) * (1 - 2 * Real.sigmoid x))) x := by
  have hs := Real.hasDerivAt_sigmoid x
  have h := hs.mul (((hasDerivAt_id' x).mul (hs.const_sub 1)).const_add 1)
  refine h.congr_deriv ?_
  simp
  ring

/-- sigma' = (1 - tanh(x/2)^2) / 4. -/
lemma sigmoid_mul_eq (x : ℝ) : Real.sigmoid x * (1 - Real.sigmoid x) = (1 - Real.tanh (x / 2) ^ 2) / 4 := by
  rw [sigmoid_eq_tanh]; ring

/-- u (1 - tanh(u)^2) <= 1/2 for u >= 0 (1 - tanh^2 = 1 / cosh^2 and cosh^2 = 1 + sinh^2 >= 1 + u^2 >= 2 u). -/
lemma mul_one_sub_tanh_sq_le (u : ℝ) (hu : 0 ≤ u) : u * (1 - Real.tanh u ^ 2) ≤ 1 / 2 := by
  have hc : 0 < Real.cosh u := Real.cosh_pos u
  have hsh : u ≤ Real.sinh u := Real.self_le_sinh_iff.2 hu
  have hcs : Real.cosh u ^ 2 = Real.sinh u ^ 2 + 1 := Real.cosh_sq u
  have e : 1 - Real.tanh u ^ 2 = 1 / Real.cosh u ^ 2 := by
    rw [Real.tanh_eq_sinh_div_cosh, div_pow]
    field_simp
    linarith
  rw [e, mul_one_div, div_le_iff₀ (by positivity)]
  nlinarith [sq_nonneg (u - 1), mul_self_le_mul_self hu hsh]

/-- |x| sigma'(x) <= 1/4. -/
lemma abs_mul_sigmoid_le (x : ℝ) : |x| * (Real.sigmoid x * (1 - Real.sigmoid x)) ≤ 1 / 4 := by
  have key : ∀ y : ℝ, 0 ≤ y → y * (Real.sigmoid y * (1 - Real.sigmoid y)) ≤ 1 / 4 := by
    intro y hy
    rw [sigmoid_mul_eq]
    have := mul_one_sub_tanh_sq_le (y / 2) (by linarith)
    nlinarith
  rcases le_total 0 x with h | h
  · rw [abs_of_nonneg h]; exact key x h
  · rw [abs_of_nonpos h]
    have := key (-x) (by linarith)
    rw [Real.sigmoid_neg] at this
    calc -x * (Real.sigmoid x * (1 - Real.sigmoid x)) = -x * ((1 - Real.sigmoid x) * (1 - (1 - Real.sigmoid x))) := by
          ring
      _ ≤ 1 / 4 := this

theorem silu_sups :
    (∀ x : ℝ, HasDerivAt (fun y : ℝ => Ops.silu y) (Ops.siluVjp 1 x) x) ∧
    (∀ x : ℝ, |Ops.siluVjp 1 x| ≤ 5 / 4) ∧
    (∀ x y : ℝ, |Ops.siluVjp 1 x - Ops.siluVjp 1 y| ≤ 1 / 2 * |x - y|) := by
  have hF' : ∀ x : ℝ, Ops.siluVjp 1 x = Real.sigmoid x * (1 + x * (1 - Real.sigmoid x)) := fun x => by
    rw [siluVjp_real]; ring
  refine ⟨fun x => ?_, fun x => ?_, fun x y => ?_⟩
  · rw [hF']
    have : (fun y : ℝ => Ops.silu y) = fun y => y * Real.sigmoid y := funext silu_real
    rw [this]
    have h := (hasDerivAt_id' x).mul (Real.hasDerivAt_sigmoid x)
    refine h.congr_deriv ?_
    ring
  · rw [hF']
    have h0 := Real.sigmoid_pos x
    have h1 := Real.sigmoid_lt_one x
    have hq := abs_mul_sigmoid_le x
    have hp : 0 ≤ Real.sigmoid x * (1 - Real.sigmoid x) := mul_nonneg h0.le (by linarith)
    have hxp : |x * (Real.sigmoid x * (1 - Real.sigmoid x))| ≤ 1 / 4 := by
      rw [abs_mul, abs_of_nonneg hp]; exact hq
    have e : Real.sigmoid x * (1 + x * (1 - Real.sigmoid x)) =
        Real.sigmoid x + x * (Real.sigmoid x * (1 - Real.sigmoid x)) := by ring
    rw [e]
    have := abs_le.1 hxp
    rw [abs_le]
    constructor <;> linarith
  · simp only [hF']
    refine lip_of_deriv (f := fun y => Real.sigmoid y * (1 + y * (1 - Real.sigmoid y)))
      (f' := fun y => 2 * (Real.sigmoid y * (1 - Real.sigmoid y)) +
        y * (Real.sigmoid y * (1 - Real.sigmoid y) * (1 - 2 * Real.sigmoid y))) silu_deriv2 (fun y => ?_) x y
    have h0 := Real.sigmoid_pos y
    have h1 := Real.sigmoid_lt_one y
    have hp : 0 ≤ Real.sigmoid y * (1 - Real.sigmoid y) := mul_nonneg h0.le (by linarith)
    have hp4 : Real.sigmoid y * (1 - Real.sigmoid y) ≤ 1 / 4 := by nlinarith [sq_nonneg (Real.sigmoid y - 1 / 2)]
    have hq := abs_mul_sigmoid_le y
    have hxe := abs_mul_exp_neg_abs_le y
    have hpe := sigmoid_mul_one_sub_le y
    -- |y| p <= |y| e^{-|y|} <= 1/2
    have hyp : |y| * (Real.sigmoid y * (1 - Real.sigmoid y)) ≤ 1 / 2 :=
      le_trans (mul_le_mul_of_nonneg_left hpe (abs_nonneg _)) hxe
    -- y (1 - 2 s) <= 0
    have hsign : y * (1 - 2 * Real.sigmoid y) ≤ 0 := by
      rw [sigmoid_eq_tanh, show 1 - 2 * (1 / 2 + Real.tanh (y / 2) / 2) = -Real.tanh (y / 2) by ring]
      rcases le_total 0 y with hy | hy
      · have := tanh_nonneg' (show 0 ≤ y / 2 by linarith)
        nlinarith
      · have h := tanh_nonneg' (show 0 ≤ -y / 2 by linarith)
        rw [show -y / 2 = -(y / 2) by ring, Real.tanh_neg] at h
        nlinarith
    have hw : |1 - 2 * Real.sigmoid y| ≤ 1 := abs_le.2 ⟨by linarith, by linarith⟩
    have e : y * (Real.sigmoid y * (1 - Real.sigmoid y) * (1 - 2 * Real.sigmoid y)) =
        (Real.sigmoid y * (1 - Real.sigmoid y)) * (y * (1 - 2 * Real.sigmoid y)) := by ring
    rw [abs_le]
    set p := Real.sigmoid y * (1 - Real.sigmoid y) with hpdef
    set w := y * (1 - 2 * Real.sigmoid y) with hwdef
    rw [e]
    have hup : p * w ≤ 0 := mul_nonpos_of_nonneg_of_nonpos hp hsign
    have hwabs : |w| ≤ |y| := by
      rw [hwdef, abs_mul]
      exact mul_le_of_le_one_right (abs_nonneg _) hw
    have hlow : -(1 / 2) ≤ p * w := by
      have : |p * w| ≤ 1 / 2 := by
        rw [abs_mul, abs_of_nonneg hp]
        calc p * |w| ≤ p * |y| := mul_le_mul_of_nonneg_left hwabs hp
          _ = |y| * p := mul_comm _ _
          _ ≤ 1 / 2 := hyp
      exact (abs_le.1 this).1
    constructor <;> nlinarith

/-! ### gelu -/

lemma hasDerivAt_normPdf (x : ℝ) : HasDerivAt Ops.normPdf (-x * Ops.normPdf x) x := by
  have h1 : HasDerivAt (fun y : ℝ => -y ^ 2 / 2) (-x) x := by
    have := ((hasDerivAt_pow 2 x).neg).div_const 2
    refine this.congr_deriv ?_
    simp
    ring
  have h2 := h1.exp.const_mul (Real.sqrt (2 * Real.pi))⁻¹
  have e : Ops.normPdf = fun y => (Real.sqrt (2 * Real.pi))⁻¹ * Real.exp (-y ^ 2 / 2) := rfl
  rw [e]
  refine h2.congr_deriv ?_
  ring

lemma geluD_deriv2 (x : ℝ) :
    HasDerivAt Gelu.geluD (Ops.normPdf x * (2 - x ^ 2)) x := by
  have h := (Gelu.hasDerivAt_normCdf x).add ((hasDerivAt_id' x).mul (hasDerivAt_normPdf x))
  have e : Gelu.geluD = fun y => Ops.normCdf y + y * Ops.normPdf y := rfl
  rw [e]
  refine h.congr_deriv ?_
  ring

/-- phi(x) |2 - x^2| <= 4/5 (phi <= 2/5 by sqrt(2 pi) >= 5/2, and |2 - x^2| exp(-x^2/2) <= 2). -/
lemma abs_normPdf_mul_le (x : ℝ) : |Ops.normPdf x * (2 - x ^ 2)| ≤ 4 / 5 := by
  have hs := Gelu.sqrt_two_pi_ge
  have hsp : 0 < Real.sqrt (2 * Real.pi) := by linarith
  set t := x ^ 2 / 2 with ht
  have ht0 : 0 ≤ t := by positivity
  have he0 := Real.exp_pos (-t)
  have he1 : Real.exp (-t) ≤ 1 := by rw [Real.exp_le_one_iff]; linarith
  have hexp : t * Real.exp (-t) ≤ 1 := by
    have h := Real.add_one_le_exp t
    have h3 : Real.exp t * Real.exp (-t) = 1 := by rw [← Real.exp_add]; simp
    nlinarith [mul_le_mul_of_nonneg_right h he0.le]
  have key : |2 - x ^ 2| * Real.exp (-t) ≤ 2 := by
    have e2 : 2 - x ^ 2 = 2 * (1 - t) := by rw [ht]; ring
    rw [e2, abs_mul, abs_of_pos (by norm_num : (0 : ℝ) < 2), mul_assoc]
    have : |1 - t| * Real.exp (-t) ≤ 1 := by
      rcases le_total t 1 with h | h
      · rw [abs_of_nonneg (by linarith)]; nlinarith
      · rw [abs_of_nonpos (by linarith)]; nlinarith
    linarith
  have hpdf : Ops.normPdf x = (Real.sqrt (2 * Real.pi))⁻¹ * Real.exp (-t) := by
    have : -x ^ 2 / 2 = -t := by rw [ht]; ring
    unfold Ops.normPdf; rw [this]
  rw [abs_mul, abs_of_pos (Gelu.normPdf_pos x), hpdf]
  have hinv : (Real.sqrt (2 * Real.pi))⁻¹ ≤ 2 / 5 := by
    rw [inv_le_comm₀ hsp (by norm_num)]; linarith
  calc (Real.sqrt (2 * Real.pi))⁻¹ * Real.exp (-t) * |2 - x ^ 2|
      = (Real.sqrt (2 * Real.pi))⁻¹ * (|2 - x ^ 2| * Real.exp (-t)) := by ring
    _ ≤ 2 / 5 * 2 := by
        apply mul_le_mul hinv key (by positivity) (by norm_num)
    _ = 4 / 5 := by norm_num

theorem gelu_sups :
    (∀ x : ℝ, HasDerivAt (fun y : ℝ => Ops.gelu y) (Ops.geluVjp 1 x) x) ∧
    (∀ x : ℝ, |Ops.geluVjp 1 x| ≤ 5 / 4) ∧
    (∀ x y : ℝ, |Ops.geluVjp 1 x - Ops.geluVjp 1 y| ≤ 4 / 5 * |x - y|) := by
  refine ⟨fun x => ?_, fun x => ?_, fun x y => ?_⟩
  · rw [Gelu.geluVjp_one]; exact Gelu.hasDerivAt_gelu x
  · rw [Gelu.geluVjp_one]; exact Gelu.abs_geluD_le x
  · simp only [Gelu.geluVjp_one]
    exact lip_of_deriv (f := Gelu.geluD) (f' := fun y => Ops.normPdf y * (2 - y ^ 2)) geluD_deriv2
      abs_normPdf_mul_le x y

end TensorEngine.Coefficients

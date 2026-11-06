/- Proofs of the generated claim statements of area Elementwise (`TensorEngine/Generated/Elementwise.lean`, generated
   from `tensor_engine/claims/elementwise.py`). One `<claim>_identity_holds` (and `<claim>_scaling_holds`
   when the claim has an exponent reading) per claim; `TensorEngine/Axioms/Elementwise.lean` checks they use no
   `sorry`. -/
import Mathlib.Analysis.Calculus.Deriv.Abs
import Mathlib.Analysis.Real.Sqrt
import Mathlib.MeasureTheory.Integral.Bochner.Basic
import Mathlib.Probability.Independence.Basic
import Mathlib.Probability.Moments.Basic
import Mathlib.Algebra.BigOperators.Ring.Finset
import Mathlib.Algebra.Order.Chebyshev
import TensorEngine.OpsReal.ElementwiseVjp
import TensorEngine.OpsReal.GeluTanh
import TensorEngine.Proofs.Common
import TensorEngine.Proofs.ElementwiseClaims

open MeasureTheory ProbabilityTheory

namespace TensorEngine

open Ops

/-! ### Forward bounds of tanh, SiLU, sigmoid -/

theorem act_bounded_forward_scaling_holds : act_bounded_forward_scaling := by
  intro N ξ hN
  simp only [rpow_sq_eq hN]
  congr 2; ring

/-- Exact GELU (`Ops.gelu` = x Φ(x)): `Proofs/Gelu/*.lean`. -/
theorem act_gelu_exact_identity_holds : act_gelu_exact_identity := Gelu.exact

theorem act_sigmoid_forward_scaling_holds : act_sigmoid_forward_scaling := by
  intro N hN
  simp

theorem act_sigmoid_forward_identity_holds : act_sigmoid_forward_identity := by
  refine ⟨fun z => ?_, ?_⟩
  · simp only [sigmoid_real]
    exact ⟨Real.sigmoid_pos z, Real.sigmoid_lt_one z, sigmoid_ge z⟩
  intro n R x hn hx
  simp only [sigmoid_real]
  refine ⟨le_meanSquare _ _ hn fun i => ?_, meanSquare_le_one _ fun i => ?_⟩
  · have hlow : 1 / (1 + Real.exp R) ≤ Real.sigmoid (x i) :=
      le_trans (one_div_le_one_div_of_le (by positivity)
        (by linarith [Real.exp_le_exp.mpr (hx i)])) (sigmoid_ge (x i))
    have := pow_le_pow_left₀ (by positivity) hlow 2
    rwa [one_div_pow] at this
  · have h0 := Real.sigmoid_pos (x i)
    have h1 := Real.sigmoid_le_one (x i)
    nlinarith

theorem act_hardsigmoid_forward_identity_holds : act_hardsigmoid_forward_identity := by
  refine ⟨by norm_num [Ops.hardSigmoid], fun v => ?_⟩
  set μ := gaussianReal 0 v with hμ
  have hs : Integrable (fun z : ℝ => (Ops.hardSigmoid z) ^ 2) μ := by
    refine (integrable_const (μ := μ) (1 : ℝ)).mono' (measurable_hardSigmoid.pow_const 2).aestronglyMeasurable
      (Filter.Eventually.of_forall fun z => ?_)
    rw [Real.norm_eq_abs, abs_of_nonneg (sq_nonneg (Ops.hardSigmoid z))]
    nlinarith [hardSigmoid_bounds z]
  have hsn : Integrable (fun z : ℝ => (Ops.hardSigmoid (-z)) ^ 2) μ := by
    refine (integrable_const (μ := μ) (1 : ℝ)).mono'
      ((measurable_hardSigmoid.comp measurable_neg).pow_const 2).aestronglyMeasurable
      (Filter.Eventually.of_forall fun z => ?_)
    rw [Real.norm_eq_abs, abs_of_nonneg (sq_nonneg (Ops.hardSigmoid (-z)))]
    nlinarith [hardSigmoid_bounds (-z)]
  have hneg : ∫ z, (Ops.hardSigmoid (-z)) ^ 2 ∂μ = ∫ z, (Ops.hardSigmoid z) ^ 2 ∂μ := by
    have hmap := integral_map (μ := μ) (φ := fun z : ℝ => -z)
      (f := fun z : ℝ => (Ops.hardSigmoid z) ^ 2) measurable_neg.aemeasurable
      (measurable_hardSigmoid.pow_const 2).aestronglyMeasurable
    rw [hμ, gaussianReal_map_neg] at hmap
    simpa using hmap.symm
  have hlower : (1 / 2 : ℝ) ≤ ∫ z, (Ops.hardSigmoid z) ^ 2 + (Ops.hardSigmoid (-z)) ^ 2 ∂μ := by
    have hc : ∫ _z : ℝ, (1 / 2 : ℝ) ∂μ = 1 / 2 := by simp
    rw [← hc]
    exact integral_mono (integrable_const _) (hs.add hsn) fun z => by
      nlinarith [hardSigmoid_add_neg z,
        sq_nonneg (Ops.hardSigmoid z - Ops.hardSigmoid (-z))]
  have hu : ∫ z, (Ops.hardSigmoid z) ^ 2 ∂μ ≤ 1 := by
    have hc : ∫ _z : ℝ, (1 : ℝ) ∂μ = 1 := by simp
    rw [← hc]
    exact integral_mono hs (integrable_const _) fun z => by
      nlinarith [hardSigmoid_bounds z]
  rw [integral_add hs hsn, hneg] at hlower
  constructor <;> linarith

theorem act_hardsigmoid_forward_scaling_holds : act_hardsigmoid_forward_scaling := by
  intro N hN
  simp

/-! ### ReLU -/

theorem act_relu_forward_scaling_holds : act_relu_forward_scaling := by
  intro N ξ hN
  simp only [rpow_sq_eq hN]
  congr 2; ring

/-! ### Backward maps of the activations -/

theorem act_backward_adjoint_identity_holds : act_backward_adjoint_identity := by
  intro n dy x v
  refine ⟨?_, ?_, ?_, Gelu.backward_adjoint n dy x v, ?_, ?_⟩
  · have := hasDerivAt_pairing dy x v Real.tanh (fun y => 1 - Real.tanh y ^ 2) hasDerivAt_tanh'
    simp only [tanhAct_real, tanhVjp_real]
    refine this.congr_deriv (Finset.sum_congr rfl fun i _ => by ring)
  · have := hasDerivAt_pairing dy x v Real.sigmoid (fun y => Real.sigmoid y * (1 - Real.sigmoid y))
      Real.hasDerivAt_sigmoid
    simp only [sigmoid_real, sigmoidVjp_real]
    refine this.congr_deriv (Finset.sum_congr rfl fun i _ => by ring)
  · have := hasDerivAt_pairing dy x v (fun y => y * Real.sigmoid y)
      (fun y => 1 * Real.sigmoid y + y * (Real.sigmoid y * (1 - Real.sigmoid y)))
      fun y => (hasDerivAt_id' y).mul (Real.hasDerivAt_sigmoid y)
    simp only [silu_real, siluVjp_real]
    refine this.congr_deriv (Finset.sum_congr rfl fun i _ => by ring)
  · intro hx
    simp only [relu_real]
    exact HasDerivAt.fun_sum (u := Finset.univ) fun i _ => hasDerivAt_relu_term (dy i) (x i) (v i) (hx i)
  · intro hx
    refine HasDerivAt.fun_sum (u := Finset.univ) fun i _ => ?_
    have hin : HasDerivAt (fun t : ℝ => x i + t * v i) (v i) 0 := by
      simpa using ((hasDerivAt_id (0 : ℝ)).mul_const (v i)).const_add (x i)
    have habs : HasDerivAt (fun y : ℝ => |y|) (Real.sign (x i)) (x i + 0 * v i) := by
      rw [zero_mul, add_zero]
      rcases lt_or_gt_of_ne (hx i) with h | h
      · simpa [Real.sign_of_neg h, sign_neg h] using hasDerivAt_abs (hx i)
      · simpa [Real.sign_of_pos h, sign_pos h] using hasDerivAt_abs (hx i)
    simpa [absVjp_real, mul_assoc] using (habs.comp (0 : ℝ) hin).const_mul (dy i)

theorem act_backward_scaling_holds : act_backward_scaling := by
  intro N γ hN
  simp only [rpow_sq_eq hN]
  congr 2; ring

/-! ### Lipschitz bounds of the activations (the forward change) -/

theorem act_lipschitz_scaling_holds : act_lipschitz_scaling := by
  intro N δ hN
  simp only [rpow_sq_eq hN]
  congr 2; ring

/-- hardswish x = x hardsigmoid(x) is 3/2-Lipschitz (its slope lies in [-1/2, 3/2]). -/
private lemma hardswish_lipschitz (a b : ℝ) :
    |a * Ops.hardSigmoid a - b * Ops.hardSigmoid b| ≤ 3 / 2 * |a - b| := by
  have key : ∀ a b : ℝ, a ≤ b →
      b * Ops.hardSigmoid b - a * Ops.hardSigmoid a ≤ 3 / 2 * (b - a) ∧
      -(1 / 2) * (b - a) ≤ b * Ops.hardSigmoid b - a * Ops.hardSigmoid a := by
    intro a b hab
    have hv : ∀ x : ℝ, Ops.hardSigmoid x = if x ≤ -3 then 0 else if 3 ≤ x then 1 else x / 6 + 1 / 2 := fun x => by
      simp only [hardSigmoid_real]
      split_ifs with h1 h2
      · rw [max_eq_right (by linarith)]; exact min_eq_left (by norm_num)
      · rw [max_eq_left (by linarith)]; exact min_eq_right (by linarith)
      · rw [max_eq_left (by linarith)]; exact min_eq_left (by linarith)
    have hs : ∀ x : ℝ, x * Ops.hardSigmoid x =
        if x ≤ -3 then 0 else if 3 ≤ x then x else x ^ 2 / 6 + x / 2 := fun x => by
      rw [hv]
      split_ifs <;> ring
    rw [hs a, hs b]
    split_ifs <;> constructor <;> nlinarith [sq_nonneg (a + 3), sq_nonneg (b - 3), sq_nonneg (a - b)]
  rcases le_total a b with h | h
  · obtain ⟨h1, h2⟩ := key a b h
    have e : |a - b| = b - a := by rw [abs_sub_comm]; exact abs_of_nonneg (by linarith)
    rw [e, abs_le]
    constructor <;> linarith
  · obtain ⟨h1, h2⟩ := key b a h
    rw [abs_of_nonneg (by linarith : 0 ≤ a - b), abs_le]
    constructor <;> linarith

/-- The decay gate exp(-5 sigmoid) is 5/4-Lipschitz (|f'| = 5 sigmoid' exp(-5 sigmoid) <= 5/4). -/
private lemma decay_lipschitz (a b : ℝ) :
    |Real.exp (-5 * Ops.sigmoid a) - Real.exp (-5 * Ops.sigmoid b)| ≤ 5 / 4 * |a - b| := by
  simp only [sigmoid_real]
  refine abs_sub_le_of_deriv (f := fun y => Real.exp (-5 * Real.sigmoid y))
    (f' := fun y => Real.exp (-5 * Real.sigmoid y) * (-5 * (Real.sigmoid y * (1 - Real.sigmoid y)))) (fun y => ?_)
    (fun y => ?_) a b
  · exact (((Real.hasDerivAt_sigmoid y).const_mul (-5)).exp).congr_deriv (by ring)
  · have h0 := Real.sigmoid_pos y
    have h1 := Real.sigmoid_lt_one y
    have he0 := Real.exp_pos (-5 * Real.sigmoid y)
    have he1 : Real.exp (-5 * Real.sigmoid y) ≤ 1 := Real.exp_le_one_iff.2 (by linarith)
    have hq : Real.sigmoid y * (1 - Real.sigmoid y) ≤ 1 / 4 := by nlinarith [sq_nonneg (Real.sigmoid y - 1 / 2)]
    have hq0 : 0 ≤ Real.sigmoid y * (1 - Real.sigmoid y) := by nlinarith
    rw [abs_mul, abs_of_pos he0, abs_mul, abs_of_nonneg hq0, show |(-5 : ℝ)| = 5 by norm_num]
    nlinarith [mul_le_mul he1 hq hq0 zero_le_one]

/-- |u| (1 - tanh² u) <= 1/2 (1 - tanh² = 1 / cosh² and cosh² = 1 + sinh² >= 1 + u² >= 2 |u|). -/
private lemma abs_mul_one_sub_tanh_sq_le (u : ℝ) : |u| * (1 - Real.tanh u ^ 2) ≤ 1 / 2 := by
  have hc := Real.cosh_pos u
  have hsq : 1 - Real.tanh u ^ 2 = 1 / Real.cosh u ^ 2 := by
    rw [Real.tanh_eq_sinh_div_cosh]
    field_simp
    nlinarith [Real.cosh_sq u]
  have hs : |u| ≤ |Real.sinh u| := by
    rcases le_total 0 u with h | h
    · rw [abs_of_nonneg h, abs_of_nonneg (Real.sinh_nonneg_iff.2 h)]
      exact Real.self_le_sinh_iff.2 h
    · have := Real.self_le_sinh_iff.2 (neg_nonneg.2 h)
      rw [abs_of_nonpos h, abs_of_nonpos (Real.sinh_nonpos_iff.2 h)]
      simpa [Real.sinh_neg] using this
  have hcs : Real.cosh u ^ 2 = Real.sinh u ^ 2 + 1 := Real.cosh_sq u
  rw [hsq, mul_one_div, div_le_iff₀ (by positivity)]
  nlinarith [sq_abs u, sq_abs (Real.sinh u), abs_nonneg u, sq_nonneg (|u| - 1), mul_self_le_mul_self (abs_nonneg u) hs]

/-- The tanh GELU's derivative (1 + tanh u) / 2 + (y/2)(1 - tanh² u) c (1 + 3 k y²), u = c (y + k y³), c, k > 0, is at
    most 7/4: |y| c (1 + 3 k y²) <= 3 |u| and |u| (1 - tanh² u) <= 1/2. -/
private lemma geluTanh_deriv_abs_le {c k : ℝ} (hc0 : 0 < c) (hk0 : 0 < k) (y : ℝ) :
    |(1 + Real.tanh (c * (y + k * (y * y * y)))) / 2 +
      y / 2 * ((1 - Real.tanh (c * (y + k * (y * y * y))) ^ 2) * (c * (1 + k * (3 * y ^ 2))))| ≤ 7 / 4 := by
  set u := c * (y + k * (y * y * y)) with hu
  have hT := abs_mul_one_sub_tanh_sq_le u
  have hT1 := Real.tanh_sq_lt_one u
  have hT0 := sq_nonneg (Real.tanh u)
  have htb : |1 + Real.tanh u| ≤ 2 := by
    rw [abs_le]; constructor <;> nlinarith [abs_le.1 (Real.abs_tanh_lt_one u).le]
  have hy : |y| * (c * (1 + k * (3 * y ^ 2))) ≤ 3 * |u| := by
    have : |u| = |y| * (c * (1 + k * y ^ 2)) := by
      have e : u = y * (c * (1 + k * y ^ 2)) := by rw [hu]; ring
      rw [e, abs_mul, abs_of_pos (by positivity : 0 < c * (1 + k * y ^ 2))]
    rw [this]
    nlinarith [mul_nonneg (abs_nonneg y) hc0.le]
  have h2 : |y / 2 * ((1 - Real.tanh u ^ 2) * (c * (1 + k * (3 * y ^ 2))))| ≤ 3 / 4 := by
    rw [abs_mul, abs_mul, abs_of_nonneg (by linarith : 0 ≤ 1 - Real.tanh u ^ 2), abs_div,
      abs_of_pos (by norm_num : (0 : ℝ) < 2), abs_of_pos (by positivity : 0 < c * (1 + k * (3 * y ^ 2)))]
    have := mul_le_mul_of_nonneg_left hy (by linarith : 0 ≤ 1 - Real.tanh u ^ 2)
    calc |y| / 2 * ((1 - Real.tanh u ^ 2) * (c * (1 + k * (3 * y ^ 2))))
        = 1 / 2 * ((1 - Real.tanh u ^ 2) * (|y| * (c * (1 + k * (3 * y ^ 2))))) := by ring
      _ ≤ 1 / 2 * ((1 - Real.tanh u ^ 2) * (3 * |u|)) := mul_le_mul_of_nonneg_left this (by norm_num)
      _ = 3 / 2 * (|u| * (1 - Real.tanh u ^ 2)) := by ring
      _ ≤ 3 / 4 := by linarith
  calc _ ≤ |(1 + Real.tanh u) / 2| + _ := abs_add_le _ _
    _ ≤ 1 + 3 / 4 := by
      gcongr
      rw [abs_div, abs_of_pos (by norm_num : (0 : ℝ) < 2)]
      linarith
    _ = 7 / 4 := by norm_num

/-- tanh-approximated GELU is 7/4-Lipschitz (`geluTanh_deriv_abs_le`). -/
private lemma geluTanh_lipschitz (a b : ℝ) : |Ops.geluTanh a - Ops.geluTanh b| ≤ 7 / 4 * |a - b| := by
  simp only [geluTanh_real]
  set c : ℝ := 7978845608028654 / 10000000000000000 with hc
  set k : ℝ := 44715 / 1000000 with hk
  have hc0 : 0 < c := by rw [hc]; norm_num
  have hk0 : 0 < k := by rw [hk]; norm_num
  refine abs_sub_le_of_deriv (f := fun y => y / 2 * (1 + Real.tanh (c * (y + k * (y * y * y)))))
    (f' := fun y => (1 + Real.tanh (c * (y + k * (y * y * y)))) / 2 +
      y / 2 * ((1 - Real.tanh (c * (y + k * (y * y * y))) ^ 2) * (c * (1 + k * (3 * y ^ 2))))) (fun y => ?_)
    (geluTanh_deriv_abs_le hc0 hk0) a b
  · have hin : HasDerivAt (fun y : ℝ => c * (y + k * (y * y * y))) (c * (1 + k * (3 * y ^ 2))) y := by
      have h3 : HasDerivAt (fun y : ℝ => y * y * y) (3 * y ^ 2) y := by
        convert hasDerivAt_pow 3 y using 1
        funext z; ring
      exact ((hasDerivAt_id' y).add (h3.const_mul k)).const_mul c |>.congr_deriv (by ring)
    have ht := (hasDerivAt_tanh' (c * (y + k * (y * y * y)))).comp y hin
    have := ((hasDerivAt_id' y).div_const 2).mul (ht.const_add 1)
    refine this.congr_deriv ?_
    simp only [Function.comp_def]
    ring
/-- A Lipschitz constant c of an entrywise map gives ms(f(x + d) - f(x)) <= c^2 ms d. -/
private lemma meanSquare_change_le {f : ℝ → ℝ} {c : ℝ} (h : ∀ a b, |f a - f b| ≤ c * |a - b|) (n : ℕ)
    (x d : Fin n → ℝ) : Ops.meanSquare n (fun i => f (x i + d i) - f (x i)) ≤ c ^ 2 * Ops.meanSquare n d :=
  meanSquare_le_mul _ d (c ^ 2) fun i => by
    have := h (x i + d i) (x i)
    rw [add_sub_cancel_left] at this
    exact abs_sub_sq_le this

/-- Leaky ReLU at a slope s in [0, 1] is 1-Lipschitz (its slope is 1 or s). -/
private lemma leakyRelu_lipschitz {s : ℝ} (h0 : 0 ≤ s) (h1 : s ≤ 1) (a b : ℝ) :
    |Ops.leakyRelu s a - Ops.leakyRelu s b| ≤ 1 * |a - b| := by
  have key : ∀ a b : ℝ, b ≤ a → 0 ≤ Ops.leakyRelu s a - Ops.leakyRelu s b ∧
      Ops.leakyRelu s a - Ops.leakyRelu s b ≤ a - b := fun a b hab => by
    simp only [leakyRelu_real]
    split_ifs with ha hb hb <;> constructor <;> nlinarith
  rw [one_mul]
  rcases le_total b a with h | h
  · obtain ⟨l, u⟩ := key a b h
    rw [abs_of_nonneg l, abs_of_nonneg (by linarith)]
    exact u
  · obtain ⟨l, u⟩ := key b a h
    rw [abs_sub_comm, abs_of_nonneg l, abs_sub_comm, abs_of_nonneg (by linarith)]
    exact u

theorem act_lipschitz_identity_holds : act_lipschitz_identity := by
  intro n x d
  have hid : ∀ a b : ℝ, |id a - id b| ≤ 1 * |a - b| := fun a b => by simp
  have hrelu : ∀ a b : ℝ, |Ops.relu a - Ops.relu b| ≤ 1 * |a - b| := fun a b => by
    simpa using abs_max_sub_max_le_abs a b 0
  have hrelu6 : ∀ a b : ℝ, |Ops.relu6 a - Ops.relu6 b| ≤ 1 * |a - b| := fun a b => by
    simp only [relu6_real, one_mul]
    refine (abs_min_sub_min_le_max _ _ _ _).trans ?_
    simpa using abs_max_sub_max_le_abs a b 0
  have hhs : ∀ a b : ℝ, |Ops.hardSigmoid a - Ops.hardSigmoid b| ≤ 1 / 6 * |a - b| := fun a b => by
    simp only [hardSigmoid_real]
    refine (abs_min_sub_min_le_max _ _ _ _).trans ?_
    have h := abs_max_sub_max_le_abs (a / 6 + 1 / 2) (b / 6 + 1 / 2) 0
    have e : |a / 6 + 1 / 2 - (b / 6 + 1 / 2)| = 1 / 6 * |a - b| := by
      rw [← abs_of_pos (by norm_num : (0 : ℝ) < 1 / 6), ← abs_mul]
      congr 1; ring
    simp only [sub_self, abs_zero]
    exact max_le (by rwa [e] at h) (by positivity)
  have hsin : ∀ a b : ℝ, |Scalar.sin a - Scalar.sin b| ≤ 1 * |a - b| := fun a b => by
    simpa using Real.abs_sin_sub_sin_le a b
  have htanh : ∀ a b : ℝ, |Ops.tanhAct a - Ops.tanhAct b| ≤ 1 * |a - b| := fun a b =>
    abs_sub_le_of_deriv hasDerivAt_tanh' (f' := fun y => 1 - Real.tanh y ^ 2)
      (fun y => by
        rw [abs_le]
        have := Real.tanh_sq_lt_one y
        constructor <;> nlinarith [sq_nonneg (Real.tanh y)]) a b
  have hsig : ∀ a b : ℝ, |Ops.sigmoid a - Ops.sigmoid b| ≤ 1 / 4 * |a - b| := fun a b => by
    simp only [sigmoid_real]
    exact abs_sub_le_of_deriv Real.hasDerivAt_sigmoid (f' := fun y => Real.sigmoid y * (1 - Real.sigmoid y))
      (fun y => by
        have h0 := Real.sigmoid_pos y
        have h1 := Real.sigmoid_lt_one y
        rw [abs_of_nonneg (by nlinarith)]
        nlinarith [sq_nonneg (Real.sigmoid y - 1 / 2)]) a b
  have hdecay : ∀ a b : ℝ, |min (Real.exp (-5 * Ops.sigmoid a)) (1 - (1 : ℝ) / 16777216)
      - min (Real.exp (-5 * Ops.sigmoid b)) (1 - (1 : ℝ) / 16777216)| ≤ 5 / 4 * |a - b| := fun a b => by
    refine (abs_min_sub_min_le_max _ _ _ _).trans ?_
    simp only [sub_self, abs_zero]
    exact max_le (decay_lipschitz a b) (by positivity)
  exact ⟨meanSquare_change_le (f := Ops.relu) hrelu n x d, meanSquare_change_le (f := Ops.tanhAct) htanh n x d,
    meanSquare_change_le (f := Ops.sigmoid) hsig n x d, meanSquare_change_le (f := Ops.silu) silu_lipschitz n x d,
    by simpa using Gelu.lipschitz n x d,
    meanSquare_change_le (f := id) hid n x d, meanSquare_change_le (f := Ops.relu6) hrelu6 n x d,
    meanSquare_change_le (f := Ops.hardSigmoid) hhs n x d,
    meanSquare_change_le (f := Ops.hardSwish) (fun a b => by simpa only [hardSwish_real] using hardswish_lipschitz a b)
      n x d,
    meanSquare_change_le (f := Ops.geluTanh) geluTanh_lipschitz n x d,
    meanSquare_change_le (f := Ops.Scalar.sin) hsin n x d,
    meanSquare_change_le
      (f := fun a => min (Real.exp (-5 * Ops.sigmoid a)) (1 - (1 : ℝ) / 16777216)) hdecay n x d,
    meanSquare_change_le (f := fun a => |a|) (fun a b => by simpa using abs_abs_sub_abs_le_abs_sub a b) n x d,
    fun s h0 h1 => meanSquare_change_le (f := Ops.leakyRelu s) (leakyRelu_lipschitz h0 h1) n x d⟩

/-! ### Backward maps: one pointwise derivative bound each -/

/-- A pointwise bound vjp(dy, x)^2 <= c^2 dy^2 gives ms(vjp(dy, x)) <= c^2 ms(dy). -/
private lemma vjp_meanSquare_le {f : ℝ → ℝ → ℝ} {c : ℝ} (h : ∀ dy x, f dy x ^ 2 ≤ c ^ 2 * dy ^ 2) (n : ℕ)
    (dy x : Fin n → ℝ) : Ops.meanSquare n (fun i => f (dy i) (x i)) ≤ c ^ 2 * Ops.meanSquare n dy :=
  meanSquare_le_mul _ dy (c ^ 2) fun i => h (dy i) (x i)

/-- (dy a)^2 <= c^2 dy^2 from |a| <= c. -/
private lemma mul_sq_le {dy a c : ℝ} (h : |a| ≤ c) : (dy * a) ^ 2 ≤ c ^ 2 * dy ^ 2 := by
  rw [mul_pow, mul_comm]
  rw [← sq_abs a]
  exact mul_le_mul_of_nonneg_right (pow_le_pow_left₀ (abs_nonneg a) h 2) (sq_nonneg dy)

theorem act_backward_identity_holds : act_backward_identity := by
  intro n dy x
  refine ⟨vjp_meanSquare_le (fun dy x => by simp [identityVjp_real]) n dy x,
    vjp_meanSquare_le (fun dy x => by simp only [reluVjp_real]; split_ifs <;> nlinarith [sq_nonneg dy]) n dy x,
    vjp_meanSquare_le (fun dy x => by simp only [relu6Vjp_real]; split_ifs <;> nlinarith [sq_nonneg dy]) n dy x,
    vjp_meanSquare_le (fun dy x => by
      simp only [hardSigmoidVjp_real]
      split_ifs
      · exact mul_sq_le (by norm_num)
      · nlinarith [sq_nonneg dy]) n dy x,
    vjp_meanSquare_le (fun dy x => by
      simp only [hardSwishVjp_real]
      split_ifs with h1 h2
      · exact mul_sq_le (abs_le.mpr ⟨by linarith, by linarith⟩)
      · nlinarith [sq_nonneg dy]
      · nlinarith [sq_nonneg dy]) n dy x,
    vjp_meanSquare_le (fun dy x => by
      simp only [tanhVjp_real]
      exact mul_sq_le (abs_le.mpr ⟨by nlinarith [Real.tanh_sq_lt_one x], by nlinarith [sq_nonneg (Real.tanh x)]⟩))
      n dy x,
    Gelu.backward n dy x,
    vjp_meanSquare_le (fun dy x => by
      rw [geluTanhVjp_real]
      refine mul_sq_le ((congrArg abs ?_).trans_le (geluTanh_deriv_abs_le (c := 7978845608028654 / 10000000000000000)
        (k := 44715 / 1000000) (by norm_num) (by norm_num) x))
      ring) n dy x,
    vjp_meanSquare_le (fun dy x => by
      rw [siluVjp_real, mul_assoc]
      exact mul_sq_le (silu_deriv_abs_le x)) n dy x,
    vjp_meanSquare_le (fun dy x => by
      rw [sigmoidVjp_real, mul_assoc]
      have h0 := Real.sigmoid_pos x
      have h1 := Real.sigmoid_lt_one x
      exact mul_sq_le (abs_le.mpr ⟨by nlinarith, by nlinarith [sq_nonneg (Real.sigmoid x - 1 / 2)]⟩)) n dy x,
    vjp_meanSquare_le (fun dy x => by
      rw [absVjp_real]
      exact mul_sq_le (by rcases Real.sign_apply_eq x with h | h | h <;> simp [h])) n dy x,
    vjp_meanSquare_le (fun dy x => by
      rw [sinVjp_real]
      exact mul_sq_le (Real.abs_cos_le_one x)) n dy x,
    vjp_meanSquare_le (fun dy x => by
      rw [boundedDecayVjp_real]
      set g := if Real.exp (-5 * Real.sigmoid x) < 1 - 1 / 16777216 then dy
        else if 1 - 1 / 16777216 < Real.exp (-5 * Real.sigmoid x) then 0 else dy / 2
      have hg : g ^ 2 ≤ 1 ^ 2 * dy ^ 2 := by
        simp only [g]
        split_ifs <;> nlinarith [sq_nonneg dy]
      have h0 := Real.sigmoid_pos x
      have h1 := Real.sigmoid_lt_one x
      have he0 := Real.exp_pos (-5 * Real.sigmoid x)
      have he1 : Real.exp (-5 * Real.sigmoid x) ≤ 1 := Real.exp_le_one_iff.2 (by linarith)
      have hq : |Real.exp (-5 * Real.sigmoid x) * -5 * (1 - Real.sigmoid x) * Real.sigmoid x| ≤ 5 / 4 := by
        rw [show Real.exp (-5 * Real.sigmoid x) * -5 * (1 - Real.sigmoid x) * Real.sigmoid x =
          -(5 * (Real.exp (-5 * Real.sigmoid x) * ((1 - Real.sigmoid x) * Real.sigmoid x))) by ring, abs_neg,
          abs_of_nonneg (by positivity)]
        have hs : (1 - Real.sigmoid x) * Real.sigmoid x ≤ 1 / 4 := by nlinarith [sq_nonneg (Real.sigmoid x - 1 / 2)]
        have hs0 : 0 ≤ (1 - Real.sigmoid x) * Real.sigmoid x := by nlinarith
        nlinarith [mul_le_mul he1 hs hs0 zero_le_one]
      calc (g * Real.exp (-5 * Real.sigmoid x) * -5 * (1 - Real.sigmoid x) * Real.sigmoid x) ^ 2
          = g ^ 2 * (Real.exp (-5 * Real.sigmoid x) * -5 * (1 - Real.sigmoid x) * Real.sigmoid x) ^ 2 := by ring
        _ ≤ (1 ^ 2 * dy ^ 2) * (5 / 4) ^ 2 :=
          mul_le_mul hg (by
            rw [← sq_abs]
            exact pow_le_pow_left₀ (abs_nonneg _) hq 2) (sq_nonneg _) (by positivity)
        _ = (5 / 4) ^ 2 * dy ^ 2 := by ring) n dy x,
    fun s h0 h1 => vjp_meanSquare_le (fun dy x => by
      simp only [leakyReluVjp_real]
      split_ifs
      · nlinarith [sq_nonneg dy]
      · exact mul_sq_le (abs_le.mpr ⟨by linarith, by linarith⟩)) n dy x⟩

/-! ### exp on a bounded range -/

/-- `e^t − 1 ≤ t e^t` (`1 − t ≤ e^(−t)`). -/
private lemma exp_sub_one_le_mul_exp (t : ℝ) : Real.exp t - 1 ≤ t * Real.exp t := by
  have h := Real.add_one_le_exp (-t)
  have e : Real.exp (-t) * Real.exp t = 1 := by rw [← Real.exp_add, neg_add_cancel, Real.exp_zero]
  nlinarith [Real.exp_pos t]

/-- exp grows at least like `e^(−R)` on `[−R, R]`: `exp' ≥ e^(−R)` there. -/
lemma exp_neg_mul_abs_sub_le {R a b : ℝ} (ha : |a| ≤ R) (hb : |b| ≤ R) :
    Real.exp (-R) * |a - b| ≤ |Real.exp a - Real.exp b| := by
  wlog hab : b ≤ a generalizing a b
  · rw [abs_sub_comm a b, abs_sub_comm (Real.exp a) (Real.exp b)]
    exact this hb ha (le_of_not_ge hab)
  have hd := Real.add_one_le_exp (a - b)
  have e : Real.exp a - Real.exp b = Real.exp b * (Real.exp (a - b) - 1) := by
    rw [mul_sub, ← Real.exp_add, add_sub_cancel, mul_one]
  have hlo : Real.exp (-R) ≤ Real.exp b := Real.exp_le_exp.mpr (neg_le_of_abs_le hb)
  rw [abs_of_nonneg (sub_nonneg.mpr (Real.exp_le_exp.mpr hab)), abs_of_nonneg (sub_nonneg.mpr hab), e]
  calc Real.exp (-R) * (a - b) ≤ Real.exp b * (a - b) := mul_le_mul_of_nonneg_right hlo (sub_nonneg.mpr hab)
    _ ≤ Real.exp b * (Real.exp (a - b) - 1) := mul_le_mul_of_nonneg_left (by linarith) (Real.exp_pos b).le

/-- exp is `e^R`-Lipschitz on `[−R, R]`. -/
lemma abs_exp_sub_exp_le {R a b : ℝ} (ha : |a| ≤ R) (hb : |b| ≤ R) :
    |Real.exp a - Real.exp b| ≤ Real.exp R * |a - b| := by
  wlog hab : b ≤ a generalizing a b
  · rw [abs_sub_comm, abs_sub_comm a]
    exact this hb ha (le_of_not_ge hab)
  have hd := exp_sub_one_le_mul_exp (a - b)
  have e : Real.exp a - Real.exp b = Real.exp b * (Real.exp (a - b) - 1) := by
    rw [mul_sub, ← Real.exp_add, add_sub_cancel, mul_one]
  have hea : Real.exp b * Real.exp (a - b) = Real.exp a := by rw [← Real.exp_add, add_sub_cancel]
  have hle : Real.exp a ≤ Real.exp R := Real.exp_le_exp.mpr (le_of_abs_le ha)
  rw [abs_of_nonneg (sub_nonneg.mpr (Real.exp_le_exp.mpr hab)), abs_of_nonneg (sub_nonneg.mpr hab), e]
  calc Real.exp b * (Real.exp (a - b) - 1) ≤ Real.exp b * ((a - b) * Real.exp (a - b)) :=
        mul_le_mul_of_nonneg_left hd (Real.exp_pos b).le
    _ = (a - b) * Real.exp a := by rw [← hea]; ring
    _ ≤ Real.exp R * (a - b) := by rw [mul_comm]; exact mul_le_mul_of_nonneg_right hle (sub_nonneg.mpr hab)

theorem act_exp_forward_scaling_holds : act_exp_forward_scaling := by
  intro N hN
  simp

theorem act_exp_forward_identity_holds : act_exp_forward_identity := by
  refine ⟨Real.exp_zero, Real.exp_pos, fun n R x hn hx => ⟨le_meanSquare _ _ hn fun i => ?_, ?_⟩⟩
  · exact pow_le_pow_left₀ (Real.exp_pos _).le (Real.exp_le_exp.mpr (neg_le_of_abs_le (hx i))) 2
  · rw [meanSquare_eq, div_le_iff₀ (Nat.cast_pos.mpr hn)]
    calc ∑ i, Real.exp (x i) ^ 2 ≤ ∑ _i : Fin n, Real.exp R ^ 2 := Finset.sum_le_sum fun i _ =>
          pow_le_pow_left₀ (Real.exp_pos _).le (Real.exp_le_exp.mpr (le_of_abs_le (hx i))) 2
      _ = Real.exp R ^ 2 * n := by simp [mul_comm]

theorem act_exp_lipschitz_scaling_holds : act_exp_lipschitz_scaling := by
  intro N δ hN
  simp

theorem act_exp_lipschitz_identity_holds : act_exp_lipschitz_identity := by
  intro n R x d hx
  refine ⟨mul_meanSquare_le _ d _ fun i => ?_, meanSquare_le_mul _ d (Real.exp R ^ 2) fun i => abs_sub_sq_le ?_⟩
  · have h := pow_le_pow_left₀ (mul_nonneg (Real.exp_pos _).le (abs_nonneg _))
      (exp_neg_mul_abs_sub_le (hx i).2 (hx i).1) 2
    rwa [mul_pow, sq_abs, sq_abs, add_sub_cancel_left] at h
  · simpa using abs_exp_sub_exp_le (hx i).2 (hx i).1

theorem act_exp_backward_scaling_holds : act_exp_backward_scaling := by
  intro N γ hN
  simp

theorem act_exp_backward_identity_holds : act_exp_backward_identity := by
  refine ⟨Real.hasDerivAt_exp, expVjp_real, fun n R dy x hx => ?_⟩
  simp only [expVjp_real]
  refine ⟨(meanSquare_mul_bounds (Real.exp (-R) ^ 2) 0 dy fun i => Real.exp (x i)).1 fun i => ?_,
    (meanSquare_mul_bounds 0 (Real.exp R ^ 2) dy fun i => Real.exp (x i)).2 fun i => ?_⟩
  · exact pow_le_pow_left₀ (Real.exp_pos _).le (Real.exp_le_exp.mpr (neg_le_of_abs_le (hx i))) 2
  · exact pow_le_pow_left₀ (Real.exp_pos _).le (Real.exp_le_exp.mpr (le_of_abs_le (hx i))) 2

/-! ### sqrt on an input floored at m > 0 -/

theorem act_sqrt_forward_identity_holds : act_sqrt_forward_identity := by
  refine ⟨fun z hz => by rw [sqrtAct_real, Real.sq_sqrt hz], fun n m x hn hm hx => ⟨?_, ?_⟩⟩
  · exact le_meanSquare _ m hn fun i => by rw [sqrtAct_real, Real.sq_sqrt (hm.le.trans (hx i))]; exact hx i
  · have hsq : ∀ i, Ops.sqrtAct (x i) ^ 2 = x i := fun i => by rw [sqrtAct_real, Real.sq_sqrt (hm.le.trans (hx i))]
    have hn' : (0 : ℝ) < n := Nat.cast_pos.mpr hn
    rw [meanSquare_eq, meanSquare_eq]
    simp only [hsq]
    rw [div_pow, div_le_div_iff₀ (by positivity) hn', pow_two (n : ℝ), ← mul_assoc]
    have := sq_sum_le_card_mul_sum_sq (s := Finset.univ) (f := x)
    simp only [Finset.card_univ, Fintype.card_fin] at this
    nlinarith

theorem act_sqrt_forward_scaling_holds : act_sqrt_forward_scaling := by
  intro N hN
  simp

/-- `(√a − √b)² ≤ (a − b)² / (4m)` for `a, b ≥ m > 0`: `√a + √b ≥ 2√m`. -/
private lemma sqrt_sub_sq_le {m a b : ℝ} (hm : 0 < m) (ha : m ≤ a) (hb : m ≤ b) :
    (Real.sqrt a - Real.sqrt b) ^ 2 ≤ 1 / (4 * m) * (a - b) ^ 2 := by
  have hsm := Real.sqrt_pos.mpr hm
  have hsa := Real.sqrt_le_sqrt ha
  have hsb := Real.sqrt_le_sqrt hb
  have hprod : (Real.sqrt a - Real.sqrt b) * (Real.sqrt a + Real.sqrt b) = a - b := by
    linear_combination Real.sq_sqrt (hm.le.trans ha) - Real.sq_sqrt (hm.le.trans hb)
  have hs : 4 * m ≤ (Real.sqrt a + Real.sqrt b) ^ 2 := by nlinarith [Real.sq_sqrt hm.le]
  rw [← hprod, mul_pow, one_div_mul_eq_div, le_div_iff₀ (by positivity)]
  exact mul_le_mul_of_nonneg_left hs (sq_nonneg _)

theorem act_sqrt_lipschitz_identity_holds : act_sqrt_lipschitz_identity := by
  intro n m x d hm hx
  refine meanSquare_le_mul _ d _ fun i => ?_
  simp only [sqrtAct_real]
  have := sqrt_sub_sq_le hm (hx i).2 (hx i).1
  rwa [add_sub_cancel_left] at this

theorem act_sqrt_lipschitz_scaling_holds : act_sqrt_lipschitz_scaling := by
  intro N δ hN
  simp only [rpow_sq_eq hN]
  congr 2; ring

theorem act_sqrt_backward_identity_holds : act_sqrt_backward_identity := by
  refine ⟨fun z hz => by simpa [sqrtVjp_real] using Real.hasDerivAt_sqrt hz.ne', fun n m dy x hm hx => ?_⟩
  refine meanSquare_le_mul _ dy _ fun i => ?_
  have hxi : 0 < x i := hm.trans_le (hx i)
  rw [sqrtVjp_real, div_pow, mul_pow, Real.sq_sqrt hxi.le, div_le_iff₀ (by positivity)]
  have : 1 / (4 * m) * dy i ^ 2 * (2 ^ 2 * x i) = dy i ^ 2 * (x i / m) := by field_simp; ring
  rw [this]
  exact le_mul_of_one_le_right (sq_nonneg _) ((one_le_div hm).mpr (hx i))

theorem act_sqrt_backward_scaling_holds : act_sqrt_backward_scaling := by
  intro N γ hN
  simp only [rpow_sq_eq hN]
  congr 2; ring

/-! ### mul -/

theorem mul_forward_scaling_holds : mul_forward_scaling := by
  intro N α β hN
  simp only [rpow_sq_eq hN, ← Real.rpow_add hN]
  congr 1; ring

theorem mul_forward_identity_holds : mul_forward_identity := by
  intro Ω _ _ X Y hX hY hind
  exact indep_sq_integral X Y hX hY hind

theorem mul_backward_scaling_holds : mul_backward_scaling := by
  intro N γ β hN
  simp only [rpow_sq_eq hN, ← Real.rpow_add hN]
  congr 1; ring

theorem mul_backward_identity_holds : mul_backward_identity := by
  intro Ω _ _ DY B hDY hB hind
  exact indep_sq_integral DY B hDY hB hind

theorem mul_backward_adjoint_identity_holds : mul_backward_adjoint_identity := by
  intro n dy a b v w
  constructor
  · refine (hasDerivAt_affine_sum _ (fun i => dy i * (a i * b i)) (fun i => dy i * b i * v i)
      fun i t => ?_).congr_deriv (Finset.sum_congr rfl fun i _ => by simp [mulElem])
    simp only [mulElem]; ring
  · refine (hasDerivAt_affine_sum _ (fun i => dy i * (a i * b i)) (fun i => dy i * a i * w i)
      fun i t => ?_).congr_deriv (Finset.sum_congr rfl fun i _ => by simp [mulElem])
    simp only [mulElem]; ring

theorem mul_delta_scaling_holds : mul_delta_scaling := by
  intro N α β δa δb hN
  simp only [rpow_sq_eq hN, ← Real.rpow_add hN]
  refine ⟨?_, ?_, ?_⟩ <;> (congr 1; ring)

theorem mul_delta_identity_holds : mul_delta_identity := by
  have hid : ∀ a b da db : ℝ, Ops.mulElem (a + da) (b + db) - Ops.mulElem a b
      = Ops.mulElem da b + Ops.mulElem a db + Ops.mulElem da db := fun a b da db => by
    simp only [mulElem]; ring
  refine ⟨hid, fun n a b da db => ?_⟩
  simp only [hid]
  exact meanSquare_add3_le _ _ _

/-! ### Sums -/

theorem add_bound_scaling_holds : add_bound_scaling := by
  intro N α β hN
  simp only [rpow_sq_eq hN]
  congr 3 <;> ring

theorem add_bound_identity_holds : add_bound_identity := by
  refine ⟨fun x y => ?_, fun x => by simp [biasAdd], fun n x y => ?_⟩
  · simp only [biasAdd]; nlinarith [sq_nonneg (x - y)]
  · simpa only [biasAdd] using meanSquare_add_le x y

theorem add_backward_scaling_holds : add_backward_scaling := by
  intro N γ hN
  simp only [rpow_sq_eq hN]
  congr 2; ring

theorem add_backward_identity_holds : add_backward_identity := by
  intro n dy x y v w
  constructor
  · refine (hasDerivAt_affine_sum _ (fun i => dy i * (x i + y i)) (fun i => dy i * v i)
      fun i t => ?_)
    simp only [biasAdd]; ring
  · refine (hasDerivAt_affine_sum _ (fun i => dy i * (x i + y i)) (fun i => dy i * w i)
      fun i t => ?_)
    simp only [biasAdd]; ring

theorem add_forward_scaling_holds : add_forward_scaling := by
  intro N α β hN
  simp only [rpow_sq_eq hN]
  congr 2 <;> ring

theorem add_forward_identity_holds : add_forward_identity := by
  intro Ω _ _ X Y c
  constructor
  · intro hX hY hXY
    have hint : Integrable (fun ω => X ω * Y ω) := hX.integrable_mul hY
    have hexp : ∀ ω, (Ops.biasAdd (X ω) (Y ω)) ^ 2 = (X ω ^ 2 + 2 * (X ω * Y ω)) + Y ω ^ 2 := fun ω => by
      simp only [biasAdd]; ring
    simp_rw [hexp]
    have h1 : Integrable (fun ω => X ω ^ 2 + 2 * (X ω * Y ω)) := hX.integrable_sq.add (hint.const_mul 2)
    rw [integral_add h1 hY.integrable_sq, integral_add hX.integrable_sq (hint.const_mul 2),
      integral_const_mul, hXY]
    simp
  · intro hX hmean
    have hexp : ∀ ω, (Ops.offsetBy (X ω) c) ^ 2 = (X ω ^ 2 + (2 * c) * X ω) + c ^ 2 := fun ω => by
      simp only [offsetBy]; ring
    simp_rw [hexp]
    have hXi : Integrable X := hX.integrable one_le_two
    have h1 : Integrable (fun ω => X ω ^ 2 + (2 * c) * X ω) := hX.integrable_sq.add (hXi.const_mul (2 * c))
    rw [integral_add h1 (integrable_const _), integral_add hX.integrable_sq (hXi.const_mul (2 * c)),
      integral_const_mul, hmean]
    simp

/-- The earlier, independence form of `add_forward_identity` (independent X, Y with E[X] = 0), a corollary of
    the orthogonal form. -/
theorem add_forward_identity_of_indep {Ω : Type*} [MeasureSpace Ω] [IsProbabilityMeasure (volume : Measure Ω)]
    (X Y : Ω → ℝ) (c : ℝ) :
    (MemLp X 2 → MemLp Y 2 → IndepFun X Y → ∫ ω, X ω = 0 →
      ∫ ω, (Ops.biasAdd (X ω) (Y ω)) ^ 2 = (∫ ω, (X ω) ^ 2) + ∫ ω, (Y ω) ^ 2) ∧
    (MemLp X 2 → ∫ ω, X ω = 0 → ∫ ω, (Ops.offsetBy (X ω) c) ^ 2 = (∫ ω, (X ω) ^ 2) + c ^ 2) :=
  ⟨fun hX hY hind hmean =>
    (add_forward_identity_holds X Y c).1 hX hY (Elementwise.orth_of_indepFun hX hY hind hmean),
    (add_forward_identity_holds X Y c).2⟩

/-! ### Gain, scale -/

theorem gain_forward_scaling_holds : gain_forward_scaling := by
  intro N σ ξ hN
  simp only [rpow_sq_eq hN, ← Real.rpow_add hN]
  congr 1; ring

theorem gain_backward_scaling_holds : gain_backward_scaling := by
  intro N γ σ hN
  simp only [rpow_sq_eq hN, ← Real.rpow_add hN]
  congr 1; ring

theorem gain_backward_identity_holds : gain_backward_identity := by
  intro n lo hi dy w x v
  have hms : meanSquare n (fun i => Ops.gainVjpX (dy i) (w i)) = (∑ i, dy i ^ 2 * w i ^ 2) / n := by
    simp only [gainVjpX]
    rw [meanSquare_mul_right]
    exact congrArg (· / (n : ℝ)) (Finset.sum_congr rfl fun i _ => mul_comm _ _)
  refine ⟨?_, hms, fun c => meanSquare_const_mul dy c,
    (meanSquare_mul_bounds lo hi dy w).1, (meanSquare_mul_bounds lo hi dy w).2⟩
  refine (hasDerivAt_affine_sum _ (fun i => dy i * (x i * w i)) (fun i => dy i * w i * v i)
      fun i t => ?_).congr_deriv (Finset.sum_congr rfl fun i _ => by simp [gainVjpX])
  simp only [gainMul]; ring

/-! ### Broadcast parameters and repeated features -/

theorem broadcast_backward_adjoint_identity_holds : broadcast_backward_adjoint_identity := by
  refine ⟨fun K n dy x b w u => ⟨?_, ?_⟩, fun n K dy x v => ?_⟩
  · have h := hasDerivAt_affine_sum2 (K := K) (n := n)
      (fun c j t => dy c j * Ops.biasAdd (x c j) (b j + t * u j))
      (fun c j => dy c j * (x c j + b j)) (fun c j => dy c j * u j) fun c j t => by
        simp only [biasAdd]; ring
    refine h.congr_deriv ?_
    simp only [biasVjpB_eq, Finset.sum_mul]
    exact Finset.sum_comm
  · have h := hasDerivAt_affine_sum2 (K := K) (n := n)
      (fun c j t => dy c j * Ops.gainMul (x c j) (w j + t * u j))
      (fun c j => dy c j * (x c j * w j)) (fun c j => dy c j * (x c j * u j)) fun c j t => by
        simp only [gainMul]; ring
    refine h.congr_deriv ?_
    simp only [gainVjpW_eq, Finset.sum_mul]
    rw [Finset.sum_comm]
    exact Finset.sum_congr rfl fun j _ => Finset.sum_congr rfl fun c _ => by ring
  · have h := hasDerivAt_affine_sum2 (K := n) (n := K)
      (fun j c t => dy j c * Ops.expandCopies K (fun j' => x j' + t * v j') j c)
      (fun j c => dy j c * x j) (fun j c => dy j c * v j) fun j c t => by
        simp only [expandCopies]; ring
    refine h.congr_deriv ?_
    simp only [expandVjp_eq, Finset.sum_mul]

/-! #### Second moments of sums of pairwise-uncorrelated terms (only second moments enter)

Local versions of `second_moment_weighted` / `mean_plus_noise_weighted` (Proofs/Common.lean) whose
hypothesis is pairwise orthogonality `E[W_i W_j] = 0` (i ≠ j) instead of `iIndepFun`; with mean zero this is
pairwise uncorrelatedness. `Elementwise.orth_of_iIndepFun` recovers the independent case. -/

theorem broadcast_backward_sum_scaling_holds : broadcast_backward_sum_scaling := by
  intro N k μ σ hN
  simp only [← Real.rpow_add hN, rpow_sq_eq hN]
  congr 2 <;> ring

theorem broadcast_backward_sum_identity_holds : broadcast_backward_sum_identity := by
  intro Ω _ _ K n m ξ j hL2 horth hmean
  have h := Elementwise.mean_plus_noise_weighted_orth K (fun _ => (1 : ℝ)) m ξ hL2 horth hmean
  simp only [one_mul, Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul, mul_one,
    one_pow] at h
  constructor
  · simpa only [biasVjpB_eq] using h
  · simpa only [expandVjp_eq] using h

/-- `broadcast_backward_sum_identity` for a common second moment s² (the round-2 statement). -/
theorem broadcast_backward_sum_identity_equal_moments {Ω : Type*} [MeasureSpace Ω]
    [IsProbabilityMeasure (volume : Measure Ω)]
    (K n : ℕ) (m s : ℝ) (ξ : Fin K → Ω → ℝ) (j : Fin n)
    (hL2 : ∀ c, MemLp (ξ c) 2) (horth : ∀ c c', c ≠ c' → ∫ ω, ξ c ω * ξ c' ω = 0)
    (hmean : ∀ c, ∫ ω, ξ c ω = 0) (hvar : ∀ c, ∫ ω, (ξ c ω) ^ 2 = s ^ 2) :
    ∫ ω, (Ops.biasVjpB (fun c _ => m + ξ c ω) j) ^ 2 = (K : ℝ) ^ 2 * m ^ 2 + (K : ℝ) * s ^ 2 ∧
    ∫ ω, (Ops.expandVjp (fun _ c => m + ξ c ω) j) ^ 2 = (K : ℝ) ^ 2 * m ^ 2 + (K : ℝ) * s ^ 2 := by
  have h := broadcast_backward_sum_identity_holds K n m ξ j hL2 horth hmean
  simp only [hvar, Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul] at h
  exact h

/-- The earlier, independence form of `broadcast_backward_sum_identity`, a corollary of the uncorrelated form. -/
theorem broadcast_backward_sum_identity_of_indep {Ω : Type*} [MeasureSpace Ω]
    [IsProbabilityMeasure (volume : Measure Ω)]
    (K n : ℕ) (m s : ℝ) (ξ : Fin K → Ω → ℝ) (j : Fin n)
    (hL2 : ∀ c, MemLp (ξ c) 2) (hind : iIndepFun ξ) (hmean : ∀ c, ∫ ω, ξ c ω = 0)
    (hvar : ∀ c, ∫ ω, (ξ c ω) ^ 2 = s ^ 2) :
    ∫ ω, (Ops.biasVjpB (fun c _ => m + ξ c ω) j) ^ 2 = (K : ℝ) ^ 2 * m ^ 2 + (K : ℝ) * s ^ 2 ∧
    ∫ ω, (Ops.expandVjp (fun _ c => m + ξ c ω) j) ^ 2 = (K : ℝ) ^ 2 * m ^ 2 + (K : ℝ) * s ^ 2 :=
  broadcast_backward_sum_identity_equal_moments K n m s ξ j hL2
    (Elementwise.orth_of_iIndepFun ξ hL2 hind hmean) hmean hvar

theorem gain_param_gradient_scaling_holds : gain_param_gradient_scaling := by
  intro N k ξ μ σ hN
  simp only [← Real.rpow_add hN, rpow_sq_eq hN]
  congr 2 <;> ring

theorem gain_param_gradient_identity_holds : gain_param_gradient_identity := by
  intro Ω _ _ K n m ξ x j hL2 horth hmean
  have h := Elementwise.mean_plus_noise_weighted_orth K (fun c => x c j) m ξ hL2 horth hmean
  simp only [gainVjpW_eq]
  rw [← h]
  congr 1
  ext ω
  congr 1
  exact Finset.sum_congr rfl fun c _ => mul_comm _ _

/-- `gain_param_gradient_identity` for a common second moment s² (the round-2 statement). -/
theorem gain_param_gradient_identity_equal_moments {Ω : Type*} [MeasureSpace Ω]
    [IsProbabilityMeasure (volume : Measure Ω)]
    (K n : ℕ) (m s : ℝ) (ξ : Fin K → Ω → ℝ) (x : Fin K → Fin n → ℝ) (j : Fin n)
    (hL2 : ∀ c, MemLp (ξ c) 2) (horth : ∀ c c', c ≠ c' → ∫ ω, ξ c ω * ξ c' ω = 0)
    (hmean : ∀ c, ∫ ω, ξ c ω = 0) (hvar : ∀ c, ∫ ω, (ξ c ω) ^ 2 = s ^ 2) :
    ∫ ω, (Ops.gainVjpW (fun c _ => m + ξ c ω) x j) ^ 2
      = (∑ c, x c j) ^ 2 * m ^ 2 + (∑ c, x c j ^ 2) * s ^ 2 := by
  rw [gain_param_gradient_identity_holds K n m ξ x j hL2 horth hmean, Finset.sum_mul]
  simp only [hvar]

/-- The earlier, independence form of `gain_param_gradient_identity`, a corollary of the uncorrelated form. -/
theorem gain_param_gradient_identity_of_indep {Ω : Type*} [MeasureSpace Ω]
    [IsProbabilityMeasure (volume : Measure Ω)]
    (K n : ℕ) (m s : ℝ) (ξ : Fin K → Ω → ℝ) (x : Fin K → Fin n → ℝ) (j : Fin n)
    (hL2 : ∀ c, MemLp (ξ c) 2) (hind : iIndepFun ξ) (hmean : ∀ c, ∫ ω, ξ c ω = 0)
    (hvar : ∀ c, ∫ ω, (ξ c ω) ^ 2 = s ^ 2) :
    ∫ ω, (Ops.gainVjpW (fun c _ => m + ξ c ω) x j) ^ 2
      = (∑ c, x c j) ^ 2 * m ^ 2 + (∑ c, x c j ^ 2) * s ^ 2 :=
  gain_param_gradient_identity_equal_moments K n m s ξ x j hL2
    (Elementwise.orth_of_iIndepFun ξ hL2 hind hmean) hmean hvar

/-! ### Residual -/

theorem residual_forward_scaling_holds : residual_forward_scaling := by
  intro N ς k κ β hN
  simp only [rpow_sq_eq hN, ← Real.rpow_add hN]
  congr 2 <;> ring

theorem residual_forward_identity_holds : residual_forward_identity := by
  intro Ω _ _ L a x0 b hL2 horth hmean
  have hsum := Elementwise.second_moment_weighted_orth L b (fun _ => a) hL2 horth
  have hXL2 : MemLp (fun ω => ∑ l, b l ω * a) 2 := memLp_finsetSum _ fun l _ => (hL2 l).mul_const a
  have hXint : Integrable (fun ω => ∑ l, b l ω * a) := hXL2.integrable one_le_two
  have hXmean : ∫ ω, ∑ l, b l ω * a = 0 := by
    rw [integral_finsetSum _ fun l _ => ((hL2 l).integrable one_le_two).mul_const _]
    simp [integral_mul_const, hmean]
  simp only [residualStack_eq]
  have hexp : ∀ ω, (x0 + ∑ l, b l ω * a) ^ 2
      = x0 ^ 2 + (2 * x0) * (∑ l, b l ω * a) + (∑ l, b l ω * a) ^ 2 := fun ω => by ring
  simp_rw [hexp]
  have h1 : Integrable (fun ω => x0 ^ 2 + (2 * x0) * (∑ l, b l ω * a)) :=
    (integrable_const _).add (hXint.const_mul _)
  rw [integral_add h1 hXL2.integrable_sq, integral_add (integrable_const _) (hXint.const_mul _),
    integral_const, integral_const_mul, hXmean, hsum, Finset.mul_sum]
  simp only [probReal_univ, one_smul, mul_zero, add_zero]

/-- `residual_forward_identity` for a common second moment s² (the round-2 statement). -/
theorem residual_forward_identity_equal_moments {Ω : Type*} [MeasureSpace Ω]
    [IsProbabilityMeasure (volume : Measure Ω)]
    (L : ℕ) (a x0 s : ℝ) (b : Fin L → Ω → ℝ)
    (hL2 : ∀ l, MemLp (b l) 2) (horth : ∀ l l', l ≠ l' → ∫ ω, b l ω * b l' ω = 0)
    (hmean : ∀ l, ∫ ω, b l ω = 0) (hvar : ∀ l, ∫ ω, (b l ω) ^ 2 = s ^ 2) :
    ∫ ω, (Ops.residualStack a x0 (fun l => b l ω)) ^ 2 = x0 ^ 2 + (L : ℝ) * (a ^ 2 * s ^ 2) := by
  rw [residual_forward_identity_holds L a x0 b hL2 horth hmean]
  simp only [hvar, Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]
  ring

/-- The earlier, independence form of `residual_forward_identity` (independent branches), a corollary of the
    uncorrelated form. -/
theorem residual_forward_identity_of_indep {Ω : Type*} [MeasureSpace Ω]
    [IsProbabilityMeasure (volume : Measure Ω)]
    (L : ℕ) (a x0 s : ℝ) (b : Fin L → Ω → ℝ)
    (hL2 : ∀ l, MemLp (b l) 2) (hind : iIndepFun b) (hmean : ∀ l, ∫ ω, b l ω = 0)
    (hvar : ∀ l, ∫ ω, (b l ω) ^ 2 = s ^ 2) :
    ∫ ω, (Ops.residualStack a x0 (fun l => b l ω)) ^ 2 = x0 ^ 2 + (L : ℝ) * (a ^ 2 * s ^ 2) :=
  residual_forward_identity_equal_moments L a x0 s b hL2 (Elementwise.orth_of_iIndepFun b hL2 hind hmean)
    hmean hvar

theorem residual_backward_scaling_holds : residual_backward_scaling := by
  intro N γ κ hN
  simp only [rpow_sq_eq hN, ← Real.rpow_add hN]
  congr 1; ring

theorem residual_backward_identity_holds : residual_backward_identity := by
  intro n a dy x br v w
  refine ⟨?_, ?_, meanSquare_const_mul dy a⟩
  · refine hasDerivAt_affine_sum _ (fun i => dy i * (x i + a * br i)) (fun i => dy i * v i) fun i t => ?_
    simp only [residualAdd]; ring
  · refine (hasDerivAt_affine_sum _ (fun i => dy i * (x i + a * br i)) (fun i => dy i * a * w i)
      fun i t => ?_).congr_deriv (Finset.sum_congr rfl fun i _ => by simp [scaleBy])
    simp only [residualAdd]; ring

/-! ### lerp -/

theorem lerp_forward_scaling_holds : lerp_forward_scaling := by
  intro N α β σ hN
  simp only [rpow_sq_eq hN, ← Real.rpow_add hN]
  congr 4 <;> ring

theorem lerp_forward_identity_holds : lerp_forward_identity := by
  intro Ω _ _ X Y w
  refine ⟨fun a b => lerpMix_real a b w, fun a b => ?_, ?_⟩
  · rw [lerpMix_real]
    nlinarith [sq_nonneg (a - w * b), sq_nonneg (w * b + w * a), sq_nonneg (a + w * a)]
  · intro hX hY hXY
    have hint : Integrable (fun ω => X ω * Y ω) := hX.integrable_mul hY
    have hexp : ∀ ω, (Ops.lerpMix (X ω) (Y ω) w) ^ 2
        = ((1 - w) ^ 2 * X ω ^ 2 + (2 * (1 - w) * w) * (X ω * Y ω)) + w ^ 2 * Y ω ^ 2 := fun ω => by
      rw [lerpMix_real]; ring
    simp_rw [hexp]
    have h1 : Integrable (fun ω => (1 - w) ^ 2 * X ω ^ 2 + (2 * (1 - w) * w) * (X ω * Y ω)) :=
      (hX.integrable_sq.const_mul _).add (hint.const_mul _)
    rw [integral_add h1 (hY.integrable_sq.const_mul _),
      integral_add (hX.integrable_sq.const_mul _) (hint.const_mul _), integral_const_mul, integral_const_mul,
      integral_const_mul, hXY]
    ring

/-- The earlier, independence form of `lerp_forward_identity` (independent mean-zero X, Y), a corollary of the
    orthogonal form. -/
theorem lerp_forward_identity_of_indep {Ω : Type*} [MeasureSpace Ω] [IsProbabilityMeasure (volume : Measure Ω)]
    (X Y : Ω → ℝ) (w : ℝ) :
    (∀ a b : ℝ, Ops.lerpMix a b w = a + w * (b - a)) ∧
    (∀ a b : ℝ, (Ops.lerpMix a b w) ^ 2 ≤ 3 * (a ^ 2 + w ^ 2 * b ^ 2 + w ^ 2 * a ^ 2)) ∧
    (MemLp X 2 → MemLp Y 2 → IndepFun X Y → ∫ ω, X ω = 0 → ∫ ω, Y ω = 0 →
      ∫ ω, (Ops.lerpMix (X ω) (Y ω) w) ^ 2 = (1 - w) ^ 2 * (∫ ω, (X ω) ^ 2) + w ^ 2 * ∫ ω, (Y ω) ^ 2) := by
  obtain ⟨h1, h2, h3⟩ := lerp_forward_identity_holds X Y w
  exact ⟨h1, h2, fun hX hY hind hXm _ => h3 hX hY (Elementwise.orth_of_indepFun hX hY hind hXm)⟩

theorem lerp_backward_scaling_holds : lerp_backward_scaling := by
  intro N γ σ hN
  simp only [rpow_sq_eq hN, ← Real.rpow_add hN]
  congr 1; ring

theorem lerp_backward_identity_holds : lerp_backward_identity := by
  intro n dy a b w v u
  have hmsB : meanSquare n (fun i => Ops.lerpVjpB (dy i) (w i)) = (∑ i, dy i ^ 2 * w i ^ 2) / n := by
    simp only [lerpVjpB]
    rw [meanSquare_mul_right]
    exact congrArg (· / (n : ℝ)) (Finset.sum_congr rfl fun i _ => mul_comm _ _)
  refine ⟨?_, ?_, ?_, hmsB, ?_⟩
  · simp only [lerpMix_real]
    exact (hasDerivAt_affine_sum _ (fun i => dy i * (a i + w i * (b i - a i))) (fun i => dy i * (1 - w i) * v i)
      fun i t => by ring).congr_deriv (Finset.sum_congr rfl fun i _ => by simp [lerpVjpA])
  · simp only [lerpMix_real]
    exact (hasDerivAt_affine_sum _ (fun i => dy i * (a i + w i * (b i - a i))) (fun i => dy i * w i * v i)
      fun i t => by ring).congr_deriv (Finset.sum_congr rfl fun i _ => by simp [lerpVjpB])
  · simp only [lerpMix_real]
    exact (hasDerivAt_affine_sum _ (fun i => dy i * (a i + w i * (b i - a i)))
      (fun i => dy i * (b i - a i) * u i) fun i t => by ring).congr_deriv
      (Finset.sum_congr rfl fun i _ => by simp [lerpVjpW])
  · rw [hmsB]
    simp only [meanSquare_eq]
    rw [← add_div, ← mul_div_assoc]
    refine div_le_div_of_nonneg_right ?_ (Nat.cast_nonneg n)
    have : ∑ i, (dy i) ^ 2 + ∑ i, dy i ^ 2 * w i ^ 2 = ∑ i, (dy i ^ 2 + dy i ^ 2 * w i ^ 2) :=
      (Finset.sum_add_distrib).symm
    rw [this, Finset.mul_sum]
    exact Finset.sum_le_sum fun i _ => by
      simp only [lerpVjpA]
      nlinarith [sq_nonneg (dy i + dy i * w i)]

theorem lerp_delta_scaling_holds : lerp_delta_scaling := by
  intro N α β σ δa δb μ hN
  simp only [rpow_sq_eq hN, ← Real.rpow_add hN]
  refine ⟨?_, ?_, ?_, ?_, ?_, ?_, ?_⟩ <;> (congr 1; ring)

theorem lerp_delta_identity_holds : lerp_delta_identity := by
  have hid : ∀ a b w da db dw : ℝ, Ops.lerpMix (a + da) (b + db) (w + dw) - Ops.lerpMix a b w
      = (1 - w) * da + w * db + dw * (b - a) + dw * (db - da) := fun a b w da db dw => by
    simp only [lerpMix_real]
    ring
  refine ⟨hid, fun n a b w da db dw => ?_⟩
  simp only [hid, meanSquare_eq]
  simp only [← add_div, ← mul_div_assoc]
  refine div_le_div_of_nonneg_right ?_ (Nat.cast_nonneg n)
  simp only [← Finset.sum_add_distrib, Finset.mul_sum]
  refine Finset.sum_le_sum fun i _ => ?_
  have h := sq_sum7_le (da i) (-(w i * da i)) (w i * db i) (dw i * b i) (-(dw i * a i)) (dw i * db i)
    (-(dw i * da i))
  have e : (1 - w i) * da i + w i * db i + dw i * (b i - a i) + dw i * (db i - da i)
      = da i + -(w i * da i) + w i * db i + dw i * b i + -(dw i * a i) + dw i * db i + -(dw i * da i) := by ring
  rw [e]
  nlinarith [h]

/-! ### concat, expand -/

theorem concat_forward_scaling_holds : concat_forward_scaling := by
  intro N α β sa sb t hN
  simp only [rpow_sq_eq hN, ← Real.rpow_add hN, ← Real.rpow_sub hN]
  constructor <;> (congr 1; ring)

theorem concat_forward_identity_holds : concat_forward_identity := by
  intro m n a b
  have hsum : ((m : ℝ) + n) * meanSquare (m + n) (Ops.concat2 a b)
      = (m : ℝ) * meanSquare m a + n * meanSquare n b := by
    rw [nat_mul_meanSquare a, nat_mul_meanSquare b, ← sum_sq_concat]
    have := nat_mul_meanSquare (Ops.concat2 a b)
    push_cast at this
    exact this
  have hma := meanSquare_nonneg m a
  have hmb := meanSquare_nonneg n b
  have hmc := meanSquare_nonneg (m + n) (Ops.concat2 a b)
  refine ⟨hsum, fun hpos => ?_, ?_, ?_, ?_⟩
  · have hposR : (0 : ℝ) < (m : ℝ) + n := by exact_mod_cast hpos
    rw [← mul_le_mul_iff_of_pos_left hposR, hsum]
    have h1 : (m : ℝ) * meanSquare m a ≤ m * max (meanSquare m a) (meanSquare n b) :=
      mul_le_mul_of_nonneg_left (le_max_left _ _) (Nat.cast_nonneg m)
    have h2 : (n : ℝ) * meanSquare n b ≤ n * max (meanSquare m a) (meanSquare n b) :=
      mul_le_mul_of_nonneg_left (le_max_right _ _) (Nat.cast_nonneg n)
    nlinarith
  · rcases Nat.eq_zero_or_pos (m + n) with h | h
    · have hm : m = 0 := by omega
      subst hm
      simpa using hmc
    · have hposR : (0 : ℝ) < (m : ℝ) + n := by exact_mod_cast h
      rw [div_mul_eq_mul_div, div_le_iff₀ hposR]
      nlinarith [mul_nonneg (Nat.cast_nonneg n) hmb]
  · rcases Nat.eq_zero_or_pos (m + n) with h | h
    · have hn : n = 0 := by omega
      subst hn
      simpa using hmc
    · have hposR : (0 : ℝ) < (m : ℝ) + n := by exact_mod_cast h
      rw [div_mul_eq_mul_div, div_le_iff₀ hposR]
      nlinarith [mul_nonneg (Nat.cast_nonneg m) hma]
  · rcases Nat.eq_zero_or_pos (m + n) with h | h
    · have hm : m = 0 := by omega
      have hn : n = 0 := by omega
      subst hm hn
      simp [meanSquare_eq]
    · have hposR : (0 : ℝ) < (m : ℝ) + n := by exact_mod_cast h
      have hcat : meanSquare (m + n) (Ops.concat2 a b)
          = (m : ℝ) / (m + n) * meanSquare m a + (n : ℝ) / (m + n) * meanSquare n b := by
        field_simp
        linarith [hsum]
      rw [hcat]
      have h1 := le_max_left ((m : ℝ) / (m + n) * meanSquare m a) ((n : ℝ) / (m + n) * meanSquare n b)
      have h2 := le_max_right ((m : ℝ) / (m + n) * meanSquare m a) ((n : ℝ) / (m + n) * meanSquare n b)
      linarith

theorem expand_forward_scaling_holds : expand_forward_scaling := by
  intro N ξ hN
  simp only [rpow_sq_eq hN]
  congr 2; ring

theorem expand_forward_identity_holds : expand_forward_identity := by
  intro n K x
  have hsum : ∑ j, ∑ c : Fin K, (Ops.expandCopies K x j c) ^ 2 = (K : ℝ) * ∑ j, x j ^ 2 := by
    simp only [expandCopies, Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul,
      Finset.mul_sum]
  refine ⟨hsum, fun hK => ?_⟩
  rw [hsum, meanSquare_eq]
  have hKR : (K : ℝ) ≠ 0 := by exact_mod_cast hK.ne'
  rw [mul_comm (n : ℝ) (K : ℝ)]
  exact mul_div_mul_left _ _ hKR

theorem gain_delta_scaling_holds : gain_delta_scaling := by
  intro N σ δ μ ξ hN
  simp only [rpow_sq_eq hN, ← Real.rpow_add hN]
  refine ⟨?_, ?_, ?_⟩ <;> (congr 1; ring)

theorem gain_delta_identity_holds : gain_delta_identity := by
  have hid : ∀ x w dx dw : ℝ, Ops.gainMul (x + dx) (w + dw) - Ops.gainMul x w
      = Ops.gainMul dx w + Ops.gainMul x dw + Ops.gainMul dx dw := fun x w dx dw => by
    simp only [gainMul]; ring
  refine ⟨hid, fun n x w dx dw => ?_⟩
  simp only [hid]
  exact meanSquare_add3_le _ _ _

/-! ### Gaussian second moments of tanh, SiLU, sigmoid (brackets) -/

theorem act_gaussian_moments_identity_holds : act_gaussian_moments_identity := by
  intro v
  set μ := gaussianReal 0 v with hμ
  have hsq : Integrable (fun z : ℝ => z ^ 2) μ := (memLp_id_gaussianReal (μ := 0) (v := v) 2).integrable_sq
  have hv : ∫ z, z ^ 2 ∂μ = v := integral_sq_gaussianReal_zero v
  have hone : Integrable (fun _ : ℝ => (1 : ℝ)) μ := integrable_const 1
  have hint1 : ∫ _z : ℝ, (1 : ℝ) ∂μ = 1 := by simp
  have htanh_sq : ∀ c : ℝ, Integrable (fun z : ℝ => (Real.tanh (c * z)) ^ 2) μ := fun c =>
    hone.mono' ((continuous_tanh'.comp (continuous_const.mul continuous_id)).pow 2).aestronglyMeasurable
      (Filter.Eventually.of_forall fun z => by
        rw [Real.norm_eq_abs, abs_of_nonneg (sq_nonneg _)]
        exact (sq_le_one_iff_abs_le_one _).2 (Real.abs_tanh_lt_one _).le)
  simp only [tanhAct_real, silu_real, sigmoid_real]
  have hsig_eq : ∫ z, (Real.sigmoid z) ^ 2 ∂μ = 1 / 4 + (∫ z, (Real.tanh (z / 2)) ^ 2 ∂μ) / 4 := by
    have hT : Integrable (fun z : ℝ => Real.tanh (z / 2)) μ := by
      refine hone.mono' (continuous_tanh'.comp (continuous_id.div_const 2)).aestronglyMeasurable
        (Filter.Eventually.of_forall fun z => ?_)
      simpa using (Real.abs_tanh_lt_one (z / 2)).le
    have hT2 : Integrable (fun z : ℝ => (Real.tanh (z / 2)) ^ 2) μ := by
      simpa [div_eq_inv_mul] using htanh_sq (1 / 2)
    have hodd : ∫ z, Real.tanh (z / 2) ∂μ = 0 :=
      integral_odd_gaussian v (fun z => Real.tanh (z / 2))
        (continuous_tanh'.comp (continuous_id.div_const 2)).measurable fun z => by rw [neg_div, Real.tanh_neg]
    have hexp : ∀ z : ℝ, (Real.sigmoid z) ^ 2
        = (1 / 4 + (1 / 2) * Real.tanh (z / 2)) + (1 / 4) * (Real.tanh (z / 2)) ^ 2 := fun z => by
      rw [sigmoid_eq_tanh]; ring
    simp_rw [hexp]
    have h1 : Integrable (fun z : ℝ => 1 / 4 + (1 / 2) * Real.tanh (z / 2)) μ :=
      (integrable_const _).add (hT.const_mul _)
    rw [integral_add h1 (hT2.const_mul _), integral_add (integrable_const _) (hT.const_mul _), integral_const,
      integral_const_mul, integral_const_mul, hodd]
    simp
    ring
  refine ⟨?_, ?_, Gelu.gaussian_moment v, ?_, ?_, ?_⟩
  · refine le_min ?_ ?_
    · have hint : Integrable (fun z : ℝ => (Real.tanh z) ^ 2) μ := by simpa using htanh_sq 1
      rw [← hv]
      exact integral_mono hint hsq fun z => sq_le_of_abs_le (abs_tanh_facts z).1
    · have hint : Integrable (fun z : ℝ => (Real.tanh z) ^ 2) μ := by simpa using htanh_sq 1
      rw [← hint1]
      exact integral_mono hint hone fun z => (sq_le_one_iff_abs_le_one _).2 (Real.abs_tanh_lt_one _).le
  · have hint : Integrable (fun z : ℝ => (z * Real.sigmoid z) ^ 2) μ := by
      refine hsq.mono' ((continuous_id.mul continuous_sigmoid').pow 2).aestronglyMeasurable
        (Filter.Eventually.of_forall fun z => ?_)
      rw [Real.norm_eq_abs, abs_of_nonneg (sq_nonneg _)]
      have := (abs_silu_facts z).1
      rw [silu_real] at this
      exact sq_le_of_abs_le this
    rw [← hv]
    exact integral_mono hint hsq fun z => by
      have := (abs_silu_facts z).1
      rw [silu_real] at this
      exact sq_le_of_abs_le this
  · exact hsig_eq
  · rw [hsig_eq]
    have := integral_nonneg (f := fun z : ℝ => (Real.tanh (z / 2)) ^ 2) (μ := μ) fun z => sq_nonneg _
    linarith
  · have hsq_int : Integrable (fun z : ℝ => (Real.sigmoid z) ^ 2) μ :=
      hone.mono' (continuous_sigmoid'.pow 2).aestronglyMeasurable (Filter.Eventually.of_forall fun z => by
        rw [Real.norm_eq_abs, abs_of_nonneg (sq_nonneg _)]
        have h0 := Real.sigmoid_pos z
        have h1 := Real.sigmoid_lt_one z
        nlinarith)
    rw [← hint1]
    exact integral_mono hsq_int hone fun z => by
      have h0 := Real.sigmoid_pos z
      have h1 := Real.sigmoid_lt_one z
      nlinarith

/-! ### reshape, permute, slice -/

theorem reshape_forward_scaling_holds : reshape_forward_scaling := by
  intro N ξ hN
  simp only [rpow_sq_eq hN]
  congr 2; ring

theorem reshape_backward_scatter_scaling_holds : reshape_backward_scatter_scaling := by
  intro N γ output_size input_size hN
  simp only [rpow_sq_eq hN, ← Real.rpow_add hN, ← Real.rpow_sub hN]
  congr 1
  ring

theorem reshape_backward_scatter_identity_holds : reshape_backward_scatter_identity := by
  intro m n σ dy hσ
  rw [nat_mul_meanSquare, nat_mul_meanSquare]
  simp only [scatter, sumFin_eq_sum]
  simp_rw [← Finset.sum_filter]
  have hfiber : ∀ j, (∑ i with σ i = j, dy i) ^ 2 = ∑ i with σ i = j, dy i ^ 2 := by
    intro j
    classical
    by_cases h : ∃ i, σ i = j
    · obtain ⟨i, hi⟩ := h
      have hset : Finset.univ.filter (fun b => σ b = j) = {i} := by
        ext b
        simp only [Finset.mem_filter, Finset.mem_univ, true_and, Finset.mem_singleton]
        constructor
        · intro hb
          exact hσ (hb.trans hi.symm)
        · rintro rfl
          exact hi
      rw [hset]
      simp
    · simp only [not_exists] at h
      have hset : Finset.univ.filter (fun i => σ i = j) = ∅ := by
        ext i
        simp [h i]
      rw [hset]
      simp
  simp_rw [hfiber]
  exact Finset.sum_fiberwise Finset.univ σ (fun i => dy i ^ 2)

end TensorEngine

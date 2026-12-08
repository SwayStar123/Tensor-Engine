/- Proofs of the generated claim statements of area Elementwise (`TensorEngine/Generated/Elementwise.lean`, generated
   from `tensor_engine/claims/elementwise.py`). One `<claim>_identity_holds` (and `<claim>_scaling_holds`
   when the claim has an exponent reading) per claim; `TensorEngine/Axioms/Elementwise.lean` checks they use no
   `sorry`. -/
import Mathlib.Analysis.Real.Sqrt
import Mathlib.MeasureTheory.Integral.Bochner.Basic
import Mathlib.Probability.Independence.Basic
import Mathlib.Probability.Moments.Basic
import Mathlib.Algebra.BigOperators.Ring.Finset
import Mathlib.Algebra.Order.Chebyshev
import TensorEngine.OpsReal.GeluTanh
import TensorEngine.OpsReal.Gates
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
  refine ⟨fun z => ?_, ?_, ?_⟩
  · simp only [sigmoid_real]
    exact ⟨Real.sigmoid_pos z, Real.sigmoid_lt_one z, sigmoid_ge z⟩
  swap
  · intro n M x hn hM
    refine half_le_meanSquare_of_meanSquare_le x Ops.sigmoid M _ hn (by positivity) hM fun z hz => ?_
    have hs : |z| ≤ Real.sqrt (2 * M + 1) := Real.abs_le_sqrt hz
    have hlow : 1 / (1 + Real.exp (Real.sqrt (2 * M + 1))) ≤ Ops.sigmoid z := by
      rw [sigmoid_real]
      exact le_trans (one_div_le_one_div_of_le (by positivity)
        (by linarith [Real.exp_le_exp.mpr hs])) (sigmoid_ge z)
    exact pow_le_pow_left₀ (by positivity) hlow 2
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
  refine ⟨hardSigmoid_bounds, by norm_num [Ops.hardSigmoid], fun μ _ hs => ?_⟩
  -- h(z) + h(−z) = 1 with h ∈ [0, 1]: 1/2 ≤ h(z)² + h(−z)² ≤ 1
  have h := ActLower.sym_pair hs measurable_hardSigmoid (integrable_const (1 / 2 : ℝ)) (integrable_const (1 : ℝ))
    (fun z => by nlinarith [hardSigmoid_add_neg z, sq_nonneg (Ops.hardSigmoid z - Ops.hardSigmoid (-z))])
    (fun z => by nlinarith [hardSigmoid_add_neg z, hardSigmoid_bounds z, hardSigmoid_bounds (-z)])
  have c : ∀ c : ℝ, ∫ _z : ℝ, c ∂μ = c := fun c => by simp
  rw [c, c] at h
  constructor <;> linarith [h.1, h.2]

theorem act_hardsigmoid_forward_scaling_holds : act_hardsigmoid_forward_scaling := by
  intro N hN
  simp

/-! ### ReLU -/

theorem act_relu_forward_scaling_holds : act_relu_forward_scaling := by
  intro N ξ hN
  simp only [rpow_sq_eq hN]
  congr 2; ring

/-! ### Backward maps of the activations -/

theorem act_backward_scaling_holds : act_backward_scaling := by
  intro N γ hN
  simp only [rpow_sq_eq hN]
  congr 2; ring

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

/-- The tanh-approximated GELU's derivative (`geluTanhVjp 1`): with u = β (y + κ y³), f' = (1 + tanh u) / 2 +
    (y/2)(1 - tanh² u) β (1 + 3 κ y²), and |y| β (1 + 3 κ y²) <= 3 |u|, |u| (1 - tanh² u) <= 1/2 give |f'| <= 7/4. -/
private lemma geluTanh_deriv_abs_le (y : ℝ) :
    |(1 + Real.tanh (7978845608028654 / 10000000000000000 * (y + 44715 / 1000000 * (y * y * y)))) / 2 +
      y / 2 * ((1 - Real.tanh (7978845608028654 / 10000000000000000 * (y + 44715 / 1000000 * (y * y * y))) ^ 2) *
        (7978845608028654 / 10000000000000000 * (1 + 44715 / 1000000 * (3 * y ^ 2))))| ≤ 7 / 4 := by
  set c : ℝ := 7978845608028654 / 10000000000000000 with hc
  set k : ℝ := 44715 / 1000000 with hk
  have hc0 : 0 < c := by rw [hc]; norm_num
  have hk0 : 0 < k := by rw [hk]; norm_num
  set u := c * (y + k * (y * y * y)) with hu
  have hT := abs_mul_one_sub_tanh_sq_le u
  have hT1 := Real.tanh_sq_lt_one u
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

/-- The tanh-approximated GELU's derivative is its executed backward at dy = 1. -/
private lemma geluTanh_hasDerivAt (y : ℝ) : HasDerivAt (fun y : ℝ => Ops.geluTanh y) (Ops.geluTanhVjp 1 y) y := by
  simp only [geluTanh_real, geluTanhVjp_real, one_mul]
  set c : ℝ := 7978845608028654 / 10000000000000000 with hc
  set k : ℝ := 44715 / 1000000 with hk
  have hin : HasDerivAt (fun y : ℝ => c * (y + k * (y * y * y))) (c * (1 + k * (3 * y ^ 2))) y := by
    have h3 : HasDerivAt (fun y : ℝ => y * y * y) (3 * y ^ 2) y := by
      convert hasDerivAt_pow 3 y using 1
      funext z; ring
    exact ((hasDerivAt_id' y).add (h3.const_mul k)).const_mul c |>.congr_deriv (by ring)
  have ht := (hasDerivAt_tanh' (c * (y + k * (y * y * y)))).comp y hin
  have := ((hasDerivAt_id' y).div_const 2).mul (ht.const_add 1)
  refine this.congr_deriv ?_
  simp only [Function.comp_def]
  ring

/-- tanh-approximated GELU is 7/4-Lipschitz (`geluTanh_deriv_abs_le`). -/
private lemma geluTanh_lipschitz (a b : ℝ) : |Ops.geluTanh a - Ops.geluTanh b| ≤ 7 / 4 * |a - b| :=
  abs_sub_le_of_deriv (f := fun y => Ops.geluTanh y) (f' := fun y => Ops.geluTanhVjp 1 y) geluTanh_hasDerivAt
    (fun y => by rw [geluTanhVjp_real, one_mul]; exact geluTanh_deriv_abs_le y) a b

/-- dy φ has derivative w at x when φ agrees near x with a g of derivative g' and w = dy g'. -/
private lemma hasDerivAt_scaled {φ g : ℝ → ℝ} {dy x g' w : ℝ} (hg : HasDerivAt g g' x) (he : φ =ᶠ[nhds x] g)
    (hw : w = dy * g') : HasDerivAt (fun y => dy * φ y) w x :=
  hw ▸ (hg.congr_of_eventuallyEq he).const_mul dy

/-- Directional derivative of `t ↦ Σ_i dy_i φ(x_i + t v_i)` at 0 from the derivative w_i of dy_i φ at each x_i. -/
private lemma hasDerivAt_pairing_of {n : ℕ} (dy x v w : Fin n → ℝ) (φ : ℝ → ℝ)
    (h : ∀ i, HasDerivAt (fun y => dy i * φ y) (w i) (x i)) :
    HasDerivAt (fun t : ℝ => ∑ i, dy i * φ (x i + t * v i)) (∑ i, w i * v i) 0 := by
  refine HasDerivAt.fun_sum (u := Finset.univ) fun i _ => ?_
  have hin : HasDerivAt (fun t : ℝ => x i + t * v i) (v i) 0 := by
    simpa using ((hasDerivAt_id (0 : ℝ)).mul_const (v i)).const_add (x i)
  have hi : HasDerivAt (fun y => dy i * φ y) (w i) (x i + 0 * v i) := by simpa using h i
  exact HasDerivAt.comp (h₂ := fun y => dy i * φ y) (0 : ℝ) hi hin

/-- ReLU6 off its kinks 0 and 6: the executed backward is the derivative. -/
private lemma relu6_hasDerivAt (dy x : ℝ) (h : x ≠ 0 ∧ x ≠ 6) :
    HasDerivAt (fun y => dy * Ops.relu6 y) (Ops.relu6Vjp dy x) x := by
  rw [relu6Vjp_real]
  rcases lt_or_gt_of_ne h.1 with h1 | h1
  · refine hasDerivAt_scaled (hasDerivAt_const x (0 : ℝ)) ?_
      (by rw [ite_eq_right fun hc => absurd hc.1 (not_lt.2 h1.le)]; ring)
    filter_upwards [eventually_lt_nhds h1] with y hy
    rw [relu6_real, max_eq_right hy.le, min_eq_left (by norm_num)]
  rcases lt_or_gt_of_ne h.2 with h2 | h2
  · refine hasDerivAt_scaled (hasDerivAt_id' x) ?_ (by rw [ite_eq_left ⟨h1, h2⟩]; ring)
    filter_upwards [Ioo_mem_nhds h1 h2] with y hy
    rw [relu6_real, max_eq_left hy.1.le, min_eq_left hy.2.le]
  · refine hasDerivAt_scaled (hasDerivAt_const x (6 : ℝ)) ?_
      (by rw [ite_eq_right fun hc => absurd hc.2 (not_lt.2 h2.le)]; ring)
    filter_upwards [eventually_gt_nhds h2] with y hy
    rw [relu6_real, max_eq_left (by linarith), min_eq_right hy.le]

/-- Hard-sigmoid off its kinks ±3: the derivative is 67108864 / 67108866 times the executed backward (ATen's float32
    slope fl32(1/6) = 11184811 / 2^26 = (1 + 2^-25) / 6). -/
private lemma hardSigmoid_hasDerivAt (dy x : ℝ) (h : x ≠ -3 ∧ x ≠ 3) :
    HasDerivAt (fun y => dy * Ops.hardSigmoid y) (67108864 / 67108866 * Ops.hardSigmoidVjp dy x) x := by
  rw [hardSigmoidVjp_real]
  rcases lt_or_gt_of_ne h.1 with h1 | h1
  · refine hasDerivAt_scaled (hasDerivAt_const x (0 : ℝ)) ?_
      (by rw [ite_eq_right fun hc => absurd hc.1 (not_lt.2 h1.le)]; ring)
    filter_upwards [eventually_lt_nhds h1] with y hy
    rw [hardSigmoid_real, max_eq_right (by linarith), min_eq_left zero_le_one]
  rcases lt_or_gt_of_ne h.2 with h2 | h2
  · refine hasDerivAt_scaled (((hasDerivAt_id' x).div_const 6).add_const (1 / 2)) ?_
      (by rw [ite_eq_left ⟨h1, h2⟩]; ring)
    filter_upwards [Ioo_mem_nhds h1 h2] with y hy
    rw [hardSigmoid_real, max_eq_left (by linarith [hy.1]), min_eq_left (by linarith [hy.2])]
  · refine hasDerivAt_scaled (hasDerivAt_const x (1 : ℝ)) ?_
      (by rw [ite_eq_right fun hc => absurd hc.2 (not_lt.2 h2.le)]; ring)
    filter_upwards [eventually_gt_nhds h2] with y hy
    rw [hardSigmoid_real, max_eq_left (by linarith), min_eq_right (by linarith)]

/-- Hardswish off its kinks ±3: the executed backward is the derivative. -/
private lemma hardswish_hasDerivAt (dy x : ℝ) (h : x ≠ -3 ∧ x ≠ 3) :
    HasDerivAt (fun y => dy * Ops.hardswish y) (Ops.hardswishVjp dy x) x := by
  rw [hardswishVjp_real]
  rcases lt_or_gt_of_ne h.1 with h1 | h1
  · refine hasDerivAt_scaled (hasDerivAt_const x (0 : ℝ)) ?_ (by rw [ite_eq_left h1.le]; ring)
    filter_upwards [eventually_lt_nhds h1] with y hy
    rw [hardswish_real, max_eq_right (by linarith), min_eq_left (by norm_num)]
    ring
  rcases lt_or_gt_of_ne h.2 with h2 | h2
  · refine hasDerivAt_scaled (g := fun y => y * (y + 3) / 6)
      (((hasDerivAt_id' x).mul ((hasDerivAt_id' x).add_const 3)).div_const 6) ?_
      (by rw [ite_eq_right (not_le.2 h1), ite_eq_left h2]; ring)
    filter_upwards [Ioo_mem_nhds h1 h2] with y hy
    rw [hardswish_real, max_eq_left (by linarith [hy.1]), min_eq_left (by linarith [hy.2])]
  · refine hasDerivAt_scaled (hasDerivAt_id' x) ?_
      (by rw [ite_eq_right (by linarith), ite_eq_right (not_lt.2 h2.le)]; ring)
    filter_upwards [eventually_gt_nhds h2] with y hy
    rw [hardswish_real, max_eq_left (by linarith), min_eq_right (by linarith)]
    ring

/-- The decay gate off its float32 cap: the executed backward is the derivative. -/
private lemma boundedDecay_hasDerivAt (dy x : ℝ) (h : Real.exp (-5 * Ops.sigmoid x) ≠ 1 - 1 / 16777216) :
    HasDerivAt (fun y => dy * Ops.boundedDecay y) (Ops.boundedDecayVjp dy x) x := by
  have hd : HasDerivAt (fun y => Real.exp (-5 * Ops.sigmoid y))
      (Real.exp (-5 * Ops.sigmoid x) * (-5 * (Ops.sigmoid x * (1 - Ops.sigmoid x)))) x := by
    simp only [sigmoid_real]
    exact ((Real.hasDerivAt_sigmoid x).const_mul (-5)).exp.congr_deriv (by ring)
  rw [boundedDecayVjp_real]
  rcases lt_or_gt_of_ne h with h1 | h1
  · refine hasDerivAt_scaled hd ?_ (by rw [ite_eq_left h1]; ring)
    filter_upwards [hd.continuousAt.eventually_lt continuousAt_const h1] with y hy
    rw [boundedDecay_real, min_eq_left hy.le]
  · refine hasDerivAt_scaled (hasDerivAt_const x (1 - 1 / 16777216 : ℝ)) ?_
      (by rw [ite_eq_right (not_lt.2 h1.le), ite_eq_left h1]; ring)
    filter_upwards [continuousAt_const.eventually_lt hd.continuousAt h1] with y hy
    rw [boundedDecay_real, min_eq_right hy.le]

/-- abs off its kink 0: the executed backward (dy sgn x) is the derivative. -/
private lemma absAct_hasDerivAt (dy x : ℝ) (h : x ≠ 0) :
    HasDerivAt (fun y => dy * Ops.absAct y) (Ops.absVjp dy x) x := by
  rw [absVjp_real]
  rcases lt_or_gt_of_ne h with h1 | h1
  · refine hasDerivAt_scaled (hasDerivAt_id' x).neg ?_ (by simp [Real.sign_of_neg h1])
    filter_upwards [eventually_lt_nhds h1] with y hy
    simp [absAct_real, abs_of_neg hy]
  · refine hasDerivAt_scaled (hasDerivAt_id' x) ?_ (by simp [Real.sign_of_pos h1])
    filter_upwards [eventually_gt_nhds h1] with y hy
    simp [absAct_real, abs_of_pos hy]

/-- Leaky ReLU off its kink 0: the executed backward is the derivative. -/
private lemma leakyRelu_hasDerivAt (s dy x : ℝ) (h : x ≠ 0) :
    HasDerivAt (fun y => dy * Ops.leakyRelu s y) (Ops.leakyReluVjp s dy x) x := by
  rw [leakyReluVjp_real]
  rcases lt_or_gt_of_ne h with h1 | h1
  · refine hasDerivAt_scaled ((hasDerivAt_id' x).mul_const s) ?_ (by simp [not_lt.2 h1.le])
    filter_upwards [eventually_lt_nhds h1] with y hy
    simp [leakyRelu_real, not_lt.2 hy.le]
  · refine hasDerivAt_scaled (hasDerivAt_id' x) ?_ (by simp [h1])
    filter_upwards [eventually_gt_nhds h1] with y hy
    simp [leakyRelu_real, hy]

theorem act_backward_adjoint_identity_holds : act_backward_adjoint_identity := by
  intro n dy x v
  refine ⟨?_, ?_, ?_, Gelu.backward_adjoint n dy x v, ?_, ?_, ?_, ?_, fun hx => ?_, fun hx => ?_, fun hx => ?_,
    fun hx => ?_, fun hx => ?_, fun s hx => ?_⟩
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
  · exact hasDerivAt_pairing_of dy x v _ id fun i =>
      hasDerivAt_scaled (hasDerivAt_id' (x i)) Filter.EventuallyEq.rfl (by simp)
  · exact hasDerivAt_pairing_of dy x v _ Real.sin fun i =>
      hasDerivAt_scaled (Real.hasDerivAt_sin (x i)) Filter.EventuallyEq.rfl (sinVjp_real _ _)
  · exact hasDerivAt_pairing_of dy x v _ Ops.geluTanh fun i =>
      hasDerivAt_scaled (geluTanh_hasDerivAt (x i)) Filter.EventuallyEq.rfl
        (by rw [geluTanhVjp_real, geluTanhVjp_real]; ring)
  · exact hasDerivAt_pairing_of dy x v _ Ops.relu6 fun i => relu6_hasDerivAt (dy i) (x i) (hx i)
  · exact hasDerivAt_pairing_of dy x v _ Ops.hardswish fun i => hardswish_hasDerivAt (dy i) (x i) (hx i)
  · exact hasDerivAt_pairing_of dy x v (fun i => 67108864 / 67108866 * Ops.hardSigmoidVjp (dy i) (x i))
      Ops.hardSigmoid fun i => hardSigmoid_hasDerivAt (dy i) (x i) (hx i)
  · exact hasDerivAt_pairing_of dy x v _ Ops.boundedDecay fun i => boundedDecay_hasDerivAt (dy i) (x i) (hx i)
  · exact hasDerivAt_pairing_of dy x v _ Ops.absAct fun i => absAct_hasDerivAt (dy i) (x i) (hx i)
  · exact hasDerivAt_pairing_of dy x v _ (Ops.leakyRelu s) fun i => leakyRelu_hasDerivAt s (dy i) (x i) (hx i)

/-- A backward map dy f with |f| <= c: |dy f| <= c |dy|. -/
private lemma abs_mul_le_of_abs_le {dy f c : ℝ} (h : |f| ≤ c) : |dy * f| ≤ c * |dy| := by
  rw [abs_mul, mul_comm c]
  exact mul_le_mul_of_nonneg_left h (abs_nonneg dy)

/-- hardswish's slope lies in [-1/2, 3/2] where it has one (`Ops.hardswishVjp 1`, torch's one-sided choice at the
    kinks ±3 included). -/
private lemma hardswishVjp_abs_le (dy x : ℝ) : |Ops.hardswishVjp dy x| ≤ 3 / 2 * |dy| := by
  rw [hardswishVjp_real]
  split_ifs with h1 h2
  · rw [abs_zero]; positivity
  · exact abs_mul_le_of_abs_le (abs_le.2 ⟨by linarith, by linarith⟩)
  · linarith [abs_nonneg dy]

/-- bounded_decay's executed backward: |g| ≤ |dy| for torch's min choice g, and 5 s (1 - s) exp(-5 s) ≤ 5/4. -/
private lemma boundedDecayVjp_abs_le (dy x : ℝ) : |Ops.boundedDecayVjp dy x| ≤ 5 / 4 * |dy| := by
  rw [boundedDecayVjp_real, sigmoid_real]
  set s := Real.sigmoid x
  set e := Real.exp (-5 * s)
  have h0 : 0 < s := Real.sigmoid_pos x
  have h1 : s < 1 := Real.sigmoid_lt_one x
  have he0 : 0 < e := Real.exp_pos _
  have he1 : e ≤ 1 := Real.exp_le_one_iff.2 (by linarith)
  have hq0 : 0 ≤ (1 - s) * s := by nlinarith
  have hq : (1 - s) * s ≤ 1 / 4 := by nlinarith [sq_nonneg (s - 1 / 2)]
  have hk0 : 0 ≤ 5 * (e * ((1 - s) * s)) := mul_nonneg (by norm_num) (mul_nonneg he0.le hq0)
  have hk : 5 * (e * ((1 - s) * s)) ≤ 5 / 4 := by nlinarith [mul_le_mul he1 hq hq0 zero_le_one]
  have hg : ∀ g : ℝ, |g| ≤ |dy| → |g * e * -5 * (1 - s) * s| ≤ 5 / 4 * |dy| := fun g hg => by
    rw [show g * e * -5 * (1 - s) * s = -(g * (5 * (e * ((1 - s) * s)))) by ring, abs_neg, abs_mul,
      abs_of_nonneg hk0]
    calc |g| * (5 * (e * ((1 - s) * s))) ≤ |dy| * (5 / 4) := mul_le_mul hg hk hk0 (abs_nonneg _)
      _ = 5 / 4 * |dy| := by ring
  split_ifs
  · exact hg dy le_rfl
  · exact hg 0 (by simp)
  · exact hg (dy / 2) (by rw [abs_div, abs_two]; linarith [abs_nonneg dy])

/-- An entrywise backward map with |vjp dy x| <= c |dy| gives ms(vjp(dy, x)) <= c^2 ms dy. -/
private lemma meanSquare_vjp_le {v : ℝ → ℝ → ℝ} {c : ℝ} (h : ∀ dy x, |v dy x| ≤ c * |dy|) (n : ℕ)
    (dy x : Fin n → ℝ) : Ops.meanSquare n (fun i => v (dy i) (x i)) ≤ c ^ 2 * Ops.meanSquare n dy :=
  meanSquare_le_mul _ dy (c ^ 2) fun i => abs_sub_sq_le (h (dy i) (x i))

theorem act_backward_identity_holds : act_backward_identity := by
  intro n dy x
  have hrelu : ∀ dy x : ℝ, |Ops.reluVjp dy x| ≤ 1 * |dy| := fun dy x => by
    rw [reluVjp_real]
    split_ifs
    · rw [one_mul]
    · rw [abs_zero]; positivity
  have htanh : ∀ dy x : ℝ, |Ops.tanhVjp dy x| ≤ 1 * |dy| := fun dy x => by
    have h := Real.tanh_sq_lt_one x
    have h0 := sq_nonneg (Real.tanh x)
    rw [tanhVjp_real]
    exact abs_mul_le_of_abs_le (abs_le.2 ⟨by nlinarith, by nlinarith⟩)
  have hsig : ∀ dy x : ℝ, |Ops.sigmoidVjp dy x| ≤ 1 / 4 * |dy| := fun dy x => by
    have h0 := Real.sigmoid_pos x
    have h1 := Real.sigmoid_lt_one x
    rw [sigmoidVjp_real, mul_assoc]
    exact abs_mul_le_of_abs_le (abs_le.2 ⟨by nlinarith, by nlinarith [sq_nonneg (Real.sigmoid x - 1 / 2)]⟩)
  have hsilu : ∀ dy x : ℝ, |Ops.siluVjp dy x| ≤ 3 / 2 * |dy| := fun dy x => by
    rw [siluVjp_real, mul_assoc]
    exact abs_mul_le_of_abs_le (silu_deriv_abs_le x)
  have hrelu6 : ∀ dy x : ℝ, |Ops.relu6Vjp dy x| ≤ 1 * |dy| := fun dy x => by
    rw [relu6Vjp_real]
    split_ifs
    · rw [one_mul]
    · rw [abs_zero]; positivity
  have hhs : ∀ dy x : ℝ, |Ops.hardSigmoidVjp dy x| ≤ 11184811 / 67108864 * |dy| := fun dy x => by
    rw [hardSigmoidVjp_real]
    split_ifs
    · exact abs_mul_le_of_abs_le (abs_of_pos (by norm_num)).le
    · rw [abs_zero]; positivity
  have hgt : ∀ dy x : ℝ, |Ops.geluTanhVjp dy x| ≤ 7 / 4 * |dy| := fun dy x => by
    rw [geluTanhVjp_real]
    exact abs_mul_le_of_abs_le (geluTanh_deriv_abs_le x)
  have hsin : ∀ dy x : ℝ, |Ops.sinVjp dy x| ≤ 1 * |dy| := fun dy x => by
    rw [sinVjp_real]
    exact abs_mul_le_of_abs_le (Real.abs_cos_le_one x)
  have habs : ∀ dy x : ℝ, |Ops.absVjp dy x| ≤ 1 * |dy| := fun dy x => by
    rw [absVjp_real]
    exact abs_mul_le_of_abs_le (by rcases Real.sign_apply_eq x with h | h | h <;> simp [h])
  have hleaky : ∀ s : ℝ, 0 ≤ s → s ≤ 1 → ∀ dy x : ℝ, |Ops.leakyReluVjp s dy x| ≤ 1 * |dy| := fun s h0 h1 dy x => by
    rw [leakyReluVjp_real]
    split_ifs
    · rw [one_mul]
    · exact abs_mul_le_of_abs_le (abs_le.2 ⟨by linarith, by linarith⟩)
  exact ⟨meanSquare_vjp_le hrelu n dy x, meanSquare_vjp_le htanh n dy x, meanSquare_vjp_le hsig n dy x,
    meanSquare_vjp_le hsilu n dy x, Gelu.backward n dy x, by simp, meanSquare_vjp_le hrelu6 n dy x,
    meanSquare_vjp_le hhs n dy x, meanSquare_vjp_le hardswishVjp_abs_le n dy x, meanSquare_vjp_le hgt n dy x,
    meanSquare_vjp_le hsin n dy x, meanSquare_vjp_le boundedDecayVjp_abs_le n dy x, meanSquare_vjp_le habs n dy x,
    fun s h0 h1 => meanSquare_vjp_le (hleaky s h0 h1) n dy x⟩

/-! ### Lipschitz bounds of the activations (the forward change) -/

theorem act_lipschitz_scaling_holds : act_lipschitz_scaling := by
  intro N δ hN
  simp only [rpow_sq_eq hN]
  congr 2; ring

/-- hardswish x = x hardsigmoid(x) is 3/2-Lipschitz (its slope lies in [-1/2, 3/2]). -/
private lemma hardswish_lipschitz (a b : ℝ) : |Ops.hardswish a - Ops.hardswish b| ≤ 3 / 2 * |a - b| := by
  rw [hardswish_eq, hardswish_eq]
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
  have hdecay : ∀ a b : ℝ, |Ops.boundedDecay a - Ops.boundedDecay b| ≤ 5 / 4 * |a - b| := fun a b => by
    rw [boundedDecay_real, boundedDecay_real]
    refine (abs_min_sub_min_le_max _ _ _ _).trans ?_
    simp only [sub_self, abs_zero]
    exact max_le (decay_lipschitz a b) (by positivity)
  exact ⟨meanSquare_change_le (f := Ops.silu) silu_lipschitz n x d,
    by simpa using Gelu.lipschitz n x d,
    meanSquare_change_le (f := id) hid n x d, meanSquare_change_le (f := Ops.relu6) hrelu6 n x d,
    meanSquare_change_le (f := Ops.hardSigmoid) hhs n x d,
    meanSquare_change_le (f := Ops.hardswish) hardswish_lipschitz n x d,
    meanSquare_change_le (f := Ops.geluTanh) geluTanh_lipschitz n x d,
    meanSquare_change_le (f := Ops.Scalar.sin) hsin n x d,
    meanSquare_change_le (f := Ops.boundedDecay) hdecay n x d,
    meanSquare_change_le (f := Ops.absAct) (fun a b => by simpa [absAct_real] using abs_abs_sub_abs_le_abs_sub a b)
      n x d,
    fun s h0 h1 => meanSquare_change_le (f := Ops.leakyRelu s) (leakyRelu_lipschitz h0 h1) n x d⟩

/-! ### Two-sided changes: ReLU on a sign-symmetric or unmasked change, tanh and sigmoid on a bounded range -/

private lemma relu_sub_relu_neg (u : ℝ) : Ops.relu u - Ops.relu (-u) = u := by
  simp only [relu_real]
  rcases le_total 0 u with h | h
  · rw [max_eq_left h, max_eq_right (neg_nonpos.mpr h)]
    ring
  · rw [max_eq_right h, max_eq_left (neg_nonneg.mpr h)]
    ring

/-- ReLU's change minus its sign-flipped partner's is the input's change. -/
private lemma relu_pair (a b : ℝ) :
    (Ops.relu (a + b) - Ops.relu a) - (Ops.relu (-a + -b) - Ops.relu (-a)) = b := by
  have h1 := relu_sub_relu_neg (a + b)
  have h2 := relu_sub_relu_neg a
  rw [neg_add] at h1
  linarith

/-- Hence b² ≤ 2 (Δ(a, b)² + Δ(-a, -b)²). -/
private lemma relu_pair_sq (a b : ℝ) :
    b ^ 2 ≤ 2 * ((Ops.relu (a + b) - Ops.relu a) ^ 2 + (Ops.relu (-a + -b) - Ops.relu (-a)) ^ 2) := by
  have h := relu_pair a b
  generalize Ops.relu (a + b) - Ops.relu a = u at h ⊢
  generalize Ops.relu (-a + -b) - Ops.relu (-a) = v at h ⊢
  rw [← h]
  nlinarith [sq_nonneg (u + v)]

private lemma relu_lipschitz (a b : ℝ) : |Ops.relu a - Ops.relu b| ≤ 1 * |a - b| := by
  simpa using abs_max_sub_max_le_abs a b 0

private lemma relu_change_sq_le (a b : ℝ) : (Ops.relu (a + b) - Ops.relu a) ^ 2 ≤ b ^ 2 := by
  have h := abs_sub_sq_le (relu_lipschitz (a + b) a)
  rwa [add_sub_cancel_left, one_pow, one_mul] at h

theorem act_relu_change_identity_holds : act_relu_change_identity := by
  refine ⟨relu_sub_relu_neg, relu_pair, relu_lipschitz, fun μ hμ hint => ?_, fun n x d => ⟨?_, ?_,
    meanSquare_change_le relu_lipschitz n x d⟩⟩
  · have hc : Continuous fun p : ℝ × ℝ => (Ops.relu (p.1 + p.2) - Ops.relu p.1) ^ 2 := by
      simp only [relu_real]
      exact (((continuous_fst.add continuous_snd).max continuous_const).sub
        (continuous_fst.max continuous_const)).pow 2
    have hTc : Continuous fun p : ℝ × ℝ => (-p.1, -p.2) := continuous_fst.neg.prodMk continuous_snd.neg
    have hT := hTc.measurable
    have hgi : Integrable (fun p : ℝ × ℝ => (Ops.relu (p.1 + p.2) - Ops.relu p.1) ^ 2) μ :=
      hint.mono' hc.aestronglyMeasurable (ae_of_all _ fun p => by
        rw [Real.norm_eq_abs, abs_of_nonneg (sq_nonneg _)]
        exact relu_change_sq_le p.1 p.2)
    have hgT : Integrable (fun p : ℝ × ℝ => (Ops.relu (-p.1 + -p.2) - Ops.relu (-p.1)) ^ 2) μ :=
      hint.mono' (hc.comp hTc).aestronglyMeasurable (ae_of_all _ fun p => by
        rw [Real.norm_eq_abs, abs_of_nonneg (sq_nonneg _), ← neg_sq p.2]
        exact relu_change_sq_le (-p.1) (-p.2))
    have e : ∫ p, (Ops.relu (-p.1 + -p.2) - Ops.relu (-p.1)) ^ 2 ∂μ
        = ∫ p, (Ops.relu (p.1 + p.2) - Ops.relu p.1) ^ 2 ∂μ := by
      have h := integral_map hT.aemeasurable hc.aestronglyMeasurable (μ := μ)
      rw [hμ] at h
      exact h.symm
    have hle : ∫ p, p.2 ^ 2 ∂μ ≤ ∫ p, 2 * ((Ops.relu (p.1 + p.2) - Ops.relu p.1) ^ 2 +
        (Ops.relu (-p.1 + -p.2) - Ops.relu (-p.1)) ^ 2) ∂μ :=
      integral_mono hint ((hgi.add hgT).const_mul 2) fun p => relu_pair_sq p.1 p.2
    rw [integral_const_mul, integral_add hgi hgT, e] at hle
    exact ⟨by linarith, by
      rw [one_pow, one_mul]
      exact integral_mono hgi hint fun p => relu_change_sq_le p.1 p.2⟩
  · rw [meanSquare_eq, meanSquare_eq, meanSquare_eq, ← add_div, ← mul_div_assoc]
    refine div_le_div_of_nonneg_right ?_ (Nat.cast_nonneg n)
    rw [← Finset.sum_add_distrib, Finset.mul_sum]
    exact Finset.sum_le_sum fun i _ => relu_pair_sq (x i) (d i)
  · refine (meanSquare_le_mul _ (fun i => Ops.relu (x i + d i) - Ops.relu (x i)) 1 fun i => ?_).trans_eq (one_mul _)
    show (if 0 ≤ x i ∧ 0 ≤ x i + d i then d i else 0) ^ 2 ≤ 1 * (Ops.relu (x i + d i) - Ops.relu (x i)) ^ 2
    split_ifs with h
    · rw [relu_real, relu_real, max_eq_left h.2, max_eq_left h.1, add_sub_cancel_left, one_mul]
    · rw [zero_pow two_ne_zero, one_mul]
      exact sq_nonneg _

theorem act_relu_change_scaling_holds : act_relu_change_scaling := by
  intro N δ _
  obtain ⟨-, -, -, hμ, hn⟩ := act_relu_change_identity_holds
  refine ⟨fun μ hs hint hd => ?_, fun ρ n x d hd hρ => ?_⟩
  · rw [one_mul δ, ← hd]
    exact hμ μ hs hint
  · obtain ⟨-, ha, hu⟩ := hn n x d
    rw [one_mul δ, ← hd]
    exact ⟨hρ.trans ha, hu⟩

/-- Mean value theorem, lower side: a derivative at least c on [-R, R] moves f by at least c |a - b| there. -/
private lemma le_abs_sub_of_deriv {f f' : ℝ → ℝ} {c R : ℝ} (hf : ∀ y, HasDerivAt f (f' y) y)
    (hc : ∀ y, |y| ≤ R → c ≤ f' y) {a b : ℝ} (ha : |a| ≤ R) (hb : |b| ≤ R) : c * |a - b| ≤ |f a - f b| := by
  have key : ∀ a b : ℝ, |a| ≤ R → |b| ≤ R → b ≤ a → c * (a - b) ≤ f a - f b := fun a b ha hb hab => by
    refine (convex_Icc (-R) R).mul_sub_le_image_sub_of_le_deriv
      (fun y _ => (hf y).continuousAt.continuousWithinAt)
      (fun y _ => (hf y).differentiableAt.differentiableWithinAt) (fun y hy => ?_) b (abs_le.mp hb) a (abs_le.mp ha)
      hab
    rw [interior_Icc] at hy
    rw [(hf y).deriv]
    exact hc y (abs_le.mpr ⟨hy.1.le, hy.2.le⟩)
  rcases le_total b a with h | h
  · rw [abs_of_nonneg (sub_nonneg.mpr h)]
    exact (key a b ha hb h).trans (le_abs_self _)
  · rw [abs_sub_comm a b, abs_sub_comm (f a), abs_of_nonneg (sub_nonneg.mpr h)]
    exact (key b a hb ha h).trans (le_abs_self _)

private lemma tanh_monotone : Monotone Real.tanh :=
  monotone_of_deriv_nonneg (fun x => (hasDerivAt_tanh' x).differentiableAt) fun x => by
    rw [(hasDerivAt_tanh' x).deriv]
    nlinarith [Real.tanh_sq_lt_one x]

/-- tanh' = 1 - tanh² is at least its value at R on [-R, R]. -/
private lemma tanh_deriv_ge {R y : ℝ} (hy : |y| ≤ R) : 1 - Real.tanh R ^ 2 ≤ 1 - Real.tanh y ^ 2 := by
  have h := pow_le_pow_left₀ (tanh_nonneg' (abs_nonneg y)) (tanh_monotone hy) 2
  rw [← abs_tanh_eq, sq_abs] at h
  linarith

/-- σ' = σ (1 - σ) is at least its value at R on [-R, R]: it is even and decreases on [0, ∞), where σ ≥ 1/2. -/
private lemma sigmoid_deriv_ge {R y : ℝ} (hy : |y| ≤ R) :
    Real.sigmoid R * (1 - Real.sigmoid R) ≤ Real.sigmoid y * (1 - Real.sigmoid y) := by
  have e : Real.sigmoid y * (1 - Real.sigmoid y) = Real.sigmoid |y| * (1 - Real.sigmoid |y|) := by
    rcases le_total 0 y with h | h
    · rw [abs_of_nonneg h]
    · rw [abs_of_nonpos h, Real.sigmoid_neg]
      ring
  have hm := Real.sigmoid_monotone hy
  have hh := Real.sigmoid_monotone (abs_nonneg y)
  rw [Real.sigmoid_zero] at hh
  rw [e]
  nlinarith [mul_nonneg (sub_nonneg.2 hm) (by linarith : (0 : ℝ) ≤ Real.sigmoid R + Real.sigmoid |y| - 1)]

private lemma sigmoid_change_le (a b : ℝ) : |Ops.sigmoid a - Ops.sigmoid b| ≤ 1 / 4 * |a - b| := by
  simp only [sigmoid_real]
  exact abs_sub_le_of_deriv Real.hasDerivAt_sigmoid (f' := fun y => Real.sigmoid y * (1 - Real.sigmoid y))
    (fun y => by
      have h0 := Real.sigmoid_pos y
      have h1 := Real.sigmoid_lt_one y
      rw [abs_of_nonneg (by nlinarith)]
      nlinarith [sq_nonneg (Real.sigmoid y - 1 / 2)]) a b

/-- A lower bound c |a - b| ≤ |f a - f b| (c ≥ 0) on [-R, R] bounds ms(f(x + d) - f(x)) below by c² times the mean
    square of the change on the entries that stay in the range. -/
private lemma meanSquare_change_ge {f : ℝ → ℝ} {c R : ℝ} (hc : 0 ≤ c)
    (h : ∀ a b, |a| ≤ R → |b| ≤ R → c * |a - b| ≤ |f a - f b|) (n : ℕ) (x d : Fin n → ℝ) :
    c ^ 2 * Ops.meanSquare n (fun i => if |x i| ≤ R ∧ |x i + d i| ≤ R then d i else 0)
      ≤ Ops.meanSquare n (fun i => f (x i + d i) - f (x i)) :=
  mul_meanSquare_le _ _ _ fun i => by
    split_ifs with hi
    · have := pow_le_pow_left₀ (mul_nonneg hc (abs_nonneg _)) (h _ _ hi.2 hi.1) 2
      rwa [mul_pow, sq_abs, sq_abs, add_sub_cancel_left] at this
    · rw [zero_pow two_ne_zero, mul_zero]
      exact sq_nonneg _

theorem act_saturating_change_identity_holds : act_saturating_change_identity := by
  have htanh : ∀ a b : ℝ, |Ops.tanhAct a - Ops.tanhAct b| ≤ 1 * |a - b| := fun a b => by
    simpa using abs_tanh_sub_le a b
  have tlo : ∀ R a b : ℝ, |a| ≤ R → |b| ≤ R →
      (1 - Ops.tanhAct R ^ 2) * |a - b| ≤ |Ops.tanhAct a - Ops.tanhAct b| := fun R a b ha hb =>
    le_abs_sub_of_deriv hasDerivAt_tanh' (fun y hy => tanh_deriv_ge hy) ha hb
  have slo : ∀ R a b : ℝ, |a| ≤ R → |b| ≤ R →
      Ops.sigmoid R * (1 - Ops.sigmoid R) * |a - b| ≤ |Ops.sigmoid a - Ops.sigmoid b| := fun R a b ha hb => by
    simp only [sigmoid_real]
    exact le_abs_sub_of_deriv Real.hasDerivAt_sigmoid (fun y hy => sigmoid_deriv_ge hy) ha hb
  have tpos : ∀ R : ℝ, 0 < 1 - Ops.tanhAct R ^ 2 := fun R => by
    simp only [tanhAct_real]
    linarith [Real.tanh_sq_lt_one R]
  have spos : ∀ R : ℝ, 0 < Ops.sigmoid R * (1 - Ops.sigmoid R) := fun R => by
    simp only [sigmoid_real]
    exact mul_pos (Real.sigmoid_pos R) (sub_pos.mpr (Real.sigmoid_lt_one R))
  exact ⟨fun R => ⟨tpos R, spos R⟩, fun a b => ⟨htanh a b, sigmoid_change_le a b⟩,
    fun R a b ha hb => ⟨tlo R a b ha hb, slo R a b ha hb⟩, fun n R x d =>
      ⟨meanSquare_change_ge (f := Ops.tanhAct) (tpos R).le (tlo R) n x d,
        meanSquare_change_le (f := Ops.tanhAct) htanh n x d,
        meanSquare_change_ge (f := Ops.sigmoid) (spos R).le (slo R) n x d,
        meanSquare_change_le (f := Ops.sigmoid) sigmoid_change_le n x d⟩⟩

theorem act_saturating_change_scaling_holds : act_saturating_change_scaling := by
  intro N δ R ρ n x d _ hd hρ
  obtain ⟨-, -, -, h⟩ := act_saturating_change_identity_holds
  obtain ⟨t1, t2, s1, s2⟩ := h n R x d
  rw [one_mul δ, ← hd]
  exact ⟨(mul_assoc _ _ _).le.trans ((mul_le_mul_of_nonneg_left hρ (sq_nonneg _)).trans t1), t2,
    (mul_assoc _ _ _).le.trans ((mul_le_mul_of_nonneg_left hρ (sq_nonneg _)).trans s1), s2⟩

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
  unfold act_exp_forward_identity
  simp only [exp_real]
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
  simp only [exp_real]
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

/-! ### exp on a nonpositive input (`assumptions.nonpositive_input`): exp ≤ 1 and 1-Lipschitz there -/

lemma exp_le_one_of_nonpos {z : ℝ} (hz : z ≤ 0) : Real.exp z ≤ 1 :=
  (Real.exp_le_exp.mpr hz).trans_eq Real.exp_zero

/-- exp is 1-Lipschitz on `(−∞, 0]`: `exp' = exp ≤ 1` there. -/
lemma abs_exp_sub_exp_le_of_nonpos {a b : ℝ} (ha : a ≤ 0) (hb : b ≤ 0) :
    |Real.exp a - Real.exp b| ≤ |a - b| := by
  wlog hab : b ≤ a generalizing a b
  · rw [abs_sub_comm, abs_sub_comm a]
    exact this hb ha (le_of_not_ge hab)
  have hd := exp_sub_one_le_mul_exp (a - b)
  have e : Real.exp a - Real.exp b = Real.exp b * (Real.exp (a - b) - 1) := by
    rw [mul_sub, ← Real.exp_add, add_sub_cancel, mul_one]
  have hea : Real.exp b * Real.exp (a - b) = Real.exp a := by rw [← Real.exp_add, add_sub_cancel]
  rw [abs_of_nonneg (sub_nonneg.mpr (Real.exp_le_exp.mpr hab)), abs_of_nonneg (sub_nonneg.mpr hab), e]
  calc Real.exp b * (Real.exp (a - b) - 1) ≤ Real.exp b * ((a - b) * Real.exp (a - b)) :=
        mul_le_mul_of_nonneg_left hd (Real.exp_pos b).le
    _ = (a - b) * Real.exp a := by rw [← hea]; ring
    _ ≤ a - b := mul_le_of_le_one_right (sub_nonneg.mpr hab) (exp_le_one_of_nonpos ha)

theorem act_exp_nonpositive_forward_scaling_holds : act_exp_nonpositive_forward_scaling := by
  intro N hN
  simp

theorem act_exp_nonpositive_forward_identity_holds : act_exp_nonpositive_forward_identity := by
  unfold act_exp_nonpositive_forward_identity
  simp only [exp_real]
  refine ⟨fun z hz => ⟨Real.exp_pos z, exp_le_one_of_nonpos hz⟩, fun n M x hn hx hM => ⟨?_, ?_⟩⟩
  · refine half_le_meanSquare_of_meanSquare_le x Real.exp M _ hn (by positivity) hM fun z hz => ?_
    have hs : |z| ≤ Real.sqrt (2 * M + 1) := Real.abs_le_sqrt hz
    exact pow_le_pow_left₀ (Real.exp_pos _).le (Real.exp_le_exp.mpr (by linarith [neg_abs_le z])) 2
  · refine meanSquare_le_one _ fun i => ?_
    show Real.exp (x i) ^ 2 ≤ 1
    have h0 := Real.exp_pos (x i)
    have h1 := exp_le_one_of_nonpos (hx i)
    nlinarith

theorem act_exp_nonpositive_change_scaling_holds : act_exp_nonpositive_change_scaling := by
  intro N δ hN
  simp

theorem act_exp_nonpositive_change_identity_holds : act_exp_nonpositive_change_identity := by
  intro n x d hx
  simp only [exp_real]
  refine (meanSquare_le_mul _ d 1 fun i => ?_).trans_eq (one_mul _)
  have h := abs_exp_sub_exp_le_of_nonpos (hx i).2 (hx i).1
  rw [add_sub_cancel_left] at h
  have := pow_le_pow_left₀ (abs_nonneg _) h 2
  simpa only [one_mul, sq_abs] using this

theorem act_exp_nonpositive_backward_scaling_holds : act_exp_nonpositive_backward_scaling := by
  intro N γ hN
  simp

/-! ### exp on a sub-Gaussian input (in expectation per entry, under the MGF bound at a fixed λ) -/

theorem act_exp_subgaussian_forward_scaling_holds : act_exp_subgaussian_forward_scaling := by
  intro N hN
  simp

theorem act_exp_subgaussian_change_scaling_holds : act_exp_subgaussian_change_scaling := by
  intro N δ hN
  simp

theorem act_exp_subgaussian_backward_scaling_holds : act_exp_subgaussian_backward_scaling := by
  intro N γ hN
  simp

/-- `(e^z)² = e^(2z)`. -/
theorem exp_sq_eq (z : ℝ) : Real.exp z ^ 2 = Real.exp (2 * z) := by
  rw [sq, ← Real.exp_add, two_mul]

/-- Jensen for exp: `e^(t E x) ≤ E e^(tx)`, from the tangent `e^y ≥ e^m (1 + y - m)` at `m = t E x`. -/
theorem exp_mean_le_mgf {Ω : Type*} [MeasurableSpace Ω] (P : Measure Ω) [IsProbabilityMeasure P] (x : Ω → ℝ)
    (t : ℝ) (hx : Integrable x P) (he : Integrable (fun ω => Real.exp (t * x ω)) P) :
    Real.exp (t * ∫ ω, x ω ∂P) ≤ ∫ ω, Real.exp (t * x ω) ∂P := by
  set m := t * ∫ ω, x ω ∂P
  have hc : Integrable (fun ω => t * x ω - m) P := (hx.const_mul t).sub (integrable_const _)
  have hl : Integrable (fun ω => 1 + (t * x ω - m)) P := (integrable_const _).add hc
  have h1 : ∫ ω, Real.exp m * (1 + (t * x ω - m)) ∂P = Real.exp m := by
    rw [integral_const_mul, integral_add (integrable_const _) hc, integral_sub (hx.const_mul t) (integrable_const _),
      integral_const_mul]
    simp [m]
  calc Real.exp m = ∫ ω, Real.exp m * (1 + (t * x ω - m)) ∂P := h1.symm
    _ ≤ _ := integral_mono (hl.const_mul _) he fun ω => by
      calc Real.exp m * (1 + (t * x ω - m)) ≤ Real.exp m * Real.exp (t * x ω - m) :=
            mul_le_mul_of_nonneg_left (by linarith [Real.add_one_le_exp (t * x ω - m)]) (Real.exp_pos m).le
        _ = Real.exp (t * x ω) := by rw [← Real.exp_add]; ring_nf

/-- The forward upper bound from the MGF bound at λ = 2 alone: `E exp(x)² = E e^(2x) ≤ e^(2v)`. -/
theorem act_exp_subgaussian_forward_upper {Ω : Type*} [MeasurableSpace Ω] (P : Measure Ω) (x : Ω → ℝ) (v : ℝ)
    (hm : mgf x P 2 ≤ Real.exp (2 * v)) : ∫ ω, Ops.Scalar.exp (x ω) ^ 2 ∂P ≤ Real.exp (2 * v) := by
  simp only [Ops.exp_real, exp_sq_eq]
  simpa [mgf] using hm

theorem act_exp_subgaussian_forward_identity_holds : act_exp_subgaussian_forward_identity := by
  intro Ω _ P _ x v hx he he' hm hm'
  have hup := act_exp_subgaussian_forward_upper P x v hm
  simp only [Ops.exp_real, exp_sq_eq] at hup ⊢
  refine ⟨?_, exp_mean_le_mgf P x 2 hx he, hup⟩
  have h := (exp_mean_le_mgf P x (-2) hx he').trans (by simpa [mgf] using hm')
  rw [Real.exp_le_exp] at h
  linarith

/-- `|e^a - e^b|² ≤ 2 (a - b)² (e^(2a) + e^(2b))`: the mean value bound with the larger endpoint. -/
theorem exp_sub_exp_sq_le (a b : ℝ) :
    (Real.exp a - Real.exp b) ^ 2 ≤ 2 * (a - b) ^ 2 * (Real.exp (2 * a) + Real.exp (2 * b)) := by
  have hab : Real.exp a * Real.exp (b - a) = Real.exp b := by rw [← Real.exp_add]; ring_nf
  have hba : Real.exp b * Real.exp (a - b) = Real.exp a := by rw [← Real.exp_add]; ring_nf
  have h1 := Real.add_one_le_exp (b - a)
  have h2 := Real.add_one_le_exp (a - b)
  have ea := Real.exp_pos a
  have eb := Real.exp_pos b
  have u : Real.exp a - Real.exp b ≤ (a - b) * Real.exp a := by nlinarith
  have w : Real.exp b - Real.exp a ≤ (b - a) * Real.exp b := by nlinarith
  have habs : |Real.exp a - Real.exp b| ≤ |a - b| * (Real.exp a + Real.exp b) := by
    rcases le_total b a with h | h
    · rw [abs_of_nonneg (sub_nonneg.mpr (Real.exp_le_exp.mpr h)), abs_of_nonneg (sub_nonneg.mpr h)]
      nlinarith
    · rw [abs_of_nonpos (sub_nonpos.mpr (Real.exp_le_exp.mpr h)), abs_of_nonpos (sub_nonpos.mpr h)]
      nlinarith
  have hsq := pow_le_pow_left₀ (abs_nonneg _) habs 2
  rw [sq_abs, mul_pow, sq_abs] at hsq
  rw [← exp_sq_eq, ← exp_sq_eq]
  calc (Real.exp a - Real.exp b) ^ 2 ≤ (a - b) ^ 2 * (Real.exp a + Real.exp b) ^ 2 := hsq
    _ ≤ (a - b) ^ 2 * (2 * (Real.exp a ^ 2 + Real.exp b ^ 2)) :=
        mul_le_mul_of_nonneg_left (by nlinarith [sq_nonneg (Real.exp a - Real.exp b)]) (sq_nonneg _)
    _ = _ := by ring

/-- `(a - b)² ≤ (e^a - e^b)² (e^(-2a) + e^(-2b))`: `|e^a - e^b| ≥ |a - b| e^(min(a, b))`. -/
theorem sq_le_exp_sub_exp_sq (a b : ℝ) :
    (a - b) ^ 2 ≤ (Real.exp a - Real.exp b) ^ 2 * (Real.exp (2 * -a) + Real.exp (2 * -b)) := by
  have key : ∀ a b : ℝ, b ≤ a → (a - b) ^ 2 ≤ (Real.exp a - Real.exp b) ^ 2 * Real.exp (2 * -b) := by
    intro a b h
    have e1 : (Real.exp a - Real.exp b) * Real.exp (-b) = Real.exp (a - b) - 1 := by
      rw [sub_mul, ← Real.exp_add, ← Real.exp_add, add_neg_cancel, Real.exp_zero, ← sub_eq_add_neg]
    rw [← exp_sq_eq, ← mul_pow, e1]
    exact pow_le_pow_left₀ (by linarith) (by linarith [Real.add_one_le_exp (a - b)]) 2
  have ha := mul_nonneg (sq_nonneg (Real.exp a - Real.exp b)) (Real.exp_pos (2 * -a)).le
  have hb := mul_nonneg (sq_nonneg (Real.exp a - Real.exp b)) (Real.exp_pos (2 * -b)).le
  rw [mul_add]
  rcases le_total b a with h | h
  · linarith [key a b h]
  · have := key b a h
    rw [show (b - a) ^ 2 = (a - b) ^ 2 by ring, show (Real.exp b - Real.exp a) ^ 2 = (Real.exp a - Real.exp b) ^ 2
      by ring] at this
    linarith

/-- Cauchy–Schwarz as the engine reads it: `E[d² e^(2y)] ≤ κ e^(4v) E d²` when `E d⁴ ≤ κ² (E d²)²` and
    `E e^(4y) ≤ e^(8v)`. -/
theorem sq_mul_exp_le {Ω : Type*} [MeasurableSpace Ω] (P : Measure Ω) [IsProbabilityMeasure P] (y d : Ω → ℝ)
    (v κ : ℝ) (hy : AEMeasurable y P) (hd : AEMeasurable d P) (hd4 : Integrable (fun ω => d ω ^ 4) P)
    (he : Integrable (fun ω => Real.exp (4 * y ω)) P) (hm : ∫ ω, Real.exp (4 * y ω) ∂P ≤ Real.exp (8 * v))
    (hκ : 0 ≤ κ) (hk : ∫ ω, d ω ^ 4 ∂P ≤ κ ^ 2 * (∫ ω, d ω ^ 2 ∂P) ^ 2) :
    Integrable (fun ω => d ω ^ 2 * Real.exp (2 * y ω)) P ∧
      ∫ ω, d ω ^ 2 * Real.exp (2 * y ω) ∂P ≤ κ * Real.exp (4 * v) * ∫ ω, d ω ^ 2 ∂P := by
  have hpt : ∀ t ω, 2 * t * (d ω ^ 2 * Real.exp (2 * y ω)) ≤ t ^ 2 * d ω ^ 4 + Real.exp (4 * y ω) := fun t ω => by
    have : Real.exp (4 * y ω) = Real.exp (2 * y ω) ^ 2 := by rw [exp_sq_eq]; ring_nf
    rw [this]; nlinarith [sq_nonneg (t * d ω ^ 2 - Real.exp (2 * y ω))]
  have hmeas : AEStronglyMeasurable (fun ω => d ω ^ 2 * Real.exp (2 * y ω)) P :=
    ((hd.pow_const 2).mul (Real.measurable_exp.comp_aemeasurable (hy.const_mul 2))).aestronglyMeasurable
  have hint : Integrable (fun ω => d ω ^ 2 * Real.exp (2 * y ω)) P := by
    refine Integrable.mono' ((hd4.add he).div_const 2) hmeas (ae_of_all _ fun ω => ?_)
    rw [Real.norm_eq_abs, abs_of_nonneg (by positivity)]
    show _ ≤ (d ω ^ 4 + Real.exp (4 * y ω)) / 2
    have := hpt 1 ω
    simp only [one_pow, one_mul, mul_one] at this
    linarith
  refine ⟨hint, ?_⟩
  set m := ∫ ω, d ω ^ 2 ∂P
  set B := ∫ ω, Real.exp (4 * y ω) ∂P
  set E := ∫ ω, d ω ^ 2 * Real.exp (2 * y ω) ∂P
  have hm0 : 0 ≤ m := integral_nonneg fun ω => sq_nonneg _
  have hE : ∀ t, 2 * t * E ≤ t ^ 2 * ∫ ω, d ω ^ 4 ∂P + B := fun t => by
    have := integral_mono (hint.const_mul (2 * t)) ((hd4.const_mul (t ^ 2)).add he) (hpt t)
    rw [integral_const_mul] at this
    have h2 : ∫ ω, (t ^ 2 * d ω ^ 4 + Real.exp (4 * y ω)) ∂P = t ^ 2 * ∫ ω, d ω ^ 4 ∂P + B := by
      rw [integral_add (hd4.const_mul _) he, integral_const_mul]
    exact this.trans_eq h2
  have hA0 : 0 ≤ ∫ ω, d ω ^ 4 ∂P := integral_nonneg fun ω => by positivity
  have h8 : 0 < Real.exp (4 * v) := Real.exp_pos _
  have h88 : Real.exp (8 * v) = Real.exp (4 * v) ^ 2 := by rw [exp_sq_eq]; ring_nf
  rcases (mul_nonneg hκ hm0).eq_or_lt with h0 | hpos
  · -- κ m = 0: E d⁴ = 0, so E ≤ B / (2t) for every t > 0
    have hA : ∫ ω, d ω ^ 4 ∂P = 0 := le_antisymm (by rw [← mul_pow, ← h0] at hk; simpa using hk) hA0
    rw [show κ * Real.exp (4 * v) * m = 0 by rw [mul_right_comm, ← h0, zero_mul]]
    have hB : 0 ≤ B := integral_nonneg fun ω => (Real.exp_pos _).le
    refine le_of_forall_pos_le_add fun ε hε => ?_
    have := hE ((B + 1) / ε)
    rw [hA, mul_zero, zero_add] at this
    have ht : 0 < (B + 1) / ε := by positivity
    rw [zero_add]
    by_contra hc
    push Not at hc
    have : 2 * ((B + 1) / ε) * ε < 2 * ((B + 1) / ε) * E := by nlinarith
    rw [show 2 * ((B + 1) / ε) * ε = 2 * (B + 1) by field_simp] at this
    linarith
  · have hκ0 : κ ≠ 0 := fun h => by simp [h] at hpos
    have hm1 : m ≠ 0 := fun h => by simp [h] at hpos
    have ht : 0 < Real.exp (4 * v) / (κ * m) := div_pos h8 hpos
    have := hE (Real.exp (4 * v) / (κ * m))
    have hle : (Real.exp (4 * v) / (κ * m)) ^ 2 * ∫ ω, d ω ^ 4 ∂P ≤ Real.exp (4 * v) ^ 2 := by
      calc (Real.exp (4 * v) / (κ * m)) ^ 2 * ∫ ω, d ω ^ 4 ∂P
          ≤ (Real.exp (4 * v) / (κ * m)) ^ 2 * (κ ^ 2 * m ^ 2) := mul_le_mul_of_nonneg_left hk (by positivity)
        _ = Real.exp (4 * v) ^ 2 := by rw [div_pow, mul_pow]; field_simp
    have h2 : 2 * (Real.exp (4 * v) / (κ * m)) * E ≤ 2 * Real.exp (4 * v) ^ 2 := by linarith
    have h3 : 2 * Real.exp (4 * v) * E ≤ 2 * Real.exp (4 * v) * (Real.exp (4 * v) * (κ * m)) := by
      calc 2 * Real.exp (4 * v) * E = 2 * (Real.exp (4 * v) / (κ * m)) * E * (κ * m) := by field_simp
        _ ≤ 2 * Real.exp (4 * v) ^ 2 * (κ * m) := mul_le_mul_of_nonneg_right (by linarith) hpos.le
        _ = _ := by ring
    have := le_of_mul_le_mul_left h3 (by positivity)
    linarith [mul_comm κ (Real.exp (4 * v)), mul_assoc κ (Real.exp (4 * v)) m, mul_assoc (Real.exp (4 * v)) κ m]

/-- The change's upper bound from the MGF bound at λ = 4 alone (input and changed input) and the kurtosis:
    `E (exp(x + d) - exp x)² ≤ 4 κ e^(4v) E d²`, the left side integrable. -/
theorem act_exp_subgaussian_change_upper {Ω : Type*} [MeasurableSpace Ω] (P : Measure Ω) [IsProbabilityMeasure P]
    (x d : Ω → ℝ) (v κ : ℝ) (hx : AEMeasurable x P) (hd : AEMeasurable d P)
    (hd4 : Integrable (fun ω => d ω ^ 4) P) (hex : Integrable (fun ω => Real.exp (4 * x ω)) P)
    (hexd : Integrable (fun ω => Real.exp (4 * (x ω + d ω))) P) (hmx : mgf x P 4 ≤ Real.exp (8 * v))
    (hmxd : mgf (fun ω => x ω + d ω) P 4 ≤ Real.exp (8 * v)) (hκ : 0 ≤ κ)
    (hk : ∫ ω, d ω ^ 4 ∂P ≤ κ ^ 2 * (∫ ω, d ω ^ 2 ∂P) ^ 2) :
    Integrable (fun ω => (Ops.Scalar.exp (x ω + d ω) - Ops.Scalar.exp (x ω)) ^ 2) P ∧
      ∫ ω, (Ops.Scalar.exp (x ω + d ω) - Ops.Scalar.exp (x ω)) ^ 2 ∂P
        ≤ 4 * κ * Real.exp (4 * v) * ∫ ω, d ω ^ 2 ∂P := by
  have h1 := sq_mul_exp_le P x d v κ hx hd hd4 hex (by simpa [mgf] using hmx) hκ hk
  have h2 := sq_mul_exp_le P (fun ω => x ω + d ω) d v κ (hx.add hd) hd hd4 hexd (by simpa [mgf] using hmxd) hκ hk
  simp only [Ops.exp_real]
  have hpt : ∀ ω, (Real.exp (x ω + d ω) - Real.exp (x ω)) ^ 2
      ≤ 2 * (d ω ^ 2 * Real.exp (2 * x ω)) + 2 * (d ω ^ 2 * Real.exp (2 * (x ω + d ω))) := fun ω => by
    have := exp_sub_exp_sq_le (x ω + d ω) (x ω)
    rw [add_sub_cancel_left] at this
    linarith
  have hdom : Integrable (fun ω => 2 * (d ω ^ 2 * Real.exp (2 * x ω))
      + 2 * (d ω ^ 2 * Real.exp (2 * (x ω + d ω)))) P := (h1.1.const_mul 2).add (h2.1.const_mul 2)
  have hint : Integrable (fun ω => (Real.exp (x ω + d ω) - Real.exp (x ω)) ^ 2) P := by
    refine Integrable.mono' hdom ?_ (ae_of_all _ fun ω => ?_)
    · exact (((Real.measurable_exp.comp_aemeasurable (hx.add hd)).sub
        (Real.measurable_exp.comp_aemeasurable hx)).pow_const 2).aestronglyMeasurable
    · rw [Real.norm_eq_abs, abs_of_nonneg (sq_nonneg _)]
      exact hpt ω
  refine ⟨hint, (integral_mono hint hdom hpt).trans ?_⟩
  rw [integral_add (h1.1.const_mul 2) (h2.1.const_mul 2), integral_const_mul, integral_const_mul]
  linarith [h1.2, h2.2]

theorem act_exp_subgaussian_change_identity_holds : act_exp_subgaussian_change_identity := by
  intro Ω _ P _ x d v κ hx hd hd4 hex hexd hex' hexd' hmx hmxd hmx' hmxd' hκ hk
  have hup := act_exp_subgaussian_change_upper P x d v κ hx hd hd4 hex hexd hmx hmxd hκ hk
  have e4 : ∀ z : ℝ, Real.exp (4 * -z) = Real.exp (-4 * z) := fun z => by ring_nf
  have h3 := sq_mul_exp_le P (fun ω => -x ω) d v κ hx.neg hd hd4 (by simpa only [e4] using hex')
    (by simpa only [mgf, e4] using hmx') hκ hk
  have h4 := sq_mul_exp_le P (fun ω => -(x ω + d ω)) d v κ (hx.add hd).neg hd hd4
    (by simpa only [e4] using hexd') (by simpa only [mgf, e4] using hmxd') hκ hk
  simp only [Ops.exp_real] at hup ⊢
  obtain ⟨hint, hle⟩ := hup
  refine ⟨hint, hle, ?_⟩
  -- lower: 2 t d² ≤ t² D² + d² (e^(-2x) + e^(-2(x+d))) for t ≥ 0, from d² ≤ D² (e^(-2x) + e^(-2(x+d)))
  set A := ∫ ω, (Real.exp (x ω + d ω) - Real.exp (x ω)) ^ 2 ∂P
  set m := ∫ ω, d ω ^ 2 ∂P
  have hlow : ∀ t ω, 2 * t * d ω ^ 2 ≤ t ^ 2 * (Real.exp (x ω + d ω) - Real.exp (x ω)) ^ 2
      + (d ω ^ 2 * Real.exp (2 * -x ω) + d ω ^ 2 * Real.exp (2 * -(x ω + d ω))) := fun t ω => by
    have hle := sq_le_exp_sub_exp_sq (x ω + d ω) (x ω)
    rw [add_sub_cancel_left] at hle
    set D := (Real.exp (x ω + d ω) - Real.exp (x ω)) ^ 2
    set S := Real.exp (2 * -(x ω + d ω)) + Real.exp (2 * -x ω)
    have hS : 0 < S := by positivity
    have h0 : 0 ≤ S * (t ^ 2 * D + d ω ^ 2 * S - 2 * t * d ω ^ 2) := by
      nlinarith [mul_le_mul_of_nonneg_left hle (sq_nonneg t), mul_nonneg (sq_nonneg (d ω)) (sq_nonneg (t - S))]
    have := (mul_nonneg_iff_of_pos_left hS).mp h0
    simp only [S] at this
    linarith
  have hT : ∀ t, 0 ≤ t → 2 * t * m ≤ t ^ 2 * A + 2 * (κ * Real.exp (4 * v)) * m := fun t ht => by
    have hD : Integrable (fun ω => t ^ 2 * (Real.exp (x ω + d ω) - Real.exp (x ω)) ^ 2) P := hint.const_mul _
    have hB : Integrable (fun ω => d ω ^ 2 * Real.exp (2 * -x ω) + d ω ^ 2 * Real.exp (2 * -(x ω + d ω))) P :=
      h3.1.add h4.1
    have hg : Integrable (fun ω => t ^ 2 * (Real.exp (x ω + d ω) - Real.exp (x ω)) ^ 2
        + (d ω ^ 2 * Real.exp (2 * -x ω) + d ω ^ 2 * Real.exp (2 * -(x ω + d ω)))) P := hD.add hB
    have h0 : (0 : Ω → ℝ) ≤ᵐ[P] fun ω => 2 * t * d ω ^ 2 := ae_of_all _ fun ω => by
      simp only [Pi.zero_apply]
      positivity
    have hmono := integral_mono_of_nonneg h0 hg (ae_of_all _ (hlow t))
    rw [integral_const_mul, integral_add hD hB, integral_add h3.1 h4.1, integral_const_mul] at hmono
    linarith [h3.2, h4.2]
  have hA : 0 ≤ A := integral_nonneg fun ω => sq_nonneg _
  have hm : 0 ≤ m := integral_nonneg fun ω => sq_nonneg _
  rw [show 2 * κ * Real.exp (4 * v) * A = 2 * (κ * Real.exp (4 * v)) * A by ring]
  rcases (mul_nonneg hκ (Real.exp_pos (4 * v)).le).eq_or_lt with h0 | hpos
  · -- κ = 0: 2 t m ≤ t² A for every t ≥ 0, so m ≤ 0 (t = m / (A + 1))
    rw [← h0, mul_zero, zero_mul]
    by_contra hc
    push Not at hc
    have ht : 0 < m / (A + 1) := by positivity
    have h := hT (m / (A + 1)) ht.le
    rw [← h0, mul_zero, zero_mul, add_zero] at h
    have h' : 2 * m ≤ m / (A + 1) * A := le_of_mul_le_mul_left (by nlinarith) ht
    have : m / (A + 1) * A < m := by
      rw [div_mul_eq_mul_div, div_lt_iff₀ (by linarith)]
      nlinarith
    linarith
  · have h := hT (2 * (κ * Real.exp (4 * v))) (by positivity)
    exact le_of_mul_le_mul_left (by nlinarith) (by positivity : 0 < 2 * (κ * Real.exp (4 * v)))

/-- The backward map's exact moment and upper bound from the MGF bound at λ = 2 alone:
    `E expVjp(g, x)² = E g² E exp(x)² ≤ e^(2v) E g²` for a square-integrable `g` independent of `x`. -/
theorem act_exp_subgaussian_backward_upper {Ω : Type*} [MeasurableSpace Ω] (P : Measure Ω) [IsProbabilityMeasure P]
    (g x : Ω → ℝ) (v : ℝ) (hgx : IndepFun g x P) (hg : MemLp g 2 P) (hx : AEMeasurable x P)
    (hm : mgf x P 2 ≤ Real.exp (2 * v)) :
    ∫ ω, Ops.expVjp (g ω) (x ω) ^ 2 ∂P = (∫ ω, g ω ^ 2 ∂P) * ∫ ω, Ops.Scalar.exp (x ω) ^ 2 ∂P ∧
      ∫ ω, Ops.expVjp (g ω) (x ω) ^ 2 ∂P ≤ Real.exp (2 * v) * ∫ ω, g ω ^ 2 ∂P := by
  have hind : IndepFun (fun ω => g ω ^ 2) (fun ω => Ops.Scalar.exp (x ω) ^ 2) P :=
    hgx.comp (φ := fun y => y ^ 2) (ψ := fun y => Real.exp y ^ 2) (measurable_id.pow_const 2)
      (Real.measurable_exp.pow_const 2)
  have heq : ∫ ω, Ops.expVjp (g ω) (x ω) ^ 2 ∂P = (∫ ω, g ω ^ 2 ∂P) * ∫ ω, Ops.Scalar.exp (x ω) ^ 2 ∂P := by
    simp only [Ops.expVjp_real, mul_pow]
    exact hind.integral_fun_mul_eq_mul_integral
      (hg.aestronglyMeasurable.aemeasurable.pow_const 2).aestronglyMeasurable
      ((Real.measurable_exp.comp_aemeasurable hx).pow_const 2).aestronglyMeasurable
  have hg0 : 0 ≤ ∫ ω, g ω ^ 2 ∂P := integral_nonneg fun ω => sq_nonneg _
  refine ⟨heq, ?_⟩
  rw [heq, mul_comm]
  exact mul_le_mul_of_nonneg_right (act_exp_subgaussian_forward_upper P x v hm) hg0

theorem act_exp_subgaussian_backward_identity_holds : act_exp_subgaussian_backward_identity := by
  intro Ω _ P _ g x v hgx hg hxi he he' hm hm'
  obtain ⟨heq, hup⟩ := act_exp_subgaussian_backward_upper P g x v hgx hg hxi.aemeasurable hm
  obtain ⟨hmean, hlo, -⟩ := act_exp_subgaussian_forward_identity_holds P x v hxi he he' hm hm'
  have hg0 : 0 ≤ ∫ ω, g ω ^ 2 ∂P := integral_nonneg fun ω => sq_nonneg _
  refine ⟨heq, hmean, ?_, hup⟩
  rw [heq, mul_comm]
  exact mul_le_mul_of_nonneg_left hlo hg0

/-- `E exp(x)² ≥ e^(−2√(2M + 1)) / 2` for `E x² ≤ M`: `exp(x)² ≥ e^(−2√(2M + 1)) (1 − x² / (2M + 1))` pointwise (the
    right side is `≤ 0` past `|x| = √(2M + 1)`), integrated. -/
lemma half_le_integral_exp_sq {Ω : Type*} [MeasurableSpace Ω] (P : Measure Ω) [IsProbabilityMeasure P] (x : Ω → ℝ)
    (M : ℝ) (hE : Integrable (fun ω => Real.exp (x ω) ^ 2) P) (hx2 : Integrable (fun ω => x ω ^ 2) P)
    (hM : ∫ ω, x ω ^ 2 ∂P ≤ M) :
    Real.exp (-Real.sqrt (2 * M + 1)) ^ 2 / 2 ≤ ∫ ω, Real.exp (x ω) ^ 2 ∂P := by
  set s := Real.sqrt (2 * M + 1)
  have hc : 0 < 2 * M + 1 := by linarith [(integral_nonneg fun ω => sq_nonneg (x ω) : 0 ≤ ∫ ω, x ω ^ 2 ∂P)]
  have hpt : ∀ ω, Real.exp (-s) ^ 2 * (1 - x ω ^ 2 / (2 * M + 1)) ≤ Real.exp (x ω) ^ 2 := fun ω => by
    rcases le_or_gt (x ω ^ 2) (2 * M + 1) with h | h
    · have hs : |x ω| ≤ s := Real.abs_le_sqrt h
      have he : Real.exp (-s) ^ 2 ≤ Real.exp (x ω) ^ 2 :=
        pow_le_pow_left₀ (Real.exp_pos _).le (Real.exp_le_exp.mpr (by linarith [neg_abs_le (x ω)])) 2
      have h1 : 1 - x ω ^ 2 / (2 * M + 1) ≤ 1 := by
        linarith [div_nonneg (sq_nonneg (x ω)) hc.le]
      exact (mul_le_mul_of_nonneg_left h1 (sq_nonneg _)).trans (by rw [mul_one]; exact he)
    · have h0 : 1 - x ω ^ 2 / (2 * M + 1) < 0 := by
        rw [sub_neg, one_lt_div hc]
        exact h
      exact (mul_nonpos_of_nonneg_of_nonpos (sq_nonneg _) h0.le).trans (sq_nonneg _)
  have hint : Integrable (fun ω => Real.exp (-s) ^ 2 * (1 - x ω ^ 2 / (2 * M + 1))) P :=
    ((integrable_const 1).sub (hx2.div_const _)).const_mul _
  have h := integral_mono hint hE hpt
  have h1 : ∫ _ω, (1 : ℝ) ∂P = 1 := by simp
  rw [integral_const_mul, integral_sub (integrable_const 1) (hx2.div_const _), integral_div, h1] at h
  have hfrac : (∫ ω, x ω ^ 2 ∂P) / (2 * M + 1) ≤ 1 / 2 := by
    rw [div_le_iff₀ hc]
    linarith [(integral_nonneg fun ω => sq_nonneg (x ω) : 0 ≤ ∫ ω, x ω ^ 2 ∂P)]
  nlinarith [sq_nonneg (Real.exp (-s))]

theorem act_exp_nonpositive_backward_identity_holds : act_exp_nonpositive_backward_identity := by
  refine ⟨expVjp_real, fun n dy x hx => ?_, ?_⟩
  · simp only [expVjp_real]
    refine ((meanSquare_mul_bounds 0 1 dy fun i => Real.exp (x i)).2 fun i => ?_).trans_eq (one_mul _)
    show Real.exp (x i) ^ 2 ≤ 1
    have h0 := Real.exp_pos (x i)
    have h1 := exp_le_one_of_nonpos (hx i)
    nlinarith
  intro Ω _ P _ g x M hgx hg hxm hx hx2 hM
  have hb : ∀ ω, Real.exp (x ω) ^ 2 ≤ 1 := fun ω => by
    have h0 := Real.exp_pos (x ω)
    have h1 := exp_le_one_of_nonpos (hx ω)
    nlinarith
  have hE : Integrable (fun ω => Real.exp (x ω) ^ 2) P :=
    (integrable_const (1 : ℝ)).mono' ((Real.measurable_exp.comp_aemeasurable hxm).pow_const 2).aestronglyMeasurable
      (ae_of_all _ fun ω => by
        rw [Real.norm_eq_abs, abs_of_nonneg (sq_nonneg _)]
        exact hb ω)
  -- E e^(2x) ≤ 1 = e^(2 · 0): the sub-Gaussian lemma's exact moment at v = 0
  have hm : mgf x P 2 ≤ Real.exp (2 * 0) := by
    rw [mul_zero, Real.exp_zero, mgf]
    calc ∫ ω, Real.exp (2 * x ω) ∂P ≤ ∫ _ω, (1 : ℝ) ∂P :=
          integral_mono_of_nonneg (ae_of_all _ fun ω => (Real.exp_pos _).le) (integrable_const 1)
            (ae_of_all _ fun ω => by
              show Real.exp (2 * x ω) ≤ 1
              rw [← exp_sq_eq]
              exact hb ω)
      _ = 1 := by simp
  obtain ⟨heq, -⟩ := act_exp_subgaussian_backward_upper P g x 0 hgx hg hxm hm
  have hlo := half_le_integral_exp_sq P x M hE hx2 hM
  have hg0 : 0 ≤ ∫ ω, g ω ^ 2 ∂P := integral_nonneg fun ω => sq_nonneg _
  refine ⟨heq, ?_⟩
  rw [heq]
  simp only [exp_real]
  nlinarith [mul_le_mul_of_nonneg_left hlo hg0]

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

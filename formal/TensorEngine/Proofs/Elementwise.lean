/- Proofs of the generated claim statements of area Elementwise (`TensorEngine/Generated/Elementwise.lean`, generated
   from `tensor_engine/claims/elementwise.py`). One `<claim>_identity_holds` (and `<claim>_scaling_holds`
   when the claim has an exponent reading) per claim; `TensorEngine/Axioms/Elementwise.lean` checks they use no
   `sorry`. -/
import Mathlib.Analysis.Real.Sqrt
import Mathlib.MeasureTheory.Integral.Bochner.Basic
import Mathlib.Probability.Independence.Basic
import Mathlib.Probability.Moments.Basic
import Mathlib.Algebra.BigOperators.Ring.Finset
import TensorEngine.Generated.Elementwise
import TensorEngine.OpsReal.GeluTanh
import TensorEngine.Proofs.ElementwiseBasic
import TensorEngine.Proofs.Gelu.Elementwise
import TensorEngine.Proofs.Norm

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

theorem act_bounded_forward_identity_holds : act_bounded_forward_identity := by
  refine ⟨fun z => ?_, fun z => abs_silu_facts z, Gelu.bounded_forward.1, ?_⟩
  · simpa only [tanhAct_real] using abs_tanh_facts z
  intro n R x hx
  obtain ⟨hg1, hg2⟩ := Gelu.bounded_forward.2 n R x hx
  have hT : ∀ i, |Ops.tanhAct (x i)| ≤ |x i| ∧ |Ops.tanhAct (x i)| ≤ 1 ∧
      |x i| / (1 + |x i|) ≤ |Ops.tanhAct (x i)| := fun i => by
    simpa only [tanhAct_real] using abs_tanh_facts (x i)
  refine ⟨?_, ?_, ?_, ?_, ?_, hg1, hg2⟩
  · simpa using meanSquare_le_mul (fun i => Ops.tanhAct (x i)) x 1
      fun i => by simpa using sq_le_of_abs_le (hT i).1
  · exact meanSquare_le_one _ fun i => by
      simpa using pow_le_pow_left₀ (abs_nonneg _) (hT i).2.1 2
  · have := mul_meanSquare_le (fun i => Ops.tanhAct (x i)) x (1 / (1 + R) ^ 2) fun i => by
      have hR : 0 ≤ R := le_trans (abs_nonneg _) (hx i)
      refine sq_div_le_of (by positivity) (le_trans ?_ (hT i).2.2)
      exact div_le_div_of_nonneg_left (abs_nonneg _) (by positivity) (by linarith [hx i])
    simpa [div_eq_mul_inv, mul_comm] using this
  · simpa using meanSquare_le_mul (fun i => Ops.silu (x i)) x 1
      fun i => by simpa using sq_le_of_abs_le (abs_silu_facts (x i)).1
  · have := mul_meanSquare_le (fun i => Ops.silu (x i)) x (1 / (1 + Real.exp R) ^ 2) fun i => by
      refine sq_div_le_of (by positivity) (le_trans ?_ (abs_silu_facts (x i)).2)
      exact div_le_div_of_nonneg_left (abs_nonneg _) (by positivity)
        (by linarith [Real.exp_le_exp.mpr (hx i)])
    simpa [div_eq_mul_inv, mul_comm] using this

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

theorem act_relu_forward_identity_holds : act_relu_forward_identity := by
  refine ⟨fun c z hc => ?_, gaussian_relu_sq⟩
  simp only [relu_real]
  rw [mul_max_of_nonneg _ _ hc, mul_zero]

/-! ### Backward maps of the activations -/

theorem act_backward_adjoint_identity_holds : act_backward_adjoint_identity := by
  intro n dy x v
  refine ⟨?_, ?_, ?_, Gelu.backward_adjoint n dy x v, ?_⟩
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

theorem act_backward_scaling_holds : act_backward_scaling := by
  intro N γ hN
  simp only [rpow_sq_eq hN]
  congr 2; ring

theorem act_backward_identity_holds : act_backward_identity := by
  intro n dy x
  refine ⟨?_, ?_, ?_, ?_, Gelu.backward n dy x⟩
  · simpa using meanSquare_le_mul (fun i => Ops.reluVjp (dy i) (x i)) dy 1 fun i => by
      simp only [reluVjp_real]
      split_ifs <;> nlinarith [sq_nonneg (dy i)]
  · simpa using meanSquare_le_mul (fun i => Ops.tanhVjp (dy i) (x i)) dy 1 fun i => by
      simp only [tanhVjp_real]
      have h := Real.tanh_sq_lt_one (x i)   -- tanh^2 < 1
      have h0 := sq_nonneg (Real.tanh (x i))
      nlinarith [sq_nonneg (dy i), mul_nonneg (sq_nonneg (dy i)) h0, mul_nonneg (sq_nonneg (dy i)) (sq_nonneg (Real.tanh (x i) ^ 2))]
  · refine meanSquare_le_mul (fun i => Ops.sigmoidVjp (dy i) (x i)) dy ((1 / 4) ^ 2) fun i => ?_
    simp only [sigmoidVjp_real]
    have h0 := Real.sigmoid_pos (x i)
    have h1 := Real.sigmoid_lt_one (x i)
    have hq0 : 0 ≤ (1 - Real.sigmoid (x i)) * Real.sigmoid (x i) := by nlinarith
    have hq1 : (1 - Real.sigmoid (x i)) * Real.sigmoid (x i) ≤ 1 / 4 := by
      nlinarith [sq_nonneg (Real.sigmoid (x i) - 1 / 2)]
    have hsq : ((1 - Real.sigmoid (x i)) * Real.sigmoid (x i)) ^ 2 ≤ (1 / 4) ^ 2 :=
      pow_le_pow_left₀ hq0 hq1 2
    calc (dy i * (1 - Real.sigmoid (x i)) * Real.sigmoid (x i)) ^ 2
        = dy i ^ 2 * ((1 - Real.sigmoid (x i)) * Real.sigmoid (x i)) ^ 2 := by ring
      _ ≤ dy i ^ 2 * (1 / 4) ^ 2 := mul_le_mul_of_nonneg_left hsq (sq_nonneg _)
      _ = (1 / 4) ^ 2 * dy i ^ 2 := by ring
  · refine meanSquare_le_mul (fun i => Ops.siluVjp (dy i) (x i)) dy ((3 / 2) ^ 2) fun i => ?_
    simp only [siluVjp_real]
    have hsq : (Real.sigmoid (x i) * (1 + x i * (1 - Real.sigmoid (x i)))) ^ 2 ≤ (3 / 2) ^ 2 := by
      have := pow_le_pow_left₀ (abs_nonneg _) (silu_deriv_abs_le (x i)) 2
      rwa [sq_abs] at this
    calc (dy i * Real.sigmoid (x i) * (1 + x i * (1 - Real.sigmoid (x i)))) ^ 2
        = dy i ^ 2 * (Real.sigmoid (x i) * (1 + x i * (1 - Real.sigmoid (x i)))) ^ 2 := by ring
      _ ≤ dy i ^ 2 * (3 / 2) ^ 2 := mul_le_mul_of_nonneg_left hsq (sq_nonneg _)
      _ = (3 / 2) ^ 2 * dy i ^ 2 := by ring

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

/-- tanh-approximated GELU is 7/4-Lipschitz: with u = beta (y + kappa y³), f' = (1 + tanh u) / 2 + (y/2)(1 - tanh² u)
    beta (1 + 3 kappa y²), and |y| beta (1 + 3 kappa y²) <= 3 |u|, |u| (1 - tanh² u) <= 1/2. -/
private lemma geluTanh_lipschitz (a b : ℝ) : |Ops.geluTanh a - Ops.geluTanh b| ≤ 7 / 4 * |a - b| := by
  simp only [geluTanh_real]
  set c : ℝ := 7978845608028654 / 10000000000000000 with hc
  set k : ℝ := 44715 / 1000000 with hk
  have hc0 : 0 < c := by rw [hc]; norm_num
  have hk0 : 0 < k := by rw [hk]; norm_num
  refine abs_sub_le_of_deriv (f := fun y => y / 2 * (1 + Real.tanh (c * (y + k * (y * y * y)))))
    (f' := fun y => (1 + Real.tanh (c * (y + k * (y * y * y)))) / 2 +
      y / 2 * ((1 - Real.tanh (c * (y + k * (y * y * y))) ^ 2) * (c * (1 + k * (3 * y ^ 2))))) (fun y => ?_)
    (fun y => ?_) a b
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
  · set u := c * (y + k * (y * y * y)) with hu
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

/-- A Lipschitz constant c of an entrywise map gives ms(f(x + d) - f(x)) <= c^2 ms d. -/
private lemma meanSquare_change_le {f : ℝ → ℝ} {c : ℝ} (h : ∀ a b, |f a - f b| ≤ c * |a - b|) (n : ℕ)
    (x d : Fin n → ℝ) : Ops.meanSquare n (fun i => f (x i + d i) - f (x i)) ≤ c ^ 2 * Ops.meanSquare n d :=
  meanSquare_le_mul _ d (c ^ 2) fun i => by
    have := h (x i + d i) (x i)
    rw [add_sub_cancel_left] at this
    exact abs_sub_sq_le this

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
  have hsilu : ∀ a b : ℝ, |Ops.silu a - Ops.silu b| ≤ 3 / 2 * |a - b| := fun a b => by
    simp only [silu_real]
    exact abs_sub_le_of_deriv (f := fun y => y * Real.sigmoid y)
      (f' := fun y => 1 * Real.sigmoid y + y * (Real.sigmoid y * (1 - Real.sigmoid y)))
      (fun y => (hasDerivAt_id' y).mul (Real.hasDerivAt_sigmoid y))
      (fun y => by
        have e : 1 * Real.sigmoid y + y * (Real.sigmoid y * (1 - Real.sigmoid y))
            = Real.sigmoid y * (1 + y * (1 - Real.sigmoid y)) := by ring
        rw [e]; exact silu_deriv_abs_le y) a b
  have hdecay : ∀ a b : ℝ, |min (Real.exp (-5 * Ops.sigmoid a)) (1 - (1 : ℝ) / 16777216)
      - min (Real.exp (-5 * Ops.sigmoid b)) (1 - (1 : ℝ) / 16777216)| ≤ 5 / 4 * |a - b| := fun a b => by
    refine (abs_min_sub_min_le_max _ _ _ _).trans ?_
    simp only [sub_self, abs_zero]
    exact max_le (decay_lipschitz a b) (by positivity)
  exact ⟨meanSquare_change_le (f := Ops.relu) hrelu n x d, meanSquare_change_le (f := Ops.tanhAct) htanh n x d,
    meanSquare_change_le (f := Ops.sigmoid) hsig n x d, meanSquare_change_le (f := Ops.silu) hsilu n x d,
    by simpa using Gelu.lipschitz n x d,
    meanSquare_change_le (f := id) hid n x d, meanSquare_change_le (f := Ops.relu6) hrelu6 n x d,
    meanSquare_change_le (f := Ops.hardSigmoid) hhs n x d,
    meanSquare_change_le (f := fun a => a * Ops.hardSigmoid a) hardswish_lipschitz n x d,
    meanSquare_change_le (f := Ops.geluTanh) geluTanh_lipschitz n x d,
    meanSquare_change_le (f := Ops.Scalar.sin) hsin n x d,
    meanSquare_change_le
      (f := fun a => min (Real.exp (-5 * Ops.sigmoid a)) (1 - (1 : ℝ) / 16777216)) hdecay n x d⟩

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

theorem gain_forward_identity_holds : gain_forward_identity := by
  intro n lo hi w x
  exact ⟨meanSquare_mul_right x w, fun c => meanSquare_const_mul x c,
    (meanSquare_mul_bounds lo hi x w).1, (meanSquare_mul_bounds lo hi x w).2⟩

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

/-! ### Normalised residual (nGPT) -/

theorem normalized_residual_forward_scaling_holds : normalized_residual_forward_scaling := by
  intro N hN
  simp

theorem normalized_residual_forward_identity_holds : normalized_residual_forward_identity := by
  intro n eps factor step x br heps
  refine ⟨fun i => by simp only [normResidualMix]; ring, ?_⟩
  set h := normResidualMix factor step x br with hh
  have hms := meanSquare_nonneg n h
  have hpos : 0 ≤ meanSquare n h + eps := by linarith
  have hR : Real.sqrt (meanSquare n h + eps) ^ 2 = meanSquare n h + eps := Real.sq_sqrt hpos
  have hout : meanSquare n (normResidual eps factor step x br) = meanSquare n h / (meanSquare n h + eps) := by
    have key : ∀ i, (normResidual eps factor step x br i) ^ 2 = 1 / (meanSquare n h + eps) * h i ^ 2 := by
      intro i
      rw [normResidual, rmsnorm_apply, div_pow, hR]
      ring
    rw [meanSquare_eq n (normResidual eps factor step x br), Finset.sum_congr rfl fun i _ => key i,
      ← Finset.mul_sum, mul_div_assoc, ← meanSquare_eq]
    ring
  refine ⟨hout, ?_⟩
  rw [hout]
  exact div_le_one_of_le₀ (by linarith) hpos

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

/-! ### Backward of the normalised residual (through the RMS norm of area Norm) -/

/-- The RMS norm's derivative (area Norm's `rms_norm_backward_adjoint`) along an affine family `h + t w`. -/
lemma normResidual_hasDerivAt {n : ℕ} (eps : ℝ) (dy h w : Fin n → ℝ) (hR : 0 < meanSquare n h + eps)
    (F : ℝ → Fin n → ℝ) (hF : ∀ t, F t = fun j => h j + t * w j) :
    HasDerivAt (fun t : ℝ => ∑ i, dy i * rmsnorm eps (F t) i) (∑ j, rmsnormVjp eps dy h j * w j) 0 := by
  have h2 := (rms_norm_backward_adjoint_identity_holds n eps (fun _ => 1) dy h w hR).2
  have hfun : (fun t : ℝ => ∑ i, dy i * rmsnorm eps (F t) i)
      = fun t : ℝ => ∑ i, dy i * rmsnorm eps (fun j => h j + t * w j) i := by
    funext t; rw [hF]
  rw [hfun]
  exact h2

theorem normalized_residual_backward_scaling_holds : normalized_residual_backward_scaling := by
  intro N γ κ hN
  simp only [rpow_sq_eq hN, ← Real.rpow_add hN]
  congr 1; ring

theorem normalized_residual_backward_identity_holds : normalized_residual_backward_identity := by
  intro n eps factor hi step x br dy vx vb vs hR
  set h := normResidualMix factor step x br with hh
  refine ⟨?_, ?_, ?_, ?_, ?_⟩
  · have key := normResidual_hasDerivAt eps dy h (fun j => (1 - factor * step j) * vx j) hR
      (fun t => normResidualMix factor step (fun j => x j + t * vx j) br) fun t => by
        funext j; simp only [normResidualMix, hh]; ring
    refine key.congr_deriv (Finset.sum_congr rfl fun i _ => by simp only [normResidualVjpX]; ring)
  · have key := normResidual_hasDerivAt eps dy h (fun j => (factor * step j) * vb j) hR
      (fun t => normResidualMix factor step x (fun j => br j + t * vb j)) fun t => by
        funext j; simp only [normResidualMix, hh]; ring
    refine key.congr_deriv (Finset.sum_congr rfl fun i _ => by simp only [normResidualVjpBranch]; ring)
  · have key := normResidual_hasDerivAt eps dy h (fun j => (factor * (br j - x j)) * vs j) hR
      (fun t => normResidualMix factor (fun j => step j + t * vs j) x br) fun t => by
        funext j; simp only [normResidualMix, hh]; ring
    refine key.congr_deriv (Finset.sum_congr rfl fun i _ => by simp only [normResidualVjpStep]; ring)
  · exact meanSquare_mul_right (fun i => rmsnormVjp eps dy h i) (fun i => factor * step i)
  · intro hbound
    exact (meanSquare_mul_bounds (-1) hi (fun i => rmsnormVjp eps dy h i) (fun i => factor * step i)).2 hbound

/-! ### reshape, permute, slice -/

theorem reshape_forward_scaling_holds : reshape_forward_scaling := by
  intro N ξ hN
  simp only [rpow_sq_eq hN]
  congr 2; ring

theorem reshape_forward_identity_holds : reshape_forward_identity := by
  intro m n σ x
  constructor
  · intro hσ
    rw [nat_mul_meanSquare, nat_mul_meanSquare]
    simp only [reindex]
    calc ∑ i, x (σ i) ^ 2 = ∑ j ∈ Finset.univ.image σ, x j ^ 2 := by
          rw [Finset.sum_image (fun a _ b _ h => hσ h)]
      _ ≤ ∑ j, x j ^ 2 := Finset.sum_le_sum_of_subset_of_nonneg (Finset.subset_univ _)
          fun j _ _ => sq_nonneg _
  · intro hσ
    have hmn : m = n := by
      have := Fintype.card_congr (Equiv.ofBijective σ hσ)
      simpa using this
    subst hmn
    rw [meanSquare_eq, meanSquare_eq]
    simp only [reindex]
    rw [hσ.sum_comp (fun j => x j ^ 2)]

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

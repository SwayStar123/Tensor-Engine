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
import TensorEngine.Proofs.Common
import TensorEngine.Proofs.Norm
import TensorEngine.Proofs.Gelu.Elementwise

open MeasureTheory ProbabilityTheory

namespace TensorEngine

open Ops

/-! ### Mean squares of entrywise-bounded vectors -/

lemma meanSquare_le_mul {n : ℕ} (f g : Fin n → ℝ) (a : ℝ) (h : ∀ i, f i ^ 2 ≤ a * g i ^ 2) :
    meanSquare n f ≤ a * meanSquare n g := by
  rw [meanSquare_eq, meanSquare_eq, ← mul_div_assoc]
  exact div_le_div_of_nonneg_right
    (by rw [Finset.mul_sum]; exact Finset.sum_le_sum fun i _ => h i) (Nat.cast_nonneg n)

lemma mul_meanSquare_le {n : ℕ} (f g : Fin n → ℝ) (a : ℝ) (h : ∀ i, a * g i ^ 2 ≤ f i ^ 2) :
    a * meanSquare n g ≤ meanSquare n f := by
  rw [meanSquare_eq, meanSquare_eq, ← mul_div_assoc]
  exact div_le_div_of_nonneg_right
    (by rw [Finset.mul_sum]; exact Finset.sum_le_sum fun i _ => h i) (Nat.cast_nonneg n)

lemma meanSquare_le_one {n : ℕ} (f : Fin n → ℝ) (h : ∀ i, f i ^ 2 ≤ 1) : meanSquare n f ≤ 1 := by
  rw [meanSquare_eq]
  refine div_le_one_of_le₀ ?_ (Nat.cast_nonneg n)
  calc ∑ i, f i ^ 2 ≤ ∑ _i : Fin n, (1 : ℝ) := Finset.sum_le_sum fun i _ => h i
    _ = n := by simp

lemma le_meanSquare {n : ℕ} (f : Fin n → ℝ) (c : ℝ) (hn : 0 < n) (h : ∀ i, c ≤ f i ^ 2) :
    c ≤ meanSquare n f := by
  rw [meanSquare_eq, le_div_iff₀ (Nat.cast_pos.mpr hn)]
  calc c * n = ∑ _i : Fin n, c := by simp [mul_comm]
    _ ≤ ∑ i, f i ^ 2 := Finset.sum_le_sum fun i _ => h i

/-! ### tanh, sigmoid, SiLU: derivatives and pointwise bounds -/

lemma hasDerivAt_tanh' (x : ℝ) : HasDerivAt Real.tanh (1 - Real.tanh x ^ 2) x := by
  have h := (Real.hasDerivAt_sinh x).div (Real.hasDerivAt_cosh x) (Real.cosh_pos x).ne'
  have hfun : Real.tanh = fun x => Real.sinh x / Real.cosh x := funext Real.tanh_eq_sinh_div_cosh
  rw [hfun]
  refine h.congr_deriv ?_
  have hc : Real.cosh x ≠ 0 := (Real.cosh_pos x).ne'
  beta_reduce
  field_simp

lemma tanh_nonneg' {z : ℝ} (hz : 0 ≤ z) : 0 ≤ Real.tanh z := by
  rw [Real.tanh_eq]
  refine div_nonneg (sub_nonneg.mpr (Real.exp_le_exp.mpr (by linarith))) (by positivity)

lemma tanh_le_self {z : ℝ} (hz : 0 ≤ z) : Real.tanh z ≤ z := by
  have hmono : Monotone (fun z : ℝ => z - Real.tanh z) := by
    refine monotone_of_deriv_nonneg ?_ fun x => ?_
    · exact differentiable_id.sub fun x => (hasDerivAt_tanh' x).differentiableAt
    · have hd : HasDerivAt (fun z : ℝ => z - Real.tanh z) (1 - (1 - Real.tanh x ^ 2)) x :=
        (hasDerivAt_id' x).sub (hasDerivAt_tanh' x)
      rw [hd.deriv]
      nlinarith [sq_nonneg (Real.tanh x)]
  simpa using hmono hz

lemma self_div_le_tanh {z : ℝ} (hz : 0 ≤ z) : z / (1 + z) ≤ Real.tanh z := by
  rw [Real.tanh_eq]
  set a := Real.exp z with ha
  set b := Real.exp (-z) with hb
  have hab : a * b = 1 := by rw [ha, hb, ← Real.exp_add]; simp
  have hbpos : 0 < b := Real.exp_pos _
  have hapos : 0 < a := Real.exp_pos _
  have h2 : 2 * z + 1 ≤ a * a := by
    have := Real.add_one_le_exp (2 * z)
    rwa [show Real.exp (2 * z) = a * a by rw [ha, ← Real.exp_add]; ring_nf] at this
  rw [div_le_div_iff₀ (by linarith) (by positivity)]
  nlinarith [mul_le_mul_of_nonneg_left h2 hbpos.le, hab]

lemma abs_tanh_eq (z : ℝ) : |Real.tanh z| = Real.tanh |z| := by
  rcases le_total 0 z with h | h
  · rw [abs_of_nonneg h, abs_of_nonneg (tanh_nonneg' h)]
  · have h2 : Real.tanh z ≤ 0 := by
      have := tanh_nonneg' (neg_nonneg.mpr h)
      rw [Real.tanh_neg] at this
      linarith
    rw [abs_of_nonpos h, abs_of_nonpos h2, Real.tanh_neg]

lemma sigmoid_ge (z : ℝ) : 1 / (1 + Real.exp |z|) ≤ Real.sigmoid z := by
  rw [Real.sigmoid_def, ← one_div]
  exact one_div_le_one_div_of_le (by positivity)
    (by linarith [Real.exp_le_exp.mpr (neg_le_abs z)])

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

lemma silu_deriv_abs_le (x : ℝ) : |Real.sigmoid x * (1 + x * (1 - Real.sigmoid x))| ≤ 3 / 2 := by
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


/-! ### Forward bounds of tanh, SiLU, sigmoid -/

lemma sq_le_of_abs_le {a b : ℝ} (h : |a| ≤ |b|) : a ^ 2 ≤ b ^ 2 := by
  simpa [sq_abs] using pow_le_pow_left₀ (abs_nonneg a) h 2

/-- If `|b| ≤ R` and `|b| / (1 + R) ≤ |a|` then `b² / (1 + R)² ≤ a²`. -/
lemma sq_div_le_of {a b D : ℝ} (hD : 0 < D) (h : |b| / D ≤ |a|) : 1 / D ^ 2 * b ^ 2 ≤ a ^ 2 := by
  have := pow_le_pow_left₀ (div_nonneg (abs_nonneg b) hD.le) h 2
  rw [div_pow, sq_abs, sq_abs] at this
  calc 1 / D ^ 2 * b ^ 2 = b ^ 2 / D ^ 2 := by ring
    _ ≤ a ^ 2 := this

lemma abs_tanh_facts (z : ℝ) : |Real.tanh z| ≤ |z| ∧ |Real.tanh z| ≤ 1 ∧ |z| / (1 + |z|) ≤ |Real.tanh z| := by
  rw [abs_tanh_eq]
  exact ⟨tanh_le_self (abs_nonneg z), (Real.tanh_lt_one |z|).le, self_div_le_tanh (abs_nonneg z)⟩

lemma abs_silu_facts (z : ℝ) : |Ops.silu z| ≤ |z| ∧ |z| / (1 + Real.exp |z|) ≤ |Ops.silu z| := by
  rw [silu_real, abs_mul, abs_of_pos (Real.sigmoid_pos z)]
  refine ⟨mul_le_of_le_one_right (abs_nonneg z) (Real.sigmoid_le_one z), ?_⟩
  rw [div_eq_mul_one_div]
  exact mul_le_mul_of_nonneg_left (sigmoid_ge z) (abs_nonneg z)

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

lemma hardSigmoid_bounds (z : ℝ) : 0 ≤ Ops.hardSigmoid z ∧ Ops.hardSigmoid z ≤ 1 := by
  simp only [hardSigmoid_real]
  exact ⟨le_min (le_max_right _ _) zero_le_one, min_le_right _ _⟩

lemma hardSigmoid_add_neg (z : ℝ) : Ops.hardSigmoid z + Ops.hardSigmoid (-z) = 1 := by
  simp only [hardSigmoid_real, min_def, max_def]
  split_ifs
  all_goals norm_num at *
  all_goals linarith

lemma measurable_hardSigmoid : Measurable (Ops.hardSigmoid : ℝ → ℝ) := by
  simp only [funext hardSigmoid_real]
  fun_prop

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

theorem integral_sq_gaussianReal_zero (v : NNReal) : ∫ z, z ^ 2 ∂(gaussianReal 0 v) = v := by
  have h := variance_eq_integral (μ := gaussianReal 0 v) (X := fun x : ℝ => x) measurable_id.aemeasurable
  rw [variance_fun_id_gaussianReal, integral_id_gaussianReal] at h
  simpa using h.symm

lemma measurable_relu : Measurable (Ops.relu : ℝ → ℝ) := by
  simp only [funext relu_real]
  exact measurable_id.max measurable_const

lemma relu_sq_add (z : ℝ) : (Ops.relu z) ^ 2 + (Ops.relu (-z)) ^ 2 = z ^ 2 := by
  simp only [relu_real]
  rcases le_total 0 z with h | h
  · simp [max_eq_left h, max_eq_right (neg_nonpos.mpr h)]
  · simp [max_eq_right h, max_eq_left (neg_nonneg.mpr h)]

theorem gaussian_relu_sq (v : NNReal) : ∫ z, (Ops.relu z) ^ 2 ∂(gaussianReal 0 v) = (v : ℝ) * (1 / 2) := by
  set μ := gaussianReal 0 v with hμ
  have hsq : Integrable (fun z : ℝ => z ^ 2) μ := (memLp_id_gaussianReal (μ := 0) (v := v) 2).integrable_sq
  have hrel : Integrable (fun z : ℝ => (Ops.relu z) ^ 2) μ := by
    refine hsq.mono' (measurable_relu.pow_const 2).aestronglyMeasurable (Filter.Eventually.of_forall fun z => ?_)
    rw [Real.norm_eq_abs, abs_of_nonneg (sq_nonneg _)]
    nlinarith [relu_sq_add z, sq_nonneg (Ops.relu (-z))]
  have hnegint : Integrable (fun z : ℝ => (Ops.relu (-z)) ^ 2) μ := by
    refine hsq.mono' ((measurable_relu.comp measurable_neg).pow_const 2).aestronglyMeasurable
      (Filter.Eventually.of_forall fun z => ?_)
    rw [Real.norm_eq_abs, abs_of_nonneg (sq_nonneg _)]
    nlinarith [relu_sq_add z, sq_nonneg (Ops.relu z)]
  have hneg : ∫ z, (Ops.relu (-z)) ^ 2 ∂μ = ∫ z, (Ops.relu z) ^ 2 ∂μ := by
    have := integral_map (μ := μ) (φ := fun z : ℝ => -z) (f := fun z : ℝ => (Ops.relu z) ^ 2)
      measurable_neg.aemeasurable (measurable_relu.pow_const 2).aestronglyMeasurable
    rw [hμ, gaussianReal_map_neg] at this
    simpa using this.symm
  have hsum : ∫ z, ((Ops.relu z) ^ 2 + (Ops.relu (-z)) ^ 2) ∂μ = v := by
    simp_rw [relu_sq_add]
    exact integral_sq_gaussianReal_zero v
  rw [integral_add hrel hnegint, hneg] at hsum
  linarith

theorem act_relu_forward_scaling_holds : act_relu_forward_scaling := by
  intro N ξ hN
  simp only [rpow_sq_eq hN]
  congr 2; ring

theorem act_relu_forward_identity_holds : act_relu_forward_identity := by
  refine ⟨fun c z hc => ?_, gaussian_relu_sq⟩
  simp only [relu_real]
  rw [mul_max_of_nonneg _ _ hc, mul_zero]


/-! ### Backward maps of the activations -/

/-- Directional derivative of `t ↦ Σ_i dy_i φ(x_i + t v_i)` at 0, for a function with derivative `φ'`. -/
lemma hasDerivAt_pairing {n : ℕ} (dy x v : Fin n → ℝ) (φ φ' : ℝ → ℝ) (h : ∀ y, HasDerivAt φ (φ' y) y) :
    HasDerivAt (fun t : ℝ => ∑ i, dy i * φ (x i + t * v i)) (∑ i, (dy i * φ' (x i)) * v i) 0 := by
  have hterm : ∀ i, HasDerivAt (fun t : ℝ => dy i * φ (x i + t * v i)) ((dy i * φ' (x i)) * v i) 0 := by
    intro i
    have hin : HasDerivAt (fun t : ℝ => x i + t * v i) (v i) 0 := by
      simpa using ((hasDerivAt_id (0 : ℝ)).mul_const (v i)).const_add (x i)
    have hcomp := ((h (x i + 0 * v i)).comp (0 : ℝ) hin).const_mul (dy i)
    simpa [mul_assoc] using hcomp
  exact HasDerivAt.fun_sum (u := Finset.univ) fun i _ => hterm i

lemma hasDerivAt_relu_term (dy x v : ℝ) (hx : x ≠ 0) :
    HasDerivAt (fun t : ℝ => dy * Ops.relu (x + t * v)) (Ops.reluVjp dy x * v) 0 := by
  have hcont : ContinuousAt (fun t : ℝ => x + t * v) 0 := by fun_prop
  have hin : HasDerivAt (fun t : ℝ => x + t * v) v 0 := by
    simpa using ((hasDerivAt_id (0 : ℝ)).mul_const v).const_add x
  rcases lt_or_gt_of_ne hx with h | h
  · -- x < 0: relu vanishes near t = 0
    have hev : ∀ᶠ t in nhds (0 : ℝ), x + t * v < 0 :=
      hcont.eventually_lt continuousAt_const (by simpa using h)
    have h0 : HasDerivAt (fun _ : ℝ => (0 : ℝ)) 0 0 := hasDerivAt_const _ _
    refine (h0.congr_of_eventuallyEq ?_).congr_deriv ?_
    · filter_upwards [hev] with t ht
      simp [relu_real, max_eq_right ht.le]
    · simp [reluVjp_real, not_lt.mpr h.le]
  · -- x > 0: relu is the identity near t = 0
    have hev : ∀ᶠ t in nhds (0 : ℝ), 0 < x + t * v :=
      continuousAt_const.eventually_lt hcont (by simpa using h)
    refine ((hin.const_mul dy).congr_of_eventuallyEq ?_).congr_deriv ?_
    · filter_upwards [hev] with t ht
      simp [relu_real, max_eq_left ht.le]
    · simp [reluVjp_real, h]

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

lemma abs_sub_le_of_deriv {f f' : ℝ → ℝ} {C : ℝ} (hf : ∀ y, HasDerivAt f (f' y) y) (hb : ∀ y, |f' y| ≤ C)
    (a b : ℝ) : |f a - f b| ≤ C * |a - b| := by
  have := Convex.norm_image_sub_le_of_norm_deriv_le (f := f) (C := C) (s := Set.univ) (x := b) (y := a)
    (fun y _ => (hf y).differentiableAt) (fun y _ => by rw [(hf y).deriv]; simpa using hb y) convex_univ
    (Set.mem_univ _) (Set.mem_univ _)
  simpa [Real.norm_eq_abs] using this

lemma abs_sub_sq_le {a b c : ℝ} (h : |a| ≤ c * |b|) : a ^ 2 ≤ c ^ 2 * b ^ 2 := by
  have := pow_le_pow_left₀ (abs_nonneg a) h 2
  rwa [mul_pow, sq_abs, sq_abs] at this

theorem act_lipschitz_scaling_holds : act_lipschitz_scaling := by
  intro N δ hN
  simp only [rpow_sq_eq hN]
  congr 2; ring

theorem act_lipschitz_identity_holds : act_lipschitz_identity := by
  intro n x d
  have hrelu : ∀ a b : ℝ, |Ops.relu a - Ops.relu b| ≤ 1 * |a - b| := fun a b => by
    simpa using abs_max_sub_max_le_abs a b 0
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
  have step : ∀ (c : ℝ) (f : ℝ → ℝ) (i : Fin n), (∀ a b, |f a - f b| ≤ c * |a - b|) →
      (f (x i + d i) - f (x i)) ^ 2 ≤ c ^ 2 * d i ^ 2 := fun c f i h => by
    have := h (x i + d i) (x i)
    rw [add_sub_cancel_left] at this
    exact abs_sub_sq_le this
  refine ⟨?_, ?_, ?_, ?_, Gelu.lipschitz n x d⟩
  · simpa using meanSquare_le_mul (fun i => Ops.relu (x i + d i) - Ops.relu (x i)) d 1
      fun i => by simpa using step 1 Ops.relu i hrelu
  · simpa using meanSquare_le_mul (fun i => Ops.tanhAct (x i + d i) - Ops.tanhAct (x i)) d 1
      fun i => by simpa using step 1 Ops.tanhAct i htanh
  · exact meanSquare_le_mul (fun i => Ops.sigmoid (x i + d i) - Ops.sigmoid (x i)) d ((1 / 4) ^ 2)
      fun i => step (1 / 4) Ops.sigmoid i hsig
  · exact meanSquare_le_mul (fun i => Ops.silu (x i + d i) - Ops.silu (x i)) d ((3 / 2) ^ 2)
      fun i => step (3 / 2) Ops.silu i hsilu

/-! ### Affine pairings: derivative of `t ↦ Σ_i f_i(t)` for `f_i(t) = c0_i + c1_i t` -/

lemma hasDerivAt_affine_sum {n : ℕ} (f : Fin n → ℝ → ℝ) (c0 c1 : Fin n → ℝ)
    (hf : ∀ i t, f i t = c0 i + c1 i * t) :
    HasDerivAt (fun t : ℝ => ∑ i, f i t) (∑ i, c1 i) 0 := by
  have hfun : (fun t : ℝ => ∑ i, f i t) = fun t => ∑ i, c0 i + (∑ i, c1 i) * t := by
    funext t
    simp_rw [hf]
    rw [Finset.sum_add_distrib, Finset.sum_mul]
  rw [hfun]
  simpa using ((hasDerivAt_id (0 : ℝ)).const_mul (∑ i, c1 i)).const_add (∑ i, c0 i)

/-! ### mul -/

lemma indep_sq_integral {Ω : Type*} [MeasureSpace Ω] [IsProbabilityMeasure (volume : Measure Ω)]
    (X Y : Ω → ℝ) (hX : MemLp X 2) (hY : MemLp Y 2) (hind : IndepFun X Y) :
    ∫ ω, (X ω * Y ω) ^ 2 = (∫ ω, (X ω) ^ 2) * ∫ ω, (Y ω) ^ 2 := by
  have h := (hind.comp (φ := fun x : ℝ => x ^ 2) (ψ := fun y : ℝ => y ^ 2) (by fun_prop) (by fun_prop))
  have h2 := h.integral_fun_mul_eq_mul_integral hX.integrable_sq.aestronglyMeasurable
    hY.integrable_sq.aestronglyMeasurable
  simp only [Function.comp_def] at h2
  rw [← h2]
  exact integral_congr_ae (Filter.Eventually.of_forall fun ω => by ring)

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

lemma meanSquare_add3_le {n : ℕ} (p q r : Fin n → ℝ) :
    meanSquare n (fun i => p i + q i + r i) ≤ 3 * (meanSquare n p + meanSquare n q + meanSquare n r) := by
  simp only [meanSquare_eq]
  rw [← add_div, ← add_div, ← mul_div_assoc]
  refine div_le_div_of_nonneg_right ?_ (Nat.cast_nonneg n)
  rw [← Finset.sum_add_distrib, ← Finset.sum_add_distrib, Finset.mul_sum]
  exact Finset.sum_le_sum fun i _ => by nlinarith [sq_nonneg (p i - q i), sq_nonneg (q i - r i), sq_nonneg (p i - r i)]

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

lemma meanSquare_add_le {n : ℕ} (x y : Fin n → ℝ) :
    meanSquare n (fun i => x i + y i) ≤ 2 * (meanSquare n x + meanSquare n y) := by
  simp only [meanSquare_eq]
  rw [← add_div, ← mul_div_assoc]
  refine div_le_div_of_nonneg_right ?_ (Nat.cast_nonneg n)
  rw [← Finset.sum_add_distrib, Finset.mul_sum]
  exact Finset.sum_le_sum fun i _ => by nlinarith [sq_nonneg (x i - y i)]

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

/-- Independence with one factor mean zero gives orthogonality, E[XY] = E[X] E[Y] = 0 (the hypothesis of the
    weakened `add_forward` / `lerp_forward`). -/
lemma Elementwise.orth_of_indepFun {Ω : Type*} [MeasureSpace Ω] [IsProbabilityMeasure (volume : Measure Ω)]
    {X Y : Ω → ℝ} (hX : MemLp X 2) (hY : MemLp Y 2) (hind : IndepFun X Y) (hmean : ∫ ω, X ω = 0) :
    ∫ ω, X ω * Y ω = 0 := by
  rw [hind.integral_fun_mul_eq_mul_integral hX.aestronglyMeasurable hY.aestronglyMeasurable, hmean, zero_mul]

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

lemma meanSquare_mul_right {n : ℕ} (a w : Fin n → ℝ) :
    meanSquare n (fun i => a i * w i) = (∑ i, w i ^ 2 * a i ^ 2) / n := by
  rw [meanSquare_eq]
  congr 1
  exact Finset.sum_congr rfl fun i _ => by ring

lemma meanSquare_mul_bounds {n : ℕ} (lo hi : ℝ) (a w : Fin n → ℝ) :
    ((∀ i, lo ≤ w i ^ 2) → lo * meanSquare n a ≤ meanSquare n (fun i => a i * w i)) ∧
    ((∀ i, w i ^ 2 ≤ hi) → meanSquare n (fun i => a i * w i) ≤ hi * meanSquare n a) := by
  constructor
  · intro h
    exact mul_meanSquare_le _ _ lo fun i => by
      nlinarith [mul_le_mul_of_nonneg_right (h i) (sq_nonneg (a i))]
  · intro h
    exact meanSquare_le_mul _ _ hi fun i => by
      nlinarith [mul_le_mul_of_nonneg_right (h i) (sq_nonneg (a i))]

lemma meanSquare_const_mul {n : ℕ} (a : Fin n → ℝ) (c : ℝ) :
    meanSquare n (fun i => a i * c) = c ^ 2 * meanSquare n a := by
  rw [meanSquare_eq, meanSquare_eq, ← mul_div_assoc, Finset.mul_sum]
  congr 1
  exact Finset.sum_congr rfl fun i _ => by ring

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

lemma hasDerivAt_affine_sum2 {K n : ℕ} (f : Fin K → Fin n → ℝ → ℝ) (c0 c1 : Fin K → Fin n → ℝ)
    (hf : ∀ c j t, f c j t = c0 c j + c1 c j * t) :
    HasDerivAt (fun t : ℝ => ∑ c, ∑ j, f c j t) (∑ c, ∑ j, c1 c j) 0 :=
  HasDerivAt.fun_sum (u := Finset.univ) fun c _ => hasDerivAt_affine_sum (f c) (c0 c) (c1 c) (hf c)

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

/-- Independent mean-zero terms are pairwise orthogonal: E[W_i W_j] = E[W_i] E[W_j] = 0 for i ≠ j. -/
lemma Elementwise.orth_of_iIndepFun {Ω : Type*} [MeasureSpace Ω] [IsProbabilityMeasure (volume : Measure Ω)]
    {n : ℕ} (W : Fin n → Ω → ℝ) (hL2 : ∀ j, MemLp (W j) 2) (hind : iIndepFun W)
    (hmean : ∀ j, ∫ ω, W j ω = 0) : ∀ i j, i ≠ j → ∫ ω, W i ω * W j ω = 0 := fun i j h => by
  rw [(hind.indepFun h).integral_fun_mul_eq_mul_integral (hL2 i).aestronglyMeasurable
    (hL2 j).aestronglyMeasurable, hmean i, zero_mul]

/-- E[(Σ_j W_j x_j)²] = Σ_j x_j² E[W_j²] for pairwise orthogonal W_j (E[W_i W_j] = 0, i ≠ j). -/
theorem Elementwise.second_moment_weighted_orth {Ω : Type*} [MeasureSpace Ω]
    [IsProbabilityMeasure (volume : Measure Ω)]
    (n : ℕ) (W : Fin n → Ω → ℝ) (x : Fin n → ℝ)
    (hL2 : ∀ j, MemLp (W j) 2) (horth : ∀ i j, i ≠ j → ∫ ω, W i ω * W j ω = 0) :
    ∫ ω, (∑ j, W j ω * x j) ^ 2 = ∑ j, x j ^ 2 * ∫ ω, (W j ω) ^ 2 := by
  have hcross : ∀ i j, ∫ ω, W i ω * W j ω = if i = j then ∫ ω, (W i ω) ^ 2 else 0 := by
    intro i j
    split_ifs with h
    · subst h
      simp [sq]
    · exact horth i j h
  have hint : ∀ i j, Integrable (fun ω => W i ω * W j ω) := fun i j =>
    (hL2 i).integrable_mul (hL2 j)
  calc ∫ ω, (∑ j, W j ω * x j) ^ 2
      = ∫ ω, ∑ i, ∑ j, (W i ω * W j ω) * (x i * x j) := by
        congr 1
        ext ω
        rw [sq, Finset.sum_mul_sum]
        refine Finset.sum_congr rfl fun i _ => Finset.sum_congr rfl fun j _ => ?_
        ring
    _ = ∑ i, ∑ j, (∫ ω, W i ω * W j ω) * (x i * x j) := by
        rw [integral_finsetSum _ fun i _ => integrable_finsetSum _ fun j _ => (hint i j).mul_const _]
        refine Finset.sum_congr rfl fun i _ => ?_
        rw [integral_finsetSum _ fun j _ => (hint i j).mul_const _]
        refine Finset.sum_congr rfl fun j _ => ?_
        exact integral_mul_const _ _
    _ = ∑ j, x j ^ 2 * ∫ ω, (W j ω) ^ 2 := by
        simp only [hcross, ite_mul, zero_mul, Finset.sum_ite_eq, Finset.mem_univ, ite_true]
        refine Finset.sum_congr rfl fun j _ => ?_
        ring

/-- E[(Σ_j p_j (m + ξ_j))²] = (Σ p)² m² + Σ_j p_j² E[ξ_j²] for mean-zero, pairwise uncorrelated ξ_j and
    fixed weights p. -/
theorem Elementwise.mean_plus_noise_weighted_orth {Ω : Type*} [MeasureSpace Ω]
    [IsProbabilityMeasure (volume : Measure Ω)]
    (n : ℕ) (p : Fin n → ℝ) (m : ℝ) (ξ : Fin n → Ω → ℝ)
    (hL2 : ∀ j, MemLp (ξ j) 2) (horth : ∀ i j, i ≠ j → ∫ ω, ξ i ω * ξ j ω = 0)
    (hmean : ∀ j, ∫ ω, ξ j ω = 0) :
    ∫ ω, (∑ j, p j * (m + ξ j ω)) ^ 2 = (∑ j, p j) ^ 2 * m ^ 2 + ∑ j, p j ^ 2 * ∫ ω, (ξ j ω) ^ 2 := by
  set X : Ω → ℝ := fun ω => ∑ j, ξ j ω * p j with hX
  have hnoise : ∫ ω, X ω ^ 2 = ∑ j, p j ^ 2 * ∫ ω, (ξ j ω) ^ 2 :=
    Elementwise.second_moment_weighted_orth n ξ p hL2 horth
  have hXL2 : MemLp X 2 := memLp_finsetSum _ fun j _ => (hL2 j).mul_const (p j)
  have hXint : Integrable X := hXL2.integrable one_le_two
  have hXmean : ∫ ω, X ω = 0 := by
    rw [hX, integral_finsetSum _ fun j _ => ((hL2 j).integrable one_le_two).mul_const _]
    simp [integral_mul_const, hmean]
  have hexpand : ∀ ω, (∑ j, p j * (m + ξ j ω)) ^ 2
      = ((∑ j, p j) * m) ^ 2 + (2 * (∑ j, p j) * m) * X ω + X ω ^ 2 := by
    intro ω
    have : ∑ j, p j * (m + ξ j ω) = (∑ j, p j) * m + X ω := by
      rw [hX, Finset.sum_mul, ← Finset.sum_add_distrib]
      exact Finset.sum_congr rfl fun j _ => by ring
    rw [this]
    ring
  simp_rw [hexpand]
  have hlin : Integrable (fun ω => ((∑ j, p j) * m) ^ 2 + (2 * (∑ j, p j) * m) * X ω) :=
    (integrable_const _).add (hXint.const_mul _)
  rw [integral_add hlin hXL2.integrable_sq, integral_add (integrable_const _) (hXint.const_mul _),
    integral_const, integral_const_mul, hXmean, hnoise]
  simp
  ring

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

/-- (t₁ + … + t₇)² ≤ 7 (t₁² + … + t₇²): 7 Σ tᵢ² − (Σ tᵢ)² = Σ_{i<j} (tᵢ − tⱼ)². -/
lemma sq_sum7_le (t1 t2 t3 t4 t5 t6 t7 : ℝ) :
    (t1 + t2 + t3 + t4 + t5 + t6 + t7) ^ 2
      ≤ 7 * (t1 ^ 2 + t2 ^ 2 + t3 ^ 2 + t4 ^ 2 + t5 ^ 2 + t6 ^ 2 + t7 ^ 2) := by
  nlinarith [sq_nonneg (t1 - t2), sq_nonneg (t1 - t3), sq_nonneg (t1 - t4), sq_nonneg (t1 - t5),
    sq_nonneg (t1 - t6), sq_nonneg (t1 - t7), sq_nonneg (t2 - t3), sq_nonneg (t2 - t4), sq_nonneg (t2 - t5),
    sq_nonneg (t2 - t6), sq_nonneg (t2 - t7), sq_nonneg (t3 - t4), sq_nonneg (t3 - t5), sq_nonneg (t3 - t6),
    sq_nonneg (t3 - t7), sq_nonneg (t4 - t5), sq_nonneg (t4 - t6), sq_nonneg (t4 - t7), sq_nonneg (t5 - t6),
    sq_nonneg (t5 - t7), sq_nonneg (t6 - t7)]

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

lemma nat_mul_meanSquare {m : ℕ} (a : Fin m → ℝ) : (m : ℝ) * meanSquare m a = ∑ i, a i ^ 2 := by
  rw [meanSquare_eq]
  rcases Nat.eq_zero_or_pos m with h | h
  · subst h; simp
  · field_simp

lemma sum_sq_concat {m n : ℕ} (a : Fin m → ℝ) (b : Fin n → ℝ) :
    ∑ i, (Ops.concat2 a b i) ^ 2 = ∑ i, a i ^ 2 + ∑ i, b i ^ 2 := by
  rw [Fin.sum_univ_add]
  simp only [concat2_left, concat2_right]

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

lemma continuous_tanh' : Continuous Real.tanh :=
  continuous_iff_continuousAt.2 fun x => (hasDerivAt_tanh' x).continuousAt

lemma continuous_sigmoid' : Continuous Real.sigmoid :=
  continuous_iff_continuousAt.2 fun x => (Real.hasDerivAt_sigmoid x).continuousAt

lemma sigmoid_eq_tanh (z : ℝ) : Real.sigmoid z = 1 / 2 + Real.tanh (z / 2) / 2 := by
  have ha : 0 < Real.exp (z / 2) := Real.exp_pos _
  have h1 : Real.exp (-z) = (Real.exp (z / 2) ^ 2)⁻¹ := by
    rw [← Real.exp_nat_mul, ← Real.exp_neg]
    congr 1; push_cast; ring
  have h2 : Real.exp (-(z / 2)) = (Real.exp (z / 2))⁻¹ := Real.exp_neg _
  rw [Real.sigmoid_def, Real.tanh_eq, h1, h2]
  field_simp
  ring

theorem integral_odd_gaussian (v : NNReal) (f : ℝ → ℝ) (hf : Measurable f) (hodd : ∀ z, f (-z) = -f z) :
    ∫ z, f z ∂(gaussianReal 0 v) = 0 := by
  have := integral_map (μ := gaussianReal 0 v) (φ := fun z : ℝ => -z) (f := f) measurable_neg.aemeasurable
    hf.aestronglyMeasurable
  rw [gaussianReal_map_neg] at this
  simp only [neg_zero, hodd, integral_neg] at this
  linarith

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

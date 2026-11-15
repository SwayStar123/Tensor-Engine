/- The part of `Proofs/Elementwise.lean` with the lemmas that use neither the proven claims nor the rule model. -/
import Mathlib.Analysis.Real.Sqrt
import Mathlib.MeasureTheory.Integral.Bochner.Basic
import Mathlib.Probability.Independence.Basic
import Mathlib.Probability.Moments.Basic
import Mathlib.Algebra.BigOperators.Ring.Finset
import Mathlib.Analysis.SpecialFunctions.Artanh
import Mathlib.Analysis.SpecialFunctions.Trigonometric.DerivHyp
import Mathlib.Probability.Distributions.Gaussian.Real
import TensorEngine.OpsReal.Elementwise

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

/-- Markov on the mean square: with ms x ≤ M, fewer than half of the entries have x_i^2 > 2M + 1, so a lower bound
    b ≥ 0 on f(z)^2 wherever z^2 ≤ 2M + 1 gives ms (f ∘ x) ≥ b / 2, from the mean square alone. -/
lemma half_le_meanSquare_of_meanSquare_le {n : ℕ} (x : Fin n → ℝ) (f : ℝ → ℝ) (M b : ℝ) (hn : 0 < n)
    (hb : 0 ≤ b) (hM : meanSquare n x ≤ M) (hf : ∀ z, z ^ 2 ≤ 2 * M + 1 → b ≤ f z ^ 2) :
    b / 2 ≤ meanSquare n (fun i => f (x i)) := by
  classical
  have hn' : (0 : ℝ) < n := Nat.cast_pos.mpr hn
  have hM0 : 0 ≤ M := (meanSquare_nonneg n x).trans hM
  rw [meanSquare_eq, div_le_iff₀ hn'] at hM
  rw [meanSquare_eq, le_div_iff₀ hn']
  set S := Finset.univ.filter (fun i : Fin n => 2 * M + 1 < x i ^ 2)
  set T := Finset.univ.filter (fun i : Fin n => ¬ (2 * M + 1 < x i ^ 2))
  have hcard : (S.card : ℝ) + T.card = n := by
    have := Finset.card_filter_add_card_filter_not (s := Finset.univ)
      (fun i : Fin n => 2 * M + 1 < x i ^ 2)
    simp only [Finset.card_univ, Fintype.card_fin] at this
    exact_mod_cast this
  have hS : (S.card : ℝ) * (2 * M + 1) ≤ M * n :=
    calc (S.card : ℝ) * (2 * M + 1) = ∑ _i ∈ S, (2 * M + 1) := by rw [Finset.sum_const, nsmul_eq_mul]
      _ ≤ ∑ i ∈ S, x i ^ 2 := Finset.sum_le_sum fun i hi => (Finset.mem_filter.mp hi).2.le
      _ ≤ ∑ i, x i ^ 2 :=
        Finset.sum_le_sum_of_subset_of_nonneg (Finset.subset_univ _) fun i _ _ => sq_nonneg _
      _ ≤ M * n := hM
  have hT : (n : ℝ) ≤ 2 * T.card := by
    by_contra h
    push_neg at h
    nlinarith [Nat.cast_nonneg (α := ℝ) S.card]
  calc b / 2 * n ≤ b * T.card := by nlinarith
    _ = ∑ _i ∈ T, b := by rw [Finset.sum_const, nsmul_eq_mul, mul_comm]
    _ ≤ ∑ i ∈ T, f (x i) ^ 2 :=
      Finset.sum_le_sum fun i hi => hf _ (not_lt.mp (Finset.mem_filter.mp hi).2)
    _ ≤ ∑ i, f (x i) ^ 2 :=
      Finset.sum_le_sum_of_subset_of_nonneg (Finset.subset_univ _) fun i _ _ => sq_nonneg _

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

lemma tanh_strictMono : StrictMono Real.tanh := fun x y hxy => lt_of_not_ge fun hle => by
  have h := Real.artanh_le_artanh (Real.neg_one_lt_tanh y) (Real.tanh_lt_one x) hle
  rw [Real.artanh_tanh, Real.artanh_tanh] at h
  linarith

lemma abs_mul_le_mul {a b A B : ℝ} (ha : |a| ≤ A) (hb : |b| ≤ B) : |a * b| ≤ A * B := by
  rw [abs_mul]
  exact mul_le_mul ha hb (abs_nonneg _) ((abs_nonneg _).trans ha)

lemma abs_silu_facts (z : ℝ) : |Ops.silu z| ≤ |z| ∧ |z| / (1 + Real.exp |z|) ≤ |Ops.silu z| := by
  rw [silu_real, abs_mul, abs_of_pos (Real.sigmoid_pos z)]
  refine ⟨mul_le_of_le_one_right (abs_nonneg z) (Real.sigmoid_le_one z), ?_⟩
  rw [div_eq_mul_one_div]
  exact mul_le_mul_of_nonneg_left (sigmoid_ge z) (abs_nonneg z)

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

lemma measurable_hardswish : Measurable (Ops.hardswish : ℝ → ℝ) := by
  rw [funext hardswish_eq]
  exact measurable_id.mul measurable_hardSigmoid

lemma abs_relu6_facts (z : ℝ) : |Ops.relu6 z| ≤ |z| ∧ |Ops.relu6 z| ≤ 6 := by
  rw [relu6_real, abs_of_nonneg (le_min (le_max_right _ _) (by norm_num))]
  exact ⟨(min_le_left _ _).trans (max_le (le_abs_self z) (abs_nonneg z)), min_le_right _ _⟩

/-- |hardswish z| = |z| hardsigmoid(z), and 1/2 - |z|/6 ≤ hardsigmoid(z) ≤ 1. -/
lemma abs_hardswish_facts (z : ℝ) : |Ops.hardswish z| ≤ |z| ∧ |z| * (1 / 2 - |z| / 6) ≤ |Ops.hardswish z| := by
  obtain ⟨h0, h1⟩ := hardSigmoid_bounds z
  have hlo : 1 / 2 - |z| / 6 ≤ Ops.hardSigmoid z := by
    rw [hardSigmoid_real]
    exact le_min (le_max_of_le_left (by linarith [neg_abs_le z])) (by linarith [abs_nonneg z])
  rw [hardswish_eq, abs_mul, abs_of_nonneg h0]
  exact ⟨mul_le_of_le_one_right (abs_nonneg z) h1, mul_le_mul_of_nonneg_left hlo (abs_nonneg z)⟩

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

lemma relu_mul_nonneg {ℓ : ℝ} (hℓ : 0 ≤ ℓ) (x : ℝ) : Ops.relu (ℓ * x) = ℓ * Ops.relu x := by
  simp only [Ops.relu_real]
  rcases le_total x 0 with hx | hx
  · rw [max_eq_right (mul_nonpos_of_nonneg_of_nonpos hℓ hx), max_eq_right hx, mul_zero]
  · rw [max_eq_left (mul_nonneg hℓ hx), max_eq_left hx]

lemma relu_pow_four_add (z : ℝ) : Ops.relu z ^ 4 + Ops.relu (-z) ^ 4 = z ^ 4 := by
  simp only [Ops.relu_real]
  rcases le_total 0 z with h | h
  · simp [max_eq_left h, max_eq_right (neg_nonpos.mpr h)]
  · simp [max_eq_right h, max_eq_left (neg_nonneg.mpr h)]
    ring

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

/-! ### Lipschitz bounds of the activations (the forward change) -/

/-- Mean value theorem bound for a function with bounded derivative. -/
lemma abs_sub_le_of_deriv {f f' : ℝ → ℝ} {C : ℝ} (hf : ∀ y, HasDerivAt f (f' y) y) (hb : ∀ y, |f' y| ≤ C)
    (a b : ℝ) : |f a - f b| ≤ C * |a - b| := by
  have := Convex.norm_image_sub_le_of_norm_deriv_le (f := f) (C := C) (s := Set.univ) (x := b) (y := a)
    (fun y _ => (hf y).differentiableAt) (fun y _ => by rw [(hf y).deriv]; simpa using hb y) convex_univ
    (Set.mem_univ _) (Set.mem_univ _)
  simpa [Real.norm_eq_abs] using this

lemma abs_tanh_sub_le (x y : ℝ) : |Real.tanh x - Real.tanh y| ≤ |x - y| := by
  simpa only [one_mul] using abs_sub_le_of_deriv (C := 1) hasDerivAt_tanh' (fun t => by
    rw [abs_of_nonneg (by nlinarith [Real.tanh_sq_lt_one t])]
    nlinarith [sq_nonneg (Real.tanh t)]) x y

/-- `Ops.silu` is 3/2-Lipschitz. -/
lemma silu_lipschitz (x y : ℝ) : |Ops.silu x - Ops.silu y| ≤ 3 / 2 * |x - y| := by
  simp only [Ops.silu_real]
  exact abs_sub_le_of_deriv (f := fun z => z * Real.sigmoid z)
    (f' := fun z => 1 * Real.sigmoid z + z * (Real.sigmoid z * (1 - Real.sigmoid z)))
    (fun z => (hasDerivAt_id' z).mul (Real.hasDerivAt_sigmoid z))
    (fun z => by
      have he : 1 * Real.sigmoid z + z * (Real.sigmoid z * (1 - Real.sigmoid z)) =
          Real.sigmoid z * (1 + z * (1 - Real.sigmoid z)) := by ring
      rw [he]
      exact silu_deriv_abs_le z) x y

lemma abs_sub_sq_le {a b c : ℝ} (h : |a| ≤ c * |b|) : a ^ 2 ≤ c ^ 2 * b ^ 2 := by
  have := pow_le_pow_left₀ (abs_nonneg a) h 2
  rwa [mul_pow, sq_abs, sq_abs] at this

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

lemma meanSquare_add3_le {n : ℕ} (p q r : Fin n → ℝ) :
    meanSquare n (fun i => p i + q i + r i) ≤ 3 * (meanSquare n p + meanSquare n q + meanSquare n r) := by
  simp only [meanSquare_eq]
  rw [← add_div, ← add_div, ← mul_div_assoc]
  refine div_le_div_of_nonneg_right ?_ (Nat.cast_nonneg n)
  rw [← Finset.sum_add_distrib, ← Finset.sum_add_distrib, Finset.mul_sum]
  exact Finset.sum_le_sum fun i _ => by nlinarith [sq_nonneg (p i - q i), sq_nonneg (q i - r i), sq_nonneg (p i - r i)]

/-! ### Sums -/

lemma meanSquare_add_le {n : ℕ} (x y : Fin n → ℝ) :
    meanSquare n (fun i => x i + y i) ≤ 2 * (meanSquare n x + meanSquare n y) := by
  simp only [meanSquare_eq]
  rw [← add_div, ← mul_div_assoc]
  refine div_le_div_of_nonneg_right ?_ (Nat.cast_nonneg n)
  rw [← Finset.sum_add_distrib, Finset.mul_sum]
  exact Finset.sum_le_sum fun i _ => by nlinarith [sq_nonneg (x i - y i)]

/-- Independence with one factor mean zero gives orthogonality, E[XY] = E[X] E[Y] = 0 (the hypothesis of the
    weakened `add_forward` / `lerp_forward`). -/
lemma Elementwise.orth_of_indepFun {Ω : Type*} [MeasureSpace Ω] [IsProbabilityMeasure (volume : Measure Ω)]
    {X Y : Ω → ℝ} (hX : MemLp X 2) (hY : MemLp Y 2) (hind : IndepFun X Y) (hmean : ∫ ω, X ω = 0) :
    ∫ ω, X ω * Y ω = 0 := by
  rw [hind.integral_fun_mul_eq_mul_integral hX.aestronglyMeasurable hY.aestronglyMeasurable, hmean, zero_mul]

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

/-! ### Broadcast parameters and repeated features -/

lemma hasDerivAt_affine_sum2 {K n : ℕ} (f : Fin K → Fin n → ℝ → ℝ) (c0 c1 : Fin K → Fin n → ℝ)
    (hf : ∀ c j t, f c j t = c0 c j + c1 c j * t) :
    HasDerivAt (fun t : ℝ => ∑ c, ∑ j, f c j t) (∑ c, ∑ j, c1 c j) 0 :=
  HasDerivAt.fun_sum (u := Finset.univ) fun c _ => hasDerivAt_affine_sum (f c) (c0 c) (c1 c) (hf c)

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

/-! ### lerp -/

/-- (t₁ + … + t₇)² ≤ 7 (t₁² + … + t₇²): 7 Σ tᵢ² − (Σ tᵢ)² = Σ_{i<j} (tᵢ − tⱼ)². -/
lemma sq_sum7_le (t1 t2 t3 t4 t5 t6 t7 : ℝ) :
    (t1 + t2 + t3 + t4 + t5 + t6 + t7) ^ 2
      ≤ 7 * (t1 ^ 2 + t2 ^ 2 + t3 ^ 2 + t4 ^ 2 + t5 ^ 2 + t6 ^ 2 + t7 ^ 2) := by
  nlinarith [sq_nonneg (t1 - t2), sq_nonneg (t1 - t3), sq_nonneg (t1 - t4), sq_nonneg (t1 - t5),
    sq_nonneg (t1 - t6), sq_nonneg (t1 - t7), sq_nonneg (t2 - t3), sq_nonneg (t2 - t4), sq_nonneg (t2 - t5),
    sq_nonneg (t2 - t6), sq_nonneg (t2 - t7), sq_nonneg (t3 - t4), sq_nonneg (t3 - t5), sq_nonneg (t3 - t6),
    sq_nonneg (t3 - t7), sq_nonneg (t4 - t5), sq_nonneg (t4 - t6), sq_nonneg (t4 - t7), sq_nonneg (t5 - t6),
    sq_nonneg (t5 - t7), sq_nonneg (t6 - t7)]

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

lemma concatSize_eq : ∀ (k : ℕ) (n : Fin k → ℕ), Ops.concatSize k n = ∑ i, n i
  | 0, _ => by simp [Ops.concatSize]
  | k + 1, n => by rw [Ops.concatSize, concatSize_eq k, Fin.sum_univ_castSucc]

lemma sum_sq_concatParts : ∀ (k : ℕ) (n : Fin k → ℕ) (a : (i : Fin k) → Fin (n i) → ℝ),
    ∑ j, Ops.concatParts k n a j ^ 2 = ∑ i, ∑ l, a i l ^ 2
  | 0, n, a => by
    have : IsEmpty (Fin (Ops.concatSize 0 n)) := inferInstanceAs (IsEmpty (Fin 0))
    simp
  | k + 1, n, a => by
    show ∑ j, Ops.concat2 (Ops.concatParts k (fun i => n i.castSucc) fun i => a i.castSucc) (a (Fin.last k)) j ^ 2
      = _
    rw [sum_sq_concat, sum_sq_concatParts k, Fin.sum_univ_castSucc (f := fun i => ∑ l, a i l ^ 2)]

/-- `torch.cat` of k parts: the size-weighted mean square, and the max of the shares n_i ms_i / max_j n_j up to
    the factor k on either side. -/
theorem concatParts_forward (k : ℕ) (n : Fin k → ℕ) (a : (i : Fin k) → Fin (n i) → ℝ) :
    concatSize k n = ∑ i, n i ∧
    (concatSize k n : ℝ) * meanSquare (concatSize k n) (concatParts k n a)
      = ∑ i, (n i : ℝ) * meanSquare (n i) (a i) ∧
    (∀ i, (n i : ℝ) / (Finset.univ.sup n : ℕ) * meanSquare (n i) (a i)
      ≤ k * meanSquare (concatSize k n) (concatParts k n a)) ∧
    (∀ s : ℝ, (∀ i, (n i : ℝ) / (Finset.univ.sup n : ℕ) * meanSquare (n i) (a i) ≤ s) →
      meanSquare (concatSize k n) (concatParts k n a) ≤ k * s) := by
  have hT : (concatSize k n : ℝ) * meanSquare (concatSize k n) (concatParts k n a)
      = ∑ i, (n i : ℝ) * meanSquare (n i) (a i) := by
    rw [nat_mul_meanSquare, sum_sq_concatParts]
    exact Finset.sum_congr rfl fun i _ => (nat_mul_meanSquare (a i)).symm
  have hC0 := meanSquare_nonneg (concatSize k n) (concatParts k n a)
  have hE0 : ∀ i, 0 ≤ (n i : ℝ) * meanSquare (n i) (a i) :=
    fun i => mul_nonneg (Nat.cast_nonneg _) (meanSquare_nonneg _ _)
  have hle : ∀ i, n i ≤ Finset.univ.sup n := fun i => Finset.le_sup (Finset.mem_univ i)
  have hDS : Finset.univ.sup n ≤ concatSize k n := by
    rw [concatSize_eq]
    exact Finset.sup_le fun i _ => Finset.single_le_sum (fun j _ => Nat.zero_le (n j)) (Finset.mem_univ i)
  have hSk : concatSize k n ≤ k * Finset.univ.sup n := by
    rw [concatSize_eq]
    calc ∑ i, n i ≤ ∑ _i : Fin k, Finset.univ.sup n := Finset.sum_le_sum fun i _ => hle i
      _ = k * Finset.univ.sup n := by simp
  have hDSr : ((Finset.univ.sup n : ℕ) : ℝ) ≤ concatSize k n := by exact_mod_cast hDS
  have hSkr : (concatSize k n : ℝ) ≤ k * ((Finset.univ.sup n : ℕ) : ℝ) := by exact_mod_cast hSk
  refine ⟨concatSize_eq k n, hT, fun i => ?_, fun s hs => ?_⟩
  · rw [div_mul_eq_mul_div]
    have hsum : (n i : ℝ) * meanSquare (n i) (a i) ≤ (concatSize k n : ℝ) * meanSquare (concatSize k n) (concatParts k n a) := by
      rw [hT]
      exact Finset.single_le_sum (fun j _ => hE0 j) (Finset.mem_univ i)
    rcases eq_or_lt_of_le (Nat.cast_nonneg (α := ℝ) (Finset.univ.sup n)) with hD | hD
    · rw [← hD, div_zero]
      exact mul_nonneg (Nat.cast_nonneg k) hC0
    · rw [div_le_iff₀ hD]
      calc (n i : ℝ) * meanSquare (n i) (a i)
          ≤ (concatSize k n : ℝ) * meanSquare (concatSize k n) (concatParts k n a) := hsum
        _ ≤ k * ((Finset.univ.sup n : ℕ) : ℝ) * meanSquare (concatSize k n) (concatParts k n a) :=
          mul_le_mul_of_nonneg_right hSkr hC0
        _ = k * meanSquare (concatSize k n) (concatParts k n a) * ((Finset.univ.sup n : ℕ) : ℝ) := by ring
  rcases eq_or_lt_of_le (Nat.cast_nonneg (α := ℝ) (concatSize k n)) with hS0 | hS0
  · have hC : meanSquare (concatSize k n) (concatParts k n a) = 0 := by
      rw [meanSquare_eq, ← hS0, div_zero]
    rw [hC]
    rcases Nat.eq_zero_or_pos k with hk | hk
    · simp [hk]
    · have h0 : 0 ≤ (n ⟨0, hk⟩ : ℝ) / (Finset.univ.sup n : ℕ) * meanSquare (n ⟨0, hk⟩) (a ⟨0, hk⟩) :=
        mul_nonneg (div_nonneg (Nat.cast_nonneg _) (Nat.cast_nonneg _)) (meanSquare_nonneg _ _)
      exact mul_nonneg (Nat.cast_nonneg k) (h0.trans (hs ⟨0, hk⟩))
  have hD : (0 : ℝ) < ((Finset.univ.sup n : ℕ) : ℝ) := by
    by_contra h
    push_neg at h
    nlinarith [Nat.cast_nonneg (α := ℝ) k]
  have hEs : ∀ i, (n i : ℝ) * meanSquare (n i) (a i) ≤ s * ((Finset.univ.sup n : ℕ) : ℝ) := by
    intro i
    have h := hs i
    rwa [div_mul_eq_mul_div, div_le_iff₀ hD] at h
  have hsum : (concatSize k n : ℝ) * meanSquare (concatSize k n) (concatParts k n a)
      ≤ k * (s * ((Finset.univ.sup n : ℕ) : ℝ)) := by
    rw [hT]
    calc ∑ i, (n i : ℝ) * meanSquare (n i) (a i) ≤ ∑ _i : Fin k, s * ((Finset.univ.sup n : ℕ) : ℝ) :=
          Finset.sum_le_sum fun i _ => hEs i
      _ = k * (s * ((Finset.univ.sup n : ℕ) : ℝ)) := by simp
  by_cases hks : 0 ≤ (k : ℝ) * s
  · have h1 : (k : ℝ) * (s * ((Finset.univ.sup n : ℕ) : ℝ)) ≤ k * s * concatSize k n := by
      rw [← mul_assoc]
      exact mul_le_mul_of_nonneg_left hDSr hks
    have h2 : (concatSize k n : ℝ) * meanSquare (concatSize k n) (concatParts k n a)
        ≤ (concatSize k n : ℝ) * (k * s) := by
      rw [mul_comm (concatSize k n : ℝ) ((k : ℝ) * s)]
      exact hsum.trans h1
    exact le_of_mul_le_mul_left h2 hS0
  · push_neg at hks
    have h1 : (k : ℝ) * (s * ((Finset.univ.sup n : ℕ) : ℝ)) < 0 := by
      rw [← mul_assoc]
      exact mul_neg_of_neg_of_pos hks hD
    linarith [mul_nonneg hS0.le hC0]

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

end TensorEngine

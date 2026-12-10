/- Mean of the homogeneous activations under a centred Gaussian: E relu(z) = sqrt(v / (2 pi)), leaky ReLU and |z| as
   linear combinations of relu and z, and the Jensen lower bound (sum_m c_m)^2 <= E ms(sum_m y_m) for writes whose
   coordinate means are at least c_m >= 0. -/
import TensorEngine.OpsReal
import TensorEngine.OpsReal.ElementwiseVjp
import TensorEngine.Proofs.ActLower.AbsMean
import TensorEngine.Proofs.UpdatesBasic

open MeasureTheory ProbabilityTheory

namespace TensorEngine.ActLower

open Ops

lemma measurable_relu : Measurable (Ops.relu : ℝ → ℝ) := by
  have : (Ops.relu : ℝ → ℝ) = fun z => max z 0 := funext relu_real
  rw [this]
  fun_prop

lemma abs_relu_le (z : ℝ) : |Ops.relu z| ≤ |z| := by
  simp only [relu_real]
  rcases le_total z 0 with h | h
  · simp [max_eq_right h]
  · simp [max_eq_left h, abs_of_nonneg h]

/-- E|z| = 2 sqrt(v / (2 pi)) for z ~ N(0, v), every v >= 0. -/
lemma integral_abs_gauss (v : NNReal) :
    ∫ z, |z| ∂(gaussianReal 0 v) = 2 * Real.sqrt (v / (2 * Real.pi)) := by
  by_cases hv : v = 0
  · subst hv
    simp [gaussianReal_zero_var]
  · have h4 : Real.sqrt 4 = 2 := by
      rw [show (4 : ℝ) = 2 ^ 2 by norm_num]
      exact Real.sqrt_sq (by norm_num)
    have : 2 * Real.sqrt (v / (2 * Real.pi)) = Real.sqrt (4 * (v / (2 * Real.pi))) := by
      rw [Real.sqrt_mul (by norm_num), h4]
    rw [Updates.integral_abs_gaussianReal hv, this, ← Real.sqrt_mul (by positivity)]
    congr 1
    field_simp
    ring

lemma integral_relu_gauss (v : NNReal) :
    ∫ z, Ops.relu z ∂(gaussianReal 0 v) = Real.sqrt (v / (2 * Real.pi)) := by
  have h := integral_eq_half_abs v Ops.relu measurable_relu abs_relu_le
    (fun z => by
      simp only [relu_real]
      rcases le_total z 0 with h | h
      · simp [max_eq_right h, max_eq_left (neg_nonneg.mpr h), abs_of_nonpos h]
      · simp [max_eq_left h, max_eq_right (neg_nonpos.mpr h), abs_of_nonneg h])
  rw [h, integral_abs_gauss]
  ring

lemma integral_id_gauss (v : NNReal) : ∫ z, z ∂(gaussianReal 0 v) = 0 := by
  simp

lemma integral_leakyRelu_gauss (v : NNReal) (s : ℝ) :
    ∫ z, Ops.leakyRelu s z ∂(gaussianReal 0 v) = (1 - s) * Real.sqrt (v / (2 * Real.pi)) := by
  have hI : Integrable (fun z : ℝ => z) (gaussianReal 0 v) :=
    (memLp_id_gaussianReal' (μ := 0) (v := v) 1 (by simp)).integrable le_rfl
  have hR : Integrable (fun z : ℝ => Ops.relu z) (gaussianReal 0 v) :=
    (integrable_abs_gauss v).mono' measurable_relu.aestronglyMeasurable
      (Filter.Eventually.of_forall fun z => by rw [Real.norm_eq_abs]; exact abs_relu_le z)
  have hfun : (fun z : ℝ => Ops.leakyRelu s z) = fun z => (1 - s) * Ops.relu z + s * z := by
    ext z
    simp only [leakyRelu_real, relu_real]
    split_ifs with h
    · simp [max_eq_left h.le]; ring
    · simp [max_eq_right (not_lt.mp h)]; ring
  rw [hfun, integral_add (hR.const_mul _) (hI.const_mul _), integral_const_mul, integral_const_mul,
    integral_relu_gauss, integral_id_gauss]
  ring

lemma integral_absAct_gauss (v : NNReal) :
    ∫ z, Ops.absAct z ∂(gaussianReal 0 v) = 2 * Real.sqrt (v / (2 * Real.pi)) := by
  simp_rw [absAct_real]
  exact integral_abs_gauss v

/-- Jensen on a probability space: (E f)^2 <= E f^2 for f in L2. -/
lemma sq_integral_le {Ω : Type*} [MeasureSpace Ω] [IsProbabilityMeasure (volume : Measure Ω)]
    {f : Ω → ℝ} (hf : MemLp f 2) : (∫ ω, f ω) ^ 2 ≤ ∫ ω, f ω ^ 2 := by
  have := variance_nonneg f (volume : Measure Ω)
  rw [variance_eq_sub hf] at this
  simp only [Pi.pow_apply] at this
  linarith

lemma sum_sq_le_integral_meanSquare {Ω : Type*} [MeasureSpace Ω]
    [IsProbabilityMeasure (volume : Measure Ω)] (n M : ℕ) (y : Fin M → Fin n → Ω → ℝ) (c : Fin M → ℝ)
    (hn : 0 < n) (hy : ∀ m i, MemLp (y m i) 2) (hc : ∀ m, 0 ≤ c m) (hm : ∀ m i, c m ≤ ∫ ω, y m i ω) :
    (∑ m, c m) ^ 2 ≤ ∫ ω, Ops.meanSquare n (fun i => ∑ m, y m i ω) := by
  have hS : ∀ i, MemLp (fun ω => ∑ m, y m i ω) 2 := fun i => by
    have := memLp_finsetSum' Finset.univ (fun m _ => hy m i)
    simpa [Finset.sum_fn] using this
  have hi : ∀ i, (∑ m, c m) ^ 2 ≤ ∫ ω, (∑ m, y m i ω) ^ 2 := fun i => by
    have h1 : ∑ m, c m ≤ ∫ ω, ∑ m, y m i ω := by
      rw [integral_finsetSum _ (fun m _ => (hy m i).integrable one_le_two)]
      exact Finset.sum_le_sum fun m _ => hm m i
    have h0 : 0 ≤ ∑ m, c m := Finset.sum_nonneg fun m _ => hc m
    exact (pow_le_pow_left₀ h0 h1 2).trans (sq_integral_le (hS i))
  simp_rw [meanSquare_eq]
  rw [integral_div, integral_finsetSum _ (fun i _ => (hS i).integrable_sq)]
  rw [le_div_iff₀ (by exact_mod_cast hn)]
  calc (∑ m, c m) ^ 2 * n = ∑ _i : Fin n, (∑ m, c m) ^ 2 := by simp [mul_comm]
    _ ≤ _ := Finset.sum_le_sum fun i _ => hi i

end TensorEngine.ActLower

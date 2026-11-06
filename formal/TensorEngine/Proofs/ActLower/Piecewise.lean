/- The piecewise-linear activations `Ops.relu6` and hardswish = x `Ops.hardSigmoid` x: symmetrised pointwise bounds
   and their Gaussian integrals, z ~ N(0, v), every v ≥ 0.
   * relu6:     relu6(x)² + relu6(−x)² = min(|x|, 6)² ∈ [x² − x⁴/36, x²], so (v − v²/12)/2 ≤ E relu6(z)² ≤ v/2.
   * hardswish: hardσ(x) + hardσ(−x) = 1, so hs(x)² + hs(−x)² = x² (hardσ² + (1 − hardσ)²) ∈ [x²/2, x²] and
     v/4 ≤ E hs(z)² ≤ v/2 (SiLU's argument). -/
import TensorEngine.OpsReal.Elementwise
import TensorEngine.Proofs.ActLower.Gaussian
import TensorEngine.Proofs.Limits.Gaussian

open MeasureTheory ProbabilityTheory

namespace TensorEngine.ActLower

open Ops

/-! ### relu6 -/

lemma relu6_sq_add_ge (x : ℝ) : x ^ 2 - x ^ 4 / 36 ≤ (relu6 x) ^ 2 + (relu6 (-x)) ^ 2 := by
  simp only [relu6_real]
  rcases le_total 0 x with h | h
  · rw [max_eq_left h, max_eq_right (by linarith : -x ≤ 0), min_eq_left (by norm_num : (0 : ℝ) ≤ 6)]
    rcases le_total x 6 with h6 | h6
    · rw [min_eq_left h6]; nlinarith [sq_nonneg (x ^ 2)]
    · rw [min_eq_right h6]; nlinarith [sq_nonneg (x ^ 2 - 18)]
  · rw [max_eq_right h, max_eq_left (by linarith : 0 ≤ -x), min_eq_left (by norm_num : (0 : ℝ) ≤ 6)]
    rcases le_total (-x) 6 with h6 | h6
    · rw [min_eq_left h6]; nlinarith [sq_nonneg (x ^ 2)]
    · rw [min_eq_right h6]; nlinarith [sq_nonneg (x ^ 2 - 18)]

lemma relu6_sq_le (x : ℝ) : (relu6 x) ^ 2 ≤ x ^ 2 := by
  simp only [relu6_real]
  rcases le_total 0 x with h | h
  · rw [max_eq_left h]
    rcases le_total x 6 with h6 | h6
    · rw [min_eq_left h6]
    · rw [min_eq_right h6]; nlinarith
  · rw [max_eq_right h, min_eq_left (by norm_num : (0 : ℝ) ≤ 6)]; nlinarith [sq_nonneg x]

lemma relu6_sq_add_le (x : ℝ) : (relu6 x) ^ 2 + (relu6 (-x)) ^ 2 ≤ x ^ 2 := by
  rcases le_total 0 x with h | h
  · have : relu6 (-x) = 0 := by
      simp only [relu6_real]; rw [max_eq_right (by linarith : -x ≤ 0)]; norm_num
    rw [this]; nlinarith [relu6_sq_le x]
  · have : relu6 x = 0 := by simp only [relu6_real]; rw [max_eq_right h]; norm_num
    rw [this]; nlinarith [relu6_sq_le (-x), neg_sq x]

lemma measurable_relu6 : Measurable (relu6 : ℝ → ℝ) := by
  simp only [funext relu6_real]
  exact (measurable_id.max measurable_const).min measurable_const

lemma integrable_pow_four_gauss (v : NNReal) : Integrable (fun z : ℝ => z ^ 4) (gaussianReal 0 v) := by
  have h4 : MemLp id ((4 : ℕ) : ENNReal) (gaussianReal 0 v) := by
    simpa using memLp_id_gaussianReal (μ := 0) (v := v) 4
  have hi := h4.integrable_norm_pow (by norm_num)
  refine hi.congr (Filter.Eventually.of_forall fun z => ?_)
  simp only [id, Real.norm_eq_abs]
  rw [show (4 : ℕ) = 2 * 2 from rfl, pow_mul, sq_abs, ← pow_mul]

/-- (v − v²/12)/2 ≤ E relu6(z)² ≤ v/2 for z ~ N(0, v). -/
theorem gauss_relu6_sq (v : NNReal) :
    ((v : ℝ) - (v : ℝ) ^ 2 / 12) / 2 ≤ ∫ z, (relu6 z) ^ 2 ∂(gaussianReal 0 v) ∧
      ∫ z, (relu6 z) ^ 2 ∂(gaussianReal 0 v) ≤ (v : ℝ) / 2 := by
  have hmeas : Measurable fun z : ℝ => (relu6 z) ^ 2 := measurable_relu6.pow_const 2
  have dom : ∀ f : ℝ → ℝ, Measurable f → (∀ z, (f z) ^ 2 ≤ z ^ 2) →
      Integrable (fun z => (f z) ^ 2) (gaussianReal 0 v) := fun f hf hle =>
    (integrable_sq_gauss v).mono' (hf.pow_const 2).aestronglyMeasurable
      (Filter.Eventually.of_forall fun z => by rw [Real.norm_eq_abs, abs_of_nonneg (sq_nonneg _)]; exact hle z)
  have hI := dom relu6 measurable_relu6 relu6_sq_le
  have hneg := dom (fun z => relu6 (-z)) (measurable_relu6.comp measurable_neg)
    fun z => by have := relu6_sq_le (-z); rwa [neg_sq] at this
  have hs := integral_symmetrize v (fun z => (relu6 z) ^ 2) hmeas hI
  have hsum := hI.add hneg
  have h2 := integral_sq_gauss v
  have h4 := Limits.integral_pow_four_gaussianReal v
  constructor
  · have : ∫ z, (z ^ 2 - z ^ 4 / 36) ∂(gaussianReal 0 v)
        ≤ ∫ z, ((relu6 z) ^ 2 + (relu6 (-z)) ^ 2) ∂(gaussianReal 0 v) :=
      integral_mono ((integrable_sq_gauss v).sub ((integrable_pow_four_gauss v).div_const 36)) hsum
        fun z => relu6_sq_add_ge z
    rw [integral_sub (integrable_sq_gauss v) ((integrable_pow_four_gauss v).div_const 36), integral_div, h2,
      h4] at this
    rw [hs]; linarith
  · have : ∫ z, ((relu6 z) ^ 2 + (relu6 (-z)) ^ 2) ∂(gaussianReal 0 v) ≤ ∫ z, z ^ 2 ∂(gaussianReal 0 v) :=
      integral_mono hsum (integrable_sq_gauss v) fun z => relu6_sq_add_le z
    rw [h2] at this
    rw [hs]; linarith

/-! ### hardswish -/

lemma hardSigmoid_add_neg (x : ℝ) : hardSigmoid x + hardSigmoid (-x) = 1 := by
  simp only [hardSigmoid_real]
  rcases le_total x (-3) with h | h
  · rw [max_eq_right (by linarith : x / 6 + 1 / 2 ≤ 0), max_eq_left (by linarith : 0 ≤ -x / 6 + 1 / 2),
      min_eq_left (by norm_num : (0 : ℝ) ≤ 1), min_eq_right (by linarith : 1 ≤ -x / 6 + 1 / 2)]; norm_num
  rcases le_total x 3 with h3 | h3
  · rw [max_eq_left (by linarith : 0 ≤ x / 6 + 1 / 2), max_eq_left (by linarith : 0 ≤ -x / 6 + 1 / 2),
      min_eq_left (by linarith : x / 6 + 1 / 2 ≤ 1), min_eq_left (by linarith : -x / 6 + 1 / 2 ≤ 1)]; ring
  · rw [max_eq_left (by linarith : 0 ≤ x / 6 + 1 / 2), max_eq_right (by linarith : -x / 6 + 1 / 2 ≤ 0),
      min_eq_right (by linarith : 1 ≤ x / 6 + 1 / 2), min_eq_left (by norm_num : (0 : ℝ) ≤ 1)]; norm_num

lemma hardSigmoid_mem (x : ℝ) : 0 ≤ hardSigmoid x ∧ hardSigmoid x ≤ 1 := by
  simp only [hardSigmoid_real]
  exact ⟨le_min (le_max_right _ _) zero_le_one, min_le_right _ _⟩

lemma hardswish_sq_add_ge (x : ℝ) :
    x ^ 2 / 2 ≤ (x * hardSigmoid x) ^ 2 + (-x * hardSigmoid (-x)) ^ 2 := by
  have h := hardSigmoid_add_neg x
  have : 1 / 2 ≤ hardSigmoid x ^ 2 + hardSigmoid (-x) ^ 2 := by nlinarith [sq_nonneg (hardSigmoid x - hardSigmoid (-x))]
  nlinarith [sq_nonneg x]

lemma hardswish_sq_le (x : ℝ) : (x * hardSigmoid x) ^ 2 ≤ x ^ 2 := by
  obtain ⟨h0, h1⟩ := hardSigmoid_mem x
  have : hardSigmoid x ^ 2 ≤ 1 := by nlinarith
  rw [mul_pow]
  nlinarith [mul_le_mul_of_nonneg_left this (sq_nonneg x)]

lemma measurable_hardswish : Measurable fun x : ℝ => x * hardSigmoid x := by
  simp only [hardSigmoid_real]
  exact measurable_id.mul (((measurable_id.div_const 6).add_const _).max measurable_const |>.min measurable_const)

/-- v/4 ≤ E hardswish(z)² ≤ v/2 for z ~ N(0, v). -/
theorem gauss_hardswish_sq (v : NNReal) :
    (v : ℝ) / 4 ≤ ∫ z, (z * hardSigmoid z) ^ 2 ∂(gaussianReal 0 v) ∧
      ∫ z, (z * hardSigmoid z) ^ 2 ∂(gaussianReal 0 v) ≤ (v : ℝ) / 2 := by
  have hmeas : Measurable fun z : ℝ => (z * hardSigmoid z) ^ 2 := measurable_hardswish.pow_const 2
  have dom : ∀ f : ℝ → ℝ, Measurable f → (∀ z, (f z) ^ 2 ≤ z ^ 2) →
      Integrable (fun z => (f z) ^ 2) (gaussianReal 0 v) := fun f hf hle =>
    (integrable_sq_gauss v).mono' (hf.pow_const 2).aestronglyMeasurable
      (Filter.Eventually.of_forall fun z => by rw [Real.norm_eq_abs, abs_of_nonneg (sq_nonneg _)]; exact hle z)
  have hI := dom _ measurable_hardswish hardswish_sq_le
  have hneg := dom (fun z => -z * hardSigmoid (-z)) (measurable_hardswish.comp measurable_neg)
    fun z => by have := hardswish_sq_le (-z); rwa [neg_sq] at this
  have hs := integral_symmetrize v (fun z => (z * hardSigmoid z) ^ 2) hmeas hI
  have hsum := hI.add hneg
  have h2 := integral_sq_gauss v
  constructor
  · have : ∫ z, z ^ 2 / 2 ∂(gaussianReal 0 v)
        ≤ ∫ z, ((z * hardSigmoid z) ^ 2 + (-z * hardSigmoid (-z)) ^ 2) ∂(gaussianReal 0 v) :=
      integral_mono ((integrable_sq_gauss v).div_const 2) hsum fun z => hardswish_sq_add_ge z
    rw [integral_div, h2] at this
    rw [hs]; linarith
  · have : ∫ z, ((z * hardSigmoid z) ^ 2 + (-z * hardSigmoid (-z)) ^ 2) ∂(gaussianReal 0 v)
        ≤ ∫ z, z ^ 2 ∂(gaussianReal 0 v) :=
      integral_mono hsum (integrable_sq_gauss v) fun z => by
        have h := hardSigmoid_add_neg z
        obtain ⟨a0, a1⟩ := hardSigmoid_mem z
        obtain ⟨b0, b1⟩ := hardSigmoid_mem (-z)
        have : hardSigmoid z ^ 2 + hardSigmoid (-z) ^ 2 ≤ 1 := by nlinarith
        nlinarith [sq_nonneg z]
    rw [h2] at this
    rw [hs]; linarith

end TensorEngine.ActLower

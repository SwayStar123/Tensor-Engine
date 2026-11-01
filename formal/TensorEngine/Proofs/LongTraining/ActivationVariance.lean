/- Quantitative Gaussian residual bounds for tanh. The residual may be centered
at any constant, so these bounds also apply after projection on older coordinates. -/
import TensorEngine.Proofs.ActLower.Gaussian
import TensorEngine.Proofs.Programs.Stein
import TensorEngine.Proofs.Programs.General.X.MlpTanh
import TensorEngine.Proofs.LongTraining.SechVariance

open MeasureTheory ProbabilityTheory Filter

noncomputable section

namespace TensorEngine.LongTraining

open ActLower

lemma memLp_tanh {Ω : Type*} [MeasurableSpace Ω] {μ : Measure Ω}
    [IsFiniteMeasure μ] {X : Ω → ℝ} (hX : AEStronglyMeasurable X μ) :
    MemLp (fun ω => Real.tanh (X ω)) 2 μ := by
  exact MemLp.of_bound (continuous_tanh.comp_aestronglyMeasurable hX) 1
    (Eventually.of_forall fun ω => by
      simpa only [Real.norm_eq_abs] using (Real.abs_tanh_lt_one (X ω)).le)

lemma memLp_sech_sq {Ω : Type*} [MeasurableSpace Ω] {μ : Measure Ω}
    [IsFiniteMeasure μ] {X : Ω → ℝ} (hX : AEStronglyMeasurable X μ) :
    MemLp (fun ω => 1 - Real.tanh (X ω) ^ 2) 2 μ := by
  refine MemLp.of_bound ((continuous_const.sub (continuous_tanh.pow 2)).comp_aestronglyMeasurable hX)
    1 (Eventually.of_forall fun ω => ?_)
  rw [Real.norm_eq_abs, abs_of_nonneg (sech_sq_nonneg _)]
  exact sech_sq_le_one _

/-- A moment-only lower bound for the first power of the tanh derivative. -/
theorem sech_sq_lower_moment {Ω : Type*} [MeasurableSpace Ω] {μ : Measure Ω}
    [IsProbabilityMeasure μ] (X : Ω → ℝ) (hX : MemLp X 2 μ) :
    Real.exp (-(∫ ω, X ω ^ 2 ∂μ)) ≤ ∫ ω, 1 - Real.tanh (X ω) ^ 2 ∂μ := by
  have i2 := hX.integrable_sq
  generalize hm : ∫ ω, X ω ^ 2 ∂μ = m
  have hlin : Integrable (fun ω => Real.exp (-m) * (1 + m - X ω ^ 2)) μ :=
    ((integrable_const _).sub i2).const_mul _
  have hval : ∫ ω, Real.exp (-m) * (1 + m - X ω ^ 2) ∂μ = Real.exp (-m) := by
    rw [integral_const_mul, integral_sub (integrable_const _) i2, hm]
    simp
  rw [← hval]
  refine integral_mono hlin ((memLp_sech_sq hX.aestronglyMeasurable).integrable (by norm_num))
    fun ω => ?_
  refine le_trans ?_ (exp_neg_sq_le_sech_sq (X ω))
  have ht := Real.add_one_le_exp (-(X ω ^ 2) + m)
  have he : Real.exp (-(X ω ^ 2)) = Real.exp (-m) * Real.exp (-(X ω ^ 2) + m) := by
    rw [← Real.exp_add]; ring_nf
  rw [he]
  have hp := Real.exp_pos (-m)
  nlinarith

lemma gaussian_affine_second_moment (A B : ℝ) :
    ∫ z, (A + B * z) ^ 2 ∂(gaussianReal 0 1) = A ^ 2 + B ^ 2 := by
  have hz : Integrable (fun z : ℝ => z) (gaussianReal 0 1) :=
    (memLp_id_gaussianReal (μ := 0) (v := 1) 2).integrable (by norm_num)
  have hsq := integrable_sq_gauss 1
  have he : (fun z : ℝ => (A + B * z) ^ 2) =
      fun z => A ^ 2 + (2 * A * B) * z + B ^ 2 * z ^ 2 := by funext z; ring
  have hi : Integrable (fun z : ℝ => A ^ 2 + (2 * A * B) * z) (gaussianReal 0 1) :=
    (integrable_const _).add (hz.const_mul _)
  rw [he, integral_add hi (hsq.const_mul (B ^ 2)),
    integral_add (integrable_const (A ^ 2)) (hz.const_mul (2 * A * B)), integral_const_mul,
    integral_const_mul, integral_id_gaussianReal, integral_sq_gauss]
  simp

/-- The standard Gaussian coordinate detects a definite amount of tanh's
variance, uniformly over the chosen residual center. -/
theorem tanh_gaussian_residual_lower (A B c : ℝ) :
    B ^ 2 * Real.exp (-(2 * (A ^ 2 + B ^ 2))) ≤
      ∫ z, (Real.tanh (A + B * z) - c) ^ 2 ∂(gaussianReal 0 1) := by
  let μ := gaussianReal 0 1
  let f : ℝ → ℝ := fun z => Real.tanh (A + B * z) - c
  let D : ℝ := ∫ z, 1 - Real.tanh (A + B * z) ^ 2 ∂μ
  have hz : MemLp (fun z : ℝ => z) 2 μ := memLp_id_gaussianReal 2
  have hX : MemLp (fun z : ℝ => A + B * z) 2 μ :=
    (memLp_const A).add (hz.const_mul B)
  have hf : MemLp f 2 μ := (memLp_tanh hX.aestronglyMeasurable).sub (memLp_const c)
  have hD : Real.exp (-(A ^ 2 + B ^ 2)) ≤ D := by
    simpa only [μ, D, gaussian_affine_second_moment] using sech_sq_lower_moment _ hX
  have hstein : ∫ z, z * f z ∂μ = B * D := by
    have hd : ∀ z, HasDerivAt f (B * (1 - Real.tanh (A + B * z) ^ 2)) z := by
      intro z
      convert ((Programs.GenX.hasDerivAt_tanh (A + B * z)).comp z
        (((hasDerivAt_id z).const_mul B).const_add A)).sub_const c using 1 <;> simp [f] <;> ring
    have hs := Programs.stein_gaussianReal 1 hd (C := 1 + |c| + |B|) (q := 0)
      (fun z => by
        simp only [pow_zero, mul_one]
        exact (abs_sub _ _).trans (by nlinarith [(Real.abs_tanh_lt_one (A + B * z)).le, abs_nonneg B]))
      (fun z => by
        rw [abs_mul, abs_of_nonneg (sech_sq_nonneg _)]
        simp only [pow_zero, mul_one]
        have h := mul_le_mul_of_nonneg_left (sech_sq_le_one (A + B * z)) (abs_nonneg B)
        nlinarith [abs_nonneg c])
    simpa only [NNReal.coe_one, one_mul, integral_const_mul] using hs
  have hzero : 0 ≤ ∫ z, (f z - (B * D) * z) ^ 2 ∂μ :=
    integral_nonneg fun z => sq_nonneg _
  have hexp : (fun z => (f z - (B * D) * z) ^ 2) =
      fun z => f z ^ 2 - (2 * (B * D)) * (z * f z) + (B * D) ^ 2 * z ^ 2 := by
    funext z; ring
  have hzfi : Integrable (fun z => z * f z) μ := hz.integrable_mul hf
  have hsubi : Integrable (fun z => f z ^ 2 - (2 * (B * D)) * (z * f z)) μ :=
    hf.integrable_sq.sub (hzfi.const_mul _)
  rw [hexp, integral_add hsubi
    (hz.integrable_sq.const_mul ((B * D) ^ 2)), integral_sub hf.integrable_sq
    (hzfi.const_mul (2 * (B * D))), integral_const_mul, integral_const_mul,
    hstein, show ∫ z : ℝ, z ^ 2 ∂μ = 1 from by simpa [μ] using integral_sq_gauss 1] at hzero
  have hD0 : 0 ≤ D := (Real.exp_pos _).le.trans hD
  have he : Real.exp (-(2 * (A ^ 2 + B ^ 2))) =
      Real.exp (-(A ^ 2 + B ^ 2)) ^ 2 := by rw [← Real.exp_nat_mul]; congr 1; ring
  rw [he]
  have hs := sq_le_sq₀ (Real.exp_pos _).le hD0 |>.2 hD
  have hm := mul_le_mul_of_nonneg_left hs (sq_nonneg B)
  dsimp [f] at hzero
  nlinarith

/-- Multiplying a fresh Gaussian tanh feature preserves the variance lower
bound with the square of that multiplier. -/
theorem scaled_tanh_gaussian_residual_lower (A B v c : ℝ) :
    v ^ 2 * (B ^ 2 * Real.exp (-(2 * (A ^ 2 + B ^ 2)))) ≤
      ∫ z, (v * Real.tanh (A + B * z) - c) ^ 2 ∂(gaussianReal 0 1) := by
  by_cases hv : v = 0
  · simp [hv, sq_nonneg]
  have h := mul_le_mul_of_nonneg_left (tanh_gaussian_residual_lower A B (c / v)) (sq_nonneg v)
  rw [← integral_const_mul] at h
  convert h using 1
  congr 1
  funext z
  field_simp

/-- The analogous bound for the multiplier in a backward tanh feature. -/
theorem scaled_sech_gaussian_residual_lower (A B v c : ℝ) :
    v ^ 2 * (sechVarianceMass / 4 * B ^ 4 * Real.exp (-(32 * (A ^ 2 + B ^ 2 + 1)))) ≤
      ∫ z, (v * (1 - Real.tanh (A + B * z) ^ 2) - c) ^ 2 ∂(gaussianReal 0 1) := by
  by_cases hv : v = 0
  · simp [hv, sq_nonneg]
  have h := mul_le_mul_of_nonneg_left (gaussian_sech_sq_residual_lower A B (c / v)) (sq_nonneg v)
  rw [← integral_const_mul] at h
  convert h using 1
  congr 1
  funext z
  field_simp

#print axioms tanh_gaussian_residual_lower
#print axioms scaled_tanh_gaussian_residual_lower
#print axioms scaled_sech_gaussian_residual_lower

end TensorEngine.LongTraining

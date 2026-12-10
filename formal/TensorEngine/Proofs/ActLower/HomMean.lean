/- Mean identities of the homogeneous activations under any centred law (relu = (|z| + z)/2), the moment inequality
   (E z^2)^3 <= (E|z|)^2 E z^4, E|z| under a centred Gaussian, and the Jensen lower bound
   (sum_m c_m)^2 <= E ms(sum_m y_m) for writes whose coordinate means are at least c_m >= 0. -/
import TensorEngine.OpsReal
import TensorEngine.OpsReal.ElementwiseVjp
import TensorEngine.Proofs.ActLower.AbsMean
import TensorEngine.Proofs.UpdatesBasic

open MeasureTheory ProbabilityTheory

namespace TensorEngine.ActLower

open Ops

lemma relu_eq (z : ℝ) : Ops.relu z = (|z| + z) / 2 := by
  rw [relu_real]
  rcases le_total z 0 with h | h
  · rw [max_eq_right h, abs_of_nonpos h]; ring
  · rw [max_eq_left h, abs_of_nonneg h]; ring

/-- relu, leaky ReLU and |z| means under a centred probability law, from linearity. -/
lemma centred_means (μ : Measure ℝ) [IsProbabilityMeasure μ] (hi : Integrable (fun z : ℝ => z) μ)
    (h0 : ∫ z, z ∂μ = 0) :
    ∫ z, Ops.relu z ∂μ = (∫ z, |z| ∂μ) / 2 ∧
    (∀ s : ℝ, ∫ z, Ops.leakyRelu s z ∂μ = (1 - s) * (∫ z, |z| ∂μ) / 2) ∧
    ∫ z, Ops.absAct z ∂μ = ∫ z, |z| ∂μ := by
  have hR : ∫ z, Ops.relu z ∂μ = (∫ z, |z| ∂μ) / 2 := by
    simp_rw [relu_eq]
    rw [integral_div, integral_add hi.abs hi, h0, add_zero]
  have hRi : Integrable (fun z : ℝ => Ops.relu z) μ := by
    simp_rw [relu_eq]
    exact (hi.abs.add hi).div_const 2
  refine ⟨hR, fun s => ?_, by simp_rw [absAct_real]⟩
  have hfun : (fun z : ℝ => Ops.leakyRelu s z) = fun z => (1 - s) * Ops.relu z + s * z := by
    ext z
    simp only [leakyRelu_real, relu_real]
    split_ifs with h
    · simp [max_eq_left h.le]; ring
    · simp [max_eq_right (not_lt.mp h)]; ring
  rw [hfun, integral_add (hRi.const_mul _) (hi.const_mul _), integral_const_mul, integral_const_mul, hR, h0]
  ring

lemma e4 (x : ℝ) : |x| ^ 4 = x ^ 4 := (by decide : Even 4).pow_abs x

lemma poly_le {x α : ℝ} (hx : 0 ≤ x) (hα : 0 < α) : 27 * α ^ 2 * x ^ 2 ≤ 27 * α ^ 3 * x + 4 * x ^ 4 := by
  nlinarith [mul_nonneg (mul_nonneg hx (sq_nonneg (2 * x - 3 * α))) (by linarith : 0 ≤ x + 3 * α)]

/-- (E z^2)^3 <= (E|z|)^2 E z^4, from z^2 <= a|z| + (4/(27 a^2)) z^4 at a = 2 E z^2 / (3 E|z|). -/
lemma moment_holder (μ : Measure ℝ) [IsProbabilityMeasure μ] (hf : MemLp (fun z : ℝ => z) 4 μ) :
    (∫ z, z ^ 2 ∂μ) ^ 3 ≤ (∫ z, |z| ∂μ) ^ 2 * ∫ z, z ^ 4 ∂μ := by
  have h2 : MemLp (fun z : ℝ => z) 2 μ := hf.mono_exponent (by norm_num)
  have hI2 : Integrable (fun z : ℝ => z ^ 2) μ := h2.integrable_sq
  have hI1 : Integrable (fun z : ℝ => |z|) μ := (h2.integrable one_le_two).abs
  have hI4 : Integrable (fun z : ℝ => z ^ 4) μ := by
    have := MemLp.integrable_norm_pow (p := 4) (by simpa using hf) (by norm_num)
    simpa [Real.norm_eq_abs, e4] using this
  set S := ∫ z, z ^ 2 ∂μ
  set A := ∫ z, |z| ∂μ
  set B := ∫ z, z ^ 4 ∂μ
  have hS : 0 ≤ S := integral_nonneg fun z => sq_nonneg z
  have hA : 0 ≤ A := integral_nonneg fun z => abs_nonneg z
  have hB : 0 ≤ B := integral_nonneg fun z => by positivity
  rcases hS.eq_or_lt with h0 | hSp
  · rw [← h0]; simpa using mul_nonneg (sq_nonneg A) hB
  have hAp : 0 < A := by
    refine hA.lt_of_ne fun h0 => hSp.ne' ?_
    have hz : (fun z : ℝ => |z|) =ᵐ[μ] 0 := (integral_eq_zero_iff_of_nonneg (fun z => abs_nonneg z) hI1).mp h0.symm
    exact integral_eq_zero_of_ae (hz.mono fun z hz => by simpa using hz)
  set α := 2 * S / (3 * A) with hα
  have hαp : 0 < α := by positivity
  have key : 27 * α ^ 2 * S ≤ 27 * α ^ 3 * A + 4 * B := by
    have := integral_mono (hI2.const_mul (27 * α ^ 2))
      (g := fun z => 27 * α ^ 3 * |z| + 4 * z ^ 4) ((hI1.const_mul (27 * α ^ 3)).add (hI4.const_mul 4))
      (fun z => by
        have h := poly_le (abs_nonneg z) hαp
        rwa [sq_abs, e4] at h)
    rwa [integral_const_mul, integral_add (hI1.const_mul _) (hI4.const_mul _), integral_const_mul,
      integral_const_mul] at this
  have hαA : α * A = 2 * S / 3 := by rw [hα]; field_simp
  have : 27 * α ^ 2 * S ≤ 27 * α ^ 2 * (2 * S / 3) + 4 * B := by
    calc _ ≤ _ := key
      _ = _ := by rw [← hαA]; ring
  have h3 : 27 * α ^ 2 * (S / 3) ≤ 4 * B := by linarith
  have hα2 : α ^ 2 * A ^ 2 = 4 * S ^ 2 / 9 := by rw [← mul_pow, hαA]; ring
  have : S ^ 3 * 4 ≤ 4 * A ^ 2 * B := by
    have h4 : 0 < α ^ 2 := by positivity
    nlinarith [mul_le_mul_of_nonneg_left h3 (sq_nonneg A), hα2]
  nlinarith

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

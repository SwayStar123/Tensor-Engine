/- Lindeberg swap, entry-wise (task 41, G11): the second-order Taylor bound on ℝ with the integral form of the
   remainder, `|f x − T₂ f x| ≤ (|x|³/2) ∫₀¹ |f'''(θ x)| dθ`. Unlike the Lagrange form of `Taylor.lean` it keeps the
   third derivative inside an integral over the segment, where it is controlled in L² by the a-priori bounds. -/
import Mathlib.Analysis.Calculus.Taylor
import Mathlib.Analysis.Calculus.IteratedDeriv.Lemmas

open Set

noncomputable section

namespace TensorEngine.Programs.Univ

/-- Taylor of degree 2 at 0 with integral remainder, the third derivative sampled along the segment `[0, x]`. -/
theorem taylor2_integral_bound {f : ℝ → ℝ} (hf : ContDiff ℝ 3 f) (x : ℝ) :
    |f x - (f 0 + deriv f 0 * x + iteratedDeriv 2 f 0 / 2 * x ^ 2)|
      ≤ |x| ^ 3 / 2 * ∫ θ in (0 : ℝ)..1, |iteratedDeriv 3 f (θ * x)| := by
  rcases eq_or_ne x 0 with rfl | hx
  · simp
  have hx' : (0 : ℝ) ≠ x := hx.symm
  have hu : UniqueDiffOn ℝ (uIcc 0 x) := uniqueDiffOn_uIcc hx'
  have hrem := taylor_integral_remainder (n := 2) (x₀ := 0) (x := x)
    (hf.contDiffOn.of_le (by exact_mod_cast le_rfl))
  have hwithin : ∀ k : ℕ, k ≤ 3 → ∀ t ∈ uIcc 0 x, iteratedDerivWithin k f (uIcc 0 x) t = iteratedDeriv k f t :=
    fun k hk t ht => iteratedDerivWithin_eq_iteratedDeriv hu (hf.contDiffAt.of_le (by exact_mod_cast hk)) ht
  have h0 : (0 : ℝ) ∈ uIcc 0 x := left_mem_uIcc
  rw [taylor_within_apply] at hrem
  simp only [Finset.sum_range_succ, Finset.sum_range_zero, zero_add] at hrem
  rw [hwithin 0 (by norm_num) 0 h0, hwithin 1 (by norm_num) 0 h0, hwithin 2 (by norm_num) 0 h0,
    intervalIntegral.integral_congr (g := fun t => ((x - t) ^ 2 / 2) * iteratedDeriv 3 f t)
      fun t ht => by simp [hwithin 3 le_rfl t ht]] at hrem
  have hpoly : f x - (f 0 + deriv f 0 * x + iteratedDeriv 2 f 0 / 2 * x ^ 2)
      = ∫ t in (0 : ℝ)..x, (x - t) ^ 2 / 2 * iteratedDeriv 3 f t := by
    rw [← hrem]
    simp [Nat.factorial]
    ring
  have hcont : Continuous fun θ : ℝ => iteratedDeriv 3 f (θ * x) :=
    (hf.continuous_iteratedDeriv 3 le_rfl).comp (continuous_id.mul continuous_const)
  have hsub := intervalIntegral.integral_comp_mul_left (a := 0) (b := 1)
    (fun t => (x - t) ^ 2 / 2 * iteratedDeriv 3 f t) hx
  simp only [mul_zero, mul_one, smul_eq_mul] at hsub
  rw [hpoly, ← mul_inv_cancel_left₀ hx (∫ t in (0 : ℝ)..x, (x - t) ^ 2 / 2 * iteratedDeriv 3 f t), ← hsub,
    abs_mul]
  simp_rw [mul_comm x]
  have hle : |∫ θ in (0 : ℝ)..1, (x - θ * x) ^ 2 / 2 * iteratedDeriv 3 f (θ * x)|
      ≤ x ^ 2 / 2 * ∫ θ in (0 : ℝ)..1, |iteratedDeriv 3 f (θ * x)| := by
    have hc1 : Continuous fun θ : ℝ => |(x - θ * x) ^ 2 / 2 * iteratedDeriv 3 f (θ * x)| :=
      (((continuous_const.sub (continuous_id.mul continuous_const)).pow 2).div_const 2).mul hcont |>.abs
    have hc2 : Continuous fun θ : ℝ => x ^ 2 / 2 * |iteratedDeriv 3 f (θ * x)| :=
      continuous_const.mul hcont.abs
    rw [← intervalIntegral.integral_const_mul]
    refine (intervalIntegral.abs_integral_le_integral_abs zero_le_one).trans ?_
    refine intervalIntegral.integral_mono_on zero_le_one (hc1.intervalIntegrable _ _) (hc2.intervalIntegrable _ _)
      fun θ hθ => ?_
    rw [abs_mul, abs_of_nonneg (by positivity)]
    have : (x - θ * x) ^ 2 = x ^ 2 * (1 - θ) ^ 2 := by ring
    rw [this]
    have h1 : (1 - θ) ^ 2 ≤ 1 := by nlinarith [hθ.1, hθ.2]
    have := abs_nonneg (iteratedDeriv 3 f (θ * x))
    nlinarith [sq_nonneg x, mul_nonneg (sq_nonneg x) this, sq_nonneg (1 - θ)]
  calc |x| * |∫ θ in (0 : ℝ)..1, (x - θ * x) ^ 2 / 2 * iteratedDeriv 3 f (θ * x)|
      ≤ |x| * (x ^ 2 / 2 * ∫ θ in (0 : ℝ)..1, |iteratedDeriv 3 f (θ * x)|) := by gcongr
    _ = |x| ^ 3 / 2 * ∫ θ in (0 : ℝ)..1, |iteratedDeriv 3 f (θ * x)| := by
      rw [← sq_abs x]
      ring

end TensorEngine.Programs.Univ

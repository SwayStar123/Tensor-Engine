/- Gaussian averaging smooths continuous polynomially bounded tests at positive variance. -/
import Mathlib.Analysis.Calculus.ParametricIntegral
import Mathlib.Analysis.SpecialFunctions.Gaussian.GaussianIntegral
import TensorEngine.Proofs.Limits.Gaussian

open MeasureTheory ProbabilityTheory Filter Topology

noncomputable section

namespace TensorEngine.CLT

open Limits

lemma integrable_abs_pow_mul_gaussian {b : ℝ} (hb : 0 < b) (p : ℕ) :
    Integrable (fun x : ℝ => |x| ^ p * Real.exp (-b * x ^ 2)) := by
  have h := integrable_rpow_mul_exp_neg_mul_sq hb
    (s := (p : ℝ)) (lt_of_lt_of_le (by norm_num : (-1 : ℝ) < 0) (Nat.cast_nonneg p))
  simpa only [Real.rpow_natCast, Real.norm_eq_abs, abs_mul, abs_pow,
    abs_of_pos (Real.exp_pos _)] using h.norm

lemma integrable_mul_gaussian {f : ℝ → ℝ} (hm : Measurable f) {C : ℝ} {p : ℕ}
    (hf : ∀ x, |f x| ≤ C * (1 + |x| ^ p)) {b : ℝ} (hb : 0 < b) :
    Integrable (fun x : ℝ => f x * Real.exp (-b * x ^ 2)) := by
  have hi := ((integrable_exp_neg_mul_sq hb).add
    (integrable_abs_pow_mul_gaussian hb p)).const_mul C
  refine hi.mono' (by fun_prop) (Eventually.of_forall fun x => ?_)
  rw [Real.norm_eq_abs, abs_mul, abs_of_pos (Real.exp_pos _)]
  simp only [Pi.add_apply]
  nlinarith [mul_le_mul_of_nonneg_right (hf x) (Real.exp_pos (-b * x ^ 2)).le]

def gaussianLaplace (f : ℝ → ℝ) (b : ℝ) : ℝ :=
  ∫ x, f x * Real.exp (-b * x ^ 2)

/-- Differentiation of a Gaussian-weighted integral requires no derivative of the test. -/
lemma gaussianLaplace_hasDerivAt {f : ℝ → ℝ} (hm : Measurable f) {C : ℝ} {p : ℕ}
    (hf : ∀ x, |f x| ≤ C * (1 + |x| ^ p)) {b : ℝ} (hb : 0 < b) :
    HasDerivAt (gaussianLaplace f)
      (∫ x, f x * (-(x ^ 2) * Real.exp (-b * x ^ 2))) b := by
  let D : ℝ → ℝ → ℝ := fun t x => f x * (-(x ^ 2) * Real.exp (-t * x ^ 2))
  let B : ℝ → ℝ := fun x => C * (|x| ^ 2 + |x| ^ (p + 2)) * Real.exp (-(b / 2) * x ^ 2)
  have hC := growth_const_nonneg hf
  have hi : Integrable B := by
    have h := ((integrable_abs_pow_mul_gaussian (half_pos hb) 2).add
      (integrable_abs_pow_mul_gaussian (half_pos hb) (p + 2))).const_mul C
    convert h using 1
    funext x
    dsimp [B]
    ring
  have hd (t x : ℝ) : HasDerivAt (fun t => f x * Real.exp (-t * x ^ 2)) (D t x) t := by
    simpa [D, mul_comm, mul_left_comm, mul_assoc] using
      (((hasDerivAt_id t).neg.mul_const (x ^ 2)).exp.const_mul (f x))
  have hbound : ∀ x t : ℝ, b / 2 < t → ‖D t x‖ ≤ B x := by
    intro x t ht
    have he : Real.exp (-t * x ^ 2) ≤ Real.exp (-(b / 2) * x ^ 2) :=
      Real.exp_le_exp.mpr (by nlinarith [sq_nonneg x])
    have hp : |f x| * x ^ 2 ≤ C * (|x| ^ 2 + |x| ^ (p + 2)) := by
      have h := mul_le_mul_of_nonneg_right (hf x) (sq_nonneg x)
      rw [pow_add, sq_abs]
      nlinarith
    dsimp [D, B]
    rw [abs_mul, abs_mul, abs_neg, abs_of_nonneg (sq_nonneg x),
      abs_of_pos (Real.exp_pos _)]
    calc |f x| * (x ^ 2 * Real.exp (-t * x ^ 2)) =
        (|f x| * x ^ 2) * Real.exp (-t * x ^ 2) := by ring
      _ ≤ (C * (|x| ^ 2 + |x| ^ (p + 2))) * Real.exp (-(b / 2) * x ^ 2) :=
        mul_le_mul hp he (Real.exp_pos _).le (by positivity)
  have h := hasDerivAt_integral_of_dominated_loc_of_deriv_le
    (μ := (volume : Measure ℝ)) (F := fun t x => f x * Real.exp (-t * x ^ 2))
    (F' := D) (bound := B) (s := Set.Ioi (b / 2))
    (Ioi_mem_nhds (by linarith : b / 2 < b))
    (Eventually.of_forall fun t => by fun_prop)
    (integrable_mul_gaussian hm hf hb) (by
      dsimp [D]
      fun_prop)
    (Eventually.of_forall fun x t ht => hbound x t ht) hi
    (Eventually.of_forall fun x t _ => hd t x)
  exact h.2

end TensorEngine.CLT

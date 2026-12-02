/- The nGPT residual for the Positivity area (`Proofs/Positivity.lean`): with a uniform step, inputs whose mean squares
   are at least a and a small cross moment, the renormalised output's mean square stays at least a (a ≤ 1 - 4 eps), so a
   stack of them is bounded below uniformly in depth. Built on `normalized_residual_forward_identity_holds`. -/
import Mathlib.Algebra.BigOperators.Ring.Finset
import Mathlib.Tactic.Ring
import Mathlib.Tactic.Linarith
import TensorEngine.Proofs.Norm

namespace TensorEngine.Positivity

open Ops

/-- The uniform-step mix's mean square: (1 - c)² ms x + c² ms b + 2 c (1 - c) (∑ x_i b_i) / n, c = factor * s. -/
lemma meanSquare_mix {n : ℕ} (factor s : ℝ) (x b : Fin n → ℝ) :
    meanSquare n (normResidualMix factor (fun _ => s) x b)
      = (1 - factor * s) ^ 2 * meanSquare n x + (factor * s) ^ 2 * meanSquare n b
        + 2 * (factor * s) * (1 - factor * s) * ((∑ i, x i * b i) / n) := by
  have hsum : ∑ i, normResidualMix factor (fun _ => s) x b i ^ 2
      = (1 - factor * s) ^ 2 * ∑ i, x i ^ 2 + (factor * s) ^ 2 * ∑ i, b i ^ 2
        + 2 * (factor * s) * (1 - factor * s) * ∑ i, x i * b i := by
    rw [Finset.mul_sum, Finset.mul_sum, Finset.mul_sum, ← Finset.sum_add_distrib, ← Finset.sum_add_distrib]
    exact Finset.sum_congr rfl fun i _ => by simp only [normResidualMix]; ring
  rw [meanSquare_eq, meanSquare_eq, meanSquare_eq, hsum]
  ring

/-- One layer keeps the lower bound: a ≤ ms x, a ≤ ms b, a small cross moment and 0 < a ≤ 1 - 4 eps give
a ≤ ms(normResidual x b). -/
theorem normResidual_step {n : ℕ} (eps a factor s : ℝ) (x b : Fin n → ℝ) (heps : 0 ≤ eps) (ha : 0 < a)
    (ha1 : a ≤ 1 - 4 * eps) (hx : a ≤ meanSquare n x) (hb : a ≤ meanSquare n b)
    (hcross : 2 * |factor * s * (1 - factor * s)| * |(∑ i, x i * b i) / n| ≤ a / 4) :
    a ≤ meanSquare n (normResidual eps factor (fun _ => s) x b) := by
  set c := factor * s
  set C := (∑ i, x i * b i) / n
  set T := meanSquare n (normResidualMix factor (fun _ => s) x b)
  have hT : T = (1 - c) ^ 2 * meanSquare n x + c ^ 2 * meanSquare n b + 2 * c * (1 - c) * C :=
    meanSquare_mix factor s x b
  have hcr : -(a / 4) ≤ 2 * c * (1 - c) * C := by
    have h := neg_abs_le (2 * (c * (1 - c)) * C)
    rw [abs_mul, abs_mul, abs_two] at h
    linarith [show 2 * c * (1 - c) * C = 2 * (c * (1 - c)) * C by ring]
  have h1 := mul_le_mul_of_nonneg_left hx (sq_nonneg (1 - c))
  have h2 := mul_le_mul_of_nonneg_left hb (sq_nonneg c)
  have hq : 1 / 2 ≤ (1 - c) ^ 2 + c ^ 2 := by nlinarith [sq_nonneg (2 * c - 1)]
  have hTa : a / 4 ≤ T := by nlinarith
  have hpos : 0 < T + eps := by linarith
  rw [(normalized_residual_forward_identity_holds n eps factor _ x b heps hpos).2.1, le_div_iff₀ hpos]
  nlinarith [mul_le_mul_of_nonneg_right hTa (by linarith : (0 : ℝ) ≤ 1 - a)]

end TensorEngine.Positivity

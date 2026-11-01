/- First layer: a fan-in-d0 input layer on a fixed input x has the law of an n × n layer applied to the all-ones
   vector (a lookup column is d0 = 1, x = 1), because both are iid N(0, s² ms(x)) per coordinate. -/
import TensorEngine.Proofs.Limits.Gaussian

open MeasureTheory ProbabilityTheory

noncomputable section

namespace TensorEngine.Rates

open Limits

theorem embed_law (n d0 : ℕ) (s : ℝ) (x : Fin d0 → ℝ) :
    (weightLaw n d0).map (fun W => Ops.linear (s / Real.sqrt d0) W x)
      = (weightLaw n n).map (fun W =>
          Ops.linear (s * Real.sqrt (Ops.meanSquare d0 x) / Real.sqrt n) W (fun _ => 1)) := by
  rw [map_linear_gaussian, map_linear_gaussian]
  rcases n.eq_zero_or_pos with rfl | hn
  · rw [Measure.pi_of_empty, Measure.pi_of_empty]
  · congr 2
    funext _
    congr 1
    rw [Ops.meanSquare_eq, div_pow, div_pow, mul_pow, Real.sq_sqrt (by positivity), Real.sq_sqrt (by positivity),
      Real.sq_sqrt (by positivity)]
    simp
    field_simp

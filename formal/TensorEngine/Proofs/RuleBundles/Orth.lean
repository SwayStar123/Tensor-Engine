/- When are the residual's orthogonality hypotheses true (round 4)? A branch whose LAST op is a random matrix:
   b_i = (Σ_c W_ic w_c) kf with the entries of W in L², mean zero and W independent of the pair (a, w) is orthogonal,
   E cross(a, b) = 0, to every vector a that W is independent of: the start x, an earlier block's branch b_l (l < l'),
   an earlier block's change. This is claims.RESIDUAL_FORWARD's remark (E[W_l] = 0, W_l independent of x0, of all earlier
   blocks' weights and of the block's own other weights), proved for the normalised inner product. It is a statement
   about INIT weights (or the hybrid base point where the changes are independent of them): a block trained by
   backpropagation has a W that depends on later blocks' weights through the gradient. -/
import Mathlib.MeasureTheory.Integral.Bochner.Basic
import Mathlib.Probability.Independence.Basic
import Mathlib.Probability.Moments.Basic
import Mathlib.Algebra.BigOperators.Ring.Finset
import TensorEngine.Proofs.RuleBundles.ResidualBundle

set_option linter.unusedSimpArgs false
set_option linter.deprecated false
set_option linter.unusedSectionVars false
set_option linter.unusedVariables false

open MeasureTheory ProbabilityTheory

namespace TensorEngine.Rules.Bundles

open Exp Claims

variable {Ω : Type*} [MeasureSpace Ω] [IsProbabilityMeasure (volume : Measure Ω)]

/-- **Orthogonality from a last random matrix**: E cross(a, (W w) kf) = 0. -/
theorem cross_zero_of_last_matrix {n m : ℕ} (a : Fin n → Ω → ℝ) (w : Fin m → Ω → ℝ) (W : Fin n → Fin m → Ω → ℝ)
    (ha : ∀ i, MemLp (a i) 2) (hw : ∀ c, MemLp (w c) 2) (hW : ∀ i c, MemLp (W i c) 2)
    (hind : IndepFun (fun ω i c => W i c ω) (fun ω => ((fun i => a i ω), (fun c => w c ω))))
    (hmean : ∀ i c, ∫ ω, W i c ω = 0) (kf : ℝ) :
    ∫ ω, cross (fun i => a i ω) (fun i => (∑ c, W i c ω * w c ω) * kf) = 0 := by
  have haw : ∀ i c, Integrable (fun ω => a i ω * w c ω) := fun i c => (ha i).integrable_mul (hw c)
  have hI : ∀ i c, IndepFun (fun ω => W i c ω) (fun ω => a i ω * w c ω) := fun i c =>
    hind.comp (φ := fun W' : Fin n → Fin m → ℝ => W' i c)
      (ψ := fun p : (Fin n → ℝ) × (Fin m → ℝ) => p.1 i * p.2 c) (by fun_prop) (by fun_prop)
  have hterm : ∀ i c, Integrable (fun ω => W i c ω * (a i ω * w c ω)) := fun i c =>
    (hI i c).integrable_mul ((hW i c).integrable one_le_two) (haw i c)
  have hzero : ∀ i c, ∫ ω, W i c ω * (a i ω * w c ω) = 0 := fun i c => by
    rw [(hI i c).integral_fun_mul_eq_mul_integral (hW i c).aestronglyMeasurable (haw i c).aestronglyMeasurable,
      hmean i c, zero_mul]
  have e : ∀ ω, cross (fun i => a i ω) (fun i => (∑ c, W i c ω * w c ω) * kf)
      = kf / n * ∑ i, ∑ c, W i c ω * (a i ω * w c ω) := fun ω => by
    simp only [cross]
    have h : ∑ i, a i ω * ((∑ c, W i c ω * w c ω) * kf) = kf * ∑ i, ∑ c, W i c ω * (a i ω * w c ω) := by
      rw [Finset.mul_sum]
      refine Finset.sum_congr rfl fun i _ => ?_
      rw [Finset.mul_sum, Finset.sum_mul, Finset.mul_sum]
      exact Finset.sum_congr rfl fun c _ => by ring
    rw [h]; ring
  simp_rw [e]
  rw [integral_const_mul, integral_finset_sum _ fun i _ => integrable_finset_sum _ fun c _ => hterm i c]
  simp [integral_finset_sum _ fun c _ => hterm _ c, hzero]

end TensorEngine.Rules.Bundles

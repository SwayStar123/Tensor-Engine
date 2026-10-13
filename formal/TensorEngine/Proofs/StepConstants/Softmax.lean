/- The softmax backward map's second moment for uncorrelated weight gradients (`softmax_backward_second_moment`). -/
import Mathlib.MeasureTheory.Integral.Bochner.Basic
import Mathlib.Probability.Moments.Basic
import Mathlib.Algebra.BigOperators.Ring.Finset
import TensorEngine.Generated.StepConstants
import TensorEngine.Proofs.Sums
import TensorEngine.OpsReal.Attention

open MeasureTheory ProbabilityTheory

namespace TensorEngine
namespace StepConstants

theorem softmax_backward_moment {Ω : Type*} [MeasureSpace Ω] [IsProbabilityMeasure (volume : Measure Ω)]
    (T : ℕ) (q : Fin T) (s : Fin T → ℝ) (σ : ℝ) (dP : Fin T → Ω → ℝ)
    (hL2 : ∀ k, MemLp (dP k) 2) (horth : ∀ k k', k ≠ k' → ∫ ω, dP k ω * dP k' ω = 0)
    (_hmean : ∀ k, ∫ ω, dP k ω = 0) (hvar : ∀ k, ∫ ω, (dP k ω) ^ 2 = σ ^ 2) (k : Fin T) :
    ∫ ω, (Ops.causalSoftmaxBackRow q s (fun k' => dP k' ω) k) ^ 2
      = σ ^ 2 * (Ops.causalSoftmaxRow q s k) ^ 2 *
          (1 - 2 * Ops.causalSoftmaxRow q s k + ∑ j, (Ops.causalSoftmaxRow q s j) ^ 2) := by
  set p : Fin T → ℝ := fun j => Ops.causalSoftmaxRow q s j with hp
  set w : Fin T → ℝ := fun j => (if j = k then 1 else 0) - p j with hw
  have hback : ∀ ω, Ops.causalSoftmaxBackRow q s (fun k' => dP k' ω) k = p k * ∑ j, dP j ω * w j := by
    intro ω
    rw [Ops.causalSoftmaxBackRow_apply]
    simp only [hw, mul_sub, Finset.sum_sub_distrib, mul_ite, mul_one, mul_zero, Finset.sum_ite_eq',
      Finset.mem_univ, ite_true, hp]
  simp_rw [hback, mul_pow]
  rw [integral_const_mul, second_moment_weighted_uncorr σ dP w hL2 horth hvar]
  have hsum : ∑ j, w j ^ 2 = 1 - 2 * p k + ∑ j, p j ^ 2 := by
    simp only [hw, sub_sq, Finset.sum_add_distrib, Finset.sum_sub_distrib]
    simp [mul_ite, ite_mul, Finset.sum_ite_eq', ite_pow]
  rw [hsum]
  ring

end StepConstants
end TensorEngine

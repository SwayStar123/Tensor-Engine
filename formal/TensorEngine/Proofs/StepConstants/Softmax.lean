/- The softmax backward map's second moment for uncorrelated weight gradients (`softmax_backward_second_moment`), and
   the same for any fixed weights, a sink row's (`sink_softmax_backward_second_moment`). -/
import Mathlib.Probability.Moments.Basic
import TensorEngine.OpsReal.Attention
import TensorEngine.Proofs.SumsBasic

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

/-- For any fixed weights `P`: the second moment of `P k * (dP k - ∑ j, P j * dP j)` (the scores' gradient of a sink
row) and of `c * ∑ j, P j * dP j` (its sink logit's, `c` the sink weight) for uncorrelated weight gradients. -/
theorem weighted_backward_moment {Ω : Type*} [MeasureSpace Ω] [IsProbabilityMeasure (volume : Measure Ω)]
    {n : ℕ} (P : Fin n → ℝ) (c σ : ℝ) (dP : Fin n → Ω → ℝ)
    (hL2 : ∀ k, MemLp (dP k) 2) (horth : ∀ k k', k ≠ k' → ∫ ω, dP k ω * dP k' ω = 0)
    (hvar : ∀ k, ∫ ω, (dP k ω) ^ 2 = σ ^ 2) :
    (∀ k, ∫ ω, (P k * (dP k ω - ∑ j, P j * dP j ω)) ^ 2 = σ ^ 2 * P k ^ 2 * (1 - 2 * P k + ∑ j, P j ^ 2)) ∧
    ∫ ω, (c * ∑ j, P j * dP j ω) ^ 2 = σ ^ 2 * c ^ 2 * ∑ j, P j ^ 2 := by
  have hcomm : ∀ ω, ∑ j, P j * dP j ω = ∑ j, dP j ω * P j :=
    fun ω => Finset.sum_congr rfl fun j _ => mul_comm _ _
  refine ⟨fun k => ?_, ?_⟩
  · set w : Fin n → ℝ := fun j => (if j = k then 1 else 0) - P j with hw
    have hback : ∀ ω, P k * (dP k ω - ∑ j, P j * dP j ω) = P k * ∑ j, dP j ω * w j := by
      intro ω
      rw [hcomm ω]
      simp only [hw, mul_sub, Finset.sum_sub_distrib, mul_ite, mul_one, mul_zero, Finset.sum_ite_eq',
        Finset.mem_univ, ite_true]
    simp_rw [hback, mul_pow]
    rw [integral_const_mul, second_moment_weighted_uncorr σ dP w hL2 horth hvar]
    have hsum : ∑ j, w j ^ 2 = 1 - 2 * P k + ∑ j, P j ^ 2 := by
      simp only [hw, sub_sq, Finset.sum_add_distrib, Finset.sum_sub_distrib]
      simp [mul_ite, ite_mul, Finset.sum_ite_eq', ite_pow]
    rw [hsum]
    ring
  · simp_rw [hcomm, mul_pow]
    rw [integral_const_mul, second_moment_weighted_uncorr σ dP P hL2 horth hvar]
    ring

end StepConstants
end TensorEngine

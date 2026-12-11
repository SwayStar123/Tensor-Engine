/- The relu instance of the stream's limit recursion: F(q) = E relu(√q Z)² = q/2, so q_l = s0² (1 + c² σw²/2)^l. -/
import TensorEngine.Proofs.Core.MomentActs
import Mathlib.Probability.Moments.Basic
import TensorEngine.Proofs.ElementwiseBasic
import TensorEngine.Proofs.ResidualLimit.Init

open MeasureTheory ProbabilityTheory Filter Topology

noncomputable section

namespace TensorEngine.Programs.ResNet

open TensorEngine.Limits

lemma pl1_relu : PL1 Ops.relu 1 0 := by
  intro x y
  simp only [Ops.relu_real, pow_zero, mul_one, one_mul]
  exact abs_max_sub_max_le_abs x y 0 |>.trans (by simp)

lemma Fsq_relu {q : ℝ} (hq : 0 ≤ q) : Fsq Ops.relu q = q / 2 := by
  unfold Fsq gaussAvg
  rw [TensorEngine.Core.Moment.relu_second, Real.coe_toNNReal _ hq]
  ring

/-- relu: the stream's mean square after l blocks is exactly s0² (1 + c² σw²/2)^l. -/
theorem resQ_relu (s0 σw c : ℝ) (l : ℕ) :
    resQ Ops.relu s0 σw c l = s0 ^ 2 * (1 + c ^ 2 * σw ^ 2 * (1 / 2)) ^ l := by
  have hγ : 0 ≤ c ^ 2 * σw ^ 2 := by positivity
  have hF0 : ∀ q, 0 ≤ q → 0 ≤ Fsq Ops.relu q := fun q _ => Fsq_nonneg _ q
  have h1 := qrec_le_pow (q0 := s0 ^ 2) (sq_nonneg s0) hγ (C := 1 / 2) (by norm_num) hF0
    (fun q hq => by rw [Fsq_relu hq]; linarith) l
  have h2 := pow_le_qrec (q0 := s0 ^ 2) (sq_nonneg s0) hγ (C := 1 / 2) (by norm_num) hF0
    (fun q hq => by rw [Fsq_relu hq]; linarith) l
  exact le_antisymm h1 h2

end TensorEngine.Programs.ResNet

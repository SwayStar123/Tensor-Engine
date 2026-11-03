/- The two-step order-one displacement, unconditional: `tanh_two_step_order_one_displacement_of_bounds` on the
   certificate's bounds, which `two_step_bounds` checks in Lean. -/
import TensorEngine.Proofs.LearningRateTransfer.Instance.TransferTwoStep
import TensorEngine.Proofs.LearningRateTransfer.Instance.TwoStep.Check.Final

open MeasureTheory Set Filter Topology
open TensorEngine.Programs TensorEngine.Programs.GenX

noncomputable section

namespace TensorEngine.LearningRateTransfer.Instance

/-- 1/K ∈ J, the two-step limit output has a root ρ ∈ (7/5, 7/4) with ρ − 1/K > 3/25, other than the one-step root
    η* ∈ (3, 5); the two-step optimal set S₂ misses J and lies ≥ 1/15000 from 1/K; every executed two-step argmin
    selector lies in J with outer probability → 0; at every horizon T ≥ 2, ρ and η* are zero-loss optima. -/
theorem tanh_two_step_order_one_displacement :
    (7829 / 10 ^ 4 < K ∧ K < 7832 / 10 ^ 4) ∧
    ∃ ηStar ∈ Ioo (3 : ℝ) 5, ∃ ρ ∈ Ioo (7 / 5 : ℝ) (7 / 4),
      limitingOutput Real.tanh (fun x => 1 - Real.tanh x ^ 2) (fun f => f - 1) 1 1 ηStar = 1 ∧
      limitingOutput Real.tanh (fun x => 1 - Real.tanh x ^ 2) (fun f => f - 1) 2 2 ρ = 1 ∧
      3 / 25 < ρ - 1 / K ∧ ρ ≠ ηStar ∧
      1 / K ∈ Icc (1250 / 979 : ℝ) (10000 / 7829) ∧
      (∀ η ∈ Icc (1250 / 979 : ℝ) (10000 / 7829),
        1 / 5000 < limitingSquaredLoss Real.tanh (fun x => 1 - Real.tanh x ^ 2) (fun f => f - 1) 2 2 1 η) ∧
      (∀ η ∈ argminSet (limitingSquaredLoss Real.tanh (fun x => 1 - Real.tanh x ^ 2) (fun f => f - 1) 2 2 1)
          (1 / 4) 5, η ∉ Icc (1250 / 979 : ℝ) (10000 / 7829) ∧ 1 / 15000 ≤ |η - 1 / K|) ∧
      (∀ eta : ∀ n, (Idx (tK 2 + 1) n → ℝ) → ℝ,
        (∀ n Ws, IsArgminOn (executedSquaredLoss Real.tanh (fun x => 1 - Real.tanh x ^ 2) (fun f => f - 1)
          2 2 1 n Ws) (1 / 4) 5 (eta n Ws)) →
        Tendsto (fun n => matsLaw (tK 2 + 1) n {Ws | eta n Ws ∈ Icc (1250 / 979 : ℝ) (10000 / 7829)})
          atTop (𝓝 0)) ∧
      ∀ T : ℕ, 2 ≤ T →
        limitingOutput Real.tanh (fun x => 1 - Real.tanh x ^ 2) (fun f => f - 1) T T ρ = 1 ∧
        limitingOutput Real.tanh (fun x => 1 - Real.tanh x ^ 2) (fun f => f - 1) T T ηStar = 1 ∧
        ρ ∈ argminSet (limitingSquaredLoss Real.tanh (fun x => 1 - Real.tanh x ^ 2) (fun f => f - 1) T T 1)
          (1 / 4) 5 ∧
        ηStar ∈ argminSet (limitingSquaredLoss Real.tanh (fun x => 1 - Real.tanh x ^ 2) (fun f => f - 1) T T 1)
          (1 / 4) 5 :=
  tanh_two_step_order_one_displacement_of_bounds TwoStep.Check.two_step_bounds

end TensorEngine.LearningRateTransfer.Instance

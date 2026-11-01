/- Unconditional learning-rate transfer for the executed one-step Gaussian tanh network (cloud build: imports
   TrainTransfer). -/
import TensorEngine.Proofs.LearningRateTransfer.TrainTransfer
import TensorEngine.Proofs.LearningRateTransfer.Instance.Identify
import TensorEngine.Proofs.LearningRateTransfer.Instance.Selector

open MeasureTheory Set Filter Topology
open TensorEngine.Programs TensorEngine.Programs.GenX

noncomputable section

namespace TensorEngine.LearningRateTransfer.Instance

/-- The repo's limit output at target 1/512 is the closed one-step law. -/
theorem limitingOutput_eq_F (η : ℝ) :
    limitingOutput Real.tanh (fun x => 1 - Real.tanh x ^ 2) (fun f => f - 1 / 512) 1 1 η =
      F (η / 512) := by
  have h : limitingOutput Real.tanh (fun x => 1 - Real.tanh x ^ 2) (fun f => f - 1 / 512) 1 1 η =
      programOutput (1 / 512) η := rfl
  rw [h, programOutput_eq_F, mul_one_div]

/-- The executed loss of TrainTransfer is the one Selector.lean selects from. -/
theorem executedSquaredLoss_eq (n : ℕ) (Ws : Idx (tK 1 + 1) n → ℝ) (η : ℝ) :
    executedSquaredLoss Real.tanh (fun x => 1 - Real.tanh x ^ 2) (fun f => f - 1 / 512) 1 1 (1 / 512) n Ws η =
      executedLoss (1 / 512) n Ws η := rfl

/-- One-step learning-rate transfer at target 1/512: the limit output hits the target at some η* ∈ (1/2, 2)
    (the unique minimiser of the limit loss on [1/2, 2], which the proof uses), a measurable argmin selector of the
    executed loss on [1/2, 2] exists, and every such selector converges to η* in probability as the width grows. -/
theorem tanh_one_step_lr_transfer :
    ∃ ηStar ∈ Ioo (1 / 2 : ℝ) 2,
      limitingOutput Real.tanh (fun x => 1 - Real.tanh x ^ 2) (fun f => f - 1 / 512) 1 1 ηStar = 1 / 512 ∧
      (∃ eta : ∀ n, (Idx (tK 1 + 1) n → ℝ) → ℝ, (∀ n, Measurable (eta n)) ∧ ∀ n Ws,
        IsArgminOn (executedSquaredLoss Real.tanh (fun x => 1 - Real.tanh x ^ 2)
          (fun f => f - 1 / 512) 1 1 (1 / 512) n Ws) (1 / 2) 2 (eta n Ws)) ∧
      ∀ eta : ∀ n, (Idx (tK 1 + 1) n → ℝ) → ℝ,
        (∀ n Ws, IsArgminOn (executedSquaredLoss Real.tanh (fun x => 1 - Real.tanh x ^ 2)
          (fun f => f - 1 / 512) 1 1 (1 / 512) n Ws) (1 / 2) 2 (eta n Ws)) →
        ∀ δ > 0, Tendsto (fun n => matsLaw (tK 1 + 1) n {Ws | δ ≤ |eta n Ws - ηStar|}) atTop (𝓝 0) := by
  obtain ⟨ηStar, hStar, hroot, hgrow⟩ := one_step_unique_minimizer
  have hloss : ∀ η, limitingSquaredLoss Real.tanh (fun x => 1 - Real.tanh x ^ 2)
      (fun f => f - 1 / 512) 1 1 (1 / 512) η = (F (η / 512) - 1 / 512) ^ 2 / 2 := by
    intro η
    unfold limitingSquaredLoss
    rw [limitingOutput_eq_F]
  refine ⟨ηStar, hStar, by rw [limitingOutput_eq_F, hroot], ?_, ?_⟩
  · obtain ⟨eta, hmeas, harg⟩ := exists_measurable_argmin_selector
    exact ⟨eta, hmeas, fun n Ws => by rw [funext (executedSquaredLoss_eq n Ws)]; exact harg n Ws⟩
  · intro eta harg
    refine tanh_argmin_transfer (T := 1) (t := 1) (1 / 512) (1 / 2) 2 ηStar le_rfl eta
      ⟨Ioo_subset_Icc_self hStar, ?_⟩ ?_ harg
    · intro η hη
      simp only [hloss]
      exact (hgrow η hη).2.2.1
    · intro η hη heq
      simp only [hloss] at heq
      exact (hgrow η hη).2.2.2 heq

end TensorEngine.LearningRateTransfer.Instance

#print axioms TensorEngine.LearningRateTransfer.Instance.tanh_one_step_lr_transfer

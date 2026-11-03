/- Unconditional learning-rate transfer for the executed one-step Gaussian tanh network (cloud build: imports
   TrainTransfer). -/
import TensorEngine.Proofs.LearningRateTransfer.Instance.Identify
import TensorEngine.Proofs.LearningRateTransfer.Instance.Selector
import TensorEngine.Proofs.LearningRateTransfer.TrainTransfer

open MeasureTheory Set Filter Topology
open TensorEngine.Programs TensorEngine.Programs.GenX

noncomputable section

namespace TensorEngine.LearningRateTransfer.Instance

/-- The repo's limit output at target `y` is the closed one-step law. -/
theorem limitingOutput_one_step (y η : ℝ) :
    limitingOutput Real.tanh (fun x => 1 - Real.tanh x ^ 2) (fun f => f - y) 1 1 η = F (η * y) := by
  have h : limitingOutput Real.tanh (fun x => 1 - Real.tanh x ^ 2) (fun f => f - y) 1 1 η =
      programOutput y η := rfl
  rw [h, programOutput_eq_F]

/-- The case y = 1/512. -/
theorem limitingOutput_eq_F (η : ℝ) :
    limitingOutput Real.tanh (fun x => 1 - Real.tanh x ^ 2) (fun f => f - 1 / 512) 1 1 η =
      F (η / 512) := by
  rw [limitingOutput_one_step, mul_one_div]

/-- The executed loss of TrainTransfer is the one Selector.lean selects from. -/
theorem executedSquaredLoss_eq (n : ℕ) (Ws : Idx (tK 1 + 1) n → ℝ) (η : ℝ) :
    executedSquaredLoss Real.tanh (fun x => 1 - Real.tanh x ^ 2) (fun f => f - 1 / 512) 1 1 (1 / 512) n Ws η =
      executedLoss (1 / 512) n Ws η := rfl

/-- One-step learning-rate transfer at target 1/512: the limit output hits the target at η* ∈ (1/2, 2), it misses
    by at least |η − η*|/1024 elsewhere on [1/2, 2] (so η* is the unique root there), a measurable argmin selector of
    the executed loss on [1/2, 2] exists, and every such selector converges to η* in probability as the width grows. -/
theorem tanh_one_step_lr_transfer :
    ∃ ηStar ∈ Ioo (1 / 2 : ℝ) 2,
      limitingOutput Real.tanh (fun x => 1 - Real.tanh x ^ 2) (fun f => f - 1 / 512) 1 1 ηStar = 1 / 512 ∧
      (∀ η ∈ Icc (1 / 2 : ℝ) 2, (1 / 1024 : ℝ) * |η - ηStar| ≤
        |limitingOutput Real.tanh (fun x => 1 - Real.tanh x ^ 2) (fun f => f - 1 / 512) 1 1 η - 1 / 512|) ∧
      (∀ η ∈ Icc (1 / 2 : ℝ) 2,
        limitingOutput Real.tanh (fun x => 1 - Real.tanh x ^ 2) (fun f => f - 1 / 512) 1 1 η = 1 / 512 →
          η = ηStar) ∧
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
  refine ⟨ηStar, hStar, by rw [limitingOutput_eq_F, hroot],
    fun η hη => by rw [limitingOutput_eq_F] <;> exact (hgrow η hη).1, fun η hη h => ?_, ?_, ?_⟩
  · have hb := (hgrow η hη).1
    rw [← limitingOutput_eq_F, h, sub_self, abs_zero] at hb
    have h0 : |η - ηStar| = 0 := le_antisymm (by linarith [abs_nonneg (η - ηStar)]) (abs_nonneg _)
    exact sub_eq_zero.mp (abs_eq_zero.mp h0)
  · obtain ⟨eta, hmeas, harg⟩ :=
      exists_measurable_argmin_selector_on (1 / 512) (1 / 2) 2 (by norm_num)
    exact ⟨eta, hmeas, fun n Ws => by rw [funext (executedSquaredLoss_eq n Ws)] <;> exact harg n Ws⟩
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

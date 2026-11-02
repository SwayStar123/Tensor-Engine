/- Order-one learning-rate transfer at every horizon T ≥ 1 (target 1, window [1/4, 5] ∋ 1/K): the one-step root η*
   stays a zero-loss optimum of the T-step limit loss, every executed argmin selector converges to the limit argmin
   set, and that set is not the frozen-kernel model's {1/K}. -/
import TensorEngine.Proofs.LearningRateTransfer.Expansion.Persist
import TensorEngine.Proofs.LearningRateTransfer.FrozenKernel
import TensorEngine.Proofs.LearningRateTransfer.Instance.Selector
import TensorEngine.Proofs.LearningRateTransfer.Instance.TransferOrderOne

open MeasureTheory Set Filter Topology
open TensorEngine.Programs TensorEngine.Programs.GenX

noncomputable section

namespace TensorEngine.LearningRateTransfer.Instance

/-- **Order-one transfer at every horizon.** -/
theorem tanh_lr_transfer_order_one_every_horizon :
    ∃ ηStar ∈ Ioo (3 : ℝ) 5,
      limitingOutput Real.tanh (fun x => 1 - Real.tanh x ^ 2) (fun f => f - 1) 1 1 ηStar = 1 ∧
      1 / K ∈ Icc (1 : ℝ) (3 / 2) ∧ 3 / 2 < ηStar - 1 / K ∧
      ∀ T : ℕ, 1 ≤ T →
        (∀ t, 1 ≤ t → t ≤ T →
          limitingOutput Real.tanh (fun x => 1 - Real.tanh x ^ 2) (fun f => f - 1) T t ηStar = 1) ∧
        limitingSquaredLoss Real.tanh (fun x => 1 - Real.tanh x ^ 2) (fun f => f - 1) T T 1 ηStar = 0 ∧
        ηStar ∈ argminSet (limitingSquaredLoss Real.tanh (fun x => 1 - Real.tanh x ^ 2) (fun f => f - 1) T T 1)
          (1 / 4) 5 ∧
        (∀ η, frozenKernelResidual K η T ^ 2 / 2 = (1 - η * K) ^ (2 * T) / 2) ∧
        argminSet (fun η => (1 - η * K) ^ (2 * T) / 2) (1 / 4) 5 = {1 / K} ∧
        argminSet (limitingSquaredLoss Real.tanh (fun x => 1 - Real.tanh x ^ 2) (fun f => f - 1) T T 1)
          (1 / 4) 5 ≠ {1 / K} ∧
        (∃ eta : ∀ n, (Idx (tK T + 1) n → ℝ) → ℝ, (∀ n, Measurable (eta n)) ∧ ∀ n Ws,
          IsArgminOn (executedSquaredLoss Real.tanh (fun x => 1 - Real.tanh x ^ 2) (fun f => f - 1) T T 1 n Ws)
            (1 / 4) 5 (eta n Ws)) ∧
        ∀ eta : ∀ n, (Idx (tK T + 1) n → ℝ) → ℝ,
          (∀ n Ws, IsArgminOn (executedSquaredLoss Real.tanh (fun x => 1 - Real.tanh x ^ 2) (fun f => f - 1)
            T T 1 n Ws) (1 / 4) 5 (eta n Ws)) →
          ∀ δ > 0, Tendsto (fun n => matsLaw (tK T + 1) n {Ws | δ ≤ Metric.infDist (eta n Ws)
            (argminSet (limitingSquaredLoss Real.tanh (fun x => 1 - Real.tanh x ^ 2) (fun f => f - 1) T T 1)
              (1 / 4) 5)}) atTop (𝓝 0) := by
  obtain ⟨ηStar, hStar, hroot, -, -, -, ⟨-, -, hK, hsep⟩, -, -⟩ := tanh_one_step_lr_transfer_order_one
  refine ⟨ηStar, hStar, hroot, hK, hsep, fun T hT => ?_⟩
  have hrootT (t : ℕ) (h1 : 1 ≤ t) (ht : t ≤ T) :=
    Expansion.limitingOutput_root_every_step 1 ηStar hroot h1 ht
  have hzero : limitingSquaredLoss Real.tanh (fun x => 1 - Real.tanh x ^ 2) (fun f => f - 1) T T 1 ηStar = 0 := by
    rw [limitingSquaredLoss, hrootT T hT le_rfl]
    norm_num
  have hmem : ηStar ∈ argminSet
      (limitingSquaredLoss Real.tanh (fun x => 1 - Real.tanh x ^ 2) (fun f => f - 1) T T 1) (1 / 4) 5 :=
    ⟨⟨by linarith [hStar.1], hStar.2.le⟩, fun z _ => hzero ▸ div_nonneg (sq_nonneg _) zero_le_two⟩
  have hK0 : K ≠ 0 := (lt_of_lt_of_le (by norm_num) K_bounds.1).ne'
  obtain ⟨-, hloss, hkernel⟩ :=
    frozen_kernel_optimum (a := 1 / 4) (b := 5) hK0 (by linarith [hK.1]) (by linarith [hK.2]) hT
  refine ⟨hrootT, hzero, hmem, hloss, hkernel, fun h => ?_, exists_measurable_argmin_selector_on 1 _ _
    (by norm_num) T T, fun eta harg => tanh_argmin_set_transfer 1 _ _ le_rfl eta harg⟩
  have hη : ηStar = 1 / K := by
    rw [h] at hmem
    exact hmem
  linarith

end TensorEngine.LearningRateTransfer.Instance

#print axioms TensorEngine.LearningRateTransfer.Instance.tanh_lr_transfer_order_one_every_horizon

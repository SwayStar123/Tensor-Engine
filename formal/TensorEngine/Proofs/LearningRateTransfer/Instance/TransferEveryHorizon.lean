/- Order-one argmin-set transfer at every horizon T ≥ 1 (target 1, window [1/4, 5] ∋ 1/K): the one-step root η*
   is the unique T = 1 optimum and stays a zero-loss optimum of the T-step limit loss, every executed argmin selector
   converges to the limit argmin set, and that set is not the frozen-kernel model's {1/K}. -/
import TensorEngine.Proofs.LearningRateTransfer.Expansion.Horizon
import TensorEngine.Proofs.LearningRateTransfer.Expansion.Persist
import TensorEngine.Proofs.LearningRateTransfer.FrozenKernel
import TensorEngine.Proofs.LearningRateTransfer.Instance.TransferOrderOne

open MeasureTheory Set Filter Topology
open TensorEngine.Programs TensorEngine.Programs.GenX

noncomputable section

namespace TensorEngine.LearningRateTransfer.Instance

/-- At T = 1, η* is the unique optimum on [1/4, 5]. At every horizon T ≥ 1 the network's output is 0 with slope TK
    at η = 0 (as the frozen-kernel model's), η* stays a zero-loss optimum, executed argmin selectors approach the
    limit argmin set S_T, and S_T ≠ the kernel's {1/K}. -/
theorem tanh_lr_transfer_order_one_every_horizon :
    ∃ ηStar ∈ Ioo (3 : ℝ) 5,
      limitingOutput Real.tanh (fun x => 1 - Real.tanh x ^ 2) (fun f => f - 1) 1 1 ηStar = 1 ∧
      1 / K ∈ Icc (1 : ℝ) (3 / 2) ∧ 3 / 2 < ηStar - 1 / K ∧
      argminSet (limitingSquaredLoss Real.tanh (fun x => 1 - Real.tanh x ^ 2) (fun f => f - 1) 1 1 1) (1 / 4) 5 =
        {ηStar} ∧
      ∀ T : ℕ, 1 ≤ T →
        limitingOutput Real.tanh (fun x => 1 - Real.tanh x ^ 2) (fun f => f - 1) T T 0 = 0 ∧
        HasDerivAt (limitingOutput Real.tanh (fun x => 1 - Real.tanh x ^ 2) (fun f => f - 1) T T) (T * K) 0 ∧
        (∀ t, 1 ≤ t → t ≤ T →
          limitingOutput Real.tanh (fun x => 1 - Real.tanh x ^ 2) (fun f => f - 1) T t ηStar = 1) ∧
        limitingSquaredLoss Real.tanh (fun x => 1 - Real.tanh x ^ 2) (fun f => f - 1) T T 1 ηStar = 0 ∧
        ηStar ∈ argminSet (limitingSquaredLoss Real.tanh (fun x => 1 - Real.tanh x ^ 2) (fun f => f - 1) T T 1)
          (1 / 4) 5 ∧
        (∀ η, frozenKernelResidual K η T ^ 2 / 2 = (1 - η * K) ^ (2 * T) / 2) ∧
        argminSet (fun η => frozenKernelResidual K η T ^ 2 / 2) (1 / 4) 5 = {1 / K} ∧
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
  obtain ⟨ηStar, hStar, hroot, -, -, huniq, ⟨-, -, hK, hsep⟩, -, -⟩ := tanh_one_step_lr_transfer_order_one
  obtain ⟨hmin, hlossuniq⟩ := unique_root_squared_loss
    (f := limitingOutput Real.tanh (fun x => 1 - Real.tanh x ^ 2) (fun f => f - 1) 1 1) (a := 1 / 4) (b := 5)
    ⟨by linarith [hStar.1], hStar.2.le⟩ hroot huniq
  have hone : argminSet (limitingSquaredLoss Real.tanh (fun x => 1 - Real.tanh x ^ 2) (fun f => f - 1) 1 1 1)
      (1 / 4) 5 = {ηStar} := by
    ext x
    exact ⟨fun hx => hlossuniq x hx.1 (le_antisymm (hx.2 ηStar hmin.1) (hmin.2 x hx.1)),
      fun hx => mem_singleton_iff.mp hx ▸ hmin⟩
  refine ⟨ηStar, hStar, hroot, hK, hsep, hone, fun T hT => ?_⟩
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
  have hout0 : limitingOutput Real.tanh (fun x => 1 - Real.tanh x ^ 2) (fun f => f - 1) T T 0 = 0 := by
    have h := Expansion.limit_taylor_every_horizon 1 (le_refl T) (η := 0) (by
      rw [abs_zero]
      unfold Expansion.etaOne
      exact (one_div_pos.mpr (mul_pos (Expansion.rad_pos 1) (by positivity))).le)
    simpa using h
  have hderiv := Expansion.limit_hasDerivAt_every_horizon 1 (le_refl T)
  rw [mul_one] at hderiv
  obtain ⟨κ, hκ, ha, hd, hl, hab, hdb, hl0⟩ := tanh_regular 1
  refine ⟨hout0, hderiv, hrootT, hzero, hmem, hloss, (funext hloss : _ = _) ▸ hkernel, fun h => ?_,
    exists_measurable_argmin_selector_on lip_tanh lip_dtanh (lip_sub 1) 1 _ _ (by norm_num) T T,
    executed_squared_argmin_set_transfer hκ ha hd hl hab hdb hl0 le_rfl 1 _ _⟩
  have hη : ηStar = 1 / K := by
    rw [h] at hmem
    exact hmem
  linarith

end TensorEngine.LearningRateTransfer.Instance

#print axioms TensorEngine.LearningRateTransfer.Instance.tanh_lr_transfer_order_one_every_horizon

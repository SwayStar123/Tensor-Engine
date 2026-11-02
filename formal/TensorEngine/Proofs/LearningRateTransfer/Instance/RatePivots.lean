import TensorEngine.Proofs.LearningRateTransfer.Instance.OrderOne
import TensorEngine.Proofs.LearningRateTransferNet

/-! The limit pivots of the one-step program at target 1 are bounded below uniformly on the window [1, 5]. -/

open Set
open TensorEngine.Programs TensorEngine.Programs.GenX

noncomputable section

namespace TensorEngine.LearningRateTransfer.Instance

/-- A training pivot is the diagonal limit parameter of the next stage. -/
lemma training_pivot (y η : ℝ) (u : ℕ) :
    cholRec (cls (tMat 1) (tTr 1))
      (gramG (tMat 1) (tTr 1) (fun _ => 1) (tPhi Real.tanh (fun x => 1 - Real.tanh x ^ 2) (fun f => f - y) η 1) u
        (thetaStarG (tMat 1) (tTr 1) (fun _ => 1) (tPhi Real.tanh (fun x => 1 - Real.tanh x ^ 2) (fun f => f - y) η 1)
          (tPsi Real.tanh (fun x => 1 - Real.tanh x ^ 2) (fun f => f - y) η 1) (tK 1) u)) u u =
      GenX.pg (oneStepParameters y η (u + 1)) 0 u u := by
  rw [Identification.parameter_row (tMat 1) (tTr 1) (fun _ => 1)
    (tPhi Real.tanh d (fun f => f - y) η 1) (tPsi Real.tanh d (fun f => f - y) η 1) 0 le_rfl]
  rfl

/-- One pivot bound lam > 0 holds for every learning rate in [1, 5]: the pivots are 1, √q, √β and the residual
    Cholesky deviation √sigmaSq η, positive and continuous away from zero. -/
theorem order_one_pivots : ∃ lam > 0, ∀ η ∈ Icc (1 : ℝ) 5,
    TrainingPivots Real.tanh (fun x => 1 - Real.tanh x ^ 2) (fun f => f - 1) 1 lam η := by
  obtain ⟨s₀, hs₀, hmin⟩ := isCompact_Icc.exists_isMinOn (nonempty_Icc.mpr (by norm_num : (1 : ℝ) ≤ 5))
    continuous_sigmaSq.continuousOn
  have hσ : 0 < sigmaSq s₀ := residual_variance_pos (by linarith [hs₀.1])
  refine ⟨min (1 / 2) (min (Real.sqrt beta) (Real.sqrt (sigmaSq s₀))),
    lt_min (by norm_num) (lt_min (Real.sqrt_pos.mpr beta_pos) (Real.sqrt_pos.mpr hσ)), fun η hη u hu => ?_⟩
  have hhalf : min (1 / 2) (min (Real.sqrt beta) (Real.sqrt (sigmaSq s₀))) ≤ 1 / 2 := min_le_left _ _
  have hle : min (1 / 2) (min (Real.sqrt beta) (Real.sqrt (sigmaSq s₀))) ≤
      GenX.pg (oneStepParameters 1 η (u + 1)) 0 u u := by
    change u < 12 at hu
    by_cases h3 : u = 3
    · subst h3
      rw [forward_pivot 1 η (by norm_num)]
      refine hhalf.trans ((Real.le_sqrt (by norm_num) q_pos.le).mpr ?_)
      linarith [q_ge_quarter]
    by_cases h6 : u = 6
    · subst h6
      rw [backward_pivot 1 η (by norm_num), one_pow, one_mul]
      exact (min_le_right _ _).trans (min_le_left _ _)
    by_cases h8 : u = 8
    · subst h8
      rw [show 8 + 1 = 9 from rfl, (updated_forward_cholesky 1 η).2, mul_one]
      exact (min_le_right _ _).trans ((min_le_right _ _).trans (Real.sqrt_le_sqrt (hmin hη)))
    rw [placeholder_pivot 1 η (Nat.lt_succ_self u) hu h3 h6 h8]
    linarith
  rw [training_pivot]
  exact ⟨fun _ => hle, Or.inr hle⟩

end TensorEngine.LearningRateTransfer.Instance


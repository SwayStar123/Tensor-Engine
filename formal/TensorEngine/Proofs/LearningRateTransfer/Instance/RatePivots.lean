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

/-- A first use of its matrix whose row is c times its Gaussian coordinate has pivot c. -/
lemma first_use_pivot (y η c : ℝ) {k m : ℕ} (hm : k < m) (hmat : ∀ s < k, tMat 1 s ≠ tMat 1 k)
    (hrow : ∀ e : Fin m → ℝ, oneStepRow y η m e ⟨k, hm⟩ = c * e ⟨k, hm⟩) :
    GenX.pg (oneStepParameters y η m) 0 k k = c := by
  have h := Identification.row_first_use (tMat 1) (tTr 1) (fun _ => 1)
    (tPhi Real.tanh d (fun f => f - y) η 1) hmat m hm (oneStepParameters y η m) (fun _ => 1)
  have hr := hrow (fun _ => 1)
  simp only [mul_one] at h hr
  exact h.symm.trans hr

/-- Every placeholder instruction has pivot one. -/
lemma placeholder_pivot (y η : ℝ) {k m : ℕ} (hm : k < m) (hk : k < 12) (h3 : k ≠ 3) (h6 : k ≠ 6)
    (h8 : k ≠ 8) : GenX.pg (oneStepParameters y η m) 0 k k = 1 := by
  refine first_use_pivot y η 1 hm ?_ fun e => by
    rw [one_mul]
    exact placeholder_rows y η e ⟨k, hm⟩ hk h3 h6 h8
  intro s hs
  interval_cases k <;> first | omega | (interval_cases s <;> decide)

/-- The first forward use of W has pivot √q. -/
lemma initial_forward_pivot (y η : ℝ) {m : ℕ} (hm : 3 < m) :
    GenX.pg (oneStepParameters y η m) 0 3 3 = Real.sqrt q :=
  first_use_pivot y η _ hm (fun s hs => by interval_cases s <;> decide)
    (fun e => initial_forward_row y η hm e)

/-- The first transposed use of W has pivot √(y² β). -/
lemma backward_first_pivot (y η : ℝ) {m : ℕ} (hm : 6 < m) :
    GenX.pg (oneStepParameters y η m) 0 6 6 = Real.sqrt (y ^ 2 * beta) := by
  rw [Identification.pivot_first (tMat 1) (tTr 1) (fun _ => 1)
    (tPhi Real.tanh d (fun f => f - y) η 1) (tPsi Real.tanh d (fun f => f - y) η 1) hm]
  · rw [backward_variance]
  · intro s hs
    interval_cases s <;> decide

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
      rw [initial_forward_pivot 1 η (by norm_num)]
      refine hhalf.trans ((Real.le_sqrt (by norm_num) q_pos.le).mpr ?_)
      linarith [q_ge_quarter]
    by_cases h6 : u = 6
    · subst h6
      rw [backward_first_pivot 1 η (by norm_num), one_pow, one_mul]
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

#print axioms TensorEngine.LearningRateTransfer.Instance.order_one_pivots

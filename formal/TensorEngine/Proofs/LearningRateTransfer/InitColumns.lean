/- The one-step program's initialization does not depend on its learning rate. -/
import TensorEngine.Proofs.Programs.General.X.MlpNet
import TensorEngine.Proofs.NetLaw.Defs

noncomputable section

namespace TensorEngine.LearningRateTransfer

open Programs Programs.GenX

theorem mlpG_init_eq_gaussianColumn (act dact dl : ℝ → ℝ) (ρ s η : ℝ)
    {n : ℕ} (Ws : Idx 5 n → ℝ) (k : Fin 3) :
    (fun i => mlpG act dact dl ρ s η Ws i ⟨k, by omega⟩) =
      gaussianColumn Ws ⟨k, by omega⟩ := by
  have hm : mlpMat k = ⟨k, by omega⟩ := by fin_cases k <;> rfl
  have ht : mlpTr k = false := by fin_cases k <;> rfl
  have hp (m u : Fin k → ℝ) : mlpPhi act dact dl ρ s η k m u = 1 := by
    fin_cases k <;> simp [mlpPhi]
  funext i
  unfold mlpG
  rw [gvarsT_col mlpMat mlpTr _ Ws (show (k : ℕ) < 7 by omega) i, hm, ht]
  simp only [Bool.false_eq_true, ite_false]
  have hx : xin (xM (fun _ => 1) (mlpPhi act dact dl ρ s η) (mlpPsi act dact dl ρ s η))
      (gvarsT mlpMat mlpTr
        (xM (fun _ => 1) (mlpPhi act dact dl ρ s η) (mlpPsi act dact dl ρ s η)) n k Ws) k =
      fun _ => 1 := by
    funext j
    rw [xin_xM_gvarsT mlpMat mlpTr Ws _ _ _ (show (k : ℕ) ≤ k from le_rfl)]
    rw [hp, one_mul]
  rw [hx]
  rfl

theorem mlpNetU_eq_gaussianColumns (act dact dl : ℝ → ℝ) (ρ s η : ℝ)
    {n : ℕ} (Ws : Idx 5 n → ℝ) :
    mlpNetU (mlpG act dact dl ρ s η Ws) =
      fun i => ![gaussianColumn Ws 0 i, gaussianColumn Ws 1 i] := by
  have h0 := mlpG_init_eq_gaussianColumn act dact dl ρ s η Ws 0
  have h1 := mlpG_init_eq_gaussianColumn act dact dl ρ s η Ws 1
  funext i j
  have e0 := congrFun h0 i
  have e1 := congrFun h1 i
  fin_cases j
  · simpa [mlpNetU] using e0
  · simpa [mlpNetU] using e1

theorem mlpNetV_eq_gaussianColumn (act dact dl : ℝ → ℝ) (ρ s η : ℝ)
    {n : ℕ} (Ws : Idx 5 n → ℝ) :
    mlpNetV (mlpG act dact dl ρ s η Ws) = gaussianColumn Ws 2 :=
  mlpG_init_eq_gaussianColumn act dact dl ρ s η Ws 2

end TensorEngine.LearningRateTransfer

#print axioms TensorEngine.LearningRateTransfer.mlpG_init_eq_gaussianColumn

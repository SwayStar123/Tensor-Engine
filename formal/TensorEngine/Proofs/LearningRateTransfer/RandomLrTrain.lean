/- Executed T-step limits remain valid for a sample-dependent learning rate
   converging in probability to a deterministic rate. This is not uniform transfer. -/
import TensorEngine.Proofs.LearningRateTransfer.RandomLrFrozen
import TensorEngine.Proofs.LearningRateTransfer.TrainParam
import TensorEngine.Proofs.LearningRateTransferNet
import TensorEngine.Proofs.Programs.General.X.MlpTExec

open MeasureTheory Filter Topology

noncomputable section

namespace TensorEngine.LearningRateTransfer

open Programs Programs.GenX

/-- The actual executed T-step network is stable under sample-dependent perturbations of
    a fixed learning rate. No independence between the rate and initialization is required. -/
theorem executed_random_lr_limit {act dact dl : ℝ → ℝ} {B : ℝ}
    (ha : Lip act) (hd : Lip dact) (hB : ∀ x, |dact x| ≤ B) (hl : Lip dl)
    {T t : ℕ} (ht : t ≤ T)
    (ηn : ∀ n, (Idx (tK T + 1) n → ℝ) → ℝ) (η0 : ℝ)
    (hη : CvP (matsLaw (tK T + 1)) ηn η0) :
    CvP (matsLaw (tK T + 1)) (fun n Ws => executedOutput act dact dl T t n Ws (ηn n Ws))
      (limitingOutput act dact dl T t η0) := by
  have h := random_lr_frozen_moments (tMat T) (tTr T) (fun _ => 1)
    (fun η => tPhi act dact dl η T) (fun η => tPsi act dact dl η T) ηn η0 (K := tK T) hη
    (fun (k : ℕ) _ => by
      exact msStab_tPhi_param ha hd hB hl.continuous T
        (Fin.cons η0 (fun c : Fin k => momStar (tMat T) (tTr T) (fun _ => 1)
          (tPhi act dact dl η0 T) (tPsi act dact dl η0 T) (tK T) c)))
    (fun (k : ℕ) _ => by
      exact avgStab_tPsi_param ha hd hB hl.continuous T
        (Fin.cons η0 (fun c : Fin k => momStar (tMat T) (tTr T) (fun _ => 1)
          (tPhi act dact dl η0 T) (tPsi act dact dl η0 T) (tK T) c)))
    (outIdx T t) (idx_lt_tK T (by unfold bsz <;> omega) ht).le
  exact CvP.congr (fun n Ws => (tState_out (act := act) (dact := dact) (dl := dl)
    (η := ηn n Ws) (Ws := Ws) ht).1.symm) h

/-- In particular, the T-step tanh network permits an initialization-dependent
    learning-rate perturbation tending to any fixed value. -/
theorem tanh_executed_random_lr_limit (y : ℝ) {T t : ℕ} (ht : t ≤ T)
    (ηn : ∀ n, (Idx (tK T + 1) n → ℝ) → ℝ) (η0 : ℝ)
    (hη : CvP (matsLaw (tK T + 1)) ηn η0) :
    CvP (matsLaw (tK T + 1))
      (fun n Ws => executedOutput Real.tanh (fun x => 1 - Real.tanh x ^ 2)
        (fun f => f - y) T t n Ws (ηn n Ws))
      (limitingOutput Real.tanh (fun x => 1 - Real.tanh x ^ 2) (fun f => f - y) T t η0) := by
  apply executed_random_lr_limit lip_tanh lip_dtanh (B := 1) ?_
    (show Lip (fun f : ℝ => f - y) from ⟨1, zero_le_one, fun x z => by simp⟩) ht ηn η0 hη
  intro x
  rw [abs_of_nonneg (sub_nonneg.mpr (tanh_sq_le_one x))]
  linarith [sq_nonneg (Real.tanh x)]

end TensorEngine.LearningRateTransfer

#print axioms TensorEngine.LearningRateTransfer.executed_random_lr_limit
#print axioms TensorEngine.LearningRateTransfer.tanh_executed_random_lr_limit

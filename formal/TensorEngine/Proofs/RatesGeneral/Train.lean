/- The rate for the executed T-step training (`netsor_mlp_t_steps_rate`): (1) is `phiReg_tPhi`, `phiReg_tPsi`; (2) is
   the moment part of `netsor_master_rate` at the output index of step t, with Θ = `thBd` (`netsor_limit_param_bound`),
   the executed output being that program moment (`GenX.tState_out`). -/
import TensorEngine.Proofs.Programs.General.X.MlpTExec
import TensorEngine.Proofs.RatesGeneral.Master
import TensorEngine.Proofs.RatesGeneral.TrainPL

open MeasureTheory

noncomputable section

namespace TensorEngine.RatesGen

open TensorEngine.Programs.GenX

/-- The n^-1/2 tail of the executed output after every t ≤ T steps, at any constant families bounding the program's
    regularity. -/
theorem t_steps_rate_of_reg {act dact dl : ℝ → ℝ} {η lam : ℝ} {T : ℕ} (cφ cψ : ℝ → ℕ → QC)
    (hP : ∀ Θ, 0 ≤ Θ → PhiReg (tPhi act dact dl η T) (cφ Θ) Θ (tK T))
    (hQ : ∀ Θ, 0 ≤ Θ → PhiReg (tPsi act dact dl η T) (cψ Θ) Θ (tK T)) (hlam : 0 < lam)
    (hpiv : ∀ u < tK T, PivotOK lam
      (Programs.cholRec (Programs.cls (tMat T) (tTr T))
        (gramG (tMat T) (tTr T) (fun _ => 1) (tPhi act dact dl η T) u
          (thetaStarG (tMat T) (tTr T) (fun _ => 1) (tPhi act dact dl η T) (tPsi act dact dl η T) (tK T) u)) u u)
      (Programs.usedLater (tMat T) (tK T) u)) :
    let cm := cMax (Programs.cls (tMat T) (tTr T)) (tK T)
    let Θ := thBd (fun _ => 1) cφ cψ lam cm (tK T)
    let R := rMom (fun _ => 1) (cφ Θ) (cψ Θ) lam Θ cm (tK T)
    ∀ t ≤ T, ∀ (n : ℕ), 1 ≤ n → ∀ ε : ℝ, 0 < ε →
      Programs.matsLaw (tK T + 1) n {Ws | ε ≤ |netOut act (tState act dact dl η T Ws t).2.1
            (tState act dact dl η T Ws t).1 (tState act dact dl η T Ws t).2.2 ![1, 0]
          - ∫ ξ, tPsi act dact dl η T (outIdx T t)
              (fun c : Fin (outIdx T t) => pg (thetaStarG (tMat T) (tTr T) (fun _ => 1) (tPhi act dact dl η T)
                (tPsi act dact dl η T) (tK T) (outIdx T t)) 4 c c)
              (zG (tMat T) (tTr T) (fun _ => 1) (tPhi act dact dl η T) (outIdx T t)
                (thetaStarG (tMat T) (tTr T) (fun _ => 1) (tPhi act dact dl η T) (tPsi act dact dl η T) (tK T)
                  (outIdx T t)) ξ)
            ∂(Programs.stdPi (outIdx T t))|}
        ≤ ENNReal.ofReal (R.A / (n * ε ^ 2) + R.B / n) := by
  intro cm Θ R t ht n hn ε hε
  have hp : T + 1 < bsz T := by
    unfold bsz
    omega
  have hbd := netsor_limit_param_bound (tMat T) (tTr T) (fun _ => 1) (tPhi act dact dl η T) (tPsi act dact dl η T)
    (tK T) cφ cψ lam hP hQ hlam hpiv
  have hM := (netsor_master_rate (tMat T) (tTr T) (fun _ => 1) (tPhi act dact dl η T) (tPsi act dact dl η T) (tK T)
    (cφ Θ) (cψ Θ) lam Θ (hP Θ (thBd_nonneg _ _ _ _ _ _)) (hQ Θ (thBd_nonneg _ _ _ _ _ _)) hlam hpiv hbd).2
    (outIdx T t) (idx_lt_tK T hp ht).le n hn ε hε
  refine le_of_eq_of_le (congrArg _ ?_) hM
  ext Ws
  simp only [Set.mem_ofPred_eq]
  rw [(tState_out (act := act) (dact := dact) (dl := dl) (η := η) (Ws := Ws) ht).1]

/-- **The T-step rate** (`netsor_mlp_t_steps_rate`): regularity of the program (1), and the n^-1/2 tail of the executed
    output after every t ≤ T steps around the limit of `netsor_mlp_t_steps_executed_free` (2). -/
theorem netsor_mlp_t_steps_rate {act dact dl : ℝ → ℝ} {κ η lam : ℝ} {T : ℕ}
    (ha : ∀ x y, |act x - act y| ≤ κ * |x - y|) (hd : ∀ x y, |dact x - dact y| ≤ κ * |x - y|)
    (hl : ∀ x y, |dl x - dl y| ≤ κ * |x - y|) (ha0 : |act 0| ≤ κ) (hdb : ∀ x, |dact x| ≤ κ) (hl0 : |dl 0| ≤ κ) :
    (∀ Θ, PhiReg (tPhi act dact dl η T) (fun _ => tPhiC κ η Θ T) Θ (tK T) ∧
      PhiReg (tPsi act dact dl η T) (fun _ => tPsiC κ η Θ T) Θ (tK T)) ∧
    (0 < lam →
      (∀ u < tK T, PivotOK lam
        (Programs.cholRec (Programs.cls (tMat T) (tTr T))
          (gramG (tMat T) (tTr T) (fun _ => 1) (tPhi act dact dl η T) u
            (thetaStarG (tMat T) (tTr T) (fun _ => 1) (tPhi act dact dl η T) (tPsi act dact dl η T) (tK T) u)) u u)
        (Programs.usedLater (tMat T) (tK T) u)) →
      let cm := cMax (Programs.cls (tMat T) (tTr T)) (tK T)
      let Θ := thBd (fun _ => 1) (fun Θ _ => tPhiC κ η Θ T) (fun Θ _ => tPsiC κ η Θ T) lam cm (tK T)
      let R := rMom (fun _ => 1) (fun _ => tPhiC κ η Θ T) (fun _ => tPsiC κ η Θ T) lam Θ cm (tK T)
      ∀ t ≤ T, ∀ (n : ℕ), 1 ≤ n → ∀ ε : ℝ, 0 < ε →
        Programs.matsLaw (tK T + 1) n {Ws | ε ≤ |netOut act (tState act dact dl η T Ws t).2.1
              (tState act dact dl η T Ws t).1 (tState act dact dl η T Ws t).2.2 ![1, 0]
            - ∫ ξ, tPsi act dact dl η T (outIdx T t)
                (fun c : Fin (outIdx T t) => pg (thetaStarG (tMat T) (tTr T) (fun _ => 1) (tPhi act dact dl η T)
                  (tPsi act dact dl η T) (tK T) (outIdx T t)) 4 c c)
                (zG (tMat T) (tTr T) (fun _ => 1) (tPhi act dact dl η T) (outIdx T t)
                  (thetaStarG (tMat T) (tTr T) (fun _ => 1) (tPhi act dact dl η T) (tPsi act dact dl η T) (tK T)
                    (outIdx T t)) ξ)
              ∂(Programs.stdPi (outIdx T t))|}
          ≤ ENNReal.ofReal (R.A / (n * ε ^ 2) + R.B / n)) := by
  have hP := fun Θ => phiReg_tPhi ha ha0 hd hdb hl hl0 (η := η) (T := T) Θ
  have hQ := fun Θ => phiReg_tPsi ha ha0 hd hdb hl hl0 (η := η) (T := T) Θ
  exact ⟨fun Θ => ⟨hP Θ, hQ Θ⟩, fun hlam hpiv =>
    t_steps_rate_of_reg (fun Θ _ => tPhiC κ η Θ T) (fun Θ _ => tPsiC κ η Θ T) (fun Θ _ => hP Θ) (fun Θ _ => hQ Θ)
      hlam hpiv⟩

end TensorEngine.RatesGen

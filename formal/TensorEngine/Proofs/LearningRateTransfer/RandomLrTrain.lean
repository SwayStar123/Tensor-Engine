/- Executed T-step limits remain valid for a sample-dependent learning rate
   converging in probability to a deterministic rate. This is not uniform transfer. -/
import TensorEngine.Proofs.LearningRateTransfer.RandomLrFrozen
import TensorEngine.Proofs.LearningRateTransfer.TrainParam
import TensorEngine.Proofs.LearningRateTransferNet

open MeasureTheory Filter Topology

noncomputable section

namespace TensorEngine.LearningRateTransfer

open Programs Programs.GenX

/-- Finite-width output along a family of update maps. -/
def filterOutput (act dact dl : ℝ → ℝ) (T t : ℕ) (U W V : ℝ → LinearFilter)
    (n : ℕ) (Ws : Idx (tK T + 1) n → ℝ) (η : ℝ) : ℝ :=
  let s := filterState act dact dl T (U η) (W η) (V η) Ws t
  netOut act s.2.1 s.1 s.2.2 ![1, 0]

theorem filterOutput_sgd {act dact dl : ℝ → ℝ} {T t : ℕ} (ht : t ≤ T) :
    filterOutput act dact dl T t LinearFilter.sgd LinearFilter.sgd LinearFilter.sgd = executedOutput act dact dl T t := by
  funext n Ws η
  simp only [filterOutput, executedOutput, sgd_filterState_eq ht]

/-- Deterministic limit of the output along a family of update maps. -/
def filterLimit (act dact dl : ℝ → ℝ) (T t : ℕ) (U W V : ℝ → LinearFilter) (η : ℝ) : ℝ :=
  momStar (tMat T) (tTr T) (fun _ => 1) (filterPhi act dact dl T (U η) (W η) (V η))
    (filterPsi act dact dl T (U η) (W η) (V η)) (tK T) (outIdx T t)

theorem filterLimit_sgd {act dact dl : ℝ → ℝ} {T t : ℕ} :
    filterLimit act dact dl T t LinearFilter.sgd LinearFilter.sgd LinearFilter.sgd = limitingOutput act dact dl T t := rfl

/-- The actual executed T-step network is stable under sample-dependent perturbations of
    a fixed learning rate. No independence between the rate and initialization is required. -/
theorem filter_random_lr_limit {act dact dl : ℝ → ℝ} {B : ℝ}
    (ha : Lip act) (hd : Lip dact) (hB : ∀ x, |dact x| ≤ B) (hl : Lip dl)
    (U W V : ℝ → LinearFilter) {T t : ℕ} (ht : t ≤ T)
    (ηn : ∀ n, (Idx (tK T + 1) n → ℝ) → ℝ) (η0 : ℝ)
    (hU : LinearFilter.ContinuousAt U η0) (hW : LinearFilter.ContinuousAt W η0)
    (hV : LinearFilter.ContinuousAt V η0) (hη : CvP (matsLaw (tK T + 1)) ηn η0) :
    CvP (matsLaw (tK T + 1)) (fun n Ws => filterOutput act dact dl T t U W V n Ws (ηn n Ws))
      (filterLimit act dact dl T t U W V η0) := by
  let φ η := filterPhi act dact dl T (U η) (W η) (V η)
  let ψ η := filterPsi act dact dl T (U η) (W η) (V η)
  let p k := Fin.cons (α := fun _ => ℝ) η0 (fun c : Fin k =>
    momStar (tMat T) (tTr T) (fun _ => 1) (φ η0) (ψ η0) (tK T) c)
  have h := random_lr_frozen_moments (tMat T) (tTr T) (fun _ => 1) φ ψ ηn η0 (K := tK T) hη
    (fun k _ => msStab_filterPhi_param ha hd hB hl.continuous U W V (p k) hU hW hV)
    (fun k _ => avgStab_filterPsi_param ha hd hB hl.continuous U W V (p k) hU hW hV)
    (outIdx T t) (idx_lt_tK T (by unfold bsz; omega) ht).le
  exact CvP.congr (fun n Ws =>
    (filterState_out act dact dl T _ _ _ Ws ht).symm) h

/-- The actual executed T-step network is stable under sample-dependent perturbations of
    a fixed learning rate. No independence between the rate and initialization is required. -/
theorem executed_random_lr_limit {act dact dl : ℝ → ℝ} {B : ℝ}
    (ha : Lip act) (hd : Lip dact) (hB : ∀ x, |dact x| ≤ B) (hl : Lip dl)
    {T t : ℕ} (ht : t ≤ T)
    (ηn : ∀ n, (Idx (tK T + 1) n → ℝ) → ℝ) (η0 : ℝ)
    (hη : CvP (matsLaw (tK T + 1)) ηn η0) :
    CvP (matsLaw (tK T + 1)) (fun n Ws => executedOutput act dact dl T t n Ws (ηn n Ws))
      (limitingOutput act dact dl T t η0) := by
  simpa only [filterOutput_sgd ht, filterLimit_sgd] using filter_random_lr_limit ha hd hB hl
    LinearFilter.sgd LinearFilter.sgd LinearFilter.sgd ht ηn η0 (LinearFilter.sgd_continuousAt η0)
    (LinearFilter.sgd_continuousAt η0) (LinearFilter.sgd_continuousAt η0) hη

/-- Sample-dependent rates for heavy ball with decoupled weight decay. -/
theorem heavyBall_random_lr_limit {act dact dl : ℝ → ℝ} {B : ℝ}
    (ha : Lip act) (hd : Lip dact) (hB : ∀ x, |dact x| ≤ B) (hl : Lip dl)
    (β wd : ℝ) {T t : ℕ} (ht : t ≤ T)
    (ηn : ∀ n, (Idx (tK T + 1) n → ℝ) → ℝ) (η0 : ℝ)
    (hη : CvP (matsLaw (tK T + 1)) ηn η0) :
    let L := fun η => LinearFilter.heavyBall η β wd
    CvP (matsLaw (tK T + 1)) (fun n Ws => filterOutput act dact dl T t L L L n Ws (ηn n Ws))
      (filterLimit act dact dl T t L L L η0) :=
  filter_random_lr_limit ha hd hB hl _ _ _ ht ηn η0
    (LinearFilter.heavyBall_continuousAt β wd η0) (LinearFilter.heavyBall_continuousAt β wd η0)
    (LinearFilter.heavyBall_continuousAt β wd η0) hη

end TensorEngine.LearningRateTransfer

#print axioms TensorEngine.LearningRateTransfer.executed_random_lr_limit

#print axioms TensorEngine.LearningRateTransfer.filter_random_lr_limit
#print axioms TensorEngine.LearningRateTransfer.heavyBall_random_lr_limit

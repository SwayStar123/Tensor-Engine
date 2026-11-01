/- The T-step SGD MLP program and its executed output under non-Gaussian hidden matrices (task 41): for act and act'
   PolySmooth, a standardised sub-Gaussian μ and any S, the matrices of the program in S iid μ and the others
   Gaussian, the program's limits are those of the Gaussian `mlpT_limit_free` (`mlpT_limit_univ`) and the executed
   network's output after t ≤ T steps converges in probability to the SAME Gaussian limit (`tExec_out_limit_univ`).
   Stability (`msStab_tPhi`, `avgStab_tPsi`) and the output identity (`tState_out`) are the Gaussian proof's. -/
import TensorEngine.Proofs.Programs.Degenerate.FrozenMlp
import TensorEngine.Proofs.Programs.General.X.MlpTExec
import TensorEngine.Proofs.Programs.Univ.Frozen
import TensorEngine.Proofs.Programs.Univ.MlpPoly

open MeasureTheory ProbabilityTheory Filter Topology

noncomputable section

namespace TensorEngine.Programs.Univ

open Limits (PseudoLipschitz)

variable {act dact dl : ℝ → ℝ} {B : ℝ} {μ : Measure ℝ}

/-- **T μP SGD steps of the MLP under mixed matrix laws: the Gaussian limit.** -/
theorem mlpT_limit_univ (hμ : Std μ) (hs : SubG μ) (ha : GenX.Lip act) (hd : GenX.Lip dact) (hB : ∀ x, |dact x| ≤ B)
    (hl : GenX.Lip dl) (haP : PolySmooth fun u : Fin 1 → ℝ => act (u 0))
    (hdP : PolySmooth fun u : Fin 1 → ℝ => dact (u 0)) (η : ℝ) (T : ℕ) (S : Finset (Fin (GenX.tK T + 1))) :
    (∀ (f : (Fin (GenX.tK T) → ℝ) → ℝ) (L : ℝ), PseudoLipschitz f L 1 → ∀ ε : ℝ, 0 < ε →
      Tendsto (fun n => mixLaw μ S n {Ws | ε ≤ |(∑ i, f (GenX.gvarsT (GenX.tMat T) (GenX.tTr T)
          (GenX.xM (fun _ => 1) (GenX.tPhi act dact dl η T) (GenX.tPsi act dact dl η T)) n (GenX.tK T) Ws i)) / n
        - ∫ ξ, f (GenX.zG (GenX.tMat T) (GenX.tTr T) (fun _ => 1) (GenX.tPhi act dact dl η T) (GenX.tK T)
            (GenX.thetaStarG (GenX.tMat T) (GenX.tTr T) (fun _ => 1) (GenX.tPhi act dact dl η T)
              (GenX.tPsi act dact dl η T) (GenX.tK T) (GenX.tK T)) ξ)
          ∂(stdPi (GenX.tK T))|}) atTop (𝓝 0)) ∧
    (∀ b ≤ GenX.tK T, ∀ ε : ℝ, 0 < ε → Tendsto (fun n => mixLaw μ S n {Ws | ε ≤ |GenX.momF (GenX.tPsi act dact dl η T)
        (GenX.gvarsT (GenX.tMat T) (GenX.tTr T)
          (GenX.xM (fun _ => 1) (GenX.tPhi act dact dl η T) (GenX.tPsi act dact dl η T)) n (GenX.tK T) Ws) b
        - ∫ ξ, GenX.tPsi act dact dl η T b
            (fun c : Fin b => GenX.pg (GenX.thetaStarG (GenX.tMat T) (GenX.tTr T) (fun _ => 1)
              (GenX.tPhi act dact dl η T) (GenX.tPsi act dact dl η T) (GenX.tK T) b) 4 c c)
            (GenX.zG (GenX.tMat T) (GenX.tTr T) (fun _ => 1) (GenX.tPhi act dact dl η T) b
              (GenX.thetaStarG (GenX.tMat T) (GenX.tTr T) (fun _ => 1) (GenX.tPhi act dact dl η T)
                (GenX.tPsi act dact dl η T) (GenX.tK T) b) ξ)
          ∂(stdPi b)|}) atTop (𝓝 0)) :=
  master_frozen_univ (GenX.tMat T) (GenX.tTr T) (fun _ => 1) hμ hs S
    (fun _ _ => GenX.msStab_tPhi ha hd hB hl.continuous η T _)
    (fun _ _ => GenX.avgStab_tPsi ha hd hB hl.continuous η T _)
    fun k _ => polySmooth_tPhi dl η T haP hdP k _

/-- **The EXECUTED network's output after t ≤ T μP SGD steps converges in probability to the Gaussian limit** when the
    matrices in S are iid μ. -/
theorem tExec_out_limit_univ (hμ : Std μ) (hs : SubG μ) (ha : GenX.Lip act) (hd : GenX.Lip dact)
    (hB : ∀ x, |dact x| ≤ B) (hl : GenX.Lip dl) (haP : PolySmooth fun u : Fin 1 → ℝ => act (u 0))
    (hdP : PolySmooth fun u : Fin 1 → ℝ => dact (u 0)) {η : ℝ} {T : ℕ} (S : Finset (Fin (GenX.tK T + 1))) {t : ℕ}
    (htT : t ≤ T) :
    ∀ ε : ℝ, 0 < ε → Tendsto (fun n => mixLaw μ S n {Ws | ε ≤ |GenX.netOut act
        (GenX.tState act dact dl η T Ws t).2.1 (GenX.tState act dact dl η T Ws t).1
        (GenX.tState act dact dl η T Ws t).2.2 ![1, 0]
      - ∫ ξ, GenX.tPsi act dact dl η T (GenX.outIdx T t)
          (fun c : Fin (GenX.outIdx T t) => GenX.pg (GenX.thetaStarG (GenX.tMat T) (GenX.tTr T) (fun _ => 1)
            (GenX.tPhi act dact dl η T) (GenX.tPsi act dact dl η T) (GenX.tK T) (GenX.outIdx T t)) 4 c c)
          (GenX.zG (GenX.tMat T) (GenX.tTr T) (fun _ => 1) (GenX.tPhi act dact dl η T) (GenX.outIdx T t)
            (GenX.thetaStarG (GenX.tMat T) (GenX.tTr T) (fun _ => 1) (GenX.tPhi act dact dl η T)
              (GenX.tPsi act dact dl η T) (GenX.tK T) (GenX.outIdx T t)) ξ)
        ∂(stdPi (GenX.outIdx T t))|}) atTop (𝓝 0) := by
  intro ε hε
  have hk : GenX.outIdx T t < GenX.tK T := GenX.idx_lt_tK T (by unfold GenX.bsz; omega) htT
  have h := (mlpT_limit_univ hμ hs ha hd hB hl haP hdP η T S).2 (GenX.outIdx T t) hk.le ε hε
  refine h.congr' (Eventually.of_forall fun n => ?_)
  congr 1
  ext Ws
  simp only [Set.mem_ofPred_eq]
  rw [(GenX.tState_out (act := act) (dact := dact) (dl := dl) (η := η) (Ws := Ws) htT).1]

end TensorEngine.Programs.Univ

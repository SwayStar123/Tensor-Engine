/- The T-step SGD MLP program and its executed output under non-Gaussian hidden matrices (task 41): for act and act'
   PolySmooth, a standardised sub-Gaussian μ and any S, the matrices of the program in S iid μ and the others
   Gaussian, the program's limits are those of the Gaussian `mlpT_limit_free` (`mlpT_limit_univ`) and the executed
   network's output after t ≤ T steps converges in probability to the SAME Gaussian limit (`tExec_out_limit_univ`).
   Stability (`msStab_tPhi`, `avgStab_tPsi`) and the output identity (`tState_out`) are the Gaussian proof's. -/
import TensorEngine.Proofs.Programs.Degenerate.FrozenMlpLimit
import TensorEngine.Proofs.Programs.Univ.Frozen
import TensorEngine.Proofs.Programs.Univ.MlpPoly

open MeasureTheory ProbabilityTheory Filter Topology

noncomputable section

namespace TensorEngine.Programs.Univ

open GenX Limits (PseudoLipschitz)

variable {act dact dl : ℝ → ℝ} {B : ℝ} {μ : Measure ℝ}

/-- **T μP SGD steps of the MLP under mixed matrix laws: the Gaussian limit.** -/
theorem mlpT_limit_univ (hμ : Std μ) (hs : SubG μ) (ha : Lip act) (hd : Lip dact) (hB : ∀ x, |dact x| ≤ B)
    (hl : Lip dl) (haP : PolySmooth fun u : Fin 1 → ℝ => act (u 0))
    (hdP : PolySmooth fun u : Fin 1 → ℝ => dact (u 0)) (η : ℝ) (T : ℕ) (S : Finset (Fin (tK T + 1))) :
    (∀ (f : (Fin (tK T) → ℝ) → ℝ) (L : ℝ), PseudoLipschitz f L 1 → ∀ ε : ℝ, 0 < ε →
      Tendsto (fun n => mixLaw μ S n {Ws | ε ≤ |(∑ i, f (gvarsT (tMat T) (tTr T)
          (xM (fun _ => 1) (tPhi act dact dl η T) (tPsi act dact dl η T)) n (tK T) Ws i)) / n
        - ∫ ξ, f (zG (tMat T) (tTr T) (fun _ => 1) (tPhi act dact dl η T) (tK T)
            (thetaStarG (tMat T) (tTr T) (fun _ => 1) (tPhi act dact dl η T) (tPsi act dact dl η T) (tK T) (tK T)) ξ)
          ∂(stdPi (tK T))|}) atTop (𝓝 0)) ∧
    (∀ b ≤ tK T, ∀ ε : ℝ, 0 < ε → Tendsto (fun n => mixLaw μ S n {Ws | ε ≤ |momF (tPsi act dact dl η T)
        (gvarsT (tMat T) (tTr T) (xM (fun _ => 1) (tPhi act dact dl η T) (tPsi act dact dl η T)) n (tK T) Ws) b
        - ∫ ξ, tPsi act dact dl η T b
            (fun c : Fin b => pg (thetaStarG (tMat T) (tTr T) (fun _ => 1) (tPhi act dact dl η T)
              (tPsi act dact dl η T) (tK T) b) 4 c c)
            (zG (tMat T) (tTr T) (fun _ => 1) (tPhi act dact dl η T) b
              (thetaStarG (tMat T) (tTr T) (fun _ => 1) (tPhi act dact dl η T) (tPsi act dact dl η T) (tK T) b) ξ)
          ∂(stdPi b)|}) atTop (𝓝 0)) :=
  master_frozen_univ (tMat T) (tTr T) (fun _ => 1) hμ hs S
    (fun k _ => msStab_tPhi ha hd hB hl.continuous η T _) (fun b _ => avgStab_tPsi ha hd hB hl.continuous η T _)
    fun k _ => polySmooth_tPhi dl η T haP hdP k _

/-- **The EXECUTED network's output after t ≤ T μP SGD steps converges in probability to the Gaussian limit** when the
    matrices in S are iid μ. -/
theorem tExec_out_limit_univ (hμ : Std μ) (hs : SubG μ) (ha : Lip act) (hd : Lip dact) (hB : ∀ x, |dact x| ≤ B)
    (hl : Lip dl) (haP : PolySmooth fun u : Fin 1 → ℝ => act (u 0))
    (hdP : PolySmooth fun u : Fin 1 → ℝ => dact (u 0)) {η : ℝ} {T : ℕ} (S : Finset (Fin (tK T + 1))) {t : ℕ}
    (htT : t ≤ T) :
    ∀ ε : ℝ, 0 < ε → Tendsto (fun n => mixLaw μ S n {Ws | ε ≤ |netOut act
        (tState act dact dl η T Ws t).2.1 (tState act dact dl η T Ws t).1 (tState act dact dl η T Ws t).2.2 ![1, 0]
      - ∫ ξ, tPsi act dact dl η T (outIdx T t)
          (fun c : Fin (outIdx T t) => pg (thetaStarG (tMat T) (tTr T) (fun _ => 1) (tPhi act dact dl η T)
            (tPsi act dact dl η T) (tK T) (outIdx T t)) 4 c c)
          (zG (tMat T) (tTr T) (fun _ => 1) (tPhi act dact dl η T) (outIdx T t)
            (thetaStarG (tMat T) (tTr T) (fun _ => 1) (tPhi act dact dl η T) (tPsi act dact dl η T) (tK T)
              (outIdx T t)) ξ)
        ∂(stdPi (outIdx T t))|}) atTop (𝓝 0) := by
  intro ε hε
  have hk : outIdx T t < tK T := idx_lt_tK T (by unfold bsz; omega) htT
  have h := (mlpT_limit_univ hμ hs ha hd hB hl haP hdP η T S).2 (outIdx T t) hk.le ε hε
  refine h.congr' (Eventually.of_forall fun n => ?_)
  congr 1
  ext Ws
  simp only [Set.mem_setOf_eq]
  rw [(tState_out (act := act) (dact := dact) (dl := dl) (η := η) (Ws := Ws) htT).1]

end TensorEngine.Programs.Univ

/- The infinite-width limit of T executed μP Adam steps of the RMS-normalised MLP with a trained gain.

   For the consistent pair of limit outer functions (`Fstar`, `Gstar`), under `Reg c` and `RankStableG` of the
   ideal NETSOR⊤+ program, the executed program's output event f_t (`prog_out_limit`) and degree-1 averages of its
   trained rows (`prog_avg_limit`) converge, for any regular program. For the network's program:
   * `norm_adam_out_limit`: the executed output after t ≤ T steps converges in probability to E[v*_t act(h2*_t)];
   * `norm_adam_net_avg_limit`: every degree-1 pseudo-Lipschitz average of the network's trained quantities (h1_t,
     the normalised activation x1_t, h2_t, v_t, δh2_t, the gain g_t; t ≤ T) converges in probability to its
     expectation over the limit rows. -/
import Mathlib.Probability.Moments.Basic
import TensorEngine.Proofs.NormAdam.CloseInd

open MeasureTheory ProbabilityTheory Filter Finset Topology

set_option linter.deprecated false

noncomputable section

namespace TensorEngine.Programs.NormAdamExec

open Stab GenX Limits InProb

/-- The trained row quantities: 0 = h1_t, 1 = x1_t (normalised activation), 2 = h2_t, 3 = v_t, 4 = δh2_t,
    5 = the gain g_t. -/
def trainQ (c : Cfg) (k : Fin 6) (t : ℕ) : (ℕ → ℝ) → (ℕ → ℝ) → ℝ :=
  ![fun u z => h1 c u z t, fun u z => x1 c u z t, fun u z => h2 c u z t, fun u z => vv c u z t,
    fun u z => dd c u z t, fun u z => gm c u z t] k

/-- The trained quantities of a network state at neuron i: netH1, the executed RMSNorm output, h2, the readout
    weight, δh2, the gain. -/
def stateQ (c : NormAdam.Cfg) {n : ℕ} (S : Net n) (k : Fin 6) (i : Fin n) : ℝ :=
  ![netH1 S.U x0 i, NormAdam.x1N c S i, NormAdam.h2N c S i, S.v i, NormAdam.delta2N c S i, S.g i] k

/-- The executed network's trained quantities after t steps from the program's arrays. -/
def netQ (c : NormAdam.Cfg) (T : ℕ) {n : ℕ} (Ws : Idx (K T + 1) n → ℝ) (k : Fin 6) (t : ℕ) (i : Fin n) : ℝ :=
  stateQ c (run c (init c T Ws) t) k i

section Prog

variable {c : Cfg} {T : ℕ}

/-- On the weights where the program's scale is the executed one, the network's trained quantities are the
    program's rows. -/
lemma netQ_eq {n : ℕ} {Ws : Idx (K T + 1) n → ℝ} (hs : ScaleOK c T Ws) {t : ℕ} (ht : t ≤ T) (k : Fin 6)
    (i : Fin n) : netQ c.toCfg T Ws k t i = trainQ c k t (aA c T Ws i) (aZ c T Ws i) := by
  rw [netQ, ← init_toCfg]
  obtain ⟨-, h1, -, hg, hx, h2, hv, hd, -⟩ := run_identity hs ht
  fin_cases k
  · exact h1 i
  · exact hx i
  · exact h2 i
  · exact hv i
  · exact hd i
  · exact hg i

lemma genPL_trainQ (hc : Reg c) (k : Fin 6) (t : ℕ) : GenPL (trainQ c k t) := by
  fin_cases k
  · exact genPL_h1 hc t
  · exact genPL_x1 hc t
  · exact genPL_h2 t
  · exact genPL_vv hc t
  · exact genPL_dd hc t
  · exact genPL_gm hc t

variable (hc : Reg c)
  (hRS : GenX.RankStableG (aMat T) aTr (fun _ => 1) (idealPhi c (Fstar c T) (Gstar c T))
    (idealPsi c (Fstar c T) (Gstar c T)) (K T))
include hc hRS

lemma fwd_close_star {t : ℕ} (ht : t ≤ T) : FwdClose c T (Fstar c T) (Gstar c T) t :=
  fwd_close hc (outerPL_star T hc).1 (outerPL_star T hc).2 (consistent_star c T) hRS ht

lemma trained_close {t : ℕ} (ht : t ≤ T) (k : Fin 6) : CQ c T (Fstar c T) (Gstar c T) (trainQ c k t) := by
  obtain ⟨hh, hg, hx, -, -, hh2, hv, -, -, hd⟩ := fwd_close_star hc hRS ht
  fin_cases k
  · exact hh
  · exact hx
  · exact hh2
  · exact hv
  · exact hd
  · exact hg

/-- The stored limit moment μ*_t (what the limit program's scale reads) is E[act(h1*_t)²]. -/
lemma mStar_mu {t : ℕ} (ht : t ≤ T) :
    mStar c T (Fstar c T) (Gstar c T) (muI t)
      = ∫ ξ, aa c (uStar c T (Fstar c T) (Gstar c T) ξ) (zStar c T (Fstar c T) (Gstar c T) ξ) t ^ 2 ∂(stdPi (K T)) := by
  have hF := (outerPL_star T hc).1
  have hG := (outerPL_star T hc).2
  have h1 := momI_lim hc hF hG hRS (muI t)
  simp_rw [psiRow_muI] at h1
  have h2 : ToConst (M := K T + 1) (momI c T (Fstar c T) (Gstar c T) (muI t))
      (mStar c T (Fstar c T) (Gstar c T) (muI t)) :=
    fun ε hε => (netsorGenM_moments_lt_deg (aMat T) aTr (fun _ => 1) (jointPL_idealPhi hc hF hG)
      (jointPL_idealPsi hc hF hG) (K T) (pivotsOK_of_rankStable (aMat T) aTr (fun _ => 1) hRS (K T))
      (muI_lt_K ht) ε hε).congr' (Eventually.of_forall fun n => by
        congr 1
        ext Ws
        simp only [Set.mem_ofPred_eq]
        rw [show momI c T (Fstar c T) (Gstar c T) (muI t) n Ws = eg (idMo c T (Fstar c T) (Gstar c T) Ws) (muI t)
          from (idMo_eq c T (Fstar c T) (Gstar c T) Ws (muI_lt_K ht)).symm, eg, dif_pos (muI_lt_K ht)]
        rfl)
  exact NormNet.cvp_unique h2 h1

/-- The executed program's output event f_t (t ≤ T) converges in probability to E[v*_t act(h2*_t)]. -/
theorem prog_out_limit {t : ℕ} (ht : t ≤ T) :
    ToConst (M := K T + 1) (fun n Ws => (∑ l, vv c (aA c T Ws l) (aZ c T Ws l) t
        * c.act (h2 c (aA c T Ws l) (aZ c T Ws l) t)) / n)
      (∫ ξ, vv c (uStar c T (Fstar c T) (Gstar c T) ξ) (zStar c T (Fstar c T) (Gstar c T) ξ) t
        * c.act (h2 c (uStar c T (Fstar c T) (Gstar c T) ξ) (zStar c T (Fstar c T) (Gstar c T) ξ) t)
          ∂(stdPi (K T))) := by
  have hlim := momI_lim hc (outerPL_star T hc).1 (outerPL_star T hc).2 hRS (oI t)
  simp_rw [psiRow_oI] at hlim
  have h := ToConst.of_toZero hlim (fwd_close_star hc hRS ht).2.2.2.2.2.2.2.1
  refine fun ε hε => (h ε hε).congr' (Eventually.of_forall fun n => ?_)
  congr 1
  ext Ws
  simp only [Set.mem_setOf_eq, momE]
  simp_rw [psiRow_oI]

/-- Every degree-1 pseudo-Lipschitz average of the executed program's trained rows (t ≤ T) converges in probability
    to its expectation over the limit rows. -/
theorem prog_avg_limit {D : ℕ} (sel : Fin D → Fin 6 × ℕ) (hsel : ∀ d, (sel d).2 ≤ T)
    {f : (Fin D → ℝ) → ℝ} {L : ℝ} (hf : PseudoLipschitz f L 1) :
    ToConst (M := K T + 1)
      (fun n Ws => (∑ i, f fun d => trainQ c (sel d).1 (sel d).2 (aA c T Ws i) (aZ c T Ws i)) / n)
      (∫ ξ, f (fun d => trainQ c (sel d).1 (sel d).2 (uStar c T (Fstar c T) (Gstar c T) ξ)
        (zStar c T (Fstar c T) (Gstar c T) ξ)) ∂(stdPi (K T))) := by
  have hF := (outerPL_star T hc).1
  have hG := (outerPL_star T hc).2
  have hq : ∀ d, IdealPL c (Fstar c T) (Gstar c T) (trainQ c (sel d).1 (sel d).2) := fun d =>
    idealPL_of_gen hc hF hG (genPL_trainQ hc _ _)
  have hlim := ideal_rows_lln hc T hF hG hRS (fun d => trainQ c (sel d).1 (sel d).2) hq f hf
  have hsq := ideal_rows_lln hc T hF hG hRS (fun d => trainQ c (sel d).1 (sel d).2) hq _ pseudoLipschitz_normSq
  exact avg_limit_transfer
    (G := fun n Ws i d => trainQ c (sel d).1 (sel d).2 (idA c T (Fstar c T) (Gstar c T) Ws i)
      (idZ c T (Fstar c T) (Gstar c T) Ws i))
    (G' := fun n Ws i d => trainQ c (sel d).1 (sel d).2 (aA c T Ws i) (aZ c T Ws i))
    (fun d => msToZero_comm.1 (trained_close hc hRS (hsel d) (sel d).1)) _ hsq hf _ hlim

end Prog

section Net

variable {c : NormAdam.Cfg} {T : ℕ}

lemma netQ_ofNet {n : ℕ} {Ws : Idx (K T + 1) n → ℝ} {t : ℕ} (ht : t ≤ T) (k : Fin 6) (i : Fin n) :
    netQ c T Ws k t i = trainQ c k t (aA c T Ws i) (aZ c T Ws i) :=
  netQ_eq (scaleOK_ofNet T Ws c) ht k i

variable (hc : Reg c)
  (hRS : GenX.RankStableG (aMat T) aTr (fun _ => 1) (idealPhi c (Fstar c T) (Gstar c T))
    (idealPsi c (Fstar c T) (Gstar c T)) (K T))
include hc hRS

/-- **The executed output after t ≤ T μP Adam steps converges in probability** to E[v*_t act(h2*_t)]. -/
theorem norm_adam_out_limit {t : ℕ} (ht : t ≤ T) :
    ToConst (M := K T + 1) (fun _ Ws => NormAdam.outN c (run c (init c T Ws) t))
      (∫ ξ, vv c (uStar c T (Fstar c T) (Gstar c T) ξ) (zStar c T (Fstar c T) (Gstar c T) ξ) t
        * c.act (h2 c (uStar c T (Fstar c T) (Gstar c T) ξ) (zStar c T (Fstar c T) (Gstar c T) ξ) t)
          ∂(stdPi (K T))) := by
  refine fun ε hε => (prog_out_limit hc hRS ht ε hε).congr' (Eventually.of_forall fun n => ?_)
  congr 1
  ext Ws
  have h := (run_identity (scaleOK_ofNet T Ws c) ht).1
  simp only [Cfg.ofNet_toCfg] at h
  simp only [Set.mem_setOf_eq, h, Cfg.ofNet_toCfg]

/-- **Every degree-1 pseudo-Lipschitz average of the network's trained quantities after t ≤ T executed Adam steps
    converges in probability** to its expectation over the limit rows. -/
theorem norm_adam_net_avg_limit {D : ℕ} (sel : Fin D → Fin 6 × ℕ) (hsel : ∀ d, (sel d).2 ≤ T)
    {f : (Fin D → ℝ) → ℝ} {L : ℝ} (hf : PseudoLipschitz f L 1) :
    ToConst (M := K T + 1) (fun n Ws => (∑ i, f fun d => netQ c T Ws (sel d).1 (sel d).2 i) / n)
      (∫ ξ, f (fun d => trainQ c (sel d).1 (sel d).2 (uStar c T (Fstar c T) (Gstar c T) ξ)
        (zStar c T (Fstar c T) (Gstar c T) ξ)) ∂(stdPi (K T))) := by
  refine fun ε hε => (prog_avg_limit hc hRS sel hsel hf ε hε).congr' (Eventually.of_forall fun n => ?_)
  congr 1
  ext Ws
  simp only [Set.mem_setOf_eq]
  simp_rw [netQ_ofNet (hsel _)]

end Net

end TensorEngine.Programs.NormAdamExec

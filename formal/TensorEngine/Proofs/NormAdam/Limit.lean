/- The infinite-width limit of T executed μP Adam steps of the RMS-normalised MLP (frozen gain).

   For the consistent pair of limit outer functions (`Fstar`, `Gstar`), under `Reg c` and `RankStableG` of the
   ideal NETSOR⊤+ program:
   * `norm_adam_out_limit`: the executed output after t ≤ T steps converges in probability to E[v*_t act(h2*_t)];
   * `norm_adam_net_avg_limit`: every degree-1 pseudo-Lipschitz average of the network's trained quantities (h1_t,
     the normalised activation x1_t, h2_t, v_t, δh2_t; t ≤ T) converges in probability to its expectation over the
     limit rows. -/
import Mathlib.Probability.Moments.Basic
import TensorEngine.Proofs.NormAdam.CloseInd

open MeasureTheory ProbabilityTheory Filter Finset Topology

set_option linter.deprecated false

noncomputable section

namespace TensorEngine.Programs.NormAdamExec

open Stab GenX Limits InProb

/-- The trained row quantities: 0 = h1_t, 1 = x1_t (normalised activation), 2 = h2_t, 3 = v_t, 4 = δh2_t. -/
def trainQ (c : Cfg) (k : Fin 5) (t : ℕ) : (ℕ → ℝ) → (ℕ → ℝ) → ℝ :=
  ![fun u z => h1 c u z t, fun u z => x1 c u z t, fun u z => h2 c u z t, fun u z => vv c u z t,
    fun u z => dd c u z t] k

/-- The executed network's trained quantities after t steps at neuron i: netH1, netX1 (the executed RMSNorm),
    netH2N, the readout weight, netDelta2N. -/
def netQ (c : Cfg) (T : ℕ) {n : ℕ} (Ws : Idx (K T + 1) n → ℝ) (k : Fin 5) (t : ℕ) (i : Fin n) : ℝ :=
  ![netH1 (run c (init c T Ws) t).U x0 i, NormNet.netX1 c.act c.εNorm c.γ (run c (init c T Ws) t).U x0 i,
    NormNet.netH2N c.act c.εNorm c.γ (run c (init c T Ws) t).W (run c (init c T Ws) t).U x0 i,
    (run c (init c T Ws) t).v i,
    NormNet.netDelta2N c.act c.dact c.dl c.εNorm c.γ (run c (init c T Ws) t).W (run c (init c T Ws) t).U
      (run c (init c T Ws) t).v x0 i] k

variable {c : Cfg} {T : ℕ}

lemma netQ_eq {n : ℕ} (Ws : Idx (K T + 1) n → ℝ) {t : ℕ} (ht : t ≤ T) (k : Fin 5) (i : Fin n) :
    netQ c T Ws k t i = trainQ c k t (aA c T Ws i) (aZ c T Ws i) := by
  obtain ⟨-, h1, -, hx, h2, hv, hd, -⟩ := run_identity (c := c) (T := T) (Ws := Ws) ht
  fin_cases k
  · exact h1 i
  · exact hx i
  · exact h2 i
  · exact hv i
  · exact hd i

lemma genPL_trainQ (hc : Reg c) (k : Fin 5) (t : ℕ) : GenPL (trainQ c k t) := by
  fin_cases k
  · exact genPL_h1 hc t
  · exact genPL_x1 hc t
  · exact genPL_h2 hc t
  · exact genPL_vv hc t
  · exact genPL_dd hc t

variable (hc : Reg c)
  (hRS : GenX.RankStableG (aMat T) aTr (fun _ => 1) (idealPhi c (Fstar c T) (Gstar c T))
    (idealPsi c (Fstar c T) (Gstar c T)) (K T))
include hc hRS

lemma fwd_close_star {t : ℕ} (ht : t ≤ T) : FwdClose c T (Fstar c T) (Gstar c T) t :=
  fwd_close hc (outerPL_star T hc).1 (outerPL_star T hc).2 (consistent_star c T) hRS ht

lemma trained_close {t : ℕ} (ht : t ≤ T) (k : Fin 5) : CQ c T (Fstar c T) (Gstar c T) (trainQ c k t) := by
  obtain ⟨hh, hx, -, -, hh2, hv, -, -, hd⟩ := fwd_close_star hc hRS ht
  fin_cases k
  · exact hh
  · exact hx
  · exact hh2
  · exact hv
  · exact hd

/-- **The executed output after t ≤ T μP Adam steps converges in probability** to E[v*_t act(h2*_t)]. -/
theorem norm_adam_out_limit {t : ℕ} (ht : t ≤ T) :
    ToConst (M := K T + 1) (fun n Ws => NormNet.netOutN c.act c.εNorm c.γ (run c (init c T Ws) t).W
        (run c (init c T Ws) t).U (run c (init c T Ws) t).v x0)
      (∫ ξ, vv c (uStar c T (Fstar c T) (Gstar c T) ξ) (zStar c T (Fstar c T) (Gstar c T) ξ) t
        * c.act (h2 c (uStar c T (Fstar c T) (Gstar c T) ξ) (zStar c T (Fstar c T) (Gstar c T) ξ) t)
          ∂(stdPi (K T))) := by
  have hlim := momI_lim hc (outerPL_star T hc).1 (outerPL_star T hc).2 hRS (oI t)
  simp_rw [psiRow_oI] at hlim
  have h := ToConst.of_toZero hlim (fwd_close_star hc hRS ht).2.2.2.2.2.2.1
  refine fun ε hε => (h ε hε).congr' (Eventually.of_forall fun n => ?_)
  congr 1
  ext Ws
  simp only [Set.mem_setOf_eq]
  rw [(run_identity (c := c) (T := T) (Ws := Ws) ht).1, momE]
  simp_rw [psiRow_oI]

/-- **Every degree-1 pseudo-Lipschitz average of the network's trained quantities after t ≤ T executed Adam steps
    converges in probability** to its expectation over the limit rows. -/
theorem norm_adam_net_avg_limit {D : ℕ} (sel : Fin D → Fin 5 × ℕ) (hsel : ∀ d, (sel d).2 ≤ T)
    {f : (Fin D → ℝ) → ℝ} {L : ℝ} (hf : PseudoLipschitz f L 1) :
    ToConst (M := K T + 1) (fun n Ws => (∑ i, f fun d => netQ c T Ws (sel d).1 (sel d).2 i) / n)
      (∫ ξ, f (fun d => trainQ c (sel d).1 (sel d).2 (uStar c T (Fstar c T) (Gstar c T) ξ)
        (zStar c T (Fstar c T) (Gstar c T) ξ)) ∂(stdPi (K T))) := by
  have hF := (outerPL_star T hc).1
  have hG := (outerPL_star T hc).2
  have hq : ∀ d, IdealPL c (Fstar c T) (Gstar c T) (trainQ c (sel d).1 (sel d).2) := fun d =>
    idealPL_of_gen hc hF hG (genPL_trainQ hc _ _)
  have hlim := ideal_rows_lln hc T hF hG hRS (fun d => trainQ c (sel d).1 (sel d).2) hq f hf
  have hsq := ideal_rows_lln hc T hF hG hRS (fun d => trainQ c (sel d).1 (sel d).2) hq _ pseudoLipschitz_normSq
  have h := avg_limit_transfer
    (G := fun n Ws i d => trainQ c (sel d).1 (sel d).2 (idA c T (Fstar c T) (Gstar c T) Ws i)
      (idZ c T (Fstar c T) (Gstar c T) Ws i))
    (G' := fun n Ws i d => trainQ c (sel d).1 (sel d).2 (aA c T Ws i) (aZ c T Ws i))
    (fun d => msToZero_comm.1 (trained_close hc hRS (hsel d) (sel d).1)) _ hsq hf _ hlim
  refine fun ε hε => (h ε hε).congr' (Eventually.of_forall fun n => ?_)
  congr 1
  ext Ws
  simp only [Set.mem_setOf_eq]
  simp_rw [netQ_eq Ws (hsel _)]

end TensorEngine.Programs.NormAdamExec

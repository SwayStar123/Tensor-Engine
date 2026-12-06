/- The infinite-width limit of T executed μP Adam steps of the RMS-normalised MLP with a trained gain.

   For the consistent pair of limit outer functions (`Fstar`, `Gstar`), with act and ℓ' Lipschitz, act' bounded and
   given by a Lipschitz piecewise expression e (`RegA`; act' may jump, e.g. relu' = step(var 0)), a Lipschitz positive
   norm scale, and no atom of e along the limit pre-activations (`KinkFree`; no rank or pivot hypothesis: the executed
   program is compared with the frozen ideal program, whose rows obey the piecewise LLN with no pivot hypothesis,
   `IdealPW.lean`), the executed program's output event f_t (`prog_pw_out_limit`) and degree-1 averages of its trained
   rows (`prog_pw_avg_limit`) converge, for any regular program. For the network's program:
   * `norm_adam_pw_out_limit`: the executed output after t ≤ T steps converges in probability to E[v*_t act(h2*_t)];
   * `norm_adam_pw_net_avg_limit`: every degree-1 pseudo-Lipschitz average of the network's trained quantities (h1_t,
     the normalised activation x1_t, h2_t, v_t, δh2_t, the gain g_t; t ≤ T) converges in probability to its
     expectation over the limit rows.
   A Lipschitz act' is the step-free expression `fnE act' (var 0)`, with no kink: `norm_adam_out_limit`,
   `norm_adam_net_avg_limit`. -/
import Mathlib.Probability.Moments.Basic
import TensorEngine.Proofs.NormAdam.CloseInd
import TensorEngine.Proofs.NormAdam.Exist

open MeasureTheory ProbabilityTheory Filter Finset Topology

noncomputable section

namespace TensorEngine.Programs.NormAdamExec

open Stab GenX Limits InProb

/-- The trained row quantities: 0 = h1_t, 1 = x1_t (normalised activation), 2 = h2_t, 3 = v_t, 4 = δh2_t,
    5 = the gain g_t. -/
def trainQ (c : Cfg) [AdamMlp.Plan c.adam] (k : Fin 6) (t : ℕ) : (ℕ → ℝ) → (ℕ → ℝ) → ℝ :=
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

section Rows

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

end Rows

section Entry

variable [AdamMlp.Plan c.adam]

/-- A Lipschitz act' as an expression has no kink. -/
lemma kinkFree_fnE (Fs Gs : OuterFns) : KinkFree c T (NonSmooth.fnE c.dact (.var 0)) Fs Gs :=
  ⟨fun _ _ => AdamMlp.noKink_fnE _, fun _ _ => AdamMlp.noKink_fnE _⟩

/-- The hypotheses for the constructed pair. -/
lemma pwHyp {e : NonSmooth.PExpr 1} (hc : EntryRegA c) (hb : ∃ B, ∀ x, |c.dact x| ≤ B) (he : e.LipWF)
    (hde : ∀ x, e.eval ![x] = c.dact x) (hk : KinkFree c T e (Fstar c T) (Gstar c T)) :
    PwHyp c T e (Fstar c T) (Gstar c T) :=
  ⟨hc, hb, he, hde, (outerPL_star hc he.wf hde T).1, (outerPL_star hc he.wf hde T).2, hk⟩

section Rows

variable {e : NonSmooth.PExpr 1} {Fs Gs : OuterFns} (H : PwHyp c T e Fs Gs)
include H

lemma genPW_trainQ (k : Fin 6) {t : ℕ} (ht : t ≤ T) : GenPW c T Fs Gs (trainQ c k t) := by
  fin_cases k
  · exact genPW_h1 H ht
  · exact genPW_x1 H ht
  · exact genPW_h2 H ht
  · exact genPW_vv H ht
  · exact genPW_dd H ht
  · exact genPW_gm H ht

lemma trained_close (hcons : Consistent c T Fs Gs) {t : ℕ} (ht : t ≤ T) (k : Fin 6) :
    CQ c T Fs Gs (trainQ c k t) := by
  obtain ⟨hh, hg, hx, -, -, hh2, hv, -, -, hd⟩ := fwd_close H hcons ht
  fin_cases k
  · exact hh
  · exact hx
  · exact hh2
  · exact hv
  · exact hd
  · exact hg

end Rows

variable {e : NonSmooth.PExpr 1} (hc : EntryRegA c) (hb : ∃ B, ∀ x, |c.dact x| ≤ B) (he : e.LipWF)
  (hde : ∀ x, e.eval ![x] = c.dact x) (hk : KinkFree c T e (Fstar c T) (Gstar c T))
include hc hb he hde hk

/-- The stored limit moment μ*_t (what the limit program's scale reads) is E[act(h1*_t)²]. -/
lemma mStar_mu {t : ℕ} (ht : t ≤ T) :
    mStar c T (Fstar c T) (Gstar c T) (muI t)
      = ∫ ξ, aa c (uStar c T (Fstar c T) (Gstar c T) ξ) (zStar c T (Fstar c T) (Gstar c T) ξ) t ^ 2 ∂(stdPi (K T)) := by
  rw [mStar_psi (pwHyp hc hb he hde hk).pair (muI_lt_K ht)]
  simp_rw [psiRow_muI]

/-- The executed program's output event f_t (t ≤ T) converges in probability to E[v*_t act(h2*_t)]. -/
theorem prog_pw_out_limit {t : ℕ} (ht : t ≤ T) :
    ToConst (M := K T + 1) (fun n Ws => (∑ l, vv c (aA c T Ws l) (aZ c T Ws l) t
        * c.act (h2 c (aA c T Ws l) (aZ c T Ws l) t)) / n)
      (∫ ξ, vv c (uStar c T (Fstar c T) (Gstar c T) ξ) (zStar c T (Fstar c T) (Gstar c T) ξ) t
        * c.act (h2 c (uStar c T (Fstar c T) (Gstar c T) ξ) (zStar c T (Fstar c T) (Gstar c T) ξ) t)
          ∂(stdPi (K T))) := by
  have H := pwHyp hc hb he hde hk
  have hlim := momI_lim H (oI_lt_K ht).le
  simp_rw [psiRow_oI] at hlim
  have h := ToConst.of_toZero hlim (fwd_close H (consistent_star c T) ht).2.2.2.2.2.2.2.1
  refine fun ε hε => (h ε hε).congr' (Eventually.of_forall fun n => ?_)
  congr 1
  ext Ws
  simp only [Set.mem_ofPred_eq, momE]
  simp_rw [psiRow_oI]

/-- Every degree-1 pseudo-Lipschitz average of the executed program's trained rows (t ≤ T) converges in probability
    to its expectation over the limit rows. -/
theorem prog_pw_avg_limit {D : ℕ} (sel : Fin D → Fin 6 × ℕ) (hsel : ∀ d, (sel d).2 ≤ T)
    {f : (Fin D → ℝ) → ℝ} {L : ℝ} (hf : PseudoLipschitz f L 1) :
    ToConst (M := K T + 1)
      (fun n Ws => (∑ i, f fun d => trainQ c (sel d).1 (sel d).2 (aA c T Ws i) (aZ c T Ws i)) / n)
      (∫ ξ, f (fun d => trainQ c (sel d).1 (sel d).2 (uStar c T (Fstar c T) (Gstar c T) ξ)
        (zStar c T (Fstar c T) (Gstar c T) ξ)) ∂(stdPi (K T))) :=
  have H := pwHyp hc hb he hde hk
  (rowsLLN H).avg_transfer (fun d => genPW_trainQ H _ (hsel d))
    (fun d => trained_close H (consistent_star c T) (hsel d) (sel d).1) hf

omit hc hb he hde hk

end Entry

end Prog

section Net

variable {c : NormAdam.Cfg} {T : ℕ}

lemma netQ_ofNet {n : ℕ} {Ws : Idx (K T + 1) n → ℝ} {t : ℕ} (ht : t ≤ T) (k : Fin 6) (i : Fin n) :
    netQ c T Ws k t i = trainQ c k t (aA c T Ws i) (aZ c T Ws i) :=
  netQ_eq (scaleOK_ofNet T Ws c) ht k i

variable {e : NonSmooth.PExpr 1} (hc : AdamMlp.RegA c.adam) (hb : ∃ B, ∀ x, |c.dact x| ≤ B) (he : e.LipWF)
  (hde : ∀ x, e.eval ![x] = c.dact x) (hd : Lip c.dact) (hεN : 0 < c.εNorm)
  (hk : KinkFree c T e (Fstar c T) (Gstar c T))
include hc hb he hde hεN hk

/-- **The executed output after t ≤ T μP Adam steps converges in probability** to E[v*_t act(h2*_t)]. -/
theorem norm_adam_pw_out_limit {t : ℕ} (ht : t ≤ T) :
    ToConst (M := K T + 1) (fun _ Ws => NormAdam.outN c (run c (init c T Ws) t))
      (∫ ξ, vv c (uStar c T (Fstar c T) (Gstar c T) ξ) (zStar c T (Fstar c T) (Gstar c T) ξ) t
        * c.act (h2 c (uStar c T (Fstar c T) (Gstar c T) ξ) (zStar c T (Fstar c T) (Gstar c T) ξ) t)
          ∂(stdPi (K T))) := by
  refine fun ε hε => (prog_pw_out_limit (regA_ofNet hc hεN) hb he hde hk ht ε hε).congr'
    (Eventually.of_forall fun n => ?_)
  congr 1
  ext Ws
  have h := (run_identity (scaleOK_ofNet T Ws c) ht).1
  simp only [Cfg.ofNet_toCfg] at h
  simp only [Set.mem_ofPred_eq, h, Cfg.ofNet_toCfg]

/-- **Every degree-1 pseudo-Lipschitz average of the network's trained quantities after t ≤ T executed Adam steps
    converges in probability** to its expectation over the limit rows. -/
theorem norm_adam_pw_net_avg_limit {D : ℕ} (sel : Fin D → Fin 6 × ℕ) (hsel : ∀ d, (sel d).2 ≤ T)
    {f : (Fin D → ℝ) → ℝ} {L : ℝ} (hf : PseudoLipschitz f L 1) :
    ToConst (M := K T + 1) (fun n Ws => (∑ i, f fun d => netQ c T Ws (sel d).1 (sel d).2 i) / n)
      (∫ ξ, f (fun d => trainQ c (sel d).1 (sel d).2 (uStar c T (Fstar c T) (Gstar c T) ξ)
        (zStar c T (Fstar c T) (Gstar c T) ξ)) ∂(stdPi (K T))) := by
  refine fun ε hε => (prog_pw_avg_limit (regA_ofNet hc hεN) hb he hde hk sel hsel hf ε hε).congr'
    (Eventually.of_forall fun n => ?_)
  congr 1
  ext Ws
  simp only [Set.mem_ofPred_eq]
  simp_rw [netQ_ofNet (hsel _)]

omit he hde hk
include hd

/-- **A Lipschitz act'**: the executed output converges (act need not be bounded). -/
theorem norm_adam_out_limit {t : ℕ} (ht : t ≤ T) :
    ToConst (M := K T + 1) (fun _ Ws => NormAdam.outN c (run c (init c T Ws) t))
      (∫ ξ, vv c (uStar c T (Fstar c T) (Gstar c T) ξ) (zStar c T (Fstar c T) (Gstar c T) ξ) t
        * c.act (h2 c (uStar c T (Fstar c T) (Gstar c T) ξ) (zStar c T (Fstar c T) (Gstar c T) ξ) t)
          ∂(stdPi (K T))) :=
  norm_adam_pw_out_limit hc hb (AdamMlp.lipWF_fnE hd) (fun _ => rfl) hεN (kinkFree_fnE _ _) ht

/-- **A Lipschitz act'**: every degree-1 pseudo-Lipschitz average of the network's trained quantities converges. -/
theorem norm_adam_net_avg_limit {D : ℕ} (sel : Fin D → Fin 6 × ℕ) (hsel : ∀ d, (sel d).2 ≤ T)
    {f : (Fin D → ℝ) → ℝ} {L : ℝ} (hf : PseudoLipschitz f L 1) :
    ToConst (M := K T + 1) (fun n Ws => (∑ i, f fun d => netQ c T Ws (sel d).1 (sel d).2 i) / n)
      (∫ ξ, f (fun d => trainQ c (sel d).1 (sel d).2 (uStar c T (Fstar c T) (Gstar c T) ξ)
        (zStar c T (Fstar c T) (Gstar c T) ξ)) ∂(stdPi (K T))) :=
  norm_adam_pw_net_avg_limit hc hb (AdamMlp.lipWF_fnE hd) (fun _ => rfl) hεN (kinkFree_fnE _ _) sel hsel hf

end Net

end TensorEngine.Programs.NormAdamExec

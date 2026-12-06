/- The infinite-width limit of T executed μP Adam steps of the MLP with an n × n hidden matrix.

   For the consistent pair of limit outer functions (`Fstar`, `Gstar`), with act and ℓ' Lipschitz, act' bounded and
   given by a Lipschitz piecewise expression e (`RegA`; act' may jump, e.g. relu' = step(var 0)), 0 < β₂ < 1, ε > 0,
   and no atom of e along the limit pre-activations (`KinkFree`; no rank or pivot hypothesis: the executed program is
   compared with the frozen ideal program, whose rows obey the piecewise LLN with no pivot hypothesis, `IdealPW.lean`):
   * `adam_pw_out_limit`: the executed output on x0 after t ≤ T steps converges in probability to
     E[v*_t act(h2*_t)] over the limit rows;
   * `adam_pw_avg_limit`: every degree-1 pseudo-Lipschitz average of the executed rows' trained quantities
     (h1_t, x1_t, h2_t, v_t, δh2_t, t ≤ T) converges in probability to its expectation over the limit rows
     (e.g. the first-layer feature change ms(h1_t − h1_0));
   * `adam_pw_net_avg_limit`: the same for the NETWORK's own fields after t steps (`netQ`: netH1, act(netH1), netH2,
     v, netDelta2 of `run c (init c T Ws) t`), equal to the program's rows by `run_identity`.
   A Lipschitz act' is the step-free expression `fnE act' (var 0)`, with no kink: `adam_out_limit`,
   `adam_net_avg_limit` (act need not be bounded). -/
import Mathlib.Probability.Moments.Basic
import TensorEngine.Proofs.Programs.Adam.CloseInd
import TensorEngine.Proofs.Programs.Adam.Exist

open MeasureTheory ProbabilityTheory Filter Finset Topology

noncomputable section

namespace TensorEngine.Programs.AdamMlp

open Stab GenX Limits InProb

/-- The trained row quantities: 0 = h1_t, 1 = x1_t, 2 = h2_t, 3 = v_t, 4 = δh2_t. -/
def trainQ (c : Cfg) [Plan c] (k : Fin 5) (t : ℕ) : (ℕ → ℝ) → (ℕ → ℝ) → ℝ :=
  ![fun u z => h1 c u z t, fun u z => x1 c u z t, fun u z => h2 c u z t, fun u z => vv c u z t,
    fun u z => dd c u z t] k

/-- The executed network's trained quantities after t steps, at neuron i: 0 = h1_t = netH1, 1 = act(h1_t),
    2 = h2_t = netH2, 3 = the readout weight v_t, 4 = the backprop signal δh2_t = netDelta2. -/
def netQ (c : Cfg) (T : ℕ) {n : ℕ} (Ws : Idx (K T + 1) n → ℝ) (k : Fin 5) (t : ℕ) (i : Fin n) : ℝ :=
  ![netH1 (run c (init c T Ws) t).U x0 i, c.act (netH1 (run c (init c T Ws) t).U x0 i),
    netH2 c.act (run c (init c T Ws) t).W (run c (init c T Ws) t).U x0 i, (run c (init c T Ws) t).v i,
    netDelta2 c.act c.dact c.dl (run c (init c T Ws) t).W (run c (init c T Ws) t).U (run c (init c T Ws) t).v x0 i] k

variable {c : Cfg} {T : ℕ}

lemma netQ_eq {n : ℕ} (Ws : Idx (K T + 1) n → ℝ) {t : ℕ} (ht : t ≤ T) (k : Fin 5) (i : Fin n) :
    netQ c T Ws k t i = trainQ c k t (aA c T Ws i) (aZ c T Ws i) := by
  obtain ⟨-, h1, h2, hv, hd, -⟩ := run_identity (c := c) (T := T) (Ws := Ws) ht
  fin_cases k
  · exact h1 i
  · show c.act _ = c.act _; rw [h1 i]
  · exact h2 i
  · exact hv i
  · exact hd i

section Entry

variable [Plan c]

/-- A Lipschitz act' as an expression has no kink. -/
lemma kinkFree_fnE (Fs Gs : OuterFns) : KinkFree c T (NonSmooth.fnE c.dact (.var 0)) Fs Gs :=
  ⟨fun _ _ => noKink_fnE _, fun _ _ => noKink_fnE _⟩

/-- The hypotheses for the constructed pair. -/
lemma pwHyp {e : NonSmooth.PExpr 1} (hc : EntryRegA c) (hb : ∃ B, ∀ x, |c.dact x| ≤ B) (he : e.LipWF)
    (hde : ∀ x, e.eval ![x] = c.dact x) (hk : KinkFree c T e (Fstar c T) (Gstar c T)) :
    PwHyp c T e (Fstar c T) (Gstar c T) :=
  ⟨hc, hb, he, hde, (outerPL_star hc he.wf hde T).1, (outerPL_star hc he.wf hde T).2, hk⟩

section PW

variable {e : NonSmooth.PExpr 1} {Fs Gs : OuterFns} (H : PwHyp c T e Fs Gs)
include H

lemma genPW_trainQ (k : Fin 5) {t : ℕ} (ht : t ≤ T) : GenPW c T Fs Gs (trainQ c k t) := by
  fin_cases k
  · exact genPW_h1 H ht
  · exact genPW_x1 H ht
  · exact genPW_h2 H ht
  · exact genPW_vv H ht
  · exact genPW_dd H ht

variable (hcons : Consistent c T Fs Gs)
include hcons

lemma trained_close {t : ℕ} (ht : t ≤ T) (k : Fin 5) : CQ c T Fs Gs (trainQ c k t) := by
  have hcols := gvars_close H hcons
  have hS := steps_close H hcons t ht fun s hs => hcols s (by unfold fI K at *; omega)
  have hx := step_h1 H ht hS fun s hs => hcols s (by unfold fI K at *; omega)
  have hm := step_mid H hcons ht hS (fun s hs => hcols s (by unfold oI K at *; omega)) hx
  fin_cases k
  · exact hx.1
  · exact hx.2
  · exact hm.2.1
  · exact hm.2.2.1
  · exact hm.2.2.2.2.2

end PW

variable {e : NonSmooth.PExpr 1} (hc : EntryRegA c) (hb : ∃ B, ∀ x, |c.dact x| ≤ B) (he : e.LipWF)
  (hde : ∀ x, e.eval ![x] = c.dact x) (hk : KinkFree c T e (Fstar c T) (Gstar c T))
include hc hb he hde hk

/-- The output event of an entry-form program converges to the ideal output. -/
theorem entry_pw_out_limit {t : ℕ} (ht : t ≤ T) :
    ToConst (outE c T t)
      (∫ ξ, vv c (uStar c T (Fstar c T) (Gstar c T) ξ) (zStar c T (Fstar c T) (Gstar c T) ξ) t
        * c.act (h2 c (uStar c T (Fstar c T) (Gstar c T) ξ) (zStar c T (Fstar c T) (Gstar c T) ξ) t)
          ∂(stdPi (K T))) :=
  have H := pwHyp hc hb he hde hk
  ToConst.of_toZero (fI_lim H ht) (out_close H (consistent_star c T) ht)

/-- **Every degree-1 pseudo-Lipschitz average of the executed trained quantities converges in probability** to its
    expectation over the limit rows. -/
theorem entry_pw_avg_limit {D : ℕ} (sel : Fin D → Fin 5 × ℕ) (hsel : ∀ d, (sel d).2 ≤ T) {f : (Fin D → ℝ) → ℝ}
    {L : ℝ} (hf : PseudoLipschitz f L 1) :
    ToConst (M := K T + 1) (fun n Ws => (∑ i, f fun d => trainQ c (sel d).1 (sel d).2 (aA c T Ws i) (aZ c T Ws i)) / n)
      (∫ ξ, f (fun d => trainQ c (sel d).1 (sel d).2 (uStar c T (Fstar c T) (Gstar c T) ξ)
        (zStar c T (Fstar c T) (Gstar c T) ξ)) ∂(stdPi (K T))) :=
  have H := pwHyp hc hb he hde hk
  (rowsLLN H).avg_transfer (fun d => genPW_trainQ H _ (hsel d))
    (fun d => trained_close H (consistent_star c T) (hsel d) (sel d).1) hf

end Entry

/-- Under `Reg c` (act' Lipschitz: the step-free expression), the hypotheses for the constructed pair. -/
lemma Reg.pwHyp (hc : Reg c) : PwHyp c T (NonSmooth.fnE c.dact (.var 0)) (Fstar c T) (Gstar c T) :=
  AdamMlp.pwHyp hc.regA hc.dactB (lipWF_fnE hc.dact) (fun _ => rfl) (kinkFree_fnE _ _)

variable {e : NonSmooth.PExpr 1} (hc : RegA c) (hb : ∃ B, ∀ x, |c.dact x| ≤ B) (he : e.LipWF)
  (hde : ∀ x, e.eval ![x] = c.dact x) (hk : KinkFree c T e (Fstar c T) (Gstar c T))
include hc hb he hde hk

/-- **The executed output after t ≤ T μP Adam steps converges in probability** to E[v*_t act(h2*_t)]. -/
theorem adam_pw_out_limit {t : ℕ} (ht : t ≤ T) :
    ToConst (M := K T + 1) (fun n Ws => netOut c.act (run c (init c T Ws) t).W (run c (init c T Ws) t).U
        (run c (init c T Ws) t).v x0)
      (∫ ξ, vv c (uStar c T (Fstar c T) (Gstar c T) ξ) (zStar c T (Fstar c T) (Gstar c T) ξ) t
        * c.act (h2 c (uStar c T (Fstar c T) (Gstar c T) ξ) (zStar c T (Fstar c T) (Gstar c T) ξ) t)
          ∂(stdPi (K T))) := by
  have h := entry_pw_out_limit hc.entry hb he hde hk ht
  refine fun ε hε => (h ε hε).congr' (Eventually.of_forall fun n => ?_)
  congr 1
  ext Ws
  simp only [Set.mem_ofPred_eq]
  rw [(run_identity (c := c) (T := T) (Ws := Ws) ht).1]
  rfl

/-- The entry-form trained-row limit instantiated with Adam. -/
theorem adam_pw_avg_limit {D : ℕ} (sel : Fin D → Fin 5 × ℕ) (hsel : ∀ d, (sel d).2 ≤ T) {f : (Fin D → ℝ) → ℝ}
    {L : ℝ} (hf : PseudoLipschitz f L 1) :
    ToConst (M := K T + 1) (fun n Ws => (∑ i, f fun d => trainQ c (sel d).1 (sel d).2 (aA c T Ws i) (aZ c T Ws i)) / n)
      (∫ ξ, f (fun d => trainQ c (sel d).1 (sel d).2 (uStar c T (Fstar c T) (Gstar c T) ξ)
        (zStar c T (Fstar c T) (Gstar c T) ξ)) ∂(stdPi (K T))) :=
  entry_pw_avg_limit hc.entry hb he hde hk sel hsel hf

/-- **The network's own trained quantities**: every degree-1 pseudo-Lipschitz average of netH1, act(netH1), netH2,
    v, netDelta2 after t ≤ T executed Adam steps converges in probability to its expectation over the limit rows. -/
theorem adam_pw_net_avg_limit {D : ℕ} (sel : Fin D → Fin 5 × ℕ) (hsel : ∀ d, (sel d).2 ≤ T)
    {f : (Fin D → ℝ) → ℝ} {L : ℝ} (hf : PseudoLipschitz f L 1) :
    ToConst (M := K T + 1) (fun n Ws => (∑ i, f fun d => netQ c T Ws (sel d).1 (sel d).2 i) / n)
      (∫ ξ, f (fun d => trainQ c (sel d).1 (sel d).2 (uStar c T (Fstar c T) (Gstar c T) ξ)
        (zStar c T (Fstar c T) (Gstar c T) ξ)) ∂(stdPi (K T))) := by
  have h := adam_pw_avg_limit hc hb he hde hk sel hsel hf
  refine fun ε hε => (h ε hε).congr' (Eventually.of_forall fun n => ?_)
  congr 1
  ext Ws
  simp only [Set.mem_ofPred_eq]
  simp_rw [netQ_eq Ws (hsel _)]

omit he hde hk

variable (hd : Lip c.dact)
include hd

/-- **A Lipschitz act'**: the executed output converges (act need not be bounded). -/
theorem adam_out_limit {t : ℕ} (ht : t ≤ T) :
    ToConst (M := K T + 1) (fun n Ws => netOut c.act (run c (init c T Ws) t).W (run c (init c T Ws) t).U
        (run c (init c T Ws) t).v x0)
      (∫ ξ, vv c (uStar c T (Fstar c T) (Gstar c T) ξ) (zStar c T (Fstar c T) (Gstar c T) ξ) t
        * c.act (h2 c (uStar c T (Fstar c T) (Gstar c T) ξ) (zStar c T (Fstar c T) (Gstar c T) ξ) t)
          ∂(stdPi (K T))) :=
  adam_pw_out_limit hc hb (lipWF_fnE hd) (fun _ => rfl) (kinkFree_fnE _ _) ht

/-- **A Lipschitz act'**: every degree-1 pseudo-Lipschitz average of the network's trained quantities converges. -/
theorem adam_net_avg_limit {D : ℕ} (sel : Fin D → Fin 5 × ℕ) (hsel : ∀ d, (sel d).2 ≤ T) {f : (Fin D → ℝ) → ℝ}
    {L : ℝ} (hf : PseudoLipschitz f L 1) :
    ToConst (M := K T + 1) (fun n Ws => (∑ i, f fun d => netQ c T Ws (sel d).1 (sel d).2 i) / n)
      (∫ ξ, f (fun d => trainQ c (sel d).1 (sel d).2 (uStar c T (Fstar c T) (Gstar c T) ξ)
        (zStar c T (Fstar c T) (Gstar c T) ξ)) ∂(stdPi (K T))) :=
  adam_pw_net_avg_limit hc hb (lipWF_fnE hd) (fun _ => rfl) (kinkFree_fnE _ _) sel hsel hf

omit hc hb hd

/-- `adam_out_limit` under `Reg c`. -/
theorem Reg.adam_out_limit (hc : Reg c) {t : ℕ} (ht : t ≤ T) :
    ToConst (M := K T + 1) (fun n Ws => netOut c.act (run c (init c T Ws) t).W (run c (init c T Ws) t).U
        (run c (init c T Ws) t).v x0)
      (∫ ξ, vv c (uStar c T (Fstar c T) (Gstar c T) ξ) (zStar c T (Fstar c T) (Gstar c T) ξ) t
        * c.act (h2 c (uStar c T (Fstar c T) (Gstar c T) ξ) (zStar c T (Fstar c T) (Gstar c T) ξ) t)
          ∂(stdPi (K T))) :=
  AdamMlp.adam_out_limit hc.regA hc.dactB hc.dact ht

/-- `adam_net_avg_limit` under `Reg c`. -/
theorem Reg.adam_net_avg_limit (hc : Reg c) {D : ℕ} (sel : Fin D → Fin 5 × ℕ) (hsel : ∀ d, (sel d).2 ≤ T)
    {f : (Fin D → ℝ) → ℝ} {L : ℝ} (hf : PseudoLipschitz f L 1) :
    ToConst (M := K T + 1) (fun n Ws => (∑ i, f fun d => netQ c T Ws (sel d).1 (sel d).2 i) / n)
      (∫ ξ, f (fun d => trainQ c (sel d).1 (sel d).2 (uStar c T (Fstar c T) (Gstar c T) ξ)
        (zStar c T (Fstar c T) (Gstar c T) ξ)) ∂(stdPi (K T))) :=
  AdamMlp.adam_net_avg_limit hc.regA hc.dactB hc.dact sel hsel hf

end TensorEngine.Programs.AdamMlp

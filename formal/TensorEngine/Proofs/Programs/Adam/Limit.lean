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
import TensorEngine.Proofs.Programs.Adam.LimOut
import TensorEngine.Proofs.AdamBatch.LimOut
import TensorEngine.Proofs.Programs.Adam.NetBridge
import TensorEngine.Proofs.NetLaw.AdamBatch

open MeasureTheory ProbabilityTheory Filter Finset Topology

noncomputable section

namespace TensorEngine.Programs.AdamMlp

open Stab GenX Limits InProb

/-- The trained row quantities: 0 = h1_t, 1 = x1_t, 2 = h2_t, 3 = v_t, 4 = δh2_t. -/
def trainQ (c : Cfg) (k : Fin 5) (t : ℕ) : (ℕ → ℝ) → (ℕ → ℝ) → ℝ :=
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

/-- A Lipschitz act' as an expression has no kink. -/
lemma kinkFree_fnE (Fs Gs : OuterFns) : KinkFree c T (NonSmooth.fnE c.dact (.var 0)) Fs Gs :=
  ⟨fun _ _ => noKink_fnE _, fun _ _ => noKink_fnE _⟩

/-- The hypotheses for the constructed pair. -/
lemma pwHyp {e : NonSmooth.PExpr 1} (hc : RegA c) (hb : ∃ B, ∀ x, |c.dact x| ≤ B) (he : e.LipWF)
    (hde : ∀ x, e.eval ![x] = c.dact x) (hk : KinkFree c T e (Fstar c T) (Gstar c T)) :
    PwHyp c T e (Fstar c T) (Gstar c T) :=
  ⟨hc, hb, he, hde, (outerPL_star hc he.wf hde T).1, (outerPL_star hc he.wf hde T).2, hk⟩

/-- Under `Reg c` (act' Lipschitz: the step-free expression), the hypotheses for the constructed pair. -/
lemma Reg.pwHyp (hc : Reg c) : PwHyp c T (NonSmooth.fnE c.dact (.var 0)) (Fstar c T) (Gstar c T) :=
  AdamMlp.pwHyp hc.regA hc.dactB (lipWF_fnE hc.dact) (fun _ => rfl) (kinkFree_fnE _ _)

section PW

variable {e : NonSmooth.PExpr 1} {Fs Gs : OuterFns} (H : PwHyp c T e Fs Gs)
include H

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

section Bridge

variable {e : NonSmooth.PExpr 1}

/-- The batch run from the program array is the MLP's run from its reindexed array. -/
lemma castW_run {n : ℕ} (Ws : Idx (AdamBatch.K 1 1 T + 1) n → ℝ) (t : ℕ) :
    toBNet (run c (init c T (castW T Ws)) t) = AdamBatch.run (toBatch c) (AdamBatch.init (toBatch c) T Ws) t := by
  rw [toBNet_run, toBNet_init]

lemma netOut_castW {n : ℕ} (Ws : Idx (AdamBatch.K 1 1 T + 1) n → ℝ) (t : ℕ) :
    netOut c.act (run c (init c T (castW T Ws)) t).W (run c (init c T (castW T Ws)) t).U
        (run c (init c T (castW T Ws)) t).v x0 =
      BatchLimit.netOut c.act (AdamBatch.run (toBatch c) (AdamBatch.init (toBatch c) T Ws) t).W
        (AdamBatch.run (toBatch c) (AdamBatch.init (toBatch c) T Ws) t).U
        (AdamBatch.run (toBatch c) (AdamBatch.init (toBatch c) T Ws) t).v ((toBatch c).xs 0) := by
  have h := congrArg (fun S : AdamBatch.Net n 1 => BatchLimit.netOut c.act S.W S.U S.v (fun _ => 1)) (castW_run (c := c) Ws t)
  simp only [toBNet] at h
  rw [netOut_b] at h
  exact h

lemma netQ_castW {n : ℕ} (Ws : Idx (AdamBatch.K 1 1 T + 1) n → ℝ) (t : ℕ) (k : Fin 5) (i : Fin n) :
    netQ c T (castW T Ws) k t i = AdamBatch.netQ (toBatch c) T Ws k t 0 i := by
  unfold netQ AdamBatch.netQ AdamBatch.netQState
  rw [← castW_run (c := c)]
  fin_cases k
  all_goals simp [toBNet, netH1_b, netH2_b, netDelta2_b, x0]

variable (c T)

/-- The trained row quantities of the MLP at its limit rows are the batch MLP's. -/
lemma trainQ_b (ξ : Fin (AdamBatch.K 1 1 T) → ℝ) {t : ℕ} (ht : t ≤ T) (k : Fin 5) :
    trainQ c k t (uStar c T (Fstar c T) (Gstar c T) (rs ξ)) (zStar c T (Fstar c T) (Gstar c T) (rs ξ)) =
      AdamBatch.trainQ (toBatch c) k t 0 (AdamBatch.uStar (toBatch c) T (AdamBatch.Fstar (toBatch c) T)
        (AdamBatch.Gstar (toBatch c) T) ξ) (AdamBatch.zStar (toBatch c) T (AdamBatch.Fstar (toBatch c) T)
        (AdamBatch.Gstar (toBatch c) T) ξ) := by
  obtain ⟨hu, hz⟩ := rows_b c ξ
  fin_cases k
  · refine (h1_congr _ _ _ _ t (fun i hi => hu i (by unfold fI at hi; omega))
      (fun e he => hz e (by omega))
    ).trans (h1_toBatch c _ _ t).symm
  · refine (x1_congr _ _ _ _ t (fun i hi => hu i (by unfold fI at hi; omega))
      (fun e he => hz e (by omega))
    ).trans (x1_toBatch c _ _ t).symm
  · refine (h2_congr _ _ _ _ t (fun i hi => hu i (by unfold oI at hi; omega))
      (fun e he => hz e (by omega))
    ).trans (h2_toBatch c _ _ t).symm
  · refine (vv_congr _ _ _ _ t (fun i hi => hu i (by unfold fI at hi; omega))
      (fun e he => hz e (by omega))
    ).trans (vv_toBatch c _ _ t).symm
  · refine (dd_congr _ _ _ _ t (fun i hi => hu i (by unfold oI at hi; omega))
      (fun e he => hz e (by omega))
    ).trans (dd_toBatch c _ _ t).symm

/-- No atom of e along the MLP's limit pre-activations is none along the batch MLP's. -/
lemma kinkFree_b (hk : KinkFree c T e (Fstar c T) (Gstar c T)) :
    AdamBatch.KinkFree (toBatch c) T e (AdamBatch.Fstar (toBatch c) T) (AdamBatch.Gstar (toBatch c) T) := by
  intro b hb
  obtain rfl : b = 0 := Nat.lt_one_iff.1 hb
  refine ⟨fun r hr => ?_, fun t ht => ?_⟩
  · have h := (noKinkAtom_restrict (K_batch T) (K_le_batch T) (fun ξ => ![h1 c (uStar c T (Fstar c T) (Gstar c T) ξ)
      (zStar c T (Fstar c T) (Gstar c T) ξ) r]) e).2 (hk.1 r hr)
    convert h using 1
    exact funext fun ξ => congrArg (fun x => ![x]) (trainQ_b c T ξ hr.le 0).symm
  · have h := (noKinkAtom_restrict (K_batch T) (K_le_batch T) (fun ξ => ![h2 c (uStar c T (Fstar c T) (Gstar c T) ξ)
      (zStar c T (Fstar c T) (Gstar c T) ξ) t]) e).2 (hk.2 t ht)
    convert h using 1
    exact funext fun ξ => congrArg (fun x => ![x]) (trainQ_b c T ξ ht 2).symm

/-- The limit output of the batch MLP at B = 1 is the MLP's. -/
lemma outStar_b {t : ℕ} (ht : t ≤ T) :
    AdamBatch.outStar (toBatch c) T (AdamBatch.Fstar (toBatch c) T) (AdamBatch.Gstar (toBatch c) T) t 0 =
      outStar c T (Fstar c T) (Gstar c T) t := by
  unfold AdamBatch.outStar outStar
  rw [← integral_stdPi_restrict (K_batch T) (K_le_batch T)]
  refine integral_congr_ae (Filter.Eventually.of_forall fun ξ => ?_)
  exact (congrArg₂ (· * c.act ·) (trainQ_b c T ξ ht 3) (trainQ_b c T ξ ht 2)).symm

/-- No atom of h1* along the batch MLP's rows is none along the MLP's. -/
lemma null_h1_b {r : ℕ} (hr : r ≤ T)
    (h : stdPi (AdamBatch.K 1 1 T) {ξ | AdamBatch.h1 (toBatch c) (AdamBatch.uStar (toBatch c) T
      (AdamBatch.Fstar (toBatch c) T) (AdamBatch.Gstar (toBatch c) T) ξ) (AdamBatch.zStar (toBatch c) T
      (AdamBatch.Fstar (toBatch c) T) (AdamBatch.Gstar (toBatch c) T) ξ) r 0 = 0} = 0) :
    stdPi (K T) {ξ | h1 c (uStar c T (Fstar c T) (Gstar c T) ξ) (zStar c T (Fstar c T) (Gstar c T) ξ) r = 0} = 0 := by
  rw [← stdPi_restrict_preimage (K_batch T) (K_le_batch T)]
  convert h using 2
  ext ξ
  exact Iff.of_eq (congrArg (· = 0) (trainQ_b c T ξ hr 0))

/-- No atom of h2* along the batch MLP's rows is none along the MLP's. -/
lemma null_h2_b {t : ℕ} (ht : t ≤ T)
    (h : stdPi (AdamBatch.K 1 1 T) {ξ | AdamBatch.h2 (toBatch c) (AdamBatch.uStar (toBatch c) T
      (AdamBatch.Fstar (toBatch c) T) (AdamBatch.Gstar (toBatch c) T) ξ) (AdamBatch.zStar (toBatch c) T
      (AdamBatch.Fstar (toBatch c) T) (AdamBatch.Gstar (toBatch c) T) ξ) t 0 = 0} = 0) :
    stdPi (K T) {ξ | h2 c (uStar c T (Fstar c T) (Gstar c T) ξ) (zStar c T (Fstar c T) (Gstar c T) ξ) t = 0} = 0 := by
  rw [← stdPi_restrict_preimage (K_batch T) (K_le_batch T)]
  convert h using 2
  ext ξ
  exact Iff.of_eq (congrArg (· = 0) (trainQ_b c T ξ ht 2))

end Bridge


section Limits

variable {e : NonSmooth.PExpr 1}

lemma regA_b (hc : RegA c) : AdamBatch.RegA (toBatch c) := ⟨hc.act, fun _ _ => hc.dl, hc.β₂pos, hc.β₂lt, hc.εpos⟩

lemma measurable_dact (he : e.LipWF) (hde : ∀ x, e.eval ![x] = c.dact x) : Measurable c.dact := by
  rw [show c.dact = fun x => e.eval ![x] from funext fun x => (hde x).symm]
  exact (NonSmooth.PExpr.measurable_eval e he.wf).comp (measurable_pi_iff.2 fun i => by fin_cases i; exact measurable_id)

lemma out_of_batch (ha : Measurable c.act) (hd : Measurable c.dact) (hl : Measurable c.dl) {t : ℕ} (ht : t ≤ T)
    (h : ToConst (M := AdamBatch.K 1 1 T + 1) (fun _ Ws => BatchLimit.netOut c.act
        (AdamBatch.run (toBatch c) (AdamBatch.init (toBatch c) T Ws) t).W
        (AdamBatch.run (toBatch c) (AdamBatch.init (toBatch c) T Ws) t).U
        (AdamBatch.run (toBatch c) (AdamBatch.init (toBatch c) T Ws) t).v ((toBatch c).xs 0))
      (AdamBatch.outStar (toBatch c) T (AdamBatch.Fstar (toBatch c) T) (AdamBatch.Gstar (toBatch c) T) t 0)) :
    ToConst (M := K T + 1) (fun _ Ws => netOut c.act (run c (init c T Ws) t).W (run c (init c T Ws) t).U
        (run c (init c T Ws) t).v x0) (outStar c T (Fstar c T) (Gstar c T) t) := by
  rw [outStar_b c T ht] at h
  refine toConst_reindex (ι := Fin.castLE (K_lt_batch T)) (fun x y h => by simpa using h)
    (fun _ Ws => netOut_castW Ws t) (fun n => ?_) h
  exact AdamBatch.measurable_init_obs (c := toBatch c) (T := T) (F := fun _ S => BatchLimit.netOut c.act
    (AdamBatch.run (toBatch c) S t).W (AdamBatch.run (toBatch c) S t).U (AdamBatch.run (toBatch c) S t).v
    ((toBatch c).xs 0)) (fun _ => AdamBatch.measurable_netOut ha hd
    (fun _ _ => hl) t 0) n

lemma avg_of_batch (ha : Measurable c.act) (hd : Measurable c.dact) (hl : Measurable c.dl) {D : ℕ}
    (sel : Fin D → Fin 5 × ℕ) (hsel : ∀ d, (sel d).2 ≤ T) {f : (Fin D → ℝ) → ℝ} {L : ℝ}
    (hf : PseudoLipschitz f L 1)
    (h : ToConst (M := AdamBatch.K 1 1 T + 1)
      (fun n Ws => (∑ i, f fun d => AdamBatch.netQ (toBatch c) T Ws (sel d).1 (sel d).2 0 i) / n) (∫ ξ, f (fun d => AdamBatch.trainQ (toBatch c) (sel d).1 (sel d).2 0
        (AdamBatch.uStar (toBatch c) T (AdamBatch.Fstar (toBatch c) T) (AdamBatch.Gstar (toBatch c) T) ξ)
        (AdamBatch.zStar (toBatch c) T (AdamBatch.Fstar (toBatch c) T) (AdamBatch.Gstar (toBatch c) T) ξ))
        ∂(stdPi (AdamBatch.K 1 1 T)))) :
    ToConst (M := K T + 1) (fun n Ws => (∑ i, f fun d => netQ c T Ws (sel d).1 (sel d).2 i) / n)
      (∫ ξ, f (fun d => trainQ c (sel d).1 (sel d).2 (uStar c T (Fstar c T) (Gstar c T) ξ)
        (zStar c T (Fstar c T) (Gstar c T) ξ)) ∂(stdPi (K T))) := by
  let sel' : Fin D → Fin 5 × ℕ × ℕ := fun d => ((sel d).1, (sel d).2, 0)
  have hB : ∀ d, (sel' d).2.2 < (toBatch c).B := fun _ => one_pos
  have hL : ∫ ξ, f (fun d => AdamBatch.trainQ (toBatch c) (sel d).1 (sel d).2 0
        (AdamBatch.uStar (toBatch c) T (AdamBatch.Fstar (toBatch c) T) (AdamBatch.Gstar (toBatch c) T) ξ)
        (AdamBatch.zStar (toBatch c) T (AdamBatch.Fstar (toBatch c) T) (AdamBatch.Gstar (toBatch c) T) ξ))
        ∂(stdPi (AdamBatch.K 1 1 T)) = ∫ ξ, f (fun d => trainQ c (sel d).1 (sel d).2
        (uStar c T (Fstar c T) (Gstar c T) ξ) (zStar c T (Fstar c T) (Gstar c T) ξ)) ∂(stdPi (K T)) := by
    rw [← integral_stdPi_restrict (K_batch T) (K_le_batch T)]
    exact integral_congr_ae (Filter.Eventually.of_forall fun ξ =>
      congrArg f (funext fun d => (trainQ_b c T ξ (hsel d) (sel d).1).symm))
  rw [hL] at h
  refine toConst_reindex (ι := Fin.castLE (K_lt_batch T)) (fun x y h => by simpa using h)
    (fun n Ws => ?_) (fun n => ?_) h
  · exact congrArg (· / (n : ℝ)) (Finset.sum_congr rfl fun i _ => congrArg f (funext fun d => netQ_castW Ws _ _ i))
  · exact AdamBatch.measurable_init_obs (c := toBatch c) (T := T) (F := fun n S => (∑ i, f fun d =>
      AdamBatch.netQState (toBatch c) (AdamBatch.run (toBatch c) S (sel' d).2.1) (sel' d).1 (sel' d).2.2 i) / n)
      (fun n => AdamBatch.measurable_netAvg ha hd (fun _ _ => hl)
        sel' hB hf) n

theorem adam_pw_out_limit (hc : RegA c) (hb : ∃ B, ∀ x, |c.dact x| ≤ B) (he : e.LipWF)
    (hde : ∀ x, e.eval ![x] = c.dact x) (hk : KinkFree c T e (Fstar c T) (Gstar c T)) {t : ℕ} (ht : t ≤ T) :
    ToConst (M := K T + 1) (fun _ Ws => netOut c.act (run c (init c T Ws) t).W (run c (init c T Ws) t).U
        (run c (init c T Ws) t).v x0)
      (∫ ξ, vv c (uStar c T (Fstar c T) (Gstar c T) ξ) (zStar c T (Fstar c T) (Gstar c T) ξ) t
        * c.act (h2 c (uStar c T (Fstar c T) (Gstar c T) ξ) (zStar c T (Fstar c T) (Gstar c T) ξ) t)
          ∂(stdPi (K T))) := by
  exact out_of_batch (Lip.continuous hc.act).measurable (measurable_dact he hde) (Lip.continuous hc.dl).measurable ht
    (AdamBatch.adam_pw_out_limit (c := toBatch c) (regA_b hc) hb he hde (kinkFree_b c T hk) (t := t) (b := 0) ht one_pos)

/-- **The network's own trained quantities**: every degree-1 pseudo-Lipschitz average of netH1, act(netH1), netH2,
    v, netDelta2 after t ≤ T executed Adam steps converges in probability to its expectation over the limit rows. -/
theorem adam_pw_net_avg_limit (hc : RegA c) (hb : ∃ B, ∀ x, |c.dact x| ≤ B) (he : e.LipWF)
    (hde : ∀ x, e.eval ![x] = c.dact x) (hk : KinkFree c T e (Fstar c T) (Gstar c T)) {D : ℕ}
    (sel : Fin D → Fin 5 × ℕ) (hsel : ∀ d, (sel d).2 ≤ T) {f : (Fin D → ℝ) → ℝ} {L : ℝ}
    (hf : PseudoLipschitz f L 1) :
    ToConst (M := K T + 1) (fun n Ws => (∑ i, f fun d => netQ c T Ws (sel d).1 (sel d).2 i) / n)
      (∫ ξ, f (fun d => trainQ c (sel d).1 (sel d).2 (uStar c T (Fstar c T) (Gstar c T) ξ)
        (zStar c T (Fstar c T) (Gstar c T) ξ)) ∂(stdPi (K T))) := by
  refine avg_of_batch (Lip.continuous hc.act).measurable (measurable_dact he hde) (Lip.continuous hc.dl).measurable
    sel hsel hf ?_
  exact AdamBatch.adam_pw_net_avg_limit (c := toBatch c) (regA_b hc) hb he hde (kinkFree_b c T hk)
    (fun d => ((sel d).1, (sel d).2, 0)) hsel (fun _ => one_pos) hf

section Lip

variable (hc : RegA c) (hb : ∃ B, ∀ x, |c.dact x| ≤ B) (hd : Lip c.dact)
include hc hb hd


/-- **A Lipschitz act'**: the executed output converges (act need not be bounded). -/
theorem adam_out_limit {t : ℕ} (ht : t ≤ T) :
    ToConst (M := K T + 1) (fun _ Ws => netOut c.act (run c (init c T Ws) t).W (run c (init c T Ws) t).U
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
    ToConst (M := K T + 1) (fun _ Ws => netOut c.act (run c (init c T Ws) t).W (run c (init c T Ws) t).U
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


end Lip

end Limits

end TensorEngine.Programs.AdamMlp

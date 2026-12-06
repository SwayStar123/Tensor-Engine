/- The infinite-width limit of T executed μP Adam steps of the MLP with an n × n hidden matrix on a batch of B inputs.

   For the consistent pair of limit outer functions (`Fstar`, `Gstar`), with act and ℓ'_b (b < B) Lipschitz, act'
   bounded and given by a Lipschitz piecewise expression e (`RegA`; act' may jump, e.g. relu' = step(var 0)),
   0 < β₂ < 1, ε > 0, and no atom of e along the limit pre-activations (`KinkFree`; no rank or pivot hypothesis: the
   executed program is compared with the frozen ideal program, whose rows obey the piecewise LLN with no pivot
   hypothesis, `IdealPW.lean`):
   * `adam_pw_out_limit`: the executed output on every training input x_b after t ≤ T steps converges in probability
     to E[v*_t act(h2*_(t,b))] over the limit rows;
   * `adam_pw_avg_limit`: every degree-1 pseudo-Lipschitz average of the executed rows' trained quantities
     (h1_(t,b), x1_(t,b), h2_(t,b), v_t, δh2_(t,b), t ≤ T, b < B) converges in probability to its expectation over
     the limit rows (e.g. the first-layer feature change ms(h1_(t,b) − h1_(0,b)));
   * `adam_pw_net_avg_limit`: the same for the NETWORK's own fields after t steps (`netQ`: BatchLimit.netH1,
     act(BatchLimit.netH1), BatchLimit.netH2, v, BatchLimit.netDelta2 of `run c (init c T Ws) t` on x_b), equal to the
     program's rows by `run_identity`.
   A Lipschitz act' is the step-free expression `fnE act' (var 0)`, with no kink: `adam_out_limit`,
   `adam_net_avg_limit` (act need not be bounded), and their `Reg` forms `Reg.adam_out_limit`,
   `Reg.adam_net_avg_limit`.

   Proof sketch: the executed program (`Exec.lean`) and the frozen ideal program run on the same matrices; by
   induction over the instructions every input difference is small in mean square (`Stab.gvars_msClose`, operator
   norm of the Gaussian matrices ≤ 8, `CloseInd.lean`): row functions are Lipschitz compositions (the batch means
   are finite sums), act' of a close pre-activation is close when e has no atom along its limit (`CQ_dact`), products
   of a bounded factor with one whose ideal version has a bounded fourth moment, the output average of a product of
   two unbounded close factors, the scalars ℓ'_b(f_(t,b)) converge to ℓ'_b(m*) (the executed output tends to m*,
   `mStar_oI`), and each outer average is close to the same average over the ideal rows, which is close to its limit
   Fs / Gs of the row (`Outer.outer_lln`). The ideal rows obey the law of large numbers for piecewise row
   functionals with no rank hypothesis (`rowsLLN`). -/
import Mathlib.Probability.Moments.Basic
import TensorEngine.Proofs.AdamBatch.CloseInd
import TensorEngine.Proofs.AdamBatch.Exist

open MeasureTheory ProbabilityTheory Filter Finset Topology


noncomputable section

namespace TensorEngine.Programs.AdamBatch

open Stab GenX Limits InProb

variable {d : ℕ}

/-- The trained row quantities of slot (t, b): 0 = h1_(t,b), 1 = x1_(t,b), 2 = h2_(t,b), 3 = v_t (any b),
    4 = δh2_(t,b). -/
def trainQ (c : Cfg d) [AdamMlp.Plan c.ad] (k : Fin 5) (t b : ℕ) : (ℕ → ℝ) → (ℕ → ℝ) → ℝ :=
  ![fun u z => h1 c u z t b, fun u z => x1 c u z t b, fun u z => h2 c u z t b, fun u z => vv c u z t,
    fun u z => dd c u z t b] k

/-- A selectable trained quantity of a network state on sample `b`. -/
def netQState (c : Cfg d) {n : ℕ} (S : Net n d) (k : Fin 5) (b : ℕ) (i : Fin n) : ℝ :=
  ![BatchLimit.netH1 S.U (c.xs b) i, c.act (BatchLimit.netH1 S.U (c.xs b) i), BatchLimit.netH2 c.act S.W S.U (c.xs b) i, S.v i,
    BatchLimit.netDelta2 c.act c.dact (c.dl b) S.W S.U S.v (c.xs b) i] k

/-- The executed network's trained quantities after t steps on x_b, at neuron i: 0 = h1_(t,b) = BatchLimit.netH1,
    1 = act(h1), 2 = h2 = BatchLimit.netH2, 3 = the readout weight v_t, 4 = the backprop signal δh2 = BatchLimit.netDelta2. -/
def netQ (c : Cfg d) (T : ℕ) {n : ℕ} (Ws : Idx (K c.B d T + 1) n → ℝ) (k : Fin 5) (t b : ℕ) (i : Fin n) : ℝ :=
  netQState c (run c (init c T Ws) t) k b i

variable {c : Cfg d} {T : ℕ}

lemma netQ_eq {n : ℕ} (Ws : Idx (K c.B d T + 1) n → ℝ) {t b : ℕ} (ht : t ≤ T) (hb : b < c.B) (k : Fin 5)
    (i : Fin n) : netQ c T Ws k t b i = trainQ c k t b (aA c T Ws i) (aZ c T Ws i) := by
  obtain ⟨-, hv, hrest⟩ := run_identity (c := c) (T := T) (Ws := Ws) ht
  obtain ⟨-, h1, h2, hd, -⟩ := hrest b hb
  fin_cases k
  · exact h1 i
  · show c.act _ = c.act _; rw [h1 i]
  · exact h2 i
  · exact hv i
  · exact hd i

section Entry

variable [AdamMlp.Plan c.ad]

/-- A Lipschitz act' as an expression has no kink. -/
lemma kinkFree_fnE (Fs Gs : OuterFns c.B) : KinkFree c T (NonSmooth.fnE c.dact (.var 0)) Fs Gs :=
  fun _ _ => ⟨fun _ _ => AdamMlp.noKink_fnE _, fun _ _ => AdamMlp.noKink_fnE _⟩

/-- The hypotheses for the constructed pair. -/
lemma pwHyp {e : NonSmooth.PExpr 1} (hc : EntryRegA c) (hdb : ∃ B, ∀ x, |c.dact x| ≤ B) (he : e.LipWF)
    (hde : ∀ x, e.eval ![x] = c.dact x) (hk : KinkFree c T e (Fstar c T) (Gstar c T)) :
    PwHyp c T e (Fstar c T) (Gstar c T) :=
  ⟨hc, hdb, he, hde, (outerPL_star hc he.wf hde T).1, (outerPL_star hc he.wf hde T).2, hk⟩

section PW

variable {e : NonSmooth.PExpr 1} {Fs Gs : OuterFns c.B} (H : PwHyp c T e Fs Gs)
include H

lemma genPW_trainQ (k : Fin 5) {t b : ℕ} (ht : t ≤ T) (hb : b < c.B) : GenPW c T Fs Gs (trainQ c k t b) := by
  fin_cases k
  · exact genPW_h1 H ht b
  · exact genPW_x1 H ht b
  · exact genPW_h2 H ht hb
  · exact genPW_vv H ht
  · exact genPW_dd H ht hb

variable (hcons : Consistent c T Fs Gs)
include hcons

lemma trained_close {t b : ℕ} (ht : t ≤ T) (hb : b < c.B) (k : Fin 5) : CQ c T Fs Gs (trainQ c k t b) := by
  have hS := stepClose_all H hcons ht
  fin_cases k
  · exact hS.2.1 b hb
  · exact hS.2.2.1 b hb
  · exact hS.2.2.2.1 b hb
  · exact hS.2.2.2.2.1
  · exact hS.2.2.2.2.2.1 b hb

end PW

variable {e : NonSmooth.PExpr 1} (hc : EntryRegA c) (hdb : ∃ B, ∀ x, |c.dact x| ≤ B) (he : e.LipWF)
  (hde : ∀ x, e.eval ![x] = c.dact x) (hk : KinkFree c T e (Fstar c T) (Gstar c T))
include hc hdb he hde hk

/-- The output event of an entry-form batch program converges to the ideal output. -/
theorem entry_pw_out_limit {t b : ℕ} (ht : t ≤ T) (hb : b < c.B) :
    ToConst (outE c T t b)
      (∫ ξ, vv c (uStar c T (Fstar c T) (Gstar c T) ξ) (zStar c T (Fstar c T) (Gstar c T) ξ) t
        * c.act (h2 c (uStar c T (Fstar c T) (Gstar c T) ξ) (zStar c T (Fstar c T) (Gstar c T) ξ) t b)
          ∂(stdPi (K c.B d T))) :=
  have H := pwHyp hc hdb he hde hk
  have hS := stepClose_all H (consistent_star c T) ht
  ToConst.of_toZero (fI_lim H ht hb) (hS.2.2.2.2.2.2.2.2.2.2 b hb)

/-- **Every degree-1 pseudo-Lipschitz average of the executed trained quantities converges in probability** to its
    expectation over the limit rows. -/
theorem entry_pw_avg_limit {D : ℕ} (sel : Fin D → Fin 5 × ℕ × ℕ) (hsel : ∀ e, (sel e).2.1 ≤ T)
    (hselB : ∀ e, (sel e).2.2 < c.B) {f : (Fin D → ℝ) → ℝ} {L : ℝ} (hf : PseudoLipschitz f L 1) :
    ToConst (M := K c.B d T + 1)
      (fun n Ws => (∑ i, f fun e => trainQ c (sel e).1 (sel e).2.1 (sel e).2.2 (aA c T Ws i) (aZ c T Ws i)) / n)
      (∫ ξ, f (fun e => trainQ c (sel e).1 (sel e).2.1 (sel e).2.2 (uStar c T (Fstar c T) (Gstar c T) ξ)
        (zStar c T (Fstar c T) (Gstar c T) ξ)) ∂(stdPi (K c.B d T))) :=
  have H := pwHyp hc hdb he hde hk
  (rowsLLN H).avg_transfer (fun e => genPW_trainQ H _ (hsel e) (hselB e))
    (fun e => trained_close H (consistent_star c T) (hsel e) (hselB e) (sel e).1) hf

end Entry

/-- Under `Reg c` (act' Lipschitz: the step-free expression), the hypotheses for the constructed pair. -/
lemma Reg.pwHyp (hc : Reg c) : PwHyp c T (NonSmooth.fnE c.dact (.var 0)) (Fstar c T) (Gstar c T) :=
  AdamBatch.pwHyp hc.regA hc.dactB (AdamMlp.lipWF_fnE hc.dact) (fun _ => rfl) (kinkFree_fnE _ _)

variable {e : NonSmooth.PExpr 1} (hc : RegA c) (hdb : ∃ B, ∀ x, |c.dact x| ≤ B) (he : e.LipWF)
  (hde : ∀ x, e.eval ![x] = c.dact x) (hk : KinkFree c T e (Fstar c T) (Gstar c T))
include hc hdb he hde hk

/-- **The executed output on x_b after t ≤ T μP Adam steps converges in probability** to E[v*_t act(h2*_(t,b))]. -/
theorem adam_pw_out_limit {t b : ℕ} (ht : t ≤ T) (hb : b < c.B) :
    ToConst (M := K c.B d T + 1) (fun _ Ws => BatchLimit.netOut c.act (run c (init c T Ws) t).W
        (run c (init c T Ws) t).U (run c (init c T Ws) t).v (c.xs b))
      (∫ ξ, vv c (uStar c T (Fstar c T) (Gstar c T) ξ) (zStar c T (Fstar c T) (Gstar c T) ξ) t
        * c.act (h2 c (uStar c T (Fstar c T) (Gstar c T) ξ) (zStar c T (Fstar c T) (Gstar c T) ξ) t b)
          ∂(stdPi (K c.B d T))) := by
  have h := entry_pw_out_limit hc.entry hdb he hde hk ht hb
  refine fun ε hε => (h ε hε).congr' (Eventually.of_forall fun n => ?_)
  congr 1
  ext Ws
  simp only [Set.mem_ofPred_eq]
  rw [(run_identity (c := c) (T := T) (Ws := Ws) ht).2.2 b hb |>.1]
  rfl

/-- The entry-form trained-row limit instantiated with Adam. -/
theorem adam_pw_avg_limit {D : ℕ} (sel : Fin D → Fin 5 × ℕ × ℕ) (hsel : ∀ e, (sel e).2.1 ≤ T)
    (hselB : ∀ e, (sel e).2.2 < c.B) {f : (Fin D → ℝ) → ℝ} {L : ℝ} (hf : PseudoLipschitz f L 1) :
    ToConst (M := K c.B d T + 1)
      (fun n Ws => (∑ i, f fun e => trainQ c (sel e).1 (sel e).2.1 (sel e).2.2 (aA c T Ws i) (aZ c T Ws i)) / n)
      (∫ ξ, f (fun e => trainQ c (sel e).1 (sel e).2.1 (sel e).2.2 (uStar c T (Fstar c T) (Gstar c T) ξ)
        (zStar c T (Fstar c T) (Gstar c T) ξ)) ∂(stdPi (K c.B d T))) :=
  entry_pw_avg_limit hc.entry hdb he hde hk sel hsel hselB hf

/-- **The network's own trained quantities**: every degree-1 pseudo-Lipschitz average of BatchLimit.netH1,
    act(BatchLimit.netH1), BatchLimit.netH2, v, BatchLimit.netDelta2 (on the training inputs x_b) after t ≤ T executed
    Adam steps converges in probability to its expectation over the limit rows. -/
theorem adam_pw_net_avg_limit {D : ℕ} (sel : Fin D → Fin 5 × ℕ × ℕ) (hsel : ∀ e, (sel e).2.1 ≤ T)
    (hselB : ∀ e, (sel e).2.2 < c.B) {f : (Fin D → ℝ) → ℝ} {L : ℝ}
    (hf : PseudoLipschitz f L 1) :
    ToConst (M := K c.B d T + 1)
      (fun n Ws => (∑ i, f fun e => netQ c T Ws (sel e).1 (sel e).2.1 (sel e).2.2 i) / n)
      (∫ ξ, f (fun e => trainQ c (sel e).1 (sel e).2.1 (sel e).2.2 (uStar c T (Fstar c T) (Gstar c T) ξ)
        (zStar c T (Fstar c T) (Gstar c T) ξ)) ∂(stdPi (K c.B d T))) := by
  have h := adam_pw_avg_limit hc hdb he hde hk sel hsel hselB hf
  refine fun ε hε => (h ε hε).congr' (Eventually.of_forall fun n => ?_)
  congr 1
  ext Ws
  simp only [Set.mem_ofPred_eq]
  simp_rw [netQ_eq Ws (hsel _) (hselB _)]

omit he hde hk

variable (hd : Lip c.dact)
include hd

/-- **A Lipschitz act'**: the executed output converges (act need not be bounded). -/
theorem adam_out_limit {t b : ℕ} (ht : t ≤ T) (hb : b < c.B) :
    ToConst (M := K c.B d T + 1) (fun _ Ws => BatchLimit.netOut c.act (run c (init c T Ws) t).W
        (run c (init c T Ws) t).U (run c (init c T Ws) t).v (c.xs b))
      (∫ ξ, vv c (uStar c T (Fstar c T) (Gstar c T) ξ) (zStar c T (Fstar c T) (Gstar c T) ξ) t
        * c.act (h2 c (uStar c T (Fstar c T) (Gstar c T) ξ) (zStar c T (Fstar c T) (Gstar c T) ξ) t b)
          ∂(stdPi (K c.B d T))) :=
  adam_pw_out_limit hc hdb (AdamMlp.lipWF_fnE hd) (fun _ => rfl) (kinkFree_fnE _ _) ht hb

/-- **A Lipschitz act'**: every degree-1 pseudo-Lipschitz average of the network's trained quantities converges. -/
theorem adam_net_avg_limit {D : ℕ} (sel : Fin D → Fin 5 × ℕ × ℕ) (hsel : ∀ e, (sel e).2.1 ≤ T)
    (hselB : ∀ e, (sel e).2.2 < c.B) {f : (Fin D → ℝ) → ℝ} {L : ℝ}
    (hf : PseudoLipschitz f L 1) :
    ToConst (M := K c.B d T + 1)
      (fun n Ws => (∑ i, f fun e => netQ c T Ws (sel e).1 (sel e).2.1 (sel e).2.2 i) / n)
      (∫ ξ, f (fun e => trainQ c (sel e).1 (sel e).2.1 (sel e).2.2 (uStar c T (Fstar c T) (Gstar c T) ξ)
        (zStar c T (Fstar c T) (Gstar c T) ξ)) ∂(stdPi (K c.B d T))) :=
  adam_pw_net_avg_limit hc hdb (AdamMlp.lipWF_fnE hd) (fun _ => rfl) (kinkFree_fnE _ _) sel hsel hselB hf

omit hc hdb hd

/-- `adam_out_limit` under `Reg c`. -/
theorem Reg.adam_out_limit (hc : Reg c) {t b : ℕ} (ht : t ≤ T) (hb : b < c.B) :
    ToConst (M := K c.B d T + 1) (fun _ Ws => BatchLimit.netOut c.act (run c (init c T Ws) t).W
        (run c (init c T Ws) t).U (run c (init c T Ws) t).v (c.xs b))
      (∫ ξ, vv c (uStar c T (Fstar c T) (Gstar c T) ξ) (zStar c T (Fstar c T) (Gstar c T) ξ) t
        * c.act (h2 c (uStar c T (Fstar c T) (Gstar c T) ξ) (zStar c T (Fstar c T) (Gstar c T) ξ) t b)
          ∂(stdPi (K c.B d T))) :=
  AdamBatch.adam_out_limit hc.regA hc.dactB hc.dact ht hb

/-- `adam_net_avg_limit` under `Reg c`. -/
theorem Reg.adam_net_avg_limit (hc : Reg c) {D : ℕ} (sel : Fin D → Fin 5 × ℕ × ℕ)
    (hsel : ∀ e, (sel e).2.1 ≤ T) (hselB : ∀ e, (sel e).2.2 < c.B) {f : (Fin D → ℝ) → ℝ} {L : ℝ}
    (hf : PseudoLipschitz f L 1) :
    ToConst (M := K c.B d T + 1)
      (fun n Ws => (∑ i, f fun e => netQ c T Ws (sel e).1 (sel e).2.1 (sel e).2.2 i) / n)
      (∫ ξ, f (fun e => trainQ c (sel e).1 (sel e).2.1 (sel e).2.2 (uStar c T (Fstar c T) (Gstar c T) ξ)
        (zStar c T (Fstar c T) (Gstar c T) ξ)) ∂(stdPi (K c.B d T))) :=
  AdamBatch.adam_net_avg_limit hc.regA hc.dactB hc.dact sel hsel hselB hf

end TensorEngine.Programs.AdamBatch

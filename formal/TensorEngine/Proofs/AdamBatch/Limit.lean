/- The infinite-width limit of T executed μP Adam steps of the MLP with an n × n hidden matrix on a batch of B inputs.

   For the consistent pair of limit outer functions (`Fstar`, `Gstar`, `exists_consistent`), under the regularity
   `Reg c` alone (ε > 0; no rank or pivot hypothesis: the executed program is compared with the frozen ideal
   program, which is moment-free, `IdealProg.lean`):
   * `adam_out_limit`: the executed output on every training input x_b after t ≤ T steps converges in probability
     to E[v*_t act(h2*_(t,b))] over the limit rows;
   * `adam_avg_limit`: every degree-1 pseudo-Lipschitz average of the executed rows' trained quantities
     (h1_(t,b), x1_(t,b), h2_(t,b), v_t, δh2_(t,b), t ≤ T, b < B) converges in probability to its expectation over
     the limit rows (e.g. the first-layer feature change ms(h1_(t,b) − h1_(0,b)));
   * `adam_net_avg_limit`: the same for the NETWORK's own fields after t steps (`netQ`: BatchLimit.netH1, act(BatchLimit.netH1), BatchLimit.netH2, v,
     BatchLimit.netDelta2 of `run c (init c T Ws) t` on x_b), equal to the program's rows by `run_identity`.

   Proof sketch: the executed program (`Exec.lean`) and the frozen ideal program run on the same matrices; by
   induction over the instructions every input difference is small in mean square (`Stab.gvars_msClose'`, operator
   norm of the Gaussian matrices ≤ 8, `CloseInd.lean`): row functions are Lipschitz compositions (the batch means are
   finite sums), products of a bounded factor with one whose ideal version has a bounded fourth moment, the scalars
   ℓ'_b(f_(t,b)) converge to ℓ'_b(m*) (the executed output tends to m*, `mStar_oI`), and each outer average is close
   to the same average over the ideal rows, which is close to its limit Fs / Gs of the row (`Outer.outer_lln`). The
   ideal rows obey the law of large numbers with no rank hypothesis (`ideal_rows_lln`). -/
import Mathlib.Probability.Moments.Basic
import TensorEngine.Proofs.AdamBatch.CloseInd

open MeasureTheory ProbabilityTheory Filter Finset Topology

set_option linter.deprecated false

noncomputable section

namespace TensorEngine.Programs.AdamBatch

open Stab GenX Limits InProb

variable {d : ℕ}

/-- The trained row quantities of slot (t, b): 0 = h1_(t,b), 1 = x1_(t,b), 2 = h2_(t,b), 3 = v_t (any b),
    4 = δh2_(t,b). -/
def trainQ (c : Cfg d) (k : Fin 5) (t b : ℕ) : (ℕ → ℝ) → (ℕ → ℝ) → ℝ :=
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

lemma genPL_trainQ (hc : Reg c) (k : Fin 5) (t : ℕ) {b : ℕ} (hb : b < c.B) : GenPL (trainQ c k t b) := by
  fin_cases k
  · exact genPL_h1 hc t b
  · exact genPL_x1 hc t b
  · exact genPL_h2 hc t b
  · exact genPL_vv hc t
  · exact genPL_dd hc t hb

variable (hc : Reg c)
include hc

lemma trained_close {t b : ℕ} (ht : t ≤ T) (hb : b < c.B) (k : Fin 5) :
    CQ c T (Fstar c T) (Gstar c T) (trainQ c k t b) := by
  have hF := (outerPL_star T hc).1
  have hG := (outerPL_star T hc).2
  have hcons := consistent_star c T
  have hS := stepClose_all hc hF hG hcons ht
  fin_cases k
  · exact hS.2.1 b hb
  · exact hS.2.2.1 b hb
  · exact hS.2.2.2.1 b hb
  · exact hS.2.2.2.2.1
  · exact hS.2.2.2.2.2.1 b hb

/-- **The executed output on x_b after t ≤ T μP Adam steps converges in probability** to E[v*_t act(h2*_(t,b))]. -/
theorem adam_out_limit {t b : ℕ} (ht : t ≤ T) (hb : b < c.B) :
    ToConst (M := K c.B d T + 1) (fun n Ws => BatchLimit.netOut c.act (run c (init c T Ws) t).W (run c (init c T Ws) t).U
        (run c (init c T Ws) t).v (c.xs b))
      (∫ ξ, vv c (uStar c T (Fstar c T) (Gstar c T) ξ) (zStar c T (Fstar c T) (Gstar c T) ξ) t
        * c.act (h2 c (uStar c T (Fstar c T) (Gstar c T) ξ) (zStar c T (Fstar c T) (Gstar c T) ξ) t b)
          ∂(stdPi (K c.B d T))) := by
  have hF := (outerPL_star T hc).1
  have hG := (outerPL_star T hc).2
  have hcons := consistent_star c T
  have hS := stepClose_all hc hF hG hcons ht
  have h := ToConst.of_toZero (fI_lim hc hF hG t b) (hS.2.2.2.2.2.2.2.2.2.2 b hb)
  refine fun ε hε => (h ε hε).congr' (Eventually.of_forall fun n => ?_)
  congr 1
  ext Ws
  simp only [Set.mem_setOf_eq]
  rw [(run_identity (c := c) (T := T) (Ws := Ws) ht).2.2 b hb |>.1]
  rfl

/-- **Every degree-1 pseudo-Lipschitz average of the executed trained quantities converges in probability** to its
    expectation over the limit rows. -/
theorem adam_avg_limit {D : ℕ} (sel : Fin D → Fin 5 × ℕ × ℕ) (hsel : ∀ e, (sel e).2.1 ≤ T)
    (hselB : ∀ e, (sel e).2.2 < c.B) {f : (Fin D → ℝ) → ℝ} {L : ℝ}
    (hf : PseudoLipschitz f L 1) :
    ToConst (M := K c.B d T + 1)
      (fun n Ws => (∑ i, f fun e => trainQ c (sel e).1 (sel e).2.1 (sel e).2.2 (aA c T Ws i) (aZ c T Ws i)) / n)
      (∫ ξ, f (fun e => trainQ c (sel e).1 (sel e).2.1 (sel e).2.2 (uStar c T (Fstar c T) (Gstar c T) ξ)
        (zStar c T (Fstar c T) (Gstar c T) ξ)) ∂(stdPi (K c.B d T))) := by
  have hF := (outerPL_star T hc).1
  have hG := (outerPL_star T hc).2
  have hq : ∀ e, GenPL (trainQ c (sel e).1 (sel e).2.1 (sel e).2.2) := fun e => genPL_trainQ hc _ _ (hselB e)
  have hlim := ideal_rows_lln hc T hF hG (fun e => trainQ c (sel e).1 (sel e).2.1 (sel e).2.2) hq f hf
  have hsq := ideal_rows_lln hc T hF hG (fun e => trainQ c (sel e).1 (sel e).2.1 (sel e).2.2) hq _
    pseudoLipschitz_normSq
  exact avg_limit_transfer
    (G := fun n Ws i e => trainQ c (sel e).1 (sel e).2.1 (sel e).2.2 (idA c T (Fstar c T) (Gstar c T) Ws i)
      (idZ c T (Fstar c T) (Gstar c T) Ws i))
    (G' := fun n Ws i e => trainQ c (sel e).1 (sel e).2.1 (sel e).2.2 (aA c T Ws i) (aZ c T Ws i))
    (fun e => msToZero_comm.1 (trained_close hc (hsel e) (hselB e) (sel e).1)) _ hsq hf _ hlim

/-- **The network's own trained quantities**: every degree-1 pseudo-Lipschitz average of BatchLimit.netH1, act(BatchLimit.netH1), BatchLimit.netH2, v,
    BatchLimit.netDelta2 (on the training inputs x_b) after t ≤ T executed Adam steps converges in probability to its
    expectation over the limit rows. -/
theorem adam_net_avg_limit {D : ℕ} (sel : Fin D → Fin 5 × ℕ × ℕ) (hsel : ∀ e, (sel e).2.1 ≤ T)
    (hselB : ∀ e, (sel e).2.2 < c.B) {f : (Fin D → ℝ) → ℝ} {L : ℝ}
    (hf : PseudoLipschitz f L 1) :
    ToConst (M := K c.B d T + 1)
      (fun n Ws => (∑ i, f fun e => netQ c T Ws (sel e).1 (sel e).2.1 (sel e).2.2 i) / n)
      (∫ ξ, f (fun e => trainQ c (sel e).1 (sel e).2.1 (sel e).2.2 (uStar c T (Fstar c T) (Gstar c T) ξ)
        (zStar c T (Fstar c T) (Gstar c T) ξ)) ∂(stdPi (K c.B d T))) := by
  have h := adam_avg_limit hc sel hsel hselB hf
  refine fun ε hε => (h ε hε).congr' (Eventually.of_forall fun n => ?_)
  congr 1
  ext Ws
  simp only [Set.mem_setOf_eq]
  simp_rw [netQ_eq Ws (hsel _) (hselB _)]

end TensorEngine.Programs.AdamBatch

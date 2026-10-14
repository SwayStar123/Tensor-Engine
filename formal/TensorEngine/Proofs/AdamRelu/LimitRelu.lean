/- The infinite-width limit of T executed μP Adam steps of the relu MLP (act = relu, act' = 1[· > 0]).

   For a consistent pair (Fs, Gs) of Lipschitz limit outer functions, the hypotheses `IdealHyp` (relu configuration
   with ℓ' Lipschitz, 0 < β₂ < 1, ε > 0; Lipschitz Fs, Gs; the limit pre-activations h1*_r, h2*_r (r ≤ T) have no
   atom at 0: `NullTop`) and `NonDegenerateG` of the ideal program (every limit pivot nonzero), the executed
   quantities converge:
   * `relu_out_limit`: the output on x0 after t ≤ T steps → E[v*_t relu(h2*_t)];
   * `relu_avg_limit`, `relu_net_avg_limit`: every degree-1 pseudo-Lipschitz average of the trained quantities
     (h1_t, relu(h1_t), h2_t, v_t, δh2_t: the network's own `netH1`, `netH2`, `netDelta2`, ...) converges to its
     expectation over the limit rows. -/
import Mathlib.MeasureTheory.Integral.Bochner.Basic
import Mathlib.Probability.Moments.Basic
import Mathlib.Algebra.BigOperators.Ring.Finset
import TensorEngine.Proofs.AdamRelu.CloseRelu
import TensorEngine.Proofs.Programs.Adam.Limit

open MeasureTheory ProbabilityTheory Filter Finset Topology

set_option linter.deprecated false

noncomputable section

namespace TensorEngine.Programs.AdamRelu

open AdamMlp GenX.NonSmooth Stab InProb
open Limits (PseudoLipschitz)

variable {c : Cfg} {T : ℕ} {Fs Gs : OuterFns} (H : IdealHyp c T Fs Gs)
  (hND : GenX.NonDegenerateG (aMat T) aTr (fun _ => 1) (idealPhi c Fs Gs) (idealPsi c Fs Gs) (K T))
  (hcons : Consistent c T Fs Gs)

include H in
lemma genPW_trainQ (k : Fin 5) {t : ℕ} (ht : t ≤ T) : GenPW c T Fs Gs (trainQ c k t) := by
  fin_cases k
  · exact genPW_h1 H ht
  · exact genPW_x1 H ht
  · exact genPW_h2 H ht
  · exact genPW_vv H ht
  · exact genPW_dd H ht

include H hND hcons

lemma trained_close_pw {t : ℕ} (ht : t ≤ T) (k : Fin 5) : CQ c T Fs Gs (trainQ c k t) := by
  have hcols := gvars_close_pw H hND hcons
  have hS := steps_close_pw H hND hcons t ht fun s hs => hcols s (by unfold fI K at *; omega)
  have hx := step_h1_pw H hND hcons ht hS fun s hs => hcols s (by unfold fI K at *; omega)
  have hm := step_mid_pw H hND hcons ht hS (fun s hs => hcols s (by unfold oI K at *; omega)) hx
  fin_cases k
  · exact hx.1
  · exact hx.2
  · exact hm.2.1
  · exact hm.2.2.1
  · exact hm.2.2.2.2.2

/-- **The executed output after t ≤ T μP Adam steps of the relu MLP converges in probability** to
    E[v*_t relu(h2*_t)]. -/
theorem relu_out_limit {t : ℕ} (ht : t ≤ T) :
    ToConst (M := K T + 1) (fun n Ws => GenX.netOut c.act (run c (init c T Ws) t).W (run c (init c T Ws) t).U
        (run c (init c T Ws) t).v x0)
      (∫ ξ, vv c (uStar c T Fs Gs ξ) (zStar c T Fs Gs ξ) t
        * c.act (h2 c (uStar c T Fs Gs ξ) (zStar c T Fs Gs ξ) t) ∂(stdPi (K T))) := by
  have h := ToConst.of_toZero (fI_lim_pw H hND ht) (out_close_pw H hND hcons ht)
  refine fun ε hε => (h ε hε).congr' (Eventually.of_forall fun n => ?_)
  congr 1
  ext Ws
  simp only [Set.mem_setOf_eq]
  rw [(run_identity (c := c) (T := T) (Ws := Ws) ht).1]
  rfl

/-- **Every degree-1 pseudo-Lipschitz average of the executed trained quantities converges in probability** to
    its expectation over the limit rows. -/
theorem relu_avg_limit {D : ℕ} (sel : Fin D → Fin 5 × ℕ) (hsel : ∀ d, (sel d).2 ≤ T) {f : (Fin D → ℝ) → ℝ}
    {L : ℝ} (hf : PseudoLipschitz f L 1) :
    ToConst (M := K T + 1)
      (fun n Ws => (∑ i, f fun d => trainQ c (sel d).1 (sel d).2 (aA c T Ws i) (aZ c T Ws i)) / n)
      (∫ ξ, f (fun d => trainQ c (sel d).1 (sel d).2 (uStar c T Fs Gs ξ) (zStar c T Fs Gs ξ))
        ∂(stdPi (K T))) := by
  have hlim := ideal_lln_pw H hND (q := fun d => trainQ c (sel d).1 (sel d).2)
    (fun d => genPW_trainQ H (sel d).1 (hsel d)) hf
  have hsq := ideal_lln_pw H hND (q := fun d => trainQ c (sel d).1 (sel d).2)
    (fun d => genPW_trainQ H (sel d).1 (hsel d)) (f := fun v => ‖v‖ ^ 2) pseudoLipschitz_normSq
  exact avg_limit_transfer
    (G := fun n Ws i d => trainQ c (sel d).1 (sel d).2 (idA c T Fs Gs Ws i) (idZ c T Fs Gs Ws i))
    (G' := fun n Ws i d => trainQ c (sel d).1 (sel d).2 (aA c T Ws i) (aZ c T Ws i))
    (fun d => msToZero_comm.1 (trained_close_pw H hND hcons (hsel d) (sel d).1)) _ hsq hf _ hlim

/-- **The network's own trained quantities**: every degree-1 pseudo-Lipschitz average of netH1, relu(netH1),
    netH2, v, netDelta2 after t ≤ T executed Adam steps converges in probability to its expectation over the
    limit rows. -/
theorem relu_net_avg_limit {D : ℕ} (sel : Fin D → Fin 5 × ℕ) (hsel : ∀ d, (sel d).2 ≤ T)
    {f : (Fin D → ℝ) → ℝ} {L : ℝ} (hf : PseudoLipschitz f L 1) :
    ToConst (M := K T + 1) (fun n Ws => (∑ i, f fun d => netQ c T Ws (sel d).1 (sel d).2 i) / n)
      (∫ ξ, f (fun d => trainQ c (sel d).1 (sel d).2 (uStar c T Fs Gs ξ) (zStar c T Fs Gs ξ))
        ∂(stdPi (K T))) := by
  have h := relu_avg_limit H hND hcons sel hsel hf
  refine fun ε hε => (h ε hε).congr' (Eventually.of_forall fun n => ?_)
  congr 1
  ext Ws
  simp only [Set.mem_setOf_eq]
  simp_rw [netQ_eq Ws (hsel _)]

end TensorEngine.Programs.AdamRelu

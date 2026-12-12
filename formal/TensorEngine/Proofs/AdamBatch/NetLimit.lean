/- The batch Adam limit, from the generic AdamNet limit of the encoding: the executed output and the trained
   averages converge to their limits over the limit rows of `uStar c T Fstar Gstar`. -/
import TensorEngine.Proofs.AdamBatch.NetRun
import TensorEngine.Proofs.AdamNet.Meas
import TensorEngine.Proofs.AdamNet.Limit

open Finset MeasureTheory

noncomputable section

namespace TensorEngine.Programs.AdamBatch.AsNet

open AdamNet GenX InProb
open Limits (PseudoLipschitz)

variable {d : ℕ} {c : Cfg d} {e : NonSmooth.PExpr 1} {T : ℕ}

section Limit

variable (hc : RegA c) (hdb : ∃ B, ∀ x, |c.dact x| ≤ B) (hl : e.LipWF) (hde : ∀ x, e.eval ![x] = c.dact x)
  (hk : KinkFree c T e (Fstar c T) (Gstar c T))
include hc hdb hl hde hk

omit hk in
lemma reg_net : (net c e).RegPW := net_reg hc hdb hl trivial hde

omit hc hdb hl in
lemma noAtom_star : (net c e).NoAtom T ((net c e).Ostar T) := by
  rw [← ofPair_star hde T]
  exact noAtom_ab hde T _ _ hk

omit hc hdb hl hk in
/-- The limit rows of the net are AdamBatch's. -/
lemma star_ab (ξ : Fin ((net c e).K T) → ℝ) (ξ' : Fin (K c.B d T) → ℝ) (hξ : eg ξ = eg ξ') :
    (net c e).uStar T ((net c e).Ostar T) ξ = uStar c T (Fstar c T) (Gstar c T) ξ' ∧
      zs d ((net c e).zStar T ((net c e).Ostar T) ξ) = zStar c T (Fstar c T) (Gstar c T) ξ' := by
  rw [← ofPair_star hde T]
  exact ⟨(limit_ab hde T _ _ ξ ξ' hξ).1, zStar_ab hde T _ _ ξ ξ' hξ⟩

/-- **The executed output on x_b after t ≤ T μP Adam steps converges in probability** to E[v*_t act(h2*_(t,b))]. -/
theorem adam_pw_out_limit {t b : ℕ} (ht : t ≤ T) (hb : b < c.B) :
    ToConst (M := K c.B d T + 1) (fun _ Ws => BatchLimit.netOut c.act (run c (initD c T Ws) t).W
        (run c (initD c T Ws) t).U (run c (initD c T Ws) t).v (c.xs b))
      (∫ ξ, vv c (uStar c T (Fstar c T) (Gstar c T) ξ) (zStar c T (Fstar c T) (Gstar c T) ξ) t
        * c.act (h2 c (uStar c T (Fstar c T) (Gstar c T) ξ) (zStar c T (Fstar c T) (Gstar c T) ξ) t b)
          ∂(stdPi (K c.B d T))) := by
  have hreg := reg_net hc hdb hl hde
  have hno := noAtom_star hde hk
  have hO := AdamNet.Net.outerPL_star T hreg
  let b' : Fin c.B := ⟨b, hb⟩
  have hL : (net c e).momR ((net c e).mStar T ((net c e).Ostar T)) t (oT c b') =
      ∫ ξ, vv c (uStar c T (Fstar c T) (Gstar c T) ξ) (zStar c T (Fstar c T) (Gstar c T) ξ) t
        * c.act (h2 c (uStar c T (Fstar c T) (Gstar c T) ξ) (zStar c T (Fstar c T) (Gstar c T) ξ) t b)
          ∂(stdPi (K c.B d T)) := by
    have hj : oI c.B d t b' < (net c e).K T := by
      rw [K_eq (e := e) T]
      exact oI_lt_K ht hb
    simp only [AdamNet.Net.momR, ins_o, slot_o]
    rw [AdamNet.Net.mStar_int net_wf hreg hO hj]
    refine integral_stdPi_cast (K_eq (e := e) T) _ _ fun ξ ξ' hξ => ?_
    obtain ⟨hu, hz⟩ := star_ab hde ξ ξ' hξ
    rw [psiR_eq, hu, hz, psiRow_oI c hb]
  rw [← hL]
  refine toConst_reindex (ι_injective c e T) (fun n Ws => ?_) (fun n => AdamNet.Net.measurable_exMom hreg T t (oT c b'))
    (AdamNet.Net.mom_limit hreg net_wf hno ht (oT c b'))
  show BatchLimit.netOut c.act (run c (initD c T (res c e T Ws)) t).W _ _ _ = _
  rw [← run_toIR hde Ws t]
  exact (momW_o _ b').symm

end Limit

end TensorEngine.Programs.AdamBatch.AsNet

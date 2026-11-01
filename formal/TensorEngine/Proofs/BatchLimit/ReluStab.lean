/- The relu batch program is stable along its frozen program (round 6): the hypotheses of `netsorPW_master_frozen`.

   Along the frozen arrays (the program with its moments replaced by their limits, `Programs.GenX.phiFrozen`) every
   input of the relu batch program (`Cfg.tPhi` with act = relu, act' = relu') is mean-square stable and every moment
   has stable averages (`stabAlong_tPhi`, `avgStabAlong_tPsi`), as in `Stab.lean` with relu' a unit step: relu'(h_r) is
   stable because the frozen value of h_r has no atom at 0 (`stabAlong_heav_expr`). That, and the regularity of every
   factor (`regAlong_frozen`), come from the no-atom hypothesis `KinksOK` of the instruction: each factor and each
   step is a sub-expression of the instruction's expression (`Cfg.h1E`, `h2E`, `vE`, `d2E`). -/
import TensorEngine.Proofs.BatchLimit.ReluEval
import TensorEngine.Proofs.Programs.General.RowBasic
import TensorEngine.Proofs.Programs.NonSmooth.FrozenPW

noncomputable section

namespace TensorEngine.BatchLimit

open TensorEngine.Programs
open TensorEngine.Programs.GenX
open TensorEngine.Programs.GenX.NonSmooth

namespace Cfg

/-- The frozen relu batch program's G-vars at stage k. -/
abbrev frz (c : Cfg) (k : ℕ) : (n : ℕ) → (Idx (c.K + 1) n → ℝ) → Fin n → Fin k → ℝ := fun n Ws =>
  gvarsT c.tMat c.tTr (xM (fun _ => 1) (phiFrozen c.tMat c.tTr (fun _ => 1) (pwFun c.tPhiE) (pwFun c.tPsiE) c.K)
    (pwFun c.tPsiE)) n k Ws

/-- The limit moments read at stage k. -/
abbrev mst (c : Cfg) (k : ℕ) : Fin k → ℝ := fun b =>
  momStar c.tMat c.tTr (fun _ => 1) (pwFun c.tPhiE) (pwFun c.tPsiE) c.K b

/-- The stage-k limit point (limit moments, limit row). -/
abbrev lpt (c : Cfg) (k : ℕ) : (Fin k → ℝ) → Fin (k + k) → ℝ := limPt c.tMat c.tTr (fun _ => 1) c.tPhiE c.tPsiE c.K k

variable {c : Cfg} (hact : c.act = Ops.relu) (hdact : c.dact = heav) (hl : ∀ b, Lip (c.dl b))
  (hKO : KinksOK c.tMat c.tTr (fun _ => 1) c.tPhiE c.tPsiE c.K)

include hl hKO in
/-- Regular frozen values of a sub-expression whose kinks have no atom. -/
lemma reg_of {k : ℕ} (hk : k ≤ c.K) (e : PExpr (k + k)) (he : e.WF) (hek : e.NoKinkAtom (stdPi k) (c.lpt k))
    {q : (Fin k → ℝ) → ℝ} (hq : ∀ u, e.eval (Fin.append (c.mst k) u) = q u) : RegAlong (c.frz k) q := by
  have h := regAlong_frozen (tPhiE_wf hl) (tPsiE_wf hl) hKO hk e he hek
  have he' : (fun u => e.eval (Fin.append (c.mst k) u)) = q := funext hq
  rwa [he'] at h

include hl hKO in
/-- The unit step of h evaluated by a sub-expression is stable along the frozen arrays. -/
lemma heav_of {k : ℕ} (hk : k ≤ c.K) (e : PExpr (k + k)) (he : e.WF) (hek : e.NoKinkAtom (stdPi k) (c.lpt k))
    (h0 : stdPi k {ξ | e.eval (c.lpt k ξ) = 0} = 0) {κ : (Fin k → ℝ) → (Fin k → ℝ) → ℝ}
    (hκ : ∀ m u, κ m u = e.eval (Fin.append m u)) (s : StabAlong (c.frz k) κ (c.mst k)) :
    StabAlong (c.frz k) (fun m u => heav (κ m u)) (c.mst k) :=
  stabAlong_heav_expr (tPhiE_wf hl) (tPsiE_wf hl) hKO hk e he hek h0 hκ s

lemma lip_act (hact : c.act = Ops.relu) : Lip c.act := by
  rw [hact]
  exact lip_relu

include hact hdact hl hKO

lemma stabAlong_h1F {k : ℕ} (hk : k ≤ c.K) : ∀ s, (c.h1E k s).NoKinkAtom (stdPi k) (c.lpt k) →
    StabAlong (c.frz k) (fun (m u : Fin k → ℝ) => c.h1F (eg u) (eg m) s) (c.mst k) := by
  intro s
  induction s using Nat.strong_induction_on with
  | _ s ih =>
  intro hN
  have hN' := hN
  rw [h1E] at hN'
  have hδ : ∀ r : Fin (c.cut s), (sub2E (rowE k (c.bIdx r)) (smulE c.η (sumE fun q : Fin (c.cut r) =>
      smulE (c.wt (c.ex q)) (mul2E (momE k (c.qIdx q r)) (reluE (c.h1E k q)))))).NoKinkAtom (stdPi k) (c.lpt k) :=
    fun r => hN' 1 0 r 0 0 0
  have hst : ∀ r : Fin (c.cut s), (c.h1E k r).NoKinkAtom (stdPi k) (c.lpt k) ∧
      stdPi k {ξ | (c.h1E k r).eval (c.lpt k ξ) = 0} = 0 := fun r => hN' 1 0 r 0 0 1
  have hq : ∀ (r : Fin (c.cut s)) (q : Fin (c.cut r)), StabAlong (c.frz k) (fun (m u : Fin k → ℝ) =>
      c.wt (c.ex q) * (eg m (c.qIdx q r) * c.act (c.h1F (eg u) (eg m) q))) (c.mst k) := fun r q => by
    have hrq : (reluE (c.h1E k q)).NoKinkAtom (stdPi k) (c.lpt k) := hδ r 1 0 q 0 1
    have hreg := reg_of hl hKO hk (reluE (c.h1E k q)) (wf_reluE (wf_h1E k q)) hrq
      (q := fun u => c.act (c.h1F (eg u) (eg (c.mst k)) q)) fun u => by
        rw [eval_reluE, eval_h1E hact hdact, hact]
    have hc : ContinuousAt (fun m : Fin k → ℝ => c.wt (c.ex q) * eg m (c.qIdx q r)) (c.mst k) :=
      (continuous_const.mul (continuous_eg _)).continuousAt
    have hs := stabAlong_comp (lip_act hact) (ih q (c.lt_of_cut2 q.isLt r.isLt) (hrq 0))
    exact stabAlong_congr (stabAlong_smul (h := fun m u => c.act (c.h1F (eg u) (eg m) q)) hc hreg hs)
      fun m u => by ring
  have hr : ∀ r : Fin (c.cut s), StabAlong (c.frz k) (fun (m u : Fin k → ℝ) => c.wt (c.ex r) *
      (c.gram (c.ex r) (c.ex s) * ((eg u (c.bIdx r) - c.η * ∑ q : Fin (c.cut r), c.wt (c.ex q)
          * (eg m (c.qIdx q r) * c.act (c.h1F (eg u) (eg m) q))) * c.dact (c.h1F (eg u) (eg m) r)))) (c.mst k) :=
      fun r => by
    have hδs : StabAlong (c.frz k) (fun (m u : Fin k → ℝ) => eg u (c.bIdx r) - c.η * ∑ q : Fin (c.cut r),
        c.wt (c.ex q) * (eg m (c.qIdx q r) * c.act (c.h1F (eg u) (eg m) q))) (c.mst k) :=
      stabAlong_sub (stabAlong_lip (eg_lip _)) (stabAlong_smulc c.η
        (stabAlong_finset_sum (Finset.univ : Finset (Fin (c.cut r))) fun q _ => hq r q))
    have hδr := reg_of hl hKO hk _ (wf_sub2E (wf_rowE _ _) (wf_smulE c.η (wf_sumE fun q => wf_smulE _
      (wf_mul2E (wf_momE _ _) (wf_reluE (wf_h1E k q)))))) (hδ r)
      (q := fun u => eg u (c.bIdx r) - c.η * ∑ q : Fin (c.cut r), c.wt (c.ex q)
        * (eg (c.mst k) (c.qIdx q r) * c.act (c.h1F (eg u) (eg (c.mst k)) q))) fun u => by
      simp only [eval_sub2E, eval_rowE_eg, eval_smulE, eval_sumE, eval_mul2E, eval_momE_eg, eval_reluE,
        eval_h1E hact hdact, hact]
    have hhv := heav_of hl hKO hk (c.h1E k r) (wf_h1E k r) (hst r).1 (hst r).2
      (κ := fun m u => c.h1F (eg u) (eg m) r) (fun m u => (eval_h1E hact hdact k m u r).symm)
      (ih r (c.lt_of_cut r.isLt) (hst r).1)
    have hm := stabAlong_mul_bdd (β := fun m u => heav (c.h1F (eg u) (eg m) r))
      (h := fun (m u : Fin k → ℝ) => eg u (c.bIdx r) - c.η * ∑ q : Fin (c.cut r),
        c.wt (c.ex q) * (eg m (c.qIdx q r) * c.act (c.h1F (eg u) (eg m) q))) hhv (B := 1)
      (fun _ _ => abs_heav_le _) hδr hδs
    refine stabAlong_congr (stabAlong_smulc (c.wt (c.ex r) * c.gram (c.ex r) (c.ex s)) hm) fun m u => ?_
    rw [hdact]
    ring
  refine stabAlong_congr (stabAlong_sub (stabAlong_finset_sum (Finset.univ : Finset (Fin c.d)) fun j _ =>
    stabAlong_smulc (c.X (c.ex s) j) (stabAlong_lip (eg_lip (j : ℕ))))
    (stabAlong_smulc c.η (stabAlong_finset_sum (Finset.univ : Finset (Fin (c.cut s))) fun r _ => hr r))) fun m u => ?_
  rw [c.h1F_eq]

/-- v_s is stable along the frozen arrays, given h2_q stable for the sub-steps q it reads. -/
lemma stabAlong_vF_aux {k : ℕ} (hk : k ≤ c.K) (s : ℕ) (hv : (c.vE k s).NoKinkAtom (stdPi k) (c.lpt k))
    (H : ∀ q : Fin (c.cut s), (c.h2E k q).NoKinkAtom (stdPi k) (c.lpt k) →
      StabAlong (c.frz k) (fun (m u : Fin k → ℝ) => c.h2F (eg u) (eg m) q) (c.mst k)) :
    StabAlong (c.frz k) (fun (m u : Fin k → ℝ) => c.vF (eg u) (eg m) s) (c.mst k) := by
  have hq : ∀ q : Fin (c.cut s), StabAlong (c.frz k) (fun (m u : Fin k → ℝ) =>
      c.wt (c.ex q) * (c.dl (c.ex q) (eg m (c.outIdx q)) * c.act (c.h2F (eg u) (eg m) q))) (c.mst k) := fun q => by
    have hrq : (reluE (c.h2E k q)).NoKinkAtom (stdPi k) (c.lpt k) := hv 1 0 q 0 1
    have hreg := reg_of hl hKO hk (reluE (c.h2E k q)) (wf_reluE (wf_h2E k hl q)) hrq
      (q := fun u => c.act (c.h2F (eg u) (eg (c.mst k)) q)) fun u => by
        rw [eval_reluE, eval_h2E hact hdact, hact]
    have hc : ContinuousAt (fun m : Fin k → ℝ => c.dl (c.ex q) (eg m (c.outIdx q))) (c.mst k) :=
      ((hl _).continuous.comp (continuous_eg _)).continuousAt
    exact stabAlong_smulc _ (stabAlong_smul (h := fun m u => c.act (c.h2F (eg u) (eg m) q)) hc hreg
      (stabAlong_comp (lip_act hact) (H q (hrq 0))))
  exact stabAlong_congr (stabAlong_sub (stabAlong_lip (eg_lip c.d))
    (stabAlong_smulc c.η (stabAlong_finset_sum (Finset.univ : Finset (Fin (c.cut s))) fun q _ => hq q)))
    fun m u => by rw [vF]

/-- δh2_s = ℓ'(f_s) v_s relu'(h2_s) is stable along the frozen arrays, given h2 stable at s and below. -/
lemma stabAlong_d2F_aux {k : ℕ} (hk : k ≤ c.K) (s : ℕ) (hd : (c.d2E k s).NoKinkAtom (stdPi k) (c.lpt k))
    (Hs : StabAlong (c.frz k) (fun (m u : Fin k → ℝ) => c.h2F (eg u) (eg m) s) (c.mst k))
    (H : ∀ q : Fin (c.cut s), (c.h2E k q).NoKinkAtom (stdPi k) (c.lpt k) →
      StabAlong (c.frz k) (fun (m u : Fin k → ℝ) => c.h2F (eg u) (eg m) q) (c.mst k)) :
    StabAlong (c.frz k) (fun (m u : Fin k → ℝ) => c.d2F (eg u) (eg m) s) (c.mst k) := by
  have hv := stabAlong_vF_aux hact hdact hl hKO hk s (hd 0 1) H
  have hvr := reg_of hl hKO hk (c.vE k s) (wf_vE k hl s) (hd 0 1)
    (q := fun u => c.vF (eg u) (eg (c.mst k)) s) fun u => eval_vE hact hdact k _ u s
  have hc : ContinuousAt (fun m : Fin k → ℝ => c.dl (c.ex s) (eg m (c.outIdx s))) (c.mst k) :=
    ((hl _).continuous.comp (continuous_eg _)).continuousAt
  have hY := stabAlong_smul (h := fun m u => c.vF (eg u) (eg m) s) hc hvr hv
  have hYr := reg_of hl hKO hk _ (wf_mul2E (wf_fnE (hl _) (wf_momE _ _)) (wf_vE k hl s)) (hd 0)
    (q := fun u => c.dl (c.ex s) (eg (c.mst k) (c.outIdx s)) * c.vF (eg u) (eg (c.mst k)) s) fun u => by
      rw [eval_mul2E, eval_fnE, eval_momE_eg, eval_vE hact hdact]
  have hh := heav_of hl hKO hk (c.h2E k s) (wf_h2E k hl s) (hd 1).1 (hd 1).2
    (κ := fun m u => c.h2F (eg u) (eg m) s) (fun m u => (eval_h2E hact hdact k m u s).symm) Hs
  have hm := stabAlong_mul_bdd (β := fun m u => heav (c.h2F (eg u) (eg m) s))
    (h := fun (m u : Fin k → ℝ) => c.dl (c.ex s) (eg m (c.outIdx s)) * c.vF (eg u) (eg m) s) hh (B := 1)
    (fun _ _ => abs_heav_le _) hYr hY
  refine stabAlong_congr hm fun m u => ?_
  rw [d2F, hdact]
  ring

lemma stabAlong_h2F {k : ℕ} (hk : k ≤ c.K) : ∀ s, (c.h2E k s).NoKinkAtom (stdPi k) (c.lpt k) →
    StabAlong (c.frz k) (fun (m u : Fin k → ℝ) => c.h2F (eg u) (eg m) s) (c.mst k) := by
  intro s
  induction s using Nat.strong_induction_on with
  | _ s ih =>
  intro hN
  have hN' := hN
  rw [h2E] at hN'
  have hd : ∀ r : Fin (c.cut s), (c.d2E k r).NoKinkAtom (stdPi k) (c.lpt k) := fun r => hN' 1 0 r 0 1
  have hr : ∀ r : Fin (c.cut s), StabAlong (c.frz k) (fun (m u : Fin k → ℝ) =>
      c.wt (c.ex r) * (eg m (c.pIdx r s) * c.d2F (eg u) (eg m) r)) (c.mst k) := fun r => by
    have hZ := stabAlong_d2F_aux hact hdact hl hKO hk r (hd r) (ih r (c.lt_of_cut r.isLt) ((hd r) 1).1)
      fun q hq => ih q (c.lt_of_cut2 q.isLt r.isLt) hq
    have hZr := reg_of hl hKO hk (c.d2E k r) (wf_d2E k hl r) (hd r)
      (q := fun u => c.d2F (eg u) (eg (c.mst k)) r) fun u => eval_d2E hact hdact k _ u r
    have hc : ContinuousAt (fun m : Fin k → ℝ => c.wt (c.ex r) * eg m (c.pIdx r s)) (c.mst k) :=
      (continuous_const.mul (continuous_eg _)).continuousAt
    exact stabAlong_congr (stabAlong_smul (h := fun m u => c.d2F (eg u) (eg m) r) hc hZr hZ) fun m u => by ring
  refine stabAlong_congr (stabAlong_sub (stabAlong_lip (eg_lip (c.fIdx s)))
    (stabAlong_smulc c.η (stabAlong_finset_sum (Finset.univ : Finset (Fin (c.cut s))) fun r _ => hr r)))
    fun m u => ?_
  rw [c.h2F_eq]

lemma stabAlong_d2F {k : ℕ} (hk : k ≤ c.K) (s : ℕ) (hd : (c.d2E k s).NoKinkAtom (stdPi k) (c.lpt k)) :
    StabAlong (c.frz k) (fun (m u : Fin k → ℝ) => c.d2F (eg u) (eg m) s) (c.mst k) :=
  stabAlong_d2F_aux hact hdact hl hKO hk s hd (stabAlong_h2F hact hdact hl hKO hk s (hd 1).1)
    fun q hq => stabAlong_h2F hact hdact hl hKO hk q hq

lemma stabAlong_vF {k : ℕ} (hk : k ≤ c.K) (s : ℕ) (hv : (c.vE k s).NoKinkAtom (stdPi k) (c.lpt k)) :
    StabAlong (c.frz k) (fun (m u : Fin k → ℝ) => c.vF (eg u) (eg m) s) (c.mst k) :=
  stabAlong_vF_aux hact hdact hl hKO hk s hv fun q hq => stabAlong_h2F hact hdact hl hKO hk q hq

/-- **The inputs of the relu batch program are stable along the frozen arrays.** -/
theorem stabAlong_tPhi {k : ℕ} (hk : k < c.K) : StabAlong (c.frz k) (c.tPhi k) (c.mst k) := by
  have hN := hKO.1 k hk
  by_cases h1 : c.o ≤ k ∧ c.posOf k = c.N
  · simp only [tPhiE, if_pos h1] at hN
    exact stabAlong_congr (stabAlong_comp (lip_act hact) (stabAlong_h1F hact hdact hl hKO hk.le _ (hN 0)))
      fun m u => by simp only [tPhi, if_pos h1]
  by_cases h2 : c.o ≤ k ∧ c.posOf k = 2 * c.N + 2 ∧ c.stepOf k < c.N ∧ c.ex (c.stepOf k) < c.B
  · simp only [tPhiE, if_neg h1, if_pos h2] at hN
    exact stabAlong_congr (stabAlong_d2F hact hdact hl hKO hk.le _ hN) fun m u => by
      simp only [tPhi, if_neg h1, if_pos h2]
  · exact stabAlong_congr (stabAlong_lip (r := fun _ => (1 : ℝ)) (L := 0) fun u v => by simp) fun m u => by
      simp only [tPhi, if_neg h1, if_neg h2]

/-- **The moments of the relu batch program have stable averages along the frozen arrays.** -/
theorem avgStabAlong_tPsi {b : ℕ} (hb : b ≤ c.K) : AvgStabAlong (c.frz b) (c.tPsi b) (c.mst b) := by
  have hN := hKO.2 b hb
  by_cases h1 : c.o ≤ b ∧ c.posOf b < c.N ∧ c.posOf b < c.cut (c.stepOf b)
  · simp only [tPsiE, if_pos h1] at hN
    have r1 := reg_of hl hKO hb _ (wf_reluE (wf_h1E b _)) (hN 0)
      (q := fun u => c.act (c.h1F (eg u) (eg (c.mst b)) (c.posOf b))) fun u => by
        rw [eval_reluE, eval_h1E hact hdact, hact]
    have r2 := reg_of hl hKO hb _ (wf_reluE (wf_h1E b _)) (hN 1)
      (q := fun u => c.act (c.h1F (eg u) (eg (c.mst b)) (c.stepOf b))) fun u => by
        rw [eval_reluE, eval_h1E hact hdact, hact]
    exact avgStabAlong_congr (avgStabAlong_mul
      (stabAlong_comp (lip_act hact) (stabAlong_h1F hact hdact hl hKO hb _ (hN 0 0)))
      (stabAlong_comp (lip_act hact) (stabAlong_h1F hact hdact hl hKO hb _ (hN 1 0))) r1 r2)
      fun m u => by simp only [tPsi, if_pos h1]
  by_cases h2 : c.o ≤ b ∧ c.posOf b = c.N + 1
  · simp only [tPsiE, if_neg h1, if_pos h2] at hN
    have r1 := reg_of hl hKO hb _ (wf_vE b hl _) (hN 0)
      (q := fun u => c.vF (eg u) (eg (c.mst b)) (c.stepOf b)) fun u => eval_vE hact hdact b _ u _
    have r2 := reg_of hl hKO hb _ (wf_reluE (wf_h2E b hl _)) (hN 1)
      (q := fun u => c.act (c.h2F (eg u) (eg (c.mst b)) (c.stepOf b))) fun u => by
        rw [eval_reluE, eval_h2E hact hdact, hact]
    exact avgStabAlong_congr (avgStabAlong_mul (stabAlong_vF hact hdact hl hKO hb _ (hN 0))
      (stabAlong_comp (lip_act hact) (stabAlong_h2F hact hdact hl hKO hb _ (hN 1 0))) r1 r2)
      fun m u => by simp only [tPsi, if_neg h1, if_pos h2]
  by_cases h3 : c.o ≤ b ∧ c.N + 2 ≤ c.posOf b ∧ c.posOf b < 2 * c.N + 2 ∧
      c.posOf b - (c.N + 2) < c.cut (c.stepOf b)
  · simp only [tPsiE, if_neg h1, if_neg h2, if_pos h3] at hN
    have r1 := reg_of hl hKO hb _ (wf_d2E b hl _) (hN 0)
      (q := fun u => c.d2F (eg u) (eg (c.mst b)) (c.posOf b - (c.N + 2))) fun u => eval_d2E hact hdact b _ u _
    have r2 := reg_of hl hKO hb _ (wf_d2E b hl _) (hN 1)
      (q := fun u => c.d2F (eg u) (eg (c.mst b)) (c.stepOf b)) fun u => eval_d2E hact hdact b _ u _
    exact avgStabAlong_congr (avgStabAlong_mul (stabAlong_d2F hact hdact hl hKO hb _ (hN 0))
      (stabAlong_d2F hact hdact hl hKO hb _ (hN 1)) r1 r2)
      fun m u => by simp only [tPsi, if_neg h1, if_neg h2, if_pos h3]
  · exact avgStabAlong_congr avgStabAlong_const_zero fun m u => by simp only [tPsi, if_neg h1, if_neg h2, if_neg h3]

end Cfg

end TensorEngine.BatchLimit

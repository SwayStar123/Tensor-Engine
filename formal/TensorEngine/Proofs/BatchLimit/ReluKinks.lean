/- The kinks of the relu batch expressions at every stage (round 6), for the trained averages at the horizon.

   `KinksOK` speaks about each instruction's own expression at its own stage: relu(h1_s) at fIdx s, the moment
   v_s relu(h2_s) at outIdx s. The trained quantities are read at the horizon K, through the expressions `h1E K s`,
   `h2E K s`, `vE K s`. Their kinks are steps of earlier h1_r, h2_r (`nk_h1E_of`, `nk_h2E_of`, `nk_vE_of`), and the zero
   set of h1_r (h2_r) at stage K is the preimage of its zero set at an earlier stage under the restriction of the
   Gaussian row (`atom_h1E_stage`, `atom_h2E_stage`: the row functions read only earlier coordinates, the limit row map is
   stage invariant), so the atoms at the instruction's stage give those at the horizon (`nk_h1E_top`, `nk_h2E_top`). -/
import TensorEngine.Proofs.BatchLimit.Congr
import TensorEngine.Proofs.BatchLimit.Idx
import TensorEngine.Proofs.BatchLimit.ReluStab

open MeasureTheory

noncomputable section

namespace TensorEngine.BatchLimit

open TensorEngine.Programs
open TensorEngine.Programs.GenX
open TensorEngine.Programs.GenX.NonSmooth

namespace Cfg

variable {c : Cfg}

lemma lt_cut_trans {p q s : ℕ} (hp : p < c.cut q) (hq : q < c.cut s) : p < c.cut s :=
  (lt_of_lt_of_le hp (c.cut_le q)).trans hq

section Kinks

variable {Ω : Type*} [MeasurableSpace Ω] {μ : Measure Ω} {a : ℕ} {v : Ω → Fin (a + a) → ℝ}

/-- The kinks of h1_s are the steps of the h1_r, r < cut s. -/
lemma nk_h1E_of : ∀ s, (∀ r < c.cut s, μ {ω | (c.h1E a r).eval (v ω) = 0} = 0) → (c.h1E a s).NoKinkAtom μ v := by
  intro s
  induction s using Nat.strong_induction_on with
  | _ s ih =>
  intro h0
  rw [h1E]
  exact nk_sub2E (nk_sumE fun j => nk_smulE _ (nk_rowE _)) (nk_smulE _ (nk_sumE fun r => nk_smulE _ (nk_smulE _
    (nk_mul2E (nk_sub2E (nk_rowE _) (nk_smulE _ (nk_sumE fun q => nk_smulE _ (nk_mul2E (nk_momE _)
      (nk_reluE (ih q (c.lt_of_cut2 q.isLt r.isLt) fun p hp => h0 p (lt_cut_trans (lt_cut_trans hp q.isLt) r.isLt)))))))
      (nk_step (ih r (c.lt_of_cut r.isLt) fun p hp => h0 p (lt_cut_trans hp r.isLt)) (h0 r r.isLt))))))

/-- The kinks of h2_s are the steps of the h2_r, r < cut s. -/
lemma nk_h2E_of : ∀ s, (∀ r < c.cut s, μ {ω | (c.h2E a r).eval (v ω) = 0} = 0) → (c.h2E a s).NoKinkAtom μ v := by
  intro s
  induction s using Nat.strong_induction_on with
  | _ s ih =>
  intro h0
  rw [h2E]
  exact nk_sub2E (nk_rowE _) (nk_smulE _ (nk_sumE fun r => nk_smulE _ (nk_mul2E (nk_momE _) (nk_mul2E
    (nk_mul2E (nk_fnE _ (nk_momE _)) (nk_sub2E (nk_rowE _) (nk_smulE _ (nk_sumE fun q => nk_smulE _
      (nk_mul2E (nk_fnE _ (nk_momE _)) (nk_reluE (ih q (c.lt_of_cut2 q.isLt r.isLt)
        fun p hp => h0 p (lt_cut_trans (lt_cut_trans hp q.isLt) r.isLt))))))))
    (nk_step (ih r (c.lt_of_cut r.isLt) fun p hp => h0 p (lt_cut_trans hp r.isLt)) (h0 r r.isLt))))))

/-- The kinks of v_s are those of the h2_q, q < cut s. -/
lemma nk_vE_of (s : ℕ) (h0 : ∀ r < c.cut s, μ {ω | (c.h2E a r).eval (v ω) = 0} = 0) :
    (c.vE a s).NoKinkAtom μ v :=
  nk_sub2E (nk_rowE _) (nk_smulE _ (nk_sumE fun q => nk_smulE _ (nk_mul2E (nk_fnE _ (nk_momE _))
    (nk_reluE (nk_h2E_of q fun p hp => h0 p (lt_cut_trans hp q.isLt))))))

end Kinks

lemma eg_zG_stage {a K : ℕ} (haK : a ≤ K) (ξ : Fin K → ℝ) {i : ℕ} (hi : i < a) :
    eg (zG c.tMat c.tTr (fun _ => 1) (pwFun c.tPhiE) K
      (thetaStarG c.tMat c.tTr (fun _ => 1) (pwFun c.tPhiE) (pwFun c.tPsiE) c.K K) ξ) i
    = eg (zG c.tMat c.tTr (fun _ => 1) (pwFun c.tPhiE) a
      (thetaStarG c.tMat c.tTr (fun _ => 1) (pwFun c.tPhiE) (pwFun c.tPsiE) c.K a)
        (fun j => ξ (Fin.castLE haK j))) i := by
  have h := zG_stage c.tMat c.tTr (fun _ => 1) (pwFun c.tPhiE) (pwFun c.tPsiE) (K := c.K) haK ξ ⟨i, hi⟩
  unfold eg
  rw [dif_pos (lt_of_lt_of_le hi haK), dif_pos hi]
  exact h

lemma eg_mst {a K b : ℕ} (hb : b < a) (haK : a ≤ K) : eg (c.mst K) b = eg (c.mst a) b := by
  unfold eg
  rw [dif_pos (lt_of_lt_of_le hb haK), dif_pos hb]

variable (hact : c.act = Ops.relu) (hdact : c.dact = heav) (hl : ∀ b, Lip (c.dl b))
include hact hdact hl

/-- The zero set of h1_r at stage K is the preimage of its zero set at stage a ≥ bS r. -/
lemma atom_h1E_stage {a K : ℕ} (haK : a ≤ K) {r : ℕ} (hr : c.bS r ≤ a) (hrn : r < c.nb) :
    stdPi K {ξ | (c.h1E K r).eval (c.lpt K ξ) = 0} = stdPi a {ξ | (c.h1E a r).eval (c.lpt a ξ) = 0} := by
  have key : ∀ ξ : Fin K → ℝ, (c.h1E K r).eval (c.lpt K ξ)
      = (c.h1E a r).eval (c.lpt a fun j => ξ (Fin.castLE haK j)) := fun ξ => by
    unfold lpt
    rw [limPt_eq, limPt_eq, eval_h1E hact hdact, eval_h1E hact hdact]
    exact c.h1F_congr2 _ _ _ _ r hrn (fun i hi => eg_zG_stage haK ξ (lt_of_lt_of_le hi hr))
      fun b hb => eg_mst (lt_of_lt_of_le hb hr) haK
  have hm := measurable_eval_limPt (mat := c.tMat) (tr := c.tTr) (σ := fun _ => 1) (tPhiE_wf hl) (eψ := c.tPsiE) (K := c.K) (c.h1E a r) (wf_h1E a r)
  rw [← stdPi_map_castLE K a haK, Measure.map_apply (measurable_pi_iff.2 fun j => measurable_pi_apply _)
    (hm (measurableSet_singleton 0))]
  congr 1
  ext ξ
  simp only [Set.mem_ofPred_eq, Set.mem_preimage, key]

/-- The zero set of h2_r at stage K is the preimage of its zero set at stage a > fIdx r. -/
lemma atom_h2E_stage {a K : ℕ} (haK : a ≤ K) {r : ℕ} (hr : c.fIdx r < a) (hrn : r < c.nb) :
    stdPi K {ξ | (c.h2E K r).eval (c.lpt K ξ) = 0} = stdPi a {ξ | (c.h2E a r).eval (c.lpt a ξ) = 0} := by
  have key : ∀ ξ : Fin K → ℝ, (c.h2E K r).eval (c.lpt K ξ)
      = (c.h2E a r).eval (c.lpt a fun j => ξ (Fin.castLE haK j)) := fun ξ => by
    unfold lpt
    rw [limPt_eq, limPt_eq, eval_h2E hact hdact, eval_h2E hact hdact]
    exact (c.h2F_congr2 _ _ _ _ r hrn (fun i hi => eg_zG_stage haK ξ (lt_of_le_of_lt hi hr))
      fun b hb => eg_mst (hb.trans hr) haK).1
  have hm := measurable_eval_limPt (mat := c.tMat) (tr := c.tTr) (σ := fun _ => 1) (tPhiE_wf hl) (eψ := c.tPsiE) (K := c.K) (c.h2E a r) (wf_h2E a hl r)
  rw [← stdPi_map_castLE K a haK, Measure.map_apply (measurable_pi_iff.2 fun j => measurable_pi_apply _)
    (hm (measurableSet_singleton 0))]
  congr 1
  ext ξ
  simp only [Set.mem_ofPred_eq, Set.mem_preimage, key]

variable (hKO : KinksOK c.tMat c.tTr (fun _ => 1) c.tPhiE c.tPsiE c.K)
include hKO

/-- **h1_s has no atom at its kinks at the horizon**, from the instruction relu(h1_s). -/
lemma nk_h1E_top {s : ℕ} (hs : s < c.nb) : (c.h1E c.K s).NoKinkAtom (stdPi c.K) (c.lpt c.K) := by
  have hN := hKO.1 (c.fIdx s) (c.fIdx_lt_K hs)
  have h1 : c.o ≤ c.fIdx s ∧ c.posOf (c.fIdx s) = c.N := ⟨c.o_le_fIdx s, c.posOf_fIdx s⟩
  simp only [tPhiE, if_pos h1, c.stepOf_fIdx] at hN
  have hN' := hN 0
  rw [h1E] at hN'
  refine nk_h1E_of s fun r hr => ?_
  rw [atom_h1E_stage hact hdact hl (c.fIdx_lt_K hs).le
    ((c.bS_le_bS (c.lt_of_cut hr).le).trans (c.bS_le_fIdx s)) ((c.lt_of_cut hr).trans hs)]
  exact (hN' 1 0 ⟨r, hr⟩ 0 0 1).2

/-- **h2_s and v_s have no atom at their kinks at the horizon**, from the moment v_s relu(h2_s). -/
lemma atoms_h2E_top {s : ℕ} (hs : s < c.nb) :
    ∀ r < c.cut s, stdPi c.K {ξ | (c.h2E c.K r).eval (c.lpt c.K ξ) = 0} = 0 := by
  have hN := hKO.2 (c.outIdx s) (c.outIdx_lt_K hs).le
  have h1 : ¬ (c.o ≤ c.outIdx s ∧ c.posOf (c.outIdx s) < c.N ∧ c.posOf (c.outIdx s) < c.cut (c.stepOf (c.outIdx s))) :=
    fun h => by rw [c.posOf_outIdx] at h; omega
  have h2 : c.o ≤ c.outIdx s ∧ c.posOf (c.outIdx s) = c.N + 1 :=
    ⟨(c.o_le_fIdx s).trans (c.fIdx_lt_outIdx s).le, c.posOf_outIdx s⟩
  simp only [tPsiE] at hN
  rw [if_neg h1, if_pos h2, c.stepOf_outIdx] at hN
  have hN' := hN 1 0
  rw [h2E] at hN'
  intro r hr
  rw [atom_h2E_stage hact hdact hl (c.outIdx_lt_K hs).le
    ((c.fIdx_lt_fIdx (c.lt_of_cut hr)).trans (c.fIdx_lt_outIdx s)) ((c.lt_of_cut hr).trans hs)]
  exact (hN' 1 0 ⟨r, hr⟩ 0 1 1).2

end Cfg

end TensorEngine.BatchLimit

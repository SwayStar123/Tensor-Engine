import Mathlib.Analysis.Real.Sqrt
import TensorEngine.Proofs.AttentionLimit.Exec3
import TensorEngine.Proofs.AttentionLimit.Grad
import TensorEngine.Proofs.AttentionLimit.Outer

open Finset

noncomputable section

namespace TensorEngine.Programs.AttnNet

open GenX

variable {S d T : ℕ} (x : Fin S → Fin d → ℝ) (upd : Training) (dl : Fin S → ℝ → ℝ) {n : ℕ}
  (Ws : Idx (nMat (numbering S d T) 4) n → ℝ) {t : Fin (T + 1)}

section Fwd

variable {x upd dl Ws}

lemma fwd_Q (hI : InvWith x upd dl Ws t) (p : Fin S) (i : Fin n) :
    nQ (exStWith x upd dl Ws t.val) (HtokWith x upd dl Ws) p i = evAWith x upd dl Ws ((sdAWith x upd dl Ws t).Q p) i := by
  rw [nQ_apply, evA_Q, g_fqWith]
  have h := act_of_filter upd.matrix (exStWith x upd dl Ws t.val).WQ (wsMat Ws 0) (fun (_ : Fin t.val) p' => HtokWith x upd dl Ws p')
    (fun r p' i => evAWith x upd dl Ws ((sdAWith x upd dl Ws (stp t r)).gQ p') i) hI.2.1 (HtokWith x upd dl Ws p) i
  rw [h]
  congr 1
  refine Finset.sum_congr rfl fun r _ => ?_
  congr 1
  refine Finset.sum_congr rfl fun p' _ => ?_
  rw [m_ghWith]
  ring

lemma fwd_K (hI : InvWith x upd dl Ws t) (p : Fin S) (i : Fin n) :
    nK (exStWith x upd dl Ws t.val) (HtokWith x upd dl Ws) p i = evAWith x upd dl Ws ((sdAWith x upd dl Ws t).K p) i := by
  rw [nK_apply, evA_K, g_fkWith]
  have h := act_of_filter upd.matrix (exStWith x upd dl Ws t.val).WK (wsMat Ws 1) (fun (_ : Fin t.val) p' => HtokWith x upd dl Ws p')
    (fun r p' i => evAWith x upd dl Ws ((sdAWith x upd dl Ws (stp t r)).gK p') i) hI.2.2.1 (HtokWith x upd dl Ws p) i
  rw [h]
  congr 1
  refine Finset.sum_congr rfl fun r _ => ?_
  congr 1
  refine Finset.sum_congr rfl fun p' _ => ?_
  rw [m_ghWith]
  ring

lemma fwd_V (hI : InvWith x upd dl Ws t) (p : Fin S) (i : Fin n) :
    nV (exStWith x upd dl Ws t.val) (HtokWith x upd dl Ws) p i = evAWith x upd dl Ws ((sdAWith x upd dl Ws t).V p) i := by
  rw [nV_apply, evA_V, g_fvWith]
  have h := act_of_filter upd.matrix (exStWith x upd dl Ws t.val).WV (wsMat Ws 2) (fun (_ : Fin t.val) p' => HtokWith x upd dl Ws p')
    (fun r p' i => evAWith x upd dl Ws ((sdAWith x upd dl Ws (stp t r)).gV p') i) hI.2.2.2.1 (HtokWith x upd dl Ws p) i
  rw [h]
  congr 1
  refine Finset.sum_congr rfl fun r _ => ?_
  congr 1
  refine Finset.sum_congr rfl fun p' _ => ?_
  rw [m_ghWith]
  ring

lemma fwd_Sc (hI : InvWith x upd dl Ws t) (p q : Fin S) :
    nSc (exStWith x upd dl Ws t.val) (HtokWith x upd dl Ws) p q = mtAWith x upd dl Ws (Tag.sc t p q) := by
  rw [nSc_apply, m_scWith, mul_one_div]
  simp only [fwd_Q hI, fwd_K hI]

lemma fwd_P (hI : InvWith x upd dl Ws t) (p q : Fin S) :
    nP (exStWith x upd dl Ws t.val) (HtokWith x upd dl Ws) p q = pw (mtAWith x upd dl Ws) t p q := by
  rw [nP_apply]
  have hs : nSc (exStWith x upd dl Ws t.val) (HtokWith x upd dl Ws) p = fun j => mtAWith x upd dl Ws (Tag.sc t p j) :=
    funext (fwd_Sc hI p)
  rw [hs]
  rfl

lemma fwd_A (hI : InvWith x upd dl Ws t) (p : Fin S) (c : Fin n) :
    nA (exStWith x upd dl Ws t.val) (HtokWith x upd dl Ws) p c = evAWith x upd dl Ws ((sdAWith x upd dl Ws t).A p) c := by
  rw [nA_apply, evA_A]
  refine Finset.sum_congr rfl fun q _ => ?_
  rw [fwd_P hI, fwd_V hI]

lemma fwd_Y (hI : InvWith x upd dl Ws t) (p : Fin S) (i : Fin n) :
    nY (exStWith x upd dl Ws t.val) (HtokWith x upd dl Ws) p i = evAWith x upd dl Ws ((sdAWith x upd dl Ws t).Y p) i := by
  rw [nY_apply, evA_Y, g_foWith]
  have hz : nA (exStWith x upd dl Ws t.val) (HtokWith x upd dl Ws) p = fun j => evAWith x upd dl Ws ((sdAWith x upd dl Ws t).A p) j :=
    funext (fwd_A hI p)
  rw [hz]
  have h := act_of_filter upd.matrix (exStWith x upd dl Ws t.val).WO (wsMat Ws 3)
    (fun (r : Fin t.val) p' => fun j => evAWith x upd dl Ws ((sdAWith x upd dl Ws (stp t r)).A p') j)
    (fun r p' i => evAWith x upd dl Ws ((sdAWith x upd dl Ws (stp t r)).gy p') i) hI.2.2.2.2
    (fun j => evAWith x upd dl Ws ((sdAWith x upd dl Ws t).A p) j) i
  rw [h]
  congr 1
  refine Finset.sum_congr rfl fun r _ => ?_
  congr 1
  refine Finset.sum_congr rfl fun p' _ => ?_
  rw [m_aaWith x upd dl Ws t (stp t r) r.isLt p' p]
  ring

lemma fwd_F (hI : InvWith x upd dl Ws t) (p : Fin S) :
    nF (exStWith x upd dl Ws t.val) (HtokWith x upd dl Ws) p = mtAWith x upd dl Ws (Tag.fm t p) := by
  rw [nF_apply, m_fmWith, mul_one_div]
  simp only [hI.1, fwd_Y hI]

end Fwd

section Bwd

variable {x upd dl Ws}

lemma bwd_Y (hI : InvWith x upd dl Ws t) (p : Fin S) (i : Fin n) :
    bY dl (exStWith x upd dl Ws t.val) (HtokWith x upd dl Ws) p i
      = (1 / (n : ℝ)) * evAWith x upd dl Ws ((sdAWith x upd dl Ws t).gy p) i := by
  unfold bY
  rw [fwd_F hI, hI.1 i, evA_gy]
  ring

lemma bwd_A (hI : InvWith x upd dl Ws t) (p : Fin S) (c : Fin n) :
    bA dl (exStWith x upd dl Ws t.val) (HtokWith x upd dl Ws) p c
      = (1 / (n : ℝ)) * evAWith x upd dl Ws ((sdAWith x upd dl Ws t).gA p) c := by
  rw [bA_apply, evA_gA, g_boWith]
  have e : ∑ i, bY dl (exStWith x upd dl Ws t.val) (HtokWith x upd dl Ws) p i * (exStWith x upd dl Ws t.val).WO i c
      = (1 / (n : ℝ)) * ∑ i, evAWith x upd dl Ws ((sdAWith x upd dl Ws t).gy p) i * (exStWith x upd dl Ws t.val).WO i c := by
    rw [Finset.mul_sum]
    refine Finset.sum_congr rfl fun i _ => ?_
    rw [bwd_Y hI]
    ring
  have h := actT_of_filter upd.matrix (exStWith x upd dl Ws t.val).WO (wsMat Ws 3)
    (fun (r : Fin t.val) p' => fun j => evAWith x upd dl Ws ((sdAWith x upd dl Ws (stp t r)).A p') j)
    (fun r p' i => evAWith x upd dl Ws ((sdAWith x upd dl Ws (stp t r)).gy p') i) hI.2.2.2.2
    (fun l => evAWith x upd dl Ws ((sdAWith x upd dl Ws t).gy p) l) c
  have h' : (∑ i, evAWith x upd dl Ws ((sdAWith x upd dl Ws t).gy p) i * (exStWith x upd dl Ws t.val).WO i c) * (1 / Real.sqrt n)
      = upd.matrix.base t.val * ((∑ l, evAWith x upd dl Ws ((sdAWith x upd dl Ws t).gy p) l * wsMat Ws 3 l c) * (1 / Real.sqrt n))
        + ∑ r : Fin t.val, upd.matrix.weight t.val r * ∑ p' : Fin S, mtAWith x upd dl Ws (Tag.yy t (stp t r) p' p)
            * evAWith x upd dl Ws ((sdAWith x upd dl Ws (stp t r)).A p') c := by
    rw [h]
    congr 1
    refine Finset.sum_congr rfl fun r _ => ?_
    congr 1
    refine Finset.sum_congr rfl fun p' _ => ?_
    rw [m_yyWith x upd dl Ws t (stp t r) r.isLt p' p]
    ring
  rw [e]
  calc (1 / (n : ℝ)) * (∑ i, evAWith x upd dl Ws ((sdAWith x upd dl Ws t).gy p) i * (exStWith x upd dl Ws t.val).WO i c)
        * (1 / Real.sqrt n)
      = (1 / (n : ℝ)) * ((∑ i, evAWith x upd dl Ws ((sdAWith x upd dl Ws t).gy p) i * (exStWith x upd dl Ws t.val).WO i c)
        * (1 / Real.sqrt n)) := by ring
    _ = _ := by rw [h']

lemma bwd_Pm (hI : InvWith x upd dl Ws t) (p q : Fin S) :
    bPm dl (exStWith x upd dl Ws t.val) (HtokWith x upd dl Ws) p q = mtAWith x upd dl Ws (Tag.dp t p q) := by
  rw [bPm_apply, m_dpWith, Finset.sum_div]
  refine Finset.sum_congr rfl fun c _ => ?_
  rw [bwd_A hI, fwd_V hI]
  ring

lemma bwd_Sc (hI : InvWith x upd dl Ws t) (p q : Fin S) :
    bSc dl (exStWith x upd dl Ws t.val) (HtokWith x upd dl Ws) p q = dSF (mtAWith x upd dl Ws) t p q := by
  rw [bSc_apply]
  have hs : nSc (exStWith x upd dl Ws t.val) (HtokWith x upd dl Ws) p = fun j => mtAWith x upd dl Ws (Tag.sc t p j) :=
    funext (fwd_Sc hI p)
  have hd : bPm dl (exStWith x upd dl Ws t.val) (HtokWith x upd dl Ws) p = fun j => mtAWith x upd dl Ws (Tag.dp t p j) :=
    funext (bwd_Pm hI p)
  rw [hs, hd, Ops.causalSoftmaxBackRow_apply]
  rfl

lemma bwd_V (hI : InvWith x upd dl Ws t) (q : Fin S) (c : Fin n) :
    bV dl (exStWith x upd dl Ws t.val) (HtokWith x upd dl Ws) q c
      = (1 / (n : ℝ)) * evAWith x upd dl Ws ((sdAWith x upd dl Ws t).gV q) c := by
  rw [bV_apply, evA_gV, Finset.mul_sum]
  refine Finset.sum_congr rfl fun p _ => ?_
  rw [bwd_A hI, fwd_P hI]
  ring

lemma bwd_Q (hI : InvWith x upd dl Ws t) (p : Fin S) (c : Fin n) :
    bQ dl (exStWith x upd dl Ws t.val) (HtokWith x upd dl Ws) p c
      = (1 / (n : ℝ)) * evAWith x upd dl Ws ((sdAWith x upd dl Ws t).gQ p) c := by
  rw [bQ_apply, evA_gQ, Finset.mul_sum]
  refine Finset.sum_congr rfl fun k _ => ?_
  rw [bwd_Sc hI, fwd_K hI]
  ring

lemma bwd_K (hI : InvWith x upd dl Ws t) (q : Fin S) (c : Fin n) :
    bK dl (exStWith x upd dl Ws t.val) (HtokWith x upd dl Ws) q c
      = (1 / (n : ℝ)) * evAWith x upd dl Ws ((sdAWith x upd dl Ws t).gK q) c := by
  rw [bK_apply, evA_gK, Finset.mul_sum]
  refine Finset.sum_congr rfl fun p _ => ?_
  rw [bwd_Sc hI, fwd_Q hI]
  ring

end Bwd

end TensorEngine.Programs.AttnNet

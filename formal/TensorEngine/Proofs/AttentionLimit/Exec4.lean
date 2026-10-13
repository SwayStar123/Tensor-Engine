/- The T-step program is T executed SGD steps (part 3): given the invariant at step t, the executed forward pass
   computes the program's forms and moments (`fwd_*`), and the executed backward pass the scaled backward forms
   (`bwd_*`, true gradients are 1/n times the program's scaled signals). -/
import Mathlib.Analysis.Real.Sqrt
import Mathlib.Algebra.BigOperators.Ring.Finset
import TensorEngine.Proofs.AttentionLimit.Exec3
import TensorEngine.Proofs.AttentionLimit.Grad

open Finset

noncomputable section

namespace TensorEngine.Programs.AttnNet

open GenX

variable {S d T : ℕ} (x : Fin S → Fin d → ℝ) (η : ℝ) (dl : Fin S → ℝ → ℝ) {n : ℕ}
  (Ws : Idx (nMat (numbering S d T) 4) n → ℝ) {t : Fin (T + 1)}

section Fwd

variable {x η dl Ws}

lemma fwd_Q (hI : Inv x η dl Ws t) (p : Fin S) (i : Fin n) :
    nQ (exSt x η dl Ws t.val) (Htok x η dl Ws) p i = evA x η dl Ws ((sdA x η dl Ws t).Q p) i := by
  rw [nQ_apply, evA_Q, g_fq]
  have h := act_of_outer η (exSt x η dl Ws t.val).WQ (wsMat Ws 0) (fun (_ : Fin t.val) p' => Htok x η dl Ws p')
    (fun r p' i => evA x η dl Ws ((sdA x η dl Ws (stp t r)).gQ p') i) hI.2.1 (Htok x η dl Ws p) i
  rw [h]
  congr 1
  congr 1
  refine Finset.sum_congr rfl fun r _ => Finset.sum_congr rfl fun p' _ => ?_
  rw [m_gh]
  ring

lemma fwd_K (hI : Inv x η dl Ws t) (p : Fin S) (i : Fin n) :
    nK (exSt x η dl Ws t.val) (Htok x η dl Ws) p i = evA x η dl Ws ((sdA x η dl Ws t).K p) i := by
  rw [nK_apply, evA_K, g_fk]
  have h := act_of_outer η (exSt x η dl Ws t.val).WK (wsMat Ws 1) (fun (_ : Fin t.val) p' => Htok x η dl Ws p')
    (fun r p' i => evA x η dl Ws ((sdA x η dl Ws (stp t r)).gK p') i) hI.2.2.1 (Htok x η dl Ws p) i
  rw [h]
  congr 1
  congr 1
  refine Finset.sum_congr rfl fun r _ => Finset.sum_congr rfl fun p' _ => ?_
  rw [m_gh]
  ring

lemma fwd_V (hI : Inv x η dl Ws t) (p : Fin S) (i : Fin n) :
    nV (exSt x η dl Ws t.val) (Htok x η dl Ws) p i = evA x η dl Ws ((sdA x η dl Ws t).V p) i := by
  rw [nV_apply, evA_V, g_fv]
  have h := act_of_outer η (exSt x η dl Ws t.val).WV (wsMat Ws 2) (fun (_ : Fin t.val) p' => Htok x η dl Ws p')
    (fun r p' i => evA x η dl Ws ((sdA x η dl Ws (stp t r)).gV p') i) hI.2.2.2.1 (Htok x η dl Ws p) i
  rw [h]
  congr 1
  congr 1
  refine Finset.sum_congr rfl fun r _ => Finset.sum_congr rfl fun p' _ => ?_
  rw [m_gh]
  ring

lemma fwd_Sc (hI : Inv x η dl Ws t) (p q : Fin S) :
    nSc (exSt x η dl Ws t.val) (Htok x η dl Ws) p q = mtA x η dl Ws (Tag.sc t p q) := by
  rw [nSc_apply, m_sc, mul_one_div]
  simp only [fwd_Q hI, fwd_K hI]

lemma fwd_P (hI : Inv x η dl Ws t) (p q : Fin S) :
    nP (exSt x η dl Ws t.val) (Htok x η dl Ws) p q = pw (mtA x η dl Ws) t p q := by
  rw [nP_apply]
  have hs : nSc (exSt x η dl Ws t.val) (Htok x η dl Ws) p = fun j => mtA x η dl Ws (Tag.sc t p j) :=
    funext (fwd_Sc hI p)
  rw [hs]
  rfl

lemma fwd_A (hI : Inv x η dl Ws t) (p : Fin S) (c : Fin n) :
    nA (exSt x η dl Ws t.val) (Htok x η dl Ws) p c = evA x η dl Ws ((sdA x η dl Ws t).A p) c := by
  rw [nA_apply, evA_A]
  refine Finset.sum_congr rfl fun q _ => ?_
  rw [fwd_P hI, fwd_V hI]

lemma fwd_Y (hI : Inv x η dl Ws t) (p : Fin S) (i : Fin n) :
    nY (exSt x η dl Ws t.val) (Htok x η dl Ws) p i = evA x η dl Ws ((sdA x η dl Ws t).Y p) i := by
  rw [nY_apply, evA_Y, g_fo]
  have hz : nA (exSt x η dl Ws t.val) (Htok x η dl Ws) p = fun j => evA x η dl Ws ((sdA x η dl Ws t).A p) j :=
    funext (fwd_A hI p)
  rw [hz]
  have h := act_of_outer η (exSt x η dl Ws t.val).WO (wsMat Ws 3)
    (fun (r : Fin t.val) p' => fun j => evA x η dl Ws ((sdA x η dl Ws (stp t r)).A p') j)
    (fun r p' i => evA x η dl Ws ((sdA x η dl Ws (stp t r)).gy p') i) hI.2.2.2.2
    (fun j => evA x η dl Ws ((sdA x η dl Ws t).A p) j) i
  rw [h]
  congr 1
  congr 1
  refine Finset.sum_congr rfl fun r _ => Finset.sum_congr rfl fun p' _ => ?_
  rw [m_aa x η dl Ws t (stp t r) r.isLt p' p]
  ring

lemma fwd_F (hI : Inv x η dl Ws t) (p : Fin S) :
    nF (exSt x η dl Ws t.val) (Htok x η dl Ws) p = mtA x η dl Ws (Tag.fm t p) := by
  rw [nF_apply, m_fm, mul_one_div]
  simp only [hI.1, fwd_Y hI]

end Fwd

section Bwd

variable {x η dl Ws}

lemma bwd_Y (hI : Inv x η dl Ws t) (p : Fin S) (i : Fin n) :
    bY dl (exSt x η dl Ws t.val) (Htok x η dl Ws) p i
      = (1 / (n : ℝ)) * evA x η dl Ws ((sdA x η dl Ws t).gy p) i := by
  unfold bY
  rw [fwd_F hI, hI.1 i, evA_gy]
  ring

lemma bwd_A (hI : Inv x η dl Ws t) (p : Fin S) (c : Fin n) :
    bA dl (exSt x η dl Ws t.val) (Htok x η dl Ws) p c
      = (1 / (n : ℝ)) * evA x η dl Ws ((sdA x η dl Ws t).gA p) c := by
  rw [bA_apply, evA_gA, g_bo]
  have e : ∑ i, bY dl (exSt x η dl Ws t.val) (Htok x η dl Ws) p i * (exSt x η dl Ws t.val).WO i c
      = (1 / (n : ℝ)) * ∑ i, evA x η dl Ws ((sdA x η dl Ws t).gy p) i * (exSt x η dl Ws t.val).WO i c := by
    rw [Finset.mul_sum]
    refine Finset.sum_congr rfl fun i _ => ?_
    rw [bwd_Y hI]
    ring
  have h := actT_of_outer η (exSt x η dl Ws t.val).WO (wsMat Ws 3)
    (fun (r : Fin t.val) p' => fun j => evA x η dl Ws ((sdA x η dl Ws (stp t r)).A p') j)
    (fun r p' i => evA x η dl Ws ((sdA x η dl Ws (stp t r)).gy p') i) hI.2.2.2.2
    (fun l => evA x η dl Ws ((sdA x η dl Ws t).gy p) l) c
  have h' : (∑ i, evA x η dl Ws ((sdA x η dl Ws t).gy p) i * (exSt x η dl Ws t.val).WO i c) * (1 / Real.sqrt n)
      = (∑ l, evA x η dl Ws ((sdA x η dl Ws t).gy p) l * wsMat Ws 3 l c) * (1 / Real.sqrt n)
        - η * ∑ r : Fin t.val, ∑ p' : Fin S, mtA x η dl Ws (Tag.yy t (stp t r) p' p)
            * evA x η dl Ws ((sdA x η dl Ws (stp t r)).A p') c := by
    rw [h]
    congr 1
    congr 1
    refine Finset.sum_congr rfl fun r _ => Finset.sum_congr rfl fun p' _ => ?_
    rw [m_yy x η dl Ws t (stp t r) r.isLt p' p]
    ring
  rw [e]
  calc (1 / (n : ℝ)) * (∑ i, evA x η dl Ws ((sdA x η dl Ws t).gy p) i * (exSt x η dl Ws t.val).WO i c)
        * (1 / Real.sqrt n)
      = (1 / (n : ℝ)) * ((∑ i, evA x η dl Ws ((sdA x η dl Ws t).gy p) i * (exSt x η dl Ws t.val).WO i c)
        * (1 / Real.sqrt n)) := by ring
    _ = _ := by rw [h']

lemma bwd_Pm (hI : Inv x η dl Ws t) (p q : Fin S) :
    bPm dl (exSt x η dl Ws t.val) (Htok x η dl Ws) p q = mtA x η dl Ws (Tag.dp t p q) := by
  rw [bPm_apply, m_dp, Finset.sum_div]
  refine Finset.sum_congr rfl fun c _ => ?_
  rw [bwd_A hI, fwd_V hI]
  ring

lemma bwd_Sc (hI : Inv x η dl Ws t) (p q : Fin S) :
    bSc dl (exSt x η dl Ws t.val) (Htok x η dl Ws) p q = dSF (mtA x η dl Ws) t p q := by
  rw [bSc_apply]
  have hs : nSc (exSt x η dl Ws t.val) (Htok x η dl Ws) p = fun j => mtA x η dl Ws (Tag.sc t p j) :=
    funext (fwd_Sc hI p)
  have hd : bPm dl (exSt x η dl Ws t.val) (Htok x η dl Ws) p = fun j => mtA x η dl Ws (Tag.dp t p j) :=
    funext (bwd_Pm hI p)
  rw [hs, hd, Ops.causalSoftmaxBackRow_apply]
  rfl

lemma bwd_V (hI : Inv x η dl Ws t) (q : Fin S) (c : Fin n) :
    bV dl (exSt x η dl Ws t.val) (Htok x η dl Ws) q c
      = (1 / (n : ℝ)) * evA x η dl Ws ((sdA x η dl Ws t).gV q) c := by
  rw [bV_apply, evA_gV, Finset.mul_sum]
  refine Finset.sum_congr rfl fun p _ => ?_
  rw [bwd_A hI, fwd_P hI]
  ring

lemma bwd_Q (hI : Inv x η dl Ws t) (p : Fin S) (c : Fin n) :
    bQ dl (exSt x η dl Ws t.val) (Htok x η dl Ws) p c
      = (1 / (n : ℝ)) * evA x η dl Ws ((sdA x η dl Ws t).gQ p) c := by
  rw [bQ_apply, evA_gQ, Finset.mul_sum]
  refine Finset.sum_congr rfl fun k _ => ?_
  rw [bwd_Sc hI, fwd_K hI]
  ring

lemma bwd_K (hI : Inv x η dl Ws t) (q : Fin S) (c : Fin n) :
    bK dl (exSt x η dl Ws t.val) (Htok x η dl Ws) q c
      = (1 / (n : ℝ)) * evA x η dl Ws ((sdA x η dl Ws t).gK q) c := by
  rw [bK_apply, evA_gK, Finset.mul_sum]
  refine Finset.sum_congr rfl fun p _ => ?_
  rw [bwd_Sc hI, fwd_Q hI]
  ring

end Bwd

end TensorEngine.Programs.AttnNet

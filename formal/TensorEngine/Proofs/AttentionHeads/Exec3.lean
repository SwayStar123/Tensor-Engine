/- The T-step multi-head program is T executed SGD steps (part 2): given the invariant at step t, the executed forward
   pass computes the program's forms and moments (`fwd_*`), and the executed backward pass the scaled backward forms
   (`bwd_*`, true gradients are 1/n times the program's scaled signals), including the gradient at the embedding
   output (`bwd_H`). -/
import Mathlib.Analysis.Real.Sqrt
import Mathlib.Algebra.BigOperators.Ring.Finset
import TensorEngine.Proofs.AttentionHeads.Exec2
import TensorEngine.Proofs.AttentionLimit.Exec2

open Finset

noncomputable section

namespace TensorEngine.Programs.Heads

open GenX
open Programs.AttnNet (nMat evG act_of_outer actT_of_outer)

variable {H S d T : ℕ} {x : Fin S → Fin d → ℝ} {η : ℝ} {dl : Fin S → ℝ → ℝ} {n : ℕ}
  {Ws : Idx (nMat (numbering H S d T) (4 * H)) n → ℝ} {t : Fin (T + 1)}

section Fwd

lemma fwd_H (hI : Inv x η dl Ws t) (p : Fin S) (i : Fin n) :
    nH (exSt x η dl Ws t.val) x p i = Htk x η dl Ws t p i := by
  rw [nH_apply]
  unfold Htk
  rw [evA_Hf]
  simp only [hI.1]
  have e1 : ∑ c, (rwA x η dl Ws i ((numbering H S d T).idx (Tag.emb c))
      - η * ∑ r : Fin t.val, ∑ p' : Fin S, evA x η dl Ws ((sdA x η dl Ws (stp t r)).gH p') i * x p' c) * x p c
      = (∑ c, x p c * rwA x η dl Ws i ((numbering H S d T).idx (Tag.emb c)))
        - η * ∑ r : Fin t.val, ∑ p' : Fin S, Gx x p p' * evA x η dl Ws ((sdA x η dl Ws (stp t r)).gH p') i := by
    simp only [sub_mul, Finset.sum_sub_distrib]
    congr 1
    · exact Finset.sum_congr rfl fun c _ => mul_comm _ _
    · simp only [Gx, Finset.mul_sum, Finset.sum_mul]
      rw [Finset.sum_comm]
      refine Finset.sum_congr rfl fun r _ => ?_
      rw [Finset.sum_comm]
      refine Finset.sum_congr rfl fun p' _ => ?_
      refine Finset.sum_congr rfl fun c _ => ?_
      ring
  exact e1

lemma fwd_Z (hI : Inv x η dl Ws t) (k : Fin 3) (hd : Fin H) (p : Fin S) (i : Fin n) :
    nZ k hd (exSt x η dl Ws t.val) x p i = evA x η dl Ws ((sdA x η dl Ws t).Z k hd p) i := by
  rw [nZ_apply, evA_Z, g_fz]
  have hz : ∀ j, nH (exSt x η dl Ws t.val) x p j = Htk x η dl Ws t p j := fun j => fwd_H hI p j
  simp only [hz]
  have h := act_of_outer η ((exSt x η dl Ws t.val).WZ k hd) (wsZ Ws k hd)
    (fun (r : Fin t.val) p' => Htk x η dl Ws (stp t r) p')
    (fun r p' i => evA x η dl Ws ((sdA x η dl Ws (stp t r)).gZ k hd p') i) (hI.2.2.1 k hd)
    (Htk x η dl Ws t p) i
  rw [h]
  congr 1
  congr 1
  refine Finset.sum_congr rfl fun r _ => Finset.sum_congr rfl fun p' _ => ?_
  rw [m_gh x η dl Ws t (stp t r) r.isLt p' p]
  ring

lemma fwd_Sc (hI : Inv x η dl Ws t) (hd : Fin H) (p q : Fin S) :
    nSc hd (exSt x η dl Ws t.val) x p q = mtA x η dl Ws (Tag.sc hd t p q) := by
  rw [nSc_apply, m_sc, mul_one_div]
  simp only [fwd_Z hI]

lemma fwd_P (hI : Inv x η dl Ws t) (hd : Fin H) (p q : Fin S) :
    nP hd (exSt x η dl Ws t.val) x p q = pw (mtA x η dl Ws) t hd p q := by
  rw [nP_apply]
  have hs : nSc hd (exSt x η dl Ws t.val) x p = fun j => mtA x η dl Ws (Tag.sc hd t p j) :=
    funext (fwd_Sc hI hd p)
  rw [hs]
  rfl

lemma fwd_A (hI : Inv x η dl Ws t) (hd : Fin H) (p : Fin S) (c : Fin n) :
    nA hd (exSt x η dl Ws t.val) x p c = evA x η dl Ws ((sdA x η dl Ws t).A hd p) c := by
  rw [nA_apply, evA_A]
  refine Finset.sum_congr rfl fun q _ => ?_
  rw [fwd_P hI, fwd_Z hI]

lemma fwd_Yh (hI : Inv x η dl Ws t) (hd : Fin H) (p : Fin S) (i : Fin n) :
    nYh hd (exSt x η dl Ws t.val) x p i = evA x η dl Ws ((sdA x η dl Ws t).Y hd p) i := by
  rw [nYh_apply, evA_Y, g_fo]
  have hz : nA hd (exSt x η dl Ws t.val) x p
      = fun j => evA x η dl Ws ((sdA x η dl Ws t).A hd p) j :=
    funext (fwd_A hI hd p)
  rw [hz]
  have h := act_of_outer η ((exSt x η dl Ws t.val).WO hd) (wsO Ws hd)
    (fun (r : Fin t.val) p' => fun j => evA x η dl Ws ((sdA x η dl Ws (stp t r)).A hd p') j)
    (fun r p' i => evA x η dl Ws ((sdA x η dl Ws (stp t r)).gy p') i) (hI.2.2.2 hd)
    (fun j => evA x η dl Ws ((sdA x η dl Ws t).A hd p) j) i
  rw [h]
  congr 1
  congr 1
  refine Finset.sum_congr rfl fun r _ => Finset.sum_congr rfl fun p' _ => ?_
  rw [m_aa x η dl Ws hd t (stp t r) r.isLt p' p]
  ring

lemma fwd_Y (hI : Inv x η dl Ws t) (p : Fin S) (i : Fin n) :
    nY (exSt x η dl Ws t.val) x p i = evA x η dl Ws (ytot (sdA x η dl Ws t) p) i := by
  rw [evA_ytot]
  exact Finset.sum_congr rfl fun hd _ => fwd_Yh hI hd p i

lemma fwd_F (hI : Inv x η dl Ws t) (p : Fin S) :
    nF (exSt x η dl Ws t.val) x p = mtA x η dl Ws (Tag.fm t p) := by
  rw [nF_apply, m_fm, mul_one_div]
  simp only [hI.2.1, fwd_Y hI]

end Fwd

section Bwd

lemma bwd_Y (hI : Inv x η dl Ws t) (p : Fin S) (i : Fin n) :
    bY dl (exSt x η dl Ws t.val) x p i
      = (1 / (n : ℝ)) * evA x η dl Ws ((sdA x η dl Ws t).gy p) i := by
  unfold bY
  rw [fwd_F hI, hI.2.1 i, evA_gy]
  ring

lemma bwd_A (hI : Inv x η dl Ws t) (hd : Fin H) (p : Fin S) (c : Fin n) :
    bA dl hd (exSt x η dl Ws t.val) x p c
      = (1 / (n : ℝ)) * evA x η dl Ws ((sdA x η dl Ws t).gA hd p) c := by
  rw [bA_apply, evA_gA, g_bo]
  have e : ∑ i, bY dl (exSt x η dl Ws t.val) x p i * (exSt x η dl Ws t.val).WO hd i c
      = (1 / (n : ℝ)) * ∑ i, evA x η dl Ws ((sdA x η dl Ws t).gy p) i * (exSt x η dl Ws t.val).WO hd i c := by
    rw [Finset.mul_sum]
    refine Finset.sum_congr rfl fun i _ => ?_
    rw [bwd_Y hI]
    ring
  have h := actT_of_outer η ((exSt x η dl Ws t.val).WO hd) (wsO Ws hd)
    (fun (r : Fin t.val) p' => fun j => evA x η dl Ws ((sdA x η dl Ws (stp t r)).A hd p') j)
    (fun r p' i => evA x η dl Ws ((sdA x η dl Ws (stp t r)).gy p') i) (hI.2.2.2 hd)
    (fun l => evA x η dl Ws ((sdA x η dl Ws t).gy p) l) c
  have h' : (∑ i, evA x η dl Ws ((sdA x η dl Ws t).gy p) i * (exSt x η dl Ws t.val).WO hd i c) * (1 / Real.sqrt n)
      = (∑ l, evA x η dl Ws ((sdA x η dl Ws t).gy p) l * wsO Ws hd l c) * (1 / Real.sqrt n)
        - η * ∑ r : Fin t.val, ∑ p' : Fin S, mtA x η dl Ws (Tag.yy t (stp t r) p' p)
            * evA x η dl Ws ((sdA x η dl Ws (stp t r)).A hd p') c := by
    rw [h]
    congr 1
    congr 1
    refine Finset.sum_congr rfl fun r _ => Finset.sum_congr rfl fun p' _ => ?_
    rw [m_yy x η dl Ws t (stp t r) r.isLt p' p]
    ring
  rw [e]
  calc (1 / (n : ℝ)) * (∑ i, evA x η dl Ws ((sdA x η dl Ws t).gy p) i * (exSt x η dl Ws t.val).WO hd i c)
        * (1 / Real.sqrt n)
      = (1 / (n : ℝ)) * ((∑ i, evA x η dl Ws ((sdA x η dl Ws t).gy p) i * (exSt x η dl Ws t.val).WO hd i c)
        * (1 / Real.sqrt n)) := by ring
    _ = _ := by rw [h']

lemma bwd_Pm (hI : Inv x η dl Ws t) (hd : Fin H) (p q : Fin S) :
    bPm dl hd (exSt x η dl Ws t.val) x p q = mtA x η dl Ws (Tag.dp hd t p q) := by
  rw [bPm_apply, m_dp, Finset.sum_div]
  refine Finset.sum_congr rfl fun c _ => ?_
  rw [bwd_A hI, fwd_Z hI]
  ring

lemma bwd_Sc (hI : Inv x η dl Ws t) (hd : Fin H) (p q : Fin S) :
    bSc dl hd (exSt x η dl Ws t.val) x p q = dSF (mtA x η dl Ws) t hd p q := by
  rw [bSc_apply]
  have hs : nSc hd (exSt x η dl Ws t.val) x p = fun j => mtA x η dl Ws (Tag.sc hd t p j) :=
    funext (fwd_Sc hI hd p)
  have hd' : bPm dl hd (exSt x η dl Ws t.val) x p = fun j => mtA x η dl Ws (Tag.dp hd t p j) :=
    funext (bwd_Pm hI hd p)
  rw [hs, hd', Ops.causalSoftmaxBackRow_apply]
  rfl

lemma bwd_V (hI : Inv x η dl Ws t) (hd : Fin H) (q : Fin S) (c : Fin n) :
    bV dl hd (exSt x η dl Ws t.val) x q c
      = (1 / (n : ℝ)) * evA x η dl Ws ((sdA x η dl Ws t).gZ 2 hd q) c := by
  rw [bV_apply, evA_gV, Finset.mul_sum]
  refine Finset.sum_congr rfl fun p _ => ?_
  rw [bwd_A hI, fwd_P hI]
  ring

lemma bwd_Q (hI : Inv x η dl Ws t) (hd : Fin H) (p : Fin S) (c : Fin n) :
    bQ dl hd (exSt x η dl Ws t.val) x p c
      = (1 / (n : ℝ)) * evA x η dl Ws ((sdA x η dl Ws t).gZ 0 hd p) c := by
  rw [bQ_apply, evA_gQ, Finset.mul_sum]
  refine Finset.sum_congr rfl fun k _ => ?_
  rw [bwd_Sc hI, fwd_Z hI]
  ring

lemma bwd_K (hI : Inv x η dl Ws t) (hd : Fin H) (q : Fin S) (c : Fin n) :
    bK dl hd (exSt x η dl Ws t.val) x q c
      = (1 / (n : ℝ)) * evA x η dl Ws ((sdA x η dl Ws t).gZ 1 hd q) c := by
  rw [bK_apply, evA_gK, Finset.mul_sum]
  refine Finset.sum_congr rfl fun p _ => ?_
  rw [bwd_Sc hI, fwd_Z hI]
  ring

/-- The executed backward signal at Q, K, V is 1/n times the program's scaled signal. -/
lemma bwd_Z (hI : Inv x η dl Ws t) (k : Fin 3) (hd : Fin H) (p : Fin S) (c : Fin n) :
    bZ dl k hd (exSt x η dl Ws t.val) x p c
      = (1 / (n : ℝ)) * evA x η dl Ws ((sdA x η dl Ws t).gZ k hd p) c := by
  fin_cases k
  · exact bwd_Q hI hd p c
  · exact bwd_K hI hd p c
  · exact bwd_V hI hd p c

/-- One term of the backward signal at the embedding output. -/
lemma bwd_Zback (hI : Inv x η dl Ws t) (k : Fin 3) (hd : Fin H) (p : Fin S) (j : Fin n) :
    (∑ i, bZ dl k hd (exSt x η dl Ws t.val) x p i * (exSt x η dl Ws t.val).WZ k hd i j) * (1 / Real.sqrt n)
      = (1 / (n : ℝ)) * (rwA x η dl Ws j ((numbering H S d T).idx (Tag.bz k hd t p))
        - η * ∑ r : Fin t.val, ∑ p' : Fin S, mtA x η dl Ws (Tag.zz k hd t (stp t r) p' p)
            * evA x η dl Ws ((sdA x η dl Ws (stp t r)).Hf p') j) := by
  rw [g_bz]
  have e : ∑ i, bZ dl k hd (exSt x η dl Ws t.val) x p i * (exSt x η dl Ws t.val).WZ k hd i j
      = (1 / (n : ℝ)) * ∑ i, evA x η dl Ws ((sdA x η dl Ws t).gZ k hd p) i
          * (exSt x η dl Ws t.val).WZ k hd i j := by
    rw [Finset.mul_sum]
    refine Finset.sum_congr rfl fun i _ => ?_
    rw [bwd_Z hI]
    ring
  have h := actT_of_outer η ((exSt x η dl Ws t.val).WZ k hd) (wsZ Ws k hd)
    (fun (r : Fin t.val) p' => Htk x η dl Ws (stp t r) p')
    (fun r p' i => evA x η dl Ws ((sdA x η dl Ws (stp t r)).gZ k hd p') i) (hI.2.2.1 k hd)
    (fun l => evA x η dl Ws ((sdA x η dl Ws t).gZ k hd p) l) j
  have h' : (∑ i, evA x η dl Ws ((sdA x η dl Ws t).gZ k hd p) i * (exSt x η dl Ws t.val).WZ k hd i j)
        * (1 / Real.sqrt n)
      = (∑ l, evA x η dl Ws ((sdA x η dl Ws t).gZ k hd p) l * wsZ Ws k hd l j) * (1 / Real.sqrt n)
        - η * ∑ r : Fin t.val, ∑ p' : Fin S, mtA x η dl Ws (Tag.zz k hd t (stp t r) p' p)
            * evA x η dl Ws ((sdA x η dl Ws (stp t r)).Hf p') j := by
    rw [h]
    congr 1
    congr 1
    refine Finset.sum_congr rfl fun r _ => Finset.sum_congr rfl fun p' _ => ?_
    rw [m_zz x η dl Ws k hd t (stp t r) r.isLt p' p]
    unfold Htk
    ring
  rw [e]
  calc (1 / (n : ℝ)) * (∑ i, evA x η dl Ws ((sdA x η dl Ws t).gZ k hd p) i
          * (exSt x η dl Ws t.val).WZ k hd i j) * (1 / Real.sqrt n)
      = (1 / (n : ℝ)) * ((∑ i, evA x η dl Ws ((sdA x η dl Ws t).gZ k hd p) i
          * (exSt x η dl Ws t.val).WZ k hd i j) * (1 / Real.sqrt n)) := by ring
    _ = _ := by rw [h']

lemma bwd_H (hI : Inv x η dl Ws t) (p : Fin S) (j : Fin n) :
    bH dl (exSt x η dl Ws t.val) x p j
      = (1 / (n : ℝ)) * evA x η dl Ws ((sdA x η dl Ws t).gH p) j := by
  rw [bH_apply, evA_gH, Finset.mul_sum]
  refine Finset.sum_congr rfl fun hd _ => ?_
  rw [Finset.mul_sum]
  exact Finset.sum_congr rfl fun k _ => bwd_Zback hI k hd p j

end Bwd

end TensorEngine.Programs.Heads

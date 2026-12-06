import Mathlib.Analysis.Real.Sqrt
import TensorEngine.Proofs.AttentionHeads.Exec2
import TensorEngine.Proofs.AttentionLimit.Outer

open Finset

noncomputable section

namespace TensorEngine.Programs.Heads

open Programs.AttnNet (Gx)

open GenX
open Programs.AttnNet (nMat evG act_of_filter actT_of_filter)

variable {H S d T : ℕ} {x : Fin S → Fin d → ℝ} {upd : Training} {dl : Fin S → ℝ → ℝ} {n : ℕ}
  {Ws : Idx (nMat (numbering H S d T) (4 * H)) n → ℝ} {t : Fin (T + 1)}

section Fwd

lemma fwd_H (hI : InvWith x upd dl Ws t) (p : Fin S) (i : Fin n) :
    nH (exStWith x upd dl Ws t.val) x p i = HtkWith x upd dl Ws t p i := by
  rw [nH_apply]
  unfold HtkWith
  rw [evA_Hf]
  simp only [hI.1]
  simp only [add_mul, Finset.sum_add_distrib]
  congr 1
  · rw [Finset.mul_sum]
    exact Finset.sum_congr rfl fun c _ => by ring
  · simp only [Gx, Finset.mul_sum, Finset.sum_mul]
    rw [Finset.sum_comm]
    refine Finset.sum_congr rfl fun r _ => ?_
    rw [Finset.sum_comm]
    refine Finset.sum_congr rfl fun p' _ => ?_
    exact Finset.sum_congr rfl fun c _ => by ring

lemma fwd_Z (hI : InvWith x upd dl Ws t) (k : Fin 3) (hd : Fin H) (p : Fin S) (i : Fin n) :
    nZ k hd (exStWith x upd dl Ws t.val) x p i = evAWith x upd dl Ws ((sdAWith x upd dl Ws t).Z k hd p) i := by
  rw [nZ_apply, evA_Z, g_fzWith]
  have hz : ∀ j, nH (exStWith x upd dl Ws t.val) x p j = HtkWith x upd dl Ws t p j := fun j => fwd_H hI p j
  simp only [hz]
  have h := act_of_filter upd.matrix ((exStWith x upd dl Ws t.val).WZ k hd) (wsZ Ws k hd)
    (fun (r : Fin t.val) p' => HtkWith x upd dl Ws (stp t r) p')
    (fun r p' i => evAWith x upd dl Ws ((sdAWith x upd dl Ws (stp t r)).gZ k hd p') i) (hI.2.2.1 k hd)
    (HtkWith x upd dl Ws t p) i
  rw [h]
  congr 1
  refine Finset.sum_congr rfl fun r _ => ?_
  congr 1
  refine Finset.sum_congr rfl fun p' _ => ?_
  rw [m_ghWith x upd dl Ws t (stp t r) r.isLt p' p]
  ring

lemma fwd_Sc (hI : InvWith x upd dl Ws t) (hd : Fin H) (p q : Fin S) :
    nSc hd (exStWith x upd dl Ws t.val) x p q = mtAWith x upd dl Ws (Tag.sc hd t p q) := by
  rw [nSc_apply, m_scWith, mul_one_div]
  simp only [fwd_Z hI]

lemma fwd_P (hI : InvWith x upd dl Ws t) (hd : Fin H) (p q : Fin S) :
    nP hd (exStWith x upd dl Ws t.val) x p q = pw (mtAWith x upd dl Ws) t hd p q := by
  rw [nP_apply]
  have hs : nSc hd (exStWith x upd dl Ws t.val) x p = fun j => mtAWith x upd dl Ws (Tag.sc hd t p j) :=
    funext (fwd_Sc hI hd p)
  rw [hs]
  rfl

lemma fwd_A (hI : InvWith x upd dl Ws t) (hd : Fin H) (p : Fin S) (c : Fin n) :
    nA hd (exStWith x upd dl Ws t.val) x p c = evAWith x upd dl Ws ((sdAWith x upd dl Ws t).A hd p) c := by
  rw [nA_apply, evA_A]
  refine Finset.sum_congr rfl fun q _ => ?_
  rw [fwd_P hI, fwd_Z hI]

lemma fwd_Yh (hI : InvWith x upd dl Ws t) (hd : Fin H) (p : Fin S) (i : Fin n) :
    nYh hd (exStWith x upd dl Ws t.val) x p i = evAWith x upd dl Ws ((sdAWith x upd dl Ws t).Y hd p) i := by
  rw [nYh_apply, evA_Y, g_foWith]
  have hz : nA hd (exStWith x upd dl Ws t.val) x p
      = fun j => evAWith x upd dl Ws ((sdAWith x upd dl Ws t).A hd p) j :=
    funext (fwd_A hI hd p)
  rw [hz]
  have h := act_of_filter upd.matrix ((exStWith x upd dl Ws t.val).WO hd) (wsO Ws hd)
    (fun (r : Fin t.val) p' => fun j => evAWith x upd dl Ws ((sdAWith x upd dl Ws (stp t r)).A hd p') j)
    (fun r p' i => evAWith x upd dl Ws ((sdAWith x upd dl Ws (stp t r)).gy p') i) (hI.2.2.2 hd)
    (fun j => evAWith x upd dl Ws ((sdAWith x upd dl Ws t).A hd p) j) i
  rw [h]
  congr 1
  refine Finset.sum_congr rfl fun r _ => ?_
  congr 1
  refine Finset.sum_congr rfl fun p' _ => ?_
  rw [m_aaWith x upd dl Ws hd t (stp t r) r.isLt p' p]
  ring

lemma fwd_Y (hI : InvWith x upd dl Ws t) (p : Fin S) (i : Fin n) :
    nY (exStWith x upd dl Ws t.val) x p i = evAWith x upd dl Ws (ytot (sdAWith x upd dl Ws t) p) i := by
  rw [evA_ytot]
  exact Finset.sum_congr rfl fun hd _ => fwd_Yh hI hd p i

lemma fwd_F (hI : InvWith x upd dl Ws t) (p : Fin S) :
    nF (exStWith x upd dl Ws t.val) x p = mtAWith x upd dl Ws (Tag.fm t p) := by
  rw [nF_apply, m_fmWith, mul_one_div]
  simp only [hI.2.1, fwd_Y hI]

end Fwd

section Bwd

lemma bwd_Y (hI : InvWith x upd dl Ws t) (p : Fin S) (i : Fin n) :
    bY dl (exStWith x upd dl Ws t.val) x p i
      = (1 / (n : ℝ)) * evAWith x upd dl Ws ((sdAWith x upd dl Ws t).gy p) i := by
  unfold bY
  rw [fwd_F hI, hI.2.1 i, evA_gy]
  ring

lemma bwd_A (hI : InvWith x upd dl Ws t) (hd : Fin H) (p : Fin S) (c : Fin n) :
    bA dl hd (exStWith x upd dl Ws t.val) x p c
      = (1 / (n : ℝ)) * evAWith x upd dl Ws ((sdAWith x upd dl Ws t).gA hd p) c := by
  rw [bA_apply, evA_gA, g_boWith]
  have e : ∑ i, bY dl (exStWith x upd dl Ws t.val) x p i * (exStWith x upd dl Ws t.val).WO hd i c
      = (1 / (n : ℝ)) * ∑ i, evAWith x upd dl Ws ((sdAWith x upd dl Ws t).gy p) i * (exStWith x upd dl Ws t.val).WO hd i c := by
    rw [Finset.mul_sum]
    refine Finset.sum_congr rfl fun i _ => ?_
    rw [bwd_Y hI]
    ring
  have h := actT_of_filter upd.matrix ((exStWith x upd dl Ws t.val).WO hd) (wsO Ws hd)
    (fun (r : Fin t.val) p' => fun j => evAWith x upd dl Ws ((sdAWith x upd dl Ws (stp t r)).A hd p') j)
    (fun r p' i => evAWith x upd dl Ws ((sdAWith x upd dl Ws (stp t r)).gy p') i) (hI.2.2.2 hd)
    (fun l => evAWith x upd dl Ws ((sdAWith x upd dl Ws t).gy p) l) c
  have h' : (∑ i, evAWith x upd dl Ws ((sdAWith x upd dl Ws t).gy p) i * (exStWith x upd dl Ws t.val).WO hd i c) * (1 / Real.sqrt n)
      = upd.matrix.base t.val * ((∑ l, evAWith x upd dl Ws ((sdAWith x upd dl Ws t).gy p) l * wsO Ws hd l c) * (1 / Real.sqrt n))
        + ∑ r : Fin t.val, upd.matrix.weight t.val r * ∑ p' : Fin S, mtAWith x upd dl Ws (Tag.yy t (stp t r) p' p)
            * evAWith x upd dl Ws ((sdAWith x upd dl Ws (stp t r)).A hd p') c := by
    rw [h]
    congr 1
    refine Finset.sum_congr rfl fun r _ => ?_
    congr 1
    refine Finset.sum_congr rfl fun p' _ => ?_
    rw [m_yyWith x upd dl Ws t (stp t r) r.isLt p' p]
    ring
  rw [e]
  calc (1 / (n : ℝ)) * (∑ i, evAWith x upd dl Ws ((sdAWith x upd dl Ws t).gy p) i * (exStWith x upd dl Ws t.val).WO hd i c)
        * (1 / Real.sqrt n)
      = (1 / (n : ℝ)) * ((∑ i, evAWith x upd dl Ws ((sdAWith x upd dl Ws t).gy p) i * (exStWith x upd dl Ws t.val).WO hd i c)
        * (1 / Real.sqrt n)) := by ring
    _ = _ := by rw [h']

lemma bwd_Pm (hI : InvWith x upd dl Ws t) (hd : Fin H) (p q : Fin S) :
    bPm dl hd (exStWith x upd dl Ws t.val) x p q = mtAWith x upd dl Ws (Tag.dp hd t p q) := by
  rw [bPm_apply, m_dpWith, Finset.sum_div]
  refine Finset.sum_congr rfl fun c _ => ?_
  rw [bwd_A hI, fwd_Z hI]
  ring

lemma bwd_Sc (hI : InvWith x upd dl Ws t) (hd : Fin H) (p q : Fin S) :
    bSc dl hd (exStWith x upd dl Ws t.val) x p q = dSF (mtAWith x upd dl Ws) t hd p q := by
  rw [bSc_apply]
  have hs : nSc hd (exStWith x upd dl Ws t.val) x p = fun j => mtAWith x upd dl Ws (Tag.sc hd t p j) :=
    funext (fwd_Sc hI hd p)
  have hd' : bPm dl hd (exStWith x upd dl Ws t.val) x p = fun j => mtAWith x upd dl Ws (Tag.dp hd t p j) :=
    funext (bwd_Pm hI hd p)
  rw [hs, hd', Ops.causalSoftmaxBackRow_apply]
  rfl

lemma bwd_V (hI : InvWith x upd dl Ws t) (hd : Fin H) (q : Fin S) (c : Fin n) :
    bV dl hd (exStWith x upd dl Ws t.val) x q c
      = (1 / (n : ℝ)) * evAWith x upd dl Ws ((sdAWith x upd dl Ws t).gZ 2 hd q) c := by
  rw [bV_apply, evA_gV, Finset.mul_sum]
  refine Finset.sum_congr rfl fun p _ => ?_
  rw [bwd_A hI, fwd_P hI]
  ring

lemma bwd_Q (hI : InvWith x upd dl Ws t) (hd : Fin H) (p : Fin S) (c : Fin n) :
    bQ dl hd (exStWith x upd dl Ws t.val) x p c
      = (1 / (n : ℝ)) * evAWith x upd dl Ws ((sdAWith x upd dl Ws t).gZ 0 hd p) c := by
  rw [bQ_apply, evA_gQ, Finset.mul_sum]
  refine Finset.sum_congr rfl fun k _ => ?_
  rw [bwd_Sc hI, fwd_Z hI]
  ring

lemma bwd_K (hI : InvWith x upd dl Ws t) (hd : Fin H) (q : Fin S) (c : Fin n) :
    bK dl hd (exStWith x upd dl Ws t.val) x q c
      = (1 / (n : ℝ)) * evAWith x upd dl Ws ((sdAWith x upd dl Ws t).gZ 1 hd q) c := by
  rw [bK_apply, evA_gK, Finset.mul_sum]
  refine Finset.sum_congr rfl fun p _ => ?_
  rw [bwd_Sc hI, fwd_Z hI]
  ring

/-- The executed backward signal at Q, K, V is 1/n times the program's scaled signal. -/
lemma bwd_Z (hI : InvWith x upd dl Ws t) (k : Fin 3) (hd : Fin H) (p : Fin S) (c : Fin n) :
    bZ dl k hd (exStWith x upd dl Ws t.val) x p c
      = (1 / (n : ℝ)) * evAWith x upd dl Ws ((sdAWith x upd dl Ws t).gZ k hd p) c := by
  fin_cases k
  · exact bwd_Q hI hd p c
  · exact bwd_K hI hd p c
  · exact bwd_V hI hd p c

/-- One term of the backward signal at the embedding output. -/
lemma bwd_Zback (hI : InvWith x upd dl Ws t) (k : Fin 3) (hd : Fin H) (p : Fin S) (j : Fin n) :
    (∑ i, bZ dl k hd (exStWith x upd dl Ws t.val) x p i * (exStWith x upd dl Ws t.val).WZ k hd i j) * (1 / Real.sqrt n)
      = (1 / (n : ℝ)) * (upd.matrix.base t.val * rwAWith x upd dl Ws j ((numbering H S d T).idx (Tag.bz k hd t p))
        + ∑ r : Fin t.val, upd.matrix.weight t.val r * ∑ p' : Fin S, mtAWith x upd dl Ws (Tag.zz k hd t (stp t r) p' p)
            * evAWith x upd dl Ws ((sdAWith x upd dl Ws (stp t r)).Hf p') j) := by
  rw [g_bzWith]
  have e : ∑ i, bZ dl k hd (exStWith x upd dl Ws t.val) x p i * (exStWith x upd dl Ws t.val).WZ k hd i j
      = (1 / (n : ℝ)) * ∑ i, evAWith x upd dl Ws ((sdAWith x upd dl Ws t).gZ k hd p) i
          * (exStWith x upd dl Ws t.val).WZ k hd i j := by
    rw [Finset.mul_sum]
    refine Finset.sum_congr rfl fun i _ => ?_
    rw [bwd_Z hI]
    ring
  have h := actT_of_filter upd.matrix ((exStWith x upd dl Ws t.val).WZ k hd) (wsZ Ws k hd)
    (fun (r : Fin t.val) p' => HtkWith x upd dl Ws (stp t r) p')
    (fun r p' i => evAWith x upd dl Ws ((sdAWith x upd dl Ws (stp t r)).gZ k hd p') i) (hI.2.2.1 k hd)
    (fun l => evAWith x upd dl Ws ((sdAWith x upd dl Ws t).gZ k hd p) l) j
  have h' : (∑ i, evAWith x upd dl Ws ((sdAWith x upd dl Ws t).gZ k hd p) i * (exStWith x upd dl Ws t.val).WZ k hd i j)
        * (1 / Real.sqrt n)
      = upd.matrix.base t.val * ((∑ l, evAWith x upd dl Ws ((sdAWith x upd dl Ws t).gZ k hd p) l * wsZ Ws k hd l j) * (1 / Real.sqrt n))
        + ∑ r : Fin t.val, upd.matrix.weight t.val r * ∑ p' : Fin S, mtAWith x upd dl Ws (Tag.zz k hd t (stp t r) p' p)
            * evAWith x upd dl Ws ((sdAWith x upd dl Ws (stp t r)).Hf p') j := by
    rw [h]
    congr 1
    refine Finset.sum_congr rfl fun r _ => ?_
    congr 1
    refine Finset.sum_congr rfl fun p' _ => ?_
    rw [m_zzWith x upd dl Ws k hd t (stp t r) r.isLt p' p]
    unfold HtkWith
    ring
  rw [e]
  calc (1 / (n : ℝ)) * (∑ i, evAWith x upd dl Ws ((sdAWith x upd dl Ws t).gZ k hd p) i
          * (exStWith x upd dl Ws t.val).WZ k hd i j) * (1 / Real.sqrt n)
      = (1 / (n : ℝ)) * ((∑ i, evAWith x upd dl Ws ((sdAWith x upd dl Ws t).gZ k hd p) i
          * (exStWith x upd dl Ws t.val).WZ k hd i j) * (1 / Real.sqrt n)) := by ring
    _ = _ := by rw [h']

lemma bwd_H (hI : InvWith x upd dl Ws t) (p : Fin S) (j : Fin n) :
    bH dl (exStWith x upd dl Ws t.val) x p j
      = (1 / (n : ℝ)) * evAWith x upd dl Ws ((sdAWith x upd dl Ws t).gH p) j := by
  rw [bH_apply, evA_gH, Finset.mul_sum]
  refine Finset.sum_congr rfl fun hd _ => ?_
  rw [Finset.mul_sum]
  exact Finset.sum_congr rfl fun k _ => bwd_Zback hI k hd p j

end Bwd

end TensorEngine.Programs.Heads

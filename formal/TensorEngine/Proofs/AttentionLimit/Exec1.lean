/- The attention program's G-vars and moments at the tags, as executed ops on the evaluated forms:
   `g_fq`, ..., `g_bo` (G-vars of the uses of W_Q, W_K, W_V, W_O (forward, transposed)) and the moment identities
   `m_gh`, `m_sc`, `m_aa`, `m_fm`, `m_yy`, `m_dp` (the moment of a tag is the average of the product of its two
   forms). Consequence of `attn_wellOrdered` and `gvar_use` / `mom_eq`. -/
import Mathlib.Analysis.Real.Sqrt
import Mathlib.Algebra.BigOperators.Ring.Finset
import TensorEngine.Proofs.AttentionLimit.FormsOrder2
import TensorEngine.Proofs.AttentionLimit.Net

open Finset

noncomputable section

namespace TensorEngine.Programs.AttnNet

open GenX

variable {S d T : ℕ} (x : Fin S → Fin d → ℝ) (η : ℝ) (dl : Fin S → ℝ → ℝ) {n : ℕ}
  (Ws : Idx (nMat (numbering S d T) 4) n → ℝ)

/-- The linear form c evaluated at coordinate i of the program's array. -/
abbrev evA (c : Tag S d T → ℝ) (i : Fin n) : ℝ := evG (numbering S d T) (attnSpec x η dl) Ws c i

/-- The moments of the program by tag. -/
abbrev mtA : Tag S d T → ℝ := mtM (numbering S d T) (attnSpec x η dl) Ws

/-- The row of G-vars of coordinate i by instruction index. -/
abbrev rwA (i : Fin n) : ℕ → ℝ := gRow (numbering S d T) (attnSpec x η dl) Ws i

/-- The token representation H_p = Σ_c x_pc u_c at coordinate i. -/
def Htok (p : Fin S) : Fin n → ℝ := fun i => evA x η dl Ws (hF (T := T) x p) i

/-- The shared matrix w of the program's arrays. -/
def wsMat (w : Fin 4) : Fin n → Fin n → ℝ :=
  blk Ws (⟨w.val, by have := w.isLt; unfold nMat; omega⟩ : Fin (nMat (numbering S d T) 4))

lemma attn_cst_use {a : Tag S d T} {u : Fin 4 × Bool} (h : attnUse a = some u) (w : Tag S d T → ℝ) :
    (attnSpec x η dl).cst a w = 0 := by
  simp [attnSpec, attnCst, h]

/-- G-var of a use of W_Q (forward) on H_p. -/
lemma g_fq (p : Fin S) (i : Fin n) :
    rwA x η dl Ws i ((numbering S d T).idx (Tag.fq p))
      = (∑ j, wsMat Ws 0 i j * Htok x η dl Ws p j) * (1 / Real.sqrt n) := by
  have h := gvar_use (attn_wellOrdered (η := η) (dl := dl) x) (Ws := Ws) (Tag.fq p) 0 false rfl i
  simp only [Bool.false_eq_true, if_false, Ops.linear_apply] at h
  refine h.trans ?_
  congr 1
  refine Finset.sum_congr rfl fun j _ => ?_
  rw [attn_cst_use (x := x) (η := η) (dl := dl) (a := Tag.fq p) rfl, zero_add]
  rfl

lemma g_fk (p : Fin S) (i : Fin n) :
    rwA x η dl Ws i ((numbering S d T).idx (Tag.fk p))
      = (∑ j, wsMat Ws 1 i j * Htok x η dl Ws p j) * (1 / Real.sqrt n) := by
  have h := gvar_use (attn_wellOrdered (η := η) (dl := dl) x) (Ws := Ws) (Tag.fk p) 1 false rfl i
  simp only [Bool.false_eq_true, if_false, Ops.linear_apply] at h
  refine h.trans ?_
  congr 1
  refine Finset.sum_congr rfl fun j _ => ?_
  rw [attn_cst_use (x := x) (η := η) (dl := dl) (a := Tag.fk p) rfl, zero_add]
  rfl

lemma g_fv (p : Fin S) (i : Fin n) :
    rwA x η dl Ws i ((numbering S d T).idx (Tag.fv p))
      = (∑ j, wsMat Ws 2 i j * Htok x η dl Ws p j) * (1 / Real.sqrt n) := by
  have h := gvar_use (attn_wellOrdered (η := η) (dl := dl) x) (Ws := Ws) (Tag.fv p) 2 false rfl i
  simp only [Bool.false_eq_true, if_false, Ops.linear_apply] at h
  refine h.trans ?_
  congr 1
  refine Finset.sum_congr rfl fun j _ => ?_
  rw [attn_cst_use (x := x) (η := η) (dl := dl) (a := Tag.fv p) rfl, zero_add]
  rfl

/-- G-var of W_O forward on A_tp. -/
lemma g_fo (t : Fin (T + 1)) (p : Fin S) (i : Fin n) :
    rwA x η dl Ws i ((numbering S d T).idx (Tag.fo t p))
      = (∑ j, wsMat Ws 3 i j * evA x η dl Ws ((sdF η dl (mtA x η dl Ws) t).A p) j) * (1 / Real.sqrt n) := by
  have h := gvar_use (attn_wellOrdered (η := η) (dl := dl) x) (Ws := Ws) (Tag.fo t p) 3 false rfl i
  simp only [Bool.false_eq_true, if_false, Ops.linear_apply] at h
  refine h.trans ?_
  congr 1
  refine Finset.sum_congr rfl fun j _ => ?_
  rw [attn_cst_use (x := x) (η := η) (dl := dl) (a := Tag.fo t p) rfl, zero_add]
  rfl

/-- G-var of W_O transposed on gy_tp. -/
lemma g_bo (t : Fin (T + 1)) (p : Fin S) (i : Fin n) :
    rwA x η dl Ws i ((numbering S d T).idx (Tag.bo t p))
      = (∑ l, evA x η dl Ws ((sdF η dl (mtA x η dl Ws) t).gy p) l * wsMat Ws 3 l i) * (1 / Real.sqrt n) := by
  have h := gvar_use (attn_wellOrdered (η := η) (dl := dl) x) (Ws := Ws) (Tag.bo t p) 3 true rfl i
  simp only [if_true, Ops.linearT_apply] at h
  refine h.trans ?_
  congr 1
  refine Finset.sum_congr rfl fun j _ => ?_
  rw [attn_cst_use (x := x) (η := η) (dl := dl) (a := Tag.bo t p) rfl, zero_add]
  rfl

/-- The moment hosted at tag a is the average of the product of its forms (by tag). -/
lemma m_eq (a : Tag S d T) :
    mtA x η dl Ws a = (∑ i, evA x η dl Ws ((attnSpec x η dl).pa a (mtA x η dl Ws)) i
      * evA x η dl Ws ((attnSpec x η dl).pb a (mtA x η dl Ws)) i) / n :=
  mom_eq (attn_wellOrdered (η := η) (dl := dl) x) a

lemma m_gh (p p' : Fin S) :
    mtA x η dl Ws (Tag.gh p p') = (∑ i, Htok x η dl Ws p i * Htok x η dl Ws p' i) / n := by
  rw [m_eq]
  rfl

lemma m_sc (t : Fin (T + 1)) (p q : Fin S) :
    mtA x η dl Ws (Tag.sc t p q) = (∑ i, evA x η dl Ws ((sdF η dl (mtA x η dl Ws) t).Q p) i
      * evA x η dl Ws ((sdF η dl (mtA x η dl Ws) t).K q) i) / n := by
  rw [m_eq]
  rfl

lemma m_aa (t r : Fin (T + 1)) (hr : r.val < t.val) (p' p : Fin S) :
    mtA x η dl Ws (Tag.aa t r p' p) = (∑ i, evA x η dl Ws ((sdF η dl (mtA x η dl Ws) r).A p') i
      * evA x η dl Ws ((sdF η dl (mtA x η dl Ws) t).A p) i) / n := by
  rw [m_eq]
  simp only [attnSpec, attnPa, attnPb, if_pos hr]

lemma m_fm (t : Fin (T + 1)) (p : Fin S) :
    mtA x η dl Ws (Tag.fm t p) = (∑ i, evA x η dl Ws ((sdF η dl (mtA x η dl Ws) t).v) i
      * evA x η dl Ws ((sdF η dl (mtA x η dl Ws) t).Y p) i) / n := by
  rw [m_eq]
  rfl

lemma m_yy (t r : Fin (T + 1)) (hr : r.val < t.val) (p' p : Fin S) :
    mtA x η dl Ws (Tag.yy t r p' p) = (∑ i, evA x η dl Ws ((sdF η dl (mtA x η dl Ws) r).gy p') i
      * evA x η dl Ws ((sdF η dl (mtA x η dl Ws) t).gy p) i) / n := by
  rw [m_eq]
  simp only [attnSpec, attnPa, attnPb, if_pos hr]

lemma m_dp (t : Fin (T + 1)) (p q : Fin S) :
    mtA x η dl Ws (Tag.dp t p q) = (∑ i, evA x η dl Ws ((sdF η dl (mtA x η dl Ws) t).gA p) i
      * evA x η dl Ws ((sdF η dl (mtA x η dl Ws) t).V q) i) / n := by
  rw [m_eq]
  rfl

end TensorEngine.Programs.AttnNet

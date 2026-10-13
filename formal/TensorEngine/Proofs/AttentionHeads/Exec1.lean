/- The multi-head attention program's G-vars and moments at the tags, as executed ops on the evaluated forms:
   `g_fz`, `g_fo`, `g_bo`, `g_bz` (G-vars of the uses of W_Q^h, W_K^h, W_V^h, W_O^h forward / transposed) and the moment
   identities `m_gh`, `m_sc`, `m_aa`, `m_fm`, `m_yy`, `m_dp`, `m_zz` (the moment of a tag is the average of the product of
   its two forms). Consequence of `attn_wellOrdered` and `gvar_use` / `mom_eq`. -/
import Mathlib.Analysis.Real.Sqrt
import Mathlib.Algebra.BigOperators.Ring.Finset
import TensorEngine.Proofs.AttentionHeads.Order
import TensorEngine.Proofs.AttentionHeads.Net
import TensorEngine.Proofs.AttentionLimit.Exec5

open Finset

noncomputable section

namespace TensorEngine.Programs.Heads

open GenX
open Programs.AttnNet (nMat evG gRow mtM gvar_use gvar_ph mom_eq)

variable {H S d T : ℕ} (x : Fin S → Fin d → ℝ) (η : ℝ) (dl : Fin S → ℝ → ℝ) {n : ℕ}
  (Ws : Idx (nMat (numbering H S d T) (4 * H)) n → ℝ)

/-- The linear form c evaluated at coordinate i of the program's array. -/
abbrev evA (c : Tag H S d T → ℝ) (i : Fin n) : ℝ := evG (numbering H S d T) (attnSpec x η dl) Ws c i

/-- The moments of the program by tag. -/
abbrev mtA : Tag H S d T → ℝ := mtM (numbering H S d T) (attnSpec x η dl) Ws

/-- The row of G-vars of coordinate i by instruction index. -/
abbrev rwA (i : Fin n) : ℕ → ℝ := gRow (numbering H S d T) (attnSpec x η dl) Ws i

/-- The forms of block t at the program's moments. -/
abbrev sdA (t : Fin (T + 1)) : Loc H S d T := sdF x η dl (mtA x η dl Ws) t

/-- The embedding output H_tp at coordinate i (the executed H after t steps, `fwd_H`). -/
def Htk (t : Fin (T + 1)) (p : Fin S) : Fin n → ℝ := fun i => evA x η dl Ws ((sdA x η dl Ws t).Hf p) i

/-- The shared matrix w of the program's arrays. -/
def wsMat (w : Fin (4 * H)) : Fin n → Fin n → ℝ :=
  blk Ws (⟨w.val, by have := w.isLt; unfold nMat; omega⟩ : Fin (nMat (numbering H S d T) (4 * H)))

/-- The matrix W_Q^h (k = 0), W_K^h (k = 1), W_V^h (k = 2). -/
def wsZ (k : Fin 3) (hd : Fin H) : Fin n → Fin n → ℝ := wsMat Ws (wi k.castSucc hd)

/-- The matrix W_O^h. -/
def wsO (hd : Fin H) : Fin n → Fin n → ℝ := wsMat Ws (wi 3 hd)

lemma attn_cst_use {a : Tag H S d T} {u : Fin (4 * H) × Bool} (h : attnUse a = some u) (w : Tag H S d T → ℝ) :
    (attnSpec x η dl).cst a w = 0 := by
  simp [attnSpec, attnCst, h]

/-- G-var of a use of W_k^h (forward) on H_tp. -/
lemma g_fz (k : Fin 3) (hd : Fin H) (t : Fin (T + 1)) (p : Fin S) (i : Fin n) :
    rwA x η dl Ws i ((numbering H S d T).idx (Tag.fz k hd t p))
      = (∑ j, wsZ Ws k hd i j * Htk x η dl Ws t p j) * (1 / Real.sqrt n) := by
  have h := gvar_use (attn_wellOrdered (η := η) (dl := dl) x) (Ws := Ws) (Tag.fz k hd t p) (wi k.castSucc hd) false rfl i
  simp only [Bool.false_eq_true, if_false, Ops.linear_apply] at h
  refine h.trans ?_
  congr 1
  refine Finset.sum_congr rfl fun j _ => ?_
  rw [attn_cst_use (x := x) (η := η) (dl := dl) (a := Tag.fz k hd t p) rfl, zero_add]
  rfl

/-- G-var of W_O^h forward on A^h_tp. -/
lemma g_fo (hd : Fin H) (t : Fin (T + 1)) (p : Fin S) (i : Fin n) :
    rwA x η dl Ws i ((numbering H S d T).idx (Tag.fo hd t p))
      = (∑ j, wsO Ws hd i j * evA x η dl Ws ((sdA x η dl Ws t).A hd p) j) * (1 / Real.sqrt n) := by
  have h := gvar_use (attn_wellOrdered (η := η) (dl := dl) x) (Ws := Ws) (Tag.fo hd t p) (wi 3 hd) false rfl i
  simp only [Bool.false_eq_true, if_false, Ops.linear_apply] at h
  refine h.trans ?_
  congr 1
  refine Finset.sum_congr rfl fun j _ => ?_
  rw [attn_cst_use (x := x) (η := η) (dl := dl) (a := Tag.fo hd t p) rfl, zero_add]
  rfl

/-- G-var of W_O^h transposed on gy_tp. -/
lemma g_bo (hd : Fin H) (t : Fin (T + 1)) (p : Fin S) (i : Fin n) :
    rwA x η dl Ws i ((numbering H S d T).idx (Tag.bo hd t p))
      = (∑ l, evA x η dl Ws ((sdA x η dl Ws t).gy p) l * wsO Ws hd l i) * (1 / Real.sqrt n) := by
  have h := gvar_use (attn_wellOrdered (η := η) (dl := dl) x) (Ws := Ws) (Tag.bo hd t p) (wi 3 hd) true rfl i
  simp only [if_true, Ops.linearT_apply] at h
  refine h.trans ?_
  congr 1
  refine Finset.sum_congr rfl fun j _ => ?_
  rw [attn_cst_use (x := x) (η := η) (dl := dl) (a := Tag.bo hd t p) rfl, zero_add]
  rfl

/-- G-var of W_k^h transposed on gZ^k_tp. -/
lemma g_bz (k : Fin 3) (hd : Fin H) (t : Fin (T + 1)) (p : Fin S) (i : Fin n) :
    rwA x η dl Ws i ((numbering H S d T).idx (Tag.bz k hd t p))
      = (∑ l, evA x η dl Ws ((sdA x η dl Ws t).gZ k hd p) l * wsZ Ws k hd l i) * (1 / Real.sqrt n) := by
  have h := gvar_use (attn_wellOrdered (η := η) (dl := dl) x) (Ws := Ws) (Tag.bz k hd t p) (wi k.castSucc hd) true rfl i
  simp only [if_true, Ops.linearT_apply] at h
  refine h.trans ?_
  congr 1
  refine Finset.sum_congr rfl fun j _ => ?_
  rw [attn_cst_use (x := x) (η := η) (dl := dl) (a := Tag.bz k hd t p) rfl, zero_add]
  rfl

/-- The moment hosted at tag a is the average of the product of its forms (by tag). -/
lemma m_eq (a : Tag H S d T) :
    mtA x η dl Ws a = (∑ i, evA x η dl Ws ((attnSpec x η dl).pa a (mtA x η dl Ws)) i
      * evA x η dl Ws ((attnSpec x η dl).pb a (mtA x η dl Ws)) i) / n :=
  mom_eq (attn_wellOrdered (η := η) (dl := dl) x) a

lemma m_gh (t r : Fin (T + 1)) (hr : r.val < t.val) (p' p : Fin S) :
    mtA x η dl Ws (Tag.gh t r p' p) = (∑ i, Htk x η dl Ws r p' i * Htk x η dl Ws t p i) / n := by
  rw [m_eq]
  simp only [attnSpec, attnPa, attnPb, if_pos hr]
  rfl

lemma m_sc (hd : Fin H) (t : Fin (T + 1)) (p q : Fin S) :
    mtA x η dl Ws (Tag.sc hd t p q) = (∑ i, evA x η dl Ws ((sdA x η dl Ws t).Z 0 hd p) i
      * evA x η dl Ws ((sdA x η dl Ws t).Z 1 hd q) i) / n := by
  rw [m_eq]
  rfl

lemma m_aa (hd : Fin H) (t r : Fin (T + 1)) (hr : r.val < t.val) (p' p : Fin S) :
    mtA x η dl Ws (Tag.aa hd t r p' p) = (∑ i, evA x η dl Ws ((sdA x η dl Ws r).A hd p') i
      * evA x η dl Ws ((sdA x η dl Ws t).A hd p) i) / n := by
  rw [m_eq]
  simp only [attnSpec, attnPa, attnPb, if_pos hr]

lemma m_fm (t : Fin (T + 1)) (p : Fin S) :
    mtA x η dl Ws (Tag.fm t p) = (∑ i, evA x η dl Ws ((sdA x η dl Ws t).v) i
      * evA x η dl Ws (ytot (sdA x η dl Ws t) p) i) / n := by
  rw [m_eq]
  rfl

lemma m_yy (t r : Fin (T + 1)) (hr : r.val < t.val) (p' p : Fin S) :
    mtA x η dl Ws (Tag.yy t r p' p) = (∑ i, evA x η dl Ws ((sdA x η dl Ws r).gy p') i
      * evA x η dl Ws ((sdA x η dl Ws t).gy p) i) / n := by
  rw [m_eq]
  simp only [attnSpec, attnPa, attnPb, if_pos hr]

lemma m_dp (hd : Fin H) (t : Fin (T + 1)) (p q : Fin S) :
    mtA x η dl Ws (Tag.dp hd t p q) = (∑ i, evA x η dl Ws ((sdA x η dl Ws t).gA hd p) i
      * evA x η dl Ws ((sdA x η dl Ws t).Z 2 hd q) i) / n := by
  rw [m_eq]
  rfl

lemma m_zz (k : Fin 3) (hd : Fin H) (t r : Fin (T + 1)) (hr : r.val < t.val) (p' p : Fin S) :
    mtA x η dl Ws (Tag.zz k hd t r p' p) = (∑ i, evA x η dl Ws ((sdA x η dl Ws r).gZ k hd p') i
      * evA x η dl Ws ((sdA x η dl Ws t).gZ k hd p) i) / n := by
  rw [m_eq]
  simp only [attnSpec, attnPa, attnPb, if_pos hr]

end TensorEngine.Programs.Heads

import Mathlib.Analysis.Real.Sqrt
import TensorEngine.Proofs.AttentionHeads.Order

open Finset

noncomputable section

namespace TensorEngine.Programs.Heads

open GenX
open Programs.AttnNet (nMat evG gRow mtM gvar_use gvar_ph mom_eq)

variable {H S d T : ℕ} (x : Fin S → Fin d → ℝ) (upd : Training) (dl : Fin S → ℝ → ℝ) {n : ℕ}
  (Ws : Idx (nMat (numbering H S d T) (4 * H)) n → ℝ)

/-- The linear form c evaluated at coordinate i of the program's array. -/
abbrev evAWith (c : Tag H S d T → ℝ) (i : Fin n) : ℝ := evG (numbering H S d T) (attnSpecWith x upd dl) Ws c i

/-- The moments of the program by tag. -/
abbrev mtAWith : Tag H S d T → ℝ := mtM (numbering H S d T) (attnSpecWith x upd dl) Ws

/-- The row of G-vars of coordinate i by instruction index. -/
abbrev rwAWith (i : Fin n) : ℕ → ℝ := gRow (numbering H S d T) (attnSpecWith x upd dl) Ws i

/-- The forms of block t at the program's moments. -/
abbrev sdAWith (t : Fin (T + 1)) : Loc H S d T := sdFWith x upd dl (mtAWith x upd dl Ws) t

/-- The embedding output H_tp at coordinate i (the executed H after t steps, `fwd_H`). -/
def HtkWith (t : Fin (T + 1)) (p : Fin S) : Fin n → ℝ := fun i => evAWith x upd dl Ws ((sdAWith x upd dl Ws t).Hf p) i

/-- The shared matrix w of the program's arrays. -/
def wsMat (w : Fin (4 * H)) : Fin n → Fin n → ℝ :=
  blk Ws (⟨w.val, by have := w.isLt; unfold nMat; omega⟩ : Fin (nMat (numbering H S d T) (4 * H)))

/-- The matrix W_Q^h (k = 0), W_K^h (k = 1), W_V^h (k = 2). -/
def wsZ (k : Fin 3) (hd : Fin H) : Fin n → Fin n → ℝ := wsMat Ws (wi k.castSucc hd)

/-- The matrix W_O^h. -/
def wsO (hd : Fin H) : Fin n → Fin n → ℝ := wsMat Ws (wi 3 hd)

lemma attn_cst_useWith {a : Tag H S d T} {u : Fin (4 * H) × Bool} (h : attnUse a = some u) (w : Tag H S d T → ℝ) :
    (attnSpecWith x upd dl).cst a w = 0 := by
  simp [attnSpecWith, attnCst, h]

/-- G-var of a use of W_k^h (forward) on H_tp. -/
lemma g_fzWith (k : Fin 3) (hd : Fin H) (t : Fin (T + 1)) (p : Fin S) (i : Fin n) :
    rwAWith x upd dl Ws i ((numbering H S d T).idx (Tag.fz k hd t p))
      = (∑ j, wsZ Ws k hd i j * HtkWith x upd dl Ws t p j) * (1 / Real.sqrt n) := by
  have h := gvar_use (attn_wellOrderedWith (upd := upd) (dl := dl) x) (Ws := Ws) (Tag.fz k hd t p) (wi k.castSucc hd) false rfl i
  simp only [Bool.false_eq_true, if_false, Ops.linear_apply] at h
  refine h.trans ?_
  congr 1
  refine Finset.sum_congr rfl fun j _ => ?_
  rw [attn_cst_useWith (x := x) (upd := upd) (dl := dl) (a := Tag.fz k hd t p) rfl, zero_add]
  rfl

/-- G-var of W_O^h forward on A^h_tp. -/
lemma g_foWith (hd : Fin H) (t : Fin (T + 1)) (p : Fin S) (i : Fin n) :
    rwAWith x upd dl Ws i ((numbering H S d T).idx (Tag.fo hd t p))
      = (∑ j, wsO Ws hd i j * evAWith x upd dl Ws ((sdAWith x upd dl Ws t).A hd p) j) * (1 / Real.sqrt n) := by
  have h := gvar_use (attn_wellOrderedWith (upd := upd) (dl := dl) x) (Ws := Ws) (Tag.fo hd t p) (wi 3 hd) false rfl i
  simp only [Bool.false_eq_true, if_false, Ops.linear_apply] at h
  refine h.trans ?_
  congr 1
  refine Finset.sum_congr rfl fun j _ => ?_
  rw [attn_cst_useWith (x := x) (upd := upd) (dl := dl) (a := Tag.fo hd t p) rfl, zero_add]
  rfl

/-- G-var of W_O^h transposed on gy_tp. -/
lemma g_boWith (hd : Fin H) (t : Fin (T + 1)) (p : Fin S) (i : Fin n) :
    rwAWith x upd dl Ws i ((numbering H S d T).idx (Tag.bo hd t p))
      = (∑ l, evAWith x upd dl Ws ((sdAWith x upd dl Ws t).gy p) l * wsO Ws hd l i) * (1 / Real.sqrt n) := by
  have h := gvar_use (attn_wellOrderedWith (upd := upd) (dl := dl) x) (Ws := Ws) (Tag.bo hd t p) (wi 3 hd) true rfl i
  simp only [if_true, Ops.linearT_apply] at h
  refine h.trans ?_
  congr 1
  refine Finset.sum_congr rfl fun j _ => ?_
  rw [attn_cst_useWith (x := x) (upd := upd) (dl := dl) (a := Tag.bo hd t p) rfl, zero_add]
  rfl

/-- G-var of W_k^h transposed on gZ^k_tp. -/
lemma g_bzWith (k : Fin 3) (hd : Fin H) (t : Fin (T + 1)) (p : Fin S) (i : Fin n) :
    rwAWith x upd dl Ws i ((numbering H S d T).idx (Tag.bz k hd t p))
      = (∑ l, evAWith x upd dl Ws ((sdAWith x upd dl Ws t).gZ k hd p) l * wsZ Ws k hd l i) * (1 / Real.sqrt n) := by
  have h := gvar_use (attn_wellOrderedWith (upd := upd) (dl := dl) x) (Ws := Ws) (Tag.bz k hd t p) (wi k.castSucc hd) true rfl i
  simp only [if_true, Ops.linearT_apply] at h
  refine h.trans ?_
  congr 1
  refine Finset.sum_congr rfl fun j _ => ?_
  rw [attn_cst_useWith (x := x) (upd := upd) (dl := dl) (a := Tag.bz k hd t p) rfl, zero_add]
  rfl

/-- The moment hosted at tag a is the average of the product of its forms (by tag). -/
lemma m_eqWith (a : Tag H S d T) :
    mtAWith x upd dl Ws a = (∑ i, evAWith x upd dl Ws ((attnSpecWith x upd dl).pa a (mtAWith x upd dl Ws)) i
      * evAWith x upd dl Ws ((attnSpecWith x upd dl).pb a (mtAWith x upd dl Ws)) i) / n :=
  mom_eq (attn_wellOrderedWith (upd := upd) (dl := dl) x) a

lemma m_ghWith (t r : Fin (T + 1)) (hr : r.val < t.val) (p' p : Fin S) :
    mtAWith x upd dl Ws (Tag.gh t r p' p) = (∑ i, HtkWith x upd dl Ws r p' i * HtkWith x upd dl Ws t p i) / n := by
  rw [m_eqWith]
  simp only [attnSpecWith, attnPaWith, attnPbWith, if_pos hr]
  rfl

lemma m_scWith (hd : Fin H) (t : Fin (T + 1)) (p q : Fin S) :
    mtAWith x upd dl Ws (Tag.sc hd t p q) = (∑ i, evAWith x upd dl Ws ((sdAWith x upd dl Ws t).Z 0 hd p) i
      * evAWith x upd dl Ws ((sdAWith x upd dl Ws t).Z 1 hd q) i) / n := by
  rw [m_eqWith]
  rfl

lemma m_aaWith (hd : Fin H) (t r : Fin (T + 1)) (hr : r.val < t.val) (p' p : Fin S) :
    mtAWith x upd dl Ws (Tag.aa hd t r p' p) = (∑ i, evAWith x upd dl Ws ((sdAWith x upd dl Ws r).A hd p') i
      * evAWith x upd dl Ws ((sdAWith x upd dl Ws t).A hd p) i) / n := by
  rw [m_eqWith]
  simp only [attnSpecWith, attnPaWith, attnPbWith, if_pos hr]

lemma m_fmWith (t : Fin (T + 1)) (p : Fin S) :
    mtAWith x upd dl Ws (Tag.fm t p) = (∑ i, evAWith x upd dl Ws ((sdAWith x upd dl Ws t).v) i
      * evAWith x upd dl Ws (ytot (sdAWith x upd dl Ws t) p) i) / n := by
  rw [m_eqWith]
  rfl

lemma m_yyWith (t r : Fin (T + 1)) (hr : r.val < t.val) (p' p : Fin S) :
    mtAWith x upd dl Ws (Tag.yy t r p' p) = (∑ i, evAWith x upd dl Ws ((sdAWith x upd dl Ws r).gy p') i
      * evAWith x upd dl Ws ((sdAWith x upd dl Ws t).gy p) i) / n := by
  rw [m_eqWith]
  simp only [attnSpecWith, attnPaWith, attnPbWith, if_pos hr]

lemma m_dpWith (hd : Fin H) (t : Fin (T + 1)) (p q : Fin S) :
    mtAWith x upd dl Ws (Tag.dp hd t p q) = (∑ i, evAWith x upd dl Ws ((sdAWith x upd dl Ws t).gA hd p) i
      * evAWith x upd dl Ws ((sdAWith x upd dl Ws t).Z 2 hd q) i) / n := by
  rw [m_eqWith]
  rfl

lemma m_zzWith (k : Fin 3) (hd : Fin H) (t r : Fin (T + 1)) (hr : r.val < t.val) (p' p : Fin S) :
    mtAWith x upd dl Ws (Tag.zz k hd t r p' p) = (∑ i, evAWith x upd dl Ws ((sdAWith x upd dl Ws r).gZ k hd p') i
      * evAWith x upd dl Ws ((sdAWith x upd dl Ws t).gZ k hd p) i) / n := by
  rw [m_eqWith]
  simp only [attnSpecWith, attnPaWith, attnPbWith, if_pos hr]

abbrev evA (x : Fin S → Fin d → ℝ) (η : ℝ) (dl : Fin S → ℝ → ℝ) :=
  evAWith (H := H) (T := T) x (Training.uniform (.sgd η)) dl (n := n)
abbrev sdA (x : Fin S → Fin d → ℝ) (η : ℝ) (dl : Fin S → ℝ → ℝ) :=
  sdAWith (H := H) (T := T) x (Training.uniform (.sgd η)) dl (n := n)

abbrev mtA (x : Fin S → Fin d → ℝ) (η : ℝ) (dl : Fin S → ℝ → ℝ) := mtAWith (H := H) (T := T) x (Training.uniform (.sgd η)) dl (n := n)
abbrev rwA (x : Fin S → Fin d → ℝ) (η : ℝ) (dl : Fin S → ℝ → ℝ) := rwAWith (H := H) (T := T) x (Training.uniform (.sgd η)) dl (n := n)

end TensorEngine.Programs.Heads

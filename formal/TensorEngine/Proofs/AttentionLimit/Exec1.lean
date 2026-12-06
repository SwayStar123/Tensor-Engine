import Mathlib.Analysis.Real.Sqrt
import TensorEngine.Proofs.AttentionLimit.FormsOrder2

open Finset

noncomputable section

namespace TensorEngine.Programs.AttnNet

open GenX

variable {S d T : ℕ} (x : Fin S → Fin d → ℝ) (upd : Training) (dl : Fin S → ℝ → ℝ) {n : ℕ}
  (Ws : Idx (nMat (numbering S d T) 4) n → ℝ)

/-- The linear form c evaluated at coordinate i of the program's array. -/
abbrev evAWith (c : Tag S d T → ℝ) (i : Fin n) : ℝ := evG (numbering S d T) (attnSpecWith x upd dl) Ws c i

/-- The moments of the program by tag. -/
abbrev mtAWith : Tag S d T → ℝ := mtM (numbering S d T) (attnSpecWith x upd dl) Ws

/-- The row of G-vars of coordinate i by instruction index. -/
abbrev rwAWith (i : Fin n) : ℕ → ℝ := gRow (numbering S d T) (attnSpecWith x upd dl) Ws i

/-- The token representation H_p = Σ_c x_pc u_c at coordinate i. -/
def HtokWith (p : Fin S) : Fin n → ℝ := fun i => evAWith x upd dl Ws (hF (T := T) x p) i

/-- The shared matrix w of the program's arrays. -/
def wsMat (w : Fin 4) : Fin n → Fin n → ℝ :=
  blk Ws (⟨w.val, by have := w.isLt; unfold nMat; omega⟩ : Fin (nMat (numbering S d T) 4))

lemma attn_cst_useWith {a : Tag S d T} {u : Fin 4 × Bool} (h : attnUse a = some u) (w : Tag S d T → ℝ) :
    (attnSpecWith x upd dl).cst a w = 0 := by
  simp [attnSpecWith, attnCst, h]

/-- G-var of a use of W_Q (forward) on H_p. -/
lemma g_fqWith (p : Fin S) (i : Fin n) :
    rwAWith x upd dl Ws i ((numbering S d T).idx (Tag.fq p))
      = (∑ j, wsMat Ws 0 i j * HtokWith x upd dl Ws p j) * (1 / Real.sqrt n) := by
  have h := gvar_use (attn_wellOrderedWith (upd := upd) (dl := dl) x) (Ws := Ws) (Tag.fq p) 0 false rfl i
  simp only [Bool.false_eq_true, if_false, Ops.linear_apply] at h
  refine h.trans ?_
  congr 1
  refine Finset.sum_congr rfl fun j _ => ?_
  rw [attn_cst_useWith (x := x) (upd := upd) (dl := dl) (a := Tag.fq p) rfl, zero_add]
  rfl

lemma g_fkWith (p : Fin S) (i : Fin n) :
    rwAWith x upd dl Ws i ((numbering S d T).idx (Tag.fk p))
      = (∑ j, wsMat Ws 1 i j * HtokWith x upd dl Ws p j) * (1 / Real.sqrt n) := by
  have h := gvar_use (attn_wellOrderedWith (upd := upd) (dl := dl) x) (Ws := Ws) (Tag.fk p) 1 false rfl i
  simp only [Bool.false_eq_true, if_false, Ops.linear_apply] at h
  refine h.trans ?_
  congr 1
  refine Finset.sum_congr rfl fun j _ => ?_
  rw [attn_cst_useWith (x := x) (upd := upd) (dl := dl) (a := Tag.fk p) rfl, zero_add]
  rfl

lemma g_fvWith (p : Fin S) (i : Fin n) :
    rwAWith x upd dl Ws i ((numbering S d T).idx (Tag.fv p))
      = (∑ j, wsMat Ws 2 i j * HtokWith x upd dl Ws p j) * (1 / Real.sqrt n) := by
  have h := gvar_use (attn_wellOrderedWith (upd := upd) (dl := dl) x) (Ws := Ws) (Tag.fv p) 2 false rfl i
  simp only [Bool.false_eq_true, if_false, Ops.linear_apply] at h
  refine h.trans ?_
  congr 1
  refine Finset.sum_congr rfl fun j _ => ?_
  rw [attn_cst_useWith (x := x) (upd := upd) (dl := dl) (a := Tag.fv p) rfl, zero_add]
  rfl

/-- G-var of W_O forward on A_tp. -/
lemma g_foWith (t : Fin (T + 1)) (p : Fin S) (i : Fin n) :
    rwAWith x upd dl Ws i ((numbering S d T).idx (Tag.fo t p))
      = (∑ j, wsMat Ws 3 i j * evAWith x upd dl Ws ((sdFWith upd dl (mtAWith x upd dl Ws) t).A p) j) * (1 / Real.sqrt n) := by
  have h := gvar_use (attn_wellOrderedWith (upd := upd) (dl := dl) x) (Ws := Ws) (Tag.fo t p) 3 false rfl i
  simp only [Bool.false_eq_true, if_false, Ops.linear_apply] at h
  refine h.trans ?_
  congr 1
  refine Finset.sum_congr rfl fun j _ => ?_
  rw [attn_cst_useWith (x := x) (upd := upd) (dl := dl) (a := Tag.fo t p) rfl, zero_add]
  rfl

/-- G-var of W_O transposed on gy_tp. -/
lemma g_boWith (t : Fin (T + 1)) (p : Fin S) (i : Fin n) :
    rwAWith x upd dl Ws i ((numbering S d T).idx (Tag.bo t p))
      = (∑ l, evAWith x upd dl Ws ((sdFWith upd dl (mtAWith x upd dl Ws) t).gy p) l * wsMat Ws 3 l i) * (1 / Real.sqrt n) := by
  have h := gvar_use (attn_wellOrderedWith (upd := upd) (dl := dl) x) (Ws := Ws) (Tag.bo t p) 3 true rfl i
  simp only [if_true, Ops.linearT_apply] at h
  refine h.trans ?_
  congr 1
  refine Finset.sum_congr rfl fun j _ => ?_
  rw [attn_cst_useWith (x := x) (upd := upd) (dl := dl) (a := Tag.bo t p) rfl, zero_add]
  rfl

/-- The moment hosted at tag a is the average of the product of its forms (by tag). -/
lemma m_eqWith (a : Tag S d T) :
    mtAWith x upd dl Ws a = (∑ i, evAWith x upd dl Ws ((attnSpecWith x upd dl).pa a (mtAWith x upd dl Ws)) i
      * evAWith x upd dl Ws ((attnSpecWith x upd dl).pb a (mtAWith x upd dl Ws)) i) / n :=
  mom_eq (attn_wellOrderedWith (upd := upd) (dl := dl) x) a

lemma m_ghWith (p p' : Fin S) :
    mtAWith x upd dl Ws (Tag.gh p p') = (∑ i, HtokWith x upd dl Ws p i * HtokWith x upd dl Ws p' i) / n := by
  rw [m_eqWith]
  rfl

lemma m_scWith (t : Fin (T + 1)) (p q : Fin S) :
    mtAWith x upd dl Ws (Tag.sc t p q) = (∑ i, evAWith x upd dl Ws ((sdFWith upd dl (mtAWith x upd dl Ws) t).Q p) i
      * evAWith x upd dl Ws ((sdFWith upd dl (mtAWith x upd dl Ws) t).K q) i) / n := by
  rw [m_eqWith]
  rfl

lemma m_aaWith (t r : Fin (T + 1)) (hr : r.val < t.val) (p' p : Fin S) :
    mtAWith x upd dl Ws (Tag.aa t r p' p) = (∑ i, evAWith x upd dl Ws ((sdFWith upd dl (mtAWith x upd dl Ws) r).A p') i
      * evAWith x upd dl Ws ((sdFWith upd dl (mtAWith x upd dl Ws) t).A p) i) / n := by
  rw [m_eqWith]
  simp only [attnSpecWith, attnPaWith, attnPbWith, if_pos hr]

lemma m_fmWith (t : Fin (T + 1)) (p : Fin S) :
    mtAWith x upd dl Ws (Tag.fm t p) = (∑ i, evAWith x upd dl Ws ((sdFWith upd dl (mtAWith x upd dl Ws) t).v) i
      * evAWith x upd dl Ws ((sdFWith upd dl (mtAWith x upd dl Ws) t).Y p) i) / n := by
  rw [m_eqWith]
  rfl

lemma m_yyWith (t r : Fin (T + 1)) (hr : r.val < t.val) (p' p : Fin S) :
    mtAWith x upd dl Ws (Tag.yy t r p' p) = (∑ i, evAWith x upd dl Ws ((sdFWith upd dl (mtAWith x upd dl Ws) r).gy p') i
      * evAWith x upd dl Ws ((sdFWith upd dl (mtAWith x upd dl Ws) t).gy p) i) / n := by
  rw [m_eqWith]
  simp only [attnSpecWith, attnPaWith, attnPbWith, if_pos hr]

lemma m_dpWith (t : Fin (T + 1)) (p q : Fin S) :
    mtAWith x upd dl Ws (Tag.dp t p q) = (∑ i, evAWith x upd dl Ws ((sdFWith upd dl (mtAWith x upd dl Ws) t).gA p) i
      * evAWith x upd dl Ws ((sdFWith upd dl (mtAWith x upd dl Ws) t).V q) i) / n := by
  rw [m_eqWith]
  rfl

abbrev mtA (x : Fin S → Fin d → ℝ) (η : ℝ) (dl : Fin S → ℝ → ℝ) := mtAWith (T := T) x (Training.uniform (.sgd η)) dl (n := n)
abbrev rwA (x : Fin S → Fin d → ℝ) (η : ℝ) (dl : Fin S → ℝ → ℝ) := rwAWith (T := T) x (Training.uniform (.sgd η)) dl (n := n)
abbrev Htok (x : Fin S → Fin d → ℝ) (η : ℝ) (dl : Fin S → ℝ → ℝ) := HtokWith (T := T) x (Training.uniform (.sgd η)) dl (n := n)

end TensorEngine.Programs.AttnNet

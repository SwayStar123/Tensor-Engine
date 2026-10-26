/- The order of the multi-head program's instructions (rank, then encoding) and the earlier uses of the opposite class of
   each family by tag: the class is read off `attnUse` (matrix `wi k h` and orientation), the blocks off the rank. -/
import Mathlib.Algebra.BigOperators.Ring.Finset
import TensorEngine.Proofs.AttentionHeads.Forms

open Finset

noncomputable section

namespace TensorEngine.Programs.Heads

open Programs.AttnNet (oppBefore cls_idx_opp_iff)

variable {H S d T : ℕ}

/-- The order of the positions: rank first, encoding second. -/
lemma idx_lt_iff (a b : Tag H S d T) :
    (numbering H S d T).idx a < (numbering H S d T).idx b ↔ (a.rk < b.rk ∨ (a.rk = b.rk ∧ a.enc < b.enc)) :=
  Programs.AttnNet.Numbering.ofKey_idx_lt_iff _ _ a b

lemma wi_inj {k k' : Fin 4} {h h' : Fin H} : wi k h = wi k' h' ↔ k = k' ∧ h = h' := by
  unfold wi
  rw [finProdFinEquiv.apply_eq_iff_eq, Prod.mk.injEq]

lemma castSucc_ne_three (k : Fin 3) : k.castSucc ≠ (3 : Fin 4) := by
  intro h
  have := congrArg Fin.val h
  simp at this
  omega

lemma three_ne_castSucc (k : Fin 3) : (3 : Fin 4) ≠ k.castSucc := (castSucc_ne_three k).symm

variable (x : Fin S → Fin d → ℝ) (η : ℝ) (dl : Fin S → ℝ → ℝ)

local notation "OB" => oppBefore (numbering H S d T) (attnSpec x η dl)

/-- The earlier uses of the opposite class of b. -/
lemma mem_ob_use {a b : Tag H S d T} {w : Fin (4 * H)} {dir : Bool} (hb : attnUse b = some (w, dir)) :
    a ∈ OB b ↔ attnUse a = some (w, !dir) ∧ (a.rk < b.rk ∨ (a.rk = b.rk ∧ a.enc < b.enc)) := by
  simp only [oppBefore, Finset.mem_filter, Finset.mem_univ, true_and, cls_idx_opp_iff, ← idx_lt_iff]
  constructor
  · rintro ⟨hlt, w', dir', h1, h2⟩
    have h1' : attnUse b = some (w', dir') := h1
    rw [hb] at h1'
    cases h1'
    exact ⟨h2, hlt⟩
  · rintro ⟨h, hlt⟩
    exact ⟨hlt, w, dir, hb, h⟩

lemma use_wk_iff {k : Fin 3} {hd : Fin H} {dir : Bool} {a : Tag H S d T} :
    attnUse a = some (wi k.castSucc hd, dir) ↔ ∃ t p, a = (if dir then Tag.bz k hd t p else Tag.fz k hd t p) := by
  cases a <;> cases dir <;> simp [attnUse, wi_inj, Fin.castSucc_inj, three_ne_castSucc]

lemma use_wo_iff {hd : Fin H} {dir : Bool} {a : Tag H S d T} :
    attnUse a = some (wi 3 hd, dir) ↔ ∃ t p, a = (if dir then Tag.bo hd t p else Tag.fo hd t p) := by
  cases a <;> cases dir <;> simp [attnUse, wi_inj, castSucc_ne_three]

set_option hygiene false in
/-- Close an opposite-class membership: the use pins the family, the rank orders the blocks. -/
local macro "family" : tactic =>
  `(tactic| (constructor
             · rintro ⟨⟨t', p', rfl⟩, h⟩
               refine ⟨t', p', rfl, ?_⟩
               simp only [Tag.rk] at h
               omega
             · rintro ⟨t', p', rfl, h⟩
               refine ⟨⟨t', p', rfl⟩, ?_⟩
               simp only [Tag.rk]
               omega))

/-- Before a forward use of W_k^h: the transposed uses of the earlier blocks. -/
lemma mem_oppBefore_fz {k : Fin 3} {hd : Fin H} {t : Fin (T + 1)} {p : Fin S} {a : Tag H S d T} :
    a ∈ OB (Tag.fz k hd t p) ↔ ∃ t' p', a = Tag.bz k hd t' p' ∧ t'.val < t.val := by
  rw [mem_ob_use x η dl (show attnUse (Tag.fz k hd t p : Tag H S d T) = some (wi k.castSucc hd, false) from rfl),
    use_wk_iff]
  simp only [Bool.not_false, ite_true]
  family

/-- Before a transposed use of W_k^h: the forward uses through its block. -/
lemma mem_oppBefore_bz {k : Fin 3} {hd : Fin H} {t : Fin (T + 1)} {p : Fin S} {a : Tag H S d T} :
    a ∈ OB (Tag.bz k hd t p) ↔ ∃ t' p', a = Tag.fz k hd t' p' ∧ t'.val ≤ t.val := by
  rw [mem_ob_use x η dl (show attnUse (Tag.bz k hd t p : Tag H S d T) = some (wi k.castSucc hd, true) from rfl),
    use_wk_iff]
  simp only [Bool.not_true, Bool.false_eq_true, ite_false]
  family

lemma mem_oppBefore_fo {hd : Fin H} {t : Fin (T + 1)} {p : Fin S} {a : Tag H S d T} :
    a ∈ OB (Tag.fo hd t p) ↔ ∃ t' p', a = Tag.bo hd t' p' ∧ t'.val < t.val := by
  rw [mem_ob_use x η dl (show attnUse (Tag.fo hd t p : Tag H S d T) = some (wi 3 hd, false) from rfl), use_wo_iff]
  simp only [Bool.not_false, ite_true]
  family

lemma mem_oppBefore_bo {hd : Fin H} {t : Fin (T + 1)} {p : Fin S} {a : Tag H S d T} :
    a ∈ OB (Tag.bo hd t p) ↔ ∃ t' p', a = Tag.fo hd t' p' ∧ t'.val ≤ t.val := by
  rw [mem_ob_use x η dl (show attnUse (Tag.bo hd t p : Tag H S d T) = some (wi 3 hd, true) from rfl), use_wo_iff]
  simp only [Bool.not_true, Bool.false_eq_true, ite_false]
  family

end TensorEngine.Programs.Heads

end

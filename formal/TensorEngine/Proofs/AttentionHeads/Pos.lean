/- The earlier uses of each family of the multi-head program by tag: the classes read off `attnUse` (matrix `wi k h` and
   orientation), the order off the numbering's encoding. Within one family of block t the earlier uses are the earlier
   positions; the earlier blocks' uses of the same matrix and orientation come before, those of the other orientation
   are the opposite class. -/
import Mathlib.Algebra.BigOperators.Ring.Finset
import TensorEngine.Proofs.AttentionHeads.Forms
import TensorEngine.Proofs.AttentionLimit.Classes

open Finset

noncomputable section

namespace TensorEngine.Programs.Heads

open Programs.AttnNet (sameBefore oppBefore cls_idx_eq_iff cls_idx_opp_iff pair_fixed_lt)

variable {H S d T : ℕ}

/-- The order of the positions: rank first, encoding second. -/
lemma idx_lt_iff (a b : Tag H S d T) :
    (numbering H S d T).idx a < (numbering H S d T).idx b ↔ (a.rk < b.rk ∨ (a.rk = b.rk ∧ a.enc < b.enc)) := by
  have h : (numbering H S d T).idx a < (numbering H S d T).idx b ↔ Tag.key a < Tag.key b := by
    show Tag.idx a < Tag.idx b ↔ _
    constructor
    · intro h
      by_contra hn
      rcases (not_lt.1 hn).lt_or_eq with hl | he
      · exact absurd h (Nat.lt_asymm (Tag.idx_lt_of_key hl))
      · have := Tag.key_inj he
        subst this
        exact lt_irrefl _ h
    · exact Tag.idx_lt_of_key
  rw [h]
  unfold Tag.key
  rw [Prod.Lex.toLex_lt_toLex]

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

local notation "SB" => sameBefore (numbering H S d T) (attnSpec x η dl)
local notation "OB" => oppBefore (numbering H S d T) (attnSpec x η dl)

/-- The earlier uses of the class of a use b: the same matrix and orientation, earlier in (rank, encoding). -/
lemma mem_sb_use {a b : Tag H S d T} (hb : attnUse b ≠ none) :
    a ∈ SB b ↔ attnUse a = attnUse b ∧ (a.rk < b.rk ∨ (a.rk = b.rk ∧ a.enc < b.enc)) := by
  simp only [sameBefore, Finset.mem_filter, Finset.mem_univ, true_and, cls_idx_eq_iff, ← idx_lt_iff]
  constructor
  · rintro ⟨hlt, rfl | ⟨-, h⟩⟩
    · exact absurd hlt (lt_irrefl _)
    · exact ⟨h, hlt⟩
  · rintro ⟨h, hlt⟩
    exact ⟨hlt, Or.inr ⟨hb, h⟩⟩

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
/-- Close a family membership: the use pins the family, the rank and encoding order the blocks and positions. -/
local macro "family" : tactic =>
  `(tactic| (constructor
             · rintro ⟨⟨t', p', rfl⟩, h⟩
               refine ⟨t', p', rfl, ?_⟩
               simp only [Tag.rk, Tag.enc] at h
               rcases h with h | ⟨h1, h2⟩
               · first | (left; omega) | omega
               · first | omega | (obtain rfl : t' = t := Fin.ext (by omega)
                                  right; exact ⟨rfl, by simpa [pair_fixed_lt] using h2⟩)
             · rintro ⟨t', p', rfl, h⟩
               refine ⟨⟨t', p', rfl⟩, ?_⟩
               first | (rcases h with h | ⟨rfl, h⟩
                        · simp only [Tag.rk]; omega
                        · simp [Tag.rk, Tag.enc, pair_fixed_lt, h])
                     | (simp only [Tag.rk]; omega)))

/-- The earlier uses of W_k^h forward: earlier blocks, then earlier positions of the same block. -/
lemma mem_sameBefore_fz {k : Fin 3} {hd : Fin H} {t : Fin (T + 1)} {p : Fin S} {a : Tag H S d T} :
    a ∈ SB (Tag.fz k hd t p) ↔ ∃ t' p', a = Tag.fz k hd t' p' ∧ (t'.val < t.val ∨ t' = t ∧ p' < p) := by
  rw [mem_sb_use x η dl (by simp [attnUse]), show attnUse (Tag.fz k hd t p : Tag H S d T)
    = some (wi k.castSucc hd, false) from rfl, use_wk_iff]
  simp only [Bool.false_eq_true, if_false]
  family

/-- Before a forward use of W_k^h: the transposed uses of the earlier blocks. -/
lemma mem_oppBefore_fz {k : Fin 3} {hd : Fin H} {t : Fin (T + 1)} {p : Fin S} {a : Tag H S d T} :
    a ∈ OB (Tag.fz k hd t p) ↔ ∃ t' p', a = Tag.bz k hd t' p' ∧ t'.val < t.val := by
  rw [mem_ob_use x η dl (show attnUse (Tag.fz k hd t p : Tag H S d T) = some (wi k.castSucc hd, false) from rfl),
    use_wk_iff]
  simp only [Bool.not_false, if_true]
  family

lemma mem_sameBefore_bz {k : Fin 3} {hd : Fin H} {t : Fin (T + 1)} {p : Fin S} {a : Tag H S d T} :
    a ∈ SB (Tag.bz k hd t p) ↔ ∃ t' p', a = Tag.bz k hd t' p' ∧ (t'.val < t.val ∨ t' = t ∧ p' < p) := by
  rw [mem_sb_use x η dl (by simp [attnUse]), show attnUse (Tag.bz k hd t p : Tag H S d T)
    = some (wi k.castSucc hd, true) from rfl, use_wk_iff]
  simp only [if_true]
  family

/-- Before a transposed use of W_k^h: the forward uses through its block. -/
lemma mem_oppBefore_bz {k : Fin 3} {hd : Fin H} {t : Fin (T + 1)} {p : Fin S} {a : Tag H S d T} :
    a ∈ OB (Tag.bz k hd t p) ↔ ∃ t' p', a = Tag.fz k hd t' p' ∧ t'.val ≤ t.val := by
  rw [mem_ob_use x η dl (show attnUse (Tag.bz k hd t p : Tag H S d T) = some (wi k.castSucc hd, true) from rfl),
    use_wk_iff]
  simp only [Bool.not_true, Bool.false_eq_true, if_false]
  family

lemma mem_sameBefore_fo {hd : Fin H} {t : Fin (T + 1)} {p : Fin S} {a : Tag H S d T} :
    a ∈ SB (Tag.fo hd t p) ↔ ∃ t' p', a = Tag.fo hd t' p' ∧ (t'.val < t.val ∨ t' = t ∧ p' < p) := by
  rw [mem_sb_use x η dl (by simp [attnUse]), show attnUse (Tag.fo hd t p : Tag H S d T)
    = some (wi 3 hd, false) from rfl, use_wo_iff]
  simp only [Bool.false_eq_true, if_false]
  family

lemma mem_oppBefore_fo {hd : Fin H} {t : Fin (T + 1)} {p : Fin S} {a : Tag H S d T} :
    a ∈ OB (Tag.fo hd t p) ↔ ∃ t' p', a = Tag.bo hd t' p' ∧ t'.val < t.val := by
  rw [mem_ob_use x η dl (show attnUse (Tag.fo hd t p : Tag H S d T) = some (wi 3 hd, false) from rfl), use_wo_iff]
  simp only [Bool.not_false, if_true]
  family

lemma mem_sameBefore_bo {hd : Fin H} {t : Fin (T + 1)} {p : Fin S} {a : Tag H S d T} :
    a ∈ SB (Tag.bo hd t p) ↔ ∃ t' p', a = Tag.bo hd t' p' ∧ (t'.val < t.val ∨ t' = t ∧ p' < p) := by
  rw [mem_sb_use x η dl (by simp [attnUse]), show attnUse (Tag.bo hd t p : Tag H S d T)
    = some (wi 3 hd, true) from rfl, use_wo_iff]
  simp only [if_true]
  family

lemma mem_oppBefore_bo {hd : Fin H} {t : Fin (T + 1)} {p : Fin S} {a : Tag H S d T} :
    a ∈ OB (Tag.bo hd t p) ↔ ∃ t' p', a = Tag.fo hd t' p' ∧ t'.val ≤ t.val := by
  rw [mem_ob_use x η dl (show attnUse (Tag.bo hd t p : Tag H S d T) = some (wi 3 hd, true) from rfl), use_wo_iff]
  simp only [Bool.not_true, Bool.false_eq_true, if_false]
  family

end TensorEngine.Programs.Heads

end

/- The earlier uses of each family of the attention program by tag (the classes read off `attnUse`, the order off the
   numbering's encoding), for the step-2 evaluation. -/
import Mathlib.Algebra.BigOperators.Ring.Finset
import TensorEngine.Proofs.AttentionLimit.Classes
import TensorEngine.Proofs.AttentionLimit.Forms

open Finset

noncomputable section

namespace TensorEngine.Programs.AttnNet

section Families

variable {S d T : ℕ} (x : Fin S → Fin d → ℝ) (η : ℝ) (dl : Fin S → ℝ → ℝ)

/-- The order of the positions: rank first, encoding second. -/
lemma idx_lt_iff (a b : Tag S d T) :
    (numbering S d T).idx a < (numbering S d T).idx b ↔ (a.rk < b.rk ∨ (a.rk = b.rk ∧ a.enc < b.enc)) := by
  have h : (numbering S d T).idx a < (numbering S d T).idx b ↔ Tag.key a < Tag.key b := by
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

/-- Earlier uses in one forward family are exactly those earlier in the numbering's encoding. -/
lemma mem_sameBefore_fo {t : Fin (T + 1)} {p : Fin S} {a : Tag S d T} :
    a ∈ sameBefore (numbering S d T) (attnSpec x η dl) (Tag.fo t p) ↔ ∃ t' p', a = Tag.fo t' p' ∧
      (t'.val < t.val ∨ t' = t ∧ Nat.pair t'.val p'.val < Nat.pair t.val p.val) := by
  simp only [sameBefore, Finset.mem_filter, Finset.mem_univ, true_and, idx_lt_iff,
    cls_idx_eq_iff]
  cases a <;> simp [attnSpec, attnUse, Tag.rk, Tag.enc, pair_fixed_lt] <;> omega

/-- Earlier transposed output uses are exactly those earlier in the numbering's encoding. -/
lemma mem_sameBefore_bo {t : Fin (T + 1)} {p : Fin S} {a : Tag S d T} :
    a ∈ sameBefore (numbering S d T) (attnSpec x η dl) (Tag.bo t p) ↔ ∃ t' p', a = Tag.bo t' p' ∧
      (t'.val < t.val ∨ t' = t ∧ Nat.pair t'.val p'.val < Nat.pair t.val p.val) := by
  simp only [sameBefore, Finset.mem_filter, Finset.mem_univ, true_and, idx_lt_iff,
    cls_idx_eq_iff]
  cases a <;> simp [attnSpec, attnUse, Tag.rk, Tag.enc, pair_fixed_lt] <;> omega

/-- Before a forward output use, the opposite class consists of all earlier-block transposed uses. -/
lemma mem_oppBefore_fo {t : Fin (T + 1)} {p : Fin S} {a : Tag S d T} :
    a ∈ oppBefore (numbering S d T) (attnSpec x η dl) (Tag.fo t p) ↔ ∃ t' p', a = Tag.bo t' p' ∧ t'.val < t.val := by
  simp only [oppBefore, Finset.mem_filter, Finset.mem_univ, true_and, idx_lt_iff,
    cls_idx_opp_iff]
  cases a <;> simp [attnSpec, attnUse, Tag.rk, Tag.enc] <;> omega

/-- Before a transposed output use, the opposite class consists of forward uses through that block. -/
lemma mem_oppBefore_bo {t : Fin (T + 1)} {p : Fin S} {a : Tag S d T} :
    a ∈ oppBefore (numbering S d T) (attnSpec x η dl) (Tag.bo t p) ↔ ∃ t' p', a = Tag.fo t' p' ∧ t'.val ≤ t.val := by
  simp only [oppBefore, Finset.mem_filter, Finset.mem_univ, true_and, idx_lt_iff,
    cls_idx_opp_iff]
  cases a <;> simp [attnSpec, attnUse, Tag.rk, Tag.enc] <;> omega

/-- Earlier uses of W_Q are the queries of earlier positions (likewise W_K, W_V). -/
lemma mem_sameBefore_fq {p : Fin S} {a : Tag S d T} :
    a ∈ sameBefore (numbering S d T) (attnSpec x η dl) (Tag.fq p) ↔ ∃ q, q < p ∧ a = Tag.fq q := by
  simp only [sameBefore, Finset.mem_filter, Finset.mem_univ, true_and, idx_lt_iff, cls_idx_eq_iff]
  cases a <;> simp [attnSpec, attnUse, Tag.rk, Tag.enc, pair_fixed_lt]

lemma mem_sameBefore_fk {p : Fin S} {a : Tag S d T} :
    a ∈ sameBefore (numbering S d T) (attnSpec x η dl) (Tag.fk p) ↔ ∃ q, q < p ∧ a = Tag.fk q := by
  simp only [sameBefore, Finset.mem_filter, Finset.mem_univ, true_and, idx_lt_iff, cls_idx_eq_iff]
  cases a <;> simp [attnSpec, attnUse, Tag.rk, Tag.enc, pair_fixed_lt]

lemma mem_sameBefore_fv {p : Fin S} {a : Tag S d T} :
    a ∈ sameBefore (numbering S d T) (attnSpec x η dl) (Tag.fv p) ↔ ∃ q, q < p ∧ a = Tag.fv q := by
  simp only [sameBefore, Finset.mem_filter, Finset.mem_univ, true_and, idx_lt_iff, cls_idx_eq_iff]
  cases a <;> simp [attnSpec, attnUse, Tag.rk, Tag.enc, pair_fixed_lt]

/-- W_Q, W_K, W_V are never used transposed. -/
lemma oppBefore_fwd (a : Tag S d T) (h : attnUse a = some (0, false) ∨ attnUse a = some (1, false) ∨
    attnUse a = some (2, false)) : oppBefore (numbering S d T) (attnSpec x η dl) a = ∅ := by
  ext b
  simp only [oppBefore, Finset.mem_filter, Finset.mem_univ, true_and, Finset.notMem_empty, iff_false,
    cls_idx_opp_iff]
  rintro ⟨-, w, dir, ha, hb⟩
  rcases h with h | h | h <;> simp only [attnSpec] at ha <;> rw [h] at ha <;> cases ha <;> cases b <;> simp [attnSpec, attnUse] at hb

/-- Within block 0 the earlier uses of a family are those of earlier positions. -/
lemma mem_sameBefore_fo0 {p : Fin S} {a : Tag S d T} :
    a ∈ sameBefore (numbering S d T) (attnSpec x η dl) (Tag.fo 0 p) ↔ ∃ q, q < p ∧ a = Tag.fo 0 q := by
  rw [mem_sameBefore_fo]
  constructor
  · rintro ⟨t', p', rfl, h | ⟨rfl, h⟩⟩
    · exact absurd h (by simp)
    · exact ⟨p', Fin.lt_def.2 ((pair_fixed_lt _ _ _).1 h), rfl⟩
  · rintro ⟨q, hq, rfl⟩
    exact ⟨0, q, rfl, Or.inr ⟨rfl, (pair_fixed_lt _ _ _).2 hq⟩⟩

lemma mem_sameBefore_bo0 {p : Fin S} {a : Tag S d T} :
    a ∈ sameBefore (numbering S d T) (attnSpec x η dl) (Tag.bo 0 p) ↔ ∃ q, q < p ∧ a = Tag.bo 0 q := by
  rw [mem_sameBefore_bo]
  constructor
  · rintro ⟨t', p', rfl, h | ⟨rfl, h⟩⟩
    · exact absurd h (by simp)
    · exact ⟨p', Fin.lt_def.2 ((pair_fixed_lt _ _ _).1 h), rfl⟩
  · rintro ⟨q, hq, rfl⟩
    exact ⟨0, q, rfl, Or.inr ⟨rfl, (pair_fixed_lt _ _ _).2 hq⟩⟩

end Families

end TensorEngine.Programs.AttnNet

end

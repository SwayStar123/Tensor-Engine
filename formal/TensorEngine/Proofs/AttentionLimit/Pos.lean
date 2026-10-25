/- Instruction positions of the attention program: the numbering is a bijection onto the first |Tag| positions, so a sum
   over earlier positions is a sum over earlier tags, and the classes of the uses of the shared matrices are read off
   `attnUse`. Specialised to S = d = T = 2 for the explicit class sums used by the step-2 evaluation. -/
import Mathlib.Algebra.BigOperators.Ring.Finset
import TensorEngine.Proofs.AttentionLimit.Forms

open Finset

noncomputable section

namespace TensorEngine.Programs.AttnNet

open GenX

section Generic

/-- The numbering is onto the first |Tag| positions. -/
lemma idx_surj {Tag : Type} [Fintype Tag] (N : Numbering Tag) (t : ℕ) (ht : t < Fintype.card Tag) :
    ∃ a, N.idx a = t := by
  have hinj : Function.Injective
      (fun a : Tag => (⟨N.idx a, N.lt_card a⟩ : Fin (Fintype.card Tag))) := by
    intro a b h
    exact N.inj (by simpa using congrArg Fin.val h)
  have hb := (Fintype.bijective_iff_injective_and_card _).2 ⟨hinj, by simp⟩
  obtain ⟨a, ha⟩ := hb.2 ⟨t, ht⟩
  exact ⟨a, by simpa using congrArg Fin.val ha⟩

/-- A sum over the first k positions is a sum over the tags of index < k. -/
lemma sum_pos_tag {Tag : Type} [Fintype Tag] (N : Numbering Tag) (k : ℕ) (hk : k ≤ Fintype.card Tag)
    (f : ℕ → ℝ) : ∑ t : Fin k, f t = ∑ a : Tag, if N.idx a < k then f (N.idx a) else 0 := by
  rw [← Finset.sum_filter]
  symm
  refine Finset.sum_bij (fun a ha => (⟨N.idx a, (Finset.mem_filter.1 ha).2⟩ : Fin k))
    (fun _ _ => Finset.mem_univ _) ?_ ?_ ?_
  · intro a _ b _ h
    exact N.inj (by simpa using congrArg Fin.val h)
  · intro t _
    obtain ⟨a, ha⟩ := idx_surj N t (lt_of_lt_of_le t.isLt hk)
    exact ⟨a, Finset.mem_filter.2 ⟨Finset.mem_univ _, by omega⟩, Fin.ext (by simpa using ha)⟩
  · intro a _
    rfl

/-- The matrix of any instruction is a shared one or its own fresh matrix. -/
lemma pMat_val_cases {Tag : Type} [Fintype Tag] {W : ℕ} (N : Numbering Tag) (sp : Spec Tag W) (j : ℕ)
    (hj : j < Fintype.card Tag) : ((pMat N sp j : Fin _) : ℕ) < W ∨ ((pMat N sp j : Fin _) : ℕ) = W + j := by
  unfold pMat
  rcases hl : N.lab j with _ | c
  · right
    simp [freshMat, hj.le]
  · rcases hu : sp.use c with _ | ⟨w, b⟩
    · right
      simp [hu, freshMat, hj.le]
    · left
      simp [hu]

variable {S d T : ℕ} (x : Fin S → Fin d → ℝ) (η : ℝ) (dl : Fin S → ℝ → ℝ)

private lemma pair_fixed_lt (k a b : ℕ) : Nat.pair k a < Nat.pair k b ↔ a < b := by
  constructor
  · intro h
    by_contra hn
    rcases Nat.eq_or_lt_of_le (Nat.le_of_not_gt hn) with rfl | hba
    · exact (Nat.lt_irrefl _ h)
    · exact (Nat.lt_asymm h (Nat.pair_lt_pair_right k hba))
  · exact Nat.pair_lt_pair_right k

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

lemma pMat_idx_some (a : Tag S d T) (w : Fin 4) (dir : Bool) (h : attnUse a = some (w, dir)) :
    ((pMat (numbering S d T) (attnSpec x η dl) ((numbering S d T).idx a) : Fin _) : ℕ) = w.val ∧
    pTr (numbering S d T) (attnSpec x η dl) ((numbering S d T).idx a) = dir := by
  unfold pMat pTr
  rw [Numbering.lab_idx]
  simp [attnSpec, h]

/-- The matrix and orientation of the instruction of a placeholder. -/
lemma pMat_idx_none (a : Tag S d T) (h : attnUse a = none) :
    ((pMat (numbering S d T) (attnSpec x η dl) ((numbering S d T).idx a) : Fin _) : ℕ)
      = 4 + (numbering S d T).idx a ∧
    pTr (numbering S d T) (attnSpec x η dl) ((numbering S d T).idx a) = false := by
  have hc := (numbering S d T).lt_card a
  unfold pMat pTr
  rw [Numbering.lab_idx]
  constructor
  · simp only [attnSpec, h, freshMat, min_eq_left hc.le]
  · simp only [attnSpec, h]

/-- Same class (matrix and orientation) of two instructions of the attention program, by tags. -/
lemma cls_idx_eq_iff (a b : Tag S d T) :
    cls (pMat (numbering S d T) (attnSpec x η dl)) (pTr (numbering S d T) (attnSpec x η dl)) ((numbering S d T).idx b)
      = cls (pMat (numbering S d T) (attnSpec x η dl)) (pTr (numbering S d T) (attnSpec x η dl))
          ((numbering S d T).idx a)
    ↔ b = a ∨ (attnUse a ≠ none ∧ attnUse b = attnUse a) := by
  rw [GenX.cls_eq_iff, Fin.ext_iff]
  rcases hu : attnUse a with _ | ⟨w, dir⟩ <;> rcases hv : attnUse b with _ | ⟨w', dir'⟩
  · obtain ⟨h1, h2⟩ := pMat_idx_none x η dl a hu
    obtain ⟨h3, h4⟩ := pMat_idx_none x η dl b hv
    rw [h1, h2, h3, h4]
    constructor
    · rintro ⟨h, -⟩
      exact Or.inl ((numbering S d T).inj (by omega))
    · rintro (h | ⟨h, -⟩)
      · subst h; exact ⟨rfl, rfl⟩
      · exact absurd rfl h
  · obtain ⟨h1, h2⟩ := pMat_idx_none x η dl a hu
    obtain ⟨h3, h4⟩ := pMat_idx_some x η dl b w' dir' hv
    rw [h1, h2, h3, h4]
    have := w'.isLt
    constructor
    · rintro ⟨h, -⟩
      omega
    · rintro (h | ⟨h, -⟩)
      · subst h; rw [hu] at hv; cases hv
      · exact absurd rfl h
  · obtain ⟨h1, h2⟩ := pMat_idx_some x η dl a w dir hu
    obtain ⟨h3, h4⟩ := pMat_idx_none x η dl b hv
    rw [h1, h2, h3, h4]
    have := w.isLt
    constructor
    · rintro ⟨h, -⟩
      omega
    · rintro (h | ⟨-, h⟩)
      · subst h; rw [hu] at hv; cases hv
      · cases h
  · obtain ⟨h1, h2⟩ := pMat_idx_some x η dl a w dir hu
    obtain ⟨h3, h4⟩ := pMat_idx_some x η dl b w' dir' hv
    rw [h1, h2, h3, h4]
    constructor
    · rintro ⟨h, h'⟩
      have hw : w' = w := Fin.ext h
      subst hw; subst h'
      exact Or.inr ⟨by simp, rfl⟩
    · rintro (h | ⟨-, h⟩)
      · subst h; rw [hu] at hv; cases hv; exact ⟨rfl, rfl⟩
      · cases h
        exact ⟨rfl, rfl⟩

/-- Opposite class: same matrix, other orientation. -/
lemma cls_idx_opp_iff (a b : Tag S d T) :
    cls (pMat (numbering S d T) (attnSpec x η dl)) (pTr (numbering S d T) (attnSpec x η dl)) ((numbering S d T).idx b)
      = oppClass (pMat (numbering S d T) (attnSpec x η dl)) (pTr (numbering S d T) (attnSpec x η dl))
          ((numbering S d T).idx a)
    ↔ ∃ w dir, attnUse a = some (w, dir) ∧ attnUse b = some (w, !dir) := by
  rw [GenX.cls_eq_opp_iff, Fin.ext_iff]
  rcases hu : attnUse a with _ | ⟨w, dir⟩ <;> rcases hv : attnUse b with _ | ⟨w', dir'⟩
  · obtain ⟨h1, h2⟩ := pMat_idx_none x η dl a hu
    obtain ⟨h3, h4⟩ := pMat_idx_none x η dl b hv
    rw [h1, h2, h3, h4]
    simp
  · obtain ⟨h1, h2⟩ := pMat_idx_none x η dl a hu
    obtain ⟨h3, h4⟩ := pMat_idx_some x η dl b w' dir' hv
    rw [h1, h2, h3, h4]
    have := w'.isLt
    simp
    omega
  · obtain ⟨h1, h2⟩ := pMat_idx_some x η dl a w dir hu
    obtain ⟨h3, h4⟩ := pMat_idx_none x η dl b hv
    rw [h1, h2, h3, h4]
    have := w.isLt
    simp
    intro h
    omega
  · obtain ⟨h1, h2⟩ := pMat_idx_some x η dl a w dir hu
    obtain ⟨h3, h4⟩ := pMat_idx_some x η dl b w' dir' hv
    rw [h1, h2, h3, h4]
    constructor
    · rintro ⟨h, h'⟩
      have hw : w' = w := Fin.ext h
      subst hw
      refine ⟨w', dir, rfl, ?_⟩
      cases dir <;> cases dir' <;> simp_all
    · rintro ⟨w2, dir2, h, h'⟩
      cases h
      cases h'
      refine ⟨rfl, ?_⟩
      cases dir <;> simp

/-- The tags of the same class as a that come before it. -/
def sameBefore (a : Tag S d T) : Finset (Tag S d T) :=
  Finset.univ.filter fun b => (numbering S d T).idx b < (numbering S d T).idx a ∧
    cls (pMat (numbering S d T) (attnSpec x η dl)) (pTr (numbering S d T) (attnSpec x η dl)) ((numbering S d T).idx b)
      = cls (pMat (numbering S d T) (attnSpec x η dl)) (pTr (numbering S d T) (attnSpec x η dl))
          ((numbering S d T).idx a)

/-- The tags of the opposite class that come before a. -/
def oppBefore (a : Tag S d T) : Finset (Tag S d T) :=
  Finset.univ.filter fun b => (numbering S d T).idx b < (numbering S d T).idx a ∧
    cls (pMat (numbering S d T) (attnSpec x η dl)) (pTr (numbering S d T) (attnSpec x η dl)) ((numbering S d T).idx b)
      = oppClass (pMat (numbering S d T) (attnSpec x η dl)) (pTr (numbering S d T) (attnSpec x η dl))
          ((numbering S d T).idx a)

lemma sameSum_eq (a : Tag S d T) (f : ℕ → ℝ) :
    ∑ t : Fin ((numbering S d T).idx a), (if cls (pMat (numbering S d T) (attnSpec x η dl))
        (pTr (numbering S d T) (attnSpec x η dl)) t = cls (pMat (numbering S d T) (attnSpec x η dl))
        (pTr (numbering S d T) (attnSpec x η dl)) ((numbering S d T).idx a) then f t else 0)
      = ∑ b ∈ sameBefore x η dl a, f ((numbering S d T).idx b) := by
  refine (sum_pos_tag (numbering S d T) ((numbering S d T).idx a) ((numbering S d T).lt_card a).le
    (fun t => if cls (pMat (numbering S d T) (attnSpec x η dl))
        (pTr (numbering S d T) (attnSpec x η dl)) t = cls (pMat (numbering S d T) (attnSpec x η dl))
        (pTr (numbering S d T) (attnSpec x η dl)) ((numbering S d T).idx a) then f t else 0)).trans ?_
  unfold sameBefore
  rw [Finset.sum_filter]
  refine Finset.sum_congr rfl fun b _ => ?_
  by_cases h1 : (numbering S d T).idx b < (numbering S d T).idx a <;>
    by_cases h2 : cls (pMat (numbering S d T) (attnSpec x η dl)) (pTr (numbering S d T) (attnSpec x η dl))
      ((numbering S d T).idx b) = cls (pMat (numbering S d T) (attnSpec x η dl))
      (pTr (numbering S d T) (attnSpec x η dl)) ((numbering S d T).idx a) <;> simp [h1, h2]

lemma oppSum_eq (a : Tag S d T) (f : ℕ → ℝ) :
    ∑ t : Fin ((numbering S d T).idx a), (if cls (pMat (numbering S d T) (attnSpec x η dl))
        (pTr (numbering S d T) (attnSpec x η dl)) t = oppClass (pMat (numbering S d T) (attnSpec x η dl))
        (pTr (numbering S d T) (attnSpec x η dl)) ((numbering S d T).idx a) then f t else 0)
      = ∑ b ∈ oppBefore x η dl a, f ((numbering S d T).idx b) := by
  refine (sum_pos_tag (numbering S d T) ((numbering S d T).idx a) ((numbering S d T).lt_card a).le
    (fun t => if cls (pMat (numbering S d T) (attnSpec x η dl))
        (pTr (numbering S d T) (attnSpec x η dl)) t = oppClass (pMat (numbering S d T) (attnSpec x η dl))
        (pTr (numbering S d T) (attnSpec x η dl)) ((numbering S d T).idx a) then f t else 0)).trans ?_
  unfold oppBefore
  rw [Finset.sum_filter]
  refine Finset.sum_congr rfl fun b _ => ?_
  by_cases h1 : (numbering S d T).idx b < (numbering S d T).idx a <;>
    by_cases h2 : cls (pMat (numbering S d T) (attnSpec x η dl)) (pTr (numbering S d T) (attnSpec x η dl))
      ((numbering S d T).idx b) = oppClass (pMat (numbering S d T) (attnSpec x η dl))
      (pTr (numbering S d T) (attnSpec x η dl)) ((numbering S d T).idx a) <;> simp [h1, h2]

lemma usedLater_of (a b : Tag S d T) (hab : (numbering S d T).idx a < (numbering S d T).idx b)
    (h : ∃ w dir dir', attnUse a = some (w, dir) ∧ attnUse b = some (w, dir')) :
    usedLater (pMat (numbering S d T) (attnSpec x η dl)) (nIns (numbering S d T)) ((numbering S d T).idx a) := by
  obtain ⟨w, dir, dir', ha, hb⟩ := h
  refine ⟨(numbering S d T).idx b, Finset.mem_Ioo.2 ⟨hab, (numbering S d T).lt_card b⟩, ?_⟩
  exact Fin.ext (by rw [(pMat_idx_some x η dl b w dir' hb).1, (pMat_idx_some x η dl a w dir ha).1])

end Generic

section GenericFamilies

variable {S d T : ℕ} (x : Fin S → Fin d → ℝ) (η : ℝ) (dl : Fin S → ℝ → ℝ)

/-- Earlier uses in one forward family are exactly those earlier in the numbering's encoding. -/
lemma mem_sameBefore_fo {t : Fin (T + 1)} {p : Fin S} {a : Tag S d T} :
    a ∈ sameBefore x η dl (Tag.fo t p) ↔ ∃ t' p', a = Tag.fo t' p' ∧
      (t'.val < t.val ∨ t' = t ∧ Nat.pair t'.val p'.val < Nat.pair t.val p.val) := by
  simp only [sameBefore, Finset.mem_filter, Finset.mem_univ, true_and, idx_lt_iff,
    cls_idx_eq_iff]
  cases a <;> simp [attnUse, Tag.rk, Tag.enc, pair_fixed_lt] <;> omega

/-- Earlier transposed output uses are exactly those earlier in the numbering's encoding. -/
lemma mem_sameBefore_bo {t : Fin (T + 1)} {p : Fin S} {a : Tag S d T} :
    a ∈ sameBefore x η dl (Tag.bo t p) ↔ ∃ t' p', a = Tag.bo t' p' ∧
      (t'.val < t.val ∨ t' = t ∧ Nat.pair t'.val p'.val < Nat.pair t.val p.val) := by
  simp only [sameBefore, Finset.mem_filter, Finset.mem_univ, true_and, idx_lt_iff,
    cls_idx_eq_iff]
  cases a <;> simp [attnUse, Tag.rk, Tag.enc, pair_fixed_lt] <;> omega

/-- Before a forward output use, the opposite class consists of all earlier-block transposed uses. -/
lemma mem_oppBefore_fo {t : Fin (T + 1)} {p : Fin S} {a : Tag S d T} :
    a ∈ oppBefore x η dl (Tag.fo t p) ↔ ∃ t' p', a = Tag.bo t' p' ∧ t'.val < t.val := by
  simp only [oppBefore, Finset.mem_filter, Finset.mem_univ, true_and, idx_lt_iff,
    cls_idx_opp_iff]
  cases a <;> simp [attnUse, Tag.rk, Tag.enc] <;> omega

/-- Before a transposed output use, the opposite class consists of forward uses through that block. -/
lemma mem_oppBefore_bo {t : Fin (T + 1)} {p : Fin S} {a : Tag S d T} :
    a ∈ oppBefore x η dl (Tag.bo t p) ↔ ∃ t' p', a = Tag.fo t' p' ∧ t'.val ≤ t.val := by
  simp only [oppBefore, Finset.mem_filter, Finset.mem_univ, true_and, idx_lt_iff,
    cls_idx_opp_iff]
  cases a <;> simp [attnUse, Tag.rk, Tag.enc] <;> omega

/-- Earlier uses of W_Q are the queries of earlier positions (likewise W_K, W_V). -/
lemma mem_sameBefore_fq {p : Fin S} {a : Tag S d T} :
    a ∈ sameBefore x η dl (Tag.fq p) ↔ ∃ q, q < p ∧ a = Tag.fq q := by
  simp only [sameBefore, Finset.mem_filter, Finset.mem_univ, true_and, idx_lt_iff, cls_idx_eq_iff]
  cases a <;> simp [attnUse, Tag.rk, Tag.enc, pair_fixed_lt]

lemma mem_sameBefore_fk {p : Fin S} {a : Tag S d T} :
    a ∈ sameBefore x η dl (Tag.fk p) ↔ ∃ q, q < p ∧ a = Tag.fk q := by
  simp only [sameBefore, Finset.mem_filter, Finset.mem_univ, true_and, idx_lt_iff, cls_idx_eq_iff]
  cases a <;> simp [attnUse, Tag.rk, Tag.enc, pair_fixed_lt]

lemma mem_sameBefore_fv {p : Fin S} {a : Tag S d T} :
    a ∈ sameBefore x η dl (Tag.fv p) ↔ ∃ q, q < p ∧ a = Tag.fv q := by
  simp only [sameBefore, Finset.mem_filter, Finset.mem_univ, true_and, idx_lt_iff, cls_idx_eq_iff]
  cases a <;> simp [attnUse, Tag.rk, Tag.enc, pair_fixed_lt]

/-- W_Q, W_K, W_V are never used transposed. -/
lemma oppBefore_fwd (a : Tag S d T) (h : attnUse a = some (0, false) ∨ attnUse a = some (1, false) ∨
    attnUse a = some (2, false)) : oppBefore x η dl a = ∅ := by
  ext b
  simp only [oppBefore, Finset.mem_filter, Finset.mem_univ, true_and, Finset.notMem_empty, iff_false,
    cls_idx_opp_iff]
  rintro ⟨-, w, dir, ha, hb⟩
  rcases h with h | h | h <;> rw [h] at ha <;> cases ha <;> cases b <;> simp [attnUse] at hb

/-- Within block 0 the earlier uses of a family are those of earlier positions. -/
lemma mem_sameBefore_fo0 {p : Fin S} {a : Tag S d T} :
    a ∈ sameBefore x η dl (Tag.fo 0 p) ↔ ∃ q, q < p ∧ a = Tag.fo 0 q := by
  rw [mem_sameBefore_fo]
  constructor
  · rintro ⟨t', p', rfl, h | ⟨rfl, h⟩⟩
    · exact absurd h (by simp)
    · exact ⟨p', Fin.lt_def.2 ((pair_fixed_lt _ _ _).1 h), rfl⟩
  · rintro ⟨q, hq, rfl⟩
    exact ⟨0, q, rfl, Or.inr ⟨rfl, (pair_fixed_lt _ _ _).2 hq⟩⟩

lemma mem_sameBefore_bo0 {p : Fin S} {a : Tag S d T} :
    a ∈ sameBefore x η dl (Tag.bo 0 p) ↔ ∃ q, q < p ∧ a = Tag.bo 0 q := by
  rw [mem_sameBefore_bo]
  constructor
  · rintro ⟨t', p', rfl, h | ⟨rfl, h⟩⟩
    · exact absurd h (by simp)
    · exact ⟨p', Fin.lt_def.2 ((pair_fixed_lt _ _ _).1 h), rfl⟩
  · rintro ⟨q, hq, rfl⟩
    exact ⟨0, q, rfl, Or.inr ⟨rfl, (pair_fixed_lt _ _ _).2 hq⟩⟩

end GenericFamilies

section Two

variable (x : Fin 2 → Fin 2 → ℝ) (η : ℝ) (dl : Fin 2 → ℝ → ℝ)

/-- The explicit sets are finite checks over the 2-2-2 tag type: after reducing the class conditions to tag
conditions (`idx_lt_iff`, `cls_idx_eq_iff`), the kernel decides them. -/
local macro "same_tac" : tactic =>
  `(tactic| (ext b
             simp only [sameBefore, Finset.mem_filter, Finset.mem_univ, true_and, idx_lt_iff, cls_idx_eq_iff]
             revert b
             decide +kernel))

local macro "opp_tac" : tactic =>
  `(tactic| (ext b
             simp only [oppBefore, Finset.mem_filter, Finset.mem_univ, true_and, idx_lt_iff, cls_idx_opp_iff]
             revert b
             decide +kernel))

/-! The explicit sets for S = d = T = 2 (positions of the uses of W_Q, W_K, W_V, W_O). -/

lemma sameBefore_fq1 : sameBefore x η dl (Tag.fq 1 : Tag 2 2 2) = {Tag.fq 0} := by same_tac
lemma sameBefore_fk1 : sameBefore x η dl (Tag.fk 1 : Tag 2 2 2) = {Tag.fk 0} := by same_tac
lemma sameBefore_fv1 : sameBefore x η dl (Tag.fv 1 : Tag 2 2 2) = {Tag.fv 0} := by same_tac
lemma sameBefore_fq0 : sameBefore x η dl (Tag.fq 0 : Tag 2 2 2) = ∅ := by same_tac
lemma sameBefore_fk0 : sameBefore x η dl (Tag.fk 0 : Tag 2 2 2) = ∅ := by same_tac
lemma sameBefore_fv0 : sameBefore x η dl (Tag.fv 0 : Tag 2 2 2) = ∅ := by same_tac
lemma oppBefore_fq (p : Fin 2) : oppBefore x η dl (Tag.fq p : Tag 2 2 2) = ∅ := by
  fin_cases p <;> opp_tac
lemma oppBefore_fk (p : Fin 2) : oppBefore x η dl (Tag.fk p : Tag 2 2 2) = ∅ := by
  fin_cases p <;> opp_tac
lemma oppBefore_fv (p : Fin 2) : oppBefore x η dl (Tag.fv p : Tag 2 2 2) = ∅ := by
  fin_cases p <;> opp_tac

lemma sameBefore_fo00 : sameBefore x η dl (Tag.fo 0 0 : Tag 2 2 2) = ∅ := by same_tac
lemma sameBefore_fo01 : sameBefore x η dl (Tag.fo 0 1 : Tag 2 2 2) = {Tag.fo 0 0} := by same_tac
lemma sameBefore_fo10 : sameBefore x η dl (Tag.fo 1 0 : Tag 2 2 2) = {Tag.fo 0 0, Tag.fo 0 1} := by same_tac
lemma sameBefore_fo11 : sameBefore x η dl (Tag.fo 1 1 : Tag 2 2 2) = {Tag.fo 0 0, Tag.fo 0 1, Tag.fo 1 0} := by
  same_tac
lemma oppBefore_fo00 : oppBefore x η dl (Tag.fo 0 0 : Tag 2 2 2) = ∅ := by opp_tac
lemma oppBefore_fo01 : oppBefore x η dl (Tag.fo 0 1 : Tag 2 2 2) = ∅ := by opp_tac
lemma oppBefore_fo10 : oppBefore x η dl (Tag.fo 1 0 : Tag 2 2 2) = {Tag.bo 0 0, Tag.bo 0 1} := by opp_tac
lemma oppBefore_fo11 : oppBefore x η dl (Tag.fo 1 1 : Tag 2 2 2) = {Tag.bo 0 0, Tag.bo 0 1} := by opp_tac

lemma sameBefore_bo00 : sameBefore x η dl (Tag.bo 0 0 : Tag 2 2 2) = ∅ := by same_tac
lemma sameBefore_bo01 : sameBefore x η dl (Tag.bo 0 1 : Tag 2 2 2) = {Tag.bo 0 0} := by same_tac
lemma sameBefore_bo10 : sameBefore x η dl (Tag.bo 1 0 : Tag 2 2 2) = {Tag.bo 0 0, Tag.bo 0 1} := by same_tac
lemma sameBefore_bo11 : sameBefore x η dl (Tag.bo 1 1 : Tag 2 2 2) = {Tag.bo 0 0, Tag.bo 0 1, Tag.bo 1 0} := by
  same_tac
lemma oppBefore_bo00 : oppBefore x η dl (Tag.bo 0 0 : Tag 2 2 2) = {Tag.fo 0 0, Tag.fo 0 1} := by opp_tac
lemma oppBefore_bo01 : oppBefore x η dl (Tag.bo 0 1 : Tag 2 2 2) = {Tag.fo 0 0, Tag.fo 0 1} := by opp_tac
lemma oppBefore_bo10 : oppBefore x η dl (Tag.bo 1 0 : Tag 2 2 2)
    = {Tag.fo 0 0, Tag.fo 0 1, Tag.fo 1 0, Tag.fo 1 1} := by opp_tac
lemma oppBefore_bo11 : oppBefore x η dl (Tag.bo 1 1 : Tag 2 2 2)
    = {Tag.fo 0 0, Tag.fo 0 1, Tag.fo 1 0, Tag.fo 1 1} := by opp_tac

end Two

end TensorEngine.Programs.AttnNet

end

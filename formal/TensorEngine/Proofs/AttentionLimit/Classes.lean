/- Instruction classes of a linear-coefficient program by tag (any `Numbering`, any `Spec`): the numbering is a bijection
   onto the first |Tag| positions, so a sum over earlier positions is a sum over earlier tags (`sameSum_eq`,
   `oppSum_eq`), and the class (matrix and orientation) of an instruction is read off `Spec.use` (`cls_idx_eq_iff`,
   `cls_idx_opp_iff`). `Numbering.ofKey` numbers a label type by (rank, injective encoding). -/
import Mathlib.Algebra.BigOperators.Ring.Finset
import TensorEngine.Proofs.AttentionLimit.LinProg

open Finset

noncomputable section

namespace TensorEngine.Programs.AttnNet

open GenX

/-! ### The numbering by (rank, encoding) -/

section OfKey

variable {Tag : Type} [Fintype Tag] (rk enc : Tag → ℕ)

/-- The number of labels below a in the lexicographic order of (rank, encoding). -/
def keyIdx (a : Tag) : ℕ := (univ.filter fun b => toLex (rk b, enc b) < toLex (rk a, enc a)).card

lemma keyIdx_lt {a b : Tag} (h : toLex (rk a, enc a) < toLex (rk b, enc b)) : keyIdx rk enc a < keyIdx rk enc b := by
  unfold keyIdx
  refine Finset.card_lt_card (Finset.ssubset_iff_of_subset ?_ |>.2 ⟨a, ?_, ?_⟩)
  · intro c hc
    simp only [mem_filter, mem_univ, true_and] at hc ⊢
    exact lt_trans hc h
  · simp [h]
  · simp

variable {enc} (henc : Function.Injective enc)
include henc

lemma keyIdx_lt_iff (a b : Tag) :
    keyIdx rk enc a < keyIdx rk enc b ↔ toLex (rk a, enc a) < toLex (rk b, enc b) := by
  refine ⟨fun h => ?_, keyIdx_lt rk enc⟩
  by_contra hn
  rcases (not_lt.1 hn).lt_or_eq with hl | he
  · exact absurd h (Nat.lt_asymm (keyIdx_lt rk enc hl))
  · obtain rfl : b = a := henc (show enc b = enc a by simpa using congrArg (fun z => (ofLex z).2) he)
    exact lt_irrefl _ h

/-- The numbering of a finite label type by rank first, an injective encoding second. -/
def Numbering.ofKey : Numbering Tag where
  idx := keyIdx rk enc
  rk := rk
  inj := fun a b h => by
    rcases lt_trichotomy (keyIdx rk enc a) (keyIdx rk enc b) with hl | he | hg
    · exact absurd h hl.ne
    · by_contra hne
      rcases lt_trichotomy (toLex (rk a, enc a)) (toLex (rk b, enc b)) with hl | hk | hg
      · exact absurd h (keyIdx_lt rk enc hl).ne
      · exact hne (henc (show enc a = enc b by simpa using congrArg (fun z => (ofLex z).2) hk))
      · exact absurd h (keyIdx_lt rk enc hg).ne'
    · exact absurd h hg.ne'
  lt_card := fun a => by
    unfold keyIdx
    rw [← Finset.card_univ]
    exact Finset.card_lt_card (Finset.ssubset_iff_of_subset (Finset.subset_univ _) |>.2 ⟨a, mem_univ a, by simp⟩)
  mono := fun _ _ h => keyIdx_lt rk enc (Prod.Lex.toLex_lt_toLex.2 (Or.inl h))

/-- The order of the positions: rank first, encoding second. -/
lemma Numbering.ofKey_idx_lt_iff (a b : Tag) :
    (Numbering.ofKey rk henc).idx a < (Numbering.ofKey rk henc).idx b ↔ rk a < rk b ∨ (rk a = rk b ∧ enc a < enc b) :=
  (keyIdx_lt_iff rk henc a b).trans Prod.Lex.toLex_lt_toLex

end OfKey

/-- Instructions of a finite label type numbered by rank first, ties broken by `Fintype.equivFin`. -/
def Numbering.ofRank {Tag : Type} [Fintype Tag] (rk : Tag → ℕ) : Numbering Tag :=
  Numbering.ofKey rk (enc := fun a => (Fintype.equivFin Tag a : ℕ))
    (Fin.val_injective.comp (Fintype.equivFin Tag).injective)

@[simp] lemma Numbering.ofRank_rk {Tag : Type} [Fintype Tag] (rk : Tag → ℕ) : (Numbering.ofRank rk).rk = rk := rfl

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

variable {Tag : Type} [Fintype Tag] (N : Numbering Tag) {W : ℕ} (sp : Spec Tag W)

/-- The matrix and orientation of the instruction of a use. -/
lemma pMat_idx_some (a : Tag) (w : Fin W) (dir : Bool) (h : sp.use a = some (w, dir)) :
    ((pMat N sp (N.idx a) : Fin _) : ℕ) = w.val ∧ pTr N sp (N.idx a) = dir := by
  unfold pMat pTr
  rw [Numbering.lab_idx]
  simp [h]

/-- The matrix and orientation of the instruction of a placeholder. -/
lemma pMat_idx_none (a : Tag) (h : sp.use a = none) :
    ((pMat N sp (N.idx a) : Fin _) : ℕ) = W + N.idx a ∧ pTr N sp (N.idx a) = false := by
  have hc := N.lt_card a
  unfold pMat pTr
  rw [Numbering.lab_idx]
  constructor
  · simp only [h, freshMat, min_eq_left hc.le]
  · simp only [h]

/-- Same class (matrix and orientation) of two instructions, by tags. -/
lemma cls_idx_eq_iff (a b : Tag) :
    cls (pMat N sp) (pTr N sp) (N.idx b) = cls (pMat N sp) (pTr N sp) (N.idx a)
    ↔ b = a ∨ (sp.use a ≠ none ∧ sp.use b = sp.use a) := by
  rw [cls_eq_iff, Fin.ext_iff]
  rcases hu : sp.use a with _ | ⟨w, dir⟩ <;> rcases hv : sp.use b with _ | ⟨w', dir'⟩
  · obtain ⟨h1, h2⟩ := pMat_idx_none N sp a hu
    obtain ⟨h3, h4⟩ := pMat_idx_none N sp b hv
    rw [h1, h2, h3, h4]
    constructor
    · rintro ⟨h, -⟩
      exact Or.inl (N.inj (by omega))
    · rintro (h | ⟨h, -⟩)
      · subst h; exact ⟨rfl, rfl⟩
      · exact absurd rfl h
  · obtain ⟨h1, h2⟩ := pMat_idx_none N sp a hu
    obtain ⟨h3, h4⟩ := pMat_idx_some N sp b w' dir' hv
    rw [h1, h2, h3, h4]
    have := w'.isLt
    constructor
    · rintro ⟨h, -⟩
      omega
    · rintro (h | ⟨h, -⟩)
      · subst h; rw [hu] at hv; cases hv
      · exact absurd rfl h
  · obtain ⟨h1, h2⟩ := pMat_idx_some N sp a w dir hu
    obtain ⟨h3, h4⟩ := pMat_idx_none N sp b hv
    rw [h1, h2, h3, h4]
    have := w.isLt
    constructor
    · rintro ⟨h, -⟩
      omega
    · rintro (h | ⟨-, h⟩)
      · subst h; rw [hu] at hv; cases hv
      · cases h
  · obtain ⟨h1, h2⟩ := pMat_idx_some N sp a w dir hu
    obtain ⟨h3, h4⟩ := pMat_idx_some N sp b w' dir' hv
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
lemma cls_idx_opp_iff (a b : Tag) :
    cls (pMat N sp) (pTr N sp) (N.idx b) = oppClass (pMat N sp) (pTr N sp) (N.idx a)
    ↔ ∃ w dir, sp.use a = some (w, dir) ∧ sp.use b = some (w, !dir) := by
  rw [cls_eq_opp_iff, Fin.ext_iff]
  rcases hu : sp.use a with _ | ⟨w, dir⟩ <;> rcases hv : sp.use b with _ | ⟨w', dir'⟩
  · obtain ⟨h1, h2⟩ := pMat_idx_none N sp a hu
    obtain ⟨h3, h4⟩ := pMat_idx_none N sp b hv
    rw [h1, h2, h3, h4]
    simp
  · obtain ⟨h1, h2⟩ := pMat_idx_none N sp a hu
    obtain ⟨h3, h4⟩ := pMat_idx_some N sp b w' dir' hv
    rw [h1, h2, h3, h4]
    have := w'.isLt
    simp
    omega
  · obtain ⟨h1, h2⟩ := pMat_idx_some N sp a w dir hu
    obtain ⟨h3, h4⟩ := pMat_idx_none N sp b hv
    rw [h1, h2, h3, h4]
    have := w.isLt
    simp
    intro h
    omega
  · obtain ⟨h1, h2⟩ := pMat_idx_some N sp a w dir hu
    obtain ⟨h3, h4⟩ := pMat_idx_some N sp b w' dir' hv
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

/-- Instructions with different uses are in different classes. -/
lemma cls_ne_of_use {a b : Tag} (h : sp.use a ≠ sp.use b) :
    cls (pMat N sp) (pTr N sp) (N.idx a) ≠ cls (pMat N sp) (pTr N sp) (N.idx b) := by
  intro hc
  rcases (cls_idx_eq_iff N sp b a).1 hc with rfl | ⟨-, h'⟩
  · exact h rfl
  · exact h h'

/-- The tags of the same class as a that come before it. -/
def sameBefore (a : Tag) : Finset Tag :=
  Finset.univ.filter fun b => N.idx b < N.idx a ∧
    cls (pMat N sp) (pTr N sp) (N.idx b) = cls (pMat N sp) (pTr N sp) (N.idx a)

/-- The tags of the opposite class that come before a. -/
def oppBefore (a : Tag) : Finset Tag :=
  Finset.univ.filter fun b => N.idx b < N.idx a ∧
    cls (pMat N sp) (pTr N sp) (N.idx b) = oppClass (pMat N sp) (pTr N sp) (N.idx a)

lemma sameSum_eq (a : Tag) (f : ℕ → ℝ) :
    ∑ t : Fin (N.idx a), (if cls (pMat N sp) (pTr N sp) t = cls (pMat N sp) (pTr N sp) (N.idx a) then f t else 0)
      = ∑ b ∈ sameBefore N sp a, f (N.idx b) := by
  refine (sum_pos_tag N (N.idx a) (N.lt_card a).le
    (fun t => if cls (pMat N sp) (pTr N sp) t = cls (pMat N sp) (pTr N sp) (N.idx a) then f t else 0)).trans ?_
  unfold sameBefore
  rw [Finset.sum_filter]
  refine Finset.sum_congr rfl fun b _ => ?_
  by_cases h1 : N.idx b < N.idx a <;>
    by_cases h2 : cls (pMat N sp) (pTr N sp) (N.idx b) = cls (pMat N sp) (pTr N sp) (N.idx a) <;> simp [h1, h2]

lemma oppSum_eq (a : Tag) (f : ℕ → ℝ) :
    ∑ t : Fin (N.idx a), (if cls (pMat N sp) (pTr N sp) t = oppClass (pMat N sp) (pTr N sp) (N.idx a) then f t else 0)
      = ∑ b ∈ oppBefore N sp a, f (N.idx b) := by
  refine (sum_pos_tag N (N.idx a) (N.lt_card a).le
    (fun t => if cls (pMat N sp) (pTr N sp) t = oppClass (pMat N sp) (pTr N sp) (N.idx a) then f t else 0)).trans ?_
  unfold oppBefore
  rw [Finset.sum_filter]
  refine Finset.sum_congr rfl fun b _ => ?_
  by_cases h1 : N.idx b < N.idx a <;>
    by_cases h2 : cls (pMat N sp) (pTr N sp) (N.idx b) = oppClass (pMat N sp) (pTr N sp) (N.idx a) <;> simp [h1, h2]

lemma usedLater_of (a b : Tag) (hab : N.idx a < N.idx b)
    (h : ∃ w dir dir', sp.use a = some (w, dir) ∧ sp.use b = some (w, dir')) :
    usedLater (pMat N sp) (nIns N) (N.idx a) := by
  obtain ⟨w, dir, dir', ha, hb⟩ := h
  refine ⟨N.idx b, Finset.mem_Ioo.2 ⟨hab, N.lt_card b⟩, ?_⟩
  exact Fin.ext (by rw [(pMat_idx_some N sp b w dir' hb).1, (pMat_idx_some N sp a w dir ha).1])

variable {N sp} in
lemma sameBefore_trans {a b c : Tag} (hab : a ∈ sameBefore N sp b) (hbc : b ∈ sameBefore N sp c) :
    a ∈ sameBefore N sp c := by
  simp only [sameBefore, Finset.mem_filter, Finset.mem_univ, true_and] at hab hbc ⊢
  exact ⟨hab.1.trans hbc.1, hab.2.trans hbc.2⟩

end Generic

end TensorEngine.Programs.AttnNet

end

import TensorEngine.Core.ParamUse

namespace TensorEngine.Core.ParamUse

abbrev Index := Nat → Nat

/-- Every stored coordinate extends to an in-bounds adjoint summand, for any positive shape. -/
theorem coverage {axes box : Axes} (h : covers axes box) (size : Nat → Nat)
    (pos : ∀ l ∈ box, 0 < size l) (i : Index) (hi : ∀ l ∈ axes, i l < size l) :
    ∃ j : Index, (∀ l ∈ box, j l < size l) ∧ (∀ l ∈ axes, j l = i l) ∧ ∀ l ∈ axes, l ∈ box := by
  refine ⟨fun l => if l ∈ axes then i l else 0, ?_, ?_, ?_⟩
  · intro l hl
    dsimp
    split
    · exact hi l ‹_›
    · exact pos l hl
  · intro l hl
    simp [hl]
  · simpa [covers, List.all_eq_true] using h

/-- The selected side is the stored columns, never the rows. A dense result allows
    transposition but must cover both stored sides in the product's label box. -/
theorem orientation {r c g x : Axes} {lookup : Bool} (h : matrix r c g x lookup ≠ .unknown) :
    (matrix r c g x lookup = .columns ↔ lookup = true) ∧
    (split r c g x ∨ (lookup = false ∧ split c r g x)) ∧ covers (r ++ c) (g ++ x) := by
  have axes : split r c g x ∨ (lookup = false ∧ split c r g x) := by
    unfold matrix at h
    split at h
    · exact Or.inl ‹_›
    · split at h
      · right
        simpa using ‹(!lookup && split c r g x) = true›
      · contradiction
  refine ⟨?_, axes, ?_⟩
  · rcases axes with hf | ⟨hf, ht⟩
    · cases lookup <;> simp [matrix, hf]
    · cases hsplit : split r c g x <;> simp [matrix, hf, ht, hsplit]
  · simp [split, List.all_eq_true] at axes
    simp [covers, List.all_eq_true]
    grind

/-- At fixed remaining indices the adjoint term factors through one row function and
    one column function (rank ≤ 1), including zero entries and arbitrary lookup ids. -/
theorem outer {r c g x : Axes} (h : split r c g x) {α : Type} [Mul α]
    (G X : List Nat → α) (rest : Index) :
    ∃ a b : Index → α, ∀ i j : Index,
      let ij := fun l => if l ∈ r then i l else if l ∈ c then j l else rest l
      G (g.map ij) * X (x.map ij) = a i * b j := by
  simp [split, List.all_eq_true] at h
  refine ⟨fun i => G (g.map fun l => if l ∈ r then i l else rest l),
          fun j => X (x.map fun l => if l ∈ c then j l else rest l), ?_⟩
  intro i j
  dsimp
  congr 2
  · apply List.map_congr_left
    intro l hl
    have hc : l ∉ c := fun hc => (h.2 l hc).2 hl
    simp [hc]
  · apply List.map_congr_left
    intro l hl
    have hr : l ∉ r := fun hr => (h.1.2 l hr).2 hl
    simp [hr]

end TensorEngine.Core.ParamUse

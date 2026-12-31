/- `Core/ScalarSums.lean`'s `summedSlots`, as its consumers read it (`Core/Coherence.lean`, `Core/Slices.lean`,
   `Core/Product.lean`): unless it is `[[]]`, which nothing covers, each component is one coordinate's input slots
   (`mem_slotsOf`), and every label a node sums outside a single-entry read has its slots listed, or is a count and
   nothing is listed; a fold or a loop lists nothing. `paramSums` pairs each summed coordinate with the parameter
   (`paramSums_spec`). Structural: about the classification code and the parity table, not the term's value. -/
import TensorEngine.Core.ScalarSums

namespace TensorEngine.Core.Scalar

/-- `slotsOf lab l` holds exactly the (input, logical axis) slots the labelling places `l` at. -/
theorem mem_slotsOf {lab : Labelling} {l k a : Nat} :
    (k, a) ∈ slotsOf lab l ↔ (lab.axes[k]?.bind (·[a]?)) = some l := by
  simp only [slotsOf, List.mem_flatMap, List.mem_filterMap, Option.ite_none_right_eq_some, Option.some.injEq,
    Prod.mk.injEq, beq_iff_eq, Prod.exists, List.mem_zipIdx_iff_getElem?]
  constructor
  · rintro ⟨ax, k', hk, m, a', ha, rfl, rfl, rfl⟩
    simp [hk, ha]
  · intro h
    cases hk : lab.axes[k]? with
    | none => simp [hk] at h
    | some ax => exact ⟨ax, k, hk, l, a, by simpa [hk] using h, rfl, rfl, rfl⟩

private theorem mem_counted {p : Program} {lab : Labelling} {lookup : Nat → Bool} {j : Nat} {n : Node}
    (hn : p.nodes[j]? = some n)
    (h : ((n.op matches .fold | .loop) || !(sumsAt p lab lookup j n).2.isEmpty) = true) :
    counted p lab lookup = true :=
  List.any_eq_true.mpr ⟨(n, j), List.mem_zipIdx_iff_getElem?.mpr hn, h⟩

/-- Unless `summedSlots` is `[[]]`: each component is a coordinate's nonempty input slots; each label node `j` sums
    outside a single-entry read (`picks`) has its slots listed, or is no coordinate and nothing is listed; and a fold
    or loop lists nothing. -/
theorem summedSlots_spec {p : Program} {lab : Labelling} {lookup : Nat → Bool}
    (h : summedSlots p lab lookup ≠ [[]]) :
    (∀ c ∈ summedSlots p lab lookup, c ≠ [] ∧ ∃ l, c = slotsOf lab l) ∧
    (∀ (j : Nat) (n : Node) (l : Nat), p.nodes[j]? = some n → picks p lab lookup j n = false →
      l ∈ summedAt p j n → slotsOf lab l ∈ summedSlots p lab lookup ∨
        (summedSlots p lab lookup = [] ∧ coordinate p lab n l = false)) ∧
    (∀ (j : Nat) (n : Node), p.nodes[j]? = some n → (n.op matches .fold | .loop) = true →
      summedSlots p lab lookup = []) := by
  unfold summedSlots at h ⊢
  dsimp only at h ⊢
  split at h
  · exact absurd rfl h
  rename_i hc
  simp only [hc]
  simp only [Bool.or_eq_true, Bool.and_eq_true, Bool.not_eq_true', List.isEmpty_eq_false_iff, not_or, not_and,
    List.any_eq_true, not_exists, List.isEmpty_iff] at hc
  obtain ⟨hne, hcount⟩ := hc
  have empty : counted p lab lookup = true → (coordinates p lab lookup).map (slotsOf lab) = [] := fun hk =>
    Classical.byContradiction fun e => by simp [hcount e] at hk
  refine ⟨fun c hc' => ⟨fun e => hne c hc' e, ?_⟩, fun j n l hn hp hl => ?_, fun j n hn hf => empty
    (mem_counted hn (by simp [hf]))⟩
  · obtain ⟨l, -, rfl⟩ := List.mem_map.mp hc'
    exact ⟨l, rfl⟩
  · cases hco : coordinate p lab n l
    · refine .inr ⟨empty (mem_counted hn ?_), rfl⟩
      have hm : l ∈ (sumsAt p lab lookup j n).2 := by simp [sumsAt, hp, hl, hco]
      simp only [Bool.or_eq_true, Bool.not_eq_true', List.isEmpty_eq_false_iff]
      exact .inr (List.ne_nil_of_mem hm)
    · refine .inl (List.mem_map.mpr ⟨l, ?_, rfl⟩)
      refine List.mem_eraseDups.mpr (List.mem_flatMap.mpr ⟨(n, j), List.mem_zipIdx_iff_getElem?.mpr hn, ?_⟩)
      simp [sumsAt, hp, hl, hco]

/-- Where `paramSums` holds: the program sums no count, and every node `j` summing a coordinate `l` is odd in the
    parameter (`parities`, slot `arity`) and reads it (every `param` node) along `l`, so the summand at one coordinate
    of `l` reads only that coordinate's parameter entries and changes sign with them. -/
theorem paramSums_spec {p : Program} {lab : Labelling} {lookup : Nat → Bool} (h : paramSums p lab lookup = true) :
    counted p lab lookup = false ∧ ∀ (j : Nat) (n : Node) (l : Nat), p.nodes[j]? = some n →
      l ∈ (sumsAt p lab lookup j n).1 → (parities p.arity p.arity p.nodes)[j]? = some .odd ∧
        ∀ (i : Nat) (m : Node), p.nodes[i]? = some m → (m.op matches .param ..) = true →
          (p.labels[i]?.getD []).contains l = true := by
  simp only [paramSums, Bool.and_eq_true, Bool.not_eq_true', List.all_eq_true] at h
  obtain ⟨hc, hall⟩ := h
  refine ⟨hc, fun j n l hn hl => ?_⟩
  have hj := hall (n, j) (List.mem_zipIdx_iff_getElem?.mpr hn)
  simp only [List.all_eq_true] at hj
  have hl' := hj l hl
  simp only [Bool.and_eq_true, beq_iff_eq, paramAlong, List.all_eq_true] at hl'
  obtain ⟨halong, hodd⟩ := hl'
  refine ⟨hodd, fun i m hm hp => ?_⟩
  have hi := halong (m, i) (List.mem_zipIdx_iff_getElem?.mpr hm)
  simpa [hp] using hi

end TensorEngine.Core.Scalar

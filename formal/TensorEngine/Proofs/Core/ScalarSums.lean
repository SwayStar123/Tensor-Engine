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

/-- Where `keptTo p j ls` holds: every node node `j` reads (`cone`) that reads the parameter (`paramFed`) keeps
    coordinates, and one before `j` carries every coordinate in `ls`. -/
theorem keptTo_spec {p : Program} {j k : Nat} {ls : List Nat} (h : keptTo p j ls = true) (hk : k < p.nodes.length)
    (hc : (cone p j)[k]?.getD false = true) (hf : (paramFed p)[k]?.getD false = true) :
    (p.nodes[k]?.any fun n => keepsCoordinates n.op) = true ∧
      (k ≠ j → ∀ l ∈ ls, (p.labels[k]?.getD []).contains l = true) := by
  simp only [keptTo] at h
  have hk' := List.all_eq_true.mp h k (List.mem_range.mpr hk)
  simp only [hc, hf, Bool.and_self, Bool.not_true, Bool.false_or, Bool.and_eq_true] at hk'
  refine ⟨hk'.1, fun hkj l hl => ?_⟩
  have hne : (k == j) = false := by simpa using hkj
  have hall := hk'.2
  simp only [hne, Bool.false_or, List.all_eq_true] at hall
  exact hall l hl

/-- Where `paramSums` holds: the program sums no count, and every node `j` summing a coordinate is odd in the
    parameter (`parities`, slot `arity`), reads it only through operations keeping coordinates (`keptTo_spec`), and
    reads it (every `param` node) along each coordinate it sums: the summand at one coordinate reads only that
    coordinate's parameter entries and changes sign with them. -/
theorem paramSums_spec {p : Program} {lab : Labelling} {lookup : Nat → Bool} (h : paramSums p lab lookup = true) :
    counted p lab lookup = false ∧ ∀ (j : Nat) (n : Node), p.nodes[j]? = some n → (sumsAt p lab lookup j n).1 ≠ [] →
      (parities p.arity p.arity p.nodes)[j]? = some .odd ∧ keptTo p j (sumsAt p lab lookup j n).1 = true ∧
        ∀ l ∈ (sumsAt p lab lookup j n).1, ∀ (i : Nat) (m : Node), p.nodes[i]? = some m → isParam m.op = true →
          (p.labels[i]?.getD []).contains l = true := by
  simp only [paramSums, Bool.and_eq_true, Bool.not_eq_true', List.all_eq_true] at h
  obtain ⟨hc, hall⟩ := h
  refine ⟨hc, fun j n hn hne => ?_⟩
  have hj := hall (n, j) (List.mem_zipIdx_iff_getElem?.mpr hn)
  simp only [Bool.or_eq_true, List.isEmpty_iff, Bool.and_eq_true, beq_iff_eq, List.all_eq_true] at hj
  rcases hj with he | ⟨⟨hkept, hodd⟩, halong⟩
  · exact absurd he hne
  refine ⟨hodd, hkept, fun l hl i m hm hp => ?_⟩
  have hl' := halong l hl
  simp only [paramAlong, List.all_eq_true] at hl'
  have hi := hl' (m, i) (List.mem_zipIdx_iff_getElem?.mpr hm)
  simp only [hp, Bool.not_true, Bool.false_or] at hi
  exact hi

-- Plants: x over label 0, a parameter over labels 1 and 0, a contraction summing label 0 (`paramSums` holds); an even
-- program (w * w), a parameter missing a second summed label, and a parameter moved by a patch or a concatenation
-- before the sum (`keptTo`) are not paired.
private def plantLab : Labelling := ⟨[0, 1], [], [[0, 1]]⟩
private def plantProgram (nodes : List Node) (labels : Array (List Nat)) : Program := ⟨nodes, 1, labels⟩
#guard paramSums (plantProgram [⟨.input 0 {}, []⟩, ⟨.param 1 false, []⟩, ⟨.ein, [0, 1]⟩] #[[0], [1, 0], [1]])
  plantLab (fun _ => false)
#guard !paramSums (plantProgram [⟨.input 0 {}, []⟩, ⟨.param 1 false, []⟩, ⟨.ein, [0, 1, 1]⟩] #[[0], [1, 0], [1]])
  plantLab (fun _ => false)
#guard !paramSums (plantProgram [⟨.input 0 {}, []⟩, ⟨.param 1 false, []⟩, ⟨.ein, [0, 1]⟩] #[[0, 1], [0], []])
  plantLab (fun _ => false)
-- a parameter summed away before the contraction sums the same label: x[l] * (sum_l w[l]) shares one factor
#guard !paramSums (plantProgram [⟨.input 0 {}, []⟩, ⟨.param 1 false, []⟩, ⟨.red "sum" [0] false false 1 false, [1]⟩,
  ⟨.ein, [0, 2]⟩] #[[0], [0], [], []]) plantLab (fun _ => false)
#guard [Op.patch, Op.cat].all fun move => !paramSums
  (plantProgram [⟨.input 0 {}, []⟩, ⟨.param 1 false, []⟩, ⟨move, [1]⟩, ⟨.ein, [0, 2]⟩] #[[0], [1, 0], [1, 0], [1]])
  plantLab (fun _ => false)

end TensorEngine.Core.Scalar

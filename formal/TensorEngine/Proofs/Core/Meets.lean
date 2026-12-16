/- `Core/Meets.lean`'s answers are complete for the term's value flow (`Flows`): an input flowing into two operands of
   a coordinatewise function or an `ein` is a declared pair unless that `ein` contracts a feature label both vary along
   (`carries`); every declared pair's meeting is a sum or reads one node where `onlySums` says so; an average's terms
   hold every input flowing into a site of its sum. This is structural incidence, not the independence it declares. -/
import TensorEngine.Core.Meets

namespace TensorEngine.Core.Term.Meets

variable {t : Term}

theorem node_of_size {n : Nat} (h : ¬ n < t.nodes.size) : node t n = .opaque [] [] := by
  simp [node, Array.getD, h]

theorem lt_of_input {n i : Nat} {ls : List Nat} (h : node t n = .input i ls) : n < t.nodes.size := by
  if hn : n < t.nodes.size then exact hn else rw [node_of_size hn] at h; cases h

theorem mem_inputs {n i : Nat} {ls : List Nat} (h : node t n = .input i ls) : i ∈ inputs t := by
  have hn := lt_of_input h
  simp only [node, Array.getD, hn, dite_true] at h
  refine List.mem_filterMap.mpr ⟨_, Array.getElem_mem_toList hn, ?_⟩
  simp [Array.getInternal_eq_getElem] at h
  simp [h]

theorem feeds_of_size {n : Nat} (h : ¬ n < t.nodes.size) : feeds t n = [] := by
  simp [feeds, node_of_size h, Node.operands]

theorem closed_reach : closed t (reach t) = true := by
  unfold reach
  dsimp only
  split
  · assumption
  · simp only [closed, List.all_eq_true, List.mem_range, Bool.and_eq_true, List.contains_iff_mem]
    intro n hn
    have get : ∀ m, (Array.replicate t.nodes.size (inputs t)).getD m [] =
        if m < t.nodes.size then inputs t else [] := by
      intro m; simp [Array.getD]
    refine ⟨fun i hi => ?_, fun a _ i hi => ?_⟩
    · simp only [get, hn, ite_true]
      unfold own at hi
      split at hi
      · rename_i j ls hj
        simp only [List.mem_singleton] at hi
        exact hi ▸ mem_inputs hj
      · cases hi
    · simp only [get, hn, ite_true] at hi ⊢
      split at hi
      · exact hi
      · cases hi

/-- Every input flowing into a node is in its reach. -/
theorem reach_complete {i n : Nat} (h : Flows t i n) : i ∈ reachOf t (reach t) n := by
  have hc := closed_reach (t := t)
  simp only [closed, List.all_eq_true, List.mem_range, Bool.and_eq_true, List.contains_iff_mem] at hc
  induction h with
  | @leaf m ls hn =>
    have hlt := lt_of_input hn
    simp only [reachOf, hlt, ite_true]
    exact (hc m hlt).1 i (by simp [own, hn])
  | @feed m a ha _ ih =>
    have hlt : m < t.nodes.size := by
      if hm : m < t.nodes.size then exact hm else rw [feeds_of_size hm] at ha; cases ha
    simp only [reachOf, hlt, ite_true]
    unfold reachOf at ih
    split at ih
    · exact (hc m hlt).2 a ha i ih
    · cases ih

/-- Two inputs flowing into distinct operands of a coordinatewise function, or of an `ein` that does not contract a
    feature label both vary along, are a declared pair. -/
theorem pairs_sound {n x y a b i j : Nat} {ls args : List Nat}
    (hn : (∃ fn, node t n = .co ls fn args) ∨ (node t n = .ein ls args ∧ contraction t ls args a b i j = false))
    (hx : args[x]? = some a) (hy : args[y]? = some b) (hxy : x < y)
    (fa : Flows t i a) (fb : Flows t j b) (hij : i ≠ j) :
    (min i j, max i j) ∈ (analyse t).1 := by
  have hlt : n < t.nodes.size := by
    if hm : n < t.nodes.size then exact hm else
      rw [node_of_size hm] at hn; rcases hn with ⟨_, h⟩ | ⟨h, _⟩ <;> cases h
  have ia := reach_complete fa
  have jb := reach_complete fb
  have pa : (a, x) ∈ args.zipIdx := List.mem_zipIdx_iff_getElem?.mpr hx
  have pb : (b, y) ∈ args.zipIdx := List.mem_zipIdx_iff_getElem?.mpr hy
  simp only [analyse, pairs, List.mem_eraseDups, List.mem_filterMap]
  have hij' : (i == j) = false := by simp [hij]
  rcases hn with ⟨fn, hco⟩ | ⟨hein, hc⟩
  · refine ⟨⟨min i j, max i j, if fn == "add" || fn == "sub" then .sum else .product,
      dom t t.nodes.size a == dom t t.nodes.size b⟩, ?_, ?_⟩
    · simp only [meetings, List.mem_flatMap, List.mem_range]
      refine ⟨n, hlt, ?_⟩
      simp only [meetingsAt, hco]
      refine List.mem_flatMap.mpr ⟨(a, x), pa, List.mem_flatMap.mpr ⟨(b, y), pb, ?_⟩⟩
      simp only [hxy, ite_true]
      refine List.mem_flatMap.mpr ⟨i, ia, List.mem_filterMap.mpr ⟨j, jb, ?_⟩⟩
      simp [hij', Bool.false_and]
    · split <;> simp
  · refine ⟨⟨min i j, max i j, .product, dom t t.nodes.size a == dom t t.nodes.size b⟩, ?_, by simp⟩
    simp only [meetings, List.mem_flatMap, List.mem_range]
    refine ⟨n, hlt, ?_⟩
    simp only [meetingsAt, hein]
    refine List.mem_flatMap.mpr ⟨(a, x), pa, List.mem_flatMap.mpr ⟨(b, y), pb, ?_⟩⟩
    simp only [hxy, ite_true]
    refine List.mem_flatMap.mpr ⟨i, ia, List.mem_filterMap.mpr ⟨j, jb, ?_⟩⟩
    simp [hij', hc]

/-- Where `analyse` answers only sums, every meeting of a declared pair is a sum or reads one node. -/
theorem onlySums_sound (h : (analyse t).2.1 = true) :
    ∀ m ∈ meetings t (reach t), (m.i, m.j) ∈ (analyse t).1 → m.how = .sum ∨ m.through = true := by
  intro m hm hp
  simp only [analyse, onlySums, Bool.and_eq_true, List.all_eq_true] at h
  have := h.2 m hm
  simp only [analyse] at hp
  simp only [Bool.or_eq_true, Bool.not_eq_true'] at this
  rcases this with (h1 | h2) | h3
  · simp_all
  · exact .inl (beq_iff_eq.mp h2)
  · right; exact h3

/-- An average's terms hold every input flowing into an operand of its `ein` that varies there along its label, or
    flowing into a summand of its recurrence's next state. -/
theorem average_terms {avg : Average} (h : (analyse t).2.2 = some avg) :
    (∃ ls a b, node t avg.node = .ein ls [a, b] ∧
      ∀ x ∈ [a, b], ∀ i, Flows t i x → carries t i avg.label t.nodes.size x = true → i ∈ avg.terms) ∨
    (∃ ls args s at_ nx out, node t avg.node = .recur ls args s at_ nx out ∧
      ∀ x ∈ summands t t.nodes.size nx, ∀ i, Flows t i x → i ∈ avg.terms) := by
  simp only [analyse, average] at h
  generalize root t (reach t) t.nodes.size t.root = n at h
  split at h
  · rename_i ls args s at_ nx out hn
    split at h
    · rename_i p _
      split at h
      · cases h
        refine .inr ⟨ls, args, s, at_, nx, out, hn, fun x hx i fi => ?_⟩
        exact List.mem_eraseDups.mpr (List.mem_flatMap.mpr ⟨x, hx, reach_complete fi⟩)
      · cases h
    · cases h
  · rename_i ls a b hn
    obtain ⟨l, _, hl⟩ := List.exists_of_findSome?_eq_some h
    split at hl
    · cases hl
      refine .inl ⟨ls, a, b, hn, fun x hx i fi hc => ?_⟩
      refine List.mem_eraseDups.mpr (List.mem_flatMap.mpr ⟨x, hx, List.mem_filter.mpr ⟨reach_complete fi, hc⟩⟩)
    · cases hl
  · cases h

end TensorEngine.Core.Term.Meets

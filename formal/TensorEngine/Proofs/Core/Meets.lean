/- `Core/Meets.lean`'s answers are complete for the term's value flow (`Flows`): two inputs flowing into distinct
   operands of a coordinatewise function, an `ein` or an opaque node are a declared pair; where `onlySums` holds every
   meeting is a sum; a root sum's terms hold every input flowing into a site of it. Structural incidence only. -/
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

theorem closed_inflow : closed t (inflow t) = true := by
  unfold inflow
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

/-- Every input flowing into a node is in its inflow. -/
theorem inflow_complete {i n : Nat} (h : Flows t i n) : i ∈ inflowAt t (inflow t) n := by
  have hc := closed_inflow (t := t)
  simp only [closed, List.all_eq_true, List.mem_range, Bool.and_eq_true, List.contains_iff_mem] at hc
  induction h with
  | @leaf m ls hn =>
    have hlt := lt_of_input hn
    simp only [inflowAt, hlt, ite_true]
    exact (hc m hlt).1 i (by simp [own, hn])
  | @feed m a ha _ ih =>
    have hlt : m < t.nodes.size := by
      if hm : m < t.nodes.size then exact hm else rw [feeds_of_size hm] at ha; cases ha
    simp only [inflowAt, hlt, ite_true]
    unfold inflowAt at ih
    split at ih
    · exact (hc m hlt).2 a ha i ih
    · cases ih

/-- Two inputs flowing into distinct operands of a coordinatewise function, an `ein` or an opaque node are a
    declared pair. -/
theorem pairs_sound {n x y a b i j : Nat} {ls args : List Nat}
    (hn : (∃ fn, node t n = .co ls fn args) ∨ node t n = .ein ls args ∨ node t n = .opaque ls args)
    (hx : args[x]? = some a) (hy : args[y]? = some b) (hxy : x < y)
    (fa : Flows t i a) (fb : Flows t j b) (hij : i ≠ j) :
    (min i j, max i j) ∈ (analyse t).1 := by
  have hlt : n < t.nodes.size := by
    if hm : n < t.nodes.size then exact hm else
      rw [node_of_size hm] at hn
      rcases hn with ⟨_, h⟩ | h | h <;> cases h
      simp at hx
  have ia := inflow_complete fa
  have jb := inflow_complete fb
  have pa : (a, x) ∈ args.zipIdx := List.mem_zipIdx_iff_getElem?.mpr hx
  have pb : (b, y) ∈ args.zipIdx := List.mem_zipIdx_iff_getElem?.mpr hy
  have hij' : (i == j) = false := by simp [hij]
  simp only [analyse, pairs, List.mem_eraseDups, List.mem_map]
  have inMeetings : ∀ m ∈ meetingsAt t (inflow t) n, m ∈ meetings t (inflow t) := fun m hm =>
    List.mem_flatMap.mpr ⟨n, List.mem_range.mpr hlt, hm⟩
  rcases hn with ⟨fn, h⟩ | h | h
  · refine ⟨⟨min i j, max i j, if fn == "add" || fn == "sub" then .sum else .product⟩, inMeetings _ ?_, rfl⟩
    simp only [meetingsAt, h]
    refine List.mem_flatMap.mpr ⟨(a, x), pa, List.mem_flatMap.mpr ⟨(b, y), pb, ?_⟩⟩
    simp only [hxy, ite_true]
    exact List.mem_flatMap.mpr ⟨i, ia, List.mem_filterMap.mpr ⟨j, jb, by simp [hij']⟩⟩
  all_goals
    refine ⟨⟨min i j, max i j, .product⟩, inMeetings _ ?_, rfl⟩
    simp only [meetingsAt, h]
    refine List.mem_flatMap.mpr ⟨(a, x), pa, List.mem_flatMap.mpr ⟨(b, y), pb, ?_⟩⟩
    simp only [hxy, ite_true]
    exact List.mem_flatMap.mpr ⟨i, ia, List.mem_filterMap.mpr ⟨j, jb, by simp [hij']⟩⟩

/-- Where `analyse` answers only sums, every meeting is a sum. -/
theorem onlySums_sound (h : (analyse t).2.1 = true) : ∀ m ∈ meetings t (inflow t), m.how = .sum := by
  intro m hm
  simp only [analyse, onlySums, Bool.and_eq_true, List.all_eq_true] at h
  exact beq_iff_eq.mp (h.2 m hm)

/-- A root sum's terms hold every input flowing into an operand of its `ein`, or into a summand of its recurrence's
    next state. -/
theorem total_terms {s : Total} (h : (analyse t).2.2 = some s) :
    (∃ ls a b, node t s.node = .ein ls [a, b] ∧ ∀ x ∈ [a, b], ∀ i, Flows t i x → i ∈ s.terms) ∨
    (∃ ls args st at_ nx out, node t s.node = .recur ls args st at_ nx out ∧
      ∀ x ∈ summands t t.nodes.size nx, ∀ i, Flows t i x → i ∈ s.terms) := by
  simp only [analyse, total] at h
  generalize root t (inflow t) t.nodes.size t.root = n at h
  split at h
  · rename_i ls args st at_ nx out hn
    split at h
    · split at h
      · cases h
        exact .inr ⟨ls, args, st, at_, nx, out, hn, fun x hx i fi =>
          List.mem_eraseDups.mpr (List.mem_flatMap.mpr ⟨x, hx, inflow_complete fi⟩)⟩
      · cases h
    · cases h
  · rename_i ls a b hn
    split at h
    · cases h
    · obtain ⟨l, _, hl⟩ := Option.map_eq_some_iff.mp h
      cases hl
      exact .inl ⟨ls, a, b, hn, fun x hx i fi =>
        List.mem_eraseDups.mpr (List.mem_flatMap.mpr ⟨x, hx, inflow_complete fi⟩)⟩
  · cases h

end TensorEngine.Core.Term.Meets

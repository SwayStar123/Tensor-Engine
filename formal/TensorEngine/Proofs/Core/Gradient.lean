/- Each selected update witness records the premises of a path from a loss or a direct gradient to one parameter use.
   The edge and use readings are the node's (`Core/Attained.lean`'s `gradNode`). -/
import TensorEngine.Core.Gradient

namespace TensorEngine.Core.Gradient

open TensorEngine.Rules

variable {α : Type}

/-- An attained gradient and the premises of the selected path: from a loss input or a direct gradient (`grad`). -/
inductive Reaches (ns : List (Node α)) : String → List α → Prop
  | loss {n : Node α} : n ∈ ns → n.loss = true → Reaches ns n.out []
  | route {n : Node α} {ps : List α} : n ∈ ns → n.grad = some ps → Reaches ns n.out ps
  | edge {n : Node α} {t : String} {via ps : List α} :
    n ∈ ns → Reaches ns n.out via → (t, some ps) ∈ n.ins.zip n.pass → Reaches ns t (via ++ ps)

/-- What a norm's backward rows rely on for a growing group (`normRoom`): its group of entries has an axis it grows
    on and none it shrinks on. -/
theorem grows_iff {e : Exp} : grows e = true ↔ (∃ p ∈ e, 0 < p.2) ∧ ∀ p ∈ e, 0 ≤ p.2 := by
  simp [grows]

private theorem lookup_mem {ts : List (String × List α)} {t : String} {ps : List α}
    (h : ts.lookup t = some ps) : (t, ps) ∈ ts := by
  obtain ⟨_, _, rfl, _⟩ := List.lookup_eq_some_iff.mp h
  simp

theorem attained_sound {ns : List (Node α)} {t : String} {ps : List α}
    (h : (t, ps) ∈ attained ns) : Reaches ns t ps := by
  suffices ∀ a ∈ attained ns, Reaches ns a.1 a.2 from this _ h
  unfold attained
  refine List.foldlRecOn (motive := fun ts : List (String × List α) => ∀ a ∈ ts, Reaches ns a.1 a.2)
    _ _ ?_ ?_
  · intro a ha
    obtain ⟨n, hn, he⟩ := List.mem_filterMap.mp ha
    split at he
    · cases he
      exact .loss hn (by assumption)
    · obtain ⟨ps, hg, rfl⟩ := Option.map_eq_some_iff.mp he
      exact .route hn hg
  · intro ts ih n hn a ha
    split at ha
    · rename_i via hv
      rcases List.mem_append.mp ha with hm | hm
      · exact ih _ hm
      obtain ⟨⟨u, edge⟩, hu, he⟩ := List.mem_filterMap.mp hm
      obtain ⟨qs, rfl, rfl⟩ := Option.map_eq_some_iff.mp he
      exact .edge (List.mem_reverse.mp hn) (ih _ (lookup_mem hv)) hu
    · exact ih _ ha

/-- The reported list includes both the path to the output and the parameter-use witness. -/
theorem updateAttained_sound {ns : List (Node α)} {p : String} {ps : List α}
    (h : updateAttained ns p = some ps) :
    ∃ n ∈ ns, n.param = some p ∧ ∃ via use, Reaches ns n.out via ∧ n.attains = some use ∧ ps = via ++ use := by
  obtain ⟨n, hn, he⟩ := List.exists_of_findSome?_eq_some h
  simp only [bind, Option.bind_eq_some_iff, guard, Option.pure_def] at he
  obtain ⟨_, hp, use, hu, via, hv, he⟩ := he
  split at hp
  · exact ⟨n, hn, by simpa using (by assumption : (n.param == some p) = true), via, use,
      attained_sound (lookup_mem hv), hu, (Option.some.inj he).symm⟩
  · cases hp

end TensorEngine.Core.Gradient

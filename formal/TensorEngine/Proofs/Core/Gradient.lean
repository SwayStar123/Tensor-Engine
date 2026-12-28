/- Each selected update witness records the premises of a path from a loss or a direct gradient to one parameter use,
   with the noncancellation premise of every sum of several terms it passes (a tensor's consumers, the parameter's
   uses). The edge and use readings are the node's (`Core/Attained.lean`'s `gradNode`). -/
import TensorEngine.Core.Gradient

namespace TensorEngine.Core.Gradient

open TensorEngine.Rules

variable {α : Type}

/-- An attained gradient and the premises of the selected path: from a loss input or a direct gradient (`grad`), each
    step into a gradient summing several terms (`terms`) carrying `sum`'s premise that they do not cancel (`summed`). -/
inductive Reaches (sum : String → Option (List α)) (ns : List (Node α)) : String → List α → Prop
  | loss {n : Node α} {qs : List α} : n ∈ ns → n.loss = true → summed (terms ns n.out) (sum n.out) = some qs →
    Reaches sum ns n.out qs
  | route {n : Node α} {ps : List α} : n ∈ ns → n.grad = some ps → Reaches sum ns n.out ps
  | edge {n : Node α} {t : String} {via ps qs : List α} :
    n ∈ ns → Reaches sum ns n.out via → (t, some ps) ∈ n.ins.zip n.pass → summed (terms ns t) (sum t) = some qs →
    Reaches sum ns t (via ++ ps ++ qs)

/-- A sum's premises: none for at most one term, else exactly the stated noncancellation premise's. -/
theorem summed_eq_some {count : Nat} {sum : Option (List α)} {qs : List α} (h : summed count sum = some qs) :
    count ≤ 1 ∧ qs = [] ∨ 1 < count ∧ sum = some qs := by
  unfold summed at h
  split at h
  · exact .inl ⟨by assumption, (Option.some.inj h).symm⟩
  · exact .inr ⟨by omega, h⟩

/-- What a norm's backward rows rely on (`structuralHolds`): its group of entries has an axis it grows on and none it
    shrinks on. -/
theorem grows_iff {e : Exp} : grows e = true ↔ (∃ p ∈ e, 0 < p.2) ∧ ∀ p ∈ e, 0 ≤ p.2 := by
  simp [grows]

private theorem lookup_mem {ts : List (String × List α)} {t : String} {ps : List α}
    (h : ts.lookup t = some ps) : (t, ps) ∈ ts := by
  obtain ⟨_, _, rfl, _⟩ := List.lookup_eq_some_iff.mp h
  simp

theorem attained_sound {sum : String → Option (List α)} {ns : List (Node α)} {t : String} {ps : List α}
    (h : (t, ps) ∈ attained sum ns) : Reaches sum ns t ps := by
  suffices ∀ a ∈ attained sum ns, Reaches sum ns a.1 a.2 from this _ h
  unfold attained
  refine List.foldlRecOn (motive := fun ts : List (String × List α) => ∀ a ∈ ts, Reaches sum ns a.1 a.2)
    _ _ ?_ ?_
  · intro a ha
    obtain ⟨n, hn, he⟩ := List.mem_filterMap.mp ha
    rcases hl : (if n.loss then summed (terms ns n.out) (sum n.out) else none) with _ | qs
    · rw [hl] at he
      obtain ⟨ps, hg, rfl⟩ := Option.map_eq_some_iff.mp (by simpa using he)
      exact .route hn hg
    · rw [hl] at he
      cases Option.some.inj he
      split at hl
      · exact .loss hn (by assumption) hl
      · cases hl
  · intro ts ih n hn a ha
    split at ha
    · rename_i via hv
      rcases List.mem_append.mp ha with hm | hm
      · exact ih _ hm
      obtain ⟨⟨u, edge⟩, hu, he⟩ := List.mem_filterMap.mp hm
      simp only [bind, Option.bind_eq_some_iff, pure, Option.some.injEq] at he
      obtain ⟨ps, rfl, qs, hq, rfl⟩ := he
      exact .edge (List.mem_reverse.mp hn) (ih _ (lookup_mem hv)) hu hq
    · exact ih _ ha

/-- The reported list includes the path to the output, the parameter-use witness and, for a parameter with several
    uses (`uses`), `useSum`'s premise that their terms do not cancel. -/
theorem updateAttained_sound {sum useSum : String → Option (List α)} {ns : List (Node α)} {p : String}
    {ps : List α} (h : updateAttained sum useSum ns p = some ps) :
    ∃ n ∈ ns, n.param = some p ∧ ∃ via use shared, Reaches sum ns n.out via ∧ n.attains = some use ∧
      summed (uses ns p) (useSum p) = some shared ∧ ps = via ++ use ++ shared := by
  obtain ⟨n, hn, he⟩ := List.exists_of_findSome?_eq_some h
  simp only [bind, Option.bind_eq_some_iff, guard, Option.pure_def] at he
  obtain ⟨_, hp, use, hu, via, hv, shared, hs, he⟩ := he
  split at hp
  · exact ⟨n, hn, by simpa using (by assumption : (n.param == some p) = true), via, use, shared,
      attained_sound (lookup_mem hv), hu, hs, (Option.some.inj he).symm⟩
  · cases hp

end TensorEngine.Core.Gradient

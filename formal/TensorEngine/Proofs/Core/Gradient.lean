/- Each selected update witness records the premises of a path from a loss or a direct gradient to one parameter use,
   with the noncancellation premise of every sum of several terms it steps into (a tensor's consumers by op slot, the
   parameter's uses); a direct-gradient seed carries none (`gradNode_route_sound` reads its summed gradient), and a sum
   inside one slot rests on its rule's premises. The edge and use readings are the node's (`gradNode`). -/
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
    n ∈ ns → Reaches sum ns n.out via → (t, some ps) ∈ n.ins.zip n.pass →
    summed (terms ns t) (sum t) = some qs →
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

/-- A filter holding two entries at distinct indices has at least two elements. -/
theorem two_le_length_filter {β : Type} {P : β → Bool} :
    ∀ {l : List β} {i j : Nat} (hi : i < l.length) (hj : j < l.length), i < j → P l[i] → P l[j] →
      2 ≤ (l.filter P).length
  | [], _, _, hi, _, _, _, _ => absurd hi (by simp)
  | a :: t, 0, j + 1, _, hj, _, hPi, hPj => by
    have hm : t[j]'(by simpa using hj) ∈ t.filter P := List.mem_filter.mpr ⟨List.getElem_mem _, hPj⟩
    have := List.length_pos_of_mem hm
    simp only [List.getElem_cons_zero] at hPi
    simp [hPi]
    omega
  | a :: t, i + 1, j + 1, hi, hj, hij, hPi, hPj => by
    have := two_le_length_filter (l := t) (by simpa using hi) (by simpa using hj) (by omega) hPi hPj
    simp only [List.filter_cons]
    split <;> simp <;> omega

/-- `uses` counts every use: two distinct nodes passing `p` a gradient from reached outputs make it more than one. -/
theorem one_lt_uses {ns : List (Node α)} {p : String} {i j : Nat} (hi : i < ns.length) (hj : j < ns.length)
    (hij : i < j)
    (hpi : ns[i].param = some p ∧ ns[i].live = true ∧ ns[i].out ∈ reached ns)
    (hpj : ns[j].param = some p ∧ ns[j].live = true ∧ ns[j].out ∈ reached ns) :
    1 < uses ns p := by
  unfold uses
  exact two_le_length_filter hi hj hij (by simp [hpi.1, hpi.2.1, hpi.2.2]) (by simp [hpj.1, hpj.2.1, hpj.2.2])

private theorem le_sum {β : Type} {f : β → Nat} {x : β} : ∀ {l : List β}, x ∈ l → f x ≤ (l.map f).sum
  | _ :: _, .head _ => by simp
  | _ :: _, .tail _ h => by
    have := le_sum (f := f) h
    simp only [List.map_cons, List.sum_cons]
    omega

/-- A sum over a list with two positive entries at distinct indices is at least two. -/
theorem two_le_sum_map {β : Type} {f : β → Nat} :
    ∀ {l : List β} {i j : Nat} (hi : i < l.length) (hj : j < l.length), i < j → 1 ≤ f l[i] → 1 ≤ f l[j] →
      2 ≤ (l.map f).sum
  | [], _, _, hi, _, _, _, _ => absurd hi (by simp)
  | a :: t, 0, j + 1, _, hj, _, hfi, hfj => by
    have : f (t[j]'(by simpa using hj)) ≤ (t.map f).sum := le_sum (List.getElem_mem _)
    simp only [List.getElem_cons_zero, List.getElem_cons_succ] at hfi hfj
    simp only [List.map_cons, List.sum_cons]
    omega
  | a :: t, i + 1, j + 1, hi, hj, hij, hfi, hfj => by
    have := two_le_sum_map (l := t) (by simpa using hi) (by simpa using hj) (by omega) hfi hfj
    simp only [List.map_cons, List.sum_cons]
    omega

/-- A node with a reached output sending `t` a gradient in some slot. -/
def Sends (ns : List (Node α)) (n : Node α) (t : String) : Prop :=
  n.out ∈ reached ns ∧ (t, true) ∈ n.ins.zip n.sends

/-- `terms` counts every consumer: two distinct nodes sending `t` a gradient from reached outputs make it more than
    one. -/
theorem one_lt_terms {ns : List (Node α)} {t : String} {i j : Nat} (hi : i < ns.length) (hj : j < ns.length)
    (hij : i < j) (hsi : Sends ns ns[i] t) (hsj : Sends ns ns[j] t) : 1 < terms ns t := by
  have one : ∀ n : Node α, Sends ns n t →
      1 ≤ (if n.loss && n.out == t then 1 else 0) +
        if (reached ns).contains n.out then ((n.ins.zip n.sends).filter fun (u, s) => s && u == t).length else 0 := by
    intro n ⟨hr, hm⟩
    have : 0 < ((n.ins.zip n.sends).filter fun (u, s) => s && u == t).length :=
      List.length_pos_of_mem (List.mem_filter.mpr ⟨hm, by simp⟩)
    have hc : (reached ns).contains n.out = true := List.contains_iff_mem.mpr hr
    simp only [hc, ite_true]
    exact Nat.le_trans this (Nat.le_add_left _ _)
  unfold terms
  exact two_le_sum_map hi hj hij (one _ hsi) (one _ hsj)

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

/-- An update attained for a parameter with several uses reports their stated noncancellation premise. -/
theorem updateAttained_shared {sum useSum : String → Option (List α)} {ns : List (Node α)} {p : String}
    {ps : List α} (h : updateAttained sum useSum ns p = some ps) (hu : 1 < uses ns p) :
    ∃ qs, useSum p = some qs ∧ ∀ q ∈ qs, q ∈ ps := by
  obtain ⟨_, _, _, via, use, shared, _, _, hs, rfl⟩ := updateAttained_sound h
  rcases summed_eq_some hs with ⟨h1, _⟩ | ⟨_, hq⟩
  · omega
  · exact ⟨shared, hq, fun q hq => by simp [hq]⟩

end TensorEngine.Core.Gradient

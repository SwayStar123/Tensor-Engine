/- A carried input's coordinates reach every output feature label. This checks structural label flow, not that the
   output's values vary with the input's. -/
import TensorEngine.Core.Carried

namespace TensorEngine.Core.Term.Carried

variable {t : Term} {i : Nat}

/-- Any relation holding on input `i`'s feature labels and closed under the term's label-keeping edges holds on every
    output feature label of a carried input, and the output has one. -/
theorem carried_sound (C : Nat → Nat → Prop)
    (diag : ∀ n l, hit t i n l = true → C n l)
    (step : ∀ n l a m, (a, m) ∈ next t n l → C a m → C n l)
    {y : Dims} (h : carried t y i = true) : y ≠ [] ∧ ∀ d ∈ y, C t.root d.2 := by
  suffices aux : ∀ fuel todo seen (goal : Prop), (∀ s ∈ todo, C s.1 s.2 → goal) →
      search t i fuel todo seen = true → goal by
    simp only [carried, Bool.and_eq_true, Bool.not_eq_true', List.isEmpty_eq_false_iff, List.all_eq_true] at h
    exact ⟨h.1, fun d hd => aux _ _ _ _ (by simp) (h.2 d hd)⟩
  intro fuel
  induction fuel with
  | zero => simp [search]
  | succ fuel ih =>
    intro todo seen goal inv ok
    match todo with
    | [] => simp [search] at ok
    | (n, l) :: rest =>
      have back : C n l → goal := inv (n, l) (by simp)
      have tail : ∀ s ∈ rest, C s.1 s.2 → goal := fun s hs => inv s (List.mem_cons_of_mem _ hs)
      simp only [search] at ok
      split at ok
      · exact ih rest seen goal tail ok
      · rcases Bool.or_eq_true_iff.mp ok with hh | hs
        · exact back (diag n l hh)
        · refine ih _ _ goal (fun s hs' => ?_) hs
          rcases List.mem_append.mp hs' with he | hr
          · exact fun hc => back (step n l s.1 s.2 he hc)
          · exact tail s hr

end TensorEngine.Core.Term.Carried

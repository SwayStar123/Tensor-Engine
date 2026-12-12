/- The replay of a prune over unknowns (`pruneKept`, `Core/Linear.lean`) selects exactly the rule model's pruned terms. -/
import TensorEngine.Core.Linear

namespace TensorEngine.Rules

private theorem filterMap_kept (ts : List Exp) (P : Nat × Exp → Bool) :
    ∀ l : List (Nat × Exp), (∀ p ∈ l, ts[p.1]? = some p.2) →
      (l.filterMap fun p => if P p then none else some p.1).filterMap (ts[·]?) =
        l.filterMap fun p => if P p then none else some p.2
  | [], _ => rfl
  | p :: l, h => by
    have ih := filterMap_kept ts P l fun q hq => h q (List.mem_cons_of_mem _ hq)
    by_cases hp : P p <;> simp [hp, ih, h p (List.mem_cons_self ..)]

theorem pruneKept_terms (ts : List Exp) : (pruneKept ts).filterMap (ts[·]?) = prune ts := by
  refine filterMap_kept ts _ _ fun ⟨i, t⟩ hm => ?_
  obtain ⟨k, hk, he⟩ := List.mem_iff_getElem.mp hm
  simp only [List.length_zip, List.length_range, Nat.min_self, List.getElem_zip, List.getElem_range, Prod.mk.injEq] at hk he
  obtain ⟨rfl, rfl⟩ := he
  simp

end TensorEngine.Rules

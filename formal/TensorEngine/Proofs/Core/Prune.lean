/- `pruneKept` (`Core/Linear.lean`), which `Expr.specialize` reads a prune over unknowns by, drops a term only below
   another by a difference reading no unknown: below it on every ray at every value of the unknowns, so the kept
   terms' max is the max of all (`pruneKept_drops`). -/
import TensorEngine.Core.Linear

namespace TensorEngine.Rules

theorem pruneKept_drops {ts : List Exp} {kept : List Nat} (h : pruneKept ts = some kept) {t : Exp} {i : Nat}
    (hm : (t, i) ∈ ts.zipIdx) (hn : i ∉ kept) :
    ∃ u j, (u, j) ∈ ts.zipIdx ∧ j ≠ i ∧ t.below u = true ∧ t.knownGap u = true := by
  simp only [pruneKept] at h
  split at h
  · rename_i hall
    cases h
    have hd : (ts.zipIdx.any fun (u, j) => j != i && t.below u && (decide (j < i) || !u.below t)) = true := by
      cases hany : ts.zipIdx.any fun (u, j) => j != i && t.below u && (decide (j < i) || !u.below t) with
      | true => rfl
      | false => exact absurd (List.mem_filterMap.2 ⟨(t, i), hm, by simp [hany]⟩) hn
    obtain ⟨⟨u, j⟩, hu, hc⟩ := List.any_eq_true.1 hd
    simp only [Bool.and_eq_true, bne_iff_ne, ne_eq] at hc
    have hp := List.all_eq_true.1 (List.all_eq_true.1 hall _ hm) _ hu
    simp only [Bool.or_eq_true, beq_iff_eq, Bool.and_eq_true, Bool.not_eq_true'] at hp
    refine ⟨u, j, hu, hc.1.1, hc.1.2, ?_⟩
    rcases hp with (hij | hk) | ⟨hb, _⟩
    · exact absurd hij.symm hc.1.1
    · exact hk
    · simp [hc.1.2] at hb
  · cases h

end TensorEngine.Rules

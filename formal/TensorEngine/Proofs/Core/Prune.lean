/- `pruneKept` (`Core/Linear.lean`), by which `Expr.specialize` reads a prune over unknowns, drops a term only where
   another is componentwise above it by a difference reading no unknown (`pruneKept_drops`). -/
import TensorEngine.Core.Linear

namespace TensorEngine.Rules

theorem pruneKept_drops {ts : List Exp} {t : Exp} {i : Nat} (hm : (t, i) ∈ ts.zipIdx) (hn : i ∉ pruneKept ts) :
    ∃ u j, (u, j) ∈ ts.zipIdx ∧ j ≠ i ∧ t.below u = true ∧ t.knownGap u = true := by
  simp only [pruneKept] at hn
  cases hany : ts.zipIdx.any fun (u, j) => j != i && (t.knownGap u && t.below u) &&
      (decide (j < i) || !(u.knownGap t && u.below t)) with
  | true =>
    obtain ⟨⟨u, j⟩, hu, hc⟩ := List.any_eq_true.1 hany
    simp only [Bool.and_eq_true, bne_iff_ne, ne_eq] at hc
    exact ⟨u, j, hu, hc.1.1, hc.1.2.2, hc.1.2.1⟩
  | false => exact absurd (List.mem_filterMap.2 ⟨(t, i), hm, by simp [hany]⟩) hn

end TensorEngine.Rules

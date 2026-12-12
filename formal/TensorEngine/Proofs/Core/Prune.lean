/- `pruneKept` (`Core/Linear.lean`), by which `Expr.specialize` reads a prune over unknowns, drops a term only where
   another is componentwise above it by a difference reading no unknown (`pruneKept_drops`). -/
import TensorEngine.Core.Linear
import TensorEngine.Proofs.RuleCheck.RuleRun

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

/-- Where a prune is the entire result, evaluating its body instead has the same effects and maximum
    on each concrete ray. No statement about term selection follows. -/
theorem prune_result (A : Finset String) (r : String → ℝ) (hr : ∀ a, 0 ≤ r a)
    {env : Env} {b : Expr} {s s' : Effects} {ts : List Exp} (h : (eval env (.prune b)).run s = .ok (ts, s')) :
    ∃ ys, (eval env b).run s = .ok (ys, s') ∧ ts ⊆ ys ∧
      ∀ q : ℝ, (∀ t ∈ ts, Exp.val A r t ≤ q) ↔ (∀ y ∈ ys, Exp.val A r y ≤ q) := by
  obtain ⟨ys, he, rfl⟩ := eval_prune_run h
  have sub : prune ys ⊆ ys := by
    intro t ht
    obtain ⟨⟨i, u⟩, hm, h⟩ := List.mem_filterMap.mp ht
    dsimp only at h
    split_ifs at h
    · cases h
      exact (List.of_mem_zip hm).2
  refine ⟨ys, he, sub, fun q => ⟨fun hq y hy => ?_, fun hq t ht => hq t (sub ht)⟩⟩
  obtain ⟨u, hu, hle⟩ := prune_dominates ys y hy
  exact (Exp.val_mono A r hr hle).trans (hq u hu)

end TensorEngine.Rules

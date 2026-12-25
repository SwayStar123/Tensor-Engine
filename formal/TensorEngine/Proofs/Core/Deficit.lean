/- Soundness of the core's `deficit` request (`Core/Deficit.lean`): an accepted instance's slack value is the least
   slack over the real points of its rows and disjunctions that agree with its point on the fixed variables, and the
   point attains it. -/
import TensorEngine.Core.Deficit
import TensorEngine.Proofs.Solver

namespace TensorEngine.Core.Deficit

open TensorEngine.Solver

/-- An accepted instance: its point is feasible, and every feasible real point agreeing with it on the fixed
variables has slack at least the point's. -/
theorem deficit_sound (d : Instance) (h : d.accepts = true) :
    Feasible d.rows (fun i => ((d.at i : ℚ) : ℝ)) ∧ DisjOk d.disjunctions (fun i => ((d.at i : ℚ) : ℝ)) ∧
      d.slack ∉ d.fixed ∧
      ∀ x : ℕ → ℝ, Feasible d.rows x → DisjOk d.disjunctions x → (∀ j ∈ d.fixed, x j = (d.at j : ℝ)) →
        ((d.at d.slack : ℚ) : ℝ) ≤ x d.slack := by
  simp only [Instance.accepts, Bool.and_eq_true, Bool.not_eq_true', List.all_eq_true] at h
  obtain ⟨⟨⟨hfree, hrows⟩, hdisj⟩, hproof⟩ := h
  refine ⟨fun r hr => holdsAt_sound r d.at (hrows r hr), disjOk_sound _ _ hdisj, ?_, ?_⟩
  · simpa using hfree
  · intro x hx hd hfix
    have := proofOk_sound d.disjunctions d.at d.fixed [(d.slack, -1)] _ d.rows d.proof hproof x hx hd hfix
    simp only [evalR, eval, List.map_cons, List.map_nil, List.sum_cons, List.sum_nil] at this
    push_cast at this
    linarith

end TensorEngine.Core.Deficit

import TensorEngine.Proofs.RouteFlips.Margin

/-!
The Gaussian density estimates requested as Lemmas 8 and 9 remain unproved.  The lemma below is
the deterministic reduction used by their upper bounds; in particular it proves the advertised
`G(s) ≤ osc(u) ≤ 2 max |u|` implication for the boundary pair.  No Gaussian theorem is stated with
extra hypotheses masquerading as independence or a normal law.
-/

namespace TensorEngine.RouteFlips

/-- A flip of the boundary pair forces its score gap below the perturbation oscillation. -/
theorem boundary_gap_le_oscillation {E : ℕ} (s u : Fin E → ℝ) (i j : Fin E)
    (hflip : s i + u i < s j + u j) : s i - s j < u j - u i := by
  linarith

/-- A boundary flip and coordinatewise step bound force a gap at most twice that bound. -/
theorem boundary_gap_lt_two_mul_maxAbs {E : ℕ} (s u : Fin E → ℝ) (i j : Fin E) (M : ℝ)
    (hM : ∀ e, |u e| ≤ M) (hflip : s i + u i < s j + u j) : s i - s j < 2 * M := by
  exact (boundary_gap_le_oscillation s u i j hflip).trans_le
    (oscillation_le_two_mul_maxAbs u M hM i j)

end TensorEngine.RouteFlips

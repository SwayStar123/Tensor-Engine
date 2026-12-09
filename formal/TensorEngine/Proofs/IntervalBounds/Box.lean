/- T3 Lemma 0: on the box l ≤ x ≤ u a max-plus rule is at most its box supremum, attained at a vertex. -/
import TensorEngine.Proofs.IntervalBounds.Defs

namespace TensorEngine.IntervalBounds

variable {ι κ : Type*} [Fintype ι]

/-- a x ≤ a⁺ u − a⁻ l termwise for l ≤ x ≤ u, and the max is monotone. -/
theorem maxPlus_le_box (J : Finset κ) (hJ : J.Nonempty) (c : κ → ℝ) (a : κ → ι → ℝ) {u l x : ι → ℝ}
    (hl : ∀ i, l i ≤ x i) (hu : ∀ i, x i ≤ u i) : maxPlus J hJ c a x ≤ box J hJ c a u l := by
  sorry

/-- The vertex x_i = u_i where a_ji ≥ 0, else l_i, of a maximising j attains the box supremum. -/
theorem exists_maxPlus_eq_box (J : Finset κ) (hJ : J.Nonempty) (c : κ → ℝ) (a : κ → ι → ℝ) {u l : ι → ℝ}
    (hlu : ∀ i, l i ≤ u i) :
    ∃ x : ι → ℝ, (∀ i, l i ≤ x i ∧ x i ≤ u i) ∧ maxPlus J hJ c a x = box J hJ c a u l := by
  sorry

end TensorEngine.IntervalBounds

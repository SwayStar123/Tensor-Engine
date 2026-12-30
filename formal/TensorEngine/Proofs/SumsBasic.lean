/- The part of `Proofs/Sums.lean` with the lemmas that use neither the proven claims nor the rule model. -/
import Mathlib.Probability.Moments.Basic
import TensorEngine.Proofs.Gram

open MeasureTheory ProbabilityTheory

namespace TensorEngine

/-! ### Claims -/

/-- Σ_i Σ_j (if i = j then 0 else f i j) = Σ_i Σ_j f i j - Σ_i f i i (the off-diagonal part of a double sum). -/
theorem sum_offdiag {n : ℕ} (f : Fin n → Fin n → ℝ) :
    ∑ i, ∑ j, (if i = j then 0 else f i j) = ∑ i, ∑ j, f i j - ∑ i, f i i := by
  rw [← Finset.sum_sub_distrib]
  refine Finset.sum_congr rfl fun i _ => ?_
  have hpt : ∀ j, (if i = j then 0 else f i j) = f i j - (if i = j then f i j else 0) := fun j => by
    split_ifs with h
    · subst h; ring
    · ring
  simp only [hpt, Finset.sum_sub_distrib, Finset.sum_ite_eq, Finset.mem_univ, ite_true]

end TensorEngine

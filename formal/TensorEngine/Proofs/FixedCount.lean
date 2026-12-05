import Mathlib.Algebra.Order.Chebyshev
import Mathlib.MeasureTheory.Integral.Bochner.Basic
import Mathlib.Data.Fintype.Card
import Mathlib.Basic.Real.Basic

open MeasureTheory

namespace TensorEngine

/-- Bound the second moment of a finite product sum from its term moments. -/
theorem fixedCount_moment_bounds {Ω : Type*} [MeasureSpace Ω] {n : ℕ}
    (a b : Fin n → Ω → ℝ) (s C c₁ c₂ : ℝ) (hs : 0 ≤ s)
    (hint : ∀ i, Integrable (fun ω => (a i ω * b i ω) ^ 2)) :
    s * (∫ ω, (∑ i, a i ω * b i ω) ^ 2)
        ≤ s * (n * ∑ i, ∫ ω, (a i ω * b i ω) ^ 2) ∧
      ((∀ i, ∫ ω, (a i ω * b i ω) ^ 2 ≤ C * ((∫ ω, a i ω ^ 2) * ∫ ω, b i ω ^ 2)) →
        s * (∫ ω, (∑ i, a i ω * b i ω) ^ 2)
          ≤ s * (n * C * ∑ i, (∫ ω, a i ω ^ 2) * ∫ ω, b i ω ^ 2)) ∧
      (0 ≤ c₁ → 0 ≤ c₂ →
        c₁ * ∑ i, ∫ ω, (a i ω * b i ω) ^ 2 ≤ ∫ ω, (∑ i, a i ω * b i ω) ^ 2 →
        (∀ i, c₂ * ((∫ ω, a i ω ^ 2) * ∫ ω, b i ω ^ 2) ≤ ∫ ω, (a i ω * b i ω) ^ 2) →
        s * (c₁ * c₂ * ∑ i, (∫ ω, a i ω ^ 2) * ∫ ω, b i ω ^ 2)
          ≤ s * (∫ ω, (∑ i, a i ω * b i ω) ^ 2)) := by
  have hsum : ∫ ω, (∑ i, a i ω * b i ω) ^ 2 ≤ n * ∑ i, ∫ ω, (a i ω * b i ω) ^ 2 := by
    calc
      _ ≤ ∫ ω, (n : ℝ) * ∑ i, (a i ω * b i ω) ^ 2 := by
        refine integral_mono_of_nonneg (Filter.Eventually.of_forall fun _ => sq_nonneg _) ?_ ?_
        · exact (integrable_finsetSum _ fun i _ => hint i).const_mul _
        · exact Filter.Eventually.of_forall fun ω => by
            simpa using sq_sum_le_card_mul_sum_sq (s := Finset.univ) (f := fun i => a i ω * b i ω)
      _ = _ := by
        rw [integral_const_mul, integral_finsetSum _ fun i _ => hint i]
  refine ⟨mul_le_mul_of_nonneg_left hsum hs, ?_, ?_⟩
  · intro hC
    apply mul_le_mul_of_nonneg_left _ hs
    refine hsum.trans ?_
    rw [mul_assoc, Finset.mul_sum _ _ C]
    exact mul_le_mul_of_nonneg_left (Finset.sum_le_sum fun i _ => hC i) (Nat.cast_nonneg n)
  · intro hc₁ _ hsumLower hterm
    apply mul_le_mul_of_nonneg_left _ hs
    refine le_trans ?_ hsumLower
    rw [mul_assoc, Finset.mul_sum _ _ c₂]
    exact mul_le_mul_of_nonneg_left (Finset.sum_le_sum fun i _ => hterm i) hc₁

end TensorEngine

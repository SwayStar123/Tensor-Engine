import Mathlib.MeasureTheory.Integral.Bochner.Basic
import Mathlib.Algebra.BigOperators.Fin
import Mathlib.Data.Fin.VecNotation
import Mathlib.Tactic.FinCases
import Mathlib.Tactic.NormNum

open MeasureTheory

namespace TensorEngine.Programs.Mu

/-- The exact support criterion behind the proposed positivity step [lem:preserve_positivity, TP4b:3281-3299]. -/
theorem positive_product_iff {Ω : Type*} [MeasurableSpace Ω] {μ : Measure Ω} {U V : Ω → ℝ}
    (hu : ∀ x, 0 ≤ U x) (hv : ∀ x, 0 ≤ V x) (h : Integrable (fun x => U x * V x) μ) :
    (0 < ∫ x, U x * V x ∂μ) ↔ 0 < μ {x | 0 < U x ∧ 0 < V x} := by
  rw [integral_pos_iff_support_of_nonneg (fun x => mul_nonneg (hu x) (hv x)) h]
  have hs : Function.support (fun x => U x * V x) = {x | 0 < U x ∧ 0 < V x} := by
    ext x
    change U x * V x ≠ 0 ↔ 0 < U x ∧ 0 < V x
    rw [mul_ne_zero_iff]
    exact ⟨fun h => ⟨lt_of_le_of_ne (hu x) h.1.symm, lt_of_le_of_ne (hv x) h.2.symm⟩,
      fun h => ⟨h.1.ne', h.2.ne'⟩⟩
  rw [hs]

/- [lem:preserve_positivity, TP4b:3281-3299] “If $F,G:\mathbb R\to\mathbb R$ preserve positivity and
   are nonnegative, then $\mathbb E\,F(X)G(Y)>0$ for any nonzero random variables $X,Y$ with $\mathbb E\,XY\ge0$.”
   Use uniform mass 1/3, X=(4,-3,-1), Y=(-1,-3,4), and F=G=max(·,0). -/
/-- Even centered, nowhere-zero variables with positive covariance may have disjoint positive parts. -/
theorem relu_positive_product_counterexample :
    ∃ X Y : Fin 3 → ℝ, (∀ i, X i ≠ 0 ∧ Y i ≠ 0) ∧ (∑ i, X i) = 0 ∧ (∑ i, Y i) = 0 ∧
      (∑ i, X i * Y i) / 3 = 1/3 ∧ (∑ i, max (X i) 0 * max (Y i) 0) / 3 = 0 := by
  refine ⟨![4,-3,-1], ![-1,-3,4], ?_, ?_⟩
  · intro i
    fin_cases i <;> norm_num
  · norm_num [Fin.sum_univ_three]

end TensorEngine.Programs.Mu

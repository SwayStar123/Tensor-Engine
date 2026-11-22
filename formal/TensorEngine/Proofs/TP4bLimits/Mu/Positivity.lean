import TensorEngine.Ops.Elementwise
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

/- [lem:preserve_positivity, TP4b:3282-3292], verbatim TeX:
  \label{lem:preserve_positivity}If $F,G:\R\to\R$ preserve positivity
  and are nonnegative,%
  \footnote{
    Obviously $F,G$ need to be measurable for the expectation to make sense but let's not get too pedantic;
    rather all functions in this paper are measurable by default.}
  then
  \[
  \EV F(X)G(Y)>0
  \]
  for any nonzero random variables $X,Y$ with $\EV XY\ge0$.
The finite averages below are expectations under uniform mass on Fin 3. -/
/-- Even centered, nowhere-zero variables with positive covariance may have disjoint positive parts. -/
theorem relu_positive_product_counterexample :
    Measurable (Ops.relu : ℝ → ℝ) ∧ (∀ x : ℝ, 0 ≤ Ops.relu x) ∧
    (∀ x : ℝ, 0 < x → 0 < Ops.relu x) ∧
    ∃ X Y : Fin 3 → ℝ, (∀ i, X i ≠ 0 ∧ Y i ≠ 0) ∧ (∑ i, X i) = 0 ∧ (∑ i, Y i) = 0 ∧
      (∑ i, X i * Y i) / 3 = 1/3 ∧ (∑ i, Ops.relu (X i) * Ops.relu (Y i)) / 3 = 0 := by
  refine ⟨(continuous_id.max continuous_const).measurable, fun x => le_max_right x 0,
    fun x hx => hx.trans_le (le_max_left x 0), ?_⟩
  refine ⟨![4,-3,-1], ![-1,-3,4], ?_, ?_⟩
  · intro i
    fin_cases i <;> norm_num
  · norm_num [Fin.sum_univ_three, Ops.relu]

end TensorEngine.Programs.Mu

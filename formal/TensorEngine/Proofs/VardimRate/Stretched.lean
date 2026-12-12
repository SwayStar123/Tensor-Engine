import TensorEngine.Proofs.VardimRate.Forward

open MeasureTheory Filter
open scoped NNReal ENNReal Topology

noncomputable section

namespace TensorEngine.VardimReal

open Programs

variable {C : Type} [Fintype C] [Nonempty C]

/-- P444's forward exponent, sharp for programs of at most T MatMuls (W1/W2 attain it): `min(1, 2/(pψ+1))` with at
    most one MatMul, `min(1, 1/(p+1), 2/(pψ+1))` from two on. -/
def forwardExponent (T p pψ : ℕ) : ℝ :=
  if T ≤ 1 then min 1 (2 / ((pψ : ℝ) + 1)) else min 1 (min (1 / ((p : ℝ) + 1)) (2 / ((pψ : ℝ) + 1)))

theorem forwardExponent_pos (T p pψ : ℕ) : 0 < forwardExponent T p pψ := by
  unfold forwardExponent
  split_ifs
  · exact lt_min one_pos (by positivity)
  · exact lt_min one_pos (lt_min (by positivity) (by positivity))

theorem forwardExponent_le_one (T p pψ : ℕ) : forwardExponent T p pψ ≤ 1 := by
  unfold forwardExponent
  split_ifs
  · exact min_le_left _ _
  · exact min_le_left _ _

/-- More MatMuls never raise the exponent. -/
theorem forwardExponent_anti {T D : ℕ} (h : T ≤ D) (p pψ : ℕ) : forwardExponent D p pψ ≤ forwardExponent T p pψ := by
  unfold forwardExponent
  by_cases hD : D ≤ 1
  · rw [if_pos hD, if_pos (h.trans hD)]
  · by_cases hT : T ≤ 1
    · rw [if_neg hD, if_pos hT]
      exact min_le_min le_rfl (min_le_right _ _)
    · rw [if_neg hD, if_neg hT]

/-- A bound `K exp (-a (min n)^β)` with some `a > 0`, uniformly over positive profiles. -/
def StretchedBound (β : ℝ) (bad : (C → ℕ) → ℝ≥0∞) : Prop :=
  ∃ a > (0 : ℝ), ∃ K : ℝ≥0, ∀ n : C → ℕ, (∀ c, 0 < n c) →
    bad n ≤ (K : ℝ≥0∞) * ENNReal.ofReal (Real.exp (-(a * (minDim n : ℝ) ^ β)))

end TensorEngine.VardimReal

/- A checkable sufficient condition for `NonDeg`: bounded loss derivative and a small learning rate
   (area TrainingNoAtom). -/
import Mathlib.Probability.Moments.Basic
import Mathlib.Algebra.BigOperators.Ring.Finset
import Mathlib.Algebra.Order.Chebyshev
import TensorEngine.Proofs.TrainingNoAtom.Limit

open MeasureTheory ProbabilityTheory Finset

noncomputable section

namespace TensorEngine.Programs.TrainNoAtom

open Training

variable {d : ℕ}

/-- If |θ_p| ≤ M and η² M² γ² Σ_(b<B) Σ_j ξ_bj² < B d (γ = max(|α|, |β|)), every piece has η |w| < 1. -/
theorem nonDeg_of_bound {α β η M : ℝ} {B : ℕ} {ξs : ℕ → Fin d → ℝ} {θ : ℕ → ℝ}
    (hθ : ∀ p, |θ p| ≤ M)
    (h : η ^ 2 * M ^ 2 * (max |α| |β|) ^ 2 * ∑ b ∈ Finset.range B, ∑ j, ξs b j ^ 2 < B * d) :
    NonDeg α β η B ξs θ := by
  intro s c hc hEq
  have hγ : ∀ b < B, |c b| ≤ max |α| |β| := fun b hb => by
    rcases hc b hb with h1 | h1 <;> rw [h1]
    · exact le_max_left _ _
    · exact le_max_right _ _
  have hM : 0 ≤ M := (abs_nonneg _).trans (hθ 0)
  have hγ0 : 0 ≤ max |α| |β| := (abs_nonneg α).trans (le_max_left _ _)
  have hcoord : ∀ j, (∑ b ∈ Finset.range B, θ (s * B + b) * c b * ξs b j) ^ 2
      ≤ B * (M ^ 2 * (max |α| |β|) ^ 2 * ∑ b ∈ Finset.range B, ξs b j ^ 2) := by
    intro j
    refine (sq_sum_le_card_mul_sum_sq).trans ?_
    rw [Finset.card_range]
    refine mul_le_mul_of_nonneg_left ?_ (Nat.cast_nonneg B)
    rw [Finset.mul_sum]
    refine Finset.sum_le_sum fun b hb => ?_
    have hb' := Finset.mem_range.1 hb
    have h1 : |θ (s * B + b) * c b| ≤ M * max |α| |β| := by
      rw [abs_mul]
      exact mul_le_mul (hθ _) (hγ b hb') (abs_nonneg _) hM
    calc (θ (s * B + b) * c b * ξs b j) ^ 2 = (θ (s * B + b) * c b) ^ 2 * ξs b j ^ 2 := by ring
      _ ≤ (M * max |α| |β|) ^ 2 * ξs b j ^ 2 :=
          mul_le_mul_of_nonneg_right (sq_le_sq.2 (by rw [abs_of_nonneg (mul_nonneg hM hγ0)]; exact h1)) (sq_nonneg _)
      _ = M ^ 2 * (max |α| |β|) ^ 2 * ξs b j ^ 2 := by ring
  have hsum : ∑ j, (∑ b ∈ Finset.range B, θ (s * B + b) * c b * ξs b j) ^ 2
      ≤ B * (M ^ 2 * (max |α| |β|) ^ 2 * ∑ b ∈ Finset.range B, ∑ j, ξs b j ^ 2) := by
    calc _ ≤ ∑ j, (B : ℝ) * (M ^ 2 * (max |α| |β|) ^ 2 * ∑ b ∈ Finset.range B, ξs b j ^ 2) :=
          Finset.sum_le_sum fun j _ => hcoord j
      _ = _ := by
          rw [← Finset.mul_sum, ← Finset.mul_sum, Finset.sum_comm]
  have hB : (0 : ℝ) ≤ B := Nat.cast_nonneg B
  have : η ^ 2 * ∑ j, (∑ b ∈ Finset.range B, θ (s * B + b) * c b * ξs b j) ^ 2
      ≤ B * (η ^ 2 * M ^ 2 * (max |α| |β|) ^ 2 * ∑ b ∈ Finset.range B, ∑ j, ξs b j ^ 2) := by
    calc _ ≤ η ^ 2 * (B * (M ^ 2 * (max |α| |β|) ^ 2 * ∑ b ∈ Finset.range B, ∑ j, ξs b j ^ 2)) :=
          mul_le_mul_of_nonneg_left hsum (sq_nonneg η)
      _ = _ := by ring
  have hlt : η ^ 2 * ∑ j, (∑ b ∈ Finset.range B, θ (s * B + b) * c b * ξs b j) ^ 2 < (B : ℝ) ^ 2 * d := by
    rcases Nat.eq_zero_or_pos B with hB0 | hB0
    · subst hB0
      simp at h
    · have hBp : (0 : ℝ) < B := Nat.cast_pos.2 hB0
      calc _ ≤ _ := this
        _ < B * (B * d) := mul_lt_mul_of_pos_left h hBp
        _ = _ := by ring
  exact hlt.ne hEq

end TensorEngine.Programs.TrainNoAtom

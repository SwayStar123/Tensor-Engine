import Mathlib.Analysis.SpecialFunctions.Pow.Real
import Mathlib.Algebra.BigOperators.Field

/-! Scalar estimates for a contractive recurrence `y (l+1) ≤ (1 - g hβ) y l + E`. The mixer derivative enters
only through the pointwise bound `t l ≤ D_M α hβ y l`. -/

open Finset

namespace TensorEngine.HyperDepth

/-- A contractive recurrence gives a pointwise fast-mixing estimate. -/
theorem consensus_fast_mixing {L : ℕ} (y : ℕ → ℝ) (Y E g hβ : ℝ)
    (hg : 0 < g) (hβpos : 0 < hβ) (hE : 0 ≤ E) (hq : 0 ≤ 1 - g * hβ)
    (hrec : ∀ l < L, y (l + 1) ≤ (1 - g * hβ) * y l + E)
    (hy : y 0 ≤ Y) :
    ∀ l ≤ L, y l ≤ (1 - g * hβ) ^ l * Y + E / (g * hβ) := by
  intro l hl
  induction l with
  | zero =>
      simp only [pow_zero, one_mul]
      have : 0 ≤ E / (g * hβ) := by positivity
      linarith
  | succ l ih =>
      have hlL : l < L := Nat.lt_of_succ_le hl
      have hr := hrec l hlL
      have hi := ih (Nat.le_of_lt hlL)
      have hgeom : (1 - g * hβ) * (E / (g * hβ)) + E =
          E / (g * hβ) := by
        field_simp
        ring
      calc
        y (l + 1) ≤ (1 - g * hβ) * y l + E := hr
        _ ≤ (1 - g * hβ) * ((1 - g * hβ) ^ l * Y + E / (g * hβ)) + E :=
          by
            gcongr
        _ ≤ (1 - g * hβ) ^ (l + 1) * Y + E / (g * hβ) := by
          rw [pow_succ]
          calc
            _ = (1 - g * hβ) * ((1 - g * hβ) ^ l * Y) +
                ((1 - g * hβ) * (E / (g * hβ)) + E) := by ring
            _ ≤ _ := by
              rw [hgeom]
              apply le_of_eq
              ac_rfl

/-- Telescoping the recurrence bounds accumulated disagreement. -/
theorem consensus_integrated {L : ℕ} (y : ℕ → ℝ) (Y E g hβ : ℝ)
    (hg : 0 < g) (hyL : 0 ≤ y L) (hy : y 0 ≤ Y)
    (hrec : ∀ l < L, y (l + 1) ≤ (1 - g * hβ) * y l + E) :
    hβ * ∑ l ∈ range L, y l ≤ (Y + L * E) / g := by
  have ht : ∑ l ∈ range L, g * hβ * y l ≤ y 0 - y L + ∑ _l ∈ range L, E := by
    calc
      _ ≤ ∑ l ∈ range L, (y l - y (l + 1) + E) := by
        apply Finset.sum_le_sum
        intro l hl
        have := hrec l (Finset.mem_range.mp hl)
        nlinarith
      _ = y 0 - y L + ∑ _l ∈ range L, E := by
        rw [Finset.sum_add_distrib, Finset.sum_range_sub']
  rw [le_div_iff₀ hg]
  calc
    (hβ * ∑ l ∈ range L, y l) * g = ∑ l ∈ range L, g * hβ * y l := by
      rw [Finset.mul_sum, Finset.sum_mul]
      apply Finset.sum_congr rfl
      intro l _
      ring
    _ ≤ y 0 - y L + ∑ _l ∈ range L, E := ht
    _ ≤ Y + L * E := by
      simp only [sum_const, card_range, nsmul_eq_mul]
      nlinarith

/-- The abstract derivative estimate bounds accumulated feedback. -/
theorem consensus_feedback {L : ℕ} (y t : ℕ → ℝ) (Y E g hβ DM α : ℝ)
    (hg : 0 < g) (hyL : 0 ≤ y L) (hy : y 0 ≤ Y)
    (hrec : ∀ l < L, y (l + 1) ≤ (1 - g * hβ) * y l + E)
    (hDM : 0 ≤ DM * α) (ht : ∀ l < L, t l ≤ DM * α * hβ * y l) :
    ∑ l ∈ range L, t l ≤ (DM * α / g) * (Y + L * E) := by
  have hi := consensus_integrated y Y E g hβ hg hyL hy hrec
  calc
    _ ≤ ∑ l ∈ range L, DM * α * hβ * y l := Finset.sum_le_sum fun l hl => ht l (mem_range.mp hl)
    _ = DM * α * (hβ * ∑ l ∈ range L, y l) := by
      rw [Finset.mul_sum, Finset.mul_sum]
      apply Finset.sum_congr rfl
      intro l _
      ring
    _ ≤ DM * α * ((Y + L * E) / g) := mul_le_mul_of_nonneg_left hi hDM
    _ = (DM * α / g) * (Y + L * E) := by ring

end TensorEngine.HyperDepth

import Mathlib.Analysis.SpecialFunctions.Pow.Real
import Mathlib.Algebra.BigOperators.Field

/-! This file proves the scalar norm estimates implied by R1.  The mixer derivative is
abstracted by its zero-column-sum/operator-norm consequence, namely the pointwise
bound `t ℓ ≤ D_M α h^β y ℓ`; no parametrised mixer derivative is constructed here. -/

open Finset

namespace TensorEngine.HyperDepth

/-- A contractive disagreement recurrence gives the fast-mixing estimate (5.3). -/
theorem consensus_fast_mixing {L : ℕ} (y : ℕ → ℝ) (Y W g hβ hγ : ℝ)
    (hy0 : ∀ l, 0 ≤ y l) (hg : 0 < g) (hβpos : 0 < hβ)
    (hW : 0 ≤ W) (hhγ : 0 ≤ hγ)
    (hq : 0 ≤ 1 - g * hβ)
    (hrec : ∀ l < L, y (l + 1) ≤ (1 - g * hβ) * y l + W * hγ)
    (hy : y 0 ≤ Y) :
    ∀ l ≤ L, y l ≤ (1 - g * hβ) ^ l * Y + (W / g) * (hγ / hβ) := by
  intro l hl
  induction l with
  | zero =>
      simp only [pow_zero, one_mul]
      have : 0 ≤ (W / g) * (hγ / hβ) := by positivity
      linarith
  | succ l ih =>
      have hlL : l < L := Nat.lt_of_succ_le hl
      have hr := hrec l hlL
      have hi := ih (Nat.le_of_lt hlL)
      have hgeom : (1 - g * hβ) * ((W / g) * (hγ / hβ)) + W * hγ =
          (W / g) * (hγ / hβ) := by
        field_simp
        ring
      calc
        y (l + 1) ≤ (1 - g * hβ) * y l + W * hγ := hr
        _ ≤ (1 - g * hβ) * ((1 - g * hβ) ^ l * Y + (W / g) * (hγ / hβ)) + W * hγ :=
          by
            gcongr
        _ ≤ (1 - g * hβ) ^ (l + 1) * Y + (W / g) * (hγ / hβ) := by
          rw [pow_succ]
          calc
            _ = (1 - g * hβ) * ((1 - g * hβ) ^ l * Y) +
                ((1 - g * hβ) * ((W / g) * (hγ / hβ)) + W * hγ) := by ring
            _ ≤ _ := by
              rw [hgeom]
              apply le_of_eq
              ac_rfl

/-- Telescoping the R1 recurrence gives the integrated disagreement estimate (5.4). -/
theorem consensus_integrated {L : ℕ} (y : ℕ → ℝ) (Y W g hβ hγ : ℝ)
    (hg : 0 < g) (hyL : 0 ≤ y L) (hy : y 0 ≤ Y)
    (hrec : ∀ l < L, y (l + 1) ≤ (1 - g * hβ) * y l + W * hγ) :
    hβ * ∑ l ∈ range L, y l ≤ (Y + W * L * hγ) / g := by
  have ht : ∑ l ∈ range L, g * hβ * y l ≤ y 0 - y L + ∑ _l ∈ range L, W * hγ := by
    calc
      _ ≤ ∑ l ∈ range L, (y l - y (l + 1) + W * hγ) := by
        apply Finset.sum_le_sum
        intro l hl
        have := hrec l (Finset.mem_range.mp hl)
        nlinarith
      _ = y 0 - y L + ∑ _l ∈ range L, W * hγ := by
        rw [Finset.sum_add_distrib, Finset.sum_range_sub']
  rw [le_div_iff₀ hg]
  calc
    (hβ * ∑ l ∈ range L, y l) * g = ∑ l ∈ range L, g * hβ * y l := by
      rw [Finset.mul_sum, Finset.sum_mul]
      apply Finset.sum_congr rfl
      intro l _
      ring
    _ ≤ y 0 - y L + ∑ _l ∈ range L, W * hγ := ht
    _ ≤ Y + W * L * hγ := by
      simp only [sum_const, card_range, nsmul_eq_mul]
      nlinarith

/-- The abstract zero-column-sum derivative estimate gives the feedback bound (5.6). -/
theorem consensus_feedback {L : ℕ} (y t : ℕ → ℝ) (Y W g hβ hγ DM α : ℝ)
    (hg : 0 < g) (hyL : 0 ≤ y L) (hy : y 0 ≤ Y)
    (hrec : ∀ l < L, y (l + 1) ≤ (1 - g * hβ) * y l + W * hγ)
    (hDM : 0 ≤ DM * α) (ht : ∀ l < L, t l ≤ DM * α * hβ * y l) :
    ∑ l ∈ range L, t l ≤ (DM * α / g) * (Y + W * L * hγ) := by
  have hi := consensus_integrated y Y W g hβ hγ hg hyL hy hrec
  calc
    _ ≤ ∑ l ∈ range L, DM * α * hβ * y l := Finset.sum_le_sum fun l hl => ht l (mem_range.mp hl)
    _ = DM * α * (hβ * ∑ l ∈ range L, y l) := by
      rw [Finset.mul_sum, Finset.mul_sum]
      apply Finset.sum_congr rfl
      intro l _
      ring
    _ ≤ DM * α * ((Y + W * L * hγ) / g) := mul_le_mul_of_nonneg_left hi hDM
    _ = (DM * α / g) * (Y + W * L * hγ) := by ring

/-- Uniform mixing is a concrete doubly stochastic, exact-consensus R1 witness. -/
theorem uniform_mixer_witness {n : ℕ} (hn : 0 < n) :
    let J : Fin n → Fin n → ℝ := fun _ _ => 1 / n
    (∀ i, ∑ j, J i j = 1) ∧ (∀ j, ∑ i, J i j = 1) ∧
      ∀ y : Fin n → ℝ, (∑ i, y i = 0) → ∀ j, ∑ i, J i j * y i = 0 := by
  dsimp
  have hn0 : (n : ℝ) ≠ 0 := by exact_mod_cast hn.ne'
  constructor
  · intro i
    simp [hn0]
  constructor
  · intro j
    simp [hn0]
  · intro y hy j
    rw [← Finset.mul_sum, hy, mul_zero]

end TensorEngine.HyperDepth

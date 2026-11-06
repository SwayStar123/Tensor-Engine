/-
This file proves the deterministic token RMS law and the truncated-moment bound.
They are the strongest portions of the requested RMS results that require no
measure-theoretic choice of conditional expectation.  The conditional-probability
identity and expert-contrast estimate are therefore left unstated rather than
encoded with unjustified measurability or non-vacuousness assumptions.
-/
import Mathlib.Analysis.Real.Sqrt
import Mathlib.Algebra.BigOperators.Field

namespace TensorEngine.RouteFlips

open scoped BigOperators

/-- Pointwise flip bounds yield the square-root law for a finite token batch. -/
theorem token_flip_rms_bounds {T : ℕ} (hT : 0 < T) (J : Fin T → ℝ)
    (flip : Finset (Fin T)) (jLower jUpper : ℝ)
    (hjLower : 0 ≤ jLower) (hjUpper : 0 ≤ jUpper)
    (hoff : ∀ t ∉ flip, J t = 0)
    (hon : ∀ t ∈ flip, jLower ≤ |J t| ∧ |J t| ≤ jUpper) :
    jLower * Real.sqrt (flip.card / (T : ℝ)) ≤
        Real.sqrt ((∑ t, (J t) ^ 2) / T) ∧
      Real.sqrt ((∑ t, (J t) ^ 2) / T) ≤
        jUpper * Real.sqrt (flip.card / (T : ℝ)) := by
  have hsum : ∑ t, (J t) ^ 2 = ∑ t ∈ flip, (J t) ^ 2 := by
    symm
    apply Finset.sum_subset (Finset.subset_univ flip)
    intro t _ ht
    simp [hoff t ht]
  have hlo : (flip.card : ℝ) * jLower ^ 2 ≤ ∑ t ∈ flip, (J t) ^ 2 := by
    have h : ∑ _t ∈ flip, jLower ^ 2 ≤ ∑ t ∈ flip, (J t) ^ 2 := by
      apply Finset.sum_le_sum
      intro t ht
      have h := (sq_le_sq₀ hjLower (abs_nonneg (J t))).2 (hon t ht).1
      calc
        jLower ^ 2 ≤ |J t| ^ 2 := h
        _ = J t ^ 2 := sq_abs (J t)
    simpa [Finset.sum_const, nsmul_eq_mul] using h
  have hhi : ∑ t ∈ flip, (J t) ^ 2 ≤ (flip.card : ℝ) * jUpper ^ 2 := by
    have h : ∑ t ∈ flip, (J t) ^ 2 ≤ ∑ _t ∈ flip, jUpper ^ 2 := by
      apply Finset.sum_le_sum
      intro t ht
      have h := (sq_le_sq₀ (abs_nonneg (J t)) hjUpper).2 (hon t ht).2
      calc
        J t ^ 2 = |J t| ^ 2 := (sq_abs (J t)).symm
        _ ≤ jUpper ^ 2 := h
    simpa [Finset.sum_const, nsmul_eq_mul] using h
  rw [hsum]
  constructor
  · rw [← Real.sqrt_sq hjLower]
    rw [← Real.sqrt_mul (sq_nonneg jLower)]
    apply Real.sqrt_le_sqrt
    have := div_le_div_of_nonneg_right hlo (by positivity : 0 ≤ (T : ℝ))
    convert this using 1
    field_simp
  · rw [← Real.sqrt_sq hjUpper]
    rw [← Real.sqrt_mul (sq_nonneg jUpper)]
    apply Real.sqrt_le_sqrt
    have := div_le_div_of_nonneg_right hhi (by positivity : 0 ≤ (T : ℝ))
    convert this using 1
    field_simp

/-- Splitting at a threshold bounds a second moment by its flip mass and tail. -/
theorem truncated_flip_moment {ι : Type*} [Fintype ι] [DecidableEq ι]
    (J : ι → ℝ) (flip : Finset ι) (R : ℝ) (hR : 0 ≤ R)
    (hoff : ∀ i ∉ flip, J i = 0) :
    ∑ i, (J i) ^ 2 ≤ R ^ 2 * flip.card +
      ∑ i ∈ flip.filter (fun i => R < |J i|), (J i) ^ 2 := by
  have hsupport : ∑ i, (J i) ^ 2 = ∑ i ∈ flip, (J i) ^ 2 := by
    symm
    apply Finset.sum_subset (Finset.subset_univ flip)
    intro i _ hi
    simp [hoff i hi]
  rw [hsupport]
  have hsmall :
      (∑ i ∈ flip.filter (fun i => |J i| ≤ R), J i ^ 2) ≤
        ∑ _i ∈ flip.filter (fun i => |J i| ≤ R), R ^ 2 := by
    apply Finset.sum_le_sum
    intro i hi
    have h := (sq_le_sq₀ (abs_nonneg (J i)) hR).2 (Finset.mem_filter.mp hi).2
    calc
      J i ^ 2 = |J i| ^ 2 := (sq_abs (J i)).symm
      _ ≤ R ^ 2 := h
  calc
      ∑ i ∈ flip, J i ^ 2 =
          (∑ i ∈ flip.filter (fun i => |J i| ≤ R), J i ^ 2) +
          ∑ i ∈ flip.filter (fun i => R < |J i|), J i ^ 2 := by
            rw [← Finset.sum_filter_add_sum_filter_not flip (fun i => |J i| ≤ R)]
            congr 2
            ext i
            simp [not_le]
      _ ≤ (∑ _i ∈ flip.filter (fun i => |J i| ≤ R), R ^ 2) +
          ∑ i ∈ flip.filter (fun i => R < |J i|), J i ^ 2 := by
            exact add_le_add hsmall (le_refl _)
      _ ≤ R ^ 2 * flip.card +
          ∑ i ∈ flip.filter (fun i => R < |J i|), J i ^ 2 := by
            gcongr
            simp only [Finset.sum_const, nsmul_eq_mul]
            rw [mul_comm]
            exact mul_le_mul_of_nonneg_left
              (Nat.cast_le.mpr (Finset.card_filter_le _ _)) (sq_nonneg R)

end TensorEngine.RouteFlips

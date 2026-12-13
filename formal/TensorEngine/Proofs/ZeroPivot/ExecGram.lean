import Mathlib.Algebra.BigOperators.Ring.Finset
import Mathlib.Analysis.SpecialFunctions.Pow.Real
import Mathlib.Data.Fintype.Card
import Mathlib.Algebra.Order.Chebyshev

open Finset

noncomputable section

namespace TensorEngine.BorelFeedback

variable {n : ℕ}

/-- A few violating rows and a Gram lower bound force a coefficient vector to vanish. -/
lemma sum_sq_eq_zero_of_few_violations (S : Finset ℕ) (u : Fin n → ℕ → ℝ) (b : ℕ → ℝ) {lam M : ℝ}
    (hn : 0 < n) (hlam : 0 < lam) (hM : 0 < M)
    (hG : (lam / 2) * ∑ a ∈ S, b a ^ 2 ≤ (n : ℝ)⁻¹ * ∑ i, (∑ a ∈ S, b a * u i a) ^ 2)
    (h4 : (n : ℝ)⁻¹ * ∑ i, (∑ a ∈ S, u i a ^ 2) ^ 2 ≤ M)
    (hV : ((univ.filter fun i : Fin n => ∑ a ∈ S, b a * u i a ≠ 0).card : ℝ) / n * M < lam ^ 2 / 4) :
    ∑ a ∈ S, b a ^ 2 = 0 := by
  classical
  by_contra hne
  have hB : 0 < ∑ a ∈ S, b a ^ 2 :=
    lt_of_le_of_ne (Finset.sum_nonneg fun _ _ => sq_nonneg _) (Ne.symm hne)
  set B := ∑ a ∈ S, b a ^ 2 with hBdef
  set y : Fin n → ℝ := fun i => ∑ a ∈ S, b a * u i a with hy
  set V := (univ.filter fun i : Fin n => y i ≠ 0) with hVdef
  have hn' : (0 : ℝ) < n := by exact_mod_cast hn
  -- pointwise: y_i^2 ≤ B * ‖u_i‖²
  have hcs (i : Fin n) : y i ^ 2 ≤ B * ∑ a ∈ S, u i a ^ 2 := by
    have := Finset.sum_mul_sq_le_sq_mul_sq S (b) (fun a => u i a)
    simpa [hy, hBdef, mul_comm] using this
  -- Σ y² is supported on V
  have hsupp : ∑ i, y i ^ 2 = ∑ i ∈ V, y i ^ 2 := by
    rw [Finset.sum_filter_of_ne]
    · intro i _ hi
      exact fun h => hi (by simp [h])
  have h1 : (∑ i ∈ V, y i ^ 2) ^ 2 ≤ V.card * ∑ i ∈ V, (y i ^ 2) ^ 2 := sq_sum_le_card_mul_sum_sq
  have h2 : ∑ i ∈ V, (y i ^ 2) ^ 2 ≤ B ^ 2 * ∑ i, (∑ a ∈ S, u i a ^ 2) ^ 2 := by
    rw [Finset.mul_sum]
    refine (Finset.sum_le_sum_of_subset_of_nonneg (subset_univ V) fun _ _ _ => sq_nonneg _).trans ?_
    refine Finset.sum_le_sum fun i _ => ?_
    calc (y i ^ 2) ^ 2 ≤ (B * ∑ a ∈ S, u i a ^ 2) ^ 2 :=
          pow_le_pow_left₀ (sq_nonneg _) (hcs i) 2
      _ = B ^ 2 * (∑ a ∈ S, u i a ^ 2) ^ 2 := by ring
  have h3 : ∑ i, (∑ a ∈ S, u i a ^ 2) ^ 2 ≤ n * M := by
    have := mul_le_mul_of_nonneg_left h4 hn'.le
    rwa [← mul_assoc, mul_inv_cancel₀ hn'.ne', one_mul] at this
  have h5 : (lam / 2) * B * n ≤ ∑ i, y i ^ 2 := by
    calc (lam / 2) * B * n ≤ ((n : ℝ)⁻¹ * ∑ i, y i ^ 2) * n := mul_le_mul_of_nonneg_right hG hn'.le
      _ = ∑ i, y i ^ 2 := by field_simp
  have h6 : ((lam / 2) * B * n) ^ 2 ≤ V.card * (B ^ 2 * (n * M)) := by
    calc ((lam / 2) * B * n) ^ 2 ≤ (∑ i, y i ^ 2) ^ 2 :=
          pow_le_pow_left₀ (by positivity) h5 2
      _ = (∑ i ∈ V, y i ^ 2) ^ 2 := by rw [hsupp]
      _ ≤ V.card * ∑ i ∈ V, (y i ^ 2) ^ 2 := h1
      _ ≤ V.card * (B ^ 2 * (n * M)) := by
          refine mul_le_mul_of_nonneg_left (h2.trans ?_) (Nat.cast_nonneg _)
          exact mul_le_mul_of_nonneg_left h3 (by positivity)
  have h7 : lam ^ 2 / 4 ≤ V.card / n * M := by
    have hB2 : 0 < B ^ 2 * n := by positivity
    have : (lam ^ 2 / 4) * (B ^ 2 * n * n) ≤ (V.card * M) * (B ^ 2 * n) := by nlinarith [h6]
    rw [div_mul_eq_mul_div, le_div_iff₀ hn']
    nlinarith [this, hB2]
  linarith

end TensorEngine.BorelFeedback

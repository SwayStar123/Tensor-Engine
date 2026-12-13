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
    (hn : 0 < n) (hlam : 0 < lam)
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

/-- Entrywise Gram concentration upgrades a population lower bound to the empirical Gram form. -/
lemma gram_lower_of_entries (S : Finset ℕ) (u : Fin n → ℕ → ℝ) (Gm : ℕ → ℕ → ℝ) {lam : ℝ}
    (hn : 0 < n) (hS : 0 < S.card) (hlam : 0 < lam)
    (hpop : ∀ v : ℕ → ℝ, lam * ∑ a ∈ S, v a ^ 2 ≤ ∑ a ∈ S, ∑ b ∈ S, v a * v b * Gm a b)
    (hent : ∀ a ∈ S, ∀ b ∈ S, |(n : ℝ)⁻¹ * ∑ i, u i a * u i b - Gm a b| ≤ lam / (2 * S.card))
    (v : ℕ → ℝ) :
    (lam / 2) * ∑ a ∈ S, v a ^ 2 ≤ (n : ℝ)⁻¹ * ∑ i, (∑ a ∈ S, v a * u i a) ^ 2 := by
  have hcard : (0 : ℝ) < S.card := by exact_mod_cast hS
  have hexp : (n : ℝ)⁻¹ * ∑ i, (∑ a ∈ S, v a * u i a) ^ 2 =
      ∑ a ∈ S, ∑ b ∈ S, v a * v b * ((n : ℝ)⁻¹ * ∑ i, u i a * u i b) := by
    have : ∀ i, (∑ a ∈ S, v a * u i a) ^ 2 = ∑ a ∈ S, ∑ b ∈ S, v a * v b * (u i a * u i b) := fun i => by
      rw [sq, Finset.sum_mul_sum]
      exact Finset.sum_congr rfl fun a _ => Finset.sum_congr rfl fun b _ => by ring
    simp_rw [this]
    calc (n : ℝ)⁻¹ * ∑ i, ∑ a ∈ S, ∑ b ∈ S, v a * v b * (u i a * u i b)
        = (n : ℝ)⁻¹ * ∑ a ∈ S, ∑ b ∈ S, ∑ i, v a * v b * (u i a * u i b) := by
          congr 1
          rw [Finset.sum_comm]
          exact Finset.sum_congr rfl fun a _ => Finset.sum_comm
      _ = ∑ a ∈ S, ∑ b ∈ S, v a * v b * ((n : ℝ)⁻¹ * ∑ i, u i a * u i b) := by
          rw [Finset.mul_sum]
          refine Finset.sum_congr rfl fun a _ => ?_
          rw [Finset.mul_sum]
          refine Finset.sum_congr rfl fun b _ => ?_
          rw [← Finset.mul_sum]
          ring
  rw [hexp]
  have hdiff : |∑ a ∈ S, ∑ b ∈ S, v a * v b * ((n : ℝ)⁻¹ * ∑ i, u i a * u i b - Gm a b)| ≤
      lam / (2 * S.card) * ((∑ a ∈ S, |v a|) ^ 2) := by
    refine (Finset.abs_sum_le_sum_abs _ _).trans ?_
    rw [sq, Finset.sum_mul_sum, Finset.mul_sum]
    refine Finset.sum_le_sum fun a ha => ?_
    refine (Finset.abs_sum_le_sum_abs _ _).trans ?_
    rw [Finset.mul_sum]
    refine Finset.sum_le_sum fun b hb => ?_
    rw [abs_mul, abs_mul]
    calc |v a| * |v b| * |(n : ℝ)⁻¹ * ∑ i, u i a * u i b - Gm a b|
        ≤ |v a| * |v b| * (lam / (2 * S.card)) :=
          mul_le_mul_of_nonneg_left (hent a ha b hb) (by positivity)
      _ = lam / (2 * S.card) * (|v a| * |v b|) := by ring
  have hsq : (∑ a ∈ S, |v a|) ^ 2 ≤ S.card * ∑ a ∈ S, v a ^ 2 := by
    have := sq_sum_le_card_mul_sum_sq (s := S) (f := fun a => |v a|)
    simpa [sq_abs] using this
  have hsplit : ∑ a ∈ S, ∑ b ∈ S, v a * v b * ((n : ℝ)⁻¹ * ∑ i, u i a * u i b) =
      ∑ a ∈ S, ∑ b ∈ S, v a * v b * Gm a b +
        ∑ a ∈ S, ∑ b ∈ S, v a * v b * ((n : ℝ)⁻¹ * ∑ i, u i a * u i b - Gm a b) := by
    rw [← Finset.sum_add_distrib]
    refine Finset.sum_congr rfl fun a _ => ?_
    rw [← Finset.sum_add_distrib]
    exact Finset.sum_congr rfl fun b _ => by ring
  rw [hsplit]
  have h1 := hpop v
  have h2 := (abs_le.1 hdiff).1
  have h3 : lam / (2 * S.card) * ((∑ a ∈ S, |v a|) ^ 2) ≤ lam / 2 * ∑ a ∈ S, v a ^ 2 := by
    calc lam / (2 * S.card) * ((∑ a ∈ S, |v a|) ^ 2)
        ≤ lam / (2 * S.card) * (S.card * ∑ a ∈ S, v a ^ 2) :=
          mul_le_mul_of_nonneg_left hsq (by positivity)
      _ = lam / 2 * ∑ a ∈ S, v a ^ 2 := by field_simp
  linarith

end TensorEngine.BorelFeedback

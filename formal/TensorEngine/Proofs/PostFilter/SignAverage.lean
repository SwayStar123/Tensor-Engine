/- P116 (10): averaging G = (±1 signs) ∘ M over all independent sign patterns, E_signs[G_ij (G Gᵀ G)_ij] =
   M_ij² (|row_i|² + |col_j|² - M_ij²) ≤ M_ij² ‖M‖_F². A term is constant, or odd in one sign (the edge (i, k), k ≠ j,
   l ≠ i, appears once), whose flip is a bijection negating it. -/
import Mathlib.Algebra.BigOperators.Ring.Finset
import Mathlib.Analysis.SpecialFunctions.Pow.NNReal
import Mathlib.Analysis.SpecialFunctions.Sqrt
import Mathlib.Algebra.BigOperators.Fin
import Mathlib.Data.Fintype.Pi

namespace TensorEngine.PostFilter

open Finset

variable {m n : ℕ}

/-- The matrix with signs e applied to M. -/
def signed (M : Fin m → Fin n → ℝ) (e : Fin m → Fin n → Bool) (p : Fin m) (q : Fin n) : ℝ :=
  (if e p q then 1 else -1) * M p q

lemma signed_sq (M : Fin m → Fin n → ℝ) (e : Fin m → Fin n → Bool) (p q) : signed M e p q ^ 2 = M p q ^ 2 := by
  unfold signed
  split_ifs <;> ring

/-- Flipping one sign. -/
def flip (i : Fin m) (k : Fin n) (e : Fin m → Fin n → Bool) : Fin m → Fin n → Bool :=
  Function.update e i (Function.update (e i) k (!e i k))

lemma flip_involutive (i : Fin m) (k : Fin n) : Function.Involutive (flip i k) := by
  intro e
  funext p q
  unfold flip
  by_cases hp : p = i
  · subst hp
    by_cases hq : q = k
    · subst hq
      simp
    · simp
  · simp [hp]

lemma sum_flip_neg (i : Fin m) (k : Fin n) (F : (Fin m → Fin n → Bool) → ℝ)
    (hF : ∀ e, F (flip i k e) = -F e) : ∑ e, F e = 0 := by
  have h := Equiv.sum_comp (flip_involutive i k).toPerm F
  simp only [Function.Involutive.coe_toPerm, hF, Finset.sum_neg_distrib] at h
  linarith

lemma sum_cycle (M : Fin m → Fin n → ℝ) (i : Fin m) (j : Fin n) (l : Fin m) (k : Fin n) :
    ∑ e : Fin m → Fin n → Bool, signed M e i j * (signed M e i k * signed M e l k * signed M e l j)
      = 2 ^ (m * n) * (if k = j then M i j ^ 2 * M l j ^ 2 else if l = i then M i j ^ 2 * M i k ^ 2 else 0) := by
  by_cases hk : k = j
  · subst hk
    have : ∀ e : Fin m → Fin n → Bool, signed M e i k * (signed M e i k * signed M e l k * signed M e l k)
        = M i k ^ 2 * M l k ^ 2 := fun e => by
      have h1 := signed_sq M e i k
      have h2 := signed_sq M e l k
      calc _ = signed M e i k ^ 2 * signed M e l k ^ 2 := by ring
        _ = _ := by rw [h1, h2]
    simp only [this, Finset.sum_const, Finset.card_univ, Fintype.card_fun, Fintype.card_bool, Fintype.card_fin,
      nsmul_eq_mul, ite_true]
    push_cast
    ring
  · by_cases hl : l = i
    · subst hl
      have : ∀ e : Fin m → Fin n → Bool, signed M e l j * (signed M e l k * signed M e l k * signed M e l j)
          = M l j ^ 2 * M l k ^ 2 := fun e => by
        have h1 := signed_sq M e l j
        have h2 := signed_sq M e l k
        calc _ = signed M e l j ^ 2 * signed M e l k ^ 2 := by ring
          _ = _ := by rw [h1, h2]
      simp only [this, Finset.sum_const, Finset.card_univ, Fintype.card_fun, Fintype.card_bool, Fintype.card_fin,
        nsmul_eq_mul, hk, ite_false, ite_true]
      push_cast
      ring
    · simp only [hk, hl, ite_false, mul_zero]
      refine sum_flip_neg i k _ fun e => ?_
      have e1 : signed M (flip i k e) i j = signed M e i j := by
        unfold signed flip
        simp [Ne.symm hk]
      have e2 : signed M (flip i k e) i k = -signed M e i k := by
        unfold signed flip
        simp
        split_ifs <;> simp_all
      have e3 : signed M (flip i k e) l k = signed M e l k := by
        unfold signed flip
        simp [hl]
      have e4 : signed M (flip i k e) l j = signed M e l j := by
        unfold signed flip
        simp [hl]
      rw [e1, e2, e3, e4]
      ring

lemma card_signs : ∑ e : Fin m → Fin n → Bool, (1 : ℝ) = 2 ^ (m * n) := by
  simp only [Finset.sum_const, Finset.card_univ, Fintype.card_fun, Fintype.card_bool, Fintype.card_fin, nsmul_eq_mul,
    mul_one]
  push_cast
  rw [← pow_mul, mul_comm]

/-- The sign average of G_ij (G Gᵀ G)_ij. -/
lemma sum_cubic (M : Fin m → Fin n → ℝ) (i : Fin m) (j : Fin n) :
    ∑ e : Fin m → Fin n → Bool, signed M e i j * ∑ l, ∑ k, signed M e i k * signed M e l k * signed M e l j
      = 2 ^ (m * n) * (M i j ^ 2 * (∑ k, M i k ^ 2 + ∑ l, M l j ^ 2 - M i j ^ 2)) := by
  have hc : ∀ l : Fin m, ∑ k, (if k = j then M i j ^ 2 * M l j ^ 2 else if l = i then M i j ^ 2 * M i k ^ 2 else 0)
      = M i j ^ 2 * M l j ^ 2 + (if l = i then M i j ^ 2 * (∑ k, M i k ^ 2 - M i j ^ 2) else 0) := by
    intro l
    rw [← Finset.add_sum_erase _ _ (mem_univ j)]
    simp only [ite_true]
    congr 1
    have : ∀ k ∈ (univ : Finset (Fin n)).erase j,
        (if k = j then M i j ^ 2 * M l j ^ 2 else if l = i then M i j ^ 2 * M i k ^ 2 else 0)
          = if l = i then M i j ^ 2 * M i k ^ 2 else 0 := fun k hk => by
      simp only [Finset.ne_of_mem_erase hk, ite_false]
    rw [Finset.sum_congr rfl this]
    by_cases hl : l = i
    · simp only [hl, ite_true]
      rw [← Finset.mul_sum, Finset.sum_erase_eq_sub (mem_univ j)]
    · simp [hl]
  calc ∑ e : Fin m → Fin n → Bool, signed M e i j * ∑ l, ∑ k, signed M e i k * signed M e l k * signed M e l j
      = ∑ e : Fin m → Fin n → Bool, ∑ l, ∑ k, signed M e i j * (signed M e i k * signed M e l k * signed M e l j) := by
        simp only [Finset.mul_sum]
    _ = ∑ l, ∑ e : Fin m → Fin n → Bool, ∑ k, signed M e i j * (signed M e i k * signed M e l k * signed M e l j) :=
        Finset.sum_comm
    _ = ∑ l, ∑ k, ∑ e : Fin m → Fin n → Bool, signed M e i j * (signed M e i k * signed M e l k * signed M e l j) :=
        Finset.sum_congr rfl fun l _ => Finset.sum_comm
    _ = ∑ l, ∑ k, 2 ^ (m * n) * (if k = j then M i j ^ 2 * M l j ^ 2 else if l = i then M i j ^ 2 * M i k ^ 2 else 0) := by
        simp only [sum_cycle]
    _ = _ := by
        simp only [← Finset.mul_sum, hc, Finset.sum_add_distrib]
        rw [Finset.sum_ite_eq' (univ : Finset (Fin m)) i]
        simp only [mem_univ, ite_true]
        ring

/-- The row and column of (i, j) carry at most the whole squared norm. -/
lemma row_col_le (M : Fin m → Fin n → ℝ) (i : Fin m) (j : Fin n) :
    ∑ k, M i k ^ 2 + ∑ l, M l j ^ 2 - M i j ^ 2 ≤ ∑ p, ∑ q, M p q ^ 2 := by
  have h1 : ∀ p : Fin m, (if p = i then ∑ q, M p q ^ 2 else M p j ^ 2) ≤ ∑ q, M p q ^ 2 := fun p => by
    split_ifs
    · exact le_rfl
    · exact Finset.single_le_sum (f := fun q => M p q ^ 2) (fun _ _ => sq_nonneg _) (mem_univ j)
  have h2 := Finset.sum_le_sum fun p (_ : p ∈ (univ : Finset (Fin m))) => h1 p
  have h3 : ∑ p, (if p = i then ∑ q, M p q ^ 2 else M p j ^ 2)
      = ∑ k, M i k ^ 2 + ∑ l, M l j ^ 2 - M i j ^ 2 := by
    have : ∀ p : Fin m, (if p = i then ∑ q, M p q ^ 2 else M p j ^ 2)
        = M p j ^ 2 + (if p = i then ∑ q, M i q ^ 2 - M i j ^ 2 else 0) := fun p => by
      by_cases hp : p = i
      · subst hp
        simp
      · simp [hp]
    simp only [this, Finset.sum_add_distrib, Finset.sum_ite_eq', mem_univ, ite_true]
    ring
  linarith

/-- P116 (10), conditional on the magnitudes: the sign average of G_ij Ψ_ε(G)_ij is at least (a - b) M_ij² / (R + ε). -/
lemma cubic_step_average (M : Fin m → Fin n → ℝ) (i : Fin m) (j : Fin n) (a b ε : ℝ) (hb : 0 ≤ b) (hε : 0 ≤ ε)
    (hR : 0 < Real.sqrt (∑ p, ∑ q, M p q ^ 2) + ε) :
    (a - b) * M i j ^ 2 / (Real.sqrt (∑ p, ∑ q, M p q ^ 2) + ε)
      ≤ (∑ e : Fin m → Fin n → Bool, signed M e i j * (a * signed M e i j / (Real.sqrt (∑ p, ∑ q, M p q ^ 2) + ε)
          - b * (∑ l, ∑ k, signed M e i k * signed M e l k * signed M e l j) / (Real.sqrt (∑ p, ∑ q, M p q ^ 2) + ε) ^ 3))
        / 2 ^ (m * n) := by
  set R := Real.sqrt (∑ p, ∑ q, M p q ^ 2) with hRdef
  have hR0 : 0 ≤ R := Real.sqrt_nonneg _
  have hR2 : R ^ 2 = ∑ p, ∑ q, M p q ^ 2 := Real.sq_sqrt (Finset.sum_nonneg fun _ _ => Finset.sum_nonneg fun _ _ => sq_nonneg _)
  set s := R + ε with hs
  have hpow : (0 : ℝ) < 2 ^ (m * n) := by positivity
  have hsum : ∑ e : Fin m → Fin n → Bool, signed M e i j * (a * signed M e i j / s
      - b * (∑ l, ∑ k, signed M e i k * signed M e l k * signed M e l j) / s ^ 3)
      = 2 ^ (m * n) * (a * M i j ^ 2 / s)
        - b / s ^ 3 * (2 ^ (m * n) * (M i j ^ 2 * (∑ k, M i k ^ 2 + ∑ l, M l j ^ 2 - M i j ^ 2))) := by
    rw [← sum_cubic]
    have : ∀ e : Fin m → Fin n → Bool, signed M e i j * (a * signed M e i j / s
        - b * (∑ l, ∑ k, signed M e i k * signed M e l k * signed M e l j) / s ^ 3)
        = a / s * M i j ^ 2 - b / s ^ 3 * (signed M e i j * ∑ l, ∑ k, signed M e i k * signed M e l k * signed M e l j) :=
      fun e => by
        have h := signed_sq M e i j
        calc _ = a / s * signed M e i j ^ 2
              - b / s ^ 3 * (signed M e i j * ∑ l, ∑ k, signed M e i k * signed M e l k * signed M e l j) := by ring
          _ = _ := by rw [h]
    simp only [this, Finset.sum_sub_distrib, ← Finset.mul_sum, Finset.sum_const, Finset.card_univ, Fintype.card_fun,
      Fintype.card_bool, Fintype.card_fin, nsmul_eq_mul]
    push_cast
    rw [← pow_mul, mul_comm n m]
    ring
  rw [hsum, le_div_iff₀ hpow]
  have hX := row_col_le M i j
  rw [← hR2] at hX
  have hs2 : R ^ 2 ≤ s ^ 2 := by nlinarith
  have hs3 : 0 < s ^ 3 := by positivity
  have hsq : 0 ≤ M i j ^ 2 := sq_nonneg _
  have key : b * (M i j ^ 2 * (∑ k, M i k ^ 2 + ∑ l, M l j ^ 2 - M i j ^ 2)) / s ^ 3 ≤ b * M i j ^ 2 / s := by
    rw [div_le_div_iff₀ hs3 hR]
    have h1 : M i j ^ 2 * (∑ k, M i k ^ 2 + ∑ l, M l j ^ 2 - M i j ^ 2) ≤ M i j ^ 2 * s ^ 2 :=
      mul_le_mul_of_nonneg_left (hX.trans hs2) hsq
    nlinarith [mul_le_mul_of_nonneg_left h1 hb, mul_nonneg hb hsq, pow_pos hR 2]
  have e1 : b / s ^ 3 * (2 ^ (m * n) * (M i j ^ 2 * (∑ k, M i k ^ 2 + ∑ l, M l j ^ 2 - M i j ^ 2)))
      = 2 ^ (m * n) * (b * (M i j ^ 2 * (∑ k, M i k ^ 2 + ∑ l, M l j ^ 2 - M i j ^ 2)) / s ^ 3) := by ring
  have e2 : (a - b) * M i j ^ 2 / s = a * M i j ^ 2 / s - b * M i j ^ 2 / s := by ring
  rw [e1, e2]
  nlinarith [mul_le_mul_of_nonneg_left key hpow.le]

end TensorEngine.PostFilter

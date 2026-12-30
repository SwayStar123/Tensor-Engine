import Mathlib.Algebra.BigOperators.Field
import Mathlib.Algebra.Order.Archimedean.Real.Basic
import Mathlib.Algebra.Order.BigOperators.Group.Finset
/-! Abstract total-variation estimates used by the Sinkhorn sensitivity proof. -/

namespace TensorEngine.SinkhornSensitivity

open scoped BigOperators

/-- A cross-ratio bound controls total variation of positive probability vectors. -/
theorem crossRatio_tv {n : ℕ} (p q : Fin n → ℝ) (R : ℝ) (hR : 1 ≤ R)
    (hp : ∀ j, 0 < p j) (hq : ∀ j, 0 < q j) (hps : ∑ j, p j = 1)
    (hqs : ∑ j, q j = 1)
    (hcr : ∀ j k, p j * q k ≤ R ^ 2 * (q j * p k)) :
    ∑ j, max (p j - q j) 0 ≤ (R - 1) / (R + 1) := by
  classical
  let S : Finset (Fin n) := Finset.univ.filter fun j ↦ q j < p j
  let P := ∑ j ∈ S, p j
  let Q := ∑ j ∈ S, q j
  let d := P - Q
  have hmax : ∑ j, max (p j - q j) 0 = d := by
    rw [show (∑ j, max (p j - q j) 0) = ∑ j ∈ S, (p j - q j) by
      simp only [S, Finset.sum_filter]
      apply Finset.sum_congr rfl
      intro j _
      by_cases hj : q j < p j
      · simp [hj, max_eq_left (sub_nonneg.mpr hj.le)]
      · simp [hj, max_eq_right (sub_nonpos.mpr (le_of_not_gt hj))]]
    simp [d, P, Q, Finset.sum_sub_distrib]
  have hP0 : 0 ≤ P := Finset.sum_nonneg fun j _ ↦ (hp j).le
  have hQ0 : 0 ≤ Q := Finset.sum_nonneg fun j _ ↦ (hq j).le
  have hP1 : P ≤ 1 := by
    rw [← hps]
    exact Finset.sum_le_sum_of_subset_of_nonneg (Finset.subset_univ S)
      (fun j _ _ ↦ (hp j).le)
  have hQ1 : Q ≤ 1 := by
    rw [← hqs]
    exact Finset.sum_le_sum_of_subset_of_nonneg (Finset.subset_univ S)
      (fun j _ _ ↦ (hq j).le)
  have hd0 : 0 ≤ d := by rw [← hmax]; exact Finset.sum_nonneg fun _ _ ↦ le_max_right _ _
  have hagg : P * (1 - Q) ≤ R ^ 2 * (Q * (1 - P)) := by
    have H := Finset.sum_le_sum fun j (hj : j ∈ S) ↦
      Finset.sum_le_sum fun k (hk : k ∈ Sᶜ) ↦ hcr j k
    have H' : (∑ j ∈ S, p j) * (∑ k ∈ Sᶜ, q k) ≤
        R ^ 2 * ((∑ j ∈ S, q j) * (∑ k ∈ Sᶜ, p k)) := by
      calc
        _ = ∑ j ∈ S, ∑ k ∈ Sᶜ, p j * q k := by
          rw [Finset.sum_mul]; apply Finset.sum_congr rfl; intro j _; rw [Finset.mul_sum]
        _ ≤ _ := H
        _ = _ := by
          simp only [mul_assoc, ← Finset.mul_sum, ← Finset.sum_mul]
    have hpcomp : ∑ k ∈ Sᶜ, p k = 1 - P := by
      have := Finset.sum_compl_add_sum S p
      rw [hps] at this
      dsimp [P]
      linarith
    have hqcomp : ∑ k ∈ Sᶜ, q k = 1 - Q := by
      have := Finset.sum_compl_add_sum S q
      rw [hqs] at this
      dsimp [Q]
      linarith
    simpa [P, Q, hpcomp, hqcomp, mul_assoc] using H'
  have hB : 4 * (Q * (1 - P)) ≤ (1 - d) ^ 2 := by
    have hsquare : 0 ≤ (Q - (1 - P)) ^ 2 := sq_nonneg _
    dsimp [d]
    nlinarith
  have hsq : (1 + d) ^ 2 ≤ (R * (1 - d)) ^ 2 := by
    have hR0 : 0 ≤ R := le_trans (by norm_num) hR
    have hB0 : 0 ≤ Q * (1 - P) := mul_nonneg hQ0 (sub_nonneg.mpr hP1)
    have hdB : d ≤ (R ^ 2 - 1) * (Q * (1 - P)) := by
      dsimp [d]
      nlinarith [hagg]
    have hcoef : 0 ≤ R ^ 2 - 1 := by nlinarith [sq_nonneg (R - 1)]
    have h4 : 4 * d ≤ (R ^ 2 - 1) * (1 - d) ^ 2 := calc
      _ ≤ (R ^ 2 - 1) * (4 * (Q * (1 - P))) := by nlinarith [hdB]
      _ ≤ _ := mul_le_mul_of_nonneg_left hB hcoef
    nlinarith
  have hlin : 1 + d ≤ R * (1 - d) := by
    have hl : 0 ≤ 1 + d := by linarith
    have hr : 0 ≤ R * (1 - d) := mul_nonneg (le_trans (by norm_num) hR) (by
      dsimp [d]; linarith)
    nlinarith
  rw [hmax]
  apply (le_div_iff₀ (by linarith : 0 < R + 1)).2
  nlinarith

/-- Row conditionals inherit the cross-ratio total-variation bound. -/
theorem rowConditional_tv {n : ℕ} (X : Fin n → Fin n → ℝ)
    (hX : ∀ i j, 0 < X i j) (R : ℝ) (hR : 1 ≤ R)
    (hcr : ∀ i k j l, X i j * X k l ≤ R ^ 2 * (X i l * X k j)) :
    ∀ i k, ∑ j, max (X i j / ∑ l, X i l - X k j / ∑ l, X k l) 0 ≤
      (R - 1) / (R + 1) := by
  intro i k
  have hi : 0 < ∑ l, X i l := Finset.sum_pos (fun _ _ ↦ hX _ _) ⟨i, Finset.mem_univ _⟩
  have hk : 0 < ∑ l, X k l := Finset.sum_pos (fun _ _ ↦ hX _ _) ⟨k, Finset.mem_univ _⟩
  apply crossRatio_tv _ _ R hR
  · exact fun j ↦ div_pos (hX _ _) hi
  · exact fun j ↦ div_pos (hX _ _) hk
  · rw [← Finset.sum_div, div_self (ne_of_gt hi)]
  · rw [← Finset.sum_div, div_self (ne_of_gt hk)]
  · intro j l
    field_simp
    nlinarith [hcr i k j l]

/-- Column conditionals inherit the cross-ratio total-variation bound. -/
theorem colConditional_tv {n : ℕ} (X : Fin n → Fin n → ℝ)
    (hX : ∀ i j, 0 < X i j) (R : ℝ) (hR : 1 ≤ R)
    (hcr : ∀ i k j l, X i j * X k l ≤ R ^ 2 * (X i l * X k j)) :
    ∀ j l, ∑ i, max (X i j / ∑ k, X k j - X i l / ∑ k, X k l) 0 ≤
      (R - 1) / (R + 1) := by
  simpa [mul_comm] using rowConditional_tv (fun j i ↦ X i j) (fun _ _ ↦ hX _ _) R hR
    (fun j l i k ↦ by simpa [mul_comm] using hcr i k j l)

end TensorEngine.SinkhornSensitivity

import Mathlib

open Finset

theorem softmax_centered_l1_index {ι : Type*} [Fintype ι] [DecidableEq ι] (A : ι → ℝ)
    (hA0 : ∀ i, 0 ≤ A i) (hA1 : ∑ i, A i = 1) (a : ι) :
    ∑ j, |(if j = a then (1 : ℝ) else 0) - A j| = 2 * (1 - A a) := by
  have hAa : A a ≤ 1 := hA1 ▸ Finset.single_le_sum (f := A) (fun j _ => hA0 j) (Finset.mem_univ a)
  have h : ∀ j, |(if j = a then (1 : ℝ) else 0) - A j| =
      A j + (if j = a then 1 - 2 * A a else 0) := by
    intro j
    by_cases hj : j = a
    · subst hj
      rw [if_pos rfl, if_pos rfl, abs_of_nonneg (by linarith)]
      ring
    · rw [if_neg hj, if_neg hj, zero_sub, abs_neg, abs_of_nonneg (hA0 j)]
      ring
  simp_rw [h]
  rw [Finset.sum_add_distrib, hA1, Finset.sum_ite_eq' Finset.univ a, if_pos (Finset.mem_univ a)]
  ring

theorem softmax_centered_l1_variance {ι : Type*} [Fintype ι] (A t : ι → ℝ) (c : ℝ)
    (hA0 : ∀ i, 0 ≤ A i) (hA1 : ∑ i, A i = 1) (hc : ∀ j, |t j| ≤ c) :
    ∑ j, A j * |t j - ∑ i, A i * t i| ≤
        Real.sqrt (∑ j, A j * t j ^ 2 - (∑ i, A i * t i) ^ 2) ∧
      Real.sqrt (∑ j, A j * t j ^ 2 - (∑ i, A i * t i) ^ 2) ≤ c := by
  set m := ∑ i, A i * t i with hm
  have hvar : ∑ j, A j * (t j - m) ^ 2 = ∑ j, A j * t j ^ 2 - m ^ 2 := by
    have : ∀ j, A j * (t j - m) ^ 2 = A j * t j ^ 2 - 2 * m * (A j * t j) + m ^ 2 * A j := by
      intro j; ring
    simp_rw [this]
    rw [Finset.sum_add_distrib, Finset.sum_sub_distrib, ← Finset.mul_sum, ← Finset.mul_sum, ← hm,
      hA1]
    ring
  constructor
  · have cs := Real.sum_mul_le_sqrt_mul_sqrt (Finset.univ : Finset ι)
      (fun j => Real.sqrt (A j)) (fun j => Real.sqrt (A j) * |t j - m|)
    have e0 : ∀ j, Real.sqrt (A j) * (Real.sqrt (A j) * |t j - m|) = A j * |t j - m| := by
      intro j
      rw [← mul_assoc, Real.mul_self_sqrt (hA0 j)]
    have e1 : ∑ j, Real.sqrt (A j) ^ 2 = 1 := by
      simp_rw [Real.sq_sqrt (hA0 _)]; exact hA1
    have e2 : ∑ j, (Real.sqrt (A j) * |t j - m|) ^ 2 = ∑ j, A j * (t j - m) ^ 2 := by
      refine Finset.sum_congr rfl fun j _ => ?_
      rw [mul_pow, Real.sq_sqrt (hA0 j), sq_abs]
    simp_rw [e0] at cs
    rw [e1, e2, hvar] at cs
    simpa using cs
  · have hc0 : 0 ≤ c := by
      obtain ⟨j⟩ : Nonempty ι := by
        by_contra h
        rw [not_nonempty_iff] at h
        simp at hA1
      exact (abs_nonneg _).trans (hc j)
    apply Real.sqrt_le_iff.2
    refine ⟨hc0, ?_⟩
    have : ∑ j, A j * t j ^ 2 ≤ ∑ j, A j * c ^ 2 := by
      refine Finset.sum_le_sum fun j _ => ?_
      apply mul_le_mul_of_nonneg_left _ (hA0 j)
      exact sq_le_sq' (abs_le.1 (hc j)).1 (abs_le.1 (hc j)).2
    rw [← Finset.sum_mul, hA1, one_mul] at this
    nlinarith [sq_nonneg m]

#print axioms softmax_centered_l1_index
#print axioms softmax_centered_l1_variance

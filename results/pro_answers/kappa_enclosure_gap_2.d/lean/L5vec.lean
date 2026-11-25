import Mathlib

open Finset

theorem softmax_centered_l1_variance_vec {ι E : Type*} [Fintype ι] [NormedAddCommGroup E]
    [InnerProductSpace ℝ E] (A : ι → ℝ) (t : ι → E) (c : ℝ)
    (hA0 : ∀ i, 0 ≤ A i) (hA1 : ∑ i, A i = 1) (hc : ∀ j, ‖t j‖ ≤ c) :
    ∑ j, A j * ‖t j - ∑ i, A i • t i‖ ≤
        Real.sqrt (∑ j, A j * ‖t j‖ ^ 2 - ‖∑ i, A i • t i‖ ^ 2) ∧
      Real.sqrt (∑ j, A j * ‖t j‖ ^ 2 - ‖∑ i, A i • t i‖ ^ 2) ≤ c := by
  set m : E := ∑ i, A i • t i with hm
  have hmm : ∑ j, A j * inner ℝ (t j) m = ‖m‖ ^ 2 := by
    have : ∑ j, A j * inner ℝ (t j) m = inner ℝ m m := by
      rw [hm, sum_inner]
      refine Finset.sum_congr rfl fun j _ => ?_
      rw [inner_smul_left, real_inner_comm]
      simp
    rw [this, real_inner_self_eq_norm_sq]
  have hvar : ∑ j, A j * ‖t j - m‖ ^ 2 = ∑ j, A j * ‖t j‖ ^ 2 - ‖m‖ ^ 2 := by
    have : ∀ j, A j * ‖t j - m‖ ^ 2 =
        A j * ‖t j‖ ^ 2 - 2 * (A j * inner ℝ (t j) m) + ‖m‖ ^ 2 * A j := by
      intro j
      rw [norm_sub_sq_real]
      ring
    simp_rw [this]
    rw [Finset.sum_add_distrib, Finset.sum_sub_distrib, ← Finset.mul_sum, ← Finset.mul_sum, hmm,
      hA1]
    ring
  constructor
  · have cs := Real.sum_mul_le_sqrt_mul_sqrt (Finset.univ : Finset ι)
      (fun j => Real.sqrt (A j)) (fun j => Real.sqrt (A j) * ‖t j - m‖)
    have e0 : ∀ j, Real.sqrt (A j) * (Real.sqrt (A j) * ‖t j - m‖) = A j * ‖t j - m‖ := by
      intro j
      rw [← mul_assoc, Real.mul_self_sqrt (hA0 j)]
    have e1 : ∑ j, Real.sqrt (A j) ^ 2 = 1 := by
      simp_rw [Real.sq_sqrt (hA0 _)]; exact hA1
    have e2 : ∑ j, (Real.sqrt (A j) * ‖t j - m‖) ^ 2 = ∑ j, A j * ‖t j - m‖ ^ 2 := by
      refine Finset.sum_congr rfl fun j _ => ?_
      rw [mul_pow, Real.sq_sqrt (hA0 j)]
    simp_rw [e0] at cs
    rw [e1, e2, hvar] at cs
    simpa using cs
  · have hc0 : 0 ≤ c := by
      obtain ⟨j⟩ : Nonempty ι := by
        by_contra h
        rw [not_nonempty_iff] at h
        simp at hA1
      exact (norm_nonneg _).trans (hc j)
    apply Real.sqrt_le_iff.2
    refine ⟨hc0, ?_⟩
    have : ∑ j, A j * ‖t j‖ ^ 2 ≤ ∑ j, A j * c ^ 2 := by
      refine Finset.sum_le_sum fun j _ => ?_
      exact mul_le_mul_of_nonneg_left (pow_le_pow_left₀ (norm_nonneg _) (hc j) 2) (hA0 j)
    rw [← Finset.sum_mul, hA1, one_mul] at this
    nlinarith [sq_nonneg ‖m‖]

#print axioms softmax_centered_l1_variance_vec

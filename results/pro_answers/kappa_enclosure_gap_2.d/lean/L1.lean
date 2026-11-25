import Mathlib

open Finset

theorem chisq_transfer_finite {ι : Type*} [Fintype ι] (p q z : ι → ℝ)
    (hp : ∀ i, 0 < p i) (hq : ∀ i, 0 ≤ q i) (hz : ∀ i, 0 ≤ z i) :
    ∑ i, q i * z i ≤ ∑ i, p i * z i +
      Real.sqrt (∑ i, (q i - p i) ^ 2 / p i) * Real.sqrt (∑ i, p i * z i ^ 2) := by
  have key : ∑ i, q i * z i - ∑ i, p i * z i =
      ∑ i, ((q i - p i) / Real.sqrt (p i)) * (Real.sqrt (p i) * z i) := by
    rw [← Finset.sum_sub_distrib]
    refine Finset.sum_congr rfl fun i _ => ?_
    have h := Real.sqrt_pos.2 (hp i)
    field_simp
  have cs := Real.sum_mul_le_sqrt_mul_sqrt (Finset.univ : Finset ι)
    (fun i => (q i - p i) / Real.sqrt (p i)) (fun i => Real.sqrt (p i) * z i)
  have e1 : ∑ i, ((q i - p i) / Real.sqrt (p i)) ^ 2 = ∑ i, (q i - p i) ^ 2 / p i := by
    refine Finset.sum_congr rfl fun i _ => ?_
    rw [div_pow, Real.sq_sqrt (hp i).le]
  have e2 : ∑ i, (Real.sqrt (p i) * z i) ^ 2 = ∑ i, p i * z i ^ 2 := by
    refine Finset.sum_congr rfl fun i _ => ?_
    rw [mul_pow, Real.sq_sqrt (hp i).le]
  rw [e1, e2] at cs
  linarith

#print axioms chisq_transfer_finite

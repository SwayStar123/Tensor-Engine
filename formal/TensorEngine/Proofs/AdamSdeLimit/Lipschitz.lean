/- The Adam step's denominator moves by at most |r| along x + r𝟙 (`claims/adam_sde_limit.py`, `TwoPoint.lean`):
   √(Σ c (x + r)²) ≤ √(Σ c x²) + |r| (Minkowski in the c-weighted norm), for c ≥ 0 with unit sum. -/
import TensorEngine.Proofs.AdamSde.Response

namespace TensorEngine.AdamSdeLimit

open AdamSde

variable {n : ℕ}

/-- √(Σ c (r + x)²) ≤ √(Σ c x²) + |r| for a nonnegative unit-sum row c. -/
lemma sqrt_shift_le {c : Fin n → ℝ} (hc0 : ∀ k, 0 ≤ c k) (hc : ∑ k, c k = 1) (x : Fin n → ℝ) (r : ℝ) :
    Real.sqrt (∑ k, c k * (r + x k) ^ 2) ≤ Real.sqrt (∑ k, c k * x k ^ 2) + |r| := by
  set A := ∑ k, c k * x k ^ 2
  set C := ∑ k, c k * x k
  have hA : 0 ≤ A := Finset.sum_nonneg fun k _ => mul_nonneg (hc0 k) (sq_nonneg _)
  have hCA : |C| ≤ Real.sqrt A := Real.abs_le_sqrt (by linarith [sigma_nonneg hc0 hc x])
  have hexp : ∑ k, c k * (r + x k) ^ 2 = A + 2 * r * C + r ^ 2 := by
    simp only [add_comm r]
    rw [sum_c_shift hc x r]
    ring
  rw [hexp, ← Real.sqrt_sq (by positivity : 0 ≤ Real.sqrt A + |r|)]
  refine Real.sqrt_le_sqrt ?_
  have h1 : 2 * r * C ≤ 2 * |r| * Real.sqrt A := by
    have h3 := le_abs_self (r * C)
    rw [abs_mul] at h3
    linarith [mul_le_mul_of_nonneg_left hCA (abs_nonneg r)]
  nlinarith [Real.sq_sqrt hA, sq_abs r]

end TensorEngine.AdamSdeLimit

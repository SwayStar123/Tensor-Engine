/- The Adam step along x + r𝟙 is Lipschitz in r with a slope set by m = Σ a x (`claims/adam_sde_limit.py`):
   √(Σ c (x + r)²) moves by at most |r| (Minkowski in the c-weighted norm), so
   |u(r) − u(0)| ≤ |r| (1/e + |m|/e²) pathwise, for any rows with unit sums and c ≥ 0 (no Λ, no β condition). -/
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

/-- |u(r) − u(0)| ≤ |r| (1/e + |Σ a x|/e²) for the step u(r) = Σ a (r + x) / (√(Σ c (r + x)²) + e). -/
lemma step_shift_sub_le {a c : Fin n → ℝ} (ha : ∑ k, a k = 1) (hc0 : ∀ k, 0 ≤ c k) (hc : ∑ k, c k = 1) {e : ℝ}
    (he : 0 < e) (x : Fin n → ℝ) (r : ℝ) :
    |(∑ k, a k * (r + x k)) / (Real.sqrt (∑ k, c k * (r + x k) ^ 2) + e) -
        (∑ k, a k * x k) / (Real.sqrt (∑ k, c k * x k ^ 2) + e)| ≤
      |r| * (1 / e + |∑ k, a k * x k| / e ^ 2) := by
  set m := ∑ k, a k * x k
  set qr := Real.sqrt (∑ k, c k * (r + x k) ^ 2)
  set q0 := Real.sqrt (∑ k, c k * x k ^ 2)
  have hm : ∑ k, a k * (r + x k) = m + r := by
    simp only [add_comm r]
    exact sum_a_shift ha x r
  have hqr : 0 ≤ qr := Real.sqrt_nonneg _
  have hq0 : 0 ≤ q0 := Real.sqrt_nonneg _
  have h1 : qr ≤ q0 + |r| := sqrt_shift_le hc0 hc x r
  have h2 : q0 ≤ qr + |r| := by
    have := sqrt_shift_le hc0 hc (fun k => r + x k) (-r)
    simp only [neg_add_cancel_left, abs_neg] at this
    exact this
  have hd : |q0 - qr| ≤ |r| := abs_sub_le_iff.2 ⟨by linarith, by linarith⟩
  have hsplit : (m + r) / (qr + e) - m / (q0 + e) = r / (qr + e) + m * (q0 - qr) / ((qr + e) * (q0 + e)) := by
    field_simp
    ring
  rw [hm, hsplit]
  refine (abs_add_le _ _).trans ?_
  have e1 : |r / (qr + e)| ≤ |r| / e := by
    rw [abs_div, abs_of_pos (by positivity : 0 < qr + e)]
    exact div_le_div_of_nonneg_left (abs_nonneg r) he (by linarith)
  have e2 : |m * (q0 - qr) / ((qr + e) * (q0 + e))| ≤ |m| * |r| / e ^ 2 := by
    rw [abs_div, abs_mul, abs_of_pos (by positivity : 0 < (qr + e) * (q0 + e)), sq]
    exact div_le_div₀ (by positivity) (mul_le_mul_of_nonneg_left hd (abs_nonneg m)) (by positivity)
      (mul_le_mul (by linarith) (by linarith) he.le (by linarith))
  calc |r / (qr + e)| + |m * (q0 - qr) / ((qr + e) * (q0 + e))| ≤ |r| / e + |m| * |r| / e ^ 2 := add_le_add e1 e2
    _ = |r| * (1 / e + |m| / e ^ 2) := by ring

end TensorEngine.AdamSdeLimit

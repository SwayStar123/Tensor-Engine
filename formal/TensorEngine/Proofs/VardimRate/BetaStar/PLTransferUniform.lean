import TensorEngine.Proofs.Average
import TensorEngine.Proofs.VardimRate.BetaStar.MomentError
import TensorEngine.Proofs.VardimReal.Propagate

open Finset
open scoped InnerProductSpace

noncomputable section

namespace TensorEngine.VardimReal.BetaStar

/-- The normalized L¹ row norm is bounded by the Euclidean RMS. -/
theorem lpAvg_one_le_rms {N : ℕ} (hN : 0 < N) (f : Fin N → ℝ) :
    lpAvg 1 f ≤ ‖(WithLp.toLp 2 f : EuclideanSpace ℝ (Fin N))‖/Real.sqrt (N:ℝ) := by
  have hn : (0:ℝ) < N := by exact_mod_cast hN
  simp only [lpAvg, Nat.cast_one, div_self one_ne_zero, Real.rpow_one, pow_one]
  refine (div_le_div_of_nonneg_right (sum_abs_le_sqrt_mul_norm (WithLp.toLp 2 f)) hn.le).trans_eq ?_
  rw [div_eq_div_iff hn.ne' (Real.sqrt_pos.mpr hn).ne']
  rw [mul_right_comm, ← sq, Real.sq_sqrt hn.le, mul_comm]

/-- An Lᵣ-bounded readout and Lᵣ-small errors have a uniformly small average gap. -/
theorem pl_average_uniform {N d q : ℕ} (hN : 0 < N) {L M δ : ℝ} (hL : 0 ≤ L)
    (hM : 0 ≤ M) (hδ : 0 ≤ δ) (hδ₁ : δ ≤ 1)
    {f : (Fin d → ℝ) → ℝ} (hf : Limits.PseudoLipschitz f L q) (g r : Fin N → Fin d → ℝ)
    (hg : ∀ j, lpAvg (q+1) (fun i => g i j) ≤ M)
    (hr : ∀ j, lpAvg (q+1) (fun i => r i j) ≤ δ) :
    |(∑ i, f (g i+r i))/N-(∑ i, f (g i))/N| ≤
      ((6:ℝ)^q * L * d * (1 + d*M^q+d))*δ := by
  have hn : 0 ≤ (N:ℝ) := Nat.cast_nonneg _
  have hG : (∑ j, (lpAvg (q+1) (fun i => g i j))^q) ≤ d*M^q := by
    calc
      _ ≤ ∑ _ : Fin d, M^q := sum_le_sum fun j _ => pow_le_pow_left₀
        (Real.rpow_nonneg (by positivity) _) (hg j) _
      _ = _ := by simp
  have hR : (∑ j, (lpAvg (q+1) (fun i => r i j))^q) ≤ d := by
    calc
      _ ≤ ∑ _ : Fin d, (1:ℝ) := sum_le_sum fun j _ => by
        have h : 0 ≤ lpAvg (q+1) (fun i => r i j) := Real.rpow_nonneg (by positivity) _
        simpa only [one_pow] using pow_le_pow_left₀ h ((hr j).trans hδ₁) q
      _ = _ := by simp
  have hD : (∑ j, lpAvg (q+1) (fun i => r i j)) ≤ d*δ := by
    calc
      _ ≤ ∑ _ : Fin d, δ := sum_le_sum fun j _ => hr j
      _ = _ := by simp
  calc
    _ ≤ ((∑ i, |f (g i+r i)-f (g i)|)/N) := abs_avg_sub_le (fun _ => le_rfl)
    _ ≤ _ := pl_average_error hN q L hL f hf g r
    _ ≤ (6:ℝ)^q*L*((d:ℝ)*δ)*(1+d*M^q+d) := by
      apply mul_le_mul
      · exact mul_le_mul_of_nonneg_left hD (by positivity)
      · linarith only [hG,hR]
      · have hB (x : Fin N → ℝ) : 0 ≤ lpAvg (q+1) x := Real.rpow_nonneg (by positivity) _
        exact add_nonneg (add_nonneg zero_le_one (sum_nonneg fun j _ => pow_nonneg (hB _) _))
          (sum_nonneg fun j _ => pow_nonneg (hB _) _)
      · positivity
    _ = _ := by ring

end TensorEngine.VardimReal.BetaStar

-- owner: S-G9
import TensorEngine.Proofs.Limits.Defs

open Finset

noncomputable section

namespace TensorEngine.VardimReal.BetaStar

/-- Normalized finite row L^r norm (with r ≥ 1 at its uses). -/
def lpAvg {N : ℕ} (r : ℕ) (x : Fin N → ℝ) : ℝ :=
  ((∑ i, |x i| ^ r) / N) ^ (1 / (r : ℝ))

/-- Hölder transfer (2.10) at fixed scalar parameters. -/
def MomentTransfer : Prop :=
  ∀ {N d : ℕ}, 0 < N → ∀ (q : ℕ) (L : ℝ), 0 ≤ L →
    ∀ (f : (Fin d → ℝ) → ℝ), Limits.PseudoLipschitz f L q →
    ∀ (g r : Fin N → Fin d → ℝ),
    ((∑ i, |f (g i + r i) - f (g i)|) / N) ≤
      (6 : ℝ) ^ q * L * (∑ j, lpAvg (q+1) (fun i => r i j)) *
      (1 + ∑ j : Fin d, (lpAvg (q+1) (fun i => g i j)) ^ q +
        ∑ j : Fin d, (lpAvg (q+1) (fun i => r i j)) ^ q)

/-- Joint PL row error via normalized Hölder, with the sup-norm weight bounded by 6^q. -/
theorem pl_average_error : MomentTransfer := by
  sorry

/-- Euclidean-to-normalized error conversion used for the nonlinear remainder. -/
theorem lpAvg_le_euclidean {N : ℕ} (x : Fin N → ℝ) (r : ℕ) (hr : 2 ≤ r) :
    lpAvg r x ≤ (N : ℝ) ^ (-(1 / (r : ℝ))) * ‖(WithLp.toLp 2 x : PiLp 2 (fun _ : Fin N => ℝ))‖ := by
  let v : PiLp 2 (fun _ : Fin N => ℝ) := WithLp.toLp 2 x
  have hnorm (i : Fin N) : |x i| ≤ ‖v‖ := by
    simpa only [Real.norm_eq_abs] using PiLp.norm_apply_le v i
  have hv : (∑ i, |x i| ^ 2) = ‖v‖ ^ 2 := by
    simpa only [Real.norm_eq_abs] using (PiLp.norm_sq_eq_of_L2 _ v).symm
  have hp : (∑ i, |x i| ^ r) ≤ ‖v‖ ^ r := by
    calc
      _ = ∑ i, |x i| ^ 2 * |x i| ^ (r-2) := by simp only [← pow_add, Nat.add_sub_of_le hr]
      _ ≤ ∑ i, |x i| ^ 2 * ‖v‖ ^ (r-2) :=
        sum_le_sum fun i _ => mul_le_mul_of_nonneg_left
          (pow_le_pow_left₀ (abs_nonneg _) (hnorm i) _) (by positivity)
      _ = _ := by rw [← sum_mul, hv, ← pow_add, Nat.add_sub_of_le hr]
  unfold lpAvg
  rw [Real.div_rpow (by positivity) (by positivity), Real.rpow_neg (by positivity), div_eq_mul_inv,
    mul_comm _ (((N : ℝ)^(1/(r : ℝ)))⁻¹)]
  apply mul_le_mul_of_nonneg_left _ (by positivity)
  calc
    _ ≤ (‖v‖ ^ r) ^ (1 / (r : ℝ)) := Real.rpow_le_rpow (by positivity) hp (by positivity)
    _ = _ := by rw [one_div, Real.pow_rpow_inv_natCast (norm_nonneg _) (by omega)]

end TensorEngine.VardimReal.BetaStar

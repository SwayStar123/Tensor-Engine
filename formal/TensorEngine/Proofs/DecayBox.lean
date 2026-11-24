/- Proofs of `decay_box` (`tensor_engine/claims/decay.py`): the coupled-decay box, attained, and the horizon and
   fixed-point crossovers. Kept apart from `Proofs/Decay.lean` so that it does not depend on the rules. -/
import TensorEngine.Generated.Decay

namespace TensorEngine
namespace Decay

/-- The decay box: |W_t - a^t W_0| ≤ η U (1 - a^t) / (1 - a) under steps bounded by U. -/
theorem box {F : Type*} [NormedAddCommGroup F] [NormedSpace ℝ F] (a η U : ℝ) (W u : ℕ → F) (ha0 : 0 ≤ a)
    (ha1 : a < 1) (hη : 0 ≤ η) (hu : ∀ t, ‖u t‖ ≤ U) (hW : ∀ t, W (t + 1) = a • W t - η • u t) (t : ℕ) :
    ‖W t - a ^ t • W 0‖ ≤ η * U * (1 - a ^ t) / (1 - a) := by
  have hd : 0 < 1 - a := by linarith
  induction t with
  | zero => simp
  | succ t ih =>
    have hD : W (t + 1) - a ^ (t + 1) • W 0 = a • (W t - a ^ t • W 0) - η • u t := by
      rw [hW t, smul_sub, smul_smul, pow_succ, mul_comm]
      abel
    have hstep : ‖W (t + 1) - a ^ (t + 1) • W 0‖ ≤ a * ‖W t - a ^ t • W 0‖ + η * U := by
      rw [hD]
      refine (norm_sub_le _ _).trans ?_
      rw [norm_smul, norm_smul, Real.norm_of_nonneg ha0, Real.norm_of_nonneg hη]
      gcongr
      exact hu t
    have h := mul_le_mul_of_nonneg_left ih ha0
    calc ‖W (t + 1) - a ^ (t + 1) • W 0‖ ≤ a * (η * U * (1 - a ^ t) / (1 - a)) + η * U := by linarith
      _ = η * U * (1 - a ^ (t + 1)) / (1 - a) := by
        field_simp
        ring

/-- The box is attained: W_0 = 0, u_t = U gives W_t = -η U (1 - a^t) / (1 - a). -/
theorem box_sharp (a η U : ℝ) (ha0 : 0 ≤ a) (ha1 : a < 1) (hη : 0 ≤ η) (hU : 0 ≤ U) :
    ∃ W : ℕ → ℝ, W 0 = 0 ∧ (∀ t, W (t + 1) = a * W t - η * U) ∧
      ∀ t, |W t - a ^ t * W 0| = η * U * (1 - a ^ t) / (1 - a) := by
  have hd : 0 < 1 - a := by linarith
  refine ⟨fun t => -(η * U * (1 - a ^ t) / (1 - a)), by simp, fun t => ?_, fun t => ?_⟩
  · field_simp
    ring
  · have hat : a ^ t ≤ 1 := pow_le_one₀ ha0 ha1.le
    simp only [pow_zero, sub_self, mul_zero, zero_div, neg_zero, sub_zero, abs_neg]
    exact abs_of_nonneg (div_nonneg (mul_nonneg (mul_nonneg hη hU) (by linarith)) hd.le)

/-- The horizon reading's crossover: the retained init q dominates the box term P (1 - q) iff q ≥ P / (1 + P). -/
theorem horizon (P q : ℝ) (hP : 0 < P) (hq0 : 0 < q) (hq1 : q < 1) : P * (1 - q) ≤ q ↔ P / (1 + P) ≤ q := by
  rw [div_le_iff₀ (by linarith)]
  constructor <;> intro h <;> nlinarith

/-- The horizon crossover at P = P₀ r^-ρ, solved for the size ratio r. -/
theorem horizon_ratio (P₀ ρ q r : ℝ) (hP : 0 < P₀) (hρ : 0 < ρ) (hq0 : 0 < q) (hq1 : q < 1) (hr : 0 < r) :
    P₀ * r ^ (-ρ) * (1 - q) ≤ q ↔ (P₀ * (1 - q) / q) ^ (1 / ρ) ≤ r := by
  have hrρ : 0 < r ^ ρ := Real.rpow_pos_of_pos hr ρ
  have h1q : 0 < 1 - q := by linarith
  rw [one_div, Real.rpow_inv_le_iff_of_pos (by positivity) hr.le hρ, Real.rpow_neg hr.le, div_le_iff₀ hq0,
    mul_right_comm, ← div_eq_mul_inv, div_le_iff₀ hrρ, mul_comm (r ^ ρ) q]

/-- The fixed-point horizon c r^-ρ is at least ℓ iff r ≤ (c / ℓ)^(1/ρ). -/
theorem fixed_point (c ℓ ρ r : ℝ) (hc : 0 < c) (hℓ : 0 < ℓ) (hρ : 0 < ρ) (hr : 0 < r) :
    ℓ ≤ c * r ^ (-ρ) ↔ r ≤ (c / ℓ) ^ (1 / ρ) := by
  have hrρ : 0 < r ^ ρ := Real.rpow_pos_of_pos hr ρ
  rw [one_div, Real.le_rpow_inv_iff_of_pos hr.le (by positivity) hρ, Real.rpow_neg hr.le, ← div_eq_mul_inv,
    le_div_iff₀ hrρ, le_div_iff₀ hℓ, mul_comm]

theorem box_identity : decay_box_identity :=
  ⟨fun a η U W u ha0 ha1 hη hu hW t => box a η U W u ha0 ha1 hη hu hW t, box_sharp, horizon, horizon_ratio,
    fixed_point⟩

end Decay
end TensorEngine

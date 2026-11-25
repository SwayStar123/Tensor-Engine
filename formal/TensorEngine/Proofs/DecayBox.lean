/- Proofs of `decay_box` (`tensor_engine/claims/decay.py`): the coupled-decay box, attained, and the horizon edge and
   fixed-point crossovers inverted. Kept apart from `Proofs/Decay.lean` so that it does not depend on the rules. -/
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

/-- The horizon edge at r = 1: (1 - q) / q ≤ wd iff q ≥ 1 / (1 + wd). -/
theorem edge (wd q : ℝ) (hwd : 0 < wd) (hq0 : 0 < q) (hq1 : q < 1) : (1 - q) / q ≤ wd ↔ 1 / (1 + wd) ≤ q := by
  rw [div_le_iff₀ hq0, div_le_iff₀ (by linarith)]
  constructor <;> intro h <;> linarith

/-- The horizon crossover at P = r^-ρ / wd, solved for the size ratio r. -/
theorem horizon_ratio (wd ρ q r : ℝ) (hwd : 0 < wd) (hρ : 0 < ρ) (hq0 : 0 < q) (hq1 : q < 1) (hr : 0 < r) :
    1 / wd * r ^ (-ρ) * (1 - q) ≤ q ↔ ((1 - q) / (q * wd)) ^ (1 / ρ) ≤ r := by
  have hrρ : 0 < r ^ ρ := Real.rpow_pos_of_pos hr ρ
  have hroot : ((1 - q) / (q * wd)) ^ (1 / ρ) ≤ r ↔ (1 - q) / (q * wd) ≤ r ^ ρ := by
    rw [one_div, Real.rpow_inv_le_iff_of_pos (div_nonneg (by linarith) (by positivity)) hr.le hρ]
  have key : 1 / wd * r ^ (-ρ) * (1 - q) = (1 - q) / (wd * r ^ ρ) := by
    rw [Real.rpow_neg hr.le]
    simp only [div_eq_mul_inv, mul_inv]
    ring
  rw [hroot, key, div_le_iff₀ (by positivity), div_le_iff₀ (by positivity)]
  constructor <;> intro h <;> linarith

/-- The fixed-point reading's exact retention (1 - d r^-ρ)^K is at most t iff r^ρ ≤ d / (1 - t^(1/K)). -/
theorem fixed_at (d ρ K t r : ℝ) (hK : 0 < K) (ht0 : 0 < t) (ht1 : t < 1) (hr : 0 < r) (hdr : d * r ^ (-ρ) < 1) :
    (1 - d * r ^ (-ρ)) ^ K ≤ t ↔ r ^ ρ ≤ d / (1 - t ^ (1 / K)) := by
  have hrρ : 0 < r ^ ρ := Real.rpow_pos_of_pos hr ρ
  have hs1 : t ^ (1 / K) < 1 := Real.rpow_lt_one ht0.le ht1 (by positivity)
  have hx : 0 < 1 - d * r ^ (-ρ) := by linarith
  have hroot : (1 - d * r ^ (-ρ)) ^ K ≤ t ↔ 1 - d * r ^ (-ρ) ≤ t ^ (1 / K) := by
    rw [one_div, Real.le_rpow_inv_iff_of_pos hx.le ht0.le hK]
  rw [hroot, Real.rpow_neg hr.le, le_div_iff₀ (by linarith), ← div_eq_mul_inv, sub_le_comm, le_div_iff₀ hrρ]
  constructor <;> intro h <;> linarith

theorem box_identity : decay_box_identity :=
  ⟨fun a η U W u ha0 ha1 hη hu hW t => box a η U W u ha0 ha1 hη hu hW t, box_sharp, edge, horizon_ratio,
    fixed_at⟩

end Decay
end TensorEngine

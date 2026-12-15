import TensorEngine.Proofs.LearningRateTransfer.Instance.Window.Criterion
import TensorEngine.Proofs.LearningRateTransfer.Instance.Window.Kernel
import TensorEngine.Proofs.LearningRateTransfer.Instance.Window.Ledger
import TensorEngine.Proofs.LearningRateTransfer.Instance.Window.Mixture
import TensorEngine.Proofs.LearningRateTransfer.Instance.Window.Quadrature

/-! The window [1/4, 5] from the certificate gates and the monotonicity criterion (p4b (1), (9), (10)), and the analytic
inputs of the checker from the node checks. -/

open Set

noncomputable section

namespace TensorEngine.LearningRateTransfer.Instance.Window

/-- On the gated range the criterion gives F′ ≥ 0, and F′ ≥ 𝒩F/(J(1 + 2e + 2J²)) with J > 0. -/
private lemma slope_of_gates (hC : CriterionStatement) {s : ℝ} (hs : 0 < s) (hC0 : 0 < C s) (hC' : C' s < 0)
    (he : 0 < eD s) (hB : 0 < Bb s) (hN : 0 < Nn s) :
    0 ≤ F s ∧ 0 < J s ∧ Nn s * F s / (J s * (1 + 2 * sigmaSq s + 2 * J s ^ 2)) ≤ F' s ∧ 0 ≤ F' s := by
  obtain ⟨hF, hle⟩ := hC s hs hC0 hC'.le he.le hB.le hN
  have hJ : 0 < J s := mul_pos hs (by linarith [(D_bounds s).1])
  have he0 : 0 ≤ sigmaSq s := (residual_variance_pos hs.ne').le
  refine ⟨hF, hJ, hle, le_trans (div_nonneg (mul_nonneg hN.le hF) ?_) hle⟩
  positivity

/-- The certificate gates and the criterion give the order-one window `OrderOneWindow (1/4) 3 5 (1/20) (1/1024)`. -/
theorem window_of_gates (hG : WindowGates) (hC : CriterionStatement) :
    OrderOneWindow (1 / 4) 3 5 (1 / 20) (1 / 1024) := by
  obtain ⟨hgate, hslab, hF3lo, hF3hi, hF5⟩ := hG
  have hpt (s : ℝ) (hs : s ∈ Icc (1 / 4 : ℝ) 5) := by
    obtain ⟨a, b, c, e, f⟩ := hgate s hs
    exact slope_of_gates hC (by linarith [hs.1]) a b c e f
  have hmono : MonotoneOn F (Icc (1 / 4) 5) := by
    refine monotoneOn_of_hasDerivWithinAt_nonneg (convex_Icc _ _) continuous_F.continuousOn
      (fun s hs => (hasDerivAt_F (by linarith [(interior_subset hs : s ∈ Icc (1 / 4 : ℝ) 5).1])).hasDerivWithinAt)
      (fun s hs => (hpt s (interior_subset hs)).2.2.2)
  refine ⟨by norm_num, by norm_num, by norm_num, by norm_num, by norm_num, fun s hs => ?_, by linarith, fun s hs => ?_⟩
  · have := hmono ⟨hs.1, by linarith [hs.2]⟩ ⟨by norm_num, by norm_num⟩ hs.2
    linarith
  · have hs' : s ∈ Icc (1 / 4 : ℝ) 5 := ⟨by linarith [hs.1], hs.2.le⟩
    obtain ⟨-, hJ, hle, -⟩ := hpt s hs'
    obtain ⟨hN, he, hJ9⟩ := hslab s ⟨hs.1.le, hs.2.le⟩
    have hF : 9 / 10 < F s := lt_of_lt_of_le hF3lo (hmono ⟨by norm_num, by norm_num⟩ hs' hs.1.le)
    have he0 : 0 ≤ sigmaSq s := (residual_variance_pos (by linarith [hs.1])).le
    have hden : 0 < J s * (1 + 2 * sigmaSq s + 2 * J s ^ 2) := by positivity
    have hden' : J s * (1 + 2 * sigmaSq s + 2 * J s ^ 2) ≤ 9 / 4 * (1 + 2 * (3 / 5) + 2 * (9 / 4) ^ 2) := by
      have h2 : J s ^ 2 ≤ (9 / 4) ^ 2 := pow_le_pow_left₀ hJ.le hJ9.le 2
      calc J s * (1 + 2 * sigmaSq s + 2 * J s ^ 2) ≤ 9 / 4 * (1 + 2 * sigmaSq s + 2 * J s ^ 2) :=
            mul_le_mul_of_nonneg_right hJ9.le (by positivity)
        _ ≤ _ := by gcongr
    refine le_trans ?_ hle
    rw [le_div_iff₀ hden]
    nlinarith [mul_lt_mul'' hN hF (by norm_num) (by norm_num)]

/-- Every analytic input of the checker follows from the node checks. -/
theorem analytic_inputs (h : NodeBounds) : AnalyticInputs :=
  ⟨Core.Interval.midpoint_rule, gaussian_tail, integrand_regular, ledger_value (approx_bound h) conv_identities,
    ledger_deriv (approx_bound h) conv_identities, outer_bound (approx_bound h) conv_identities⟩

/-- The order-one window from the node checks and the gates the checker derives from the analytic inputs. -/
theorem order_one_window (hN : NodeBounds) (hG : AnalyticInputs → WindowGates) :
    OrderOneWindow (1 / 4) 3 5 (1 / 20) (1 / 1024) :=
  window_of_gates (hG (analytic_inputs hN)) (criterion smoothing_facts)

end TensorEngine.LearningRateTransfer.Instance.Window

import TensorEngine.Proofs.LearningRateTransfer.Uniform

/-! Frozen-kernel gradient descent on one input with target one (r₀ = −1 encodes f₀ = 0, y = 1): the horizon-`T` loss
is minimised exactly at `η = 1/K`. -/

open Set

namespace TensorEngine.LearningRateTransfer

/-- Residual of frozen-kernel gradient descent started at `r₀ = -1`. -/
def frozenKernelResidual (K η : ℝ) : ℕ → ℝ
  | 0 => -1
  | t + 1 => (1 - η * K) * frozenKernelResidual K η t

theorem frozen_kernel_optimum {K a b : ℝ} (hK : K ≠ 0) (ha : a ≤ 1 / K) (hb : 1 / K ≤ b) {T : ℕ}
    (hT : 1 ≤ T) :
    (∀ η, frozenKernelResidual K η T = -(1 - η * K) ^ T) ∧
    (∀ η, frozenKernelResidual K η T ^ 2 / 2 = (1 - η * K) ^ (2 * T) / 2) ∧
    argminSet (fun η => (1 - η * K) ^ (2 * T) / 2) a b = {1 / K} := by
  have hres : ∀ η t, frozenKernelResidual K η t = -(1 - η * K) ^ t := by
    intro η t
    induction t with
    | zero => simp [frozenKernelResidual]
    | succ t ih =>
      rw [frozenKernelResidual, ih, pow_succ]
      ring
  have hloss : ∀ η, frozenKernelResidual K η T ^ 2 / 2 = (1 - η * K) ^ (2 * T) / 2 := by
    intro η
    rw [hres, neg_sq, ← pow_mul, Nat.mul_comm]
  refine ⟨fun η => hres η T, hloss, ?_⟩
  have hnn : ∀ η : ℝ, 0 ≤ (1 - η * K) ^ (2 * T) / 2 := fun η => by
    rw [pow_mul]
    positivity
  ext x
  refine ⟨fun hx => ?_, fun hx => ?_⟩
  · have h0 : (1 - x * K) ^ (2 * T) / 2 ≤ (1 - 1 / K * K) ^ (2 * T) / 2 := hx.2 (1 / K) ⟨ha, hb⟩
    rw [one_div, inv_mul_cancel₀ hK, sub_self, zero_pow (by omega)] at h0
    have h1 : (1 - x * K) ^ (2 * T) = 0 := by linarith [hnn x]
    have h2 := pow_eq_zero_iff (by omega) |>.mp h1
    rw [mem_singleton_iff]
    field_simp
    linarith
  · rw [mem_singleton_iff] at hx
    subst hx
    refine ⟨⟨ha, hb⟩, fun y _ => ?_⟩
    simpa [hK, show 2 * T ≠ 0 by omega] using hnn y

end TensorEngine.LearningRateTransfer

#print axioms TensorEngine.LearningRateTransfer.frozen_kernel_optimum

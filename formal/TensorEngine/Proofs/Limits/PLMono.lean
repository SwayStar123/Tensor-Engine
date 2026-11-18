/- Pseudo-Lipschitz constants: a bound survives a larger constant and degree, and a scalar multiple scales it. -/
import TensorEngine.Proofs.Limits.PseudoLipschitz

namespace TensorEngine.Limits

variable {k : ℕ} {f : (Fin k → ℝ) → ℝ} {L : ℝ} {p : ℕ}

lemma PseudoLipschitz.mono {L' : ℝ} {p' : ℕ} (hf : PseudoLipschitz f L p) (hL : |L| ≤ L') (hp : p ≤ p') :
    PseudoLipschitz f L' p' := fun u v => by
  have hb : (1 : ℝ) ≤ 1 + ‖u‖ + ‖v‖ := by linarith [norm_nonneg u, norm_nonneg v]
  calc |f u - f v| ≤ |L| * (1 + ‖u‖ + ‖v‖) ^ p * ‖u - v‖ := hf.abs_const u v
    _ ≤ L' * (1 + ‖u‖ + ‖v‖) ^ p' * ‖u - v‖ :=
      mul_le_mul_of_nonneg_right (mul_le_mul hL (pow_le_pow_right₀ hb hp) (by positivity)
        ((abs_nonneg L).trans hL)) (norm_nonneg _)

lemma PseudoLipschitz.const_mul (hf : PseudoLipschitz f L p) (c : ℝ) :
    PseudoLipschitz (fun u => c * f u) (|c| * |L|) p := fun u v => by
  rw [← mul_sub, abs_mul, mul_assoc, mul_assoc]
  exact mul_le_mul_of_nonneg_left (by simpa only [mul_assoc] using hf.abs_const u v) (abs_nonneg _)

end TensorEngine.Limits

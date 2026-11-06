import Mathlib.Analysis.SpecialFunctions.Pow.Real
import TensorEngine.OpsReal.Updates

/-!
# Exact scaling laws for aligned readouts and Adam updates

This file proves the algebraic width factor for an aligned readout change, two exact scaling identities
for the executed Adam operation, and its linearisation when the gradients are small against eps.
-/

open scoped BigOperators

namespace TensorEngine.Readouts

/-- The empirical aligned inner product used by a width-`d` readout. -/
noncomputable def Q (d : ℕ) (v x : Fin d → ℝ) : ℝ := (d : ℝ)⁻¹ * ∑ i, v i * x i

/-- Scaling every raw readout coordinate gives exactly the fan-in LLN multiplier. -/
theorem aligned_readout_identity {d : ℕ} (hd : 1 ≤ d) (a : ℝ) (v x : Fin d → ℝ) :
    (d : ℝ)⁻¹ ^ (1 / 2 : ℝ) * ∑ i, ((d : ℝ) ^ (-a) * v i) * x i =
      (d : ℝ) ^ (1 / 2 - a) * Q d v x := by
  have hd0 : (0 : ℝ) < d := by positivity
  rw [Q]
  simp only [mul_assoc, ← Finset.mul_sum]
  have hleft : (d : ℝ)⁻¹ ^ (1 / 2 : ℝ) * (d : ℝ) ^ (-a) =
      (d : ℝ) ^ (-(1 / 2) - a) := by
    rw [← Real.rpow_neg_one, ← Real.rpow_mul hd0.le, ← Real.rpow_add hd0]
    congr 1
    ring
  have hright : (d : ℝ) ^ (1 / 2 - a) * (d : ℝ)⁻¹ =
      (d : ℝ) ^ (-(1 / 2) - a) := by
    rw [← Real.rpow_neg_one, ← Real.rpow_add hd0]
    congr 1
    ring
  rw [← mul_assoc, hleft, ← mul_assoc, hright]

/-- Positive rescaling of all gradients moves exactly into Adam's damping term. -/
theorem adamUpdate_scale_damping (b1 b2 eps c : ℝ) (hc : 0 < c)
    (a : ℕ → ℝ) (t : ℕ) :
    TensorEngine.Ops.adamUpdate b1 b2 eps (fun k => c * a k) t =
      TensorEngine.Ops.adamUpdate b1 b2 (eps / c) a t := by
  rw [TensorEngine.Ops.adamUpdate_eq, TensorEngine.Ops.adamUpdate_eq]
  have hs : (∑ k : Fin t, TensorEngine.Ops.emaWeights b2 t k * (c * a (k + 1)) ^ 2) =
      c ^ 2 * ∑ k : Fin t, TensorEngine.Ops.emaWeights b2 t k * a (k + 1) ^ 2 := by
    rw [Finset.mul_sum]
    apply Finset.sum_congr rfl
    intro k _
    ring
  rw [hs, Real.sqrt_mul (sq_nonneg c), Real.sqrt_sq_eq_abs, abs_of_pos hc]
  rw [show (∑ k : Fin t, TensorEngine.Ops.emaWeights b1 t k * (c * a (k + 1))) =
      c * ∑ k : Fin t, TensorEngine.Ops.emaWeights b1 t k * a (k + 1) by
        rw [Finset.mul_sum]
        apply Finset.sum_congr rfl
        intro k _
        ring]
  field_simp

/-- Scaling both learning rate and damping realizes an exactly scaled raw update. -/
theorem adamStep_scale (b1 b2 epsBar etaBar c : ℝ) (hc : 0 < c)
    (a : ℕ → ℝ) (t : ℕ) :
    (etaBar * c) * TensorEngine.Ops.adamUpdate b1 b2 (epsBar * c)
        (fun k => c * a k) t =
      c * (etaBar * TensorEngine.Ops.adamUpdate b1 b2 epsBar a t) := by
  rw [adamUpdate_scale_damping b1 b2 (epsBar * c) c hc]
  rw [mul_div_cancel_right₀ epsBar hc.ne']
  ring

private theorem damped_ratio_linear_error {m v eps c : ℝ} (heps : 0 < eps) (hc : 0 < c) :
    |m / (Real.sqrt v + eps / c) - (c / eps) * m| ≤
      (c ^ 2 / eps ^ 2) * |m| * Real.sqrt v := by
  have hden : 0 < Real.sqrt v + eps / c := add_pos_of_nonneg_of_pos (Real.sqrt_nonneg _) (div_pos heps hc)
  have hce : 0 < eps / c := div_pos heps hc
  rw [abs_sub_comm]
  have hid : (c / eps) * m - m / (Real.sqrt v + eps / c) =
      m * ((c / eps) * Real.sqrt v / (Real.sqrt v + eps / c)) := by
    field_simp
    ring
  rw [hid]
  simp only [abs_mul, abs_div, abs_of_pos hc, abs_of_pos heps,
    abs_of_nonneg (Real.sqrt_nonneg _), abs_of_pos hden]
  have hfrac : Real.sqrt v / (Real.sqrt v + eps / c) ≤ Real.sqrt v / (eps / c) :=
    div_le_div_of_nonneg_left (Real.sqrt_nonneg _) hce (le_add_of_nonneg_left (Real.sqrt_nonneg _))
  have hscaled : c / eps * Real.sqrt v / (Real.sqrt v + eps / c) ≤
      c / eps * (Real.sqrt v / (eps / c)) := by
    rw [mul_div_assoc]
    exact mul_le_mul_of_nonneg_left hfrac (div_nonneg hc.le heps.le)
  calc
    |m| * (c / eps * Real.sqrt v / (Real.sqrt v + eps / c))
        ≤ |m| * (c / eps * (Real.sqrt v / (eps / c))) := by
          exact mul_le_mul_of_nonneg_left hscaled (abs_nonneg m)
    _ = (c ^ 2 / eps ^ 2) * |m| * Real.sqrt v := by
      field_simp

/-- With eps fixed, the executed update on gradients `c g` is `(c / eps) m` up to `(c / eps)² |m| √v`,
`m`, `v` the bias-corrected moments of `g` (informative when `c √v < eps`). -/
theorem adamUpdate_small_gradient (b1 b2 eps c : ℝ) (heps : 0 < eps) (hc : 0 < c) (a : ℕ → ℝ) (t : ℕ) :
    |TensorEngine.Ops.adamUpdate b1 b2 eps (fun k => c * a k) t -
        (c / eps) * ∑ k : Fin t, TensorEngine.Ops.emaWeights b1 t k * a (k + 1)| ≤
      (c ^ 2 / eps ^ 2) * |∑ k : Fin t, TensorEngine.Ops.emaWeights b1 t k * a (k + 1)| *
        Real.sqrt (∑ k : Fin t, TensorEngine.Ops.emaWeights b2 t k * a (k + 1) ^ 2) := by
  rw [adamUpdate_scale_damping b1 b2 eps c hc, TensorEngine.Ops.adamUpdate_eq]
  exact damped_ratio_linear_error heps hc

end TensorEngine.Readouts

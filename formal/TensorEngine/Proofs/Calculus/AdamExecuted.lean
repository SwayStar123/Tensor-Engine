import TensorEngine.OpsReal.Updates

/-!
# Eps damping on the executed Adam update

The executed EMA (`Ops.adamEma`) is linear in its increments, so the second moments scale by `c²`.
Scaling every gradient by `c > 0` is dividing eps by `c` (`Ops.adamUpdate`); scaling lr and eps with `c` scales the
step by `c`; with eps fixed and small gradients the update is momentum SGD with lr / eps up to a quadratic remainder.
-/

namespace TensorEngine

/-- The executed zero-initialised EMA is linear in its increments. -/
theorem adamEma_smul (b c : ℝ) (inc : ℕ → ℝ) (t : ℕ) :
    Ops.adamEma b (fun k => c * inc k) t = c * Ops.adamEma b inc t := by
  induction t with
  | zero => simp [Ops.adamEma]
  | succ t ih =>
    rw [Ops.adamEma, Ops.adamEma, ih]
    ring

/-- A second-moment increment of the gradient `c x` (with `c ^ 2 e` added to `x²`) is `c ²` times that of `x`. -/
theorem sq_increment_scale (b c x e : ℝ) :
    (1 - b) * (c * x) * (c * x) + c ^ 2 * e * (1 - b) = c ^ 2 * ((1 - b) * x * x + e * (1 - b)) := by
  ring

theorem sq_increment_scale' (b c x : ℝ) : (1 - b) * (c * x) * (c * x) = c ^ 2 * ((1 - b) * x * x) := by
  ring

/-- A block sum of `(c x)² + c² e` is `c²` times that of `x² + e`. -/
theorem sum_sq_increment_scale {ι : Type*} (s : Finset ι) (f : ι → ℝ) (c e : ℝ) :
    ∑ j ∈ s, (c * f j * (c * f j) + c ^ 2 * e) = c ^ 2 * ∑ j ∈ s, (f j * f j + e) := by
  rw [Finset.mul_sum]
  exact Finset.sum_congr rfl fun _ _ => by ring

/-- Positive rescaling of all gradients moves exactly into Adam's damping term. -/
theorem adamUpdate_scale_damping (b1 b2 eps c : ℝ) (hc : 0 < c)
    (a : ℕ → ℝ) (t : ℕ) :
    Ops.adamUpdate b1 b2 eps (fun k => c * a k) t =
      Ops.adamUpdate b1 b2 (eps / c) a t := by
  rw [Ops.adamUpdate_eq, Ops.adamUpdate_eq]
  have hs : (∑ k : Fin t, Ops.emaWeights b2 t k * (c * a (k + 1)) ^ 2) =
      c ^ 2 * ∑ k : Fin t, Ops.emaWeights b2 t k * a (k + 1) ^ 2 := by
    rw [Finset.mul_sum]
    apply Finset.sum_congr rfl
    intro k _
    ring
  rw [hs, Real.sqrt_mul (sq_nonneg c), Real.sqrt_sq_eq_abs, abs_of_pos hc]
  rw [show (∑ k : Fin t, Ops.emaWeights b1 t k * (c * a (k + 1))) =
      c * ∑ k : Fin t, Ops.emaWeights b1 t k * a (k + 1) by
        rw [Finset.mul_sum]
        apply Finset.sum_congr rfl
        intro k _
        ring]
  field_simp

/-- Scaling both learning rate and damping realizes an exactly scaled raw update. -/
theorem adamStep_scale (b1 b2 epsBar etaBar c : ℝ) (hc : 0 < c)
    (a : ℕ → ℝ) (t : ℕ) :
    (etaBar * c) * Ops.adamUpdate b1 b2 (epsBar * c)
        (fun k => c * a k) t =
      c * (etaBar * Ops.adamUpdate b1 b2 epsBar a t) := by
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
    |Ops.adamUpdate b1 b2 eps (fun k => c * a k) t -
        (c / eps) * ∑ k : Fin t, Ops.emaWeights b1 t k * a (k + 1)| ≤
      (c ^ 2 / eps ^ 2) * |∑ k : Fin t, Ops.emaWeights b1 t k * a (k + 1)| *
        Real.sqrt (∑ k : Fin t, Ops.emaWeights b2 t k * a (k + 1) ^ 2) := by
  rw [adamUpdate_scale_damping b1 b2 eps c hc, Ops.adamUpdate_eq]
  exact damped_ratio_linear_error heps hc

end TensorEngine

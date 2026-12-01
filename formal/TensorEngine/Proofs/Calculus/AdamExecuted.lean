import TensorEngine.OpsReal.Updates

/-!
# Eps damping on the executed Adam update

Scaling every gradient by `c > 0` is dividing eps by `c` (`Ops.adamUpdate`); scaling lr and eps with `c` scales the
step by `c`; with eps fixed and small gradients the update is momentum SGD with lr / eps up to a quadratic remainder;
an eps at or below the damped quantity scales the undamped step by a factor in `[1 / (1 + κ), 1]`.
-/

namespace TensorEngine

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

/-- Gradients at scale `N ^ γ` with an eps at scale `N ^ δ ≤ N ^ γ`, `ε₀ ≤ κ √v` at the base scale: the update is
the undamped step times a factor in `[1 / (1 + κ), 1]`, uniformly in `N ≥ 1`. -/
theorem adamUpdate_eps_below (b1 b2 ε₀ κ N γ δ : ℝ) (a : ℕ → ℝ) (t : ℕ) (hN : 1 ≤ N) (hδ : δ ≤ γ)
    (hε : 0 ≤ ε₀) (hκ : 0 ≤ κ)
    (hle : ε₀ ≤ κ * Real.sqrt (∑ k : Fin t, Ops.emaWeights b2 t k * a (k + 1) ^ 2)) :
    ∃ θ : ℝ, 1 / (1 + κ) ≤ θ ∧ θ ≤ 1 ∧
      Ops.adamUpdate b1 b2 (N ^ δ * ε₀) (fun k => N ^ γ * a k) t = θ * Ops.adamUpdate b1 b2 0 a t := by
  have hc : 0 < N ^ γ := Real.rpow_pos_of_pos (zero_lt_one.trans_le hN) γ
  rw [adamUpdate_scale_damping b1 b2 _ _ hc, Ops.adamUpdate_eq, Ops.adamUpdate_eq]
  set S := Real.sqrt (∑ k : Fin t, Ops.emaWeights b2 t k * a (k + 1) ^ 2)
  set M := ∑ k : Fin t, Ops.emaWeights b1 t k * a (k + 1)
  have he0 : 0 ≤ N ^ δ * ε₀ / N ^ γ := div_nonneg (mul_nonneg (Real.rpow_nonneg (by linarith) δ) hε) hc.le
  have hele : N ^ δ * ε₀ / N ^ γ ≤ ε₀ := by
    rw [div_le_iff₀ hc, mul_comm ε₀]
    exact mul_le_mul_of_nonneg_right (Real.rpow_le_rpow_of_exponent_le hN hδ) hε
  have hS : 0 ≤ S := Real.sqrt_nonneg _
  have h1κ : 0 < 1 + κ := by linarith
  rcases hS.eq_or_lt with h0 | hpos
  · have he : N ^ δ * ε₀ / N ^ γ = 0 := by
      rw [← h0, mul_zero] at hle
      linarith
    refine ⟨1, by rw [div_le_one h1κ]; linarith, le_rfl, ?_⟩
    rw [he, one_mul]
  · refine ⟨S / (S + N ^ δ * ε₀ / N ^ γ), ?_, ?_, ?_⟩
    · rw [div_le_div_iff₀ h1κ (by linarith)]
      nlinarith
    · rw [div_le_one (by linarith)]
      linarith
    · rw [add_zero]
      field_simp

end TensorEngine

import TensorEngine.Proofs.FilterStates

/-!
# Eps damping on the executed Adam update

Scaling every gradient by `c > 0` is dividing eps by `c` (`Ops.adamUpdate`); scaling lr and eps with `c` scales the
step by `c`; with eps fixed and small gradients the update is momentum SGD with lr / eps up to a quadratic remainder;
an eps at most `κ` times the damped quantity scales the undamped step by a factor in `[1 / (1 + κ), 1]`.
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

/-- An eps of at most `κ` times the damped quantity scales the undamped step by a factor in `[1 / (1 + κ), 1]`. -/
theorem adamUpdate_damped_factor (b1 b2 e κ : ℝ) (g : ℕ → ℝ) (t : ℕ) (he : 0 ≤ e) (hκ : 0 ≤ κ)
    (hle : e ≤ κ * Real.sqrt (∑ k : Fin t, Ops.emaWeights b2 t k * g (k + 1) ^ 2)) :
    ∃ θ : ℝ, 1 / (1 + κ) ≤ θ ∧ θ ≤ 1 ∧ Ops.adamUpdate b1 b2 e g t = θ * Ops.adamUpdate b1 b2 0 g t := by
  rw [Ops.adamUpdate_eq, Ops.adamUpdate_eq]
  set S := Real.sqrt (∑ k : Fin t, Ops.emaWeights b2 t k * g (k + 1) ^ 2)
  have hS : 0 ≤ S := Real.sqrt_nonneg _
  have h1κ : 0 < 1 + κ := by linarith
  rcases hS.eq_or_lt with h0 | hpos
  · have he0 : e = 0 := by
      rw [← h0, mul_zero] at hle
      linarith
    refine ⟨1, (div_le_one h1κ).mpr (by linarith), le_rfl, ?_⟩
    rw [he0, one_mul]
  · refine ⟨S / (S + e), ?_, ?_, ?_⟩
    · rw [div_le_div_iff₀ h1κ (by linarith)]
      nlinarith
    · rw [div_le_one (by linarith)]
      linarith
    · rw [add_zero]
      field_simp

/-- Every step's gradient at exponent `γ k ≥ δ` and an eps `N ^ δ ε₀` with `ε₀ ≤ κ √v` at `N = 1`: the executed step
is the undamped step on the same gradients times a factor in `[1 / (1 + κ), 1]`, uniformly in `N ≥ 1`. -/
theorem adamUpdate_eps_below (b1 b2 ε₀ κ N δ : ℝ) (γ a : ℕ → ℝ) (t : ℕ) (hN : 1 ≤ N) (hb2 : 0 ≤ b2)
    (hb2' : b2 < 1) (hδ : ∀ k, δ ≤ γ k) (hε : 0 ≤ ε₀) (hκ : 0 ≤ κ)
    (hle : ε₀ ≤ κ * Real.sqrt (∑ k : Fin t, Ops.emaWeights b2 t k * a (k + 1) ^ 2)) :
    ∃ θ : ℝ, 1 / (1 + κ) ≤ θ ∧ θ ≤ 1 ∧
      Ops.adamUpdate b1 b2 (N ^ δ * ε₀) (fun k => N ^ γ k * a k) t
        = θ * Ops.adamUpdate b1 b2 0 (fun k => N ^ γ k * a k) t := by
  have hNδ : 0 ≤ N ^ δ := Real.rpow_nonneg (by linarith) δ
  have hsum : (N ^ δ) ^ 2 * ∑ k : Fin t, Ops.emaWeights b2 t k * a (k + 1) ^ 2 ≤
      ∑ k : Fin t, Ops.emaWeights b2 t k * (N ^ γ (k + 1) * a (k + 1)) ^ 2 := by
    rw [Finset.mul_sum]
    refine Finset.sum_le_sum fun k _ => ?_
    have hp : (N ^ δ) ^ 2 ≤ (N ^ γ (k + 1)) ^ 2 :=
      pow_le_pow_left₀ hNδ (Real.rpow_le_rpow_of_exponent_le hN (hδ _)) 2
    calc (N ^ δ) ^ 2 * (Ops.emaWeights b2 t k * a (k + 1) ^ 2)
        = Ops.emaWeights b2 t k * ((N ^ δ) ^ 2 * a (k + 1) ^ 2) := by ring
      _ ≤ Ops.emaWeights b2 t k * ((N ^ γ (k + 1)) ^ 2 * a (k + 1) ^ 2) :=
        mul_le_mul_of_nonneg_left (mul_le_mul_of_nonneg_right hp (sq_nonneg _)) (emaWeights_nonneg hb2 hb2' k)
      _ = Ops.emaWeights b2 t k * (N ^ γ (k + 1) * a (k + 1)) ^ 2 := by ring
  have hroot : N ^ δ * Real.sqrt (∑ k : Fin t, Ops.emaWeights b2 t k * a (k + 1) ^ 2) ≤
      Real.sqrt (∑ k : Fin t, Ops.emaWeights b2 t k * (N ^ γ (k + 1) * a (k + 1)) ^ 2) := by
    rw [← Real.sqrt_sq hNδ, ← Real.sqrt_mul (sq_nonneg _)]
    exact Real.sqrt_le_sqrt hsum
  refine adamUpdate_damped_factor b1 b2 _ κ _ t (mul_nonneg hNδ hε) hκ ?_
  calc N ^ δ * ε₀ ≤ N ^ δ * (κ * Real.sqrt (∑ k : Fin t, Ops.emaWeights b2 t k * a (k + 1) ^ 2)) :=
        mul_le_mul_of_nonneg_left hle hNδ
    _ = κ * (N ^ δ * Real.sqrt (∑ k : Fin t, Ops.emaWeights b2 t k * a (k + 1) ^ 2)) := by ring
    _ ≤ κ * Real.sqrt (∑ k : Fin t, Ops.emaWeights b2 t k * (N ^ γ (k + 1) * a (k + 1)) ^ 2) :=
        mul_le_mul_of_nonneg_left hroot hκ

end TensorEngine

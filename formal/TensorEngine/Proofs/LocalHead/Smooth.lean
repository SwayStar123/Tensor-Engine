/- Smoothness alone is insufficient. A polynomial bound on the derivative
   suffices, and can be applied also to the slope for a smooth VJP. -/
import TensorEngine.Proofs.LocalHead.Code

open Filter

noncomputable section

namespace TensorEngine.Programs.AdamNet.LocalHead

open GenX

theorem poly_slope {g : ℝ → ℝ} (hd : Differentiable ℝ g) {L : ℝ} (hL : 0 ≤ L)
    {p : ℕ} (hg : ∀ t, |deriv g t| ≤ L * (1 + |t|) ^ p) :
    Limits.PseudoLipschitz (fun x : Fin 1 → ℝ => g (x 0)) L p := by
  intro x y
  let R := ‖x‖ + ‖y‖
  have hx : |x 0| ≤ ‖x‖ := by simpa using norm_le_pi_norm x 0
  have hy : |y 0| ≤ ‖y‖ := by simpa using norm_le_pi_norm y 0
  have hb (t) (ht : t ∈ Set.Icc (-R) R) : ‖deriv g t‖ ≤ L * (1 + R) ^ p := by
    rw [Real.norm_eq_abs]
    exact (hg t).trans (mul_le_mul_of_nonneg_left
      (pow_le_pow_left₀ (by positivity) (add_le_add_right (abs_le.mpr ht) _) _) hL)
  have h := (convex_Icc (-R) R).norm_image_sub_le_of_norm_deriv_le (fun t _ => hd t) hb
    (abs_le.mp (hy.trans (le_add_of_nonneg_left (norm_nonneg x))))
    (abs_le.mp (hx.trans (le_add_of_nonneg_right (norm_nonneg y))))
  rw [Real.norm_eq_abs, Real.norm_eq_abs, show 1 + R = 1 + ‖x‖ + ‖y‖ by simp [R, add_assoc]] at h
  exact h.trans (mul_le_mul_of_nonneg_left
    (by simpa using norm_le_pi_norm (x - y) 0) (by positivity))

variable {Tag Vec : Type} {P : Tag → Prop}

/-- Unbounded unary map via the existing bmul kernel, not .lip. -/
def smooth {g : ℝ → ℝ} (hd : Differentiable ℝ g) {L : ℝ} (hL : 0 ≤ L)
    {p : ℕ} (hg : ∀ t, |deriv g t| ≤ L * (1 + |t|) ^ p) (e : Code P Vec) : Code P Vec :=
  ⟨.bmul (kerFn g) e.expr (.cst 1), ⟨by
    have h : (kerFn g).eval = fun x => g (x 0) := by
      funext x
      simp [kerFn, NonSmooth.eval_fnE, NonSmooth.PExpr.eval]
    rw [h]
    exact LocPL.of_pl (poly_slope hd hL hg), e.poly, trivial⟩, ⟨e.reads, trivial⟩, by
    intro m ρ h
    simp only [RE.eval, eval_kerFn, mul_one]
    exact AdamMlp.Plx.comp_vec (poly_slope hd hL hg) (P := fun x _ => val (ρ x) e)
      (fun _ => e.regular h)⟩

@[simp] theorem val_smooth (ρ : Env Tag Vec) {g : ℝ → ℝ} (hd : Differentiable ℝ g)
    {L : ℝ} (hL : 0 ≤ L) {p : ℕ} (hg : ∀ t, |deriv g t| ≤ L * (1 + |t|) ^ p) (e : Code P Vec) :
    val ρ (smooth hd hL hg e) = g (val ρ e) := by
  simp [val, smooth, RE.eval]

/-- Why the log probability (not an unrestricted exp node) matters. -/
theorem exp_not_pl : ¬ Plx (fun x : Fin 1 → ℝ => Real.exp (x 0)) := by
  intro h
  obtain ⟨L, p, hl⟩ := h.pl
  let A := 1 + |L|
  obtain ⟨t, ht, ht1⟩ := ((Real.tendsto_exp_div_pow_atTop (p+1)).eventually_gt_atTop
    (A * 2 ^ (p+1))).and (eventually_ge_atTop 1) |>.exists
  rw [lt_div_iff₀ (pow_pos (by linarith) _)] at ht
  have hg : Real.exp t ≤ A * (1 + t) ^ (p+1) := by
    simpa [A, abs_of_nonneg (by linarith : 0 ≤ t)] using hl.growth (fun _ => t)
  rw [mul_assoc, ← mul_pow] at ht
  exact ht.not_ge (hg.trans (mul_le_mul_of_nonneg_left
    (pow_le_pow_left₀ (by linarith) (by linarith) _) (by unfold A; positivity)))

end TensorEngine.Programs.AdamNet.LocalHead

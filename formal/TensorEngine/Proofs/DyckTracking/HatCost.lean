/- The cost of one hat step is polynomial in the size when the kernel scales lie in a window `[l, S]` with `1 ≤ S`,
   `l⁻¹`, `S`, the coefficient bound and the row-test constants controlled. -/
import TensorEngine.Proofs.DyckTracking.HatStep
import TensorEngine.Proofs.DyckTracking.Control

open MeasureTheory Real Finset

noncomputable section

namespace TensorEngine.DyckTracking

lemma integral_poly_gauss_le (N : ℕ) {c : ℝ} (hc : 0 < c) :
    ∫ y : ℝ, (1 + |y|)^N * exp (-c * y^2) ≤
      2^N * N.factorial * (2 / c)^N * exp (c / 2) * √(π / (c / 2)) := by
  have h := integral_mono (integrable_poly_gauss N hc)
    ((integrable_exp_neg_mul_sq (half_pos hc)).const_mul (2^N * (N.factorial : ℝ) * (2 / c)^N * exp (c / 2)))
    (poly_gauss_le N hc)
  rw [integral_const_mul, integral_gaussian] at h
  exact h

lemma shiftConst_le {S : ℝ} (hS : 1 ≤ S) (N : ℕ) :
    ShiftLemma.shiftConst (1 / (4 * S^2)) N ≤
      exp (1/4) * 6^(N+1) * (2^N * N.factorial * 16^N * exp (1/16) * (4 * √π)) * S^(2*N+1) := by
  have hS0 : 0 < S := zero_lt_one.trans_le hS
  have hS2 : 1 ≤ S^2 := one_le_pow₀ hS
  set c : ℝ := 1 / (4 * S^2) / 2 with hcdef
  have hc : 0 < c := by positivity
  have h2c : 2 / c = 16 * S^2 := by
    rw [hcdef]
    field_simp
    norm_num
  have hcc : c / 2 = 1 / (16 * S^2) := by
    rw [hcdef]
    field_simp
    norm_num
  have hsq : √(π / (c / 2)) = 4 * √π * S := by
    rw [hcc, show π / (1 / (16 * S^2)) = (4 * S)^2 * π by field_simp; ring, Real.sqrt_mul (sq_nonneg _),
      Real.sqrt_sq (by positivity)]
    ring
  have hI := integral_poly_gauss_le N hc
  rw [h2c, hsq] at hI
  have he1 : exp (1 / (4 * S^2)) ≤ exp (1/4) := exp_le_exp.2 (by
    rw [div_le_div_iff₀ (by positivity) (by positivity)]
    nlinarith)
  have he2 : exp (c / 2) ≤ exp (1/16) := exp_le_exp.2 (by
    rw [hcc, div_le_div_iff₀ (by positivity) (by positivity)]
    nlinarith)
  unfold ShiftLemma.shiftConst ShiftLemma.phi
  have hb : 1 / (4 * S^2) / 2 = c := hcdef.symm
  rw [hb]
  have hr : 0 ≤ 4 * √π * S := by positivity
  calc exp (1 / (4 * S^2)) * 6^(N+1) * ∫ y : ℝ, (1 + |y|)^N * exp (-c * y^2)
      ≤ exp (1/4) * 6^(N+1) * (2^N * N.factorial * (16 * S^2)^N * exp (1/16) * (4 * √π * S)) := by
        refine mul_le_mul (mul_le_mul_of_nonneg_right he1 (by positivity)) (hI.trans ?_) ?_ (by positivity)
        · gcongr
        · exact integral_nonneg fun y => by positivity
    _ = _ := by
        rw [mul_pow, ← pow_mul, pow_succ, pow_mul]
        ring_nf

section Ctl

variable {ι : Type} {ρ V Cc l S : ι → ℝ} (h1 : ∀ i, 1 ≤ ρ i)
include h1

lemma ctl_envC (hl : Ctl ρ fun i => (l i)⁻¹) (n : ℕ) : Ctl ρ fun i => envC n 0 (l i) := by
  have e : ∀ i, envC n 0 (l i) =
      hc n * (1 + (l i)⁻¹)^n * ((l i)⁻¹)^n * ((√(2 * π))⁻¹ * (l i)⁻¹) := fun i => by
    unfold envC
    simp only [add_zero, div_eq_mul_inv, one_mul, mul_inv, inv_pow, exp_zero, mul_one, zero_pow two_ne_zero,
      zero_mul]
  have := (((Ctl.const ρ (hc n)).mul h1 (((Ctl.const ρ 1).add h1 hl).pow h1 n)).mul h1 (hl.pow h1 n)).mul h1
    ((Ctl.const ρ (√(2 * π))⁻¹).mul h1 hl)
  exact this.mono fun i => (congrArg abs (e i)).le

lemma ctl_growCost (hV : Ctl ρ V) (hC : Ctl ρ Cc) (hl : Ctl ρ fun i => (l i)⁻¹) (hS : Ctl ρ S) (p n : ℕ) :
    Ctl ρ fun i => growCost p (V i) (Cc i) (l i) (S i) n := by
  have e : ∀ i, growCost p (V i) (Cc i) (l i) (S i) n =
      2^p * ((1 + V i + Cc i + S i)^p * hCost n p * ((l i)⁻¹)^n) := fun i => by
    unfold growCost
    rw [div_eq_mul_inv, inv_pow]
  have := (Ctl.const ρ ((2 : ℝ)^p)).mul h1 ((((((Ctl.const ρ 1).add h1 hV).add h1 hC).add h1 hS).pow h1 p).mul h1
    (Ctl.const ρ (hCost n p)) |>.mul h1 (hl.pow h1 n))
  exact this.mono fun i => (congrArg abs (e i)).le

lemma ctl_shiftConst (hS : Ctl ρ S) (hS1 : ∀ i, 1 ≤ S i) (N : ℕ) :
    Ctl ρ fun i => ShiftLemma.shiftConst (1 / (4 * S i^2)) N :=
  ((Ctl.const ρ (exp (1/4) * 6^(N+1) * (2^N * N.factorial * 16^N * exp (1/16) * (4 * √π)))).mul h1
    (hS.pow h1 (2 * N + 1))).mono fun i => by
    rw [abs_of_nonneg (shiftConst_nonneg _ _)]
    exact (shiftConst_le (hS1 i) N).trans (le_abs_self _)

lemma ctl_shiftCost (hV : Ctl ρ V) (hC : Ctl ρ Cc) (hl : Ctl ρ fun i => (l i)⁻¹) (hS : Ctl ρ S)
    (hS1 : ∀ i, 1 ≤ S i) (p n : ℕ) : Ctl ρ fun i => shiftCost p (V i) (Cc i) (l i) (S i) n :=
  ((ctl_shiftConst h1 hS hS1 (p + (n+1))).mul h1 ((ctl_envC h1 hl n).add h1 (ctl_envC h1 hl (n+1)))).mul h1
    ((((Ctl.const ρ 1).add h1 hC).pow h1 p).mul h1 hV |>.mul h1 ((((Ctl.const ρ 1).add h1 hC).add h1
      ((Ctl.const ρ 3).mul h1 hV)).pow h1 (p + (n+1))))

/-- The cost of a hat step is controlled by the size, with the same constants for every step of the chain. -/
lemma ctl_stepCost (hV : Ctl ρ V) (hC : Ctl ρ Cc) (hl : Ctl ρ fun i => (l i)⁻¹) (hS : Ctl ρ S)
    (hS1 : ∀ i, 1 ≤ S i) (H p : ℕ) : Ctl ρ fun i => stepCost H p (V i) (Cc i) (l i) (S i) :=
  (Ctl.const ρ ((2 : ℝ)^H)).mul h1 (Ctl.sum h1 (range (H+1)) fun n _ => (hC.pow h1 n).mul h1
    ((ctl_growCost h1 hV hC hl hS p n).add h1 (ctl_shiftCost h1 hV hC hl hS hS1 p n)))

end Ctl

end TensorEngine.DyckTracking

/- Proofs for `tensor_engine/claims/beta_clock_kernel.py`: a bias-corrected EMA at a slow clock 1 - beta = c h has the
   continuum kernel c e^{-c(t-s)} / (1 - e^{-ct}) up to O(h). -/
import TensorEngine.Generated.BetaClockKernel

namespace TensorEngine

/-- (1 - q)^n is within 2 q of exp(-q n): the rate -log(1 - q) exceeds q by at most 2 q². -/
lemma pow_sub_exp_le {q : ℝ} (n : ℕ) (hq : 0 < q) (hq2 : q ≤ 1 / 2) :
    |(1 - q) ^ n - Real.exp (-(q * n))| ≤ 2 * q := by
  have h1q : 0 < 1 - q := by linarith
  have hlog : Real.log (1 - q) ≤ -q := by
    have := Real.log_le_sub_one_of_pos h1q
    linarith
  have hlow : -(q / (1 - q)) ≤ Real.log (1 - q) := by
    have := Real.one_sub_inv_le_log_of_pos h1q
    have e : 1 - (1 - q)⁻¹ = -(q / (1 - q)) := by field_simp; ring
    linarith
  have hgap : q / (1 - q) - q ≤ 2 * q ^ 2 := by
    rw [div_sub' (ne_of_gt h1q), div_le_iff₀ h1q]
    nlinarith [sq_nonneg q]
  have hn : (0 : ℝ) ≤ n := Nat.cast_nonneg n
  have hpow : (1 - q) ^ n = Real.exp (-(-Real.log (1 - q) * n)) := by
    rw [← Real.exp_log h1q, ← Real.exp_nat_mul, Real.exp_log h1q]
    congr 1; ring
  rw [hpow]
  set l := -Real.log (1 - q) with hl
  have hlq : q ≤ l := by linarith
  have hlle : l - q ≤ 2 * q ^ 2 := by linarith
  have hexp : Real.exp (-(l * n)) ≤ Real.exp (-(q * n)) := Real.exp_le_exp.2 (by nlinarith)
  have hpos : 0 < Real.exp (-(l * n)) := Real.exp_pos _
  have hfac : Real.exp (-(l * n)) = Real.exp (-(q * n)) * Real.exp (-((l - q) * n)) := by
    rw [← Real.exp_add]; congr 1; ring
  have hone : 1 - (l - q) * n ≤ Real.exp (-((l - q) * n)) := by
    have := Real.add_one_le_exp (-((l - q) * n)); linarith
  have hE : 0 < Real.exp (-(q * n)) := Real.exp_pos _
  have hx : q * n * Real.exp (-(q * n)) ≤ 1 := by
    have h2 : q * n + 1 ≤ Real.exp (q * n) := Real.add_one_le_exp _
    have h3 : Real.exp (q * n) * Real.exp (-(q * n)) = 1 := by rw [← Real.exp_add]; simp
    nlinarith [mul_pos (by positivity : 0 < q * n + 1) hE, mul_nonneg (mul_nonneg hq.le hn) hE.le]
  rw [abs_le]
  constructor
  · have : Real.exp (-(q * n)) - Real.exp (-(l * n)) ≤ 2 * q := by
      rw [hfac]
      have : Real.exp (-(q * n)) * (1 - Real.exp (-((l - q) * n))) ≤ Real.exp (-(q * n)) * ((l - q) * n) :=
        mul_le_mul_of_nonneg_left (by linarith) hE.le
      have h4 : Real.exp (-(q * n)) * ((l - q) * n) ≤ Real.exp (-(q * n)) * (2 * q ^ 2 * n) :=
        mul_le_mul_of_nonneg_left (mul_le_mul_of_nonneg_right hlle hn) hE.le
      nlinarith [mul_le_mul_of_nonneg_left hx hq.le]
    linarith
  · linarith

/-- The executed EMA weight at beta = 1 - c h, per unit h, is the closed form c (1 - c h)^(k-j) / (1 - (1 - c h)^k). -/
lemma emaWeight_kernel (c h : ℝ) (hh : 0 < h) (k j : ℕ) :
    Ops.emaWeight (1 - c * h) k j / h = c * (1 - c * h) ^ (k - j) / (1 - (1 - c * h) ^ k) := by
  unfold Ops.emaWeight
  field_simp
  ring

/-- The ratio c A / D against c A' / D', for A, D within e of A', D' (A' ≤ 1, D' ≥ m, D ≥ m / 2). -/
lemma ratio_close {c A A' D D' e m : ℝ} (hc : 0 ≤ c) (hA0 : 0 ≤ A') (hA1 : A' ≤ 1) (hm : 0 < m)
    (hD : m / 2 ≤ D) (hD' : m ≤ D') (hA : |A - A'| ≤ e) (hDD : |D - D'| ≤ e) :
    |c * A / D - c * A' / D'| ≤ c * e * (2 / m + 2 / m ^ 2) := by
  have hDp : 0 < D := by linarith
  have hD'p : 0 < D' := by linarith
  have he : 0 ≤ e := (abs_nonneg _).trans hA
  have eq : c * A / D - c * A' / D' = c * (A - A') / D + c * A' * ((D' - D) / (D * D')) := by
    field_simp; ring
  rw [eq]
  have h1 : |c * (A - A') / D| ≤ c * e * (2 / m) := by
    rw [abs_div, abs_of_pos hDp, div_le_iff₀ hDp, abs_mul, abs_of_nonneg hc]
    have h2 : 2 / m * D ≥ 1 := by
      rw [ge_iff_le, div_mul_eq_mul_div, le_div_iff₀ hm]; linarith
    nlinarith [mul_le_mul_of_nonneg_left hA hc, mul_nonneg hc he]
  have h2 : |c * A' * ((D' - D) / (D * D'))| ≤ c * e * (2 / m ^ 2) := by
    rw [abs_mul, abs_mul, abs_of_nonneg hc, abs_of_nonneg hA0, abs_div, abs_of_pos (mul_pos hDp hD'p)]
    have hnum : |D' - D| ≤ e := by rw [abs_sub_comm]; exact hDD
    have hden : m * (m / 2) ≤ D * D' := by nlinarith
    have h3 : |D' - D| / (D * D') ≤ e * (2 / m ^ 2) := by
      rw [div_le_iff₀ (mul_pos hDp hD'p)]
      have h4 : e * (2 / m ^ 2) * (D * D') ≥ e * (2 / m ^ 2) * (m * (m / 2)) :=
        mul_le_mul_of_nonneg_left hden (by positivity)
      have e2 : e * (2 / m ^ 2) * (m * (m / 2)) = e := by field_simp
      linarith
    calc c * A' * (|D' - D| / (D * D')) ≤ c * 1 * (e * (2 / m ^ 2)) :=
          mul_le_mul (mul_le_mul_of_nonneg_left hA1 hc) h3 (by positivity) (by positivity)
      _ = c * e * (2 / m ^ 2) := by ring
  calc _ ≤ _ := (abs_add_le _ _)
    _ ≤ c * e * (2 / m) + c * e * (2 / m ^ 2) := add_le_add h1 h2
    _ = _ := by ring

theorem sde_beta_clock_equivalence_identity_holds : sde_beta_clock_equivalence_identity := by
  have main : ∀ (c h δ t s : ℝ) (k j : ℕ), 0 < c → 0 < h → 0 < δ →
      c * h ≤ (1 - Real.exp (-(c * δ))) / 4 → (k : ℝ) * h = t → (j : ℝ) * h = s → j ≤ k → δ ≤ t →
      |Ops.emaWeight (1 - c * h) k j / h - c * Real.exp (-(c * (t - s))) / (1 - Real.exp (-(c * t)))|
        ≤ 4 * c ^ 2 * (1 / (1 - Real.exp (-(c * δ))) + 1 / (1 - Real.exp (-(c * δ))) ^ 2) * h := by
    intro c h δ t s k j hc hh hδ hq hk hj hjk hδt
    set m := 1 - Real.exp (-(c * δ)) with hm
    have hm0 : 0 < m := by
      have := Real.exp_lt_exp.2 (show -(c * δ) < 0 by nlinarith)
      rw [Real.exp_zero] at this
      linarith
    have hm1 : m < 1 := by have := Real.exp_pos (-(c * δ)); linarith
    have hqpos : 0 < c * h := mul_pos hc hh
    have hq2 : c * h ≤ 1 / 2 := by linarith
    have hA := pow_sub_exp_le (k - j) hqpos hq2
    have hB := pow_sub_exp_le k hqpos hq2
    have ecast : ((k - j : ℕ) : ℝ) = (k : ℝ) - j := by rw [Nat.cast_sub hjk]
    have eA : c * h * ((k - j : ℕ) : ℝ) = c * (t - s) := by rw [ecast, ← hk, ← hj]; ring
    have eB : c * h * (k : ℝ) = c * t := by rw [← hk]; ring
    rw [eA] at hA
    rw [eB] at hB
    have hAs0 : 0 ≤ Real.exp (-(c * (t - s))) := (Real.exp_pos _).le
    have hAs1 : Real.exp (-(c * (t - s))) ≤ 1 := by
      rw [Real.exp_le_one_iff]
      have : s ≤ t := by rw [← hk, ← hj]; exact mul_le_mul_of_nonneg_right (by exact_mod_cast hjk) hh.le
      nlinarith
    have hDs : m ≤ 1 - Real.exp (-(c * t)) := by
      have : Real.exp (-(c * t)) ≤ Real.exp (-(c * δ)) := Real.exp_le_exp.2 (by nlinarith)
      linarith
    have hDD : |(1 - (1 - c * h) ^ k) - (1 - Real.exp (-(c * t)))| ≤ 2 * (c * h) := by
      rw [show (1 - (1 - c * h) ^ k) - (1 - Real.exp (-(c * t))) = -((1 - c * h) ^ k - Real.exp (-(c * t))) by ring, abs_neg]
      exact hB
    have hDlow : m / 2 ≤ 1 - (1 - c * h) ^ k := by
      have := (abs_le.1 hDD).1; linarith
    have hr := ratio_close (c := c) (e := 2 * (c * h)) hc.le hAs0 hAs1 hm0 hDlow hDs hA hDD
    rw [emaWeight_kernel c h hh k j]
    refine hr.trans (le_of_eq ?_)
    field_simp; ring
  refine ⟨fun c h k j hc hh hq hjk => ?_, main, fun c h h' δ t s k j k' j' hc hh hh' hδ hq hq' hk hj hk' hj' hjk hjk' hδt => ?_, ?_⟩
  · have hA := pow_sub_exp_le (k - j) (mul_pos hc hh) hq
    have ecast : ((k - j : ℕ) : ℝ) = (k : ℝ) - j := by rw [Nat.cast_sub hjk]
    have : c * h * ((k - j : ℕ) : ℝ) = c * ((k : ℝ) * h - j * h) := by rw [ecast]; ring
    rw [this] at hA
    exact hA
  · have a1 := main c h δ t s k j hc hh hδ hq hk hj hjk hδt
    have a2 := main c h' δ t s k' j' hc hh' hδ hq' hk' hj' hjk' hδt
    rw [abs_sub_comm] at a2
    have := (abs_sub_le _ _ _).trans (add_le_add a1 a2)
    refine this.trans (le_of_eq ?_)
    ring
  · have h2 : Real.exp (-(1 * 1)) ≤ 1 / 2 := by
      rw [show -(1 * 1 : ℝ) = -1 by ring, Real.exp_neg]
      rw [inv_le_comm₀ (Real.exp_pos 1) (by norm_num)]
      linarith [Real.add_one_le_exp (1 : ℝ)]
    refine ⟨1, 1 / 100, 1 / 200, 1, 1, 1 / 2, 100, 50, 200, 100, by norm_num, by norm_num, by norm_num, by norm_num,
      by norm_num, ?_, ?_, by norm_num, by norm_num, by norm_num, by norm_num, by norm_num, by norm_num, by norm_num⟩
    · linarith
    · linarith

end TensorEngine

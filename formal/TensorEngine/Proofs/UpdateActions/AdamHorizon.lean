/- Adam's step on the run's own clock (claim `adam_horizon_bound`): the finite-horizon envelope (10), (11) that the P59
   prompt takes as given and its answer uses as (24) in the upper bracket (50), proved here. With 1 - β₁ = c₁ h,
   1 - β₂ = c₂ h, c₁ h ≤ 1/2, c₂ h ≤ 1/2 and t h ≤ 1, the bias-corrected weights obey w_k ≤ (1 + c₁)/t and
   u_k ≥ e^(-2c₂)/t, so S_t ≤ (1 + c₁) e^(c₂) over every gradient history, with no relation between the betas. Past
   the horizon the bound fails at every ε ≥ 0 (`adamDir_past_horizon`). -/
import TensorEngine.Proofs.UpdateActions.AdamClock

namespace TensorEngine.Rules.Actions

/-- 1 - (1 - x)^t ≥ t x / (1 + t x) for 0 ≤ x ≤ 1: (1 - x)(1 + x) ≤ 1 and Bernoulli. -/
theorem one_sub_pow_ge {x : ℝ} (hx0 : 0 ≤ x) (hx1 : x ≤ 1) (t : ℕ) :
    (t : ℝ) * x / (1 + t * x) ≤ 1 - (1 - x) ^ t := by
  have htx : 0 ≤ (t : ℝ) * x := mul_nonneg (Nat.cast_nonneg t) hx0
  have hpos : 0 < 1 + (t : ℝ) * x := by linarith
  have hb : 1 + (t : ℝ) * x ≤ (1 + x) ^ t := one_add_mul_le_pow (by linarith) t
  have h0 : 0 ≤ (1 - x) ^ t := pow_nonneg (by linarith) t
  have h1 : (1 - x) ^ t * (1 + x) ^ t ≤ 1 := by
    rw [← mul_pow]
    exact pow_le_one₀ (mul_nonneg (by linarith) (by linarith)) (by nlinarith [sq_nonneg x])
  have h3 : (1 - x) ^ t * (1 + t * x) ≤ 1 := (mul_le_mul_of_nonneg_left hb h0).trans h1
  rw [div_le_iff₀ hpos]
  nlinarith

/-- e^(-2y) ≤ 1 - y on 0 ≤ y ≤ 1/2. -/
theorem exp_neg_two_mul_le {y : ℝ} (hy0 : 0 ≤ y) (hy1 : y ≤ 1 / 2) : Real.exp (-(2 * y)) ≤ 1 - y := by
  have he : 2 * y + 1 ≤ Real.exp (2 * y) := Real.add_one_le_exp _
  have hpos : 0 < Real.exp (2 * y) := Real.exp_pos _
  rw [Real.exp_neg, inv_eq_one_div, div_le_iff₀ hpos]
  nlinarith [mul_le_mul_of_nonneg_left he (by linarith : (0 : ℝ) ≤ 1 - y),
    mul_nonneg hy0 (by linarith : (0 : ℝ) ≤ 1 - 2 * y)]

/-- **(11), the first moment's weights:** at most (1 + c)/t on the horizon t x ≤ c, x = 1 - β₁ ≤ 1/2. -/
theorem adamW_le_horizon {x c : ℝ} (hx0 : 0 < x) (hx1 : x ≤ 1 / 2) {t : ℕ} (ht : 1 ≤ t) (htx : (t : ℝ) * x ≤ c)
    (k : ℕ) : adamW (1 - x) t k ≤ (1 + c) / t := by
  have ht0 : (0 : ℝ) < t := Nat.cast_pos.2 (by omega)
  have hP1 : (1 - x) ^ t ≤ 1 := pow_le_one₀ (by linarith) (by linarith)
  have hpos : 0 < 1 - (1 - x) ^ t := sub_pos.2 (pow_lt_one₀ (by linarith) (by linarith) (by omega))
  have hden : (t : ℝ) * x ≤ (1 - (1 - x) ^ t) * (1 + t * x) :=
    (div_le_iff₀ (by nlinarith [mul_pos ht0 hx0] : (0 : ℝ) < 1 + t * x)).1 (one_sub_pow_ge hx0.le (by linarith) t)
  have hlow : (t : ℝ) * x ≤ (1 - (1 - x) ^ t) * (1 + c) := by
    nlinarith [mul_le_mul_of_nonneg_left (by linarith : 1 + (t : ℝ) * x ≤ 1 + c) (sub_nonneg.2 hP1)]
  have hnum : (1 - (1 - x)) * (1 - x) ^ (t - 1 - k) ≤ x := by
    have hp : (1 - x) ^ (t - 1 - k) ≤ 1 := pow_le_one₀ (by linarith) (by linarith)
    nlinarith [mul_nonneg hx0.le (sub_nonneg.2 hp)]
  unfold adamW
  rw [div_le_div_iff₀ hpos ht0]
  nlinarith [mul_le_mul_of_nonneg_right hnum ht0.le]

/-- **(11), the second moment's weights:** at least e^(-2c)/t on the horizon t y ≤ c, y = 1 - β₂ ≤ 1/2. -/
theorem adamW_ge_horizon {y c : ℝ} (hy0 : 0 < y) (hy1 : y ≤ 1 / 2) {t : ℕ} (ht : 1 ≤ t) (hty : (t : ℝ) * y ≤ c)
    (k : ℕ) : Real.exp (-(2 * c)) / t ≤ adamW (1 - y) t k := by
  have ht0 : (0 : ℝ) < t := Nat.cast_pos.2 (by omega)
  have hb0 : 0 < 1 - y := by linarith
  have hb1 : 1 - y < 1 := by linarith
  have hpos : 0 < 1 - (1 - y) ^ t := sub_pos.2 (pow_lt_one₀ hb0.le hb1 (by omega))
  have hber : 1 - (1 - y) ^ t ≤ t * y := by
    have h := one_add_mul_le_pow (a := -y) (by linarith) t
    have e : (1 : ℝ) + -y = 1 - y := by ring
    rw [e] at h
    linarith
  have hexp : Real.exp (-(2 * c)) ≤ (1 - y) ^ t :=
    calc Real.exp (-(2 * c)) ≤ Real.exp ((t : ℝ) * (-(2 * y))) := Real.exp_le_exp.2 (by nlinarith)
      _ = Real.exp (-(2 * y)) ^ t := Real.exp_nat_mul _ t
      _ ≤ (1 - y) ^ t := pow_le_pow_left₀ (Real.exp_pos _).le (exp_neg_two_mul_le hy0.le hy1) t
  have hpow : (1 - y) ^ t ≤ (1 - y) ^ (t - 1 - k) := pow_le_pow_of_le_one hb0.le hb1.le (by omega)
  have hq : 0 ≤ (1 - y) ^ (t - 1 - k) := pow_nonneg hb0.le _
  unfold adamW
  rw [div_le_div_iff₀ ht0 hpos]
  nlinarith [mul_le_mul (hexp.trans hpow) hber hpos.le hq]

/-- **(10): S_t ≤ (1 + c₁) e^(c₂) through the horizon t h ≤ 1**, for every c₁, c₂ > 0 (no β₁² < β₂). -/
theorem adamCS_horizon_le {c1 c2 h : ℝ} (hc1 : 0 < c1) (hc2 : 0 < c2) (hh : 0 < h) (h1 : c1 * h ≤ 1 / 2)
    (h2 : c2 * h ≤ 1 / 2) {t : ℕ} (ht : 1 ≤ t) (hth : (t : ℝ) * h ≤ 1) :
    adamCS (1 - c1 * h) (1 - c2 * h) t ≤ (1 + c1) * Real.exp c2 := by
  have ht0 : (0 : ℝ) < t := Nat.cast_pos.2 (by omega)
  have hx0 : 0 < c1 * h := mul_pos hc1 hh
  have hy0 : 0 < c2 * h := mul_pos hc2 hh
  have htx : (t : ℝ) * (c1 * h) ≤ c1 := by nlinarith [mul_le_mul_of_nonneg_left hth hc1.le]
  have hty : (t : ℝ) * (c2 * h) ≤ c2 := by nlinarith [mul_le_mul_of_nonneg_left hth hc2.le]
  have hF : Real.exp (-(2 * c2)) * (Real.exp c2 * Real.exp c2) = 1 := by
    rw [← Real.exp_add, ← Real.exp_add]
    have e : -(2 * c2) + (c2 + c2) = 0 := by ring
    rw [e, Real.exp_zero]
  have hterm : ∀ k ∈ Finset.range t, adamW (1 - c1 * h) t k ^ 2 / adamW (1 - c2 * h) t k
      ≤ ((1 + c1) * Real.exp c2) ^ 2 / t := fun k _ => by
    have hw0 : 0 ≤ adamW (1 - c1 * h) t k := (adamW_pos (b := 1 - c1 * h) (by linarith) (by linarith) ht k).le
    have hu0 : 0 < adamW (1 - c2 * h) t k :=
      adamW_pos (b := 1 - c2 * h) (by linarith) (by linarith) ht k
    have hwt : adamW (1 - c1 * h) t k * t ≤ 1 + c1 := (le_div_iff₀ ht0).1 (adamW_le_horizon hx0 h1 ht htx k)
    have hut : Real.exp (-(2 * c2)) ≤ adamW (1 - c2 * h) t k * t :=
      (div_le_iff₀ ht0).1 (adamW_ge_horizon hy0 h2 ht hty k)
    have k1 : (adamW (1 - c1 * h) t k * t) ^ 2 ≤ (1 + c1) ^ 2 := pow_le_pow_left₀ (mul_nonneg hw0 ht0.le) hwt 2
    have k2 : (1 + c1) ^ 2 * (Real.exp c2 * Real.exp c2) * Real.exp (-(2 * c2))
        ≤ (1 + c1) ^ 2 * (Real.exp c2 * Real.exp c2) * (adamW (1 - c2 * h) t k * t) :=
      mul_le_mul_of_nonneg_left hut (mul_nonneg (sq_nonneg _) (mul_self_nonneg _))
    have hF' : (1 + c1) ^ 2 * (Real.exp c2 * Real.exp c2) * Real.exp (-(2 * c2)) = (1 + c1) ^ 2 := by
      linear_combination (1 + c1) ^ 2 * hF
    have k3 : adamW (1 - c1 * h) t k ^ 2 * t * t ≤ ((1 + c1) * Real.exp c2) ^ 2 * adamW (1 - c2 * h) t k * t := by
      nlinarith [k1, k2, hF']
    rw [div_le_div_iff₀ hu0 ht0]
    exact le_of_mul_le_mul_right k3 ht0
  have hconst : ∑ _k ∈ Finset.range t, ((1 + c1) * Real.exp c2) ^ 2 / (t : ℝ) = ((1 + c1) * Real.exp c2) ^ 2 := by
    have hne : (t : ℝ) ≠ 0 := ht0.ne'
    rw [Finset.sum_const, Finset.card_range, nsmul_eq_mul]
    field_simp
  unfold adamCS
  calc Real.sqrt (∑ k ∈ Finset.range t, adamW (1 - c1 * h) t k ^ 2 / adamW (1 - c2 * h) t k)
      ≤ Real.sqrt (((1 + c1) * Real.exp c2) ^ 2) := Real.sqrt_le_sqrt ((Finset.sum_le_sum hterm).trans_eq hconst)
    _ = (1 + c1) * Real.exp c2 := Real.sqrt_sq (mul_nonneg (by linarith) (Real.exp_pos _).le)

/-- **The step on the run's own clock: |step| ≤ (1 + c₁) e^(c₂) for every gradient history and every ε ≥ 0**, at
    every count t with t h ≤ 1. -/
theorem abs_adamDir_horizon_le {c1 c2 h ε : ℝ} (hc1 : 0 < c1) (hc2 : 0 < c2) (hh : 0 < h) (h1 : c1 * h ≤ 1 / 2)
    (h2 : c2 * h ≤ 1 / 2) (hε : 0 ≤ ε) (g : ℕ → ℝ) {t : ℕ} (ht : 1 ≤ t) (hth : (t : ℝ) * h ≤ 1) :
    |adamDir (1 - c1 * h) (1 - c2 * h) ε g t| ≤ (1 + c1) * Real.exp c2 :=
  (abs_adamDir_le_cs (b1 := 1 - c1 * h) (b2 := 1 - c2 * h) (by linarith) (by linarith [mul_pos hc1 hh])
    (by linarith) (by linarith [mul_pos hc2 hh]) hε g ht).trans (adamCS_horizon_le hc1 hc2 hh h1 h2 ht hth)

/-- **An unstable pair is unbounded at every ε ≥ 0:** the extremal history scaled by Mε + 1 swamps ε. -/
theorem adamDir_unbounded_eps {a b ε : ℝ} (ha0 : 0 ≤ a) (ha1 : a < 1) (hb0 : 0 < b) (hb1 : b < 1)
    (hba : b ≤ a ^ 2) (hε : 0 ≤ ε) {M : ℝ} (hM : 0 ≤ M) : ∃ t g, 1 ≤ t ∧ M < |adamDir a b ε g t| := by
  obtain ⟨t, ht, hS⟩ := adamCS_unbounded ha0 ha1 hb0 hb1 hba (M + 1)
  have hL : 0 ≤ M * ε + 1 := by positivity
  refine ⟨t, fun k => (M * ε + 1) * (adamW a t k / adamW b t k), ht, ?_⟩
  rw [adamDir_extremal hb0 hb1 hL ht]
  set S := adamCS a b t
  have hden : 0 < (M * ε + 1) * S + ε := by nlinarith
  have hgap : 0 < S * (S - M) - 1 := by nlinarith
  have key : M < (M * ε + 1) * S ^ 2 / ((M * ε + 1) * S + ε) := by
    rw [lt_div_iff₀ hden]
    nlinarith [mul_nonneg hL hgap.le]
  exact lt_of_lt_of_le key (le_abs_self _)

/-- **The horizon is needed:** on the clocks c₁ = 1, c₂ = 2 (β₂ ≤ β₁² at every h) the step exceeds every M ≥ 2 e² at
    every ε ≥ 0, and only at counts past the horizon. -/
theorem adamDir_past_horizon {h ε : ℝ} (hh : 0 < h) (hh1 : h ≤ 1 / 4) (hε : 0 ≤ ε) {M : ℝ}
    (hM : 2 * Real.exp 2 ≤ M) :
    ∃ (t : ℕ) (g : ℕ → ℝ), 1 < (t : ℝ) * h ∧ M < |adamDir (1 - 1 * h) (1 - 2 * h) ε g t| := by
  obtain ⟨t, g, ht, hgt⟩ := adamDir_unbounded_eps (a := 1 - 1 * h) (b := 1 - 2 * h) (by linarith) (by linarith)
    (by linarith) (by linarith) (by nlinarith [sq_nonneg h]) hε
    (M := M) (by linarith [Real.exp_pos 2])
  refine ⟨t, g, ?_, hgt⟩
  by_contra hle
  have hbound := abs_adamDir_horizon_le (c1 := 1) (c2 := 2) (by norm_num) (by norm_num) hh (by linarith)
    (by linarith) hε g ht (not_lt.1 hle)
  linarith

end TensorEngine.Rules.Actions

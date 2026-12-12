import TensorEngine.Proofs.VardimRate.BorelTails.SingleRow

open MeasureTheory ProbabilityTheory
open scoped ENNReal

noncomputable section

namespace TensorEngine.VardimReal.BorelTails

/-- It is enough to lower bound the row probability: the union already saturates when np ≥ 1. -/
private lemma union_lower (n : ℕ) {p : ℝ≥0∞} (hp : p ≤ 1) {u : ℝ}
    (hu : 0 ≤ u) (hu' : u ≤ 1) (hl : u ≤ n * p.toReal) :
    ENNReal.ofReal (u / 8) ≤ (1 - (1 - p)^n) / 4 := by
  let r := p.toReal
  have hr : r ≤ 1 := by simpa [r] using ENNReal.toReal_mono ENNReal.one_ne_top hp
  have he : (1-r)^n ≤ (1+u)⁻¹ := by
    calc
      _ ≤ Real.exp (-r) ^ n := pow_le_pow_left₀ (by linarith)
        (by linarith [Real.add_one_le_exp (-r)]) _
      _ = (Real.exp (n*r))⁻¹ := by rw [← Real.exp_nat_mul, mul_neg, Real.exp_neg]
      _ ≤ _ := by
        apply (inv_le_inv₀ (Real.exp_pos _) (by positivity)).2
        change 1 + u ≤ Real.exp (n*r)
        unfold r
        linarith [Real.add_one_le_exp ((n:ℝ)*p.toReal)]
  have hpow : (1-p)^n ≤ 1 := pow_le_one₀ zero_le tsub_le_self
  apply (ENNReal.ofReal_le_iff_le_toReal (by finiteness)).2
  rw [ENNReal.toReal_div, ENNReal.toReal_sub_of_le hpow ENNReal.one_ne_top, ENNReal.toReal_pow,
    ENNReal.toReal_sub_of_le hp ENNReal.one_ne_top, ENNReal.toReal_one]
  norm_num
  have hh : (1+u)⁻¹ ≤ 1-u/2 := by
    rw [inv_le_iff_one_le_mul₀ (by positivity)]
    nlinarith
  change u / 8 ≤ (1 - (1-r)^n) / 4
  linarith

/-- Gaussian tail selection at the 25/9 log threshold. -/
lemma gaussian_selection (M : ℝ) (hM : 1 ≤ M) :
    ∃ c > (0 : ℝ), ∃ N : ℕ, ∀ n : ℕ, N ≤ n →
      ENNReal.ofReal (c * (n : ℝ)^(-(7/18 : ℝ)) / Real.sqrt (Real.log (2+n))) ≤
        (1 - (1 - gaussianReal 0 1 {x | Real.log (M*n) / (9/25) ≤ x^2})^n) / 4 := by
  let g := (Real.sqrt (2*Real.pi))⁻¹
  let A := Real.exp (-(25/18)*Real.log M - 2)
  have hg : 0 < g := by
    unfold g
    positivity
  have hA : 0 < A := Real.exp_pos _
  let b := min 1 (g * A / 3)
  have hb : 0 < b := lt_min one_pos (by positivity)
  obtain ⟨N,hN⟩ := exists_nat_ge (max M (Real.exp 1))
  refine ⟨b/8, by positivity, N, fun n hn => ?_⟩
  let x := (n : ℝ)
  have hx : max M (Real.exp 1) ≤ x := hN.trans (Nat.cast_le.2 hn)
  have hm := (le_max_left _ _).trans hx
  have hx₁ := hM.trans hm
  have hx₀ := zero_lt_one.trans_le hx₁
  have hM₀ := zero_lt_one.trans_le hM
  have hlog : 1 ≤ Real.log x := (Real.le_log_iff_exp_le hx₀).2 ((le_max_right _ _).trans hx)
  let L := Real.sqrt (Real.log (2+x))
  let t := Real.sqrt (Real.log (M*x) / (9/25))
  have hl := Real.log_le_log hx₀ (show x ≤ 2+x by linarith)
  have hL : 1 ≤ L := by
    simpa only [Real.sqrt_one] using Real.sqrt_le_sqrt (hlog.trans hl)
  have hlM := Real.log_nonneg hM
  have hlogM := Real.log_le_log hM₀ hm
  have hlog' := Real.log_mul hM₀.ne' hx₀.ne'
  have ht : 1 ≤ t := by
    simpa only [Real.sqrt_one] using Real.sqrt_le_sqrt (show 1 ≤ Real.log (M*x)/(9/25) by linarith)
  have ht₀ := zero_lt_one.trans_le ht
  have hL₀ := zero_lt_one.trans_le hL
  have ht₂ : t^2 = Real.log (M*x)/(9/25) := Real.sq_sqrt (by linarith)
  have htL : t ≤ 3 * L := by
    have hl₂ : L^2 = Real.log (2+x) := Real.sq_sqrt (by linarith)
    nlinarith
  let s := x ^ (-(7/18 : ℝ))
  have hs : 0 < s := Real.rpow_pos_of_pos hx₀ _
  have hs₁ : s ≤ 1 := Real.rpow_le_one_of_one_le_of_nonpos hx₁ (by norm_num)
  let p := gaussianReal 0 1 {y | Real.log (M*x)/(9/25) ≤ y^2}
  have hp : g * t⁻¹ * Real.exp (-((t+t⁻¹)^2/2)) ≤ p.toReal := by
    apply (ENNReal.ofReal_le_iff_le_toReal (measure_ne_top _ _)).1
    refine (gaussian_short_interval t ht).trans (measure_mono fun y hy => ?_)
    exact ht₂.ge.trans (pow_le_pow_left₀ ht₀.le hy.1 2)
  have hex : A * s ≤ x * Real.exp (-((t+t⁻¹)^2/2)) := by
    have ht' : t⁻¹ ≤ 1 := inv_le_one_of_one_le₀ ht
    have ht'' : 0 < t⁻¹ := inv_pos.2 ht₀
    have hsq : (t+t⁻¹)^2 ≤ t^2+3 := by nlinarith [mul_inv_cancel₀ ht₀.ne']
    unfold A s
    rw [Real.rpow_def_of_pos hx₀, ← Real.exp_add, ← Real.exp_log hx₀,
      Real.log_exp, ← Real.exp_add]
    apply Real.exp_le_exp.2
    linarith
  have hu : b * s / L ≤ 1 := div_le_one_of_le₀
    (((mul_le_of_le_one_left hs.le (min_le_left _ _)).trans hs₁).trans hL) hL₀.le
  have hlow : b * s / L ≤ x * p.toReal := by
    calc
      _ ≤ g * A / 3 * s / L := by
        gcongr
        exact min_le_right _ _
      _ = (g * (3*L)⁻¹) * (A*s) := by ring
      _ ≤ (g * t⁻¹) * (x * Real.exp (-((t+t⁻¹)^2/2))) :=
        mul_le_mul (mul_le_mul_of_nonneg_left ((inv_le_inv₀ (by positivity) ht₀).2 htL) hg.le) hex (by positivity) (by positivity)
      _ = x * (g * t⁻¹ * Real.exp (-((t+t⁻¹)^2/2))) := by ring
      _ ≤ _ := mul_le_mul_of_nonneg_left hp hx₀.le
  change ENNReal.ofReal (b / 8 * s / L) ≤ (1 - (1 - p)^n) / 4
  rw [show b / 8 * s / L = b * s / L / 8 by ring]
  exact union_lower n prob_le_one (by positivity) hu hlow

end TensorEngine.VardimReal.BorelTails

/- The weight algebra of two bias-corrected EMA rows (`Ops.emaWeights`): the Cauchy–Schwarz constant
   (Σ a²/c) (Σ c²) ≤ M Σ a² of `frozen_ratio_rms`. -/
import Mathlib.Analysis.SpecialFunctions.Pow.Real
import TensorEngine.OpsReal.Updates

open Finset

namespace TensorEngine

lemma sum_fin_lag (n : ℕ) (f : ℕ → ℝ) : ∑ k : Fin n, f (n - 1 - (k : ℕ)) = ∑ j ∈ range n, f j := by
  rw [← Finset.sum_range_reflect f n, ← Fin.sum_univ_eq_sum_range (fun k => f (n - 1 - k)) n]

lemma ema_weights_lag (b : ℝ) (n : ℕ) (k : Fin n) : Ops.emaWeights b n k = (1 - b) * b ^ (n - 1 - (k : ℕ)) / (1 - b ^ n) := by
  simp only [Ops.emaWeights, Ops.emaWeight]; rw [show n - ((k : ℕ) + 1) = n - 1 - (k : ℕ) by omega]

lemma geom_sum_lt_one {x : ℝ} (N : ℕ) (hx1 : x < 1) :
    ∑ j ∈ range N, x ^ j = (1 - x ^ N) / (1 - x) := by
  rw [eq_div_iff (by linarith)]
  exact geom_sum_mul_neg x N

/-- Geometric sums of ratio p/y against p: S ≤ 2 (1 - p)/(1 - p/y) T. -/
lemma geom_ratio {p y : ℝ} (N : ℕ) (hp0 : 0 ≤ p) (hpy : p < y) (hy : y < 1) :
    ∑ j ∈ range N, (p / y) ^ j ≤ 2 * (1 - p) / (1 - p / y) * ∑ j ∈ range N, p ^ j := by
  have hy0 : 0 < y := hp0.trans_lt hpy
  have hq : p / y < 1 := by rw [div_lt_one hy0]; exact hpy
  have hq0 : 0 ≤ p / y := by positivity
  have hp1 : p < 1 := hpy.trans hy
  have hqp : p ≤ p / y := by
    rw [le_div_iff₀ hy0]; nlinarith
  have h1q : 0 < 1 - p / y := by linarith
  have h1p : 0 < 1 - p := by linarith
  have hT : 0 ≤ ∑ j ∈ range N, p ^ j := Finset.sum_nonneg fun j _ => pow_nonneg hp0 j
  by_cases hcase : p ^ N ≤ 1 / 2
  · have hS : ∑ j ∈ range N, (p / y) ^ j ≤ 1 / (1 - p / y) := by
      rw [geom_sum_lt_one N hq]
      apply div_le_div_of_nonneg_right _ h1q.le
      linarith [pow_nonneg hq0 N]
    have hTmul : (∑ j ∈ range N, p ^ j) * (1 - p) = 1 - p ^ N := geom_sum_mul_neg p N
    calc ∑ j ∈ range N, (p / y) ^ j ≤ 1 / (1 - p / y) := hS
      _ ≤ 2 * (1 - p) / (1 - p / y) * ∑ j ∈ range N, p ^ j := by
        rw [div_mul_eq_mul_div, div_le_div_iff_of_pos_right h1q]
        nlinarith
  · have hyN : 1 / 2 < y ^ N := lt_of_not_ge hcase |>.trans_le (pow_le_pow_left₀ hp0 hpy.le N)
    have hterm : ∀ j ∈ range N, (p / y) ^ j ≤ 2 * p ^ j := by
      intro j hj
      have hjN : y ^ N ≤ y ^ j := pow_le_pow_of_le_one hy0.le hy.le (Finset.mem_range.1 hj).le
      rw [div_pow, div_le_iff₀ (pow_pos hy0 j)]
      have := pow_nonneg hp0 j
      nlinarith
    have h2 : (2 : ℝ) ≤ 2 * (1 - p) / (1 - p / y) := by
      rw [le_div_iff₀ h1q]; nlinarith
    calc ∑ j ∈ range N, (p / y) ^ j ≤ ∑ j ∈ range N, 2 * p ^ j := Finset.sum_le_sum hterm
      _ = 2 * ∑ j ∈ range N, p ^ j := by rw [Finset.mul_sum]
      _ ≤ _ := mul_le_mul_of_nonneg_right h2 hT


/-- The squared weights of a bias-corrected EMA row. -/
lemma ema_weights_sq_sum_lag {b : ℝ} (n : ℕ) :
    ∑ k : Fin n, Ops.emaWeights b n k ^ 2 = (1 - b) ^ 2 / (1 - b ^ n) ^ 2 * ∑ j ∈ range n, (b ^ 2) ^ j := by
  have := sum_fin_lag n (fun j => ((1 - b) * b ^ j / (1 - b ^ n)) ^ 2)
  simp only [ema_weights_lag] at *
  rw [this, Finset.mul_sum]
  refine Finset.sum_congr rfl fun j _ => ?_
  rw [div_pow, mul_pow, ← pow_mul, ← pow_mul, mul_comm 2 j]
  ring

/-- **T3.** The weight algebra behind the Cauchy–Schwarz constant. -/
theorem ema_weight_ratio {b1 b2 : ℝ} {n : ℕ} (hb1 : 0 ≤ b1) (hlt : b1 ^ 2 < b2) (hb2 : b2 < 1) :
    (∑ k : Fin n, Ops.emaWeights b1 n k ^ 2 / Ops.emaWeights b2 n k) * ∑ k : Fin n, Ops.emaWeights b2 n k ^ 2 ≤
      2 * (1 - b1 ^ 2) / (b2 - b1 ^ 2) * ∑ k : Fin n, Ops.emaWeights b1 n k ^ 2 := by
  rcases Nat.eq_zero_or_pos n with rfl | hn
  · simp
  have hb20 : 0 < b2 := (sq_nonneg b1).trans_lt hlt
  have hb11 : b1 < 1 := by nlinarith
  have hP : 0 < 1 - b1 ^ n := by linarith [pow_lt_one₀ hb1 hb11 hn.ne']
  have hQ : 0 < 1 - b2 ^ n := by linarith [pow_lt_one₀ hb20.le hb2 hn.ne']
  have h1b2 : 0 < 1 - b2 := by linarith
  -- the three sums over lags
  have hS : ∑ k : Fin n, Ops.emaWeights b1 n k ^ 2 / Ops.emaWeights b2 n k =
      (1 - b1) ^ 2 / (1 - b1 ^ n) ^ 2 * ((1 - b2 ^ n) / (1 - b2)) * ∑ j ∈ range n, (b1 ^ 2 / b2) ^ j := by
    have := sum_fin_lag n (fun j => ((1 - b1) * b1 ^ j / (1 - b1 ^ n)) ^ 2 /
      ((1 - b2) * b2 ^ j / (1 - b2 ^ n)))
    simp only [ema_weights_lag] at *
    rw [this, Finset.mul_sum]
    refine Finset.sum_congr rfl fun j _ => ?_
    have : b2 ^ j ≠ 0 := (pow_pos hb20 j).ne'
    have e1 : (b1 ^ j) ^ 2 = (b1 ^ 2) ^ j := by rw [← pow_mul, ← pow_mul, mul_comm]
    rw [div_pow, mul_pow, e1, div_pow (b1 ^ 2) b2 j]
    field_simp
  have hC : ∑ k : Fin n, Ops.emaWeights b2 n k ^ 2 ≤ (1 - b2) / (1 - b2 ^ n) := by
    rw [ema_weights_sq_sum_lag]
    have hU : ∑ j ∈ range n, (b2 ^ 2) ^ j ≤ ∑ j ∈ range n, b2 ^ j :=
      Finset.sum_le_sum fun j _ => by
        have e1 : (b2 ^ 2) ^ j = (b2 ^ j) ^ 2 := by rw [← pow_mul, ← pow_mul, mul_comm]
        have h0 := pow_nonneg hb20.le j
        have h1 := pow_le_one₀ hb20.le hb2.le (n := j)
        rw [e1]; nlinarith
    have hG : ∑ j ∈ range n, b2 ^ j = (1 - b2 ^ n) / (1 - b2) := geom_sum_lt_one n hb2
    calc (1 - b2) ^ 2 / (1 - b2 ^ n) ^ 2 * ∑ j ∈ range n, (b2 ^ 2) ^ j
        ≤ (1 - b2) ^ 2 / (1 - b2 ^ n) ^ 2 * ((1 - b2 ^ n) / (1 - b2)) :=
          mul_le_mul_of_nonneg_left (hU.trans_eq hG) (by positivity)
      _ = (1 - b2) / (1 - b2 ^ n) := by field_simp
  have hq : ∑ j ∈ range n, (b1 ^ 2 / b2) ^ j ≤ 2 * (1 - b1 ^ 2) / (b2 - b1 ^ 2) * ∑ j ∈ range n, (b1 ^ 2) ^ j := by
    refine (geom_ratio n (sq_nonneg b1) hlt hb2).trans ?_
    apply mul_le_mul_of_nonneg_right _ (Finset.sum_nonneg fun j _ => pow_nonneg (sq_nonneg b1) j)
    have h1 : 0 < 1 - b1 ^ 2 / b2 := by rw [sub_pos, div_lt_one hb20]; exact hlt
    have hd : 1 - b1 ^ 2 / b2 = (b2 - b1 ^ 2) / b2 := by field_simp
    rw [hd, div_div_eq_mul_div]
    apply div_le_div_of_nonneg_right _ (by linarith)
    have : 0 < 1 - b1 ^ 2 := by linarith
    nlinarith
  rw [hS, ema_weights_sq_sum_lag (b := b1) n]
  have hK : 0 ≤ (1 - b1) ^ 2 / (1 - b1 ^ n) ^ 2 * ((1 - b2 ^ n) / (1 - b2)) := by positivity
  calc (1 - b1) ^ 2 / (1 - b1 ^ n) ^ 2 * ((1 - b2 ^ n) / (1 - b2)) * (∑ j ∈ range n, (b1 ^ 2 / b2) ^ j) *
        ∑ k : Fin n, Ops.emaWeights b2 n k ^ 2
      ≤ (1 - b1) ^ 2 / (1 - b1 ^ n) ^ 2 * ((1 - b2 ^ n) / (1 - b2)) * (∑ j ∈ range n, (b1 ^ 2 / b2) ^ j) *
          ((1 - b2) / (1 - b2 ^ n)) := by
        apply mul_le_mul_of_nonneg_left hC
        exact mul_nonneg hK (Finset.sum_nonneg fun j _ => by positivity)
    _ = (1 - b1) ^ 2 / (1 - b1 ^ n) ^ 2 * ∑ j ∈ range n, (b1 ^ 2 / b2) ^ j := by field_simp
    _ ≤ (1 - b1) ^ 2 / (1 - b1 ^ n) ^ 2 * (2 * (1 - b1 ^ 2) / (b2 - b1 ^ 2) * ∑ j ∈ range n, (b1 ^ 2) ^ j) :=
        mul_le_mul_of_nonneg_left hq (by positivity)
    _ = _ := by ring

/-- Along one clock (b1 = 1 - h, b2 = 1 - κ h, κ < 1) the constant stays below 2 / (1 - κ). -/
theorem clock_ratio_bound {h κ : ℝ} (hh : 0 < h) (hh1 : h ≤ 1) (hκ : 0 ≤ κ) (hκ1 : κ < 1) :
    2 * (1 - (1 - h) ^ 2) / ((1 - κ * h) - (1 - h) ^ 2) ≤ 2 / (1 - κ) := by
  have hd : 0 < (1 - κ * h) - (1 - h) ^ 2 := by nlinarith
  rw [div_le_div_iff₀ hd (by linarith)]
  nlinarith [mul_nonneg hκ (sub_nonneg.2 hh1), mul_pos hh hh]

end TensorEngine

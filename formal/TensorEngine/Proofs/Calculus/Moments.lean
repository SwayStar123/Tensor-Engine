import Mathlib.Analysis.Real.Sqrt
import Mathlib.Basic.Real.Sign
import Mathlib.Probability.Moments.Basic
import Mathlib.Algebra.BigOperators.Ring.Finset

/-! Exponential moving sums (SGD momentum, Adam / Lion moments) and Adam's second-moment scaling. -/

open MeasureTheory ProbabilityTheory

namespace TensorEngine

open Matrix Polynomial

/-- Closed form of a zero-initialised exponential moving sum `m_{t+1} = β m_t + w x_t`. -/
lemma ema_closed (β w : ℝ) (x m : ℕ → ℝ) (h0 : m 0 = 0) (hrec : ∀ t, m (t + 1) = β * m t + w * x t) :
    ∀ t, m t = w * ∑ j ∈ Finset.range t, β ^ (t - 1 - j) * x j := by
  intro t
  induction t with
  | zero => simp [h0]
  | succ t ih =>
    have hs : ∑ j ∈ Finset.range t, β ^ (t + 1 - 1 - j) * x j
        = β * ∑ j ∈ Finset.range t, β ^ (t - 1 - j) * x j := by
      rw [Finset.mul_sum]
      refine Finset.sum_congr rfl fun j hj => ?_
      have hj' := Finset.mem_range.mp hj
      have : t + 1 - 1 - j = (t - 1 - j) + 1 := by omega
      rw [this, pow_succ]
      ring
    rw [hrec, ih, Finset.sum_range_succ, hs]
    simp
    ring

/-- Scaling every input of a zero-initialised exponential moving sum by `c` scales the sum by `c`. -/
lemma ema_scale (β w c : ℝ) (x m m' : ℕ → ℝ) (h0 : m 0 = 0) (h0' : m' 0 = 0)
    (hrec : ∀ t, m (t + 1) = β * m t + w * x t)
    (hrec' : ∀ t, m' (t + 1) = β * m' t + w * (c * x t)) : ∀ t, m' t = c * m t := by
  intro t
  induction t with
  | zero => simp [h0, h0']
  | succ t ih =>
    rw [hrec', hrec, ih]
    ring

lemma sqrt_sq_mul {c : ℝ} (hc : 0 < c) (y : ℝ) : Real.sqrt (c ^ 2 * y) = c * Real.sqrt y := by
  rw [Real.sqrt_mul (sq_nonneg c), Real.sqrt_sq hc.le]

/-- The second moment of scaled gradients is scaled by `c²`. -/
lemma second_moment_scale (b2 c : ℝ) (g v v' : ℕ → ℝ) (hv0 : v 0 = 0) (hv0' : v' 0 = 0)
    (hv : ∀ t, v (t + 1) = b2 * v t + (1 - b2) * g t ^ 2)
    (hv' : ∀ t, v' (t + 1) = b2 * v' t + (1 - b2) * (c * g t) ^ 2) : ∀ t, v' t = c ^ 2 * v t :=
  ema_scale b2 (1 - b2) (c ^ 2) (fun t => g t ^ 2) v v' hv0 hv0' hv (fun t => by rw [hv' t, mul_pow])

/-- Scaling a block's gradients by `c` and `e` by `c ^ 2` scales the block sum of `g ^ 2 + e` by `c ^ 2`. -/
lemma sum_sq_add_scale {ι : Type*} (s : Finset ι) (f : ι → ℝ) (c e : ℝ) :
    ∑ j ∈ s, ((c * f j) ^ 2 + c ^ 2 * e) = c ^ 2 * ∑ j ∈ s, (f j ^ 2 + e) := by
  rw [Finset.mul_sum]
  exact Finset.sum_congr rfl (fun _ _ => by ring)

/-- The block EMAs of `g ^ 2 + e` scale by `c ^ 2` (`x` the block's input, scaled the same way). -/
lemma block_ema_scale (b2 c2 : ℝ) (x x' : ℕ → ℝ) (v v' : ℕ → ℝ) (h0 : v 0 = 0) (h0' : v' 0 = 0)
    (hx : ∀ t, x' t = c2 * x t)
    (hv : ∀ t, v (t + 1) = b2 * v t + (1 - b2) * x t)
    (hv' : ∀ t, v' (t + 1) = b2 * v' t + (1 - b2) * x' t) : ∀ t, v' t = c2 * v t :=
  ema_scale b2 (1 - b2) c2 x v v' h0 h0' hv (fun t => by rw [hv', hx])

/-- `n` times the mean of `n` terms is their sum (both sides `0` at `n = 0`). -/
lemma natCast_mul_sum_div {n : ℕ} (f : Fin n → ℝ) : (n : ℝ) * ((∑ j, f j) / n) = ∑ j, f j := by
  rcases n.eq_zero_or_pos with rfl | hn
  · simp
  · field_simp

/-- Summed over `i`, EMAs of `x t i` are the EMA of `∑ i, x t i`. -/
lemma sum_ema {m : ℕ} (b2 : ℝ) (x : ℕ → Fin m → ℝ) (s : ℕ → ℝ) (v : ℕ → Fin m → ℝ) (hs0 : s 0 = 0)
    (hv0 : ∀ i, v 0 i = 0) (hs : ∀ t, s (t + 1) = b2 * s t + (1 - b2) * ∑ i, x t i)
    (hv : ∀ t i, v (t + 1) i = b2 * v t i + (1 - b2) * x t i) : ∀ t, ∑ i, v t i = s t := fun t =>
  (ema_scale b2 (1 - b2) 1 (fun t => ∑ i, x t i) s (fun t => ∑ i, v t i) hs0 (by simp [hv0]) hs
    (fun t => by simp only [hv, Finset.sum_add_distrib, ← Finset.mul_sum, one_mul]) t).trans (one_mul _)

/-- `n` times the sum of the row EMAs of `mean_j x` is the EMA of `∑ i, ∑ j, x`. -/
lemma rows_mean_ema {m n : ℕ} (b2 : ℝ) (x : ℕ → Fin m → Fin n → ℝ) (s : ℕ → ℝ) (v : ℕ → Fin m → ℝ)
    (hs0 : s 0 = 0) (hv0 : ∀ i, v 0 i = 0) (hs : ∀ t, s (t + 1) = b2 * s t + (1 - b2) * ∑ i, ∑ j, x t i j)
    (hv : ∀ t i, v (t + 1) i = b2 * v t i + (1 - b2) * ((∑ j, x t i j) / n)) :
    ∀ t, (n : ℝ) * ∑ i, v t i = s t := fun t => by
  rw [Finset.mul_sum]
  refine sum_ema b2 (fun t i => ∑ j, x t i j) s (fun t i => n * v t i) hs0 (by simp [hv0]) hs (fun t i => ?_) t
  rw [hv, mul_add, mul_left_comm (n : ℝ) (1 - b2), natCast_mul_sum_div]
  ring

/-- Adafactor's `V = R Cᵀ / ∑ R` sums to the EMA of `∑ i, ∑ j, x`, as do `R` and `C` (`V = 0` while `∑ R = 0`). -/
lemma factored_sum_ema {m n : ℕ} (b2 : ℝ) (x : ℕ → Fin m → Fin n → ℝ) (s : ℕ → ℝ) (R : ℕ → Fin m → ℝ)
    (C : ℕ → Fin n → ℝ) (hs0 : s 0 = 0) (hR0 : ∀ i, R 0 i = 0) (hC0 : ∀ j, C 0 j = 0)
    (hs : ∀ t, s (t + 1) = b2 * s t + (1 - b2) * ∑ i, ∑ j, x t i j)
    (hR : ∀ t i, R (t + 1) i = b2 * R t i + (1 - b2) * ∑ j, x t i j)
    (hC : ∀ t j, C (t + 1) j = b2 * C t j + (1 - b2) * ∑ i, x t i j) :
    ∀ t, ∑ i, R t i = s t ∧ ∑ j, C t j = s t ∧ ∑ i, ∑ j, (R t i / ∑ k, R t k) * C t j = s t := by
  intro t
  have hr := sum_ema b2 (fun t i => ∑ j, x t i j) s R hs0 hR0 hs hR t
  have hc := sum_ema b2 (fun t j => ∑ i, x t i j) s C hs0 hC0 (fun t => by rw [hs, Finset.sum_comm]) hC t
  refine ⟨hr, hc, ?_⟩
  simp only [← Finset.mul_sum, ← Finset.sum_mul, ← Finset.sum_div, hc]
  by_cases h : ∑ k, R t k = 0
  · rw [h, div_zero, zero_mul, ← hr, h]
  · rw [div_self h, one_mul]

/-- Each term of `m_t = (1 - b1) Σ_j b1^(t-1-j) g_j` is dominated by the second moment's. -/
lemma adam_abs_m_le (b1 b2 : ℝ) (hb1 : 0 ≤ b1) (hb1' : b1 < 1) (hb2 : 0 < b2) (hb2' : b2 < 1)
    (g m v : ℕ → ℝ) (hm0 : m 0 = 0) (hv0 : v 0 = 0)
    (hm : ∀ t, m (t + 1) = b1 * m t + (1 - b1) * g t)
    (hv : ∀ t, v (t + 1) = b2 * v t + (1 - b2) * g t ^ 2) (t : ℕ) :
    |m t| ≤ (1 - b1) * (∑ k ∈ Finset.range t, (b1 / Real.sqrt b2) ^ k) * Real.sqrt (v t / (1 - b2)) := by
  have hm_closed := ema_closed b1 (1 - b1) g m hm0 hm t
  have hv_closed := ema_closed b2 (1 - b2) (fun j => g j ^ 2) v hv0 hv t
  set V : ℝ := ∑ j ∈ Finset.range t, b2 ^ (t - 1 - j) * g j ^ 2 with hV
  have h1b2 : 0 < 1 - b2 := by linarith
  have h1b1 : 0 < 1 - b1 := by linarith
  have hvV : v t / (1 - b2) = V := by rw [hv_closed]; field_simp
  rw [hvV]
  have hsb2 : 0 < Real.sqrt b2 := Real.sqrt_pos.mpr hb2
  -- every single term is at most the whole sum
  have hterm : ∀ j ∈ Finset.range t, |g j| ≤ Real.sqrt V / Real.sqrt b2 ^ (t - 1 - j) := by
    intro j hj
    have hpos : 0 < Real.sqrt b2 ^ (t - 1 - j) := pow_pos hsb2 _
    rw [le_div_iff₀ hpos, mul_comm]
    have hsq : (Real.sqrt b2 ^ (t - 1 - j) * |g j|) ^ 2 ≤ V := by
      rw [mul_pow, sq_abs, ← pow_mul, mul_comm (t - 1 - j) 2, pow_mul, Real.sq_sqrt hb2.le]
      exact Finset.single_le_sum (f := fun j => b2 ^ (t - 1 - j) * g j ^ 2)
        (fun i _ => mul_nonneg (pow_nonneg hb2.le _) (sq_nonneg _)) hj
    exact le_trans (le_abs_self _) (Real.abs_le_sqrt hsq)
  rw [hm_closed, abs_mul, abs_of_pos h1b1]
  have hsum : |∑ j ∈ Finset.range t, b1 ^ (t - 1 - j) * g j|
      ≤ Real.sqrt V * ∑ j ∈ Finset.range t, (b1 / Real.sqrt b2) ^ (t - 1 - j) := by
    refine le_trans (Finset.abs_sum_le_sum_abs _ _) ?_
    rw [Finset.mul_sum]
    refine Finset.sum_le_sum fun j hj => ?_
    rw [abs_mul, abs_of_nonneg (pow_nonneg hb1 _), div_pow, ← mul_div_assoc, mul_comm (Real.sqrt V),
      mul_div_assoc]
    exact mul_le_mul_of_nonneg_left (hterm j hj) (pow_nonneg hb1 _)
  rw [Finset.sum_range_reflect (fun k => (b1 / Real.sqrt b2) ^ k) t] at hsum
  calc (1 - b1) * |∑ j ∈ Finset.range t, b1 ^ (t - 1 - j) * g j|
      ≤ (1 - b1) * (Real.sqrt V * ∑ k ∈ Finset.range t, (b1 / Real.sqrt b2) ^ k) :=
        mul_le_mul_of_nonneg_left hsum h1b1.le
    _ = (1 - b1) * (∑ k ∈ Finset.range t, (b1 / Real.sqrt b2) ^ k) * Real.sqrt V := by ring

end TensorEngine

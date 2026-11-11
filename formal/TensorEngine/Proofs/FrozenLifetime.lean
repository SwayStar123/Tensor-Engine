/- Proofs for `tensor_engine/claims/frozen_lifetime.py`: the lifetime of one step's gradient innovation through the
   executed heavy-ball SGD run at a frozen gradient law. -/
import TensorEngine.Generated.FrozenLifetime
import Mathlib.Analysis.Convex.SpecificFunctions.Basic
import TensorEngine.Proofs.GaussIid

open MeasureTheory ProbabilityTheory

namespace TensorEngine

/-- Replacing the gradient at step j by `v` moves the buffer after s steps by b^(s-1-j) (v - g_j) once j < s. -/
lemma sgdBuf_update (b : ℝ) (g : ℕ → ℝ) (j : ℕ) (v : ℝ) (s : ℕ) :
    Rules.Actions.sgdBuf b (Function.update g j v) s =
      Rules.Actions.sgdBuf b g s + if j < s then b ^ (s - 1 - j) * (v - g j) else 0 := by
  induction s with
  | zero => simp [Rules.Actions.sgdBuf]
  | succ s ih =>
    rw [Rules.Actions.sgdBuf, Rules.Actions.sgdBuf, ih]
    rcases lt_trichotomy j s with h | h | h
    · have e : s - j = (s - 1 - j) + 1 := by omega
      simp [h, Nat.lt_succ_of_lt h, Function.update_of_ne h.ne', e, pow_succ]
      ring
    · subst h
      simp
    · have h1 : ¬ j < s := by omega
      have h2 : ¬ j < s + 1 := by omega
      simp [h1, h2, Function.update_of_ne h.ne]

/-- The run's total buffer change from the replacement: the sum over k < K of the added terms. -/
lemma sum_update_buf (b : ℝ) (g : ℕ → ℝ) (j K : ℕ) (v : ℝ) (hj : j < K) :
    ∑ k ∈ Finset.range K, Rules.Actions.sgdBuf b (Function.update g j v) (k + 1) =
      ∑ k ∈ Finset.range K, Rules.Actions.sgdBuf b g (k + 1) + (∑ i ∈ Finset.range (K - j), b ^ i) * (v - g j) := by
  simp only [sgdBuf_update, Finset.sum_add_distrib]
  congr 1
  obtain ⟨n, rfl⟩ : ∃ n, K = j + n := ⟨K - j, by omega⟩
  rw [Finset.sum_range_add, Nat.add_sub_cancel_left, Finset.sum_mul]
  have h0 : ∑ k ∈ Finset.range j, (if j < k + 1 then b ^ (k + 1 - 1 - j) * (v - g j) else 0) = 0 :=
    Finset.sum_eq_zero fun k hk => by
      have := Finset.mem_range.1 hk
      simp [show ¬ j < k + 1 by omega]
  rw [h0, zero_add]
  refine Finset.sum_congr rfl fun i _ => ?_
  simp only [show j < j + i + 1 by omega, ite_true]
  congr 2
  omega

lemma one_sub_exp_neg_ge {x : ℝ} (hx0 : 0 ≤ x) (hx1 : x ≤ 1) :
    (1 - Real.exp (-1)) * x ≤ 1 - Real.exp (-x) := by
  have := convexOn_exp.2 (Set.mem_univ (0 : ℝ)) (Set.mem_univ (-1 : ℝ)) (by linarith : 0 ≤ 1 - x) hx0
    (by ring)
  simp only [smul_eq_mul, Real.exp_zero, mul_zero, mul_neg, mul_one, zero_add] at this
  nlinarith

lemma pow_le_exp {b : ℝ} (hb0 : 0 ≤ b) (n : ℕ) : b ^ n ≤ Real.exp (-((n : ℝ) * (1 - b))) := by
  calc b ^ n ≤ Real.exp (-(1 - b)) ^ n := pow_le_pow_left₀ hb0 (by linarith [Real.add_one_le_exp (-(1 - b))]) n
    _ = _ := by rw [← Real.exp_nat_mul]; congr 1; ring

lemma geom_closed {b : ℝ} (hb1 : b < 1) (n : ℕ) : ∑ i ∈ Finset.range n, b ^ i = (1 - b ^ n) / (1 - b) := by
  rw [geom_sum_eq hb1.ne, ← neg_div_neg_eq]
  ring_nf

/-- The lifetime weight of a heavy-ball innovation, between (1 - 1/e) min(n, 1/(1-b)) and min(n, 1/(1-b)). -/
lemma lifetime_bounds {b : ℝ} (hb0 : 0 ≤ b) (hb1 : b < 1) (n : ℕ) :
    (1 - Real.exp (-1)) * min (n : ℝ) (1 / (1 - b)) ≤ ∑ i ∈ Finset.range n, b ^ i ∧
      ∑ i ∈ Finset.range n, b ^ i ≤ min (n : ℝ) (1 / (1 - b)) := by
  have hq : 0 < 1 - b := by linarith
  have hbn : 0 ≤ b ^ n := pow_nonneg hb0 n
  have hn1 : b ^ n ≤ 1 := pow_le_one₀ hb0 hb1.le
  rw [geom_closed hb1]
  constructor
  · by_cases h : (n : ℝ) * (1 - b) ≤ 1
    · have hmin : min (n : ℝ) (1 / (1 - b)) = n := min_eq_left (by rw [le_div_iff₀ hq]; exact h)
      rw [hmin, le_div_iff₀ hq]
      have h1 := one_sub_exp_neg_ge (by positivity : 0 ≤ (n : ℝ) * (1 - b)) h
      have h2 := pow_le_exp hb0 n
      nlinarith
    · have hmin : min (n : ℝ) (1 / (1 - b)) = 1 / (1 - b) :=
        min_eq_right (by rw [div_le_iff₀ hq]; linarith)
      rw [hmin, mul_one_div]
      refine div_le_div_of_nonneg_right ?_ hq.le
      have h2 := pow_le_exp hb0 n
      have h3 : Real.exp (-((n : ℝ) * (1 - b))) ≤ Real.exp (-1) := Real.exp_le_exp.2 (by linarith)
      linarith
  · refine le_min ?_ ?_
    · rw [← geom_closed hb1]
      calc ∑ i ∈ Finset.range n, b ^ i ≤ ∑ _i ∈ Finset.range n, (1 : ℝ) :=
            Finset.sum_le_sum fun i _ => pow_le_one₀ hb0 hb1.le
        _ = n := by simp
    · exact div_le_div_of_nonneg_right (by linarith) hq.le

/-- The squared displacement of theta_K from an innovation xi of second moment sigma^2 at step j. -/
lemma displacement_moment {Ω : Type*} [MeasureSpace Ω] {b : ℝ} (lr θ0 r : ℝ) (g : ℕ → ℝ) {K j : ℕ} (hj : j < K)
    (ξ : Ω → ℝ) (σ : ℝ) (hξ : ∫ ω, ξ ω ^ 2 = σ ^ 2) :
    ∫ ω, ((θ0 - lr * ∑ k ∈ Finset.range K, Rules.Actions.sgdBuf b (Function.update g j (r + ξ ω)) (k + 1)) -
      (θ0 - lr * ∑ k ∈ Finset.range K, Rules.Actions.sgdBuf b (Function.update g j r) (k + 1))) ^ 2 =
    (lr * ∑ i ∈ Finset.range (K - j), b ^ i) ^ 2 * σ ^ 2 := by
  have key : ∀ ω, ((θ0 - lr * ∑ k ∈ Finset.range K, Rules.Actions.sgdBuf b (Function.update g j (r + ξ ω)) (k + 1)) -
      (θ0 - lr * ∑ k ∈ Finset.range K, Rules.Actions.sgdBuf b (Function.update g j r) (k + 1))) ^ 2 =
      (lr * ∑ i ∈ Finset.range (K - j), b ^ i) ^ 2 * ξ ω ^ 2 := fun ω => by
    rw [sum_update_buf b g j K _ hj, sum_update_buf b g j K r hj]
    ring
  simp_rw [key]
  rw [integral_const_mul, hξ]

theorem sde_frozen_lifetime_identity_holds : sde_frozen_lifetime_identity := by
  have hb0 : (0 : ℝ) ≤ 9 / 10 := by norm_num
  have hb1 : (9 / 10 : ℝ) < 1 := by norm_num
  have hmin : min ((100 - 50 : ℕ) : ℝ) (1 / (1 - 9 / 10)) = 10 := by norm_num
  have hL : ∑ i ∈ Finset.range (100 - 50), (9 / 10 : ℝ) ^ i = 10 * (1 - (9 / 10) ^ 50) := by
    rw [geom_closed hb1]
    norm_num
  have hexp : (9 / 10 : ℝ) ^ 50 < Real.exp (-1) :=
    lt_of_le_of_lt (by simpa using pow_le_exp hb0 50) (Real.exp_lt_exp.2 (by norm_num))
  refine ⟨?_, GOm 1, inferInstance, inferInstance, gxi 1 0, 1, gxi_memLp (by norm_num), ?_, one_pos,
    0, 1, fun _ => 1, one_ne_zero, rfl, ?_, by norm_num, ?_, ?_⟩
  · intro Ω _ _ b lr θ0 r g K j ξ σ hb0 hb1 hj _ hξ
    refine ⟨fun δ => ?_, geom_closed hb1 _, lifetime_bounds hb0 hb1 _, displacement_moment lr θ0 r g hj ξ σ hξ⟩
    rw [sum_update_buf b g j K _ hj]
    ring
  · simpa using gxi_sq (n := 1) (k := 0) (by norm_num)
  · rw [displacement_moment (b := 9 / 10) 1 0 1 _ (by norm_num) _ 1 (by simpa using gxi_sq (n := 1) (k := 0) (by norm_num)), hL]
    have : 0 < (9 / 10 : ℝ) ^ 50 := by positivity
    have : (9 / 10 : ℝ) ^ 50 < 1 := pow_lt_one₀ hb0 hb1 (by norm_num)
    nlinarith
  · rw [hL, hmin]
    nlinarith
  · rw [hL, hmin]
    have : 0 < (9 / 10 : ℝ) ^ 50 := by positivity
    nlinarith

end TensorEngine

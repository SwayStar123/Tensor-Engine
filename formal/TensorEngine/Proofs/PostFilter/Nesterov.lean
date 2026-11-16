/- The Nesterov taps w_0 = 1 + β, w_j = β^(j+1) (`Momentum.filter`: `Filter.geometric(1 + μ, μ, μ)`): closed forms of
   c = Σ w, v = Σ w², ℓ₁ = Σ j w_j over a window of T + 1 taps, and their stationary limits. -/
import Mathlib.Analysis.SpecificLimits.Normed
import Mathlib.Topology.Algebra.InfiniteSum.Real

namespace TensorEngine.PostFilter

open Filter Topology

/-- The Nesterov tap j. -/
noncomputable def nesterovTap (β : ℝ) (j : ℕ) : ℝ := if j = 0 then 1 + β else β ^ (j + 1)

lemma nesterov_sum_c (β : ℝ) (hβ : β ≠ 1) (T : ℕ) :
    ∑ j ∈ Finset.range (T + 1), nesterovTap β j = (1 - β ^ (T + 2)) / (1 - β) := by
  have h : 1 - β ≠ 0 := sub_ne_zero.2 hβ.symm
  induction T with
  | zero => simp [nesterovTap]; field_simp; ring
  | succ T ih =>
    rw [Finset.sum_range_succ, ih]
    simp only [nesterovTap, Nat.succ_ne_zero, ite_false]
    field_simp
    ring

lemma nesterov_sum_v (β : ℝ) (hβ : β ^ 2 ≠ 1) (T : ℕ) :
    ∑ j ∈ Finset.range (T + 1), nesterovTap β j ^ 2
      = (1 + 2 * β - 2 * β ^ 3) / (1 - β ^ 2) - β ^ (2 * T + 4) / (1 - β ^ 2) := by
  have h : 1 - β ^ 2 ≠ 0 := sub_ne_zero.2 hβ.symm
  induction T with
  | zero => simp [nesterovTap]; field_simp; ring
  | succ T ih =>
    rw [Finset.sum_range_succ, ih]
    simp only [nesterovTap, Nat.succ_ne_zero, ite_false]
    field_simp
    ring

lemma nesterov_sum_l (β : ℝ) (hβ : β ≠ 1) (T : ℕ) :
    ∑ j ∈ Finset.range (T + 1), (j : ℝ) * nesterovTap β j
      = β ^ 2 / (1 - β) ^ 2 - β ^ (T + 2) * ((T + 1) / (1 - β) + β / (1 - β) ^ 2) := by
  have h : 1 - β ≠ 0 := sub_ne_zero.2 hβ.symm
  induction T with
  | zero => simp [nesterovTap]; field_simp; ring
  | succ T ih =>
    rw [Finset.sum_range_succ, ih]
    simp only [nesterovTap, Nat.succ_ne_zero, ite_false]
    push_cast
    field_simp
    ring

section Limits

variable {β : ℝ} (h0 : 0 ≤ β) (h1 : β < 1)
include h0 h1

lemma tendsto_pow_shift (k : ℕ) : Tendsto (fun T : ℕ => β ^ (T + k)) atTop (𝓝 0) :=
  (tendsto_add_atTop_iff_nat k).2 (tendsto_pow_atTop_nhds_zero_of_lt_one h0 h1)

lemma hasSum_nesterov_c : HasSum (nesterovTap β) (1 / (1 - β)) := by
  have hβ : β ≠ 1 := h1.ne
  have hpos : ∀ j, 0 ≤ nesterovTap β j := fun j => by
    unfold nesterovTap
    split_ifs <;> positivity
  rw [hasSum_iff_tendsto_nat_of_nonneg hpos, ← tendsto_add_atTop_iff_nat 1]
  simp only [nesterov_sum_c β hβ]
  have := ((tendsto_pow_shift h0 h1 2).const_sub 1).div_const (1 - β)
  simpa using this

lemma hasSum_nesterov_v : HasSum (fun j : ℕ => nesterovTap β j ^ 2) ((1 + 2 * β - 2 * β ^ 3) / (1 - β ^ 2)) := by
  have hβ : β ^ 2 ≠ 1 := by nlinarith
  have hpos : ∀ j, 0 ≤ nesterovTap β j ^ 2 := fun j => sq_nonneg _
  rw [hasSum_iff_tendsto_nat_of_nonneg hpos, ← tendsto_add_atTop_iff_nat 1]
  simp only [nesterov_sum_v β hβ]
  have h2 : Tendsto (fun T : ℕ => β ^ (2 * T + 4)) atTop (𝓝 0) := by
    have := tendsto_pow_shift (β := β ^ 2) (by positivity) (by nlinarith) 2
    refine this.congr fun T => ?_
    ring
  have := (h2.div_const (1 - β ^ 2)).const_sub ((1 + 2 * β - 2 * β ^ 3) / (1 - β ^ 2))
  simpa using this

lemma hasSum_nesterov_l : HasSum (fun j : ℕ => (j : ℝ) * nesterovTap β j) (β ^ 2 / (1 - β) ^ 2) := by
  have hβ : β ≠ 1 := h1.ne
  have hpos : ∀ j : ℕ, 0 ≤ (j : ℝ) * nesterovTap β j := fun j => by
    unfold nesterovTap
    split_ifs <;> positivity
  rw [hasSum_iff_tendsto_nat_of_nonneg hpos, ← tendsto_add_atTop_iff_nat 1]
  simp only [nesterov_sum_l β hβ]
  have h3 : Tendsto (fun T : ℕ => ((T + 1 : ℕ) : ℝ) * β ^ (T + 1)) atTop (𝓝 0) :=
    (tendsto_add_atTop_iff_nat 1).2 (tendsto_self_mul_const_pow_of_lt_one h0 h1)
  have h4 : Tendsto (fun T : ℕ => β ^ (T + 2) * (((T + 1 : ℕ) : ℝ) / (1 - β) + β / (1 - β) ^ 2)) atTop (𝓝 0) := by
    have e : ∀ T : ℕ, β ^ (T + 2) * (((T + 1 : ℕ) : ℝ) / (1 - β) + β / (1 - β) ^ 2)
        = (β / (1 - β)) * (((T + 1 : ℕ) : ℝ) * β ^ (T + 1)) + β / (1 - β) ^ 2 * β ^ (T + 2) := by
      intro T
      ring
    simp only [e]
    simpa using (h3.const_mul (β / (1 - β))).add ((tendsto_pow_shift h0 h1 2).const_mul (β / (1 - β) ^ 2))
  simpa using h4.const_sub (β ^ 2 / (1 - β) ^ 2)

end Limits

section Hermite

variable {β : ℝ} (h0 : 0 ≤ β) (h1 : β < 1)
include h0 h1

lemma nesterov_v_form : (1 + β) ^ 2 + β ^ 4 / (1 - β ^ 2) = (1 + 2 * β - 2 * β ^ 3) / (1 - β ^ 2) := by
  have : 1 - β ^ 2 ≠ 0 := by nlinarith
  field_simp
  ring

lemma nesterov_v_pos : 0 < (1 + β) ^ 2 + β ^ 4 / (1 - β ^ 2) := by
  have : 0 < 1 - β ^ 2 := by nlinarith
  positivity

/-- The lag-(ℓ+1) autocovariance of the taps, Σ_j w_j w_(j+ℓ+1) = β^ℓ ((1 + β) β² + β⁵ / (1 - β²)). -/
lemma hasSum_nesterov_lag (ℓ : ℕ) :
    HasSum (fun j : ℕ => nesterovTap β j * nesterovTap β (j + ℓ + 1))
      (β ^ ℓ * ((1 + β) * β ^ 2 + β ^ 5 / (1 - β ^ 2))) := by
  have hb2 : β ^ 2 < 1 := by nlinarith
  have hg := (hasSum_geometric_of_lt_one (sq_nonneg β) hb2).mul_left (β ^ (ℓ + 5))
  have hf : ∀ n : ℕ, nesterovTap β (n + 1) * nesterovTap β (n + 1 + ℓ + 1) = β ^ (ℓ + 5) * (β ^ 2) ^ n := by
    intro n
    simp only [nesterovTap, Nat.succ_ne_zero, ite_false, show n + 1 + ℓ + 1 ≠ 0 by omega]
    ring
  rw [← hasSum_nat_add_iff' 1]
  simp only [hf]
  simp only [Finset.sum_range_one, nesterovTap, ite_true, Nat.zero_add, show ℓ + 1 ≠ 0 by omega, ite_false]
  convert hg using 1
  have : 1 - β ^ 2 ≠ 0 := by nlinarith
  field_simp
  ring

end Hermite

end TensorEngine.PostFilter

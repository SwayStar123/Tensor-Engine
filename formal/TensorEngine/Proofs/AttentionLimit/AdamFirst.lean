/- Adam's first step on a zero-limit gradient (area AttentionLimit, formalization round 6): the update calculus behind
   "attention learns one step late" under Adam.

   Under SGD the first step of W_Q, W_K is dS_0 times the inputs, and dS_0 → 0 in the width limit (`attnMomStar_sc_zero`
   and the dP_0 argument), so the update vanishes. Adam's first update is a function of g / ε (executed:
   `adamDir b1 b2 ε g 1 = g_0 / (|g_0| + ε)`), so what it does to a layer whose limit gradient is 0 depends on ε against
   the size of the finite-width fluctuation of g: for ε above it, the update is ≤ |g| / ε (SGD-like, vanishing); for
   ε = 0 it is sign(g), the same size whatever the size of g (scale invariance), and for a rank-one gradient g_j = a b_j
   the change of the pre-activation Σ_j u_j b_j is sign(a) Σ_j |b_j|, coherent (order n) however small a is. -/
import Mathlib.Analysis.Real.Sqrt
import Mathlib.Algebra.BigOperators.Ring.Finset
import TensorEngine.Proofs.UpdateActions.Adam

set_option linter.unusedSimpArgs false
set_option linter.deprecated false

open Finset

namespace TensorEngine.Rules.Actions

/-- **Adam's first update** (count 1) is g₀ / (|g₀| + ε), for every gradient sequence and every β₁, β₂ < 1. -/
theorem adamDir_one_step {b1 b2 : ℝ} (ε : ℝ) (hb1 : b1 < 1) (hb2 : b2 < 1) (g : ℕ → ℝ) :
    adamDir b1 b2 ε g 1 = g 0 / (|g 0| + ε) := by
  have h1 : (1 - b1) ≠ 0 := by linarith
  have h2 : (1 - b2) ≠ 0 := by linarith
  have e1 : mom1 b1 g 1 / (1 - b1 ^ 1) = g 0 := by
    simp only [mom1, mul_zero, zero_add, pow_one]
    field_simp
  have e2 : mom2 b2 g 1 / (1 - b2 ^ 1) = g 0 ^ 2 := by
    simp only [mom2, mul_zero, zero_add, pow_one]
    field_simp
  unfold adamDir
  rw [e1, e2, Real.sqrt_sq_eq_abs]

/-- ε = 0: the update is the sign of the gradient, whatever its size (scale invariance). -/
theorem adamDir_one_sign {b1 b2 : ℝ} (hb1 : b1 < 1) (hb2 : b2 < 1) (g : ℕ → ℝ) (h : g 0 ≠ 0) :
    adamDir b1 b2 0 g 1 = if 0 < g 0 then 1 else -1 := by
  rw [adamDir_one_step 0 hb1 hb2, add_zero]
  split_ifs with hp
  · rw [abs_of_pos hp, div_self hp.ne']
  · have hn : g 0 < 0 := lt_of_le_of_ne (not_lt.1 hp) h
    rw [abs_of_neg hn, div_neg, div_self hn.ne]

theorem adamDir_one_scale {b1 b2 : ℝ} (hb1 : b1 < 1) (hb2 : b2 < 1) (g : ℕ → ℝ) {c : ℝ} (hc : 0 < c) :
    adamDir b1 b2 0 (fun s => c * g s) 1 = adamDir b1 b2 0 g 1 := by
  rw [adamDir_one_step 0 hb1 hb2, adamDir_one_step 0 hb1 hb2]
  by_cases h : g 0 = 0
  · simp [h]
  · simp only [add_zero, abs_mul, abs_of_pos hc]
    field_simp

/-- ε > 0: the update is at most |g₀| / ε (and at most 1): linear in g below ε, SGD-like. -/
theorem abs_adamDir_one_le {b1 b2 : ℝ} {ε : ℝ} (hε : 0 < ε) (hb1 : b1 < 1) (hb2 : b2 < 1) (g : ℕ → ℝ) :
    |adamDir b1 b2 ε g 1| ≤ |g 0| / ε ∧ |adamDir b1 b2 ε g 1| ≤ 1 := by
  rw [adamDir_one_step ε hb1 hb2, abs_div, abs_of_pos (by positivity : 0 < |g 0| + ε)]
  refine ⟨?_, ?_⟩
  · exact div_le_div_of_nonneg_left (abs_nonneg _) hε (by linarith [abs_nonneg (g 0)])
  · rw [div_le_one (by positivity)]; linarith

/-- **A rank-one gradient g_j = a b_j, sign regime (ε = 0)**: the first Adam update acts on the input b with the coherent
    gain Σ_j |b_j| = O(n), times sign(a) -- independent of the size of a. -/
theorem row_sign {b1 b2 : ℝ} (hb1 : b1 < 1) (hb2 : b2 < 1) {n : ℕ} (a : ℝ) (ha : a ≠ 0) (b : Fin n → ℝ)
    (g : Fin n → ℕ → ℝ) (hg : ∀ j, g j 0 = a * b j) :
    ∑ j, adamDir b1 b2 0 (g j) 1 * b j = (if 0 < a then 1 else -1) * ∑ j, |b j| := by
  rw [Finset.mul_sum]
  refine Finset.sum_congr rfl fun j _ => ?_
  by_cases hbj : b j = 0
  · simp [adamDir_one_step 0 hb1 hb2, hg j, hbj]
  · have hne : g j 0 ≠ 0 := by rw [hg j]; exact mul_ne_zero ha hbj
    rw [adamDir_one_sign hb1 hb2 (g j) hne, hg j]
    rcases lt_or_gt_of_ne ha with ha' | ha' <;> rcases lt_or_gt_of_ne hbj with hb' | hb'
    · rw [if_pos (mul_pos_of_neg_of_neg ha' hb'), if_neg (not_lt.2 ha'.le), abs_of_neg hb']; ring
    · rw [if_neg (not_lt.2 (mul_neg_of_neg_of_pos ha' hb').le), if_neg (not_lt.2 ha'.le), abs_of_pos hb']
    · rw [if_neg (not_lt.2 (mul_neg_of_pos_of_neg ha' hb').le), if_pos ha', abs_of_neg hb']; ring
    · rw [if_pos (mul_pos ha' hb'), if_pos ha', abs_of_pos hb']

/-- **The same row with ε > 0**: |Σ_j u_j b_j| ≤ |a| Σ_j b_j² / ε, linear in a. -/
theorem row_small {b1 b2 : ℝ} {ε : ℝ} (hε : 0 < ε) (hb1 : b1 < 1) (hb2 : b2 < 1) {n : ℕ} (a : ℝ) (b : Fin n → ℝ)
    (g : Fin n → ℕ → ℝ) (hg : ∀ j, g j 0 = a * b j) :
    |∑ j, adamDir b1 b2 ε (g j) 1 * b j| ≤ |a| / ε * ∑ j, b j ^ 2 := by
  refine (Finset.abs_sum_le_sum_abs _ _).trans ?_
  rw [Finset.mul_sum]
  refine Finset.sum_le_sum fun j _ => ?_
  rw [abs_mul]
  have h := (abs_adamDir_one_le hε hb1 hb2 (g j)).1
  rw [hg j, abs_mul] at h
  calc |adamDir b1 b2 ε (g j) 1| * |b j| ≤ |a| * |b j| / ε * |b j| :=
        mul_le_mul_of_nonneg_right h (abs_nonneg _)
    _ = |a| / ε * b j ^ 2 := by rw [← sq_abs]; ring

end TensorEngine.Rules.Actions

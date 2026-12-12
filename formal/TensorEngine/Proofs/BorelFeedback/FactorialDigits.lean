import Mathlib.Analysis.Normed.Group.InfiniteSum
import Mathlib.Analysis.SpecialFunctions.Log.Base
import Mathlib.Data.Nat.Factorial.Basic

open Finset Filter
open scoped Topology

noncomputable section

namespace TensorEngine.BorelFeedback

/-- The weight of the digit in binary place `m!`. -/
def factorialWeight (m : ℕ) : ℝ := (2 : ℝ) ^ (-(m.factorial : ℤ))

lemma factorialWeight_pos (m : ℕ) : 0 < factorialWeight m := by
  unfold factorialWeight
  positivity

private lemma two_neg_nat (m : ℕ) : (2 : ℝ) ^ (-(m : ℤ)) = (1/2 : ℝ)^m := by
  rw [zpow_neg, zpow_natCast, one_div, inv_pow]

lemma factorialWeight_le (m : ℕ) : factorialWeight m ≤ (1/2 : ℝ)^m := by
  rw [← two_neg_nat]
  exact zpow_le_zpow_right₀ (by norm_num) (neg_le_neg (by exact_mod_cast Nat.self_le_factorial m))

lemma summable_factorialWeight : Summable factorialWeight :=
  Summable.of_nonneg_of_le (fun m => (factorialWeight_pos m).le) factorialWeight_le
    (summable_geometric_of_lt_one (by norm_num) (by norm_num))

private lemma scale_weight (m j : ℕ) (hj : j ≤ m) :
    (2 : ℝ)^m.factorial * factorialWeight j = (2 : ℝ)^(m.factorial - j.factorial) := by
  unfold factorialWeight
  rw [← zpow_natCast (2 : ℝ) m.factorial, ← zpow_add₀ (by norm_num : (2 : ℝ) ≠ 0),
    ← sub_eq_add_neg, ← Int.ofNat_sub (Nat.factorial_le hj), zpow_natCast]

private lemma scale_tail_weight (m j : ℕ) :
    (2 : ℝ)^m.factorial * factorialWeight (j+(m+1)) ≤ (1/2 : ℝ)^(m+j) := by
  have h₀ : m.factorial + m ≤ (m+1).factorial := by
    rw [Nat.factorial_succ]
    have hm : m ≤ m * m.factorial := by
      simpa using Nat.mul_le_mul_left m (Nat.factorial_pos m)
    nlinarith
  have h₁ := Nat.add_factorial_le_factorial_add j (show 1 ≤ m+1 by omega)
  have hh : m.factorial + (m+j) ≤ (j+(m+1)).factorial := by omega
  rw [factorialWeight, ← zpow_natCast (2 : ℝ) m.factorial,
    ← zpow_add₀ (by norm_num : (2 : ℝ) ≠ 0), ← two_neg_nat]
  apply zpow_le_zpow_right₀ (by norm_num)
  have hcast : (m.factorial : ℤ) + ((m+j : ℕ) : ℤ) ≤ ((j+(m+1)).factorial : ℤ) := by
    exact_mod_cast hh
  omega

/-- With bounded integer digits, vanishing of the factorial series forces every sufficiently late digit to vanish. -/
lemma factorial_digits_eventually_zero (a : ℕ → ℤ) {B : ℝ} (hB : 0 ≤ B)
    (hb : ∀ j, |(a j : ℝ)| ≤ B) (hzero : (∑' j, (a j : ℝ) * factorialWeight j) = 0) :
    ∀ᶠ j in atTop, a j = 0 := by
  let w (j : ℕ) : ℝ := (a j : ℝ) * factorialWeight j
  have hw : Summable w := by
    apply Summable.of_norm
    apply (summable_factorialWeight.mul_left B).of_nonneg_of_le (fun j => norm_nonneg _)
    intro j
    simp only [w, Real.norm_eq_abs, abs_mul, abs_of_pos (factorialWeight_pos j)]
    exact mul_le_mul_of_nonneg_right (hb j) (factorialWeight_pos j).le
  let partSum (m : ℕ) : ℝ := ∑ j ∈ range (m+1), w j
  have hsmall : ∀ᶠ m : ℕ in atTop, (B * (1/2 : ℝ)^m) * 2 < 1 := by
    have ht := (((tendsto_pow_atTop_nhds_zero_of_lt_one (by norm_num : (0:ℝ) ≤ 1/2)
      (by norm_num)).const_mul B).mul_const 2)
    exact (tendsto_order.1 (show Tendsto (fun m : ℕ => (B * (1/2:ℝ)^m) * 2) atTop (𝓝 0)
      from by simpa using ht)).2 1 zero_lt_one
  have hp : ∀ᶠ m in atTop, partSum m = 0 := by
    filter_upwards [hsmall] with m hm
    let A : ℝ := (2 : ℝ)^m.factorial
    let z : ℤ := ∑ j ∈ range (m+1), a j * (2 : ℤ)^(m.factorial - j.factorial)
    let tail (j : ℕ) := A * w (j+(m+1))
    have hA : 0 < A := by
      dsimp [A]
      positivity
    have he : (z:ℝ) = A * partSum m := by
      simp only [z, Int.cast_sum, Int.cast_mul, Int.cast_pow, Int.cast_ofNat, partSum, Finset.mul_sum]
      refine Finset.sum_congr rfl fun j hj => ?_
      have hj' := mem_range.1 hj
      have hscale := scale_weight m j (by omega)
      calc
        _ = (a j : ℝ) * (A * factorialWeight j) := by rw [hscale]
        _ = A * w j := by
          simp only [w]
          ring
    have hbound (j : ℕ) : ‖tail j‖ ≤ (B * (1/2:ℝ)^m) * (1/2:ℝ)^j := by
      simp only [tail, w, Real.norm_eq_abs, abs_mul, abs_of_pos hA,
        abs_of_pos (factorialWeight_pos _)]
      calc
        _ = |(a (j+(m+1)):ℝ)| * (A * factorialWeight (j+(m+1))) := by ring
        _ ≤ B * (1/2:ℝ)^(m+j) :=
          mul_le_mul (hb _) (scale_tail_weight m j) (mul_nonneg hA.le (factorialWeight_pos _).le) hB
        _ = _ := by rw [pow_add, mul_assoc]
    have hs : Summable (fun j : ℕ => (B * (1/2:ℝ)^m) * (1/2:ℝ)^j) :=
      (summable_geometric_of_lt_one (by norm_num) (by norm_num)).mul_left _
    have hn := hs.of_nonneg_of_le (fun j => norm_nonneg (tail j)) hbound
    have ht : ‖∑' j, tail j‖ < 1 := by
      refine ((norm_tsum_le_tsum_norm hn).trans (hn.tsum_le_tsum hbound hs)).trans_lt ?_
      rw [tsum_mul_left, tsum_geometric_of_lt_one (by norm_num) (by norm_num)]
      norm_num at *
      exact hm
    have hsplit := (hw.mul_left A).sum_add_tsum_nat_add (m+1)
    have htot : (∑' j, A * w j) = 0 := by
      rw [tsum_mul_left]
      exact mul_eq_zero_of_right _ hzero
    rw [htot, ← Finset.mul_sum] at hsplit
    change A * partSum m + (∑' j, tail j) = 0 at hsplit
    have hze : (z:ℝ) = -(∑' j, tail j) := by linarith
    have hzabs : |(z:ℝ)| < 1 := by
      rw [hze, abs_neg, ← Real.norm_eq_abs]
      exact ht
    have hz : z = 0 := by
      obtain ⟨hl, hu⟩ := abs_lt.mp hzabs
      have hl' : (-1:ℤ) < z := by exact_mod_cast hl
      have hu' : z < (1:ℤ) := by exact_mod_cast hu
      omega
    exact (mul_eq_zero.mp (he.symm.trans (by simp [hz]))).resolve_left hA.ne'
  obtain ⟨N, hN⟩ := eventually_atTop.1 hp
  refine eventually_atTop.2 ⟨N+1, fun j hj => ?_⟩
  obtain ⟨m, rfl⟩ := Nat.exists_eq_succ_of_ne_zero (by omega : j ≠ 0)
  have h1 := hN m (by omega)
  have h2 := hN (m+1) (by omega)
  change (∑ j ∈ range (m+1), w j) = 0 at h1
  change (∑ j ∈ range (m+1+1), w j) = 0 at h2
  rw [sum_range_succ, h1, zero_add] at h2
  exact_mod_cast (mul_eq_zero.mp h2).resolve_right (factorialWeight_pos _).ne'

end TensorEngine.BorelFeedback

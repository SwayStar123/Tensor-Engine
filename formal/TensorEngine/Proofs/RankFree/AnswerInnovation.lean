-- owner: S-G5rf
import TensorEngine.Proofs.RankFree.AnswerDefs
import TensorEngine.Proofs.Programs.Stein

open Finset MeasureTheory ProbabilityTheory
open scoped ENNReal

noncomputable section

namespace TensorEngine.Programs.RankFree

open StableDeg (mom)

variable {M n K : ℕ} (mat : ℕ → Fin M) (tr : ℕ → Bool) (X : GenX.InMap)

/-- The standard Gaussian moment recursion, via the existing Stein identity. -/
lemma standard_gaussian_pow_succ_succ (m : ℕ) :
    (∫ x, x ^ (m + 2) ∂gaussianReal 0 1) = ((m : ℝ) + 1) * ∫ x, x ^ m ∂gaussianReal 0 1 := by
  have h := stein_gaussianReal 1 (f := fun x : ℝ => x ^ (m + 1))
    (f' := fun x => ((m : ℝ) + 1) * x ^ m)
    (fun x => by simpa using hasDerivAt_pow (m + 1) x) (C := (m : ℝ) + 1) (q := m + 1)
    (fun x => by
      rw [abs_pow]
      calc
        |x| ^ (m + 1) ≤ (1 + |x|) ^ (m + 1) := by gcongr; linarith
        _ ≤ ((m : ℝ) + 1) * (1 + |x|) ^ (m + 1) := by
          nth_rw 1 [← one_mul ((1 + |x|) ^ (m + 1))]
          gcongr
          linarith [Nat.cast_nonneg (α := ℝ) m])
    (fun x => by
      rw [abs_mul, abs_of_nonneg (by positivity : 0 ≤ (m : ℝ) + 1), abs_pow]
      gcongr
      calc
        |x| ^ m ≤ (1 + |x|) ^ m := by gcongr; linarith
        _ ≤ (1 + |x|) ^ (m + 1) := pow_le_pow_right₀ (by linarith [abs_nonneg x]) (Nat.le_succ m))
  simpa only [← pow_succ', NNReal.coe_one, one_mul, integral_const_mul] using h

/-- The centering constant in T2.1 is the exact even Gaussian moment. -/
lemma standard_gaussian_even_moment (r : ℕ) :
    (∫ x, x ^ (2 * r) ∂gaussianReal 0 1) = (Nat.doubleFactorial (2 * r - 1) : ℝ) := by
  induction r with
  | zero => simp [Nat.doubleFactorial]
  | succ r ih =>
    rw [show 2 * (r + 1) = 2 * r + 2 by omega, standard_gaussian_pow_succ_succ, ih,
      show 2 * r + 2 - 1 = 2 * r + 1 by omega, Nat.doubleFactorial_add_one, Nat.cast_mul]
    norm_cast

lemma innovation_moment_tail {s r : ℕ} (hs : s < K) (hr : 0 < r) (hn : 0 < n) (p : ℕ) :
    Limits.weightLaw n K {E | (Nat.doubleFactorial (2 * r - 1) : ℝ) + 1 <
      mom (2 * r) (GenX.colOf E s)} ≤
    (if p = 0 then 1 else (p : ℝ≥0∞) ^ (2 * p + 1) * 2 ^ (2 * p) *
      (Nat.doubleFactorial (4 * p * r - 1) : ℝ≥0∞)) / (n : ℝ≥0∞) ^ p := by
  sorry

end TensorEngine.Programs.RankFree

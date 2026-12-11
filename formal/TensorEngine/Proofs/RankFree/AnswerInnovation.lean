-- owner: S-G5rf
import TensorEngine.Proofs.RankFree.AnswerDefs

open Finset MeasureTheory
open scoped ENNReal

noncomputable section

namespace TensorEngine.Programs.RankFree

open StableDeg (mom)

variable {M n K : ℕ} (mat : ℕ → Fin M) (tr : ℕ → Bool) (X : GenX.InMap)

lemma innovation_moment_tail {s r : ℕ} (hs : s < K) (hr : 0 < r) (hn : 0 < n) (p : ℕ) :
    Limits.weightLaw n K {E | (Nat.doubleFactorial (2 * r - 1) : ℝ) + 1 <
      mom (2 * r) (GenX.colOf E s)} ≤
    (if p = 0 then 1 else (p : ℝ≥0∞) ^ (2 * p + 1) * 2 ^ (2 * p) *
      (Nat.doubleFactorial (4 * p * r - 1) : ℝ≥0∞)) / (n : ℝ≥0∞) ^ p := by
  sorry

end TensorEngine.Programs.RankFree

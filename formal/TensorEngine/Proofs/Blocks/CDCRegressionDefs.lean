/- Total triangular substitution for class Gram-Schmidt, with zero pivots sent to zero. -/
import TensorEngine.Proofs.Programs.Degenerate.GS

open Finset

noncomputable section

namespace TensorEngine.Blocks.CDC

variable {E : Type*} [AddCommGroup E] [Module ℝ E] {N : ℕ}

def cholSolve (c : ℕ → Fin N) (L : ℕ → ℕ → ℝ) (X : ℕ → E) (w : Fin N) (s : ℕ) : E :=
  (L s s)⁻¹ • (X s - ∑ t : Fin s, if c t = w then L s t • cholSolve c L X w t else 0)
termination_by s
decreasing_by exact t.isLt

lemma cholSolve_eq (c : ℕ → Fin N) (L : ℕ → ℕ → ℝ) (X : ℕ → E) (w : Fin N) (s : ℕ) :
    cholSolve c L X w s =
      (L s s)⁻¹ • (X s - ∑ t : Fin s, if c t = w then L s t • cholSolve c L X w t else 0) := by
  rw [cholSolve]

lemma cholSolve_gram (B : E →ₗ[ℝ] E →ₗ[ℝ] ℝ) (c : ℕ → Fin N) (X : ℕ → E) (w : Fin N) (s : ℕ) :
    cholSolve c (Programs.cholRec c (Programs.gramB B X)) X w s = Programs.gsVec B c X w s := by
  induction s using Nat.strong_induction_on with
  | h s ih =>
    rw [cholSolve_eq, Programs.gsVec_eq]
    congr 2
    apply sum_congr rfl
    intro t _
    rw [ih t t.isLt]

lemma cholSolve_map {F : Type*} [AddCommGroup F] [Module ℝ F] (T : E →ₗ[ℝ] F)
    (c : ℕ → Fin N) (L : ℕ → ℕ → ℝ) (X : ℕ → E) (w : Fin N) (s : ℕ) :
    T (cholSolve c L X w s) = cholSolve c L (fun t => T (X t)) w s := by
  induction s using Nat.strong_induction_on with
  | h s ih =>
    rw [cholSolve_eq, cholSolve_eq, map_smul, map_sub, map_sum]
    congr 2
    apply sum_congr rfl
    intro t _
    split_ifs
    · rw [map_smul, ih t t.isLt]
    · rw [map_zero]

lemma cholSolve_congr_prefix (c d : ℕ → Fin N) (L L' : ℕ → ℕ → ℝ) (X : ℕ → E)
    (w : Fin N) (K : ℕ) (hc : ∀ s < K, c s = d s)
    (hL : ∀ s < K, ∀ t ≤ s, L s t = L' s t) :
    ∀ s < K, cholSolve c L X w s = cholSolve d L' X w s := by
  intro s
  induction s using Nat.strong_induction_on with
  | h s ih =>
    intro hs
    rw [cholSolve_eq, cholSolve_eq, hL s hs s le_rfl]
    congr 2
    apply sum_congr rfl
    intro t _
    rw [hc t (t.isLt.trans hs), hL s hs t t.isLt.le, ih t t.isLt (t.isLt.trans hs)]

end TensorEngine.Blocks.CDC

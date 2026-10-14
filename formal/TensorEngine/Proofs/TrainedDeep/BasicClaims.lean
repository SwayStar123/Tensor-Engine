/- The part of `Proofs/TrainedDeep/Basic.lean` with the results that use proven claims. -/
import Mathlib.Algebra.Field.GeomSum
import Mathlib.Algebra.BigOperators.Ring.Finset
import Mathlib.Algebra.Order.Chebyshev
import TensorEngine.Proofs.RuleCheck.LinkNormClaims
import TensorEngine.Proofs.RuleCheck.NormLip
import TensorEngine.Proofs.TrainedDeep.Basic

set_option linter.unusedSimpArgs false
set_option linter.deprecated false

namespace TensorEngine.Rules.TrainedDeep

open Finset

/-! ### the executed ops -/

theorem ms_rmsnorm_le (n : ℕ) (eps : ℝ) (heps : 0 ≤ eps) (x : Fin n → ℝ) : ms n (Ops.rmsnorm eps x) ≤ 1 :=
  ms_rmsnorm_le_one n eps heps x

/-- The RMS norm's change under any input change d, for ε > 0: ms(N(x + d) - N(x)) ≤ (4/ε) ms d. -/
theorem ms_rmsnorm_change (n : ℕ) (eps : ℝ) (heps : 0 < eps) (x d : Fin n → ℝ) :
    ms n (fun i => Ops.rmsnorm eps (fun j => x j + d j) i - Ops.rmsnorm eps x i) ≤ 4 / eps * ms n d := by
  have hx := Ops.meanSquare_nonneg n x
  have h := rmsnorm_change_le n eps heps.le (fun j => x j + d j) x (by linarith)
  have e : (fun i => (x i + d i) - x i) = d := by funext i; ring
  simp only [e] at h
  have hd := Ops.meanSquare_nonneg n d
  calc _ ≤ 4 * Ops.meanSquare n d / (Ops.meanSquare n x + eps) := h
    _ ≤ 4 * Ops.meanSquare n d / eps := div_le_div_of_nonneg_left (by linarith) heps (by linarith)
    _ = _ := by simp only [ms]; ring

end TensorEngine.Rules.TrainedDeep

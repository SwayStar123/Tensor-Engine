/- The executable Sinkhorn definitions over reals, with fold sums exposed as `Finset` sums. -/
import Mathlib.Algebra.BigOperators.Ring.Finset
import TensorEngine.OpsReal
import TensorEngine.Ops.Sinkhorn

open Finset

namespace TensorEngine.Ops

@[simp] theorem sinkhornRows_apply {n : Nat} (eps : ℝ) (x : Fin n → Fin n → ℝ) (i j : Fin n) :
    sinkhornRows eps x i j = x i j / ((∑ k, x i k) + eps) := by
  simp [sinkhornRows, sumFin_eq_sum]

@[simp] theorem sinkhornCols_apply {n : Nat} (eps : ℝ) (x : Fin n → Fin n → ℝ) (i j : Fin n) :
    sinkhornCols eps x i j = x i j / ((∑ k, x k j) + eps) := by
  simp [sinkhornCols, sumFin_eq_sum]

end TensorEngine.Ops

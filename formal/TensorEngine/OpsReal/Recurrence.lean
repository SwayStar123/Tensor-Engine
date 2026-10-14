/- The executable recurrence ops over the reals. -/
import Mathlib.Algebra.BigOperators.Ring.Finset
import TensorEngine.Ops.Recurrence
import TensorEngine.OpsReal

open Finset

namespace TensorEngine.Ops

theorem deltaRuleStep_apply {dk dv : ℕ} (erase : Bool) (k : Fin dk → ℝ) (v : Fin dv → ℝ)
    (decay : Fin dk → ℝ) (beta : ℝ) (state : Fin dk → Fin dv → ℝ) (i : Fin dk) (j : Fin dv) :
    deltaRuleStep erase k v decay beta state i j =
      (if erase then decay i * state i j - beta * k i * ∑ c, k c * (decay c * state c j)
       else decay i * state i j) + beta * k i * v j := by
  simp [deltaRuleStep, sumFin_eq_sum]

end TensorEngine.Ops

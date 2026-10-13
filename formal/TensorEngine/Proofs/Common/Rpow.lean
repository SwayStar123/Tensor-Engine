/- Shared real-power lemma. -/
import Mathlib

open MeasureTheory ProbabilityTheory

namespace TensorEngine

/-! ### Exponent readings (real powers of a positive base) -/

/-- `(N ^ a) ^ 2 = N ^ (2 a)` for a positive base (exponent readings). -/
lemma rpow_sq_eq {N : ℝ} (hN : 0 < N) (a : ℝ) : (N ^ a) ^ 2 = N ^ (2 * a) := by
  rw [← Real.rpow_natCast, ← Real.rpow_mul hN.le, mul_comm]
  norm_num


end TensorEngine

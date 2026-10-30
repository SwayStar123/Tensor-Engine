/- The binary floating-point grid the Precision claims are stated about (imported by `Generated/Precision.lean`):
   `formats.Format.ulp` with t significand bits and smallest normal 2^emin (its `min_subnormal` is 2^(emin - t + 1),
   checked for every shipped format by `tests/test_claims_precision.py`), and representability as in
   `stagnation.stays` (an integer multiple of the own spacing). No largest element: overflow is outside. -/
import Mathlib.Algebra.Order.Archimedean.Real.Basic
import Mathlib.Data.Int.Log

noncomputable section

namespace TensorEngine.Precision

/-- `formats.Format.ulp`: 2^(floor(log2 |x|) - t + 1) from 2^emin up, the subnormal spacing 2^(emin - t + 1) below. -/
def ulp (t : ℕ) (emin : ℤ) (x : ℝ) : ℝ :=
  if |x| < (2 : ℝ) ^ emin then (2 : ℝ) ^ (emin - t + 1) else (2 : ℝ) ^ (Int.log 2 |x| - t + 1)

/-- x is a grid point: an integer multiple of its own spacing. -/
def OnGrid (t : ℕ) (emin : ℤ) (x : ℝ) : Prop := ∃ k : ℤ, x = k * ulp t emin x

end TensorEngine.Precision

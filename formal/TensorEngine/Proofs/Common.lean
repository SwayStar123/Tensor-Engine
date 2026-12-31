/- Lemmas used by the proofs of several areas (`TensorEngine/Proofs/<Area>.lean`).

   Shared file: edited by the integrator only. An area that needs a new general lemma proves it in its
   own Proofs file (and it may be moved here later). -/
import Mathlib.MeasureTheory.Integral.Bochner.Basic
import Mathlib.Probability.Independence.Basic
import Mathlib.Probability.Moments.Basic
import Mathlib.Algebra.BigOperators.Ring.Finset
import Mathlib.Data.Finset.Basic
import Mathlib.MeasureTheory.Measure.MeasureSpaceDef
import Mathlib.Basic.Real.Basic
import Mathlib.Tactic.Ring
import Mathlib.Tactic.NormNum

open MeasureTheory ProbabilityTheory

namespace TensorEngine

/-! ### Exponent readings (real powers of a positive base) -/

/-- `(N ^ a) ^ 2 = N ^ (2 a)` for a positive base (exponent readings). -/
lemma rpow_sq_eq {N : ℝ} (hN : 0 < N) (a : ℝ) : (N ^ a) ^ 2 = N ^ (2 * a) := by
  rw [← Real.rpow_natCast, ← Real.rpow_mul hN.le, mul_comm]
  norm_num

end TensorEngine

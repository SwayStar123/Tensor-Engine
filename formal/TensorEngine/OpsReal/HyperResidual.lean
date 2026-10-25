/- The executable hyper-residual op over ℝ. -/
import Mathlib.Algebra.BigOperators.Ring.Finset
import TensorEngine.Ops.HyperResidual
import TensorEngine.OpsReal

open Finset

namespace TensorEngine.Ops

@[simp] theorem hyperUpdate_apply {n d : Nat} (factor : ℝ) (stream : Fin n → Fin d → ℝ)
    (mixing : Fin n → Fin n → ℝ) (write : Fin n → ℝ) (branch : Fin d → ℝ)
    (k : Fin n) (c : Fin d) :
    hyperUpdate factor stream mixing write branch k c =
      (∑ j, mixing j k * stream j c) + factor * (write k * branch c) := by
  simp [hyperUpdate, sumFin_eq_sum]

end TensorEngine.Ops

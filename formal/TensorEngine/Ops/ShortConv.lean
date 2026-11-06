/- Executable short causal convolution, mirroring `primitives.shortconv.short_conv` (same conventions as
   `TensorEngine/Ops.lean`: generic over the scalar type, Lean core only). Bridged to ℝ in `OpsReal/ShortConv.lean`;
   evaluated on Float by `PrimCheck/Recurrence.lean` and compared with torch by
   `tests/test_lean_differential_recurrence.py`. -/
import TensorEngine.Ops

namespace TensorEngine.Ops

variable {α : Type}

/-- `primitives.shortconv.short_conv`, one sequence: y_tc = Σ_{j<K} w_cj x_{t−j,c}, zero before the first position.
    torch convolves the left-padded input (`F.pad(xf, (K - 1, 0))`) with the flipped taps (`weight.flip(-1)`), so
    its tap i reads x_{t−(K−1−i)} times w_{c,K−1−i}: tap j = K−1−i reads j positions back. -/
def shortConv [Zero α] [Add α] [Mul α] {T C K : Nat} (x : Fin T → Fin C → α) (w : Fin C → Fin K → α) :
    Fin T → Fin C → α :=
  fun t c => sumFin K fun j =>
    w c j * if j.val ≤ t.val then x ⟨t.val - j.val, by have := t.isLt; omega⟩ c else 0

end TensorEngine.Ops

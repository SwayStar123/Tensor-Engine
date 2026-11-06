/- The short convolution (`TensorEngine/Ops/ShortConv.lean`) over ℝ: its fold is the Finset sum over the taps. -/
import TensorEngine.Ops.ShortConv
import TensorEngine.OpsReal

namespace TensorEngine.Ops

@[simp] theorem shortConv_apply {T C K : ℕ} (x : Fin T → Fin C → ℝ) (w : Fin C → Fin K → ℝ) (t : Fin T)
    (c : Fin C) :
    shortConv x w t c = ∑ j : Fin K,
      w c j * if j.val ≤ t.val then x ⟨t.val - j.val, by have := t.isLt; omega⟩ c else 0 :=
  sumFin_eq_sum K _

end TensorEngine.Ops

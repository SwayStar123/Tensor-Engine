/- `linear_adjoint` (area Linear): kept apart from `Proofs/Linear.lean` so that users of the adjoint identity do not
   depend on the generated Linear claims. -/
import TensorEngine.OpsReal

namespace TensorEngine

open Ops

/-- The exact adjoint identity: `linearT` is the transpose of `linear`. -/
theorem linear_adjoint {m n : ℕ} (k : ℝ) (W : Fin m → Fin n → ℝ) (g : Fin m → ℝ) (x : Fin n → ℝ) :
    ∑ i, g i * Ops.linear k W x i = ∑ j, Ops.linearT k W g j * x j := by
  simp only [linear_apply, linearT_apply]
  calc ∑ i, g i * ((∑ j, W i j * x j) * k)
      = ∑ i, ∑ j, g i * W i j * x j * k := by
        refine Finset.sum_congr rfl fun i _ => ?_
        rw [Finset.sum_mul, Finset.mul_sum]
        exact Finset.sum_congr rfl fun j _ => by ring
    _ = ∑ j, ∑ i, g i * W i j * x j * k := Finset.sum_comm
    _ = ∑ j, (∑ i, g i * W i j) * k * x j := by
        refine Finset.sum_congr rfl fun j _ => ?_
        rw [Finset.sum_mul, Finset.sum_mul]
        exact Finset.sum_congr rfl fun i _ => by ring

end TensorEngine

/- Proof of the generated claim statement of area Lipschitz (`TensorEngine/Generated/Lipschitz.lean`, generated
   from `tensor_engine/claims/lipschitz.py`): l1-combined Lipschitz bounds compose by the matrix product. -/
import Mathlib.Algebra.BigOperators.Ring.Finset
import TensorEngine.Generated.Lipschitz

namespace TensorEngine

theorem lipschitz_composition_identity_holds : lipschitz_composition_identity := by
  intro ι σ _ _ X _ Z _ Y _ f u L K S T hL hf hu hS z hz z' hz'
  refine (hf _ (hS z hz) _ (hS z' hz')).trans ?_
  calc ∑ i, L i * dist (u i z) (u i z')
      ≤ ∑ i, L i * ∑ s, K i s * dist (z s) (z' s) :=
        Finset.sum_le_sum fun i _ => mul_le_mul_of_nonneg_left (hu i z hz z' hz') (hL i)
    _ = ∑ s, (∑ i, L i * K i s) * dist (z s) (z' s) := by
        simp_rw [Finset.mul_sum, Finset.sum_mul, mul_assoc]
        exact Finset.sum_comm

end TensorEngine

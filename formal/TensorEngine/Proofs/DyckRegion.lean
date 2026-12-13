/- Proof of the DyckRegion claims (`tensor_engine/claims/dyck_region.py`): `Proofs/DyckRegion/`. -/
import TensorEngine.Generated.DyckRegion
import TensorEngine.Proofs.DyckRegion.EliminateRun

namespace TensorEngine

open TensorEngine.BorelFeedback.VarDim

theorem dyck_refocusing_path_sum_identity_holds : dyck_refocusing_path_sum_identity :=
  fun U _ _ h n => refocusing_path_sum U h n

theorem dyck_primitive_block_identity_holds : dyck_primitive_block_identity :=
  fun hpath hint hopp => primitive_block_refocusing hpath hint hopp

theorem dyck_structural_pivot_identity_holds : dyck_structural_pivot_identity :=
  fun _ _ _ c h => ⟨fun T' => h.refocusing c T', fun R n hn _ _ T' => h.dyck_region c R n hn T',
    fun hgate => h.run hgate⟩

end TensorEngine

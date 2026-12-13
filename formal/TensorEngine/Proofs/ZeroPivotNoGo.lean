/- Proof of the ZeroPivotNoGo claim (`tensor_engine/claims/zero_pivot_nogo.py`): `Proofs/ZeroPivot/NoGo.lean`. -/
import TensorEngine.Generated.ZeroPivotNoGo
import TensorEngine.Proofs.ZeroPivot.NoGo

namespace TensorEngine

theorem zero_pivot_no_program_iff_identity_holds : zero_pivot_no_program_iff_identity :=
  @BorelFeedback.zero_pivot_no_program_iff

end TensorEngine

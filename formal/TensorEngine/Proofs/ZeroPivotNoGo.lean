/- Proof of the ZeroPivotNoGo claim (`tensor_engine/claims/zero_pivot_nogo.py`): `Proofs/ZeroPivot/NoGo.lean` and `Proofs/ZeroPivot/Support.lean`. -/
import TensorEngine.Generated.ZeroPivotNoGo
import TensorEngine.Proofs.ZeroPivot.NoGo
import TensorEngine.Proofs.ZeroPivot.Support

namespace TensorEngine

theorem zero_pivot_no_program_iff_identity_holds : zero_pivot_no_program_iff_identity :=
  @BorelFeedback.zero_pivot_no_program_iff

theorem borel_feedback_support_identity_holds : borel_feedback_support_identity :=
  ⟨fun h => BorelFeedback.supportHyp_of_constant h, fun h => BorelFeedback.borel_feedback_support h⟩

end TensorEngine

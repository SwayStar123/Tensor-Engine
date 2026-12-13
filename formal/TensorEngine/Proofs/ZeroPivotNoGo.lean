/- Proof of the ZeroPivotNoGo claims (`tensor_engine/claims/zero_pivot_nogo.py`): `Proofs/ZeroPivot/NoGo.lean`,
   `Support.lean` and `SupportStrict.lean`. -/
import TensorEngine.Generated.ZeroPivotNoGo
import TensorEngine.Proofs.ZeroPivot.NoGo
import TensorEngine.Proofs.ZeroPivot.SupportStrict
import TensorEngine.Proofs.ZeroPivot.Support

namespace TensorEngine

theorem zero_pivot_no_program_iff_identity_holds : zero_pivot_no_program_iff_identity :=
  @BorelFeedback.zero_pivot_no_program_iff

theorem borel_feedback_support_identity_holds : borel_feedback_support_identity :=
  ⟨fun h => BorelFeedback.supportHyp_of_constant h, BorelFeedback.support_strictly_extends_constant,
    fun h => BorelFeedback.borel_feedback_support h⟩

end TensorEngine

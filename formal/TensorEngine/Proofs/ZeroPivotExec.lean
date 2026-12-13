/- Proof of the ZeroPivotExec claim (`tensor_engine/claims/zero_pivot_exec.py`): the execution-level characterisation
   `BorelFeedback.borel_feedback_exec_iff` (`Proofs/ZeroPivot/Exec.lean`). -/
import TensorEngine.Generated.ZeroPivotExec
import TensorEngine.Proofs.ZeroPivot.Exec

namespace TensorEngine

theorem borel_feedback_exec_iff_identity_holds : borel_feedback_exec_iff_identity :=
  @BorelFeedback.borel_feedback_exec_iff

end TensorEngine

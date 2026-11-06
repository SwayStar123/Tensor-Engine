/- Proofs of the HyperDepth claims (`tensor_engine/claims/hyper_depth.py`): the executed Sinkhorn's column leakage
   and R1 consensus bounds on the executed `Ops.hyperUpdate` stack. -/
import TensorEngine.Generated.HyperDepth
import TensorEngine.Proofs.HyperDepth.Leakage
import TensorEngine.Proofs.HyperDepth.Stack

namespace TensorEngine

theorem sinkhorn_leakage_identity_holds : sinkhorn_leakage_identity :=
  ⟨HyperDepth.sinkhorn_column_sum_le, HyperDepth.sinkhorn_transpose_infty_bound,
    HyperDepth.sinkhorn_ones_defect, HyperDepth.sinkhorn_bound_stronger⟩

theorem hyper_consensus_feedback_identity_holds : hyper_consensus_feedback_identity :=
  ⟨HyperDepth.stack_disagreement, HyperDepth.stack_feedback⟩

end TensorEngine

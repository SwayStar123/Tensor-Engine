/- Proofs of the HyperDepth claims (`tensor_engine/claims/hyper_depth.py`): the executed Sinkhorn's column leakage,
   the sup-norm contraction of the executed `Ops.hyperUpdate` stack it drives, and consensus and feedback bounds for
   abstract, exactly doubly stochastic mixers (which the executed Sinkhorn with `eps > 0` is not). -/
import TensorEngine.Generated.HyperDepth
import TensorEngine.Proofs.HyperDepth.StackSup

namespace TensorEngine

theorem sinkhorn_leakage_identity_holds : sinkhorn_leakage_identity :=
  ⟨HyperDepth.sinkhorn_column_sum_le, HyperDepth.sinkhorn_constant_leak⟩

theorem sinkhorn_stack_sup_identity_holds : sinkhorn_stack_sup_identity :=
  fun heps hiters Z X c b hX => HyperDepth.sinkhorn_stack_sup_le heps hiters Z X c b hX

theorem hyper_consensus_feedback_identity_holds : hyper_consensus_feedback_identity :=
  ⟨HyperDepth.stack_disagreement, HyperDepth.stack_feedback, HyperDepth.stack_depth_bounds⟩

end TensorEngine

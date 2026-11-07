/- Proofs of the HyperDepth claims (`tensor_engine/claims/hyper_depth.py`): the executed Sinkhorn's column leakage,
   the sup-norm contraction of the executed `Ops.hyperUpdate` stack it drives, and its column defect under bounded
   logits with the disagreement and conditional feedback bounds it gives. -/
import TensorEngine.Generated.HyperDepth
import TensorEngine.Proofs.HyperDepth.Executed
import TensorEngine.Proofs.HyperDepth.StackSup

namespace TensorEngine

theorem sinkhorn_leakage_identity_holds : sinkhorn_leakage_identity :=
  fun hn heps hiters Z j => HyperDepth.sinkhorn_column_sum_le hn heps hiters Z j

theorem sinkhorn_stack_sup_identity_holds : sinkhorn_stack_sup_identity :=
  ⟨fun heps hiters Z X c b hX => HyperDepth.sinkhorn_stack_sup_le heps hiters Z X c b hX,
    fun heps hiters Z X c b W hX hW => HyperDepth.sinkhorn_stack_sup_geom heps hiters Z X c b W hX hW⟩

theorem sinkhorn_stack_consensus_identity_holds : sinkhorn_stack_consensus_identity :=
  ⟨fun hn hiters heps hsmall Z hZ j => HyperDepth.sinkhorn_column_defect_le hn hiters heps hsmall Z hZ j,
    fun L => HyperDepth.sinkhorn_stack_disagreement L, fun L => HyperDepth.sinkhorn_stack_feedback L⟩

end TensorEngine

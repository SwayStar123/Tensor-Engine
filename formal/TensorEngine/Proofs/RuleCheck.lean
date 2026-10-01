/- Proofs of the generated claim statements of area RuleCheck (`TensorEngine/Generated/RuleCheck.lean`, generated
   from `tensor_engine/claims/rulecheck.py`), and the soundness of the Lean model of the engine's rules
   (`TensorEngine/Rules/Model.lean`):
   * `Proofs/RuleCheck/Exp.lean`: the semantics of exponent vectors (coordinates, real exponent along a ray);
   * `Proofs/RuleCheck/Scale.lean`: a claim's exponent reading is sound, generically (`exponent_sound`,
     `present_sound`), and so is `_prune` (`upperSum_prune`);
   * `Proofs/RuleCheck/Forward*.lean`, `Delta.lean`, `Backward.lean`: per-op soundness of the model's rules;
   * `Proofs/RuleCheck/Graph.lean`: graph-level soundness (`graph_sound`). -/
import TensorEngine.Generated.RuleCheck
import TensorEngine.Proofs.Common
import TensorEngine.Proofs.RuleCheck.Backward
import TensorEngine.Proofs.RuleCheck.Delta2
import TensorEngine.Proofs.RuleCheck.Backward3
import TensorEngine.Proofs.RuleCheck.Link
import TensorEngine.Proofs.RuleCheck.Link2
import TensorEngine.Proofs.RuleCheck.ChannelGraph
import TensorEngine.Proofs.RuleCheck.Graph

open MeasureTheory ProbabilityTheory

namespace TensorEngine

open Ops

theorem rule_model_graph_sound_identity_holds : rule_model_graph_sound_identity :=
  fun _ _ q nodes env final => Rules.graph_sound q nodes env final

theorem rule_model_forward_graph_from_claims_identity_holds : rule_model_forward_graph_from_claims_identity :=
  fun _ _ hr q ops env final h henv hyp => Rules.forward_graph_sound_of_claims hr q ops env final h henv hyp

end TensorEngine

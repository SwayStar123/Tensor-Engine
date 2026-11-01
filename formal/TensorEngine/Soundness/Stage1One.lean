/- Stage 1 at depth one: the one-hidden-layer MLP's readout coherence and output change at x* are bounded away from 0
   (`coherence_one`, `outChange_one`), so the engine's point is maximal and the lexicographic maximum of the executed
   feasible set for normalised SGD and Adam's first step. -/
import TensorEngine.Soundness.K1Step
import TensorEngine.Soundness.StageK

namespace TensorEngine.Soundness

/-- Stage 1 at depth one. -/
theorem stage1One : Stage1At 1 :=
  stage1At_of_step 1 coherence_one (changeLower_of_le_two (by norm_num)) outChange_one

end TensorEngine.Soundness

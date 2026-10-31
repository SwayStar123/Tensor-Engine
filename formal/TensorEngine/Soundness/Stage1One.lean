/- Stage 1 at depth one (M1): the one-hidden-layer MLP's deep facts hold, so the engine's point is maximal and the
   lexicographic maximum of the executed feasible set for normalised SGD and Adam's first step. -/
import TensorEngine.Soundness.AtXstar
import TensorEngine.Soundness.K1Step

namespace TensorEngine.Soundness

/-- The deep facts at k = 1. -/
theorem deepFacts_one : DeepFacts 1 :=
  ⟨deepInit_one, backpropInit_one, backpropDeloc_one, nonDeg_one, coherence_one, changeLower_one, outChange_one⟩

/-- M1: `Stage1` at k = 1. -/
theorem stage1One : Stage1One := stage1_of 1 deepFacts_one

end TensorEngine.Soundness

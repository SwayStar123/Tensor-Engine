/- Stage 1 at every depth from the one-step limit facts alone: the init-level deep facts hold for every k
   (`deepInit_all`, `backpropInit_all`, `backpropDeloc_all`, `nonDeg_all`), so `Stage1At k` rests on the readout
   coherence, the hidden changes and the output change at x*; at k = 2 the hidden change follows from the coherence. -/
import TensorEngine.Soundness.AtXstar
import TensorEngine.Soundness.Backprop
import TensorEngine.Soundness.ChangeLast
import TensorEngine.Soundness.NonDegK

namespace TensorEngine.Soundness

/-- Every depth from the one-step limit facts at x*. -/
theorem stage1At_of_step (k : ℕ) (hC : Coherence k) (hL : ChangeLower k) (hO : OutChange k) : Stage1At k :=
  stage1_of k ⟨deepInit_all k, backpropInit_all k, backpropDeloc_all k, nonDeg_all k, hC, hL, hO⟩

/-- Depth two from the readout coherence and the output change. -/
theorem stage1At_two (hC : Coherence 2) (hO : OutChange 2) : Stage1At 2 :=
  stage1At_of_step 2 hC (changeLower_two hC) hO

end TensorEngine.Soundness

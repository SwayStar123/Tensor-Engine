/- The alpha statement of `prop_depth_alignment`, second half: at alpha = 1/2 the coherent prop reading gives a DIFFERENT
   evaluation from the default (the stream's accumulated change depth^1/2 against 1). Kernel evaluation, Lean core only
   (the first half, equality at alpha = 1, is `evaluate_aligned_eq` in Model.lean). -/
import TensorEngine.Proofs.TrainedDeep.Model

namespace TensorEngine.Rules.PreNorm

theorem evaluate_half_ne :
    evaluateStreams true (opsHalf "independent") (inputVals 1) MAX_STREAM_ITERATIONS [] 0
      ≠ evaluateStreams true (opsHalf "aligned") (inputVals 1) MAX_STREAM_ITERATIONS [] 0 := by
  rw [evaluate_half_eq, evaluate_half_aligned_eq]
  decide +kernel

end TensorEngine.Rules.PreNorm

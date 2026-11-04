/- The depth-policy statement's second half: at alpha = 1/2 the tied selector gives a DIFFERENT
   evaluation from the untied selector (the tied forward bound fails). Kernel evaluation, Lean core only
   (the first half, at alpha = 1 the tied selector changes only the prop entries of the stream, its norms and the
   residual, `valsAligned`, is `evaluate_aligned_eq` in Model.lean). -/
import TensorEngine.Proofs.TrainedDeep.Model

namespace TensorEngine.Rules.PreNorm

theorem evaluate_half_ne :
    evaluateStreams true (opsHalf "independent") (inputVals 1) MAX_STREAM_ITERATIONS [] 0
      ≠ evaluateStreams true (opsHalf "aligned") (inputVals 1) MAX_STREAM_ITERATIONS [] 0 := by
  rw [evaluate_half_eq, evaluate_half_aligned_eq]
  decide +kernel

end TensorEngine.Rules.PreNorm

/- Executable step-2 Gram entries and their equality to `Ch.GT`. -/
import TensorEngine.Proofs.AttentionLimit.Chain

namespace TensorEngine.Programs.AttnNet.Gm2

open Ch

/-- One evaluator entry, kernel-evaluated over Rat. -/
theorem gramEntry_f0f1_half : gramEntry (1 / 2 : Rat) ![1, 1] (.f0f1 1 0) = 1 / 2 := by decide +kernel

end TensorEngine.Programs.AttnNet.Gm2

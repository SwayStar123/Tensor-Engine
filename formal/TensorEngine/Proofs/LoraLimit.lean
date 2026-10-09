import TensorEngine.Generated.LoraLimit

namespace TensorEngine

open scoped BigOperators

theorem fixed_rank_zero_init_identity_holds : fixed_rank_zero_init_identity := by
  refine ⟨?_, ?_, LoraLimit.step1_nonzero_witness⟩
  · intro r m η u g hg
    exact ⟨fun i => LoraLimit.out_signStep η u g hg i, LoraLimit.upstreamGrad_zero g⟩
  · intro r m η uN u g hu i
    exact LoraLimit.output_tendsto η uN u g hu i

end TensorEngine

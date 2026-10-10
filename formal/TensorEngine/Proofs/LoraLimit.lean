import TensorEngine.Generated.LoraLimit

namespace TensorEngine

open scoped BigOperators

theorem fixed_rank_zero_init_identity_holds : fixed_rank_zero_init_identity := by
  unfold fixed_rank_zero_init_identity
  constructor
  · intro r m η u g
    exact ⟨fun i => LoraLimit.out_signStep η u g i, LoraLimit.upstreamGrad_zero g⟩
  · norm_num

end TensorEngine

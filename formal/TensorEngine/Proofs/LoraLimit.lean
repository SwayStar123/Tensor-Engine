import TensorEngine.Generated.LoraLimit

namespace TensorEngine

open scoped BigOperators

theorem fixed_rank_zero_init_identity_holds : fixed_rank_zero_init_identity := by
  intro r m η u g
  exact ⟨fun i => LoraLimit.out_signStep η u g i, LoraLimit.upstreamGrad_zero g⟩

end TensorEngine

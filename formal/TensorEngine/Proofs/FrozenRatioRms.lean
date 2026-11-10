/- Proofs for `tensor_engine/claims/frozen_ratio_rms.py`: the frozen-filter RMS of Adam's ratio step. The abstract sandwich
   is `FrozenRatioRms/Sandwich`, the weight algebra `FrozenRatioRms/Weights`, the Gaussian ingredients and the assembly
   over the executed `Ops.adamUpdate` `FrozenRatioRms/Assembly`, the witnesses `FrozenRatioRms/Witness`. -/
import TensorEngine.Generated.FrozenRatioRms
import TensorEngine.Proofs.FrozenRatioRms.Witness

open MeasureTheory ProbabilityTheory

namespace TensorEngine

theorem frozen_ratio_rms_identity_holds : frozen_ratio_rms_identity := by
  refine ⟨fun hb1 hlt hb2 => ema_weight_ratio hb1 hlt hb2, ?_, ?_,
    fun h κ hh hh1 hκ hκ1 => clock_ratio_bound hh hh1 hκ hκ1, sandwich_witness, gaussian_witness⟩
  · intro Ω _ _ m v s e W p K hm hv hm2 hm4 hs he hp hK hv0 hmv hpr h4
    exact ratio_rms_sandwich m v hm hv hm2 hm4 s e W p K hs he hp hK hv0 hmv hpr h4
  · intro Ω _ _ n ξ b1 b2 e r σ g hn hmeas hind hlaw hb1 hlt hb2 he hs hc hg
    exact frozen_ratio_rms hn ξ hmeas hind hlaw b1 b2 e r σ hb1 hlt hb2 he hs hc g hg

end TensorEngine

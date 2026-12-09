/- Proofs of area OrderAttainment (`Generated/OrderAttainment.lean`): the core lemmas are in `OrderAttainment/`. -/
import TensorEngine.Generated.OrderAttainment
import TensorEngine.Proofs.OrderAttainment.CatchUp
import TensorEngine.Proofs.OrderAttainment.MaxPlus
import TensorEngine.Proofs.OrderAttainment.Stall

namespace TensorEngine

theorem catch_up_identity_holds : catch_up_identity := by
  unfold catch_up_identity
  intro X _ Φ hΦ Ψ K hΨ hK U L h0 hU hL m j hm hj hj'
  exact OrderAttainment.catch_up Φ hΦ Ψ K hΨ hK U L h0 hU hL m j hm hj hj'

theorem maxplus_stabilises_identity_holds : maxplus_stabilises_identity := by
  unfold maxplus_stabilises_identity
  intro N A b hcyc x hx
  exact OrderAttainment.maxplus_stabilises A b hcyc x hx

theorem stall_zero_cycle_identity_holds : stall_zero_cycle_identity := by
  unfold stall_zero_cycle_identity
  intro N A b U1 xs y hfix hpost hU1 hle hne
  exact OrderAttainment.stall_zero_cycle A b U1 xs y hfix hpost hU1 hle hne

theorem stall_active_cycle_identity_holds : stall_active_cycle_identity := by
  unfold stall_active_cycle_identity
  intro N P a bb Φ hΦ xs y hfix hpost hle hne
  exact OrderAttainment.stall_active_cycle a bb Φ hΦ xs y hfix hpost hle hne

end TensorEngine

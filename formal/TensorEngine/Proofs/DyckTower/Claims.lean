import TensorEngine.Generated.DyckTower
import TensorEngine.Proofs.DyckTower.Theorem

namespace TensorEngine

open BorelFeedback.VarDim.Tower

theorem vardim_borel_tower_identity_holds : vardim_borel_tower_identity := by
  intro C _ _ _ M k r U W R δ
  exact W.vardim_borel_tower

theorem vardim_borel_slice_identity_holds : vardim_borel_slice_identity :=
  slice_failure

theorem vardim_tower_window_identity_holds : vardim_tower_window_identity := by
  intro C _ _ _ M k r U W R t
  exact W.window_failure

theorem vardim_shifted_variance_identity_holds : vardim_shifted_variance_identity :=
  fun hm p hp b q hq _ => shifted_variance hm p hp b q hq

theorem vardim_polynomial_pivot_floor_identity_holds : vardim_polynomial_pivot_floor_identity := by
  intro C _ _ _ M K P
  exact polynomial_floor P

theorem vardim_borel_pivot_floor_identity_holds : vardim_borel_pivot_floor_identity := by
  intro C _ _ _ M K P
  exact borel_floor P

end TensorEngine

/- Proofs of the TransposeBounds claims (`tensor_engine/claims/transpose_bounds.py`), from
   `Proofs/TransposeBounds/Core.lean`. -/
import TensorEngine.Generated.TransposeBounds

namespace TensorEngine

theorem transpose_sandwich_identity_holds : transpose_sandwich_identity :=
  fun ξ dir X H ρ hξ hd hH hHn => TransposeBounds.sandwich ξ dir X H ρ hξ hd hH hHn

theorem transpose_unordered_identity_holds : transpose_unordered_identity :=
  fun ξ dir X H q h hξ hd hq hh hHn => TransposeBounds.unordered ξ dir X H q h hξ hd hq hh hHn

theorem radial_share_bound_identity_holds : radial_share_bound_identity :=
  ⟨TransposeBounds.radial_step, TransposeBounds.radial_product, TransposeBounds.radial_separated⟩

end TensorEngine

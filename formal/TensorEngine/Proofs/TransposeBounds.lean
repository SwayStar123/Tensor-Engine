/- Proofs of the TransposeBounds claims (`tensor_engine/claims/transpose_bounds.py`), from
   `Proofs/TransposeBounds/{Core,Limit,Width}.lean`. -/
import TensorEngine.Generated.TransposeBounds

namespace TensorEngine

theorem transpose_sandwich_identity_holds : transpose_sandwich_identity :=
  fun ξ dir X H ρ hξ hd hH hHn => TransposeBounds.sandwich ξ dir X H ρ hξ hd hH hHn

theorem transpose_sandwich_limit_identity_holds : transpose_sandwich_limit_identity := by
  intro C _ S ρ T L p P hρ k hk htr hord
  refine ⟨TransposeBounds.sandwich_limit S ρ P hρ hk htr hord, fun n hn => ?_⟩
  obtain ⟨hZ, hX, -⟩ := TransposeBounds.sandwich_width S ρ P hρ hk htr hord n hn
  exact ⟨hZ, hX⟩

theorem transpose_unordered_identity_holds : transpose_unordered_identity :=
  fun ξ dir X H q h hξ hd hq hh hHn => TransposeBounds.unordered ξ dir X H q h hξ hd hq hh hHn

theorem radial_share_bound_identity_holds : radial_share_bound_identity :=
  ⟨TransposeBounds.radial_step, TransposeBounds.radial_product, TransposeBounds.radial_separated⟩

end TensorEngine

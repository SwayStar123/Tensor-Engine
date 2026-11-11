/- Proofs of the TransposeBounds claims (`tensor_engine/claims/transpose_bounds.py`), from
   `Proofs/TransposeBounds/{Core,Limit,Width,Event,Program,SumProgram}.lean`. -/
import TensorEngine.Generated.TransposeBounds
import TensorEngine.Proofs.TransposeBounds.LimitWitness
import TensorEngine.Proofs.TransposeBounds.Width

namespace TensorEngine

theorem transpose_sandwich_identity_holds : transpose_sandwich_identity :=
  fun ξ dir X H ρ hξ hd hH hHn => TransposeBounds.sandwich ξ dir X H ρ hξ hd hH hHn

theorem transpose_sandwich_limit_identity_holds : transpose_sandwich_limit_identity := by
  intro C _ S ρ T L p P hρ k hk htr hord
  refine ⟨TransposeBounds.sandwich_limit S ρ P hρ hk htr hord, fun n hn => ?_⟩
  obtain ⟨hZ, hX, -, -, hband⟩ := TransposeBounds.sandwich_width S ρ P hρ hk htr hord n hn
  exact ⟨hZ, hX, hband⟩

theorem transpose_event_core_identity_holds : transpose_event_core_identity :=
  ⟨fun S T Ξ Pc δ y p c ρ x q hρ hx hq0 hqx hadj hop hPc hgram hp hy hc =>
    TransposeBounds.transpose_event_bound S T Ξ Pc δ y p c ρ x q hρ hx hq0 hqx hadj hop hPc hgram hp hy hc,
    TransposeBounds.event_errors_le⟩

theorem transpose_event_program_identity_holds : transpose_event_program_identity :=
  ⟨fun W δ => TransposeBounds.linearT_topBlk W δ,
    fun mat tr X hX Wc m d hd hO hpF hpB cap hcap u ε δ hu hε hε1 hδ hray =>
      TransposeBounds.transpose_sandwich_program mat tr X hX Wc m d hd hO hpF hpB cap hcap hu hε hε1 hδ hray⟩

theorem transpose_sum_program_identity_holds : transpose_sum_program_identity :=
  fun mat tr X hX Wc m d hd hpF hpB cap hcap _ site dv hdv hsW hdist hG capS J hcapS hJ hJ1 _ _ _ hu huS hε hε1 hδ
      hsite =>
    TransposeBounds.transpose_sum_program mat tr X hX Wc m d hd hpF hpB cap hcap site dv hdv hsW hdist hG capS J hcapS
      hJ hJ1 hu huS hε hε1 hδ hsite

theorem transpose_unordered_identity_holds : transpose_unordered_identity :=
  fun ξ dir X H q h hξ hd hq hh hHn => TransposeBounds.unordered ξ dir X H q h hξ hd hq hh hHn

theorem radial_share_bound_identity_holds : radial_share_bound_identity :=
  ⟨TransposeBounds.radial_step, TransposeBounds.radial_product, TransposeBounds.radial_separated⟩

end TensorEngine

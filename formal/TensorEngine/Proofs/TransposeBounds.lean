/- Proofs of the TransposeBounds claims (`tensor_engine/claims/transpose_bounds.py`), from
   `Proofs/TransposeBounds/{Core,Limit,Width,Event,Program,PerToken}.lean` and
   `Proofs/RandomBackward.lean`. -/
import TensorEngine.Generated.TransposeBounds
import TensorEngine.Proofs.TransposeBounds.LimitWitness
import TensorEngine.Proofs.TransposeBounds.Width
import TensorEngine.Proofs.TransposeBounds.PerToken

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
    TransposeBounds.event_core S T Ξ Pc δ y p c ρ x q hρ hx hq0 hqx hadj hop hPc hgram hp hy hc,
    fun _ _ _ _ _ _ hq0 hqx hΔ hP0 hP hV => TransposeBounds.event_band hq0 hqx hΔ hP0 hP hV,
    TransposeBounds.event_errors_le⟩

theorem transpose_event_program_identity_holds : transpose_event_program_identity :=
  ⟨fun W δ => TransposeBounds.linearT_topBlk W δ,
    fun mat tr X hX Wc m d hd hO hpF hpB cap hcap u ε δ hu hε hε1 hδ hray =>
      TransposeBounds.event_program mat tr X hX Wc m d hd hO hpF hpB cap hcap hu hε hε1 hδ hray⟩

theorem transpose_unordered_identity_holds : transpose_unordered_identity :=
  fun ξ dir X H q h hξ hd hq hh hHn => TransposeBounds.unordered ξ dir X H q h hξ hd hq hh hHn

theorem radial_share_bound_identity_holds : radial_share_bound_identity :=
  ⟨TransposeBounds.radial_step, TransposeBounds.radial_product, TransposeBounds.radial_separated⟩

theorem per_token_step0_backward_identity_holds : per_token_step0_backward_identity := by
  refine ⟨?_, ?_⟩
  · intro n_out n_in Q Θ _ ν _ h hh F hF u ε hu hlo hhi hout
    exact TransposeBounds.per_token_band ν h hh F hF hu hlo hhi hout
  · intro n_out hn Θ _ ν _ h hh F hF
    exact TransposeBounds.per_token_release hn ν h hh F hF

theorem per_token_step0_backward_any_token_count_holds : per_token_step0_backward_any_token_count :=
  per_token_step0_backward_identity_holds.1

theorem fresh_backward_read_identity_holds : fresh_backward_read_identity :=
  fun B ok hg k j => RandomBackward.fresh_energy B ok hg k j

theorem fresh_backward_concentration_identity_holds : fresh_backward_concentration_identity :=
  fun W g κ hc hr hL h0 h2 h4 => ⟨(RandomBackward.fresh_vector W g κ hc hr hL h0 h2 h4).2,
    fun hT hn _ hη => RandomBackward.fresh_tail W g κ hc hr hL h0 h2 h4 hT hn hη⟩

theorem transpose_reuse_excess_identity_holds : transpose_reuse_excess_identity :=
  fun p k s μ4 W dy hL hi h0 h2 h4 hp => RandomBackward.reuse_excess p k s μ4 W dy hL hi h0 h2 h4 hp

end TensorEngine

/- Proofs of the generated claim statements of area StreamTransport (`TensorEngine/Generated/StreamTransport.lean`,
   generated from `tensor_engine/claims/stream_transport.py`), from `Proofs/StreamTransport/*.lean`. -/
import TensorEngine.Generated.StreamTransport

namespace TensorEngine

theorem stream_transport_perturbation_identity_holds : stream_transport_perturbation_identity :=
  fun _ _ _ _ hK => ⟨StreamTransport.norm_seg_add_le_insertion_parts hK, StreamTransport.norm_seg_add_le hK⟩

theorem stream_transport_rotation_summation_identity_holds : stream_transport_rotation_summation_identity :=
  fun A W n => StreamTransport.rotation_summation_by_parts A W n

theorem stream_transport_doob_intervals_identity_holds : stream_transport_doob_intervals_identity := by
  intro _ _ _ _ _ _ _ _ _ _ _ _ _ hA hind hint hlam hmean _ hp L
  exact StreamTransport.lintegral_sup_interval_rpow_le_of_iIndep hA hind hint hlam hmean hp L

theorem stream_transport_frame_change_identity_holds : stream_transport_frame_change_identity :=
  fun _ _ hQ hAQ => ⟨StreamTransport.norm_seg_frameMap hQ hAQ, fun hAP l _ hk =>
    StreamTransport.norm_seg_frameMap_eq hQ hAQ hAP l hk⟩

theorem stream_transport_scalar_mean_identity_holds : stream_transport_scalar_mean_identity :=
  fun _ _ _ _ _ _ h => StreamTransport.exists_integral_eq_smul_one_of_reflection h

theorem stream_transport_moving_frame_identity_holds : stream_transport_moving_frame_identity :=
  fun _ _ _ _ _ _ _ _ _ _ _ _ hι hιe hιr hF hJ hR hRu hr hRF hJt hact hFm hJm hRm hW hind hid hinv hint hO0 hO0h =>
    StreamTransport.lintegral_sup_interval_block_transport_le hι hιe hιr hF hJ hR hRu hr hRF hJt hact hFm hJm hRm
      hW hind hid hinv hint hO0 hO0h

end TensorEngine

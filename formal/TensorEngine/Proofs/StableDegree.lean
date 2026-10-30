/- Proofs of the generated claim statements of area StableDegree (`TensorEngine/Generated/StableDegree.lean`, generated
   from `tensor_engine/claims/stable_degree.py`). One `<claim>_identity_holds` per claim. Lemmas under `Proofs/StableDegree/`. -/
import Mathlib.Probability.Moments.Basic
import TensorEngine.Generated.StableDegree
import TensorEngine.Proofs.StableDegree.AdamAll
import TensorEngine.Proofs.StableDegree.AdamFree

open MeasureTheory ProbabilityTheory

namespace TensorEngine

theorem degree_transfer_identity_holds : degree_transfer_identity :=
  ⟨fun G G' hd p hG hG' f L hf ε hε => Programs.StableDeg.avg_transfer_deg G G' hd p hG hG' hf ε hε,
   fun R u u' => Programs.StableDeg.clip_sub_le R u u',
   fun f L p hf R hR u => Programs.StableDeg.tail_bound hf hR u⟩

theorem degree_upgrade_identity_holds : degree_upgrade_identity :=
  ⟨fun G Z hZ h1 p hUI => Programs.StableDeg.convDeg_of_tailUI hZ h1 p hUI,
   fun G Z hZ p h => Programs.StableDeg.tailUI_of_convDeg hZ p h,
   fun Z hZ q => ⟨Programs.StableDeg.integrable_normPow_Z hZ q, Programs.StableDeg.tendsto_tailInt hZ q⟩,
   fun q R => ⟨Programs.StableDeg.pseudoLipschitz_normPow q, Programs.StableDeg.pseudoLipschitz_cutoffPow q R⟩,
   fun q A H C hC hdom hH => Programs.StableDeg.tailUI_of_dom hC hdom hH,
   fun G Z hZ h1 p hw => Programs.StableDeg.convDeg_of_weakTailUI hZ h1 p hw,
   fun q G hb => Programs.StableDeg.weakTailUI_of_bdd_moment hb⟩

theorem stable_master_degree_identity_holds : stable_master_degree_identity :=
  ⟨fun mat tr σ φ ψ _K hφS hψS p => Programs.StableDeg.stable_master_degree mat tr σ φ ψ hφS hψS p,
   fun mat tr σ φ ψ hφ hψ K hRS p => Programs.StableDeg.tailUI_of_rankStable mat tr σ φ ψ hφ hψ K hRS p,
   fun mat tr σ φ ψ _K hφS hψS _p hp => Programs.StableDeg.tailUI_of_stable_le_one mat tr σ φ ψ hφS hψS hp⟩

theorem mlp_t_steps_degree_identity_holds : mlp_t_steps_degree_identity :=
  fun act dact dl η T p ha hd hl ⟨B, hB⟩ => Programs.StableDeg.mlpT_degree ha hd hB hl η T p

theorem adam_net_avg_degree_identity_holds : adam_net_avg_degree_identity :=
  fun c T hc _D sel hsel p => Programs.StableDeg.adam_net_avg_degree hc sel hsel p

theorem adam_net_avg_degree_free_identity_holds : adam_net_avg_degree_free_identity :=
  ⟨fun c T p => Programs.StableDeg.tailUI_initCols c T p,
   fun c T hc _D sel hsel hk p => Programs.StableDeg.adam_net_avg_all_degrees hc sel hsel
     (fun d h2 s hs => absurd hs (by rw [hk d h2]; exact Nat.not_lt_zero s)) p⟩

theorem adam_net_avg_all_degrees_identity_holds : adam_net_avg_all_degrees_identity :=
  ⟨fun c T hc _D sel hsel hpiv p => Programs.StableDeg.adam_net_avg_all_degrees hc sel hsel hpiv p,
   fun η β₁ β₂ e0 T hb2 hb2' he hη hb0 hb1 _D sel hsel p =>
     Programs.StableDeg.adam_tanh_all_degrees η β₁ β₂ e0 T hb2 hb2' he hη hb0 hb1 sel hsel p⟩

theorem adam_loss_scalar_bound_identity_holds : adam_loss_scalar_bound_identity :=
  fun c T t hc ht => Programs.StableDeg.adam_dl_eventual_bound hc ht

theorem tailui_algebra_identity_holds : tailui_algebra_identity :=
  ⟨fun H a C hC ha hH => Programs.StableDeg.tailUI_mul_of_uniform_bound a hC ha hH,
   fun A B H CA CB hCA hCB hA hB hH => Programs.StableDeg.tailUI_add_of_dom hCA hCB hA hB hH,
   fun H a C hC ha hH => Programs.StableDeg.tailUI_mul_of_eventual_bound a hC ha hH⟩

end TensorEngine

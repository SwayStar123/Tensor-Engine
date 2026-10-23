/- Proofs of the generated claim statements of area StableDegree (`TensorEngine/Generated/StableDegree.lean`, generated
   from `tensor_engine/claims/stable_degree.py`). One `<claim>_identity_holds` per claim. Lemmas under `Proofs/StableDegree/`. -/
import Mathlib.Probability.Moments.Basic
import TensorEngine.Generated.StableDegree
import TensorEngine.Proofs.Common
import TensorEngine.Proofs.StableDegree.Stable
import TensorEngine.Proofs.StableDegree.Adam
import TensorEngine.Proofs.StableDegree.AdamFree
import TensorEngine.Proofs.StableDegree.Domination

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
  ⟨fun mat tr σ φ ψ hψ _K hφS hψS p => Programs.StableDeg.stable_master_degree mat tr σ φ ψ hψ hφS hψS p,
   fun mat tr σ φ ψ hφ hψ K hRS p => Programs.StableDeg.tailUI_of_rankStable mat tr σ φ ψ hφ hψ K hRS p,
   fun mat tr σ φ ψ hψ _K hφS hψS _p hp => Programs.StableDeg.tailUI_of_stable_le_one mat tr σ φ ψ hψ hφS hψS hp⟩

theorem mlp_t_steps_degree_identity_holds : mlp_t_steps_degree_identity :=
  fun act dact dl η T p ha hd hl ⟨B, hB⟩ => Programs.StableDeg.mlpT_degree ha hd hB hl η T p

theorem adam_net_avg_degree_identity_holds : adam_net_avg_degree_identity := by
  refine ⟨fun c T hc hP _D sel hsel p => ?_, fun η β₁ β₂ e0 T hη hb0 hb1 hb2 hb2' he _D sel hsel p => ?_⟩
  · have hRS := Programs.AdamMlp.rankStable_of_pivots hc T (Programs.AdamMlp.outerPL_star T hc).1
      (Programs.AdamMlp.outerPL_star T hc).2 hP
    exact Programs.StableDeg.adam_net_avg_degree hc hRS sel hsel p
  · exact Programs.StableDeg.adam_net_avg_degree (Programs.AdamMlp.reg_tanhCfg hb2 hb2' he)
      (Programs.AdamMlp.rankStable_tanhCfg T hη hb0 hb1 hb2 hb2' he) sel hsel p

theorem adam_net_avg_degree_free_identity_holds : adam_net_avg_degree_free_identity := by
  refine ⟨fun c T p => Programs.StableDeg.tailUI_initCols c T p,
    fun c T hc hP _D sel hsel hk p => ?_, fun η β₁ β₂ e0 T hη hb0 hb1 hb2 hb2' he _D sel hsel hk p => ?_⟩
  · have hRS := Programs.AdamMlp.rankStable_of_pivots hc T (Programs.AdamMlp.outerPL_star T hc).1
      (Programs.AdamMlp.outerPL_star T hc).2 hP
    exact Programs.StableDeg.adam_net_avg_degree_free hc hRS sel hsel hk p
  · exact Programs.StableDeg.adam_net_avg_degree_free (Programs.AdamMlp.reg_tanhCfg hb2 hb2' he)
      (Programs.AdamMlp.rankStable_tanhCfg T hη hb0 hb1 hb2 hb2' he) sel hsel hk p

theorem adam_loss_scalar_bound_identity_holds : adam_loss_scalar_bound_identity :=
  fun c T t hc hRS ht => Programs.StableDeg.adam_dl_eventual_bound hc hRS ht

theorem tailui_algebra_identity_holds : tailui_algebra_identity :=
  ⟨fun H a C hC ha hH => Programs.StableDeg.tailUI_mul_of_uniform_bound a hC ha hH,
   fun A B H CA CB hCA hCB hA hB hH => Programs.StableDeg.tailUI_add_of_dom hCA hCB hA hB hH,
   fun H a C hC ha hH => Programs.StableDeg.tailUI_mul_of_eventual_bound a hC ha hH⟩

end TensorEngine

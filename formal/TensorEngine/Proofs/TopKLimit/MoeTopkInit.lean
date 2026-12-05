/- Proof of `moe_topk_init_identity` (`tensor_engine/claims/topk_limit.py`). -/
import TensorEngine.Generated.TopKLimit
import TensorEngine.Proofs.TopKLimit.MoeTopkInit.GramLimit
import TensorEngine.Proofs.TopKLimit.MoeTopkInit.MemberGram

open MeasureTheory
open TensorEngine.TopKLimit

namespace TensorEngine

theorem moe_topk_init_identity_holds : moe_topk_init_identity := by
  intro B N act dact φ dφ hreg k hk xs R hR hpos cR hcR c0 _ hlim
  obtain ⟨_, hact⟩ := hreg.act_lip
  obtain ⟨_, hφ⟩ := hreg.φ_lip
  refine ⟨initSelection_tendsto hact hreg.φ_mono k xs R hR hpos cR hcR, ?_, ?_⟩
  · intro b b'
    exact execGram_inLaw_of_expertGram (N := N) hact hφ.continuous hreg.φ_mono hreg.φ_pos
      k xs R (memberKer act R) hR hpos cR hcR c0 hlim b b'
      (expertGram_inProb (N := N) hact xs R hR b b')
  · rintro rfl b
    have h := execGram_inLaw_of_expertGram (N := N) hact hφ.continuous hreg.φ_mono hreg.φ_pos
      k xs R (memberKer act R) hR hpos cR hcR 0 hlim b b
      (expertGram_inProb (N := N) hact xs R hR b b)
    have he : (fun G : Fin N → Fin B → ℝ => routedGram φ k 0 (memberKer act R) G b b) =
        fun _ => memberKer act R b b / k :=
      funext fun G => routedGram_zero_self (hreg.φ_pos 0) hk (memberKer act R) G b
    rw [he, Measure.map_const, measure_univ, one_smul] at h
    simpa only [pow_two] using inProb_of_inLaw_dirac h

end TensorEngine

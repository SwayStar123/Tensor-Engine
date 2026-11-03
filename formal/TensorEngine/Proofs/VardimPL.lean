/- Width-uniform all-order moments of pseudo-Lipschitz moment-free programs on the shipped evaluator (p7c round C). -/
import TensorEngine.Generated.VardimPL
import TensorEngine.Proofs.VardimPL.LawStability
import TensorEngine.Proofs.VardimPL.Moments
import TensorEngine.Proofs.VardimPL.Truncation
import TensorEngine.Proofs.VardimPL.MasterWitness

namespace TensorEngine

theorem uniform_moments_pl_identity_holds : uniform_moments_pl_identity :=
  fun S _ _ _ _ _ P hb => VardimReal.uniform_moments_pl S P hb

theorem pl_witness_moments_identity_holds : pl_witness_moments_identity := fun R => by
  obtain ⟨-, -, h3, t3, h4, t4⟩ := VardimReal.swigluSpec_classes
  exact ⟨VardimReal.swigluSpec_pl, fun L h => VardimReal.swigluSpec_not_lipschitz L h.toLipschitz, h3, t3, h4, t4,
    VardimReal.reluGramSpec_pl, by simpa using VardimReal.Balanced.const (C := Bool) le_rfl,
    VardimReal.swiglu_uniform_moments R, VardimReal.reluGram_uniform_moments R⟩

theorem lipschitz_program_moments_identity_holds : lipschitz_program_moments_identity :=
  fun S _ _ _ _ _ _ _ P hb hB hJ hJ1 _ hk _ ha i => VardimReal.eLpNorm_outVec_le S P hb hB hJ hJ1 hk ha i

theorem clipping_defect_from_predecessor_moments_identity_holds :
    clipping_defect_from_predecessor_moments_identity :=
  fun _ _ _ _ _ P _ _ _ hB hJ hJ1 _ hk _ hMo β _ hK =>
    VardimReal.prefix_clipping_error_from_predecessor_moments _ P hB hJ hJ1 hk hMo β hK

theorem adaptive_clipping_closes_moments_identity_holds : adaptive_clipping_closes_moments_identity :=
  fun hq ha hP _ _ hC₁ hC₂ _ _ hy hz hmom herr =>
    VardimReal.adaptive_clipping_closes_moments hq ha hP hC₁ hC₂ hy hz hmom herr

theorem event_poincare_moments_identity_holds : event_poincare_moments_identity :=
  fun S _ _ _ _ _ hB hJ hJ1 _ hD hf r hr => VardimReal.eLpNorm_event_centered_le S hB hJ hJ1 hD hf r hr

theorem lipschitz_program_estimates_identity_holds : lipschitz_program_estimates_identity :=
  fun S _ _ _ _ _ _ _ P hb hB hK0 _ hk =>
    ⟨fun hW hW' => VardimReal.outVec_sub_norm_le S P hb hB hK0 hW hW' hk,
      fun W => VardimReal.outVec_norm_le_opNormMax S P hb hB W hk⟩

end TensorEngine

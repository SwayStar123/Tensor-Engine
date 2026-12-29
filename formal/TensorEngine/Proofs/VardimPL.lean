/- Width-uniform all-order moments of pseudo-Lipschitz programs on the shipped evaluator, moment feedback
   included (`uniform_moments_feedback`), the real-ratio master theorem for moment-free ones
   (`netsor_master_vardim_real_pl`), the executed–frozen gap of feedback programs (`executed_frozen_gap_tendsto`), and
   random initial scalars with initial vectors. -/
import TensorEngine.Generated.VardimPL

namespace TensorEngine

universe u

theorem uniform_moments_feedback_identity_holds : uniform_moments_feedback_identity :=
  fun S _ _ _ _ P => ⟨VardimReal.uniform_moments_feedback S P, VardimReal.uniform_scalar_moments_feedback S P,
    VardimReal.uniform_coord_moments_feedback S P⟩

theorem feedback_witness_moments_identity_holds : feedback_witness_moments_identity := fun R =>
  ⟨VardimReal.rmsSpec_feedback, VardimReal.rmsSpec_reads_moment, VardimReal.rmsSpec_uniform_moments R⟩

theorem uniform_moments_pl_identity_holds : uniform_moments_pl_identity :=
  fun S _ _ _ _ P => VardimReal.uniform_moments_pl S P

theorem pl_witness_moments_identity_holds : pl_witness_moments_identity := fun R => by
  obtain ⟨-, -, h3, t3, h4, t4⟩ := VardimReal.swigluSpec_classes
  exact ⟨VardimReal.swigluSpec_pl, fun L h => VardimReal.swigluSpec_not_lipschitz L h.toLipschitz, h3, t3, h4, t4,
    VardimReal.reluGramSpec_pl, by simpa using VardimReal.Balanced.const (C := Bool) le_rfl,
    VardimReal.swiglu_uniform_moments R, VardimReal.reluGram_uniform_moments R⟩

theorem lipschitz_program_moments_identity_holds : lipschitz_program_moments_identity :=
  fun S _ _ _ _ _ _ _ _ P hb hB hJ hJ1 _ hk _ ha i => VardimReal.eLpNorm_outVec_le S P hb hB hJ hJ1 hk ha i

theorem clipping_defect_from_predecessor_moments_identity_holds :
    clipping_defect_from_predecessor_moments_identity :=
  fun _ _ _ _ _ P _ _ _ hB hJ hJ1 _ hk _ _ hMo hMs β _ hK =>
    VardimReal.prefix_clipping_error_from_predecessor_moments _ P hB hJ hJ1 hk hMo hMs β hK

theorem adaptive_clipping_closes_moments_identity_holds : adaptive_clipping_closes_moments_identity :=
  fun hq ha hP _ _ hC₁ hC₂ _ _ hy hz hmom herr =>
    VardimReal.adaptive_clipping_closes_moments hq ha hP hC₁ hC₂ hy hz hmom herr

theorem event_poincare_moments_identity_holds : event_poincare_moments_identity :=
  fun S _ _ _ _ _ hB hJ hJ1 _ hD hf r hr => VardimReal.eLpNorm_event_centered_le S hB hJ hJ1 hD hf r hr

theorem lipschitz_program_estimates_identity_holds : lipschitz_program_estimates_identity :=
  fun S _ _ _ _ _ _ _ _ P hb hB hK0 _ hk =>
    ⟨fun hW hW' => VardimReal.outVec_sub_norm_le S P hb hB hK0 hW hW' hk,
      fun W => VardimReal.outVec_norm_le_opNormMax S P hb hB W hk⟩

theorem netsor_master_vardim_real_pl_identity_holds : netsor_master_vardim_real_pl_identity :=
  fun S _ _ _ _ _ P c ψ hψ ρ hρ n hn => VardimReal.netsor_master_vardim_real_pl S P c ψ hψ ρ hρ n hn

theorem vardim_pl_law_stability_identity_holds : vardim_pl_law_stability_identity :=
  fun S _ _ _ _ _ φs P Ps hφ ψs ψ hψs hψ _ _ hρs hρ hlim c =>
    VardimReal.Spec.realLimit_pl_stability S φs P Ps hφ ψs ψ hψs hψ hρs hρ hlim c

theorem truncation_l1_identity_holds : truncation_l1_identity :=
  fun S _ _ _ _ _ _ P _ hψ => VardimReal.truncation_l1 S P hψ

theorem pl_master_witnesses_identity_holds : pl_master_witnesses_identity :=
  ⟨VardimReal.gegluSpec_pl, fun L h => VardimReal.gegluSpec_not_lipschitz L h.toLipschitz,
    fun c j l n hn => VardimReal.swiglu_real_pl_instance c j l n hn,
    fun c j l n hn => VardimReal.geglu_real_pl_instance c j l n hn, VardimReal.swiglu_real_pl_limit,
    VardimReal.geglu_real_pl_limit⟩

theorem executed_frozen_gap_identity_holds : executed_frozen_gap_identity :=
  fun _ _ _ _ P ρ hρ _ hn => VardimReal.executed_frozen_gap_tendsto P ρ hρ hn

theorem vardim_initial_scalars_balanced_rate_identity_holds : vardim_initial_scalars_balanced_rate_identity :=
  fun E _ _ P c₀ c _ hf _ _ hε s => E.random_scalars_balanced_rate P c₀ c hf hε s

theorem vardim_initial_scalars_as_of_summable_identity_holds :
    vardim_initial_scalars_as_of_summable_identity.{u} := fun E _ _ P n _ hbox _ hs c₀ _ _ Pr W hW hlaw θ hθ =>
  E.random_scalars_as_of_summable P n hbox hs c₀ Pr W hW hlaw θ hθ

theorem vardim_initial_scalars_in_probability_identity_holds :
    vardim_initial_scalars_in_probability_identity.{u} :=
  fun E _ _ P n _ hbox hmin c₀ _ _ Pr W hW hlaw θ hθ c _ hf _ hε =>
    E.random_scalars_in_probability P n hbox hmin c₀ Pr W hW hlaw θ hθ c hf hε

theorem vardim_initial_scalars_as_identity_holds : vardim_initial_scalars_as_identity.{u} := by
  intro C _ _ S _ _ _ E _ _ P _ hρ n _ hn _ hs c₀ _ _ Pr W hW hlaw θ hθ
  -- A spec names a moment class, so the class type is nonempty.
  haveI : Nonempty C := ⟨S.momentClass 0⟩
  exact E.random_scalars_as P hρ n hn hs c₀ Pr W hW hlaw θ hθ

end TensorEngine

/- TP4b abcd, neural-tangent and clipping claim proofs. -/
import TensorEngine.Generated.TP4bDich
import TensorEngine.Proofs.TP4bLimits.Dichotomy.Positivity

namespace TensorEngine

open TP4bLimits

theorem tp4b_equivalent_iff_scales_identity_holds : tp4b_equivalent_iff_scales_identity :=
  @AbcdParam.equivalent_iff_scales

theorem tp4b_history_shift_identity_holds : tp4b_history_shift_identity :=
  @history_shift

theorem tp4b_sgd_history_identity_holds : tp4b_sgd_history_identity :=
  @sgd_history

theorem tp4b_adaptive_epsilon_rescale_identity_holds : tp4b_adaptive_epsilon_rescale_identity :=
  adaptive_epsilon_rescale

theorem tp4b_exponent_dichotomy_identity_holds : tp4b_exponent_dichotomy_identity :=
  @AbcdParam.exponent_dichotomy

theorem tp4b_init_scales_identity_holds : tp4b_init_scales_identity :=
  @Experiment.init_scales

theorem tp4b_init_gradient_scales_identity_holds : tp4b_init_gradient_scales_identity :=
  @Experiment.init_gradient_scales

theorem tp4b_stable_faithful_identity_holds : tp4b_stable_faithful_identity :=
  @Experiment.stable_faithful

theorem tp4b_fixes_before_active_identity_holds : tp4b_fixes_before_active_identity :=
  @Experiment.fixes_before_active

theorem tp4b_endpoint_readout_radius_identity_holds : tp4b_endpoint_readout_radius_identity :=
  AbcdParam.endpoint_readout_radius

theorem tp4b_uniform_unique_identity_holds : tp4b_uniform_unique_identity :=
  @AbcdParam.uniform_unique

theorem tp4b_mup_unique_identity_holds : tp4b_mup_unique_identity :=
  @AbcdParam.mup_unique

theorem tp4b_ntp_unique_identity_holds : tp4b_ntp_unique_identity :=
  @AbcdParam.ntp_unique

theorem tp4b_zero_signal_gradient_identity_holds : tp4b_zero_signal_gradient_identity :=
  @zero_signal_gradient

theorem tp4b_ntp_initial_logits_unbounded_identity_holds : tp4b_ntp_initial_logits_unbounded_identity :=
  ntp_initial_logits_unbounded

theorem tp4b_disjoint_positive_phases_identity_holds : tp4b_disjoint_positive_phases_identity :=
  disjoint_positive_phases

theorem tp4b_integral_mul_pos_of_overlap_identity_holds : tp4b_integral_mul_pos_of_overlap_identity :=
  @integral_mul_pos_of_overlap

theorem tp4b_resonant_slopes_can_agree_identity_holds : tp4b_resonant_slopes_can_agree_identity :=
  resonant_slopes_can_agree

theorem tp4b_jacobian_ket_identity_holds : tp4b_jacobian_ket_identity :=
  @NT.jacobian_ket

theorem tp4b_baseline_gp_identity_holds : tp4b_baseline_gp_identity :=
  @NT.baseline_gp

theorem tp4b_nt_memoryful_identity_holds : tp4b_nt_memoryful_identity :=
  @NT.nt_memoryful

theorem tp4b_nt_memoryless_identity_holds : tp4b_nt_memoryless_identity :=
  @NT.nt_memoryless

theorem tp4b_nt_transport_identity_holds : tp4b_nt_transport_identity :=
  @NT.nt_transport

theorem tp4b_effective_step_identity_holds : tp4b_effective_step_identity :=
  @Clip.effective_step

theorem tp4b_clipped_mu_limit_identity_holds : tp4b_clipped_mu_limit_identity :=
  @Clip.clipped_mu_limit

theorem tp4b_clipped_nt_limit_identity_holds : tp4b_clipped_nt_limit_identity :=
  @Clip.clipped_nt_limit

theorem tp4b_clipped_nt_transport_identity_holds : tp4b_clipped_nt_transport_identity :=
  @Clip.clipped_nt_transport

theorem tp4b_engine_clip_limit_identity_holds : tp4b_engine_clip_limit_identity :=
  @Clip.engine_clip_limit

theorem tp4b_coupled_decay_scale_identity_holds : tp4b_coupled_decay_scale_identity :=
  Clip.coupled_decay_scale

theorem tp4b_default_decay_exponent_identity_holds : tp4b_default_decay_exponent_identity :=
  Clip.default_decay_exponent

theorem tp4b_silent_decay_step_identity_holds : tp4b_silent_decay_step_identity :=
  @Clip.silent_decay_step

theorem tp4b_silent_decay_increment_identity_holds : tp4b_silent_decay_increment_identity :=
  Clip.silent_decay_increment

end TensorEngine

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

theorem tp4b_init_scales_identity_holds : tp4b_init_scales_identity :=
  @Experiment.init_scales

theorem tp4b_init_gradient_scales_identity_holds : tp4b_init_gradient_scales_identity :=
  @Experiment.init_gradient_scales

theorem tp4b_stable_faithful_identity_holds : tp4b_stable_faithful_identity :=
  @Experiment.stable_faithful

theorem tp4b_fixes_before_active_identity_holds : tp4b_fixes_before_active_identity :=
  @Experiment.fixes_before_active

theorem tp4b_learns_after_active_identity_holds : tp4b_learns_after_active_identity :=
  @Experiment.learns_after_active

theorem tp4b_positive_operator_identity_holds : tp4b_positive_operator_identity :=
  @Experiment.positive_operator

theorem tp4b_nontrivial_iff_identity_holds : tp4b_nontrivial_iff_identity :=
  @Experiment.nontrivial_iff

theorem tp4b_feature_output_limit_identity_holds : tp4b_feature_output_limit_identity :=
  @Experiment.feature_output_limit

theorem tp4b_learns_iff_prefix_zero_identity_holds : tp4b_learns_iff_prefix_zero_identity :=
  @Experiment.learns_iff_prefix_zero

theorem tp4b_feature_iff_zero_identity_holds : tp4b_feature_iff_zero_identity :=
  @Experiment.feature_iff_zero

theorem tp4b_nonresonant_dichotomy_identity_holds : tp4b_nonresonant_dichotomy_identity :=
  @Experiment.nonresonant_dichotomy

theorem tp4b_inactive_layer_power_identity_holds : tp4b_inactive_layer_power_identity :=
  ⟨squared_relu_like.1, squared_relu_like.2, @Experiment.inactive_layer_power⟩

theorem tp4b_mup_feature_learning_identity_holds : tp4b_mup_feature_learning_identity :=
  @Experiment.mup_feature_learning

theorem tp4b_ntp_operator_identity_holds : tp4b_ntp_operator_identity :=
  @Experiment.ntp_operator

theorem tp4b_endpoint_readout_radius_identity_holds : tp4b_endpoint_readout_radius_identity :=
  AbcdParam.endpoint_readout_radius

theorem tp4b_uniform_unique_identity_holds : tp4b_uniform_unique_identity :=
  @AbcdParam.uniform_unique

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

theorem tp4b_nt_transport_identity_holds : tp4b_nt_transport_identity :=
  @NT.nt_transport

theorem tp4b_mu_bar_energy_identity_holds : tp4b_mu_bar_energy_identity :=
  @Clip.mu_bar_energy

theorem tp4b_clipped_mu_limit_identity_holds : tp4b_clipped_mu_limit_identity :=
  @Clip.clipped_mu_limit

theorem tp4b_clipped_nt_limit_identity_holds : tp4b_clipped_nt_limit_identity :=
  @Clip.clipped_nt_limit

theorem tp4b_clipped_nt_transport_identity_holds : tp4b_clipped_nt_transport_identity :=
  @Clip.clipped_nt_transport

theorem tp4b_clip_multiplier_limit_identity_holds : tp4b_clip_multiplier_limit_identity :=
  @Clip.clip_multiplier_limit

theorem tp4b_silent_decay_increment_identity_holds : tp4b_silent_decay_increment_identity :=
  Clip.silent_decay_increment

end TensorEngine

/- TP4 classification claims, their analytic layer and the MLP+SGD certificate bridge. -/
import TensorEngine.Generated.TP4Class

namespace TensorEngine

theorem tp4_mup_characterization_identity_holds : tp4_mup_characterization_identity :=
  @TP4Class.muP_characterization

theorem tp4_mup_literal_counterexample_identity_holds : tp4_mup_literal_counterexample_identity :=
  @TP4Class.muP_literal_counterexample

theorem tp4_ntp_characterization_identity_holds : tp4_ntp_characterization_identity :=
  @TP4Class.ntp_characterization

theorem tp4_uniform_characterization_identity_holds : tp4_uniform_characterization_identity :=
  @TP4Class.uniform_characterization

theorem tp4_standard_positive_rate_identity_holds : tp4_standard_positive_rate_identity :=
  @TP4Class.standard_positive_rate

theorem tp4_standard_one_layer_table_identity_holds : tp4_standard_one_layer_table_identity :=
  TP4Class.standard_one_layer_table

theorem tp4_single_layer_shift_counterexample_identity_holds : tp4_single_layer_shift_counterexample_identity :=
  TP4Class.single_layer_shift_counterexample

theorem tp4_quotient_chart_identity_holds : tp4_quotient_chart_identity :=
  @TP4Class.quotient_chart

theorem tp4_update_facet_span_identity_holds : tp4_update_facet_span_identity :=
  @TP4Class.update_facet_span

theorem tp4_init_facet_span_identity_holds : tp4_init_facet_span_identity :=
  @TP4Class.init_facet_span

theorem tp4_nontrivial_facets_identity_holds : tp4_nontrivial_facets_identity :=
  @TP4Class.nontrivial_facets

theorem tp4_two_layer_init_boundary_counterexample_identity_holds : tp4_two_layer_init_boundary_counterexample_identity :=
  TP4Class.two_layer_init_boundary_counterexample

theorem tp4_uniform_slice_identity_holds : tp4_uniform_slice_identity :=
  @TP4Class.uniform_slice

theorem tp4_uniform_exposed_edge_identity_holds : tp4_uniform_exposed_edge_identity :=
  @TP4Class.uniform_exposed_edge

theorem tp4_mup_ntp_vertices_identity_holds : tp4_mup_ntp_vertices_identity :=
  @TP4Class.muP_ntp_vertices

theorem tp4_certified_mup_identity_holds : tp4_certified_mup_identity :=
  TP4Class.MlpSgd.certified_muP

theorem tp4_certified_optimum_identity_holds : tp4_certified_optimum_identity :=
  let h := TP4Class.MlpSgd.certified_optimum
  ⟨h.1, h.2.1, h.2.2.1⟩

theorem tp4_certified_gauges_vs_tp4_identity_holds : tp4_certified_gauges_vs_tp4_identity :=
  TP4Class.MlpSgd.certified_gauges_vs_tp4

theorem tp4_feasible_without_max_init_identity_holds : tp4_feasible_without_max_init_identity :=
  TP4Class.MlpSgd.feasible_without_max_init

theorem tp4_stability_iff_identity_holds : tp4_stability_iff_identity :=
  fun p d => TP4Class.Analytic.stability_iff p d

theorem tp4_stable_of_conditions_identity_holds : tp4_stable_of_conditions_identity :=
  fun N hφ hne hp hs => TP4Class.Analytic.stable_of_conditions N hφ hne hp hs

theorem tp4_uniform_stability_iff_identity_holds : tp4_uniform_stability_iff_identity :=
  fun k d _ _ ht => TP4Class.Analytic.uniform_stability_iff k d ht

theorem tp4_ntp_boundary_kernel_identity_holds : tp4_ntp_boundary_kernel_identity :=
  fun k d => TP4Class.Analytic.ntp_boundary_kernel k d

theorem tp4_nontriviality_iff_identity_holds : tp4_nontriviality_iff_identity :=
  fun p d => TP4Class.Analytic.nontriviality_iff p d

theorem tp4_feature_learning_iff_identity_holds : tp4_feature_learning_iff_identity :=
  fun p d => TP4Class.Analytic.feature_learning_iff p d

theorem tp4_kernel_regime_iff_identity_holds : tp4_kernel_regime_iff_identity :=
  fun p d => TP4Class.Analytic.kernel_regime_iff p d

theorem tp4_dynamical_dichotomy_identity_holds : tp4_dynamical_dichotomy_identity :=
  fun p d => TP4Class.Analytic.dynamical_dichotomy p d

theorem tp4_classification_identity_holds : tp4_classification_identity :=
  fun p d => TP4Class.Analytic.classification p d

theorem tp4_maximal_hidden_iff_identity_holds : tp4_maximal_hidden_iff_identity :=
  fun p d _ l => TP4Class.Analytic.maximal_hidden_iff p d l

theorem tp4_maximal_readout_iff_identity_holds : tp4_maximal_readout_iff_identity :=
  fun p d => TP4Class.Analytic.maximal_readout_iff p d

theorem tp4_maximal_mup_orbit_identity_holds : tp4_maximal_mup_orbit_identity :=
  fun p d => TP4Class.Analytic.maximal_iff_muP_orbit p d

theorem tp4_standard_parametrization_identity_holds : tp4_standard_parametrization_identity :=
  fun k d _ c => TP4Class.Analytic.standard_parametrization k d c

theorem tp4_engine_step_identity_holds : tp4_engine_step_identity :=
  fun p φ hφ u t w hn g => TP4Class.Analytic.engine_step p φ hφ u t w hn g

theorem tp4_certified_matrix_trajectory_identity_holds : tp4_certified_matrix_trajectory_identity :=
  fun c φ u z t => TP4Class.Analytic.certified_matrix_trajectory c φ u z t

theorem tp4_trajectory_mup_identity_holds : tp4_trajectory_mup_identity :=
  fun φ u ξ loss hs hl hn z t => TP4Class.Analytic.trajectory_mup φ u ξ loss hs hl hn z t

end TensorEngine

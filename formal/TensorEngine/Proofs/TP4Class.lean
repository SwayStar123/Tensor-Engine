/- TP4 classification claims and their MLP+SGD certificate bridge. -/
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

theorem tp4_exponent_dichotomy_identity_holds : tp4_exponent_dichotomy_identity :=
  @TP4Class.exponent_dichotomy

theorem tp4_init_cost_of_r_zero_identity_holds : tp4_init_cost_of_r_zero_identity :=
  @TP4Class.initCost_of_r_zero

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

theorem tp4_certified_fully_maximal_identity_holds : tp4_certified_fully_maximal_identity :=
  TP4Class.MlpSgd.certified_fullyMaximal

theorem tp4_certified_optimum_identity_holds : tp4_certified_optimum_identity :=
  TP4Class.MlpSgd.certified_optimum

theorem tp4_certified_gauges_vs_tp4_identity_holds : tp4_certified_gauges_vs_tp4_identity :=
  TP4Class.MlpSgd.certified_gauges_vs_tp4

theorem tp4_feasible_without_max_init_identity_holds : tp4_feasible_without_max_init_identity :=
  TP4Class.MlpSgd.feasible_without_max_init

end TensorEngine

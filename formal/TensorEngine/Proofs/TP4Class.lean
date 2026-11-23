/- TP4 classification claims, their analytic layer and the MLP+SGD certificate bridge. -/
import TensorEngine.Generated.TP4Class
import TensorEngine.Proofs.TP4Class.Analytic.Dichotomy
import TensorEngine.Proofs.TP4Class.Analytic.MaximalClassification
import TensorEngine.Proofs.TP4Class.Analytic.StarredBounds
import TensorEngine.Proofs.TP4Class.Analytic.StarredProgram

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

theorem tp4_stable_of_conditions_identity_holds : tp4_stable_of_conditions_identity :=
  @TP4Class.Analytic.stable_of_pseudostable

theorem tp4_same_width_stability_counterexample_identity_holds : tp4_same_width_stability_counterexample_identity :=
  TP4Class.Analytic.same_width_stability_counterexample

theorem tp4_uniform_stable_identity_holds : tp4_uniform_stable_identity :=
  @TP4Class.Analytic.uniform_stable

theorem tp4_ntp_kernel_identity_holds : tp4_ntp_kernel_identity :=
  fun k d _ => (TP4Class.Analytic.ntp_stable k d).and (TP4Class.Analytic.ntp_kernel k d)

theorem tp4_positive_r_kernel_identity_holds : tp4_positive_r_kernel_identity :=
  fun N hφ hp hr =>
    let h := TP4Class.Analytic.positive_r_kernel N hφ hp hr
    ⟨h.1, h.2, TP4Class.Analytic.positive_r_residual N hφ hp hr⟩

theorem tp4_trivial_of_strict_facets_identity_holds : tp4_trivial_of_strict_facets_identity :=
  fun N hφ hp hf => ⟨TP4Class.Analytic.trivial_in_probability_of_strict_facets N hφ hp hf,
    fun hs => TP4Class.Analytic.trivial_of_strict_facets N hφ hp hs hf⟩

theorem tp4_fixes_of_prefix_pos_identity_holds : tp4_fixes_of_prefix_pos_identity :=
  @TP4Class.Analytic.fixes_of_prefix_pos

theorem tp4_action_upper_identity_holds : tp4_action_upper_identity :=
  @TP4Class.Analytic.action_upper

theorem tp4_deterministic_of_zero_r_identity_holds : tp4_deterministic_of_zero_r_identity :=
  @TP4Class.Analytic.deterministic_of_zero_r

theorem tp4_nontrivial_of_readout_tight_identity_holds : tp4_nontrivial_of_readout_tight_identity :=
  fun p d _ hp ht => TP4Class.Analytic.nontrivial_of_readout_tight p d hp ht

theorem tp4_maximal_of_rate_zero_identity_holds : tp4_maximal_of_rate_zero_identity :=
  fun p d _ hp a ha => TP4Class.Analytic.maximal_of_rate_zero p d hp a ha

open Filter TP4Class.Analytic in
theorem tp4_nontriviality_iff_identity_holds : tp4_nontriviality_iff_identity := by
  intro k p d _ hp
  have hprob : ∀ᶠ φ in paperActivations,
      ¬ TrivialInProbability (model p d φ) ↔ p.ReadoutTight := by
    by_cases ht : p.ReadoutTight
    · filter_upwards [not_trivialInProbability_of_readout_tight p d hp ht] with φ hn
      exact ⟨fun _ => ht, fun _ => hn⟩
    · filter_upwards [smooth_paper] with φ hφ
      have h : TrivialInProbability (model p d φ) :=
        trivial_in_probability_of_strict_facets (model p d φ) hφ hp ht
      exact ⟨fun hn => (hn h).elim, fun hf => (ht hf).elim⟩
  filter_upwards [hprob, nontriviality_iff p d, uniform_stability_iff p d] with φ h hi hu
  exact ⟨h, fun hs => hi (hu.mpr ⟨hp, hs⟩)⟩

theorem tp4_moves_of_zero_prefix_identity_holds : tp4_moves_of_zero_prefix_identity :=
  @TP4Class.Analytic.moves_of_zero_prefix

theorem tp4_feature_learning_iff_identity_holds : tp4_feature_learning_iff_identity :=
  @TP4Class.Analytic.feature_learning_iff_of_pseudostable

theorem tp4_kernel_regime_iff_identity_holds : tp4_kernel_regime_iff_identity :=
  @TP4Class.Analytic.kernel_regime_iff

theorem tp4_dynamical_dichotomy_identity_holds : tp4_dynamical_dichotomy_identity :=
  @TP4Class.Analytic.dynamical_dichotomy

theorem tp4_classification_identity_holds : tp4_classification_identity :=
  @TP4Class.Analytic.classification_of_pseudostable

theorem tp4_maximal_hidden_iff_identity_holds : tp4_maximal_hidden_iff_identity :=
  @TP4Class.Analytic.maximal_hidden_iff

theorem tp4_maximal_readout_iff_identity_holds : tp4_maximal_readout_iff_identity :=
  @TP4Class.Analytic.maximal_readout_iff

theorem tp4_maximal_mup_orbit_identity_holds : tp4_maximal_mup_orbit_identity :=
  @TP4Class.Analytic.maximal_iff_muP_orbit

open Filter TP4Class.Analytic in
theorem tp4_deterministic_positive_r_example_identity_holds : tp4_deterministic_positive_r_example_identity := by
  unfold tp4_deterministic_positive_r_example_identity
  intro p N
  have h := deterministic_positive_r_example
  have hstable : Stable N := h.2.2.2.1
  have htanh : pure Real.tanh ≤ paperActivations := le_sup_left
  have hφ : Smooth N.act := eventually_pure.1 (smooth_paper.filter_mono htanh)
  have hne : ∃ x, N.act x ≠ 0 := (eventually_pure.1 (activation_witnesses.filter_mono htanh)).1
  have hs : 1 / 2 < p.initCost (Fin.last 1) := by
    simp only [p, TP4Class.AbcParam.initCost, Fin.lastCases_last]
    norm_num
  exact ⟨shallow_tanh_starred_feature_learning p ((initial_iff N hφ hne).mp hstable.1) hs, h⟩

theorem tp4_standard_parametrization_identity_holds : tp4_standard_parametrization_identity := by
  intro k d _ c
  by_cases hc : 1 ≤ c
  · filter_upwards [TP4Class.Analytic.standard_parametrization k d c,
      TP4Class.Analytic.standard_stable k d c hc] with φ h hs
    exact ⟨h.1, h.2.1, fun h' => ⟨hs, h.2.2 h'⟩⟩
  · filter_upwards [TP4Class.Analytic.standard_parametrization k d c] with φ h
    exact ⟨h.1, h.2.1, fun h' => (hc h').elim⟩

theorem tp4_engine_step_identity_holds : tp4_engine_step_identity :=
  fun p φ hφ u t w hn g => TP4Class.Analytic.engine_step p φ hφ u t w hn g

theorem tp4_certified_matrix_trajectory_identity_holds : tp4_certified_matrix_trajectory_identity :=
  fun φ hφ u z hn t => TP4Class.Analytic.certified_matrix_trajectory φ hφ u z hn t

theorem tp4_trajectory_mup_identity_holds : tp4_trajectory_mup_identity :=
  fun φ u ξ loss hs hl hn z t => TP4Class.Analytic.trajectory_mup φ u ξ loss hs hl hn z t

end TensorEngine

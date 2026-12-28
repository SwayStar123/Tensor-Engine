# WN7b report (N7 verdicts)

## tests/test_coefficient_certificates.py

| test | verdict | applied / rejected / gone | surviving check | reason |
|---|---|---|---|---|
| test_certificates_verify_exactly | SHRINK | gone | - | no such test in the current file |
| test_every_tiny_certified_lower_end_is_reported | RELAX? | applied | same test (tiny <= REPORTED_TINY); golden | a new tiny coefficient still fails; only the pin that a reported one stays tiny goes |
| test_enclosures_..._meaningful_constants | RELAX? | rejected | - | would loosen a quality bound nothing else holds |
| test_product_normal_form_preserves_values_at_random_box_points | SHRINK | rejected | - | cheap; exact examples lose random-point power |
| test_lean_files_carry_negative_controls | RELAX? | rejected | - | 0 s, nothing gained |
| test_reasons_for_what_is_not_certified | RELAX? | rejected | - | 0 s, nothing gained |
| test_a_shared_position_mean_..._rho | SHRINK | rejected | - | per-seed simulation checks the executed model; enumeration is not equivalent |
| test_report_lists_every_target | DELETE | rejected | - | only test running format_report, used by tools/coefficient_certificates.py |
| test_gelu_layer_reads_through_a_lower_bound_variance | SHRINK | gone | - | the current test has no draws to shrink |
| test_fixed_norm_bound_lies_below_the_exact_expectation | SHRINK | applied | same test, 8 of 48 cases incl. a vacuous bound; test_fixed_norm_reading_is_the_certified_expression | formula pinned at 1e-14 on every kept case |
| test_norm_backward_reading_matches_autograd | DELETE | applied | tests/test_lean_differential_norm.py; test_norm_backward_needs_both_bounds_of_the_input | sampled autograd moments, never read the certificate reading; Lean rms_norm_backward |
| test_stream_upper_bound_keeps_the_depth_supremum | SHRINK | applied | same test's thetas assert; test_transformer_coefficients_lower_bound_the_executed_model | removed model run compared nothing to the bound |
| test_add_and_sqrt_rewrites_preserve_values_on_random_positive_trees | SHRINK | rejected | - | cheap; random trees reach more rewrite paths than examples |
| test_w_o_adam_certificate_holds_where_..._negative | RELAX? | rejected | - | 0 s; the pins are the only check of this enclosure's tightness |
| test_scores_reach_a_nonzero_theta_one_scale | SHRINK | applied | same test, head_dim 1 and 4 | singleton and non-singleton heads kept |

## tests/test_gradient_peak.py

| test | verdict | applied / rejected / gone | surviving check | reason |
|---|---|---|---|---|
| test_executed_sgd_steps_never_over_step_..._onset | SHRINK | gone | - | current test has nothing of the verdict left |
| test_a_loss_over_a_scaled_dim_states_its_unit_gradient_per_entry | SHRINK | applied | same test, SGD | UNIT_LOSS_GRADIENT is added independently of the optimizer |
| test_the_first_sgd_step_is_flat_in_width_under_the_peak_rule | SHRINK | gone | - | already done: both slopes read off the same cached traces |
| test_adam_and_muon_first_steps_are_the_same_with_or_without_the_peak_rule | DELETE | applied | test_normalised_steps_do_not_read_the_peak[ADAM,MUON] | tautological |
| test_an_init_sized_step_above_its_training_gradient_... | SHRINK | applied | same test (first step measured) | later-step slope measurement removed |
| test_a_peak_decision_on_a_premised_reading_keeps_its_statement | SHRINK | applied | same test per scale + test_the_offset_layer_norm_breaks_the_premised_reading | measurement run once; measured rows identical across gradient scales (checked) |
| test_a_gradient_through_an_activation_rests_on_its_input_law | SHRINK | applied | same + test_a_gradient_through_an_activation_measures_its_input_law | same |
| test_a_gradient_reading_a_nonlinear_output_keeps_its_statement | SHRINK | applied | same + test_a_gain_reading_a_dead_relu_loses_its_step | same |
| test_the_premised_peak_controls_step_at_their_derived_update | SHRINK | applied | test_the_first_sgd_step_is_flat_in_width_under_the_peak_rule | no-offset graph is identical to normalised_projection |

## tests/test_lint_precision.py

| test | verdict | applied / rejected / gone | surviving check | reason |
|---|---|---|---|---|
| test_range_open_axes_keep_width | SHRINK | applied | same test, assertions unchanged (analyses: 2 blocks, first two rows) | derivations shared / passed as derivation= |
| test_loss_scale_per_regime | SHRINK | applied | same test, assertions unchanged (analyses: 2 blocks, first two rows) | derivations shared / passed as derivation= |
| test_rounding_open_axes_keep_width | SHRINK | applied | same test, assertions unchanged (analyses: 2 blocks, first two rows) | derivations shared / passed as derivation= |
| test_accumulation_of_growing_sums | SHRINK | applied | same test, assertions unchanged (analyses: 2 blocks, first two rows) | derivations shared / passed as derivation= |
| test_fp32_fixes_do_not_suggest_fp32 | SHRINK | applied | same test, assertions unchanged (analyses: 2 blocks, first two rows) | derivations shared / passed as derivation= |
| test_fp8_precision | SHRINK | applied | same test, assertions unchanged (analyses: 2 blocks, first two rows) | derivations shared / passed as derivation= |
| test_lint_refuses_temporal_second_moment_windows | SHRINK | applied | same test, assertions unchanged (analyses: 2 blocks, first two rows) | derivations shared / passed as derivation= |
| test_batch_statistics_sums | SHRINK | applied | same test, assertions unchanged (analyses: 2 blocks, first two rows) | derivations shared / passed as derivation= |
| test_analyses_that_cannot_run_are_unchecked | SHRINK | applied | same test, assertions unchanged (analyses: 2 blocks, first two rows) | derivations shared / passed as derivation= |
| test_piecewise_moe_scales_read_each_axis | SHRINK | gone | - | already shares a cached derivation |
| test_piecewise_rounding_reads_each_axis | SHRINK | gone | - | already shares a cached derivation |

## tests/test_first_step_mhc.py

| test | verdict | applied / rejected / gone | surviving check | reason |
|---|---|---|---|---|
| test_an_unbounded_mixing_of_streams_is_refused | DELETE | rejected | - | only check of the unbounded-mixing refusal; no plant or other test names it |
| test_a_profiled_gradient_reaching_a_read_of_copies_is_refused | DELETE | applied | plant tensor_engine.step_constants:_profiled (refusals_6); tests/test_first_step_concat_slice.py::test_a_profiled_gradient_needs_its_primitives_declared_map | same refusal |

## tests/test_damping.py

| test | verdict | applied / rejected / gone | surviving check | reason |
|---|---|---|---|---|
| test_below_damping_homogeneity_composes | SHRINK | applied | same test; test_an_eps_sized_at_the_retained_gradient[muon] | degree asserted for all 11; report skipped for MUON, Balanced, UnitRMS(actual) |
| test_alternating_gradient_exhibits_the_excluded_momentum_cancellation | DELETE | applied | test_damping_reports_its_assumptions_on_the_derivation (MOMENTUM_NONCANCELLATION) | local arithmetic only |
| test_bias_corrected_second_moment_bounds_and_exact_recurrence | DELETE | applied | none needed | test-local arithmetic, runs no engine code |
| test_damping_reads_the_init_provenance_once_... | SHRINK | rejected | - | a smaller graph is not shown to demand the provenance read (risk of a vacuous test) |
| test_an_evaluation_outside_a_derivation_reads_the_init_provenance_once | SHRINK | rejected | - | a smaller graph is not shown to demand the provenance read (risk of a vacuous test) |
| test_a_reader_of_a_derivation_evaluates_at_its_zero_set | SHRINK | rejected | - | a smaller graph is not shown to demand the provenance read (risk of a vacuous test) |
| test_a_step_read_at_bounded_built_shares_keeps_its_reason_and_status | SHRINK | applied | same test; @copied two-head derivation | one derivation, deepcopy per case |
| test_orders_read_at_a_bounded_share_state_it_as_bounded_not_unsettled | SHRINK | applied | same test; @copied two-head derivation | one derivation, deepcopy per case |

## tests/test_nondegeneracy.py

| test | verdict | applied / rejected / gone | surviving check | reason |
|---|---|---|---|---|
| test_mup_zero_readout_features_move_from_step_2 | SHRINK | rejected | - | negligible saving; distinct graph structures / fixture builds all four anyway |
| test_random_init_everything_moves_at_step_1 | SHRINK | rejected | - | negligible saving; distinct graph structures / fixture builds all four anyway |
| test_witnesses_are_valid_dual_certificates | SHRINK | rejected | - | negligible saving; distinct graph structures / fixture builds all four anyway |
| test_unknown_zero_parameter | DELETE | applied | plant tensor_engine.onset:zero_params (refusals_3) | onset() calls zero_params |
| test_preferred_duals_are_no_harder_than_highs | DELETE | applied | test_witnesses_are_valid_dual_certificates | search heuristic |
| test_preferred_supports_are_short | DELETE | applied | test_witnesses_are_valid_dual_certificates, test_every_witness_row_is_in_the_positivity_table, test_adams_grown_rows_rest_on_their_stated_premise | pins LP variable spelling; FAILED at baseline (rows 64/66/64 vs pinned 62/66/62) |
| test_mup_readout_witnesses | RELAX? | rejected | - | 0 s; only row-class / format_report checks |
| test_report_joins_exponents_onset_and_witnesses | RELAX? | rejected | - | 0 s; only row-class / format_report checks |

## tests/test_keymask_diagonal.py

| test | verdict | applied / rejected / gone | surviving check | reason |
|---|---|---|---|---|
| test_own_position_is_what_the_mask_executes | SHRINK | applied | same test, T in (1, 5) | T=12 repeats the rule over sizes |

## tests/test_release_stage1.py

| test | verdict | applied / rejected / gone | surviving check | reason |
|---|---|---|---|---|
| test_coord_at_its_looks_..._is_the_gate | DELETE | applied | none needed | audit of experiments/ code |
| test_coord_refuses_to_skip_conformance_for_the_gate | DELETE | applied | none needed | audit of experiments/ code |
| test_coord_trains_every_objective_..._loss_input | DELETE | applied | none needed | audit of experiments/ code |
| test_coord_gate_fails_when_a_check_fails | DELETE | rejected | - | needs edit outside scope: tests/release_coord.py, tools/code_check_allow.py, tools/release_files.txt |
| test_coord_criteria_fail_a_slope_off_the_derived_exponent | DELETE | rejected | - | needs edit outside scope: tests/release_coord.py, tools/code_check_allow.py, tools/release_files.txt |

## tests/test_claims_limits.py

| test | verdict | applied / rejected / gone | surviving check | reason |
|---|---|---|---|---|
| test_gp_claim_reads_linear_init_forward | RELAX? | rejected | - | 0 s |
| test_composed_reading_keeps_the_exponent_under_gp_init | DELETE | applied | test_engine_init_scales_of_mlps_match_the_limit; test_claim_coefficients_drive_the_linear_forward_rule | same reading |
| test_engine_init_scales_of_mlps_match_the_limit | SHRINK | applied | same test, 3 of 30 cases | depths, activations and biases each still covered |

## tests/test_claims_trained_gain.py

| test | verdict | applied / rejected / gone | surviving check | reason |
|---|---|---|---|---|
| test_claims_registered | RELAX? | applied | same test (registration kept) | prose substrings removed |
| test_gain_absorption_identity_and_gain | DELETE | applied | Lean gains_absorb | Lean-proved identity |

## tests/test_lean_required.py

| test | verdict | applied / rejected / gone | surviving check | reason |
|---|---|---|---|---|
| test_the_opt_out_skips_instead | SHRINK | rejected | - | needs a new fixture, not a cut |

## tests/test_claims_act_lower.py

| test | verdict | applied / rejected / gone | surviving check | reason |
|---|---|---|---|---|
| test_claims_share_the_rule_terms | RELAX? | rejected | - | the surviving check for the deletions; no time to save |
| test_claim_constants | RELAX? | rejected | - | the surviving check for the deletions; no time to save |
| test_unit_variance_brackets | RELAX? | rejected | - | the surviving check for the deletions; no time to save |
| test_moment_lower_constants | SHRINK | applied | same test, fewer points; test_claim_constants | points repeat one formula |
| test_sin_closed_form | SHRINK | applied | same test, fewer points; test_claim_constants | points repeat one formula |
| test_box_brackets_hold_over_the_box | SHRINK | applied | same test, fewer points; test_claim_constants | points repeat one formula |
| test_quadrature_constants_lie_in_the_brackets_at_every_scale | SHRINK | applied | same test, fewer points; test_claim_constants | points repeat one formula |
| test_cdf_brackets_contain_phi | SHRINK | applied | same test, fewer points; test_claim_constants | points repeat one formula |
| test_pair_lower_on_symmetric_laws | DELETE | applied | Lean proofs of the claims; test_claim_constants; test_pair_minorant | numerical illustration of proved bounds |
| test_moment_only_bounds_on_non_gaussian_laws | DELETE | applied | Lean proofs of the claims; test_claim_constants; test_pair_minorant | numerical illustration of proved bounds |
| test_kernel_lower_chain_stays_positive | DELETE | applied | Lean proofs of the claims; test_claim_constants; test_pair_minorant | numerical illustration of proved bounds |
| test_finding_silu_forward_scale_needs_no_bounded_input | DELETE | applied | Lean proofs of the claims; test_claim_constants; test_pair_minorant | numerical illustration of proved bounds |
| test_gelu_lower_bounds_are_sharp_where_claimed | DELETE | applied | Lean proofs of the claims; test_claim_constants; test_pair_minorant | numerical illustration of proved bounds |
| test_gaussian_forward_lower_bound_fails_for_a_heavy_tailed_input | DELETE | applied | Lean proofs of the claims; test_claim_constants; test_pair_minorant | numerical illustration of proved bounds |

## tests/test_constraints.py

| test | verdict | applied / rejected / gone | surviving check | reason |
|---|---|---|---|---|
| test_the_derived_step_fits_under_the_init_spectral_norm | SHRINK | applied | test_ball_rules_are_the_unconstrained_optimizers[MUON]; test_stiefel_rules_are_the_matrix_spheres[MUON-*] | MUON dropped, ADAM x 3 manifolds kept |

## tests/test_share_bound_properties.py

| test | verdict | applied / rejected / gone | surviving check | reason |
|---|---|---|---|---|
| test_a_budgeted_relative_part_is_an_upper_bound_... | SHRINK | rejected | - | the only random check over budgets |
| test_a_pinned_share_of_a_tied_weight_... | SHRINK | applied | same test, ADAM | owners are graph-only |

## tests/test_orthogonaliser.py

| test | verdict | applied / rejected / gone | surviving check | reason |
|---|---|---|---|---|
| test_declared_monotonicity_matches_the_executed_stateless_step | SHRINK | rejected | - | cuts refutation power from 1200 random pairs |
| test_the_quintic_singular_value_map_decreases_exactly | DELETE | applied | test_the_quintic_witness_is_negative_through_orthogonalise[float32,float64] | arithmetic illustration |
| test_a_frobenius_normalised_cubic_newton_schulz_step_is_not_monotone | DELETE | applied | test_the_quintic_witness_is_negative_through_orthogonalise[float32,float64] | arithmetic illustration |

## tests/test_grades.py

| test | verdict | applied / rejected / gone | surviving check | reason |
|---|---|---|---|---|
| test_a_degenerate_soap_basis_moves_the_step_only_where_a_gradient_reaches_it | DELETE | applied | test_soap_is_not_covariant_when_executed (basis dependence; calculus.py cites this file) | illustrates a stated assumption's mechanism with a test-made basis |
| test_a_factored_second_moment_is_covariant_under_every_wrapper | SHRINK | rejected | - | no measurable time; the power enters the homogeneity record |
| test_a_declared_homogeneity_holds_bitwise | RELAX? | rejected | - | tolerance increase |

## tests/test_primcheck_coverage_b.py

| test | verdict | applied / rejected / gone | surviving check | reason |
|---|---|---|---|---|
| test_checked_replays | DELETE | rejected | - | whole-file delete needs edit outside scope: tools/release_files.txt |

## tests/test_primcheck_coverage_c.py

| test | verdict | applied / rejected / gone | surviving check | reason |
|---|---|---|---|---|
| test_checked_replays | DELETE | rejected | - | whole-file delete needs edit outside scope: tools/release_files.txt |

## tests/test_refused_rules.py

| test | verdict | applied / rejected / gone | surviving check | reason |
|---|---|---|---|---|
| test_engine_optimizer | DELETE | applied | test_param_groups | raised inside _groups before EngineOptimizer was built |
| test_format_table | RELAX? | rejected | - | 0 s |
| test_compounding_exponents | DELETE | rejected | - | only check that compounding.exponents refuses a refused rule |

## tests/test_storage_covariance.py

| test | verdict | applied / rejected / gone | surviving check | reason |
|---|---|---|---|---|
| test_scalar_storage_covariance | SHRINK | applied | same test, scales 3.0 and -2.5 | 0.4 repeats the positive map |
| test_dense_rotation_is_not_an_adam_storage_symmetry | DELETE | applied | tests/test_claims_adam_positions.py::test_shipped_adam_action_matches_summed_outer_product_reference | elementwise step is pinned directly |

## tests/test_claims_norm_limit.py

| test | verdict | applied / rejected / gone | surviving check | reason |
|---|---|---|---|---|
| test_limit_numeric | DELETE | rejected | - | cited by name in tensor_engine/claims/norm_limit.py used_by: needs edit outside scope |
| test_init_scale | DELETE | applied | Lean claim norm_mlp_init_scale | Monte Carlo of a proved init limit |
| test_init_eps0 | SHRINK | applied | same test (one width, one draw); Lean norm_mlp_init_eps0 | keeps eps=0 identities; cross-width and tau~0 Monte Carlo dropped |

## tests/test_private_docs.py

| test | verdict | applied / rejected / gone | surviving check | reason |
|---|---|---|---|---|
| test_no_working_doc_copies_..._claim_counts | DELETE | applied | map's own currency checks | private docs prose, not user-observable |
| test_uncited_budgets_fires_... | DELETE | applied | none needed | private docs prose, not user-observable |
| test_every_budget_names_itself_in_its_cited_finding | DELETE | applied | none needed (calibrations and plants unchanged) | private docs prose, not user-observable |
| test_the_formalization_checklist_states_the_single_source_count | DELETE | applied | test_rulelang.py::test_readme_states_the_single_source_count | private docs prose, not user-observable |
| test_the_formalization_checklist_quotes_the_adam_uniform_magnitudes | DELETE | applied | test_adam_uniform_constants.py::test_quoted_magnitudes | private docs prose, not user-observable |
| test_the_findings_keep_the_budgets_sufficient_not_necessary | DELETE | applied | none needed | private docs prose, not user-observable |
| test_the_working_docs_hold_no_removed_vocabulary | DELETE | applied | none needed | private docs prose, not user-observable |
| test_pro_results_keep_their_source_scope | SHRINK | applied | test_the_head_averaged_scores_premise_names_each_regime_of_the_smallest_weight | shipped statement kept; findings-log-only cases dropped |
| test_spread_attention_states_its_operative_hypotheses | RELAX? | applied | same test (every hypothesis) | citation titles of the log dropped |
| test_attention_prose_keeps_... | SHRINK | applied | test_attention_prose_keeps_the_gaussian_head_bound | shipped statements kept, log prose dropped |

## tests/test_claims_transpose_limit.py

| test | verdict | applied / rejected / gone | surviving check | reason |
|---|---|---|---|---|
| test_an_ordered_rectangular_transposed_use_is_the_sandwich_identity | DELETE | rejected | - | only check of the claim's evaluator; whole-file delete needs tools/release_files.txt |
| test_a_transposed_use_after_a_forward_reuse_..._leaves_the_sandwich | DELETE | applied | none needed | out-of-hypothesis counterexample, calls no shipped guard |

## tests/test_claims_adam_positions.py

| test | verdict | applied / rejected / gone | surviving check | reason |
|---|---|---|---|---|
| test_damped_adam_negative_gamma_mean_and_coherence_magnitude | SHRINK | applied | same test, one input scale | same witness |
| test_linear_step_scale_laws_and_engine_epsilon_cancel_gradient_scale | SHRINK | applied | test_damped_linear_step_engine_epsilon_cancels_the_gradient_scale | local moment algebra dropped, ADAM_DAMPING reading kept |
| test_cauchy_schwarz_and_peff_at_least_one | DELETE | applied | Lean proofs of the positions claims | test-local functions only |
| test_size_certificate_and_independent_positions | DELETE | applied | Lean proofs of the positions claims | test-local functions only |
| test_tested_use_action_can_cancel_despite_positive_adam_pairing | DELETE | applied | test_sign_response.py::test_independent_rademacher_terms_cancel_on_half_the_draws | same: the probe returns 0 on a cancelling action |
| test_gaussian_joint_law_retains_a_quantitative_tested_use_action | DELETE | rejected | - | only check of the probe's n^2/P term at finite P |
| test_tested_use_probe_rejects_a_zero_gradient | DELETE | applied | plant tensor_engine.probes:tested_use_noncancellation (refusals_5, zero update) | planted |
| test_tested_use_probe_rejects_nonfinite_inputs | DELETE | rejected | - | refusals_5 does not plant these non-finite refusals |
| test_tested_use_probe_rejects_nonfinite_reductions | DELETE | rejected | - | refusals_5 does not plant these non-finite refusals |
| test_tested_use_probe_rejects_invalid_effective_positions | DELETE | applied | same plant (effective positions 0.5) | planted |
| test_area_is_registered_with_its_theorems | RELAX? | rejected | - | 0 s |

## tests/test_claims_depthmix.py

| test | verdict | applied / rejected / gone | surviving check | reason |
|---|---|---|---|---|
| test_area_and_claim_names | RELAX? | rejected | - | 0 s |
| test_zero_query_weights_are_exactly_uniform | DELETE | applied | test_rules_compute_from_the_claims; Lean depthmix_uniform_weights | torch softmax identity |
| test_spread_and_perturbation_bounds | DELETE | applied | Lean depthmix_spread_weights | samples inequalities, calls no engine code |
| test_lean_templates_fill | DELETE | applied | test_claims.py::test_generated_lean_is_current | generation fills the templates |

## tests/test_damping_observation.py

| test | verdict | applied / rejected / gone | surviving check | reason |
|---|---|---|---|---|
| test_damping_observer_bias_corrects_each_active_moment... | DELETE | rejected | - | audit of experiments/ code, but whole-file delete needs tools/release_files.txt |
| test_damping_observer_requires_executed_bias_correction | DELETE | rejected | - | audit of experiments/ code, but whole-file delete needs tools/release_files.txt |
| test_damping_observer_distinguishes_inactive_and_not_observable_groups | DELETE | rejected | - | audit of experiments/ code, but whole-file delete needs tools/release_files.txt |
| test_zero_epsilon_is_explicitly_not_evaluated | DELETE | rejected | - | same |
| test_partially_active_group_uses_only_currently_active_entries | DELETE | rejected | - | same |
| test_history_validation_accepts_real_observations_from_every_step | DELETE | rejected | - | same |

## tests/test_spatial_pool_layout.py

| test | verdict | applied / rejected / gone | surviving check | reason |
|---|---|---|---|---|
| test_pool_rejects_unverified_roles_before_downstream_linear | SHRINK | rejected | - | cases cost milliseconds; the time is import |

## tests/test_first_step_lerp_offset.py

| test | verdict | applied / rejected / gone | surviving check | reason |
|---|---|---|---|---|
| test_affine_moments_match_the_expanded_polynomial | DELETE | rejected | - | only checks of the lerp/offset first-step constants and refusals; ms each; whole-file delete needs release_files.txt |
| test_gaussian_moments_are_double_factorials | DELETE | rejected | - | only checks of the lerp/offset first-step constants and refusals; ms each; whole-file delete needs release_files.txt |
| test_the_root_mean_is_exact_at_its_degenerate_cases | DELETE | rejected | - | only checks of the lerp/offset first-step constants and refusals; ms each; whole-file delete needs release_files.txt |
| test_the_certified_root_mean_meets_its_degenerate_limits | DELETE | rejected | - | only checks of the lerp/offset first-step constants and refusals; ms each; whole-file delete needs release_files.txt |
| test_offset_reads_the_folded_normal_of_a_gaussian_input | DELETE | rejected | - | only checks of the lerp/offset first-step constants and refusals; ms each; whole-file delete needs release_files.txt |
| test_offset_is_exact_for_zero_constant_or_zero_input | DELETE | rejected | - | only checks of the lerp/offset first-step constants and refusals; ms each; whole-file delete needs release_files.txt |
| test_offset_refuses_an_input_whose_law_is_not_carried | DELETE | rejected | - | only checks of the lerp/offset first-step constants and refusals; ms each; whole-file delete needs release_files.txt |
| test_the_root_mean_is_continuous_as_one_second_moment_vanishes | DELETE | rejected | - | only checks of the lerp/offset first-step constants and refusals; ms each; whole-file delete needs release_files.txt |
| test_offset_shifts_a_gaussian_input_by_its_derived_mean | DELETE | rejected | - | only checks of the lerp/offset first-step constants and refusals; ms each; whole-file delete needs release_files.txt |
| test_offset_encloses_the_fourth_moment_of_a_non_gaussian_input_with_a_derived_mean | DELETE | rejected | - | only checks of the lerp/offset first-step constants and refusals; ms each; whole-file delete needs release_files.txt |
| test_offset_refuses_a_fourth_moment_too_loosely_enclosed | DELETE | rejected | - | only checks of the lerp/offset first-step constants and refusals; ms each; whole-file delete needs release_files.txt |
| test_offset_tolerates_a_mean_an_ulp_past_one | DELETE | rejected | - | only checks of the lerp/offset first-step constants and refusals; ms each; whole-file delete needs release_files.txt |
| test_offset_keeps_jensens_bound_at_a_derived_zero_mean | DELETE | rejected | - | only checks of the lerp/offset first-step constants and refusals; ms each; whole-file delete needs release_files.txt |
| test_offset_encloses_a_skewed_input_whose_mean_is_not_derived | DELETE | rejected | - | only checks of the lerp/offset first-step constants and refusals; ms each; whole-file delete needs release_files.txt |

premerge, coherence, defn_premises, moving_beta_bound: all KEEP, nothing to do.

No fault was planted by monkeypatch; surviving checks were verified by reading them (gradient_peak: measured rows compared by script across gradient scales).

## Raw pytest summary lines

Command form: `python -m pytest <args> -q -p no:cacheprovider --basetemp=.../bt_WN7b` (PATH with ~/.elan/bin).

```
CMD: pytest tests/test_private_docs.py tests/test_claims_depthmix.py tests/test_claims_adam_positions.py tests/test_claims_transpose_limit.py tests/test_storage_covariance.py tests/test_refused_rules.py tests/test_claims_norm_limit.py
50 passed in 125.45s (0:02:05)
CMD: pytest tests/test_claims_limits.py tests/test_claims_trained_gain.py tests/test_claims_act_lower.py tests/test_constraints.py tests/test_share_bound_properties.py tests/test_orthogonaliser.py tests/test_grades.py
460 passed in 96.86s (0:01:36)
CMD: pytest tests/test_release_stage1.py tests/test_keymask_diagonal.py tests/test_first_step_mhc.py
46 passed, 15 warnings in 702.92s (0:11:42)
CMD: pytest tests/test_nondegeneracy.py
70 passed in 81.65s (0:01:21)
CMD: pytest tests/test_gradient_peak.py
35 passed, 1 xfailed, 22 warnings in 206.27s (0:03:26)
CMD: pytest tests/test_lint_precision.py
38 passed in 142.54s (0:02:22)
CMD: pytest tests/test_damping.py
FAILED tests/test_damping.py::test_damping_reuses_exact_stream_solves_without_changing_the_report
FAILED tests/test_damping.py::test_stream_memo_accounts_for_solver_context - ...
2 failed, 68 passed in 120.68s (0:02:00)
CMD: pytest tests/test_coefficient_certificates.py::test_every_tiny_certified_lower_end_is_reported
1 passed in 14.40s
DONE
# after the later damping and coefficient edits:
CMD: pytest tests/test_damping.py -k 'bounded or homogeneity'
19 passed, 51 deselected in 34.61s
CMD: pytest tests/test_coefficient_certificates.py -k 'fixed_norm or norm_backward or stream_upper or scores_reach or every_tiny'
14 passed, 107 deselected in 16.86s
CMD: pytest tests/test_code_check.py
1 failed, 199 passed, 4 xfailed in 128.93s (0:02:08)
```

Baseline failures (before any edit): test_damping.py::test_damping_reuses_exact_stream_solves_without_changing_the_report, ::test_stream_memo_accounts_for_solver_context; test_nondegeneracy.py::test_preferred_supports_are_short (now deleted).
test_code_check failure: the new violations and 4 stale allowlist entries it reports are none of them in these files (checked by filtering).
Coefficient certificates was run by -k selection only.

## Files changed

- /home/user/Tensor-Engine/tests/test_claims_act_lower.py
- /home/user/Tensor-Engine/tests/test_claims_adam_positions.py
- /home/user/Tensor-Engine/tests/test_claims_depthmix.py
- /home/user/Tensor-Engine/tests/test_claims_limits.py
- /home/user/Tensor-Engine/tests/test_claims_norm_limit.py
- /home/user/Tensor-Engine/tests/test_claims_trained_gain.py
- /home/user/Tensor-Engine/tests/test_claims_transpose_limit.py
- /home/user/Tensor-Engine/tests/test_coefficient_certificates.py
- /home/user/Tensor-Engine/tests/test_constraints.py
- /home/user/Tensor-Engine/tests/test_damping.py
- /home/user/Tensor-Engine/tests/test_first_step_mhc.py
- /home/user/Tensor-Engine/tests/test_grades.py
- /home/user/Tensor-Engine/tests/test_gradient_peak.py
- /home/user/Tensor-Engine/tests/test_keymask_diagonal.py
- /home/user/Tensor-Engine/tests/test_lint_precision.py
- /home/user/Tensor-Engine/tests/test_nondegeneracy.py
- /home/user/Tensor-Engine/tests/test_orthogonaliser.py
- /home/user/Tensor-Engine/tests/test_private_docs.py
- /home/user/Tensor-Engine/tests/test_refused_rules.py
- /home/user/Tensor-Engine/tests/test_release_stage1.py
- /home/user/Tensor-Engine/tests/test_share_bound_properties.py
- /home/user/Tensor-Engine/tests/test_storage_covariance.py

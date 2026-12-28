# WN7a report (N7 slice, heavy TP / spread / positivity files)

## tests/test_spread_attention_check.py

| test | verdict | result | surviving check | reason |
|---|---|---|---|---|
| test_the_null_fires_at_most_at_the_level | SHRINK | rejected | - | batching rows would test a reimplementation of the shipped statistic; 26 s single-threaded |
| test_default_attention_confirms_on_declared_data | SHRINK | rejected | - | the two stacks predict different RMS laws; a shared transformer pass saves about 2 s |
| test_one_seed_cannot_be_read | DELETE | applied | tests/plants/validate.py key tensor_engine.validate:spread_attention (seeds 1/2, ValueError) | test_plants run passed |

## tests/test_claims_positivity.py

| test | verdict | result | surviving check | reason |
|---|---|---|---|---|
| test_norm_output_lower_matches_the_rule | DELETE | applied | test_lower_claim_reads_the_attained_terms + test_claims_norm.py::test_claim_exponent_equals_rule_forward_norm (with test_norm_claims_exponent_readings) | lower terms equal the upper's, upper exponent equals the rule's |
| test_norm_backward_lower_matches_the_rule | DELETE | applied | same + test_claims_norm.py::test_claim_exponent_equals_rule_backward_norm | same |
| test_mul_lower_claim_matches_the_rule | DELETE | applied | test_lower_claim_reads_the_attained_terms[mul_lower_glu] + test_claims_elementwise.py::test_claim_exponent_equals_rule_forward_sums_and_products | same |
| test_attains_counts_match_the_named_statuses | DELETE | rejected | - | only caller of positivity.attains_counts; deleting leaves dead shipped code (edit outside scope) |
| softmax_sum_sq, norm_backward_at_init..., softmax_backward_at_init, glu_fourth_moment, gaussian_layer_kurtosis, strict_dominance, normalized_residual_stack | DELETE | gone | - | not in the current file |
| test_symmetric_input_lower_bounds_state_their_reading | SHRINK | rejected | - | each activation has its own READINGS rows and stated premise |
| test_every_upper_claim_term_a_copy_rule_reads_has_an_entry | SHRINK | gone | - | already shares one cached scan (_both_returned) |
| test_attains_entry_is_well_formed | SHRINK | rejected | - | stated_by_kind already uses the cached graphs; batching only loses per-key ids |
| test_a_shared_shortconv_gain_draw_cannot_certify_a_normalized_residual | SHRINK | applied | structural refusal asserts + executed sign flip at width 4096 | width sweep was illustration |
| test_the_norm_backward_is_conditional_where_the_gradient_is_parallel_to_the_input | SHRINK | rejected | - | the VJP loop is milliseconds (cost is the witness derivation) |
| test_orthogonality_does_not_protect_a_cancelled_direct_path | SHRINK | applied | the upper_only gate assert kept | dropped the hand-built autograd example |

## tests/test_tp_parity.py

| test | verdict | result | surviving check | reason |
|---|---|---|---|---|
| test_a_gpt2_vocabulary_embedding_... (now test_a_vocabulary_embedding_...) | SHRINK | applied | same test at 64 / 4096 / 16384 rows, storage-sharing asserts unchanged | planted: a byte per pair of rows held in the child; new test failed: yes. 754 s under load before, 60 s after |
| test_null_calibration_of_the_resolution | DELETE | applied | test_the_resolution_threshold_follows_..., test_epochs_hold_the_false_alarm_rate..., test_split_null_keeps_... | recomputed the statistic locally; no engine call |
| test_zdot_raw_moment_sems_match_repeated_monte_carlo_variation | DELETE | applied | test_tp_review_regressions.py zdot_standard_error tests (the None path users get) | no production caller sets independent_coordinate_samples |
| test_a_smooth_map_onto_other_growing_dims_that_loses_a_source_is_refused | DELETE | applied | test_a_drop_that_is_no_sum_is_refused... (smooth, Tape._keeps_axes); plant Layout.keeps_unmapped_axes in refusals_5.py | _keeps_axes ignores gained axes |
| test_bit_masks_pickle_by_entries_across_processes | SHRINK | applied | same test, one child | planted: raw-mask Parity.__reduce__; failed: yes |
| test_one_matrix_applied_to_two_independent_vectors_... | SHRINK | applied | same test, one seed per case | assertions are parity-exact; still cited by claims/clt.py |
| test_an_unseen_tokens_logits_after_a_step_have_no_sampled_mean | SHRINK | applied | same test, one seed per layout | exact structural null |
| test_a_trained_runs_selection_reports_unproved_coordinate_covariance | SHRINK | applied | same test at 64; test_a_selection_decided_by_monte_carlo_noise_is_reported (256 particles) | particle count not read |
| test_a_map_dropping_a_growing_dim_without_selecting... | SHRINK | rejected | - | sub-ms; the plants do not drive the linear_map sum |
| test_a_genuine_coordinate_selection_is_accepted | SHRINK | rejected | - | sub-ms; plain-index selection is the shipped fused-slice path |
| test_a_selection_decided_by_monte_carlo_noise_is_reported | SHRINK | rejected | - | already one high-count and one orthogonal case, under 0.5 s each |
| test_entrywise_maps_keep_unknown_inputs_unproved | SHRINK | rejected | - | sub-ms |
| test_identical_sampled_contributions_require_a_coordinate_covariance_certificate | SHRINK | rejected | - | sub-ms |
| test_many_slices_of_a_dense_inputs_weight_are_sources... | SHRINK | rejected | - | 0.7 s; 1024 slices is the regime that took minutes before the per-order merge |
| test_per_slice_with_a_broadcast_index_equals_... | SHRINK | rejected | - | sub-ms |
| test_a_trace_is_identical_with_and_without_the_sliced_products | SHRINK | rejected | - | already at the smallest sizes that certify and skip |
| test_parities_of_many_slices_hash_apart | RELAX? | rejected | - | sub-ms deterministic assert; relaxing saves nothing |

## tests/test_tp_limit.py

| test | verdict | result | surviving check | reason |
|---|---|---|---|---|
| test_executed_and_clamped_norm_training_matches_finite_width | SHRINK | applied | batch_positions-adam, grouped-muon, binding-sgd; test_norm_limit_executed_axes_and_groups_... (values/VJPs) | every variant and every optimizer once; bands, seeds and stated premises unchanged |
| test_movement_rms_validates_its_endpoints | DELETE | applied | tests/plants/refusals_8.py key tensor_engine.tp.program:Trace.movement_rms | test_plants run passed; end>=len case loses direct coverage (IndexError instead of ValueError, test tooling) |
| test_tp_paths_share_engine_scale_epsilon | SHRINK | applied | the two default-signature asserts | the rest audited experiments/tp_convergence |
| test_muon_core_is_newton_schulz_on_the_span | SHRINK | applied | same test at 200 rows, same tolerance | rank-4 span does not depend on rows |
| test_the_limit_holds_a_lookup_input_as_ids... | SHRINK | rejected | - | measured: smaller sizes save 0.06 s of 0.7 s; cost is the derivation |
| test_fast_zero_tangents_meta_kernels_... | SHRINK | rejected | - | sub-ms cases |
| test_exact_polar_explicit_step_... / test_exact_polar_per_member_... | SHRINK | rejected | - | sub-second |
| test_logits_at_init_are_a_fluctuation | SHRINK | rejected | - | 64 seeds is the bootstrap-t's calibrated operating point |
| test_participation_slope_reads_the_flat_null | DELETE | rejected | - | calibrates tp_checks.flat_failures, which test_tp_grouped still uses |
| test_momentum_history_breaks_the_per_direction_polar_premise_from_step_two | DELETE | rejected | - | under 1 s; grouped's _beyond_one_gradient would expect nothing if the limit dropped momentum history |
| test_linear_branch_needs_a_diffuse_law_... | SHRINK | rejected | - | 1.4 s; each assert is a distinct guard |
| test_newton_schulz_core_runs_both_branches_of_a_flat_spectrum | SHRINK | rejected | - | 1 s |
| test_norm_limit_executed_axes_and_groups_... | SHRINK | rejected | - | each layout x kind x zero slice is distinct and cheap |
| test_batch_position_layer_norm_joint_covariance | SHRINK | rejected | - | cheap; 5 SE band calibrated at this sample size |
| test_a_grouped_norm_gain_tied_across_depth_blocks_matches_finite_width | SHRINK | gone | - | already Adam only |
| test_a_backward_skips_what_only_frozen_parameters_feed... | SHRINK | rejected | - | graphs already tiny (4 s) |

## tests/test_tp_grouped.py

| test | verdict | result | surviving check | reason |
|---|---|---|---|---|
| test_moe_limit | SHRINK | rejected | - | removing the spectrum analysis leaves tp_checks.flat_failures dead (edit outside scope); limit_polar is the live check of the limit's polar branch |
| test_grouped_stack_limit | SHRINK | rejected | - | removing the spectrum analysis leaves tp_checks.flat_failures dead (edit outside scope); limit_polar is the live check of the limit's polar branch |
| test_grouped_heads_limit | SHRINK | rejected | - | removing the spectrum analysis leaves tp_checks.flat_failures dead (edit outside scope); limit_polar is the live check of the limit's polar branch |

## tests/test_tp_lora.py

| test | verdict | result | surviving check | reason |
|---|---|---|---|---|
| test_subleading_truncation_requires_clt_provenance | DELETE | rejected | - | refusals_5 plants only check raise/no-raise on hand-built series; reviewer planted rms_truncation returning zero values and no retained orders and all stayed silent; ratios -1/nan/inf and origin propagation uncovered; restored from HEAD |
| test_subleading_truncation_requires_positive_finite_width_ratios | DELETE | rejected | - | refusals_5 plants only check raise/no-raise on hand-built series; reviewer planted rms_truncation returning zero values and no retained orders and all stayed silent; ratios -1/nan/inf and origin propagation uncovered; restored from HEAD |
| test_taylor_half_order_is_not_a_clt_correction | DELETE | rejected | - | refusals_5 plants only check raise/no-raise on hand-built series; reviewer planted rms_truncation returning zero values and no retained orders and all stayed silent; ratios -1/nan/inf and origin propagation uncovered; restored from HEAD |
| test_algebraic_correction_below_clt_leading_value_is_not_a_clt_shift | DELETE | rejected | - | refusals_5 plants only check raise/no-raise on hand-built series; reviewer planted rms_truncation returning zero values and no retained orders and all stayed silent; ratios -1/nan/inf and origin propagation uncovered; restored from HEAD |
| test_clt_derivation_survives_reverse_and_sum_paths | DELETE | rejected | - | refusals_5 plants only check raise/no-raise on hand-built series; reviewer planted rms_truncation returning zero values and no retained orders and all stayed silent; ratios -1/nan/inf and origin propagation uncovered; restored from HEAD |
| test_subleading_rms_uses_signed_coefficients_at_each_width | DELETE | rejected | - | refusals_5 plants only check raise/no-raise on hand-built series; reviewer planted rms_truncation returning zero values and no retained orders and all stayed silent; ratios -1/nan/inf and origin propagation uncovered; restored from HEAD |
| test_subleading_truncation_retains_the_whole_represented_prefix | DELETE | rejected | - | refusals_5 plants only check raise/no-raise on hand-built series; reviewer planted rms_truncation returning zero values and no retained orders and all stayed silent; ratios -1/nan/inf and origin propagation uncovered; restored from HEAD |
| test_clt_provenance_crosses_explicit_optimizer_transforms | DELETE | rejected | - | refusals_5 plants only check raise/no-raise on hand-built series; reviewer planted rms_truncation returning zero values and no retained orders and all stayed silent; ratios -1/nan/inf and origin propagation uncovered; restored from HEAD |
| test_clt_provenance_survives_the_lora_program | DELETE | rejected | - | refusals_5 plants only check raise/no-raise on hand-built series; reviewer planted rms_truncation returning zero values and no retained orders and all stayed silent; ratios -1/nan/inf and origin propagation uncovered; restored from HEAD |
| test_the_lln_only_limit_never_moves_the_adapters | SHRINK | applied | same test, 1 step; test_the_adapters_move_in_the_limit | a third frozen step added nothing |
| test_engine_agrees_with_the_limit_on_a_lora_stack | SHRINK | applied | same test, 3 steps | every exception and onset assert still holds, one post-onset step kept |
| test_sgd_stack_stays_at_its_saddle_deficit | RELAX? | rejected | - | no other check of the SGD update coefficient's growth; costs nothing extra |

## tests/test_tp_replicas.py

| test | verdict | result | surviving check | reason |
|---|---|---|---|---|
| test_lora_limit_rejects_every_sphere_mode | SHRINK | applied | (matrix, normalized) and (row, raw) | each mode value once; one shared refusal |

## Notes for the lead
- Left in shipped code with only plants or nothing exercising it: GaussianMatrix's independent_coordinate_samples SEM computation (no test now runs it), positivity.attains_counts (kept tested).
- test_spread_attention_check.py ran 17 tests in 75 s serial with OMP_NUM_THREADS=1 (recorded 4303 s); one torch call costs 6x more at 4 threads on this loaded box. A thread marker would not be a test cut and was not added.

## Pytest runs on changed files (OMP_NUM_THREADS=1, -q -p no:cacheprovider --basetemp=<scratch>/bt_WN7a)
```
$ python -m pytest tests/test_tp_lora.py tests/test_tp_replicas.py
12 passed, 1 warning in 66.59s (0:01:06)
$ python -m pytest tests/test_tp_limit.py -k executed_and_clamped or muon_core or tp_paths or movement or logits_at_init
6 passed, 127 deselected, 3 warnings in 16.97s
$ python -m pytest tests/test_claims_positivity.py -k attention_lower or lower_claim or shared_shortconv or attention_common
15 passed, 1076 deselected in 14.16s
$ python -m pytest tests/test_claims_norm.py tests/test_claims_elementwise.py -k claim_exponent_equals_rule or exponent_readings
11 passed, 98 deselected in 20.20s
$ python -m pytest tests/test_spread_attention_check.py -k one_seeds or each_normaliser or non_finite or base_build
4 passed, 12 deselected in 12.16s
$ python -m pytest tests/test_plants.py -k spread_attention or movement_rms or subleading or keeps_unmapped
6 passed, 1602 deselected, 2 warnings in 59.64s
$ python -m pytest tests/test_tp_parity.py -k not identical
59.61s call     tests/test_tp_parity.py::test_a_vocabulary_embedding_trains_a_step_without_a_weight_per_row
17.09s call     tests/test_tp_parity.py::test_a_router_row_never_selected_has_no_order_0_score_and_ranks_by_its_fresh_readout
3.82s call     tests/test_tp_parity.py::test_bit_masks_pickle_by_entries_across_processes
1.45s call     tests/test_tp_parity.py::test_one_matrix_applied_to_two_independent_vectors_has_no_lln_term_and_its_clt_is_reported[False]
1.37s call     tests/test_tp_parity.py::test_a_matrix_applied_to_a_refused_vector_conditions_its_later_products_on_it
1.30s call     tests/test_tp_parity.py::test_a_weak_even_part_is_not_merged_into_an_odd_slice
102 passed, 5 deselected, 1 warning in 102.48s (0:01:42)
$ python -m pytest tests/test_claims_positivity.py -k "orthogonality or attention_lower or lower_claim or shared_shortconv or attention_common or counts_match"
17 passed, 1074 deselected in 11.90s
$ python -m pytest tests/test_zz_plant_WN7a_1.py  (temporary plants, deleted)
2 passed in 86.16s
```
(The spread file's full 17-test run, before the deletion: `17 passed in 75.18s`.)

## Changed files
tests/test_spread_attention_check.py, tests/test_claims_positivity.py, tests/test_tp_parity.py, tests/test_tp_limit.py, tests/test_tp_lora.py, tests/test_tp_replicas.py (test_tp_grouped.py unchanged)

## Reviewer fixes (after first report)
- test_tp_lora.py: the nine subleading / CLT-origin tests and their imports restored; the two shrinks (lln-only 1 step, LoRA stack 3 steps) kept. Now 2 applied / 10 rejected.
- test_claims_positivity.py: removed the duplicated `X, G, SIGMA` line; `git diff HEAD` shows no other duplication; pyflakes clean.
```
$ python -m pytest tests/test_tp_lora.py
24 passed, 1 warning in 37.57s
$ python -m pytest tests/test_claims_positivity.py -k "orthogonality or attention or lower_claim or shared_shortconv or counts_match or lower_entry"
20 passed, 1071 deselected in 214.75s (0:03:34)
```

# WN4b report (N4 slice)

## tests/test_hdit.py
| test | verdict | applied / rejected / gone | surviving check | reason |
|---|---|---|---|---|
| `test_hdit_zero_gated_eps_tracks_the_trained_gradient` | SHRINK | rejected | - | already shares one copy per gate policy via @cache; nothing left to shrink |
| `test_hdit_random_gates_keep_the_init_reading` | SHRINK | rejected | - | already one random-gate copy shared by both cells |
| `test_hdit_traces_and_gets_consistent_width_rules` | SHRINK | rejected | - | renamed; already one 16x16 two-level trace shared by fixture |
| `test_each_stack_derives_its_own_branch_scale` | SHRINK | gone | - | no such test in the current tree |
| `test_shared_conditioning_couples_stack_depths` | SHRINK | rejected | - | a smaller graph means a new model and loses the cross-stack mapping-network case |
| `test_hdit_depth_from_code_gives_each_stack_its_own_axis` | SHRINK | gone | - | no such test in the current tree |
| `test_hdit_stacks_found_by_building_two_depths` | SHRINK | rejected | - | already compares against the shared declared fixture |
| `test_couplings_only_where_a_quantity_feeds_several_stacks` | SHRINK | gone | - | no such test in the current tree |
| `test_independent_level_widths_derive_cross_level_rules` | SHRINK | rejected | - | folding into the four-axis test impossible: that test fails on this tree (below) |
| `test_four_axis_mid_stack_is_sized_by_its_trained_stream` | SHRINK | rejected | - | needs a new smaller model; also currently FAILS (pre-existing) |
| `test_hdit_remaining_execution_diagnostic_names_unsupported_reshape` | RELAX? | applied | same test (slice getitem_\d+, 96 -> 32) | only the FX ordinal relaxed |
| `test_hdit_rotary_executes_after_zero_projection_is_perturbed` | RELAX? | rejected | - | no separate signed-rotation value check verified; costs <1 s |
| `test_hdit_attention_remaining_slice_diagnostic_names_op` | RELAX? | applied | same test | only the FX ordinal relaxed |

## tests/test_pool_shared_gram.py
| test | verdict | applied / rejected / gone | surviving check | reason |
|---|---|---|---|---|
| `test_the_stein_tables_are_p476s_power_sum_forms_and_keep_the_two_slot_identities` | DELETE | rejected | none | only check of the gram_softmax certified enclosure/tables (certificate soundness); cheap |
| `test_the_certified_moments_at_vanishing_logits_hold_their_wishart_limits` | DELETE | rejected | none | only check of the gram_softmax certified enclosure/tables (certificate soundness); cheap |
| `test_maps_of_one_input_at_random_logits_match_the_executed_first_step` | DELETE | rejected | none (conformance concat/slice does not run the pool) | last execution/certificate check of the private first-step predictor; no surviving check named (lead/owner may retire, SUMMARY item 2) |
| `test_a_three_width_chain_passes_each_map_its_energy` | DELETE | gone | - | no such test in the current tree |
| `test_the_gain_gate_catches_the_chain_maps_read_independent` | DELETE | gone | - | no such test in the current tree |
| `test_random_logits_at_the_default_readout_are_refused` | DELETE | rejected | none (conformance concat/slice does not run the pool) | last execution/certificate check of the private first-step predictor; no surviving check named (lead/owner may retire, SUMMARY item 2) |
| `test_the_output_reads_the_chain_s_power_and_kurtosis_over_uncorrelated_rows` | DELETE | rejected | none (conformance concat/slice does not run the pool) | last execution/certificate check of the private first-step predictor; no surviving check named (lead/owner may retire, SUMMARY item 2) |
| `test_a_merge_takes_one_coupling_over_exactly_the_paths_it_sums` | DELETE | rejected | none (conformance concat/slice does not run the pool) | last execution/certificate check of the private first-step predictor; no surviving check named (lead/owner may retire, SUMMARY item 2) |
| `test_the_gain_gate_catches_the_logit_map_energy_factor_read_as_one` | DELETE | gone | - | no such test in the current tree |
| `test_the_gain_gate_catches_the_value_readings_at_independent_logits` | DELETE | gone | - | no such test in the current tree |
| `test_random_shared_logits_outside_the_certificate_are_refused` | DELETE | rejected | none (conformance concat/slice does not run the pool) | last execution/certificate check of the private first-step predictor; no surviving check named (lead/owner may retire, SUMMARY item 2) |

## tests/test_channel_law_breakit.py
| test | verdict | applied / rejected / gone | surviving check | reason |
|---|---|---|---|---|
| `test_a_gate_reading_a_residual_stream_states_its_pooled_energy` | SHRINK | gone | - | already shrunk to the direct premise asserts in the current tree |
| `test_the_pooled_reading_misses_just_outside_the_guard` | SHRINK | gone | - | already shrunk to the direct premise asserts in the current tree |
| `test_mixer_keys_from_a_fixed_rank_input_state_their_dependence` | SHRINK | gone | - | already shrunk to the direct premise asserts in the current tree |

## tests/test_identity_streams.py
| test | verdict | applied / rejected / gone | surviving check | reason |
|---|---|---|---|---|
| `test_a_mapped_stream_carries_nothing` | SHRINK | applied | test_an_identity_stream_is_one_every_update_keeps[mixed], test_a_hyper_residual_stream_is_no_identity_stream | dropped mixed and hyper_residual params (solve._carry seeds only from identity_streams); kept ngpt and post_norm |
| `test_the_embeddings_init_has_no_depth_factor` | SHRINK | rejected | - | already three cases |
| `test_a_start_change_flows_through_parameter_free_ops_until_a_parameter_or_a_meeting` | SHRINK | rejected | - | each param is a distinct boundary, ~2 s each |
| `test_where_copies_of_one_change_meet_every_rule_is_left_unresolved` | SHRINK | rejected | - | each case a distinct meeting route or control |
| `test_a_transform_before_the_stream_passes_the_start_change_on` | SHRINK | rejected | - | three distinct transforms, already compact |

## tests/test_depth_coherence.py
| test | verdict | applied / rejected / gone | surviving check | reason |
|---|---|---|---|---|
| `test_a_free_branch_factor_is_the_inverse_of_the_blocks_change_sum` | SHRINK | applied | same test on prenorm_mlp_stack (all readings) + deep_transformer[1/2]; derivation golden (aligned) | transformer kept as one cross-check |
| `test_a_fixed_branch_factor_moves_the_branch_outputs_lr_only` | SHRINK | applied | same test on attnres (both readings) and mhc[1/2] | mhc reads one non-aligned reading |

## tests/test_frontend_cases_split.py
| test | verdict | applied / rejected / gone | surviving check | reason |
|---|---|---|---|---|
| `test_an_unpatchified_output_traces_as_the_per_patch_output` | SHRINK | rejected | - | keyword case costs a few s; a replacement would be a new test |

## tests/test_qwen_flash_next.py
| test | verdict | applied / rejected / gone | surviving check | reason |
|---|---|---|---|---|
| `test_gdn_decay_is_bounded_by_its_composition` | SHRINK | rejected | - | shares the _traced() replica with the split test, so shrinking one saves nothing |
| `test_released_model_refuses_at_the_qsa_indexer` | RELAX? | applied | same test (file, function and condition still matched) | vendor line number and spacing relaxed |
| `test_structural_split_puts_the_sources_adamw_matrices_on_muon` | SHRINK | rejected | - | a hand graph would lose the traced-replica check |

## tests/test_delta_mixers_gate.py
| test | verdict | applied / rejected / gone | surviving check | reason |
|---|---|---|---|---|
| `test_the_cuts_reading_of_the_bottleneck_input_saturates_the_limit` | DELETE | applied | test_the_kda_bottleneck_takes_... (f_down == W_out); test_every_row_of_the_limit[kda] (saturation is a "real" row, tp/compare.py) | finding about a rejected construction; Propagation override covered by test_propagation |
| `test_eps_at_the_training_gradient_leaves_the_kda_decay_short` | SHRINK | rejected | - | already one Adam counterfactual on the only decay path it uses |
| `test_every_damped_optimizer_sizes_eps_at_the_runs_smallest_reading` | SHRINK | rejected | - | already reuses the cached Adam rows |

## tests/test_softmax_moments.py
| test | verdict | applied / rejected / gone | surviving check | reason |
|---|---|---|---|---|
| `test_moments_match_independent_draws_within_their_band` | DELETE | rejected | none for distinct-key (2,2),(4,) at g=5 | last check of those moments; <2 s |
| `test_the_enclosure_holds_the_two_key_quadrature` | SHRINK | rejected | - | <2 s; each cell an independent value check |
| `test_the_coefficients_sum_to_the_parseval_totals_from_below` | RELAX? | rejected | none | the convergence gap is the only check the distinct-key block weights are not dropped |
| `test_root_brackets_on_equal_and_two_key_rows` | DELETE | rejected | none | only containment check of the root enclosure (soundness); cheap |
| `test_eight_unit_logits_read_the_root_after_bracketing` | DELETE | rejected | none | only check member_moments.root reads the enclosure; cheap |
| `test_peaked_root_uses_the_higher_degree_bracket` | DELETE | applied | test_root_brackets (containment); plant tensor_engine.primitives.feature_softmax:_root | asserted only 0<low<high and width on a private predictor (~40 s) |
| `test_a_root_the_polynomials_cannot_resolve_is_refused` | DELETE | applied | plant tensor_engine.primitives.feature_softmax:_root | planted: checked() no longer refuses, surviving plant failed: yes (~47 s) |

## tests/test_frontend_cases_maps.py
| test | verdict | applied / rejected / gone | surviving check | reason |
|---|---|---|---|---|
| `test_a_clamp_to_a_nonzero_bound_is_refused` | SHRINK | rejected | - | no survivor covers a dropped form x backend pair; cheap |
| `test_a_traced_clamp_is_torch_s_at_every_value_of_its_dtype` | DELETE | applied | test_a_clamp_input_at_its_bound_keeps_torch_s_gradient; test_a_map_has_the_rules_of_the_composition_it_equals (trace graph check) | compared torch with torch, never called the engine |

## tests/test_defn_leaves.py
| test | verdict | applied / rejected / gone | surviving check | reason |
|---|---|---|---|---|
| `test_pointwise_coefficients` | SHRINK | rejected | - | native=False is the only check of the no-core coefficients per form |
| `test_shared_subexpressions_evaluate_once_per_graph_instruction` | RELAX? | rejected | - | exact count is once-per-instruction, the semantic claim |
| `test_nested_actions_get_separate_change_environments` | RELAX? | rejected | - | 20 emissions is the semantic multiplicity |
| `test_hand_replay_has_one_register_per_shared_instruction` | RELAX? | applied | same test: linear register bound + changed-leaf inequality | register numbering/layout pin dropped |

## tests/test_measurable_breakit.py
| test | verdict | applied / rejected / gone | surviving check | reason |
|---|---|---|---|---|
| `test_a_positive_floor_plus_a_growing_relu_keeps_spread_routing_stated` | SHRINK | applied | same test: SPREAD_ROUTING required directly (ADAM) | stricter: removes the "or it holds" escape and the sampled study; one optimizer |
| `test_a_sigmoid_of_unbounded_logits_keeps_spread_routing_stated` | SHRINK | applied | same test: SPREAD_ROUTING required directly (ADAM) | stricter: removes the "or it holds" escape and the sampled study; one optimizer |

## tests/test_backward_scale.py
| test | verdict | applied / rejected / gone | surviving check | reason |
|---|---|---|---|---|
| `test_a_use_once_before_token_separable_ops_is_certified_per_token_at_init` | RELAX? | rejected | - | sentence carries the numeric eps/band the user reads; no time saved |
| `test_the_family_eps_bounds_the_claims_eps_at_every_larger_build` | SHRINK | rejected | - | milliseconds; each boundary distinct |
| `test_a_batch_family_axis_is_a_stated_premise_not_a_refusal` | RELAX? | rejected | - | no time saved |
| `test_the_scale_is_kept_where_certified_and_lost_where_the_budget_is_exceeded` | DELETE | applied | test_a_square_source_within_its_query_budget..., test_a_source_past_or_without_its_query_budget..., test_certified_trained_gradients_conform_on_graphmodel | NumPy illustration of P60b, engine reads only the budget |

## tests/test_claims_rates_general.py
| test | verdict | applied / rejected / gone | surviving check | reason |
|---|---|---|---|---|
| `test_quoted_magnitudes_are_the_evaluator_values` | RELAX? | rejected | - | already compares only to the quoted precision |
| `test_slope_band_excludes_other_decays` | DELETE | applied | Lean proofs netsor_master_rate(_witness) / netsor_mlp_t_steps_rate_witness | Monte Carlo of Lean-proved claims no engine rule reads |
| `test_witness_z2_mean_tends_to_one_at_rate_n_minus_half` | DELETE | applied | Lean proofs netsor_master_rate(_witness) / netsor_mlp_t_steps_rate_witness | Monte Carlo of Lean-proved claims no engine rule reads |
| `test_t1_training_witness_output_tends_to_3_eta_y_at_rate_n_minus_half` | DELETE | applied | Lean proofs netsor_master_rate(_witness) / netsor_mlp_t_steps_rate_witness | Monte Carlo of Lean-proved claims no engine rule reads |

## tests/test_onset_step_breakit.py
| test | verdict | applied / rejected / gone | surviving check | reason |
|---|---|---|---|---|
| `test_compounding_flush_reading_an_alignment_resting_gradient_states_it` | DELETE | rejected | none for compounding.exponents carrying TRAINED_ALIGNMENT | kept the premise asserts (only check); dropped just the executed illustration |
| `test_precision_range_rows_cover_the_runs_peak_gradient` | SHRINK | applied | same test: peak == 1/2 exactly and in stored rows | seed slope fit dropped |
| `test_a_gradient_coupled_l2_keeps_the_alignment_its_decay_reads` | SHRINK | applied | same test: exact q/k set in param_stated and rules | executed comparison dropped |

## tests/test_tp_trained_reader.py
| test | verdict | applied / rejected / gone | surviving check | reason |
|---|---|---|---|---|

## tests/test_measure_signals_batched.py
| test | verdict | applied / rejected / gone | surviving check | reason |
|---|---|---|---|---|
| `test_each_seed_of_the_batch_is_the_single_seed_pass` | SHRINK | applied | same test at T4/unmasked/head32 iid, T4/T4_w32/causal skewed_targets | width grid T8/T16 cases dropped; seeds unchanged |

## tests/test_rulecheck.py
| test | verdict | applied / rejected / gone | surviving check | reason |
|---|---|---|---|---|
| `test_backward_linear_soundness_tracks_model_positions_and_routing` | RELAX? | rejected | - | a semantic replacement would be a new test; no time saved |

## tests/test_depth_read_moment.py
| test | verdict | applied / rejected / gone | surviving check | reason |
|---|---|---|---|---|
| `test_the_gram_share_is_the_gradients_second_moment_over_an_isotropic_gradient` | DELETE | applied | test_two_equal_sources_see_their_closed_form (checks the gram_share reference) | test-local algebra only |
| `test_the_share_follows_its_one_over_n_expansion` | SHRINK | rejected | - | cheap; three distinct source shapes |
| `test_the_share_matches_sampled_keys` | SHRINK | applied | test_unequal_sources_match_their_high_precision_values | kept the 17-source overcomplete case, same draws and band |

## tests/test_contract_execution.py
| test | verdict | applied / rejected / gone | surviving check | reason |
|---|---|---|---|---|
| `test_calculus_transfer_derives_for_the_descriptor_it_runs` | DELETE | applied | test_param_groups_carry_their_rules_contract and the refusal tests | audit of experiments/ code |

## tests/test_rulecheck_differential_attributes_helpers_b.py
| test | verdict | applied / rejected / gone | surviving check | reason |
|---|---|---|---|---|

## tests/test_claims_depth_ray.py
| test | verdict | applied / rejected / gone | surviving check | reason |
|---|---|---|---|---|
| `test_claim_registered` | DELETE | applied | tests/test_claims.py generated-file currency; test_engine_sgd_exponents reads the claim | registry object identity |

## tests/test_defn_canonical.py
| test | verdict | applied / rejected / gone | surviving check | reason |
|---|---|---|---|---|
| `test_shared_diamond_and_zero_slope` | RELAX? | rejected | - | identity is the check of linear sharing |

## tests/test_claims_update_actions.py
| test | verdict | applied / rejected / gone | surviving check | reason |
|---|---|---|---|---|
| `test_claims_statements` | RELAX? | rejected | - | the names are the statement linkage; no time saved |
| `test_adam_sharp_bound_and_the_duration_finding` | DELETE | applied | Lean Rules.Actions.AdamActionsStatement; test_adam_lion_sgd_directions_are_executed; test_adam_lion_steps_satisfy_the_bound | test-local formulas |
| `test_bounded_matrix_action` | DELETE | applied | Lean claim bounded_matrix_action | NumPy illustration, no engine call |
| `test_worst_case_is_attained_by_an_aligned_input` | DELETE | applied | test_adam_lion_steps_satisfy_the_bound (ratio >= 0.99 on EngineOptimizer) | constructed example |
| `test_muon_operator_norm_every_input` | SHRINK | rejected | - | kept whole: the loop covers distinct shapes/steps/eps |
| `test_muon_flat_spectrum_is_attained_in_the_band` | DELETE | applied | test_muon_operator_norm_every_input, test_muon_steps_satisfy_the_bound_and_attain_it, test_claims_updates::test_newton_schulz_band_holds_for_the_scalar_quintic | same band on random/rank-one inputs |
| `test_adam_lion_steps_satisfy_the_bound` | SHRINK | rejected | - | small executed checks; negligible time |
| `test_muon_steps_satisfy_the_bound_and_attain_it` | SHRINK | rejected | - | small executed checks; negligible time |
| `test_sgd_steps_satisfy_the_gradient_scale_bound` | SHRINK | rejected | - | small executed checks; negligible time |
| `test_sign_row_action_against_the_gaussian_sign_model` | DELETE | applied | test_claims_updates::test_sign_claim_matches_rule; Lean sign_row_action claims | Monte Carlo of a Lean-proved claim no rule reads |
| `test_sign_gaussian_model_is_a_case_of_the_coherence_lemma` | DELETE | applied | test_claims_updates::test_sign_claim_matches_rule; Lean sign_row_action claims | Monte Carlo of a Lean-proved claim no rule reads |
| `test_sign_gain_is_below_the_worst_case_exactly_when_positions_grow` | DELETE | applied | test_claims_updates::test_sign_limits, test_sign_claim_matches_rule | same growing/fixed position distinction |
| `test_update_gains_cover` | DELETE | applied | test_claims_updates::{test_flat_claim_matches_rule, test_aligned_claim_matches_rule, test_sign_claim_matches_rule, test_flat_rule_with_a_rank_cap, test_flat_rule_uses_its_claim} | weaker set containment |

## tests/test_stated_hypotheses.py
| test | verdict | applied / rejected / gone | surviving check | reason |
|---|---|---|---|---|
| `test_comparable_contributions_are_sufficient_only` | RELAX? | rejected | - | the prose is the stated assumption; no time saved |
| `test_band_criterion_is_labelled_unformalised_and_unverified` | RELAX? | rejected | - | the prose is the stated assumption; no time saved |

## tests/test_learning_rate_transfer_zero_readout.py
| test | verdict | applied / rejected / gone | surviving check | reason |
|---|---|---|---|---|
| `test_executed_loss_ignores_hidden_lr_exponent` | SHRINK | applied | same test at seed 0, both matrices and shifts | one rule repeated over seeds |

## tests/test_lean_differential.py
| test | verdict | applied / rejected / gone | surviving check | reason |
|---|---|---|---|---|

## tests/test_tp_claim_bridge.py
| test | verdict | applied / rejected / gone | surviving check | reason |
|---|---|---|---|---|
| `test_unbridged_mathematics_inventory_covers_audited_rules` | RELAX? | applied | same test (sorted lists) | order pin |

## tests/test_claims_precision.py
| test | verdict | applied / rejected / gone | surviving check | reason |
|---|---|---|---|---|

## tests/test_post_filter_descriptor.py
| test | verdict | applied / rejected / gone | surviving check | reason |
|---|---|---|---|---|
| `test_graft_execute_matches_component_formula_with_shared_damping` | DELETE | applied | test_graft_of_differently_damped_parts_runs_both_on_the_one_eps + the two zero cases | identical components reduce to the update itself |

## tests/test_claims_programs.py
| test | verdict | applied / rejected / gone | surviving check | reason |
|---|---|---|---|---|
| `test_tsteps_program_is_sgd` | DELETE | rejected | Lean netsor_mlp_t_steps_executed | whole-file deletion needs edits outside scope (file_times/file_memory rows, tests/tp_helpers.py, claims used_by prose); lead may apply (7.5 s) |

## tests/test_claims_readouts.py
| test | verdict | applied / rejected / gone | surviving check | reason |
|---|---|---|---|---|
| `test_aligned_change_grows_like_d_to_the_half_minus_a` | DELETE | rejected | test_claims_updates::test_aligned_claim_matches_rule / test_independent_claim_matches_rule | sound, but empties the file: needs rows removed from file_times/file_memory.json (forbidden); lead may apply (7 s) |
| `test_unaligned_update_is_not_order_one_at_the_aligned_exponent` | DELETE | rejected | test_claims_updates::test_aligned_claim_matches_rule / test_independent_claim_matches_rule | sound, but empties the file: needs rows removed from file_times/file_memory.json (forbidden); lead may apply (7 s) |

## tests/test_input_set.py
| test | verdict | applied / rejected / gone | surviving check | reason |
|---|---|---|---|---|

## tests/test_role_gates.py
| test | verdict | applied / rejected / gone | surviving check | reason |
|---|---|---|---|---|

## tests/test_claims_updates.py
| test | verdict | applied / rejected / gone | surviving check | reason |
|---|---|---|---|---|
| `test_flat_claim_matches_rule` | SHRINK | rejected | - | pure Mono/polynomial arithmetic, milliseconds; shrinking saves nothing |
| `test_flat_claim_rank_cap_reading` | SHRINK | rejected | - | pure Mono/polynomial arithmetic, milliseconds; shrinking saves nothing |
| `test_flat_rule_with_a_rank_cap` | SHRINK | rejected | - | pure Mono/polynomial arithmetic, milliseconds; shrinking saves nothing |
| `test_independent_claim_matches_rule` | SHRINK | rejected | - | pure Mono/polynomial arithmetic, milliseconds; shrinking saves nothing |
| `test_sign_claim_matches_rule` | SHRINK | rejected | - | pure Mono/polynomial arithmetic, milliseconds; shrinking saves nothing |
| `test_aligned_claim_matches_rule` | SHRINK | rejected | - | pure Mono/polynomial arithmetic, milliseconds; shrinking saves nothing |
| `test_newton_schulz_band_holds_for_the_scalar_quintic` | SHRINK | rejected | - | pure Mono/polynomial arithmetic, milliseconds; shrinking saves nothing |

## tests/test_release_tree.py
| test | verdict | applied / rejected / gone | surviving check | reason |
|---|---|---|---|---|
| `test_repository_paths_reads_literals_and_joins` | DELETE | applied | none needed (helper local to this test, deleted with it) | test of test-only code |

Files with no DELETE/SHRINK/RELAX? verdict (unchanged): test_tp_trained_reader, test_rulecheck_differential_attributes_helpers_b, test_lean_differential, test_claims_precision, test_input_set, test_role_gates

## Pre-existing failures found (not caused by these edits)
- tests/test_hdit.py::test_four_axis_mid_stack_is_sized_by_its_trained_stream: fails at `d.joint_optimality_unchecked == []` (HELD "crossed fan's init held": merge.proj.weight violates O(1) change per step). Not in tests/known_reds.txt. Not checked against master.
- tests/test_release_tree.py::test_every_file_of_head_is_listed_or_excluded: 35 HEAD files (formal/...) unreviewed by the release manifest.

## Pytest runs (4 shared cores; lines verbatim)
run2: `python -m pytest tests/test_{backward_scale,onset_step_breakit,measurable_breakit,claims_update_actions,depth_read_moment,contract_execution,claims_depth_ray,release_tree,post_filter_descriptor,learning_rate_transfer_zero_readout,tp_claim_bridge,defn_leaves,claims_rates_general,measure_signals_batched,frontend_cases_maps,frontend_cases_split,qwen_flash_next}.py -q -p no:cacheprovider --durations=30`
`2 failed, 437 passed, 8 warnings in 900.65s (0:15:00)` (release_tree above; hand_replay, then fixed and rerun below)
run3: `python -m pytest tests/test_{identity_streams,depth_coherence,softmax_moments,delta_mixers_gate}.py tests/test_plants.py -k "identity_streams or depth_coherence or softmax_moments or delta_mixers or feature_softmax:_root" -q`
`95 passed, 1602 deselected, 3 warnings in 533.71s (0:08:53)`
run4: `python -m pytest tests/test_hdit.py tests/test_defn_leaves.py -k "diagnostic or hand_replay" -q`
`3 passed, 110 deselected in 20.57s`
hdit (before the ordinal relax): `-k "not eps and not random_gates"` -> `1 failed, 7 passed, 4 deselected in 615.66s (0:10:15)` (four_axis). eps/random-gate cells untouched and not run.

## Files changed

- tests/test_hdit.py
- tests/test_identity_streams.py
- tests/test_depth_coherence.py
- tests/test_qwen_flash_next.py
- tests/test_delta_mixers_gate.py
- tests/test_softmax_moments.py
- tests/test_frontend_cases_maps.py
- tests/test_defn_leaves.py
- tests/test_measurable_breakit.py
- tests/test_backward_scale.py
- tests/test_claims_rates_general.py
- tests/test_onset_step_breakit.py
- tests/test_measure_signals_batched.py
- tests/test_depth_read_moment.py
- tests/test_contract_execution.py
- tests/test_claims_depth_ray.py
- tests/test_claims_update_actions.py
- tests/test_learning_rate_transfer_zero_readout.py
- tests/test_tp_claim_bridge.py
- tests/test_post_filter_descriptor.py
- tests/test_release_tree.py

## Counts (applied / rejected / gone)
- test_hdit: 2 / 8 / 3
- test_pool_shared_gram: 0 / 7 / 4
- test_channel_law_breakit: 0 / 0 / 3
- test_identity_streams: 1 / 4 / 0
- test_depth_coherence: 2 / 0 / 0
- test_frontend_cases_split: 0 / 1 / 0
- test_qwen_flash_next: 1 / 2 / 0
- test_delta_mixers_gate: 1 / 2 / 0
- test_softmax_moments: 2 / 5 / 0
- test_frontend_cases_maps: 1 / 1 / 0
- test_defn_leaves: 1 / 3 / 0
- test_measurable_breakit: 2 / 0 / 0
- test_backward_scale: 1 / 3 / 0
- test_claims_rates_general: 3 / 1 / 0
- test_onset_step_breakit: 2 / 1 / 0
- test_measure_signals_batched: 1 / 0 / 0
- test_rulecheck: 0 / 1 / 0
- test_depth_read_moment: 2 / 1 / 0
- test_contract_execution: 1 / 0 / 0
- test_claims_depth_ray: 1 / 0 / 0
- test_defn_canonical: 0 / 1 / 0
- test_claims_update_actions: 8 / 5 / 0
- test_stated_hypotheses: 0 / 2 / 0
- test_learning_rate_transfer_zero_readout: 1 / 0 / 0
- test_tp_claim_bridge: 1 / 0 / 0
- test_post_filter_descriptor: 1 / 0 / 0
- test_claims_programs: 0 / 1 / 0
- test_claims_readouts: 0 / 2 / 0
- test_claims_updates: 0 / 7 / 0
- test_release_tree: 1 / 0 / 0

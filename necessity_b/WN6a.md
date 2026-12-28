# WN6a report (N6 slice: frontend files)

## tests/test_frontend.py

| test | verdict | applied / rejected / gone | surviving check | reason |
|---|---|---|---|---|
| test_generated_position_comparison_is_an_exact_fixed_table | DELETE | rejected | - | named survivor consumes the comparison as a mask, this one multiplies it into scores |
| test_unbind_last_feature_axis_executes_exactly | SHRINK | rejected | - | cheap (<2 s for all cases): saving not worth it; survivor claim not verified |
| test_split_of_a_batch_feature_input_traces_at_coincident_batch_sizes | SHRINK | rejected | - | each op x piece count x coincident size is its own size-match confusion; no survivor |
| test_unbind_varying_selection_is_rejected | SHRINK | rejected | - | cheap (<2 s for all cases): saving not worth it; survivor claim not verified |
| test_tuple_slice_varying_arguments_are_rejected | SHRINK | rejected | - | cheap (<2 s for all cases): saving not worth it; survivor claim not verified |
| test_unbind_of_a_growing_axis_is_refused | SHRINK | rejected | - | cheap (<2 s for all cases): saving not worth it; survivor claim not verified |
| test_growing_position_selection_is_rejected | SHRINK | rejected | - | cheap (<2 s for all cases): saving not worth it; survivor claim not verified |
| test_normalised_integer_ids_are_rejected | DELETE | rejected | - | cheap (<2 s for all cases): saving not worth it; survivor claim not verified |
| test_keyword_runtime_id_comparison_is_rejected | SHRINK | rejected | - | cheap (<2 s for all cases): saving not worth it; survivor claim not verified |
| test_eval_batch_norm_rejects_eps_that_differs_between_builds | DELETE | rejected | - | cheap (<2 s for all cases): saving not worth it; survivor claim not verified |
| test_frontend_sets_hard_parameter_uses_from_batch_and_positions | SHRINK | rejected | - | cheap (<2 s for all cases): saving not worth it; survivor claim not verified |
| test_a_functional_norm_bias_counts_its_own_uses_with_or_without_a_gain | SHRINK | rejected | - | cheap (<2 s for all cases): saving not worth it; survivor claim not verified |
| test_grouped_linear_hard_uses_follow_batch_and_positions | SHRINK | rejected | - | cheap (<2 s for all cases): saving not worth it; survivor claim not verified |
| test_functional_layer_norm_and_position_selection_execute_exactly | SHRINK | rejected | - | cheap (<2 s for all cases): saving not worth it; survivor claim not verified |
| test_multihead_attention_need_weights_false | SHRINK | rejected | - | fails on the unmodified tree (baseline); not touched |
| test_multihead_cross_attention_returns_per_head_weights | SHRINK | rejected | - | ~8 s (contended): distinct parameter cases / named survivor not verified to assert the same |
| test_multihead_attention_appended_key_value_positions_execute | SHRINK | rejected | - | ~12 s (contended): distinct parameter cases / named survivor not verified to assert the same |
| test_multihead_attention_rejects_mask_with_appended_positions | SHRINK | rejected | - | cheap (<2 s for all cases): saving not worth it; survivor claim not verified |
| test_multihead_attention_separate_projections_execute_with_packed_bias | SHRINK | rejected | - | ~3 s (contended): distinct parameter cases / named survivor not verified to assert the same |
| test_graph_check_detects_a_wrong_executor_output | DELETE | applied (deleted) | test_plants.py via plants/frontend.py::_doubled_executor | identical fault and model |
| test_graph_check_detects_forward_corruption_in_small_output_entries | SHRINK | applied (1e-10 only) | test_frontend.py::same test | relative budget: an absolute tolerance that passes at 1e-8 passes at 1e-10 |
| test_graph_check_detects_gradient_corruption_for_large_outputs | SHRINK | applied (dropped ("all",1e-4); shapes kept) | test_frontend.py::same test ("all",1e-10) | same shape, strictly smaller entries |
| test_graph_check_detects_corruption_in_small_gradient_columns | SHRINK | applied (1e-10 only) | test_frontend.py::same test | same dominance |
| test_graph_check_detects_scalar_gain_gradient_corruption | SHRINK | applied (1e-10 only) | test_frontend.py::same test | same dominance |
| test_scalar_lerp_executes_with_outputs_gradients_and_generated_group | SHRINK | rejected | - | cheap (<2 s for all cases): saving not worth it; survivor claim not verified |
| test_scalar_lerp_trace_check_detects_corrupt_parameter_gradient | DELETE | applied (deleted) | plants/frontend.py::_bent_gradient + test_graph_check_detects_scalar_gain_gradient_corruption | generic parameter-gradient comparison |
| test_parameter_maps_on_unsupported_parameter_kinds_are_rejected | DELETE | rejected | - | cheap (<2 s for all cases): saving not worth it; survivor claim not verified |
| test_parameter_map_changes_predicted_gain_value_and_gradient_law | SHRINK | rejected | - | cheap (<2 s for all cases): saving not worth it; survivor claim not verified |
| test_mapped_norm_and_default_epsilon_use_execution_initialization_and_dtype | SHRINK | rejected | - | cheap (<2 s for all cases): saving not worth it; survivor claim not verified |
| test_dead_graph_branch_ending_in_a_norm_leaves_the_live_derivation_unchanged | SHRINK | rejected | - | optimizer is read by the derivation; dropped pairs have no survivor |
| test_dead_traced_head_ending_in_a_norm_leaves_the_live_derivation_unchanged | SHRINK | rejected | - | cheap (<2 s for all cases): saving not worth it; survivor claim not verified |
| test_parameter_operations_are_classified_structurally | SHRINK | rejected | - | cheap (<2 s for all cases): saving not worth it; survivor claim not verified |
| test_indexed_parameter_row_executes_exactly | DELETE | rejected | - | cheap (<2 s for all cases): saving not worth it; survivor claim not verified |
| test_negative_indexed_parameter_row_executes_exactly_at_scaled_width | SHRINK | rejected | - | cheap (<2 s for all cases): saving not worth it; survivor claim not verified |
| test_parameter_slice_rejects_build_dependent_literal_bound | DELETE | rejected | - | cheap (<2 s for all cases): saving not worth it; survivor claim not verified |
| test_rectangular_transposed_parameter_view_preserves_semantic_fans_and_optimizer_side | SHRINK | rejected | - | cheap (<2 s for all cases): saving not worth it; survivor claim not verified |
| test_linear_through_a_layout_view_traces_as_the_stored_transposed_weight | SHRINK | rejected | - | ~2 s (contended): distinct parameter cases / named survivor not verified to assert the same |
| test_a_stack_node_before_its_stream_input_is_refused | DELETE | rejected | - | cheap (<2 s for all cases): saving not worth it; survivor claim not verified |
| test_a_multiplier_marker_is_one_derived_factor_however_it_is_called | SHRINK | rejected | - | cheap (<2 s for all cases): saving not worth it; survivor claim not verified |
| test_rectangular_reshape_parameter_view_rejects_lost_matrix_lineage | SHRINK | rejected | - | cheap (<2 s for all cases): saving not worth it; survivor claim not verified |
| test_parameter_selector_must_scale_structurally | DELETE | rejected | - | cheap (<2 s for all cases): saving not worth it; survivor claim not verified |
| test_value_maps_after_noncontiguous_parameter_views | SHRINK | rejected | - | cheap (<2 s for all cases): saving not worth it; survivor claim not verified |
| test_low_precision_regular_parameter_maps_are_probed_robustly | SHRINK | rejected | - | cheap (<2 s for all cases): saving not worth it; survivor claim not verified |
| test_random_low_precision_parameter_casts_pass_through | SHRINK | rejected | - | cheap (<2 s for all cases): saving not worth it; survivor claim not verified |
| test_dtype_changing_noncasts_are_rejected | SHRINK | rejected | - | cheap (<2 s for all cases): saving not worth it; survivor claim not verified |
| test_non_elementwise_or_singular_parameter_operations_are_rejected | SHRINK | rejected | - | cheap (<2 s for all cases): saving not worth it; survivor claim not verified |
| test_cast_probing_preserves_buffers_and_recorded_values | SHRINK | rejected | - | cheap (<2 s for all cases): saving not worth it; survivor claim not verified |
| test_trailing_norm_executes_over_features_with_implicit_ir_positions | SHRINK | rejected | - | cheap (<2 s for all cases): saving not worth it; survivor claim not verified |
| test_normalize_rejects_what_it_cannot_state | SHRINK | rejected | - | cheap (<2 s for all cases): saving not worth it; survivor claim not verified |
| test_step_constants_refuse_an_input_with_several_position_axes | SHRINK | rejected | - | cheap (<2 s for all cases): saving not worth it; survivor claim not verified |
| test_mlp_is_mup | DELETE | rejected | - | cheap (<2 s for all cases): saving not worth it; survivor claim not verified |
| test_cnn_channel_normalization_and_pooling_execute | SHRINK | rejected | - | ~2 s (contended): distinct parameter cases / named survivor not verified to assert the same |
| test_depthwise_separable_cnn_pooling_executes | SHRINK | rejected | - | ~2 s (contended): distinct parameter cases / named survivor not verified to assert the same |
| test_grouped_convolution_optimizer_matches_independent_member_updates | SHRINK | rejected | - | dropped pairs of descriptor x member shape have no other check |
| test_hand_built_grouped_convolution_requires_spatial_attributes | DELETE | rejected | - | cheap (<2 s for all cases): saving not worth it; survivor claim not verified |
| test_spatial_pooling_graph_model_matches_values_and_gradients | SHRINK | rejected | - | each pool has its own module-vs-functional parity assertion |
| test_pooled_grid_heads_trace | SHRINK | rejected | - | cheap (<2 s for all cases): saving not worth it; survivor claim not verified |
| test_spatial_pooling_rejects_invalid_layout_and_growing_axes | SHRINK | rejected | - | cheap (<2 s for all cases): saving not worth it; survivor claim not verified |
| test_adaptive_pooling_rejects_growing_output_with_fixed_input | SHRINK | rejected | - | cheap (<2 s for all cases): saving not worth it; survivor claim not verified |
| test_spatial_pooling_rejects_growing_windows_and_position_reduce_records_inferred_count | SHRINK | rejected | - | cheap (<2 s for all cases): saving not worth it; survivor claim not verified |
| test_flattening_position_axes_gives_one_position_axis | SHRINK | applied (vit_rules also returns the derivation; widths unchanged) | test_frontend.py::same test | shrinking widths saves nothing (measured) |
| test_flattened_vit_executes_at_a_second_image_size | SHRINK | applied (reuses cached vit_rules trace) | test_frontend.py::same test | identical trace call |
| test_a_parameter_added_is_a_position_table_or_a_bias | SHRINK | applied (call signature only (cached vit_rules)) | test_frontend.py::same test | width shrink saves nothing (measured) |
| test_a_cls_token_is_an_embedding_of_one_constant_id | SHRINK | applied (reuses cached derivation) | test_frontend.py::same test | same graph |
| test_token_mixing_is_refused_with_a_clear_error | DELETE | applied (deleted) | test_frontend_cases_misc.py::test_token_mixing_is_refused_as_token_mixing_in_every_spelling | linear and matmul forms, asserts the full message |
| test_tied_head_gets_derived_multiplier | DELETE | rejected | - | test_codegen compares generated setup to the derived rules, not the exponents asserted here (wte lr/eps) |
| test_tied_head_without_multiplier_uses_final_norm_instead | SHRINK | rejected | - | no named survivor asserts ln_f init -1 on the traced tied GPT |
| test_sqrt_d_attention_with_growing_head_dim_shrinks_q_and_k | SHRINK | applied (GPT n_layer=1 (widths kept)) | test_frontend.py::same test | the second identical block is not read by the claim |
| test_sdpa_enable_gqa_executes_and_matches_explicit_repeat_interleave | SHRINK | applied (widths (256,512) -> (32,64); both head pairs kept) | test_frontend.py::same test | fused vs written-out rule equality is width-independent |
| test_gqa_head_validation_rejects_nondivisible_counts | DELETE | applied (deleted) | test_plants.py frontend:_validate_gqa_heads guard + test_sdpa_enable_gqa_rejects_nondivisible_heads_with_named_error | same inputs (6,4); message asserted end to end |
| test_depth_stacks_found_by_building_two_depths | SHRINK | applied (dropped the depth (2,3) refusal) | test_frontend_cases_stacks.py::test_a_base_build_holding_only_the_first_block_is_refused_with_how_the_axis_counts | same raise (base value not 1), asserted with its message |
| test_setup_refuses_a_model_not_built_at_its_scale | SHRINK | rejected | - | cheap (<2 s for all cases): saving not worth it; survivor claim not verified |
| test_setup_checks_a_mapped_parameter_at_its_stored_shape | SHRINK | rejected | - | cheap (<2 s for all cases): saving not worth it; survivor claim not verified |
| test_setup_accepts_the_frozen_zero_the_trace_leaves_out | SHRINK | rejected | - | cheap (<2 s for all cases): saving not worth it; survivor claim not verified |
| test_setup_compares_each_dim_not_the_entries | SHRINK | rejected | - | cheap (<2 s for all cases): saving not worth it; survivor claim not verified |
| test_setup_refuses_a_weight_stored_the_other_way_round | SHRINK | rejected | - | cheap (<2 s for all cases): saving not worth it; survivor claim not verified |
| test_setup_accepts_a_hidden_width_the_builder_floors | SHRINK | rejected | - | cheap (<2 s for all cases): saving not worth it; survivor claim not verified |
| test_setup_accepts_a_hidden_width_floored_at_the_base_too | SHRINK | rejected | - | cheap (<2 s for all cases): saving not worth it; survivor claim not verified |
| test_setup_checks_convolution_storage_per_dim | SHRINK | applied (all 3 kept, one cached trace) | test_frontend.py::same test | identical trace |
| test_orthogonal_init_follows_the_convolution_size_the_model_was_built_with | SHRINK | applied (trace cached; all 3 widths kept) | test_frontend.py::same test | 64/130 are floored mismatches too, so the report's width=100-only is wrong |
| test_setup_checks_grouped_convolution_channels_through_the_merged_storage | SHRINK | applied (all 3 kept, one cached trace) | test_frontend.py::same test | identical trace |
| test_setup_checks_a_scaling_dim_whose_base_size_is_one | SHRINK | rejected | - | cheap (<2 s for all cases): saving not worth it; survivor claim not verified |
| test_orthogonal_init_follows_the_size_the_model_was_built_with | SHRINK | rejected | - | cheap (<2 s for all cases): saving not worth it; survivor claim not verified |
| test_setup_refuses_a_stack_depth_other_than_its_scale | SHRINK | applied (all 3 kept, reuse cached gpt_stacks()) | test_frontend.py::same test | identical trace and rules |
| test_inputs_carry_their_encoding | SHRINK | applied (cached gpt_rules) | test_frontend.py::same test | same trace; encodings do not read the objective |
| test_sdpa_softmax_mask_follows_is_causal_and_fixed_mask | SHRINK | applied (cached gpt_rules; HDiT replaced by a tiny unmasked SDPA) | test_frontend.py::same test | keeps the mask="none" assertion |
| test_fixed_attention_masks_execute_at_changed_extents | SHRINK | rejected | - | each dtype x frontend x visibility is its own mask-reading path; skips are free; no survivor |
| test_traced_attention_records_the_queries_that_see_each_key | SHRINK | rejected | - | ~11 s (contended): distinct parameter cases / named survivor not verified to assert the same |
| test_fixed_grid_queries_attend_fixed_gathered_keys | SHRINK | rejected | - | ~4 s (contended): distinct parameter cases / named survivor not verified to assert the same |
| test_attention_masks_reject_missing_rules_precisely | SHRINK | rejected | - | cheap (<2 s for all cases): saving not worth it; survivor claim not verified |
| test_runtime_attention_masks_reject_naming_their_input | SHRINK | rejected | - | cheap (<2 s for all cases): saving not worth it; survivor claim not verified |
| test_a_mask_reading_its_positions_only_is_certified | SHRINK | rejected | - | length 8 is the generic replay, length 3 the degenerate one: different paths |
| test_a_mask_reading_another_extent_refuses_naming_it | SHRINK | rejected | - | ~3 s (contended): distinct parameter cases / named survivor not verified to assert the same |
| test_runtime_inputs_mixed_into_a_raw_key_reject | SHRINK | rejected | - | cheap (<2 s for all cases): saving not worth it; survivor claim not verified |
| test_gather_with_index_tensors_rejects_precisely | DELETE | rejected | - | cheap (<2 s for all cases): saving not worth it; survivor claim not verified |
| test_rectangular_causal_attention_executes_with_shared_scaling_law | SHRINK | rejected | - | ~10 s (contended): distinct parameter cases / named survivor not verified to assert the same |
| test_causal_attention_traces_saturated_and_independently_scaled_rows | SHRINK | rejected | - | cheap (<2 s for all cases): saving not worth it; survivor claim not verified |
| test_window_attention_rejects_an_empty_late_query_row | DELETE | rejected | - | cheap (<2 s for all cases): saving not worth it; survivor claim not verified |
| test_traced_softmax_is_unmasked_and_added_masks_are_refused | DELETE | rejected | - | only test asserting both refusal messages (fixed-table softmax, non-finite table) |
| test_an_nn_softmax_module_without_a_dim_is_refused | DELETE | rejected | - | not exact: nn.Softmax() module spelling; the named survivor calls F.softmax only |
| test_a_constant_divided_by_a_tensor_is_not_a_scale | DELETE | rejected | - | cheap (<2 s for all cases): saving not worth it; survivor claim not verified |
| test_sin_is_a_bounded_activation_and_cos_a_shifted_sin | SHRINK | rejected | - | method and function spellings are different fx targets; no survivor |
| test_exp_abs_and_integer_powers_trace_through_their_rules | SHRINK | rejected | - | method and function spellings are different fx targets; no survivor |
| test_exp_states_a_bounded_range_only_where_the_graph_bounds_its_input | SHRINK | rejected | - | ~16 s (contended): distinct parameter cases / named survivor not verified to assert the same |
| test_exp_of_an_input_kept_nonpositive_reads_its_claims_there | SHRINK | rejected | - | ~7 s (contended): distinct parameter cases / named survivor not verified to assert the same |
| test_a_parameter_maps_sign_holds_at_every_parameter_value | SHRINK | rejected | - | cheap (<2 s for all cases): saving not worth it; survivor claim not verified |
| test_a_size_one_feature_axis_broadcasts_as_copies | SHRINK | rejected | - | MUON derivation is read by the claim; before-broadcast case has no survivor |
| test_exp_of_stacked_linear_maps_is_refused | SHRINK | rejected | - | cheap (<2 s for all cases): saving not worth it; survivor claim not verified |
| test_exp_of_a_linear_map_of_a_tanh_is_sub_gaussian_under_adam_and_sgd | DELETE | rejected | - | only tanh-bounded stacked case accepted (positive side of the stacked refusal) |
| test_powers_without_a_scale_rule_are_refused | SHRINK | rejected | - | cheap (<2 s for all cases): saving not worth it; survivor claim not verified |
| test_sqrt_of_a_floored_input_traces | SHRINK | rejected | - | ~4 s (contended): distinct parameter cases / named survivor not verified to assert the same |
| test_leaky_relu_traces_as_one_family | SHRINK | rejected | - | cheap (<2 s for all cases): saving not worth it; survivor claim not verified |
| test_leaky_relu_outside_its_claims_is_refused | SHRINK | rejected | - | cheap (<2 s for all cases): saving not worth it; survivor claim not verified |
| test_a_power_of_a_non_activation_is_refused_by_its_kind | DELETE | rejected | - | cheap (<2 s for all cases): saving not worth it; survivor claim not verified |
| test_literal_scalars_must_be_power_laws_of_the_size_and_keep_their_sign | SHRINK | rejected | - | cheap (<2 s for all cases): saving not worth it; survivor claim not verified |
| test_a_table_read_at_fixed_buckets_and_added_to_scores_is_a_score_bias | SHRINK | rejected | - | sdpa and lowest mask spellings have no survivor asserting their index table |
| test_score_bias_over_other_bucket_counts | SHRINK | applied (dropped (2,None)) | test_frontend.py::same test (4,None) | another fully read table |
| test_t5_relative_position_buckets_are_a_score_bias | SHRINK | applied (kept (True,8) and (False,2)) | test_frontend.py::same test | both bucketing branches, read and unread rows |
| test_score_bias_rows_must_not_scale | DELETE | rejected | - | cheap (<2 s for all cases): saving not worth it; survivor claim not verified |
| test_score_bias_near_misses_reject | SHRINK | rejected | - | plant-referenced ids; other cases are cheap and their messages are asserted here only |
| test_a_constant_times_the_residual_stream_is_refused | DELETE | rejected | - | cheap (<2 s for all cases): saving not worth it; survivor claim not verified |
| test_parameter_map_must_not_depend_on_a_scaling_axis | DELETE | rejected | - | cheap (<2 s for all cases): saving not worth it; survivor claim not verified |
| test_parameter_probe_rejects_buffer_maps_and_coupling | SHRINK | rejected | - | cheap (<2 s for all cases): saving not worth it; survivor claim not verified |
| test_declared_buffer_family_is_verified_against_the_recorded_table | SHRINK | rejected | - | cheap (<2 s for all cases): saving not worth it; survivor claim not verified |
| test_declared_family_keys_must_be_read_module_buffers | SHRINK | rejected | - | cheap (<2 s for all cases): saving not worth it; survivor claim not verified |
| test_family_that_cannot_sample_its_op_is_a_frontend_error | DELETE | rejected | - | cheap (<2 s for all cases): saving not worth it; survivor claim not verified |
| test_unsupported_tensor_tuple_producer_is_explicit | DELETE | rejected | - | cheap (<2 s for all cases): saving not worth it; survivor claim not verified |
| test_position_selection_still_rejects_when_combined_with_noncanonical_feature_selection | SHRINK | rejected | - | cheap (<2 s for all cases): saving not worth it; survivor claim not verified |
| test_position_slice_is_a_crop_and_other_selections_need_canonical_storage | SHRINK | rejected | - | cheap (<2 s for all cases): saving not worth it; survivor claim not verified |
| test_combined_selection_multiple_features_shapes_values_and_gradients | SHRINK | rejected | - | cheap (<2 s for all cases): saving not worth it; survivor claim not verified |
| test_functional_embedding_execution_options_check | SHRINK | rejected | - | cheap (<2 s for all cases): saving not worth it; survivor claim not verified |
| test_functional_linear_and_embedding_tied_weight_execute_in_both_orders | SHRINK | rejected | - | cheap (<2 s for all cases): saving not worth it; survivor claim not verified |
| test_transposed_convolution_rejects | SHRINK | rejected | - | cheap (<2 s for all cases): saving not worth it; survivor claim not verified |
| test_tensor_unfold_rejects_feature_axis_without_scaling_rule | DELETE | rejected | - | cheap (<2 s for all cases): saving not worth it; survivor claim not verified |
| test_conv2d_hard_uses_follow_strided_output_positions | SHRINK | applied (widths (4,8) only) | test_frontend.py::same test groups 1,2 | uses/positions rule does not read the width values |
| test_conv2d_nonzero_padding_modes_execute | DELETE | applied (deleted) | test_conformance.py::test_frontend_convolution_padding_mode_conformance | planted: engine pads zeros for reflect/replicate/circular, surviving check failed: yes (3/3) |
| test_conv2d_string_padding_executes | DELETE | applied (deleted) | test_frontend_reach.py::test_same_padded_convolution_is_live_at_its_executed_sizes | traces padding="same" with the default graph check |
| test_conv2d_position_flatten_transpose_executes | SHRINK | rejected | - | ~0.5 s; activation=False survivor not verified |
| test_width_dependent_table_computed_in_forward_is_rejected | DELETE | rejected | - | cheap (<2 s for all cases): saving not worth it; survivor claim not verified |
| test_semantically_unequal_repeated_blocks_are_rejected_without_check | DELETE | rejected | - | cheap (<2 s for all cases): saving not worth it; survivor claim not verified |
| test_sparse_embedding_rejects_scale_grad_by_freq | SHRINK | rejected | - | cheap (<2 s for all cases): saving not worth it; survivor claim not verified |
| test_module_embedding_rejects_options_varying_with_width | SHRINK | rejected | - | cheap (<2 s for all cases): saving not worth it; survivor claim not verified |
| test_combined_nanogpt_equivalent_corpus_matches_fx_and_export | SHRINK | applied (off-base check at depth 3 only (was 2 and 3)) | test_frontend.py::same test | depth 3 is the untraced depth, both fx and export |
| test_torchvision_vision_transformer_width_depth_corpus | SHRINK | applied (one off-base check (16,3) instead of 4) | test_frontend.py::same test | off base along both axes; trace check covers the base |
| test_non_token_layout_scalar_multiplication_executes_exactly | DELETE | rejected | - | cheap (<2 s for all cases): saving not worth it; survivor claim not verified |
| test_equal_shape_width_dependent_table_rejects_or_scales | SHRINK | rejected | - | cheap (<2 s for all cases): saving not worth it; survivor claim not verified |
| test_repeated_blocks_compare_executed_list_constants | SHRINK | rejected | - | cheap (<2 s for all cases): saving not worth it; survivor claim not verified |
| test_module_name_cannot_bypass_physical_layout_guard | SHRINK | rejected | - | cheap (<2 s for all cases): saving not worth it; survivor claim not verified |
| test_repeated_blocks_compare_nested_private_buffers | SHRINK | rejected | - | cheap (<2 s for all cases): saving not worth it; survivor claim not verified |
| test_spatial_positions_flatten_executes_and_canonicalizes | SHRINK | rejected | - | cheap (<2 s for all cases): saving not worth it; survivor claim not verified |
| test_repeated_blocks_reject_cross_block_parameter_sharing | SHRINK | rejected | - | cheap (<2 s for all cases): saving not worth it; survivor claim not verified |
| test_parallel_repeated_blocks_reject | DELETE | rejected | - | cheap (<2 s for all cases): saving not worth it; survivor claim not verified |
| test_fixed_table_products_execute_or_reject_reciprocal | SHRINK | rejected | - | cheap (<2 s for all cases): saving not worth it; survivor claim not verified |
| test_physical_permutation_rejects_unrepresented_order | SHRINK | rejected | - | cheap (<2 s for all cases): saving not worth it; survivor claim not verified |
| test_convolution_spatial_variation_reject | SHRINK | rejected | - | cheap (<2 s for all cases): saving not worth it; survivor claim not verified |
| test_position_selector_variation_reject | SHRINK | rejected | - | cheap (<2 s for all cases): saving not worth it; survivor claim not verified |
| test_functional_layer_norm_position_axes_reject | SHRINK | rejected | - | cheap (<2 s for all cases): saving not worth it; survivor claim not verified |
| test_channel_movedim_to_token_layout_executes | SHRINK | rejected | - | cheap (<2 s for all cases): saving not worth it; survivor claim not verified |
| test_repeated_stack_return_changes_reject | DELETE | rejected | - | cheap (<2 s for all cases): saving not worth it; survivor claim not verified |
| test_fixed_table_position_multiplier_executes | DELETE | rejected | - | cheap (<2 s for all cases): saving not worth it; survivor claim not verified |
| test_generated_embedding_position_inputs_execute | SHRINK | rejected | - | cheap (<2 s for all cases): saving not worth it; survivor claim not verified |
| test_golden_vit_position_reduce_executes_with_matching_values_and_gradients | DELETE | applied (reuses cached vit_rules trace) | test_frontend.py::same test | identical trace call |
| test_spatial_position_permutation_executes | SHRINK | rejected | - | cheap (<2 s for all cases): saving not worth it; survivor claim not verified |
| test_functional_layer_norm_trailing_axis_variation_reject | SHRINK | rejected | - | cheap (<2 s for all cases): saving not worth it; survivor claim not verified |
| test_attention_score_views_keep_canonical_pairwise_layout | SHRINK | rejected | - | cheap (<2 s for all cases): saving not worth it; survivor claim not verified |
| test_fixed_spatial_feature_position_interleave_executes | SHRINK | rejected | - | cheap (<2 s for all cases): saving not worth it; survivor claim not verified |
| test_physical_reshape_uses_permuted_batch_axis | SHRINK | rejected | - | cheap (<2 s for all cases): saving not worth it; survivor claim not verified |
| test_physical_reshape_keeps_runtime_position_through_convolution | DELETE | rejected | - | cheap (<2 s for all cases): saving not worth it; survivor claim not verified |
| test_physical_reshape_tracks_spatial_pool_extents | SHRINK | rejected | - | four different pools, each its own extent lineage |
| test_scalar_literal_rejects_runtime_extent_value | DELETE | rejected | - | cheap (<2 s for all cases): saving not worth it; survivor claim not verified |
| test_concat_dimension_must_match_exactly_across_builds | SHRINK | rejected | - | cheap (<2 s for all cases): saving not worth it; survivor claim not verified |
| test_rotary_negation_preserves_outputs_and_gradients | SHRINK | rejected | - | cheap (<2 s for all cases): saving not worth it; survivor claim not verified |
| test_fixed_multiplier_preserves_physical_broadcast | SHRINK | rejected | - | cheap (<2 s for all cases): saving not worth it; survivor claim not verified |
| test_functional_normalization_epsilon_variation_rejects | SHRINK | rejected | - | cheap (<2 s for all cases): saving not worth it; survivor claim not verified |
| test_affine_free_layer_norm_cancellation_check | SHRINK | rejected | - | cheap (<2 s for all cases): saving not worth it; survivor claim not verified |
| test_scalar_buffer_matrix_product_then_cat | DELETE | rejected | - | cheap (<2 s for all cases): saving not worth it; survivor claim not verified |
| test_scalar_buffer_unsqueeze_cat_reshape_outputs_and_gradients | SHRINK | rejected | - | cheap (<2 s for all cases): saving not worth it; survivor claim not verified |
| test_frontend_constructs_scalar_buffer_unsqueeze_layout_selection_composition | SHRINK | rejected | - | cheap (<2 s for all cases): saving not worth it; survivor claim not verified |
| test_physical_feature_broadcast_expansion_outputs_and_gradients | SHRINK | rejected | - | cheap (<2 s for all cases): saving not worth it; survivor claim not verified |
| test_table_after_metadata_transpose | SHRINK | rejected | - | cheap (<2 s for all cases): saving not worth it; survivor claim not verified |
| test_broadcast_expansion_dimensions_fans_outputs_and_gradients | SHRINK | rejected | - | cheap (<2 s for all cases): saving not worth it; survivor claim not verified |
| test_functional_linear_maps_only_last_feature_axis | SHRINK | rejected | - | cheap (<2 s for all cases): saving not worth it; survivor claim not verified |
| test_permutation_after_metadata_transpose_outputs_and_gradients | SHRINK | rejected | - | cheap (<2 s for all cases): saving not worth it; survivor claim not verified |
| test_batch_position_transpose_linear_outputs_and_gradients | SHRINK | rejected | - | cheap (<2 s for all cases): saving not worth it; survivor claim not verified |
| test_functional_pool_configuration_varies_rejects | SHRINK | rejected | - | cheap (<2 s for all cases): saving not worth it; survivor claim not verified |
| test_empty_mean_dimensions_fold_an_all_axis_reduction_into_the_objective | SHRINK | rejected | - | cheap (<2 s for all cases): saving not worth it; survivor claim not verified |
| test_mean_positional_keepdim_executes_native_shape | SHRINK | rejected | - | cheap (<2 s for all cases): saving not worth it; survivor claim not verified |
| test_mean_explicit_dtype_rejects | SHRINK | rejected | - | cheap (<2 s for all cases): saving not worth it; survivor claim not verified |
| test_unequal_rank_virtual_broadcast_rejects | SHRINK | rejected | - | cheap (<2 s for all cases): saving not worth it; survivor claim not verified |
| test_a_broadcast_of_samples_against_tokens_of_the_same_extent_rejects_by_role | SHRINK | rejected | - | cheap (<2 s for all cases): saving not worth it; survivor claim not verified |
| test_mean_cross_build_keepdim_rejects | SHRINK | rejected | - | cheap (<2 s for all cases): saving not worth it; survivor claim not verified |
| test_pool_config_rejects_positional_indices | DELETE | rejected | - | cheap (<2 s for all cases): saving not worth it; survivor claim not verified |
| test_pool_metadata_layout_shapes_values_input_gradients | SHRINK | rejected | - | cheap (<2 s for all cases): saving not worth it; survivor claim not verified |
| test_handlers_materialize_metadata_layout_or_reject | SHRINK | rejected | - | ~2 s (contended): distinct parameter cases / named survivor not verified to assert the same |
| test_handlers_materialize_metadata_only_layout_inserted_position_selection | SHRINK | rejected | - | cheap (<2 s for all cases): saving not worth it; survivor claim not verified |
| test_mean_layout_compositions_values_shapes_gradients | SHRINK | rejected | - | cheap (<2 s for all cases): saving not worth it; survivor claim not verified |
| test_getitem_none_combined_selection_values_shapes_gradients | SHRINK | rejected | - | cheap (<2 s for all cases): saving not worth it; survivor claim not verified |
| test_mean_sequential_singleton_reduction_executes | SHRINK | rejected | - | cheap (<2 s for all cases): saving not worth it; survivor claim not verified |
| test_mean_equal_shape_broadcast_layout_values_and_both_gradients | SHRINK | rejected | - | cheap (<2 s for all cases): saving not worth it; survivor claim not verified |
| test_cat_multiple_position_axes_records_physical_axis | SHRINK | rejected | - | cheap (<2 s for all cases): saving not worth it; survivor claim not verified |
| test_graph_pool_rejects_actual_growing_spatial_dimension | DELETE | rejected | - | cheap (<2 s for all cases): saving not worth it; survivor claim not verified |
| test_cat_single_position_axis_unequal_parts_values_and_gradient_order | SHRINK | rejected | - | cheap (<2 s for all cases): saving not worth it; survivor claim not verified |
| test_batch_position_transpose_values_shapes_input_gradients | SHRINK | rejected | - | cheap (<2 s for all cases): saving not worth it; survivor claim not verified |
| test_graph_position_reduce_fixed_feature_rejects_before_downstream_execution | SHRINK | rejected | - | cheap (<2 s for all cases): saving not worth it; survivor claim not verified |
| test_position_sum_executes_values_and_gradients | SHRINK | rejected | - | cheap (<2 s for all cases): saving not worth it; survivor claim not verified |
| test_reduction_missing_rules_reject_precisely | DELETE | rejected | - | cheap (<2 s for all cases): saving not worth it; survivor claim not verified |
| test_growing_maximum_is_rejected_without_a_stated_tail_law | DELETE | rejected | - | cheap (<2 s for all cases): saving not worth it; survivor claim not verified |
| test_pool_equal_fixed_feature_position_sizes_downstream | SHRINK | rejected | - | cheap (<2 s for all cases): saving not worth it; survivor claim not verified |
| test_mean_unsqueeze_repeat_shapes_values_input_gradients | SHRINK | rejected | - | cheap (<2 s for all cases): saving not worth it; survivor claim not verified |
| test_runtime_ids_reshape_view_before_embedding | SHRINK | rejected | - | cheap (<2 s for all cases): saving not worth it; survivor claim not verified |
| test_runtime_ids_reshape_noncanonical_embedding_rejects | SHRINK | rejected | - | cheap (<2 s for all cases): saving not worth it; survivor claim not verified |
| test_spatial_extent_transform_rejects_differing_literals | SHRINK | rejected | - | cheap (<2 s for all cases): saving not worth it; survivor claim not verified |
| test_spatial_extent_transform_accepts_same_literals_across_builds | DELETE | rejected | - | cheap (<2 s for all cases): saving not worth it; survivor claim not verified |
| test_spatial_interpolate_rejects_boolean_scale_factor | SHRINK | rejected | - | cheap (<2 s for all cases): saving not worth it; survivor claim not verified |
| test_spatial_pad_rejects_boolean_amount | DELETE | rejected | - | cheap (<2 s for all cases): saving not worth it; survivor claim not verified |
| test_axes_without_lineage_need_equal_traced_extents | DELETE | rejected | - | cheap (<2 s for all cases): saving not worth it; survivor claim not verified |
| test_multihead_attention_appended_zero_keys_have_first_step_constants | SHRINK | rejected | - | bias_k case is ~2 s; the cost is the first case's quadrature (not cuttable here) |
| test_traced_example_shape_sets_hyperp_hidden_lr_through_the_declared_uses | SHRINK | rejected | - | cheap (<2 s for all cases): saving not worth it; survivor claim not verified |
| test_trace_declares_positions_as_fixed | DELETE | applied (deleted) | test_frontend.py::test_frontend_sets_hard_parameter_uses_from_batch_and_positions | same assertion on a BTF linear |

## tests/test_generality_audit_frontend.py

| test | verdict | applied / rejected / gone | surviving check | reason |
|---|---|---|---|---|
| test_variation_traces_to_its_op | SHRINK | rejected | - | each variation is its own traced form (audit finding); no survivor named per case |
| test_softmax_module_traces_like_the_function | DELETE | applied (deleted (and its two _Body branches)) | test_frontend.py::test_an_nn_softmax_module_traces_as_the_softmax_at_its_dim | compares kinds, attrs and rule table: stronger |
| test_blocks_pair_by_structure_and_are_refused_by_attribute_name | SHRINK | rejected | - | the three cases pin refusal precedence (renamed vs different); cheap |
| test_a_stack_beside_other_children_of_its_container | SHRINK | rejected | - | root and container layouts are different discovery paths |
| test_one_key_head_copied_to_every_query_head | SHRINK | rejected | - | "broadcast" is SDPA implicit head broadcasting, no expand node: distinct path |
| test_copies_of_a_position_free_value_are_ambiguous | SHRINK | rejected | - | unsqueeze+expand is a distinct spelling; cheap |
| test_copies_to_a_runtime_position_extent_are_positions | SHRINK | rejected | - | three distinct spellings; cheap |
| test_unsupported_construct_is_a_frontend_error | SHRINK | rejected | - | already down to the two refusals with distinct messages |
| test_a_subtraction_in_a_depth_stack_lowers_as_the_addition_of_a_negation | SHRINK | rejected | - | interpolate lowering is a different path |
| test_tied_fixed_index_tables_are_one_parameter | SHRINK | rejected | - | tied=False is the clean case of the tie detection |
| test_a_grouped_weight_read_twice_is_one_parameter | SHRINK | rejected | - | tied=False is the clean case of the tie detection |
| test_parameter_sharing_that_changes_across_builds_is_refused | SHRINK | rejected | - | already two cases (tie at base, tie elsewhere), both needed |

## tests/test_frontend_cases_params.py

| test | verdict | applied / rejected / gone | surviving check | reason |
|---|---|---|---|---|
| test_a_weight_split_along_its_inputs_is_the_linear_on_the_concatenation | SHRINK | rejected | - | split / torch.split / chunk / tensor_split / empty-piece positions are distinct dispatch paths; no survivor |
| test_a_weight_piece_without_a_power_law_extent_is_refused | SHRINK | rejected | - | already two cases (empty piece, uneven chunks): different refusals |

Counts: test_frontend.py: applied 30, rejected 189, gone 0; test_generality_audit_frontend.py: applied 1, rejected 11, gone 0; test_frontend_cases_params.py: applied 0, rejected 2, gone 0

## Runs (changed files)

`python -m pytest tests/test_frontend.py -q -p no:cacheprovider --durations=40 -k "gradient_corruption or forward_corruption_in_small or enable_gqa_executes or convolution_storage_per_dim or orthogonal_init_follows_the_convolution or grouped_convolution_channels or stack_depth_other or flatten or vit or added_is_a_position or cls_token or sqrt_d_attention or depth_stacks_found or softmax_mask_follows or inputs_carry or combined_nanogpt or torchvision or score_bias_over or t5_relative or conv2d_hard_uses"`

    47 passed, 1094 deselected in 242.43s (0:04:02)

`python -m pytest tests/test_frontend.py -k "corruption_in_small_gradient_columns or scalar_gain_gradient or graph_check_detects or setup_checks or setup_refuses"`

    37 passed, 1104 deselected in 47.52s

`python -m pytest tests/test_generality_audit_frontend.py tests/test_code_check.py`

    1 failed, 261 passed, 5 xfailed in 169.34s (0:02:49)

The one failure is test_code_check::test_repository_has_no_violation_beyond_the_allowlist_and_no_stale_entry: the new violations listed are in tensor_engine/ and other test files, none in the files edited here.

`python -m pytest tests/test_plants.py -k "tensor_engine.frontend"`

    216 passed, 1392 deselected, 4 warnings in 205.53s (0:03:25)

All 32 test_frontend node ids referenced by plants/refusals_2.py still resolve.

## Baseline failures (unmodified test_frontend.py, before any edit; NOT fixed here)

Run of the unmodified file excluding the heavy groups: `6 failed, 925 passed, 1 skipped, 229 deselected, 4 warnings in 1841.20s`; the six rerun alone failed again:

- test_multihead_attention_need_weights_false (all 4 ids): derive(graph).issues has 1 entry, the test expects 3
- test_tensor_parameter_map_prediction_and_gradient_match_model (assert at line 1560)
- test_concat_of_pairwise_scores_joins_the_traced_axis[batch]: FrontendError "the keys of cat are needed: concat cat joins masked logits at -inf with other parts along positions"

Also: test_multihead_attention_appended_zero_keys_have_first_step_constants[zero_attn-False] takes 370-500 s here (Gauss quadrature in softmax_moments, via core.request); the other three cases take 1-3 s.

## Files changed

- /home/user/Tensor-Engine/tests/test_frontend.py (1161 -> 1141 collected items)
- /home/user/Tensor-Engine/tests/test_generality_audit_frontend.py

"""Test-suite configuration: markers and shared fixtures.

Markers only select tests, except ``torch_threads(n)`` (run with n torch threads) and ``shares(key)`` (a module's tests
with one key run consecutively, for a `tests.cached.single` value); an unmarked run executes everything.
  * ``lean``: the test runs Lean (`lake`). Derived from `tests.lean_runner.requires_lean`, which every Lean test
    carries, so `-m "not lean"` drops them all.
  * ``slow``: the test takes more than ~10 s (measured; the list is `SLOW` below).
  * ``corpus``: needs `tests/requirements-corpus.txt`; selecting one with a package missing aborts the run.
  * ``release``: the release tier, deselected unless ``--release`` (the release verification) selects it.
  * ``full_replica``: the test asserts the full frontier replicas' exact configuration (op names that depend on the
    layer count, exposure constants, the frozen snapshot); skipped under ``--replicas reduced``.

``--replicas full|reduced`` (default full, printed in the header) picks the frontier replicas the replica tests trace
and derive: the full ones (integration trains) or the reduced ones (task PRs; `experiments.models.frontier.REDUCED`).

Useful runs (the dev extra installs pytest-xdist; `--basetemp` avoids a stale per-user temp directory):

    python -m pytest -n 4 --dist loadfile --basetemp=<dir> -m "not slow and not lean"   # fast tier
    python -m pytest ... -m "not slow and not lean" --replicas reduced   # task-PR tier (touched files)
    python -m pytest -n 4 --dist loadfile --basetemp=<dir>   # everything: one worker per file, so module
                                                             # fixtures are computed once per file, not per test
    python -m pytest                                         # everything, serial
    python -m pytest -m "not lean"                           # no Lean toolchain needed
    python -m pytest --shard 2/3 ...                         # machine 2 of 3: units balanced by file_times.json
    python -m pytest -n 4 --dist loadfile --write-file-times   # refresh both tables from a complete run or shard
    python -m pytest -n 4 --dist loadfile --select-from-map MAP   # the files a change since MAP's commit reaches
    ... --write-file-times --expect-failure NODEID MESSAGE     # same, NODEID's call failing with MESSAGE (repeatable)
`--write-file-times` records durations by test class in `file_times.json` (per test for a file above `SPLIT_SECONDS`)
and Linux per-file peak RSS in `file_memory.json`. Both `--shard` and `--dist loadfile` split such a file into units
(`split_units`). With `--dist loadfile`, files above one worker's share of `--memory-budget GiB` (Linux default:
MemTotal minus 1.5 GiB; required elsewhere) run first on one worker, largest first, and other workers start as
the budget allows.
Other scopes go out longest first by the collected classes, with background-build readers last (`tests.prebuild`).
Lean tests need `lake` on PATH, otherwise they skip.
"""
import collections
import ctypes
import gc
import importlib.metadata
import json
import math
import os
import platform
import statistics
import subprocess
import sys
import uuid
from contextlib import contextmanager
from pathlib import Path

# An xdist worker gets its share of the cores (every worker with every core's threads oversubscribes the machine);
# torch and OpenBLAS read OMP_NUM_THREADS at import, so set it first; the user's own setting wins.
if "PYTEST_XDIST_WORKER" in os.environ:
    from tests.child_process import cores
    share = max(1, cores() // int(os.environ.get("PYTEST_XDIST_WORKER_COUNT", "1")))
    os.environ.setdefault("OMP_NUM_THREADS", str(share))

import pytest
import torch
from packaging.requirements import Requirement

from tests import cached, disk_cache, prebuild
from tests.prebuild import READERS, Prebuild, cache_root, file_of, published, shared_build
from tests.lean_runner import LAKE, LEAN_SKIP_REASON, lean_required
from tensor_engine import core
from tools import dep_map, test_select

ROOT = Path(__file__).parent.parent
CLASSES = pytest.StashKey[dict]()     # the xdist controller's {file: classes of its collected tests}, from its workers
CHANGED_SELECTION = pytest.StashKey[list]()     # --changed-since: the test files to collect
MAP_SELECTION = pytest.StashKey[list]()     # --select-from-map: the test files whose items are not deselected
# whether this run freezes survivors (`module_boundary`): only if nothing was frozen when it configured
FREEZING = pytest.StashKey[bool]()
FILE_TIMES = Path(__file__).with_name("file_times.json")
FILE_MEMORY = Path(__file__).with_name("file_memory.json")
MEMORY_PLAN = pytest.StashKey[tuple[float | None, dict[str, float], set[str]]]()
RSS_RESET = pytest.StashKey[bool]()
CLEAR_REFS = Path("/proc/self/clear_refs")
PEAK_RSS = "file_peak_rss_gb"
CALLED = "called"     # a test's user property: its function ran (`tools/shard_run.py` reads it from JUnit)
CRASH_PHASE = "???"      # the phase of xdist's synthetic report for a test whose worker crashed
TIME_CLASS = "time_class"     # a test's user property: its `time_class`, for the xdist controller's `FileTimes`
CORPUS_REQUIREMENTS = Path(__file__).with_name("requirements-corpus.txt")

# tests that take more than ~10 s, measured under `-n 4 --dist loadfile` on 4 cores in the full run and in the run
# without them (a cached derivation is paid by whichever test asks first); the Lean tests are `lean`, not listed here.
# An entry is `file::test` (every parametrisation) or a full node id with parameters (that case only), the other
# cases of the function staying in the fast tier.
SLOW = frozenset(f"tests/{name}" for name in (
    "test_interval_upper.py::test_model_b_the_upper_reading_bounds_the_executed_gradient",
    "test_interval_upper.py::test_model_c_the_sgd_peak_bounds_the_executed_step_two_gradient",
    "test_interval_upper.py::test_model_d_a_critical_lr_cancels_the_norm_input_where_every_reading_is_generic",
    "test_coverage_misses.py::test_the_zoo_llama_misses_its_grouped_query_score_change_along_width",
    "test_coverage_misses.py::test_vitmoe_misses_three_classes_own_steps_along_depth",
    "test_demos_seeds.py::test_seed_designs_block_is_current",
    "test_archfuzz.py::test_a_module_compared_with_itself_has_equal_rules",
    "test_archfuzz.py::test_a_null_unit_of_each_stratum_does_not_fire_at_the_stored_band",
    "test_archfuzz.py::test_a_planted_rule_difference_fires_the_rewrite_comparison",
    "test_archfuzz.py::test_a_rewrite_that_leaves_parameters_untransferred_is_the_generators_bug_not_a_finding",
    "test_archfuzz.py::test_the_fixed_seed_subset_passes",
    "test_archfuzz.py::test_the_referee_fires_on_planted_controls_and_not_on_the_null",
    "test_archfuzz_fixtures.py::test_the_relu_mlp_with_a_fixed_hidden_width_passes_the_referee_but_its_diagnosed_rows",
    "test_archfuzz_fixtures.py::test_the_relu_mlps_first_step_change_passes_the_referee",
    "test_archfuzz_synth.py::test_every_class_of_rewrite_is_established_as_the_same_function",
    "test_attention_coherence.py::test_the_statistic_fires_on_a_coherent_stack",
    "test_conformance_coverage_replica.py::test_a_parameter_fails_along_width_only_its_listed_cells",
    "test_conformance_coverage_replica.py::test_the_tests_cover_every_parameter_and_every_listed_cell",
    "test_conformance_coverage_replica.py::test_a_declared_p_eff_decides_each_open_lrs_branch",
    "test_conformance_coverage_replica.py::test_the_derived_p_eff_puts_the_width_sweep_across_each_open_lrs_crossover",
    "test_formalization_map.py::test_release_rules_render_every_release_model",
    "test_conformance_coverage.py::test_an_open_lr_leaves_the_rows_its_step_reaches_undetermined",
    "test_conformance_coverage.py::test_a_declared_p_eff_decides_the_open_lr_branch",
    "test_conformance_coverage.py::test_a_declared_p_eff_places_both_builds_or_leaves_the_branch_open",
    "test_conformance_coverage.py::test_a_module_conformance_result_pickles",
    "test_conformance_coverage.py::test_a_straddled_crossover_is_measured_past_its_meeting",
    "test_conformance_coverage.py::test_a_row_across_an_undeclared_reads_crossover_names_it",
    "test_behaviour_dump.py::test_derivation_behaviour_matches_golden[deep]",
    "test_behaviour_dump.py::test_derivation_behaviour_matches_golden[deep_alpha_half]",
    "test_behaviour_dump.py::test_derivation_behaviour_matches_golden[deep_normalized_alpha_half]",
    "test_behaviour_dump.py::test_derivation_behaviour_matches_golden[hdit]",
    "test_behaviour_dump.py::test_derivation_behaviour_matches_golden[moe]",
    "test_behaviour_dump.py::test_derivation_behaviour_matches_golden[moe_unnormalized]",
    "test_behaviour_dump.py::test_derivation_behaviour_matches_golden[readout_stack]",
    "test_behaviour_dump.py::test_derivation_behaviour_matches_golden[transformer]",
    "test_behaviour_dump_execution.py::test_execution_behaviour_matches_golden",
    "test_claims_adam_batch.py::test_adam_batch_limit",
    "test_claims_adam_limit.py::test_adam_t_steps_limit",
    "test_claims_adam_positions.py::test_engine_exponent_reading_matches_measured_gain[p2]",
    "test_claims_adam_relu.py::test_limit_has_no_atom_at_the_kinks",
    "test_claims_adam_relu.py::test_relu_adam_t_steps_limit",
    "test_claims_blocks.py::test_attention_witness_matches_limit[4-0.7]",
    "test_claims_blocks.py::test_moe_topk_selection_frequency",
    "test_claims_blocks.py::test_tp_limit_with_expansion_matches_finite_width[adam-0.02]",
    "test_claims_clt.py::test_layered_clt_variances_match_the_executed_engine_mlp",
    "test_claims_clt.py::test_layered_gram_clt_matches_the_executed_engine_mlp_on_two_inputs",
    "test_claims_clt.py::test_netsor_clt_matches_the_executed_residual_stack",
    "test_claims_elementwise.py::test_logit_scale_step_is_order_one",
    "test_claims_limits.py::test_gp_kernel_recursion_numeric",
    "test_claims_limits.py::test_netsor_master_theorem_numeric",
    "test_claims_nonsmooth.py::test_relu_mlp_init_limit_numeric",
    "test_claims_positivity.py::test_attains_covers_every_returned_term",
    "test_claims_positivity.py::test_every_returned_term_is_attributed",
    "test_claims_positivity.py::test_every_configuration_with_a_downstream_divisor_derives[route.route[as built]]",
    "test_claims_positivity.py::test_every_configuration_with_a_downstream_divisor_derives[route.route[normalize=False]]",
    "test_claims_prenorm_depth.py::test_executed_stream_follows_the_depth_exponent",
    "test_claims_programs.py::test_degenerate_general_programs_numeric",
    "test_claims_programs.py::test_master_theorem_reuse_numeric",
    "test_claims_programs.py::test_mlp_sgd_step_limit_numeric",
    "test_claims_programs.py::test_mlp_sgd_step_zero_loss_derivative_numeric",
    "test_claims_programs.py::test_transpose_master_theorem_and_gia_numeric",
    "test_claims_programs.py::test_two_input_mlp_kernel_numeric",
    "test_claims_solver.py::test_retained_searches_correspond_to_the_solve_requests",
    "test_claims_trained_attention.py::test_value_independence_is_one_over_T",
    "test_codegen.py::test_small_gpt_with_depth_and_weight_decay",
    "test_conformance.py::test_mlp_width_tangent_step",
    "test_conformance.py::test_primitive_case[feature_softmax-experts-adam]",
    "test_conformance.py::test_primitive_case[feature_softmax-experts-muon]",
    "test_conformance.py::test_primitive_case[feature_softmax-width-muon]",
    "test_conformance.py::test_primitive_case[hyper_residual-depth-muon]",
    "test_conformance.py::test_primitive_case[route-experts-adam]",
    "test_conformance.py::test_primitive_case[route-experts-muon]",
    "test_conformance.py::test_primitive_case[route-width-muon]",
    "test_conformance.py::test_primitive_case_deviations_are_seen[feature_softmax]",
    "test_conformance.py::test_primitive_case_deviations_are_seen[hyper_residual]",
    "test_conformance.py::test_primitive_case_deviations_are_seen[route]",
    "test_soundness.py::test_a_planted_wrong_declaration_is_refuted",
    "test_soundness.py::test_every_primitive_and_every_probe_is_exercised",
    "test_soundness.py::test_linearity_is_refuted_by_a_small_local_bend_only",
    "test_soundness.py::test_no_declared_fact_is_refuted_on_execution_beyond_the_listed_findings",
    "test_soundness.py::test_the_skipped_probes_are_the_listed_ones",
    # a mutant re-derives uncached
    "test_conformance.py::test_primitive_case_fires_on_a_mutated_own_rule_in_its_cheapest_run[delta_rule-forward-up]",
    "test_conformance.py::test_primitive_case_fires_on_a_mutated_own_rule_in_its_cheapest_run[depth_read-forward-up]",
    "test_conformance.py::test_primitive_case_fires_on_a_mutated_own_rule_in_its_cheapest_run[grouped-forward-up]",
    "test_conformance.py::test_primitive_case_fires_on_a_mutated_own_rule_in_its_cheapest_run"
    "[hyper_residual-forward-up]",
    "test_conformance.py::test_primitive_case_fires_on_a_mutated_own_rule_in_its_cheapest_run[pool-forward-up]",
    "test_conformance.py::test_primitive_case_fires_on_a_mutated_own_rule_in_its_cheapest_run[route-forward-up]",
    "test_conformance.py::test_primitive_case_fires_on_a_mutated_own_rule_in_its_cheapest_run[score_bias-forward-up]",
    "test_constants.py::test_act_corr_at_large_scale_approaches_the_sign_kernel",
    "test_constants.py::test_act_corr_at_zero_correlation_is_the_one_dimensional_rule",
    "test_constants.py::test_act_corr_map_matches_independent_reference_at_large_scale_near_endpoints",
    "test_constants.py::test_act_corr_map_preserves_correlation_array_shape_and_exact_input_rms",
    "test_constants.py::test_act_corr_matches_independent_adaptive_quadrature_at_large_scale",
    "test_constants.py::test_gaussian_mean_vector_matches_isserlis[covariance3]",
    "test_constants.py::test_tanh_value_correlation_matches_independent_scaled_reference",
    "test_copies.py::test_positive_epsilon_keeps_the_certified_init_gate_gradients",
    "test_copy_sum.py::test_a_weight_is_a_parity_source_only_of_sums_along_its_own_dims[fixed_slot-adam]",
    "test_copy_sum.py::test_a_weight_is_a_parity_source_only_of_sums_along_its_own_dims[growing_slot-adam]",
    "test_cross_arch_toys.py::test_gate_search_converges[0.1]",
    "test_delta_mixers_gate.py::test_the_cuts_reading_of_the_bottleneck_input_saturates_the_limit",
    "test_delta_mixers_gate.py::test_eps_at_the_training_gradient_leaves_the_kda_decay_short",
    "test_depth_tied.py::test_a_tied_stream_is_read_per_stream_not_by_one_global_flag",
    "test_depth_zero_init.py::"
    "test_growing_stream_primitives_state_depth_coherence_only_with_an_init_map_term[hyper_residual]",
    "test_depth_zero_init.py::test_zero_init_grown_propagation_is_coherent_but_random_init_map_is_not",
    "test_depthmix.py::test_frontend_traces_block_attnres_along_width_and_depth",
    "test_depthmix.py::test_per_layer_ops_that_do_not_read_the_stream_are_in_the_block",
    "test_derivation_certificate.py::test_the_cores_desideratum_coverage_is_within_the_engines[gpt]",
    "test_derivation_grid.py::test_a_shared_case_equals_a_fresh_derivation_in_another_process",
    "test_derivation_grid.py::test_deriving_the_optimizers_in_turn_on_one_graph_equals_fresh_graphs",
    "test_desiderata.py::test_no_desideratum_is_imposed_through_an_unattained_gradient",
    "test_desiderata_scan.py::test_shipped_derivation_desiderata_outcomes_are_stable",
    "test_dropout.py::test_mlp_width_noise_conformance",
    "test_feature_softmax.py::test_a_second_softmax_router_conforms_along_the_experts_as_the_first[adam]",
    "test_feature_softmax.py::test_a_second_softmax_router_conforms_along_the_experts_as_the_first[muon]",
    "test_feature_softmax.py::test_the_second_routers_gate_fires_on_a_derived_exponent_half_off_its_measured_slope[adam]",
    "test_feature_softmax.py::test_the_second_routers_gate_fires_on_a_derived_exponent_half_off_its_measured_slope[muon]",
    "test_formalization_map.py::test_declared_certificate_bridges_exist_and_cover_every_certified_name",
    "test_frontend.py::test_a_cls_token_is_an_embedding_of_one_constant_id",
    "test_frontend.py::test_a_parameter_added_is_a_position_table_or_a_bias",
    "test_frontend.py::test_combined_nanogpt_equivalent_corpus_matches_fx_and_export",
    "test_frontend.py::test_depth_stacks_found_by_building_two_depths",
    "test_frontend.py::test_flattening_position_axes_gives_one_position_axis",
    "test_frontend.py::test_gpt_depth_from_plain_residual_code",
    "test_frontend.py::test_param_groups_cover_every_block_of_a_deeper_model",
    "test_frontend.py::test_shape_assert_uses_export_fallback_and_matches_fx_graph",
    "test_gauss_quad.py::test_hermite_coefficients_contain_their_references",
    "test_gauss_quad.py::test_uncorrelated_entries_keep_exactly_zero_covariance_through_an_activation",
    "test_gauss_quad.py::test_mehler_enclosure_contains_the_reference",
    # the same reading of V4's fused mHC block (replica classes, MLP body) is fast under every optimizer in
    # test_mhc_depth.py::test_fused_mhc_projection_has_no_upper_bound_gradient_under_every_frontier_optimizer;
    # the replica's attention / MoE bodies stay fast only in the Muon replica's case
    "test_frontier_replicas_deepseek_v4_adam.py::test_mhc_mixing_only_gradients_are_upper_bounds",
    "test_frontier_replicas_deepseek_v4_dual_hyperp.py::test_mhc_mixing_only_gradients_are_upper_bounds",
    "test_frontier_replicas_deepseek_v41_adam.py::test_deepseek_v41_rules_export_the_exposure_the_clocks_use",
    "test_frontier_replicas_deepseek_v41_adam.py::test_deepseek_v41_topk_changes_the_exported_exposure_constant",
    "test_frontier_replicas_deepseek_v41_adam.py::test_mhc_mixing_only_gradients_are_upper_bounds",
    "test_frontier_replicas_deepseek_v41_adam.py::test_replica_issues_are_exactly_the_known_degenerate_reads",
    "test_frontier_replicas_deepseek_v41_adam.py::test_sinkhorn_reads_are_unknown_not_vanishing_or_nondegenerate",
    "test_frontier_replicas_deepseek_v41_dual.py::test_mhc_mixing_only_gradients_are_upper_bounds",
    "test_frontier_replicas_deepseek_v41_dual.py::test_replica_issues_are_exactly_the_known_degenerate_reads",
    "test_frontier_replicas_deepseek_v41_dual.py::test_sinkhorn_reads_are_unknown_not_vanishing_or_nondegenerate",
    "test_frontier_replicas_deepseek_v41_muon.py::test_mhc_mixing_only_gradients_are_upper_bounds",
    "test_frontier_replicas_deepseek_v41_muon.py::test_replica_issues_are_exactly_the_known_degenerate_reads",
    "test_frontier_replicas_deepseek_v41_muon.py::test_sinkhorn_reads_are_unknown_not_vanishing_or_nondegenerate",
    "test_frontier_replicas_deepseek_v41_muon_dense.py::test_mhc_mixing_only_gradients_are_upper_bounds",
    "test_frontier_replicas_deepseek_v41_muon_dense.py::test_replica_issues_are_exactly_the_known_degenerate_reads",
    "test_frontier_replicas_deepseek_v41_muon_dense.py::test_sinkhorn_reads_are_unknown_not_vanishing_or_nondegenerate",
    "test_frontier_replicas_deepseek_v4_adam.py::test_replica_issues_are_exactly_the_known_degenerate_reads",
    "test_frontier_replicas_deepseek_v4_adam.py::test_sinkhorn_reads_are_unknown_not_vanishing_or_nondegenerate",
    "test_frontier_replicas_deepseek_v4_dual_hyperp.py::test_replica_issues_are_exactly_the_known_degenerate_reads",
    "test_frontier_replicas_deepseek_v4_dual_hyperp.py::test_sinkhorn_reads_are_unknown_not_vanishing_or_nondegenerate",
    "test_frontier_replicas_deepseek_v4_muon.py::test_deepseek_v4_capture_is_not_inferred_from_feedback_reachability",
    "test_frontier_replicas_deepseek_v4_muon.py::test_replica_issues_are_exactly_the_known_degenerate_reads",
    "test_frontier_replicas_deepseek_v4_muon.py::test_sinkhorn_reads_are_unknown_not_vanishing_or_nondegenerate",
    "test_frontier_replicas_kimi_k3.py::test_k3_norms_on_vanishing_inputs_carry_the_eps_crossover",
    "test_frontier_replicas_kimi_k3.py::test_replica_issues_are_exactly_the_known_degenerate_reads",
    "test_frontier_replicas_kimi_k3.py::test_sinkhorn_reads_are_unknown_not_vanishing_or_nondegenerate",
    "test_frontier_replicas_kimi_k3_attnres_adam.py::test_replica_issues_are_exactly_the_known_degenerate_reads",
    "test_frontier_replicas_kimi_k3_attnres_adam.py::test_sinkhorn_reads_are_unknown_not_vanishing_or_nondegenerate",
    "test_fused_slices.py::test_a_depth_stacked_fused_projection_is_checked_along_both_axes",  # 48 s: ray conflicts
    "test_fused_slices.py::test_slices_move_at_their_realised_steps[muon-one-token]",  # 280 s: widths to 512
    "test_frontend_cases.py::test_a_stack_level_score_bias_is_not_taken_for_the_residual_stream",  # 49 s: two T5s
    "test_frontend_cases.py::test_neox_interleaved_fused_qkv_is_the_blocked_one_and_its_slices_cover_its_rows",  # 21 s
    "test_frontend_cases.py::test_a_product_of_two_broadcasting_operands_is_the_product_of_their_expansions",  # 19 s
    "test_frontend_cases.py::test_the_fused_qkv_rule_is_each_projections_rule_moved_by_the_optimizers_rescaling",  # 18 s
    "test_frontier_replicas_kimi_k3_dual.py::test_replica_issues_are_exactly_the_known_degenerate_reads",
    "test_frontier_replicas_kimi_k3_dual.py::test_sinkhorn_reads_are_unknown_not_vanishing_or_nondegenerate",
    "test_frontier_replicas_kimi_k3_hyperp.py::test_replica_issues_are_exactly_the_known_degenerate_reads",
    "test_frontier_replicas_kimi_k3_hyperp.py::test_sinkhorn_reads_are_unknown_not_vanishing_or_nondegenerate",
    "test_frontier_replicas_kimi_k3_muon.py::test_replica_issues_are_exactly_the_known_degenerate_reads",
    "test_frontier_replicas_kimi_k3_muon.py::test_rms_matched_muon_does_not_transfer_across_width_on_its_own",
    "test_frontier_replicas_kimi_k3_muon.py::test_sinkhorn_reads_are_unknown_not_vanishing_or_nondegenerate",
    "test_fuzz_understate_copy_axis_clt.py::test_a_planted_control_is_detected_where_it_changes_the_derivation",
    "test_fuzz_understate_held_out.py::"
    "test_held_out_false_positive_rates_are_below_the_ceiling_and_planted_mis_statements_fire",
    "test_fuzz_understate_long_hunt.py::test_a_longer_hunt_confirms_exactly_the_known_under_statements",
    "test_fuzz_understate_pipeline.py::"
    "test_the_hunt_pipeline_has_a_false_positive_rate_below_the_ceiling_on_held_out_conformance_runs",
    "test_fuzz_understate_planted_controls.py::test_a_planted_control_is_detected_where_it_changes_the_derivation",
    "test_gpu_experiment_smoke.py::test_gpu_harness_cpu_smoke[experiments.frontier_transfer-arguments2-smoke wrote]",
    "test_gpu_experiment_smoke.py::"
    "test_gpu_harness_cpu_smoke[experiments.lora_coord_check-arguments0-coord-median h.3.c_out]",
    "test_hdit.py::test_couplings_only_where_a_quantity_feeds_several_stacks",
    "test_hdit.py::test_each_stack_derives_its_own_branch_scale",
    "test_hdit.py::test_hdit_depth_from_code_gives_each_stack_its_own_axis",
    "test_hdit.py::test_hdit_stacks_found_by_building_two_depths",
    "test_hdit.py::test_hdit_traces_and_gets_consistent_width_rules",
    "test_hdit.py::test_independent_level_widths_derive_cross_level_rules",
    "test_hdit.py::test_shared_conditioning_couples_stack_depths",
    "test_hf_transfer.py::test_toy_followup_runs_unclipped_with_three_seeds_for_every_arm",
    "test_hf_transfer.py::test_toy_sweeps_run_resume_analyze_and_plot",
    "test_imposed_scale.py::test_imposed_scale_derives_balanced_sum_of_64_writers",
    "test_lineage.py::test_a_kink_whose_input_is_not_affine_in_the_tensor_rejects",
    "test_lipschitz.py::test_every_variant_with_a_finite_rule_is_checked",
    "test_lipschitz.py::test_joint_ray_last_slopes_are_nearest_the_derived_exponents[branch_scale1-ray1-ratios1--3]",
    "test_lipschitz.py::test_exactly_these_rules_are_unbounded",
    "test_lipschitz.py::test_primitive_bounds_hold[conformance:depth_push]",
    "test_lipschitz.py::test_primitive_bounds_hold[conformance:depth_read]",
    "test_lipschitz.py::test_primitive_bounds_hold[conformance:depth_stack]",
    "test_lipschitz.py::test_primitive_bounds_hold[conformance:hyper_residual]",
    "test_lipschitz.py::test_primitive_bounds_hold[gpt]",
    "test_lipschitz.py::test_primitive_bounds_hold[multi_stream]",
    "test_lipschitz.py::test_primitive_bounds_hold[transformer]",
    "test_lipschitz_weight_scales.py::test_weight_scales_at_the_band_edge",
    "test_lipschitz_weight_scales.py::test_weight_scales_match_the_measured_norms",
    "test_lr_power.py::test_soap_update_row_of_an_attention_output_conforms",
    "test_metamorphic.py::test_a_perturbed_rule_mismatches",
    "test_metamorphic.py::test_another_model_mismatches",
    "test_metamorphic.py::test_rewrite_keeps_rules_slow",
    "test_normalized_stream_depth.py::test_finite_width_offsets_match_the_tangent_rms_replacements",
    "test_normalized_stream_depth.py::test_flip_curvature_matches_the_exact_in_lr_width_limit",
    "test_normalized_stream_depth.py::test_flip_free_monte_carlo_matches_the_one_layer_closed_form",
    "test_normalized_stream_depth.py::test_kink_coefficient_matches_a_finite_width_monte_carlo",
    "test_normalized_stream_depth.py::test_output_identifies_base_learning_rate",
    "test_op_order.py::test_every_topological_order_derives_the_same_rules[multi_stream]",      # 11 s
    "test_optimizer_references.py::test_normuon_lr_given_depth_mup_branches",
    "test_param_groups.py::test_embedding_stored_transposed_keeps_each_token_vector_on_the_sphere",
    "test_param_groups.py::test_frozen_parameters_get_no_group",
    "test_param_groups.py::test_per_row_sphere_keeps_each_stream_vector_norm[stacks]",
    "test_param_groups.py::test_traced_module_trains_with_engine_optimizer_on_the_sphere[hyperp]",
    "test_param_groups.py::test_traced_module_trains_with_engine_optimizer_on_the_sphere[row_sphere]",
    "test_param_groups.py::test_weight_decay_rules_reach_the_groups_and_the_engine_optimizer",
    "test_piecewise.py::test_an_evaluation_projects_to_the_evaluation_on_sampled_rays[moe_muon]",
    "test_preconditioner_rank.py::test_executed_statistics_scale_follows_the_derived_eps_past_the_crossover",
    "test_precision_lint_executed.py::test_range_flags_exactly_the_tensors_whose_rms_drifts",
    "test_precision_lint_executed.py::test_stagnation_flags_exactly_the_parameters_whose_stall_grows",
    "test_pretrained_pins.py::test_pinning_changes_nothing_where_the_derivations_agree",
    "test_primcheck_coverage_d.py::test_every_executable_op_has_primcheck_coverage",
    "test_propagation_prereg.py::test_the_limit_checks_the_derived_reading_where_it_differs_or_is_new",
    "test_regimes.py::test_the_mhc_trained_reads_conform_to_the_engine[40-optimizer0]",
    "test_regimes.py::test_the_mhc_trained_reads_conform_to_the_engine[40-optimizer1]",
    "test_release_dryrun.py::test_advance_plans_the_first_landscape_grid",
    "test_release_dryrun.py::test_collect_reports_every_gate_with_its_status",
    "test_release_dryrun.py::test_download_selects_files_and_tokenized_shards_verify",
    "test_release_dryrun.py::test_every_arm_and_architecture_finishes",
    "test_release_dryrun.py::test_hard_kill_resume_equals_the_uninterrupted_run",
    "test_release_dryrun.py::test_stop_resume_is_bitwise_and_passes_gate_1a3",
    "test_release_ladder.py::test_small_then_medium_ladder_in_one_root_gates_each_variant",
    "test_release_slurm.py::test_stage_scripts_submit_repository_relative_paths_from_any_subdirectory",
    "test_release_slurm.py::test_usr1_to_the_batch_shell_checkpoints_requeues_and_the_rerun_finishes",
    "test_release_stage1_support.py::test_certified_distance_is_at_most_each_sides_exact_distance[cycle]",
    "test_release_stage1_support.py::test_certified_distance_is_at_most_each_sides_exact_distance[two reaches]",
    "test_release_stage1_support.py::test_family_slopes_bound_every_directions_support[tie]",
    "test_release_stage1_support.py::test_family_slopes_bound_every_directions_support[two reaches]",
    "test_release_stage1_support.py::test_polar_direction_is_polar_on_the_dense_grid[two reaches]",
    "test_release_stage1_calibration.py::"
    "test_coord_mixed_lack_of_fit_holds_its_level_at_random_points_of_its_null_family",
    "test_release_stage1_calibration.py::test_coord_mixed_lack_of_fit_holds_its_level_whatever_the_seeds_common_scale",
    "test_release_stage1_support.py::"
    "test_coord_mixed_lack_of_fit_rejects_only_on_a_certified_bound_below_the_exact_statistic",
    "test_release_stage1_calibration.py::test_coord_decay_exclusion_holds_its_level_and_rejects_the_undecayed_tie",
    "test_release_stage1_calibration.py::test_coord_mixed_low_side_fails_an_update_vanishing_with_width",
    "test_release_stage1_calibration.py::test_coord_mixed_low_side_holds_its_level_on_the_null_cones_edge",
    "test_release_stage1_coord.py::test_coord_compares_every_arm_with_its_own_derived_exponents",
    "test_release_stage1_support.py::test_polar_support_bounds_the_dense_max",
    "test_release_stage1_undetermined.py::test_coord_fails_an_undetermined_prediction",
    "test_release_stage1_readings.py::"
    "test_coord_reads_every_row_of_an_arm_whose_evaluation_does_not_settle_as_undetermined",
    "test_release_tools.py::test_gate_1a2_runs_the_real_collect_flow",
    "test_release_tools.py::test_stage2_analysis_dry_run_and_planted_drift",
    "test_release_train.py::test_a_two_rank_fsdp_premise_run_fails_loudly",
    "test_release_train.py::test_engine_arm_executes_every_lint_fix",
    "test_release_train.py::test_hard_kill_after_a_timer_checkpoint_resumes_without_duplicate_records",
    "test_release_train.py::test_real_trainer_steps_every_arm_and_parameter",
    "test_release_train.py::test_release_dims_trace_derives_and_sparse_execution_matches",
    "test_release_train.py::test_two_process_cpu_stop_and_resume_is_bit_exact",
    "test_recurrence.py::test_a_growing_memory_along_width",
    "test_routing.py::test_granularity_conformance",
    "test_routing.py::test_granularity_conformance_member_input",
    "test_routing.py::test_granularity_conformance_muon",
    "test_routing.py::test_granularity_conformance_muon_with_every_member_selected",
    "test_routing.py::test_an_experts_damped_row_is_compared_only_where_its_selection_holds",
    "test_routing.py::test_muon_router_change_exceeds_its_rises",
    "test_routing.py::test_moe_block_derives_and_states_its_assumptions[hyperp]",
    "test_routing.py::test_moe_block_derives_and_states_its_assumptions[muon]",
    "test_routing.py::test_routed_change_conforms_past_its_finite_size_factors",
    "test_routing.py::test_routed_weights_factor",
    "test_routing.py::test_router_dependent_weights_follow_the_routed_count_exponent",
    "test_rule_findings.py::test_sharp_attention_keeps_the_score_lrs",
    "test_rule_findings.py::test_trained_tangential_share_excludes_the_inverse_width_rate",
    "test_rule_findings_grid.py::test_grid_second_order_terms_change_only_the_logit_scale",
    "test_rulecheck_differential_attributes_core.py::test_attribute_corpus_preserves_mutated_query_owners",
    "test_rulecheck_differential_attributes_core.py::test_attribute_discovery_query_paths_cover_corpus_assumptions",
    "test_rulecheck_differential_attributes_core.py::test_every_branch_of_a_modelled_rule_is_exercised",
    "test_rulecheck_differential_attributes_core.py::test_every_rule_set_branch_is_exercised",
    "test_rulecheck_differential_attributes_finite_rank.py::"
    "test_finite_rank_helper_attribute_read_fails_encoding_coverage",
    "test_rulecheck_differential_attributes_helpers_a.py::test_init_only_helper_attribute_read_fails_encoding_coverage",
    "test_rulecheck_differential_attributes_helpers_b.py::test_helper_only_attribute_read_fails_encoding_coverage",
    "test_rulecheck_differential_attributes_helpers_c.py::test_helper_only_attribute_read_fails_encoding_coverage",
    "test_rulecheck_differential_attributes_helpers_d.py::test_every_modelled_rule_attribute_has_a_protocol_encoding",
    "test_rulecheck_differential_attributes_helpers_d.py::test_helper_only_attribute_read_fails_encoding_coverage",
    "test_rulecheck_differential_attributes_mutation.py::test_a_mutated_corpus_stream_leaves_later_streams_untouched",
    "test_rulecheck_differential_attributes_mutation.py::test_attribute_witness_search_restores_owner_attributes",
    "test_rulecheck_differential_attributes_other_owner.py::"
    "test_other_owner_helper_attribute_read_fails_encoding_coverage",
    "test_rulecheck_differential_branches.py::test_the_gate_catches_a_rule_branch_no_query_reaches",
    "test_rules_data.py::test_a_derivation_note_does_not_block_provenance",
    "test_rules_data.py::test_coupled_envelope_round_trip",
    "test_rules_data.py::test_declared_sinkhorn_iteration_growth_is_ablated_to_the_fixed_count",
    "test_sde_post_filter.py::test_fixed_beta_transfer_prediction_and_measurements",
    "test_second_moment.py::test_derive_and_execute_on_zoo_models[adafactor-deep_modern]",
    "test_second_moment.py::test_derive_and_execute_on_zoo_models[adafactor_relative_matrices-deep_modern]",
    "test_second_moment.py::test_derive_and_execute_on_zoo_models[adam_mini-deep_modern]",
    "test_shard.py::test_shards_partition_the_collection_and_split_only_long_files",
    "test_spread_attention.py::test_shipped_sgd_k_eff_drops_at_the_third_update",
    "test_spread_attention.py::test_step3_update_is_resolved_in_the_shipped_training",
    "test_step_constants_1.py::test_gpt_matrix_gains_match_the_measured_first_step_for_adam",
    "test_step_constants_1.py::test_gpt_matrix_gains_match_the_measured_first_step_for_sgd",
    "test_step_constants_1.py::test_hyperp_head_and_embedding_gains_on_the_sphere",
    "test_step_constants_2.py::test_function_space_groups_aligned_part_matches_measurement",
    "test_streammix.py::test_depth_transferred_eps_keeps_the_training_reading_and_sizes_adam_eps_at_the_init_defect",
    "test_streammix.py::test_hyper_residual_derived_multiplier_and_depth_rules",
    "test_streammix.py::test_hyper_residual_reports_the_executed_mixing",
    "test_tp_exact_zeros.py::test_the_first_read_gate_gradient_is_the_eps_term",
    "test_tp_exact_zeros.py::test_the_first_read_gate_of_copies_has_exactly_no_gradient_at_eps_zero",
    "test_tp_grouped.py::test_grouped_heads_limit",
    "test_tp_grouped.py::test_moe_limit[adam]",
    "test_tp_grouped.py::test_moe_limit[muon]",
    "test_tp_kappa_architecture.py::test_a_jacobian_only_rescale_scales_kappa_by_its_power",
    "test_tp_kappa_architecture.py::test_identical_models_give_ratio_one_for_every_group",
    "test_tp_limit.py::test_four_adam_steps_of_a_deep_transformer_match_the_executed_network",
    "test_tp_limit.py::test_limit_muon_spectrum_against_the_declared_structure",
    "test_tp_limit.py::test_limit_runs_the_executors_network",
    "test_tp_limit.py::test_muon_core_is_newton_schulz_on_the_span",
    "test_tp_limit.py::test_step_one_changes_are_never_below_the_limit[adam-2]",
    "test_tp_limit.py::test_step_one_changes_are_never_below_the_limit[sgd-2]",
    "test_tp_limit.py::test_participation_slope_reads_the_flat_null",
    "test_tp_limit.py::test_tied_head_logits_are_order_one_at_init",
    "test_tp_particle_noise.py::test_the_particle_noise_test_fires_on_the_dropout_residue",
    "test_tp_particle_noise.py::test_the_particle_noise_test_raises_no_false_alarm_on_real_seed_random_terms",
    "test_tp_primitives.py::test_expand_repeating_a_fixed_kv_dim_sums_the_gradient_over_the_growing_heads",
    "test_tp_primitives.py::test_frozen_per_copy_parameter_has_no_update_readiness_dependency",
    "test_tp_primitives.py::test_hyper_residual_limit",
    "test_tp_primitives.py::test_identical_stream_copies_give_the_first_read_gate_only_the_eps_term",
    "test_tp_primitives.py::test_ready_copy_deviation_orders_are_reported",
    "test_tp_primitives.py::test_residual_gate_transient_disagreements_are_reported",
    "test_tp_transpose_reuse.py::test_tp_limit_matches_finite_width_on_transpose_reuse",
    "test_two_step_cert.py::test_base_contains_oracle",
    "test_two_step_cert.py::test_check_contains_oracle",
    "test_two_step_cert.py::test_every_gate_passes",
    "test_two_step_cert.py::test_every_channel_tiles_its_domain",
    "test_two_step_cert.py::test_tiling_checks_fail_on_a_gap_and_an_overlap",
    "test_two_step_cert.py::test_emitted_cert_files_are_current",
    "test_typed_refusals.py::test_zoo_executor_and_limit_stages_refuse_with_a_reason",
    "test_uniqueness.py::test_every_witness_is_exact",
    "test_uniqueness.py::test_the_gauge_fixed_corollary_holds_for_the_engines_solver[NgptAdam]",
    "test_uniqueness_anomalies.py::test_ngpts_readout_is_a_bounded_choice_without_the_desiderata",
    "test_uniqueness_anomalies.py::"
    "test_the_branch_multiplier_is_a_choice_without_the_desiderata_and_determined_with_them",
    "test_uniqueness_anomalies.py::test_the_exact_relative_rule_keeps_the_depth_trade_off_for_nonunit_inputs",
    "test_verify_power_lines_decay.py::test_power_lines_recursion_checks_finite_duration_diagnostics",
    "test_xarch_smoke.py::test_traces_and_groups_cover_trainable_parameters[hyperp-lora]",
    "test_xarch_smoke.py::test_traces_and_groups_cover_trainable_parameters[hyperp-vit]",
    "test_xarch_smoke.py::test_traces_and_groups_cover_trainable_parameters[mup-lora]",
    "test_xarch_smoke.py::test_traces_and_groups_cover_trainable_parameters[mup-vit]",
))

HEAVY_SCOPE = "heavy files"
SPLIT_SECONDS = 300.0   # a file weighing more is split into scheduling units (`split_units`)
SHARES = pytest.StashKey[dict]()    # the xdist controller's `shares_of` its collection, from its workers
WRITTEN = "--write-file-times: written"     # the line `shard_run` reads to record that the tables were written
SHARD_PLAN = pytest.StashKey[dict]()    # a `--shard` run's `select_shard`: its split files


@shared_build("tests.rulecheck_differential_shared:prebuild", ("corpus", "witnesses"))
def rulecheck_corpus():  # test-select: tests.rulecheck_differential_shared (the builder it declares)
    """Requested by the tests that read the rulecheck attribute corpus or its encoding witnesses
    (`tests.rulecheck_differential_shared`)."""


@shared_build("tests.coverage_replica:prebuild", ("replica-conformance",), per_machine=True)
def replica_conformance():  # test-select: tests.coverage_replica (the builder it declares)
    """Requested by the replica coverage tests that read their width conformance, measured once per machine under a
    pinned numerical configuration (`tests.coverage_replica.NUMERICS`; `tools/replica_digests.py` checks the copies)."""


@shared_build("tests.primcheck_replay:build_replays", ("primcheck-replays",), on_demand=True)
def primcheck_replays():  # test-select: tests.primcheck_replay (the builder it declares)
    def read(args, sources):
        return disk_cache.payload("primcheck-replays", prebuild.BUILDS["primcheck_replays"], args, sources)
    return read


def pytest_addoption(parser):
    parser.addoption("--shard", metavar="I/N", help="run the I-th of N file shards (1-based, by file_times.json)")
    parser.addoption("--release", action="store_true",
                     help="also run the release tier (`release` marker; deselected otherwise)")
    parser.addoption("--write-file-times", action="store_true",
                     help="merge per-file durations and peak RSS into file_times.json and file_memory.json")
    parser.addoption("--memory-budget", type=float, metavar="GiB",
                     help="loadfile test-worker memory budget in GiB "
                          "(Linux default: MemTotal minus 1.5 GiB; required elsewhere)")
    parser.addoption("--expect-failure", action="append", nargs=2, default=[], metavar=("NODEID", "MESSAGE"),
                     help="with --write-file-times: a test known to fail here, in its call, with a message starting "
                          "MESSAGE; the run must fail these, and a file failing otherwise keeps its rows")
    parser.addoption("--replicas", choices=("full", "reduced"), default="full",
                     help="frontier replicas the replica tests use: full (trains, default) or reduced (task PRs)")
    parser.addoption("--changed-since", metavar="REF",
                     help="collect only the test files a change since the git REF can affect (tools/test_select.py)")
    parser.addoption("--select-from-map", metavar="MAP",
                     help="collect every test file, run only those the dependency map MAP selects (tools/dep_map.py)")


def pytest_report_header(config):
    lines = [f"frontier replicas: {config.getoption('replicas')} (--replicas)"]
    if config.getoption("select_from_map") is not None:
        lines.append(f"dependency-map selection: {len(config.stash[MAP_SELECTION])} of {len(suite_files())} "
                     "test files (python tools/dep_map.py select MAP lists them with reasons)")
    return lines


# (flag, option destination) of what makes a run partial; the cache options exist only with the cacheprovider plugin
# (`--shard` runs whole files or units of split ones: its table holds them measured and keeps the others; the machines'
# tables merge by file, and a split file's per-test rows by test)
PARTIAL_RUN_OPTIONS = (("-m", "markexpr"), ("-k", "keyword"), ("-x/--maxfail", "maxfail"),
                       ("--lf", "lf"), ("--ff", "failedfirst"), ("--nf", "newfirst"), ("--sw", "stepwise"),
                       ("--sw-skip", "stepwise_skip"), ("--deselect", "deselect"),
                       ("--changed-since", "changed_since"), ("--select-from-map", "select_from_map"))
TIME_CLASSES = frozenset({"release", "lean", "slow", "fast"})     # `time_class`
# a marker expression selecting exactly whole time classes: a run under it measures, and is weighed by, those classes
CLASS_SELECTIONS = {"not slow and not lean": frozenset({"fast"})}


class FileTimes:
    """Update durations and peak RSS (GiB) of the run's time ``classes`` (`run_classes`; None: all) after a complete
    run of them (a `--shard` run: its files). A file with a failure beyond the expected call failures, or a collected
    test without a report (a crashed worker), keeps its old rows: a failure can stop a test early. A worker's peak
    conservatively includes memory retained from its earlier files; a file split across machines (`split_units`), or
    measured in part of its classes, never lowers its recorded peak."""

    def __init__(self, expected, sharded=False, classes=None):
        self.expected = dict(expected)      # node id -> the start of its known call failure's message
        self.excused = set()    # expected node ids whose call failed with their known message
        self.sharded = sharded
        self.classes = classes
        self.failed = set()     # (node id, phase)
        self.collected = set()
        self.duplicated = set()     # their reports would add up (`--keep-duplicates`)
        self.reported = set()
        self.seconds = {}       # file -> class -> test (its node id after the file) -> seconds
        self.ran = set()        # node ids whose call ran
        self.peaks = {}
        self.rss_reset_failed = False

    def collect(self, ids):
        self.duplicated.update(nodeid for nodeid, count in collections.Counter(ids).items() if count > 1)
        self.collected.update(ids)

    def pytest_collection_finish(self, session):
        self.collect([item.nodeid for item in session.items])

    @pytest.hookimpl(optionalhook=True)
    def pytest_xdist_node_collection_finished(self, node, ids):
        self.collect(ids)      # the xdist controller collects nothing itself

    def pytest_runtest_logreport(self, report):
        file, name = report.nodeid.split("::", 1)
        kind = dict(report.user_properties).get(TIME_CLASS)
        # only xdist's synthetic report of a crashed worker (phase "???") has no class: a failure, so its file keeps
        # its rows (`unsettled`)
        assert kind is not None or (report.failed and report.when == CRASH_PHASE), (
            f"{report.nodeid}: a report without its {TIME_CLASS}")
        if kind is not None:
            tests = self.seconds.setdefault(file, {}).setdefault(kind, {})
            tests[name] = tests.get(name, 0.0) + report.duration
        # a call ran unless skipped (an xfail ran: "skipped" with wasxfail); a skipped test's teardown still passes
        if report.when == "call" and (report.outcome != "skipped" or hasattr(report, "wasxfail")):
            self.ran.add(report.nodeid)
        if report.when == "teardown":
            for name, peak in report.user_properties:
                if name == PEAK_RSS:
                    if peak is None:
                        self.rss_reset_failed = True
                    else:
                        self.peaks[file] = max(self.peaks.get(file, 0.0), peak)
        self.reported.add(report.nodeid)
        if report.failed:
            self.failed.add((report.nodeid, report.when))
            crash = getattr(report.longrepr, "reprcrash", None)
            if (report.when == "call" and report.nodeid in self.expected and crash is not None
                    and crash.message.startswith(self.expected[report.nodeid])):
                self.excused.add(report.nodeid)

    def pytest_collectreport(self, report):
        if report.failed:
            self.failed.add((report.nodeid, "collect"))

    def refusal(self, exitstatus, split=None):
        """Why the tables must not be written, if anything. ``split``: file -> all tests of a file split across
        machines."""
        if exitstatus in (pytest.ExitCode.INTERRUPTED, pytest.ExitCode.USAGE_ERROR, pytest.ExitCode.INTERNAL_ERROR):
            return f"exit status {exitstatus!s}"
        suite, here = set(suite_files()), {file_of(nodeid) for nodeid in self.collected}
        # another machine's expected ids: in a suite file this run collected nothing of (a file it skipped wholesale
        # looks the same), or a test of a split file that this run did not collect
        split = split or {}

        def elsewhere(nodeid):
            file = file_of(nodeid)
            return file in suite and (file not in here or (nodeid not in self.collected
                                                           and nodeid.split("::", 1)[1] in split.get(file, ())))
        others = {nodeid for nodeid in self.expected if self.sharded and elsewhere(nodeid)}
        passed = sorted(self.expected.keys() - others - {nodeid for nodeid, when in self.failed if when == "call"})
        uncollected = sorted(self.reported - self.collected)
        parts = [f"tests collected more than once {sorted(self.duplicated)}"] if self.duplicated else []
        if passed:
            parts.append(f"expected failures that did not fail {passed}")
        if uncollected:
            parts.append(f"reports for tests that were not collected {uncollected}")
        return "; ".join(parts)

    def unsettled(self) -> set[str]:
        """The files whose measurement may stop short: a failure other than an expected call failure with its known
        message, or a collected test without a report."""
        failed = {nodeid for nodeid, when in self.failed if not (when == "call" and nodeid in self.excused)}
        return {file_of(nodeid) for nodeid in failed | (self.collected - self.reported)}

    def pytest_sessionfinish(self, session, exitstatus):
        writer = session.config.get_terminal_writer()
        plan = session.config.stash.get(SHARD_PLAN, None) if self.sharded else None
        if self.sharded and plan is None:
            writer.line("--write-file-times: this --shard run has no shard plan (`select_shard` did not run), timing "
                        "and memory tables not written", yellow=True)
            return
        refusal = self.refusal(exitstatus, plan["split"] if plan else None)
        if refusal:
            writer.line(f"--write-file-times: {refusal}, timing and memory tables not written", yellow=True)
            return
        table = json.loads(FILE_TIMES.read_text())
        # the files this shard's assignment split, with all their tests: other machines ran some of them
        split = plan["split"] if self.sharded else {}
        unsettled = self.unsettled()
        settled = {file: classes for file, classes in self.seconds.items() if file not in unsettled}
        times = merged_times(table, settled, self.ran, split, self.classes)
        ran_files = {file_of(nodeid) for nodeid in self.ran} - unsettled
        # a file measured in part (split, or with classes outside the run's) never lowers its peak
        partial = {file for file in ran_files if file in split
                   or (self.classes is not None and not set(table.get(file, {})) <= self.classes)}
        peaks = json.loads(FILE_MEMORY.read_text())
        peaks.update({file: max(round(peak, 1), peaks.get(file, 0.0) if file in partial else 0.0)
                      for file, peak in self.peaks.items() if file in ran_files})
        peaks = {file: peaks[file] for file in suite_files() if file in peaks}
        FILE_TIMES.write_text(json.dumps(times, indent=1) + "\n")
        FILE_MEMORY.write_text(json.dumps(peaks, indent=1, sort_keys=True) + "\n")
        writer.line(WRITTEN + (f", expected failures: {sorted(self.expected)}" if self.expected else "")
                    + (f", kept the old rows of {sorted(unsettled)}" if unsettled else ""), yellow=True)

    def pytest_terminal_summary(self, terminalreporter):
        if self.rss_reset_failed:
            terminalreporter.write_line(f"WARNING: --write-file-times could not write {CLEAR_REFS} "
                                        "(no peaks recorded for affected files)", yellow=True)


def time_class(item):
    """The class of a test by its markers (never its keywords, which hold parametrize ids): release, else lean, else
    slow, else fast."""
    return next((kind for kind in ("release", "lean", "slow") if item.get_closest_marker(kind)), "fast")


def measured(seconds):
    """A recorded duration: rounded, and never 0 for something that ran."""
    return max(round(seconds, 1), 0.1)


def class_seconds(value):
    """A class's seconds in `file_times.json`: its number, or the sum of its tests' rows (a file above
    `SPLIT_SECONDS`)."""
    return math.fsum(value.values()) if isinstance(value, dict) else value


def merged_times(table, seconds, ran, split=None, selected=None):
    """``table`` with each file of ``seconds`` (file -> class -> test -> s; ``ran``: node ids whose call ran) rebuilt
    per class: measured if a test of it ran, else the old value if collected, else dropped; a class outside the run's
    ``selected`` classes (`CLASS_SELECTIONS`; None: all) keeps its old value. A file above `SPLIT_SECONDS`, or in
    ``split`` (file -> all its tests, split across `--shard` machines), is recorded per test, keeping other machines'
    rows for its tests."""
    split = split or {}
    merged = {file: dict(classes) for file, classes in table.items()}
    for file, classes in seconds.items():
        old = table.get(file, {})
        numbers, rows = {}, {}
        for kind in sorted(classes.keys() | (old.keys() if file in split else set())):
            tests = classes.get(kind, {})
            ran_here = {name: value for name, value in tests.items() if f"{file}::{name}" in ran}
            old_rows = old.get(kind) if isinstance(old.get(kind), dict) else {}
            kept = {name: value for name, value in old_rows.items()
                    if name not in ran_here and name in split.get(file, tests)}
            if ran_here:
                numbers[kind] = measured(math.fsum(tests.values()))
            elif kind in old and (tests or kept or not old_rows):
                numbers[kind] = round(class_seconds(old[kind]), 1)
            else:
                continue
            rows[kind] = dict(sorted({**kept, **{name: measured(value) for name, value in ran_here.items()}}.items()))
        others = {kind: value for kind, value in old.items() if selected is not None and kind not in selected}
        total = math.fsum([*numbers.values(), *map(class_seconds, others.values())])
        per_test = file in split or total > SPLIT_SECONDS
        merged[file] = dict(sorted({**others, **{kind: rows[kind] if per_test and rows[kind] else number
                                                 for kind, number in numbers.items()}}.items()))
    return dict(sorted(merged.items()))


def merged_shards(times, peaks, shards):
    """The tables after the machines' changed rows ``shards`` ((times rows, peak rows, collected ids) each), pruned to
    the suite: a split file's test rows come from the machine that collected the test, its peak is the largest."""
    times, peaks = dict(times), dict(peaks)
    for file in sorted({file for rows, _, _ in shards for file in rows}):
        rows = [(row[file], {nodeid.split("::", 1)[1] for nodeid in ids if file_of(nodeid) == file})
                for row, _, ids in shards if file in row]
        merged = {}
        for kind in sorted({kind for row, _ in rows for kind in row}):
            values = [(row[kind], names) for row, names in rows if kind in row]
            tables = [(value, names) for value, names in values if isinstance(value, dict)]
            if not tables:
                merged[kind] = values[0][0]
                continue
            # a machine's number means none of its tests of the class ran (the old value): the rows supersede it
            tests: dict = {}
            for value, _ in tables:     # fills only the names no collecting machine reports (the update below wins)
                for name, seconds in value.items():
                    tests.setdefault(name, seconds)
            for value, names in tables:
                tests.update({name: seconds for name, seconds in value.items() if name in names})
            merged[kind] = dict(sorted(tests.items()))
        times[file] = merged
    for file in {file for _, rows, _ in shards for file in rows}:
        peaks[file] = max(rows[file] for _, rows, _ in shards if file in rows)
    suite = set(suite_files())
    return ({file: row for file, row in sorted(times.items()) if file in suite},
            {file: peaks[file] for file in sorted(peaks) if file in suite})


def check_core_built() -> None:
    """The suite needs the verified core: without it every position read is TOP and derived exponents differ from
    execution. Tests of the conservative path switch the core off in-process."""
    if not core.available():
        raise pytest.UsageError(f"the verified core is not built ({core.LIBRARY}): run python tools/build_core.py")


def pytest_configure(config):
    check_core_built()
    budget = config.getoption("memory_budget")
    if budget is not None and (not math.isfinite(budget) or budget <= 0):
        raise pytest.UsageError("--memory-budget needs a positive, finite number of GiB")
    if budget is None and sys.platform != "linux" and config.getoption("dist", None) == "loadfile":
        raise pytest.UsageError("--dist loadfile off Linux needs --memory-budget GiB (no MemTotal default)")
    config.stash[FREEZING] = gc.get_freeze_count() == 0     # a caller's own freeze (an outer run's) is left alone
    for line in ("lean: runs Lean (`lake`); deselect with -m 'not lean'",
                 "slow: takes more than ~10 s; deselect with -m 'not slow'",
                 "release: runs only with --release (the release verification, README's Release)",
                 "corpus: needs tests/requirements-corpus.txt (aborts when missing)",
                 "full_replica: asserts the full frontier replicas' exact configuration; skipped under --replicas "
                 "reduced",
                 "torch_threads(count): run the test (or module) with this many torch intra-op threads",
                 "shares(key): the tests of a module with the same key run consecutively (`tests.cached.single`)"):
        config.addinivalue_line("markers", line)
    shard = config.getoption("shard")
    if shard is not None:
        parse_shard(shard)
    if hasattr(config, "workerinput"):
        config.stash[prebuild.RUN_NONCE] = config.workerinput["run_nonce"]
    else:
        config.stash[prebuild.RUN_NONCE] = uuid.uuid4().hex
        os.environ["DISK_CACHE_SOURCE_KEY"] = disk_cache.build_key(disk_cache.default_sources())
    prebuild.guard()
    config.pluginmanager.register(UnsureFiles(), "unsure files")
    if not config.option.collectonly:
        config.pluginmanager.register(Prebuild(config), "prebuild")
    if config.getoption("expect_failure") and not config.getoption("write_file_times"):
        raise pytest.UsageError("--expect-failure needs --write-file-times")
    selection = config.option.markexpr in CLASS_SELECTIONS
    if selection and config.getoption("release"):     # `run_classes` would deselect the release tier
        raise pytest.UsageError(f"-m {config.option.markexpr!r} selects its classes, not --release's")
    if config.getoption("write_file_times"):
        partial = [flag for flag, dest in PARTIAL_RUN_OPTIONS if getattr(config.option, dest, None)
                   and not (dest == "markexpr" and selection)]
        partial += [arg for arg in config.args if "::" in arg]      # a node id runs part of its file
        if config.getoption("replicas") != "full":      # the full-replica tests would record near-zero times
            partial.append("--replicas " + config.getoption("replicas"))
        if partial:
            raise pytest.UsageError(f"--write-file-times needs a complete run, not {', '.join(partial)}")
        if not hasattr(config, "workerinput"):      # under xdist only the controller sees every report and writes
            config.pluginmanager.register(FileTimes(config.getoption("expect_failure"),
                                                    config.getoption("shard") is not None, run_classes(config)))
    ref, map_path = config.getoption("changed_since"), config.getoption("select_from_map")
    if ref is not None and map_path is not None:
        raise pytest.UsageError("--changed-since and --select-from-map are two selections: give one")
    worker = getattr(config, "workerinput", None)    # computed once, by the controller; xdist workers get it as input
    if ref is not None:
        config.stash[CHANGED_SELECTION] = worker["changed_selection"] if worker else changed_selection(ref)
    if map_path is not None:
        config.stash[MAP_SELECTION] = worker["map_selection"] if worker else map_selection(map_path, config)


def changed_selection(ref):
    """The test files a change since ``ref`` can affect (a test file named on the command line runs regardless)."""
    try:
        changed = test_select.changed_since(ref, ROOT)
    except subprocess.CalledProcessError as error:
        raise pytest.UsageError(f"--changed-since {ref}: {error.stderr.strip()}") from None
    return test_select.Graph(ROOT).select(changed)


def map_selection(path, config):
    """The test files the dependency map at ``path`` selects (the map is the full suite's, at `--replicas full`)."""
    if config.getoption("replicas") != "full":
        raise pytest.UsageError("--select-from-map: the map is recorded with --replicas full")
    try:
        return list(dep_map.map_select(dep_map.read_map(path), len(config.getoption("tx", None) or ()), ROOT))
    except (subprocess.CalledProcessError, RuntimeError, ValueError) as error:
        raise pytest.UsageError(f"--select-from-map: {getattr(error, 'stderr', None) or error}") from None


@pytest.hookimpl(wrapper=True)
def pytest_runtest_protocol(item, nextitem):
    """After a module's last item, once its fixtures are released: `module_boundary` (freezing the survivors spares
    later collections walking them: ~9 % of a derivation-heavy file's time)."""
    config = item.config
    last = nextitem is None or nextitem.module is not item.module
    if config.getoption("write_file_times") and sys.platform == "linux":
        if RSS_RESET not in config.stash:
            try:
                CLEAR_REFS.write_text("5")
            except OSError:
                config.stash[RSS_RESET] = False
            else:
                config.stash[RSS_RESET] = True
        if last:
            item.stash[RSS_RESET] = config.stash[RSS_RESET]
            del config.stash[RSS_RESET]
    with prebuild.running(item):
        result = yield
    if last:
        module_boundary(config)
    return result


@pytest.hookimpl(wrapper=True)
def pytest_pyfunc_call(pyfuncitem):
    pyfuncitem.user_properties.append((CALLED, True))
    return (yield)


@pytest.hookimpl(wrapper=True, tryfirst=True)
def pytest_runtest_teardown(item):
    result = yield
    if RSS_RESET in item.stash:
        peak = proc_gib("/proc/self/status", "VmHWM:") if item.stash[RSS_RESET] else None
        item.user_properties.append((PEAK_RSS, peak))
    return result


def proc_gib(path, field):
    with open(path) as lines:
        return next(int(line.split()[1]) / 2**20 for line in lines if line.startswith(field))


def pytest_unconfigure(config):
    if config.stash.get(FREEZING, False):
        gc.unfreeze()       # `module_boundary`'s freezes end with the run


def module_boundary(config):
    """A module's end, in every run: cached values and a failure's frames dropped, every cyclic garbage collected (also
    among survivors of earlier boundaries since released), the freed pages returned; in a run that owns its freezes
    (`FREEZING`), the survivors frozen out of later collections."""
    sys.last_exc = sys.last_type = sys.last_value = sys.last_traceback = None
    cached.clear()
    freezing = config.stash[FREEZING]
    if freezing:
        gc.unfreeze()
    gc.collect()
    if freezing:
        gc.freeze()
    release_freed_memory()


@pytest.hookimpl(optionalhook=True)
def pytest_configure_node(node):
    node.workerinput["run_nonce"] = node.config.stash[prebuild.RUN_NONCE]
    if node.config.getvalue("dist") == "loadfile":
        _, node.workerinput["heavy_peaks"], _ = memory_plan(node.config, node.workerinput["workercount"])
    if CHANGED_SELECTION in node.config.stash:
        node.workerinput["changed_selection"] = node.config.stash[CHANGED_SELECTION]
    if MAP_SELECTION in node.config.stash:
        node.workerinput["map_selection"] = node.config.stash[MAP_SELECTION]


def pytest_ignore_collect(collection_path, config):
    selected = config.stash.get(CHANGED_SELECTION, None)
    if selected is None or collection_path.parent != ROOT / "tests" or not collection_path.name.startswith("test_"):
        return None
    return True if collection_path.relative_to(ROOT).as_posix() not in selected else None


def parse_shard(text):
    """`I/N` as (I, N) with 1 <= I <= N."""
    try:
        index, count = map(int, text.split("/"))
    except ValueError:
        raise pytest.UsageError(f"--shard expects I/N with integers, got {text!r}") from None
    if not 1 <= index <= count:
        raise pytest.UsageError(f"--shard I/N needs 1 <= I <= N, got {text!r}")
    return index, count


def file_weights(times, files, classes=None):
    """Seconds per file: the sum over its ``classes`` (file -> class names; default every class the table has of it).
    A file with none of them in the table weighs the median of the others (1.0 if none). Table entries without a
    file are ignored."""
    kept = {file: [class_seconds(value) for kind, value in times[file].items()
                   if classes is None or kind in classes.get(file, ())]
            for file in files if file in times}
    known = {file: math.fsum(seconds) for file, seconds in kept.items() if seconds}     # exact: same on every Python
    default = statistics.median(known.values()) if known else 1.0
    return {file: known.get(file, default) for file in files}


def run_classes(config):
    """The time classes a run executes: a class selection's (`CLASS_SELECTIONS`), else all; release only under
    ``--release``."""
    classes = CLASS_SELECTIONS.get(config.option.markexpr, TIME_CLASSES)
    return classes if config.getoption("release") else classes - {"release"}


def class_rows(times, classes):
    """``times`` with only the rows of ``classes``."""
    return {file: {kind: value for kind, value in row.items() if kind in classes} for file, row in times.items()}


def shard_weights(times, files, classes, collected):
    """`file_weights` for `--shard` over the run's ``classes`` (`run_classes`): a file without a test of them in the
    run's collection (``collected``: its files) weighs nothing, one without rows of them the unknown file's median."""
    weights = file_weights(class_rows(times, classes), files)
    return {file: weight if file in collected else 0.0 for file, weight in weights.items()}


def assign_shards(weights, count):
    """Unit -> 0-based shard by greedy longest-processing-time (ties: key, then lowest shard)."""
    loads = [0.0] * count
    shard_of = {}
    for file in sorted(weights, key=lambda file: (-weights[file], file)):
        shard = loads.index(min(loads))
        shard_of[file] = shard
        loads[shard] += weights[file]
    return shard_of


def seconds_per_test(times, file, nodeids, weight):
    """Node id -> seconds of ``file``'s tests ``nodeids``: its recorded row; the others share evenly what ``weight``
    leaves (a class recorded as one number), or weigh the median row if it leaves nothing (tests added since)."""
    rows = {name: seconds for value in times.get(file, {}).values() if isinstance(value, dict)
            for name, seconds in value.items()}
    names = {nodeid: nodeid.split("::", 1)[1] for nodeid in nodeids}
    unrecorded = [nodeid for nodeid, name in names.items() if name not in rows]
    left = weight - math.fsum(rows[name] for name in names.values() if name in rows)
    default = (left / len(unrecorded) if left > 0 else statistics.median(rows.values())) if unrecorded else 0.0
    return {nodeid: rows.get(name, default) for nodeid, name in names.items()}


def split_units(times, weights, nodeids, shares):
    """(node id -> unit, unit -> seconds) of ``nodeids`` in files above `SPLIT_SECONDS` (``weights``): pieces (a
    ``shares`` group, keyed by ``shares``; a test function; each test of a function above the threshold) peel off
    heaviest first (ties: key) while the rest is above it and holds two pieces; the rest keeps the file's name. Each
    unit recomputes the module fixtures it shares, hence no finer split."""
    by_file: dict = {}
    for nodeid in nodeids:
        by_file.setdefault(file_of(nodeid), []).append(nodeid)
    unit_of, unit_seconds = {}, {}
    for file, tests in sorted(by_file.items()):
        if not weights[file] > SPLIT_SECONDS:
            continue
        seconds = seconds_per_test(times, file, tests, weights[file])

        def weight(members):
            return math.fsum(seconds[nodeid] for nodeid in members)
        functions: dict = {}
        pieces: dict = {}
        for nodeid in tests:
            if nodeid in shares:
                pieces.setdefault(f"{file} shares {shares[nodeid]}", []).append(nodeid)
            else:
                functions.setdefault(nodeid.split("[", 1)[0], []).append(nodeid)
        for function, members in functions.items():
            pieces.update({nodeid: [nodeid] for nodeid in members} if weight(members) > SPLIT_SECONDS
                          else {function: members})
        rest = sorted(pieces, key=lambda key: (-weight(pieces[key]), key))
        while len(rest) > 1 and weight([nodeid for key in rest for nodeid in pieces[key]]) > SPLIT_SECONDS:
            unit = rest.pop(0)
            unit_of.update(dict.fromkeys(pieces[unit], unit))
            unit_seconds[unit] = weight(pieces[unit])
        remainder = [nodeid for key in rest for nodeid in pieces[key]]
        unit_of.update(dict.fromkeys(remainder, file))
        unit_seconds[file] = weight(remainder)
    return unit_of, unit_seconds


def shares_of(items):
    """Node id -> the key of its ``shares`` mark, for the items carrying one."""
    return {item.nodeid: repr(mark.args) for item in items if (mark := item.get_closest_marker("shares"))}


def reader_units(readers, unit_of):
    """Unit -> its `--shard` unit: the units (``unit_of``: node id -> unit, else its file) holding readers of a shared
    build (``readers``, `prebuild.readers`) are one unit, joined with the unit of any other build one of them reads, so
    each build is read, and built, in one shard."""
    joined_of: dict = {}
    for build in sorted(readers):
        units = {unit_of.get(nodeid, file_of(nodeid)) for nodeid in readers[build]}
        joined = {build, *(joined_of[unit] for unit in units if unit in joined_of)}
        joined_of = {unit: build if into in joined else into for unit, into in joined_of.items()}
        joined_of.update(dict.fromkeys(units, build))
    return {unit: f"shared build {build}" for unit, build in joined_of.items()}


def shard_units(weights, unit_of):
    """The weights summed per unit: a unit's own, unless ``unit_of`` names another. Summed exactly (`math.fsum`), so
    the machines and xdist workers, whose hash seeds order the files differently, assign the same shards."""
    members: dict = {}
    for unit, weight in weights.items():
        members.setdefault(unit_of.get(unit, unit), []).append(weight)
    return {unit: math.fsum(unit_weights) for unit, unit_weights in members.items()}


def shard_plan(items, times, count, classes):
    """(node id -> its `--shard` unit, unit -> 0-based shard, file -> tests of each split file) for the collection
    ``items``: every test file on disk weighed by the rows of the run's ``classes`` (`shard_weights`), the long ones
    split (`split_units`), the units reading a shared build joined (`reader_units`) unless every machine builds its own
    identical copy (`prebuild.PER_MACHINE`)."""
    weights = shard_weights(times, suite_files(), classes, {file_of(item.nodeid) for item in items})
    split, split_seconds = split_units(class_rows(times, classes), weights, [item.nodeid for item in items],
                                       shares_of(items))
    joined = reader_units({build: ids for build, ids in prebuild.readers(items).items()
                           if build not in prebuild.PER_MACHINE}, split)
    unit_of = {}
    for item in items:
        unit = split.get(item.nodeid, file_of(item.nodeid))
        unit_of[item.nodeid] = joined.get(unit, unit)
    tests: dict = {}
    for nodeid in split:
        tests.setdefault(file_of(nodeid), []).append(nodeid.split("::", 1)[1])
    return unit_of, assign_shards(shard_units(weights | split_seconds, joined), count), tests


def suite_files():
    files = (ROOT / "tests").glob("test_*.py")  # test-select: names only
    return [path.relative_to(ROOT).as_posix() for path in files]


class UnsureFiles:
    """The test files whose collection was skipped or failed in this process."""

    def __init__(self):
        self.files = set()

    def pytest_collectreport(self, report):
        if report.nodeid.endswith(".py") and report.outcome != "passed":
            self.files.add(report.nodeid)


def select_shard(config, items):
    """Keep the items of this shard's units (`shard_plan`). The assignment covers every test file on disk, never only
    the collected ones, so the shards stay disjoint and complete whatever `-m` or `-k` deselects (after this hook).
    Condition: every machine collects the same node ids and ``shares`` keys, since
    the split units and the readers of a shared build are read off the collection; a file whose collection was skipped
    or failed here is a usage error."""
    index, count = parse_shard(config.getoption("shard"))
    unsure = sorted(config.pluginmanager.get_plugin("unsure files").files)
    if unsure:
        raise pytest.UsageError(f"--shard: the collection of {unsure} was skipped or failed, so its readers of a "
                                "shared build are unknown and the machines may split the suite differently")
    outside = sorted({file_of(item.nodeid) for item in items} - set(suite_files()))
    if outside:
        raise pytest.UsageError(f"--shard only splits tests/test_*.py files, got {outside}")
    unit_of, shard_of, split = shard_plan(items, json.loads(FILE_TIMES.read_text()), count, run_classes(config))
    config.stash[SHARD_PLAN] = {"split": split}
    kept, dropped = [], []
    for item in items:
        (kept if shard_of[unit_of[item.nodeid]] == index - 1 else dropped).append(item)
    config.hook.pytest_deselected(items=dropped)
    items[:] = kept


def memory_plan(config, workers):
    """The budget and heavy-file peaks in GiB, plus all files with recorded peaks."""
    if MEMORY_PLAN not in config.stash:
        budget = config.getvalue("memory_budget")
        if budget is None and sys.platform == "linux":
            budget = proc_gib("/proc/meminfo", "MemTotal:") - 1.5
        peaks = {}
        heavy = {}
        if budget is not None:
            peaks = json.loads(FILE_MEMORY.read_text())
            heavy = {file: peak for file, peak in peaks.items() if peak > budget / workers}
        config.stash[MEMORY_PLAN] = budget, heavy, set(peaks)
    return config.stash[MEMORY_PLAN]


@pytest.hookimpl(optionalhook=True)
def pytest_xdist_node_collection_finished(node, ids):
    """Every worker's time classes, ``shares`` keys and `--shard` plan (they must agree), kept for
    `LongestScopeFirst`'s first assignment and `FileTimes`."""
    shard = ((SHARD_PLAN, "shard"),) if node.config.getoption("shard") else ()
    for key, what in ((CLASSES, "classes"), (SHARES, "shares"), *shard):
        found = json.loads(published(node.config, node.workerinput["workerid"], what).read_text())
        assert node.config.stash.setdefault(key, found) == found, f"the workers' collections differ in their {what}"


@pytest.hookimpl(optionalhook=True)
def pytest_xdist_make_scheduler(config, log):
    if config.getvalue("dist") != "loadfile":
        return None
    from xdist.scheduler import LoadFileScheduling

    class LongestScopeFirst(LoadFileScheduling):
        """Start the heavy scope first, then admit workers as memory allows and hand out light scopes by duration. A
        light file above `SPLIT_SECONDS` is several scopes (`split_units`); the heavy files stay whole, in one scope."""

        def __init__(self, config, log):
            super().__init__(config, log)
            self.budget, self.heavy, _ = memory_plan(config, self.numnodes)
            self.light_share = self.budget / self.numnodes if self.budget is not None else 0.0
            self.weights = None
            self.unit_of = {}
            self.last = None

        def _split_scope(self, nodeid):
            file = file_of(nodeid)
            return HEAVY_SCOPE if file in self.heavy else self.unit_of.get(nodeid, file)

        def _plan(self):
            """Weigh the scopes and split the long light files, once."""
            if self.weights is not None:
                return
            collection = self.collection or next(iter(self.registered_collections.values()))
            files = sorted({*suite_files(), *map(file_of, collection)})
            times = json.loads(FILE_TIMES.read_text())
            weights = file_weights(times, files, self.config.stash[CLASSES])
            light = [nodeid for nodeid in collection if file_of(nodeid) not in self.heavy]
            self.unit_of, unit_seconds = split_units(times, weights, light, self.config.stash[SHARES])
            self.weights = weights | unit_seconds
            self.last = {self._split_scope(nodeid) for build, nodeids in self.config.stash[READERS].items()
                         if build not in prebuild.ON_DEMAND for nodeid in nodeids}

        def schedule(self):
            self._plan()
            super().schedule()

        def _assign_work_unit(self, node):
            scope = HEAVY_SCOPE
            if scope not in self.workqueue or not self._heavy_fits(self.workqueue[scope], node):
                scope = self._light_scope(node)
                if scope is None:
                    return
            self.workqueue.move_to_end(scope, last=False)
            super()._assign_work_unit(node)

        def _light_scope(self, node):
            assigned = self.assigned_work[node]
            if len(self.workqueue) == 1 and HEAVY_SCOPE in self.workqueue:
                live = [other for other in self.assigned_work if other is not node and not other.shutting_down]
                if assigned and self._pending_of(assigned) <= 1 and live:
                    node.shutdown()  # xdist needs a next item or shutdown to run a worker's last queued item.
                return None     # the last live worker waits to take the heavy scope (`_admit_waiting`)
            if not assigned and self.heavy:
                heavy = next((work[HEAVY_SCOPE] for work in self.assigned_work.values() if HEAVY_SCOPE in work), {})
                if not self._heavy_fits(heavy):
                    return None
            self._plan()
            # Light readers go last to give the background build more time.
            return min((scope for scope in self.workqueue if scope != HEAVY_SCOPE),
                       key=lambda scope: (scope in self.last, -self.weights[scope], scope))

        def _heavy_fits(self, unit, recipient=None):
            """Whether this heavy unit fits on its recipient, or alongside one more light worker."""
            peak = max((self.heavy[file_of(nodeid)] for nodeid, done in unit.items() if not done), default=0.0)
            if not peak:
                return True
            light_workers = sum(node is not recipient and HEAVY_SCOPE not in work and self._pending_of(work) > 0
                                for node, work in self.assigned_work.items())
            light_workers += recipient is None
            return not light_workers or peak + light_workers * self.light_share <= self.budget

        def _reschedule(self, node):
            if node not in self.registered_collections:  # A replacement may still be collecting.
                return
            work = self.assigned_work[node]
            waiting = not work
            super()._reschedule(node)
            if waiting and self._pending_of(work) == 1:
                super()._reschedule(node)  # A worker needs a next item or shutdown to run its first item.

        def _admit_waiting(self):
            if self.heavy and self.workqueue:
                for node, work in self.assigned_work.items():
                    if not node.shutting_down and self._pending_of(work) <= 1:
                        self._reschedule(node)

        def mark_test_complete(self, node, item_index, duration=0):
            super().mark_test_complete(node, item_index, duration)
            self._admit_waiting()

        def remove_node(self, node):
            workload = self.assigned_work[node]
            crashed = next((nodeid for unit in workload.values() for nodeid, done in unit.items() if not done), None)
            if crashed:
                workload[self._split_scope(crashed)][crashed] = True    # xdist would re-queue it for the next worker
                for scope in [scope for scope, unit in workload.items() if all(unit.values())]:
                    del workload[scope]     # xdist re-queues every unit: a finished one goes out empty, and hangs
            super().remove_node(node)
            self._admit_waiting()
            return crashed
    return LongestScopeFirst(config, log)


def is_slow(nodeid):
    return nodeid in SLOW or nodeid.split("[", 1)[0] in SLOW


def corpus_distributions():
    """The distribution names of `requirements-corpus.txt`."""
    with open(CORPUS_REQUIREMENTS) as lines:
        specs = [line.split("#")[0].strip() for line in lines]
    return [Requirement(spec).name for spec in specs if spec]


def missing_corpus_packages():
    """The distributions of `requirements-corpus.txt` that are not installed."""
    missing = []
    for name in corpus_distributions():
        try:
            importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            missing.append(name)
    return missing


def classes_of(items):
    """File -> the time classes of its items."""
    found: dict = {}
    for item in items:
        found.setdefault(file_of(item.nodeid), set()).add(time_class(item))
    return {file: sorted(kinds) for file, kinds in found.items()}


@pytest.hookimpl(tryfirst=True)     # a worker publishes before xdist reports its collection
def pytest_collection_finish(session):
    """An xdist worker publishes the time classes and ``shares`` keys of its collection; aborts the run (never skips)
    when a selected ``corpus`` test lacks a package of `requirements-corpus.txt`, or ``TE_REQUIRE_LEAN=1`` and a
    selected ``lean`` test has no `lake`."""
    config = session.config
    if hasattr(config, "workerinput"):
        worker = config.workerinput["workerid"]
        published(config, worker, "classes").write_text(json.dumps(classes_of(session.items)))
        published(config, worker, "shares").write_text(json.dumps(shares_of(session.items)))
        if SHARD_PLAN in config.stash:
            published(config, worker, "shard").write_text(json.dumps(config.stash[SHARD_PLAN]))
    if any(item.get_closest_marker("corpus") for item in session.items) and (missing := missing_corpus_packages()):
        raise pytest.UsageError(f"corpus tests are selected but {missing} are not installed: "
                                "pip install -r tests/requirements-corpus.txt")
    if lean_required() and LAKE is None and any(item.get_closest_marker("lean") for item in session.items):
        raise pytest.UsageError("TE_REQUIRE_LEAN=1 but `lake` is not on PATH and Lean tests are selected")


def pytest_terminal_summary(terminalreporter):
    lean_skip = f"Skipped: {LEAN_SKIP_REASON}"
    skipped = sum(report.longrepr[2] == lean_skip for report in terminalreporter.stats.get("skipped", ()))
    terminalreporter.write_line(f"lean skips: {skipped}")
    stash = terminalreporter.config.stash
    budget, _, measured = stash.get(MEMORY_PLAN, (None, {}, set()))
    if budget is not None:
        missing = stash.get(CLASSES, {}).keys() - measured
        terminalreporter.write_line(f"--memory-budget: collected files without a recorded peak (counted light) "
                                    f"= {len(missing)}")


@pytest.hookimpl(wrapper=True, tryfirst=True)
def pytest_collection_modifyitems(config, items):
    for item in items:
        if any(m.kwargs.get("reason") == LEAN_SKIP_REASON for m in item.iter_markers("skipif")):
            item.add_marker(pytest.mark.lean)
        if is_slow(item.nodeid):
            item.add_marker(pytest.mark.slow)
        if config.getoption("replicas") == "reduced" and item.get_closest_marker("full_replica"):
            item.add_marker(pytest.mark.skip(reason="full_replica: needs --replicas full"))
        item.user_properties.append((TIME_CLASS, time_class(item)))
    # the classes the run does not execute go before the shard plan, which weighs only the others (`run_classes`)
    classes = run_classes(config)
    outside = [item for item in items if time_class(item) not in classes]
    items[:] = [item for item in items if time_class(item) in classes]
    config.hook.pytest_deselected(items=outside)
    if config.getoption("shard") is not None:
        select_shard(config, items)
    if MAP_SELECTION in config.stash:
        deselect_unmapped(config, items)
    items[:] = grouped_by_share(items)
    # the files with slow tests first (`--dist loadfile` orders its scopes by file_times.json itself)
    slow_files = {file_of(item.nodeid) for item in items if item.get_closest_marker("slow")}
    items.sort(key=lambda item: file_of(item.nodeid) not in slow_files)
    result = yield
    heavy = getattr(config, "workerinput", {}).get("heavy_peaks", {})
    if heavy:
        def order(item):
            file = file_of(item.nodeid)
            return (-heavy[file], file) if file in heavy else (0, "")
        items.sort(key=order)
    return result


def deselect_unmapped(config, items):
    """Keep the items of the map-selected files; the others are deselected, never left uncollected, so every process
    imports what a full run's does."""
    selected = set(config.stash[MAP_SELECTION])
    dropped = [item for item in items if file_of(item.nodeid) not in selected]
    config.hook.pytest_deselected(items=dropped)
    items[:] = [item for item in items if file_of(item.nodeid) in selected]


def grouped_by_share(items):
    """``items`` with each module's ``shares`` items moved together, each key's at its first one's place (the others
    keep their order)."""
    first = {}
    for index, item in enumerate(items):
        mark = item.get_closest_marker("shares")
        first.setdefault((file_of(item.nodeid), mark.args) if mark else index, index)

    def place(pair):
        index, item = pair
        mark = item.get_closest_marker("shares")
        return (first[file_of(item.nodeid), mark.args] if mark else index), index
    return [item for _, item in sorted(enumerate(items), key=place)]


@contextmanager
def torch_threads(count):
    """Small matrices: few intra-op threads are faster, in particular on a loaded machine (restored afterwards). Under
    `-n 4` on 4 cores a worker has one thread already (`OMP_NUM_THREADS`): ``torch_threads(1)`` changes serial runs."""
    threads = torch.get_num_threads()
    torch.set_num_threads(count)
    try:
        yield
    finally:
        torch.set_num_threads(threads)


@pytest.fixture(scope="module")
def one_thread():
    """One torch thread for a module that opts in with `pytestmark = pytest.mark.usefixtures("one_thread")`."""
    with torch_threads(1):
        yield


@pytest.fixture(autouse=True)
def _marked_torch_threads(request):
    """`@pytest.mark.torch_threads(n)` on a test, or `pytestmark` on a module: that test runs with n threads. Any test's
    own setting is undone after it (an experiment's ``main`` sets its own count; kept, it oversubscribes the worker's
    cores for every later test)."""
    marker = request.node.get_closest_marker("torch_threads")
    if marker:
        assert len(marker.args) == 1 and isinstance(marker.args[0], int) and not marker.kwargs, (
            f"torch_threads takes exactly one int (the thread count), got {marker.args} {marker.kwargs}")
    with torch_threads(marker.args[0] if marker else torch.get_num_threads()):
        yield


@pytest.fixture(autouse=True)
def _primitive_instances_unchanged():
    """Fails a test that leaves an attribute on a registered primitive instance, after resetting the instances."""
    from tests import primitive_leaks
    before = primitive_leaks.snapshot()
    yield
    leaked = primitive_leaks.restored(before)
    if leaked:
        pytest.fail(f"left on primitive instances (patch through vars(instance) instead): {', '.join(leaked)}")


@pytest.fixture(scope="session")
def replica_tier(pytestconfig):
    """The frontier replicas of this run (``--replicas``): "full" or "reduced"."""
    return pytestconfig.getoption("replicas")


@pytest.fixture(autouse=True, scope="session")
def _disk_cache_root(pytestconfig):
    """Where the processes of this run share `tests.disk_cache` entries (`cache_root`; entries are keyed on their
    sources, so a ``DISK_CACHE_ROOT`` directory may outlive the run)."""
    if disk_cache.ROOT is None:
        disk_cache.ROOT = cache_root(pytestconfig)


def release_freed_memory():
    """Give glibc's freed-but-unreturned heap pages back to the OS (no-op elsewhere). A worker's RSS otherwise only
    grows over its files: after a module the live objects are the same, but the heap keeps ~3x as many pages."""
    if sys.platform == "linux" and platform.libc_ver()[0] == "glibc":
        ctypes.CDLL("libc.so.6").malloc_trim(0)


@pytest.fixture(autouse=True)
def markers_restored():
    """The `multiplier` markers' process-global values (`Traced.set_multipliers`) as a test found them after it."""
    from tensor_engine import frontend
    saved = dict(frontend._MULTIPLIERS)
    yield
    frontend._MULTIPLIERS.clear()
    frontend._MULTIPLIERS.update(saved)


@pytest.fixture
def isolated_markers(markers_restored):
    """The marker values empty for a test."""
    from tensor_engine import frontend
    frontend._MULTIPLIERS.clear()

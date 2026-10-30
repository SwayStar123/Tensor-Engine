"""Test-suite configuration: markers and shared fixtures.

Markers only select tests; an unmarked run executes everything.
  * ``lean``: the test runs Lean (`lake`). Derived from `tests.lean_runner.requires_lean`, which every Lean test
    carries, so `-m "not lean"` drops them all.
  * ``slow``: the test takes more than ~10 s (measured; the list is `SLOW` below).
  * ``reference``: the test compares against a reference implementation (the `prodigyopt` package or a clone under
    `references/`); `-m "not reference"` drops them where none is installed.

Useful runs (the dev extra installs pytest-xdist; `--basetemp` avoids a stale per-user temp directory):

    python -m pytest                                          # everything, serial
    python -m pytest -n 8 --dist loadfile --basetemp=<dir>    # parallel; one worker per file (module fixtures are
                                                              # computed once per file, not once per test)
    python -m pytest -m "not lean"                            # no Lean toolchain needed
    python -m pytest -m "not slow and not lean"               # the quick loop
Lean tests need `lake` on PATH, otherwise they skip.
"""
import pytest
import torch

from tests.lean_runner import LEAN_SKIP_REASON

# node ids (file::test, without parameters) of the tests that take more than ~10 s (measured serially in the full run
# of the maintenance pass and review cleanup, on this machine; the Lean tests are `lean`, not listed here)
SLOW = frozenset(f"tests/{name}" for name in (
    "test_behaviour_dump.py::test_derivation_behaviour_matches_golden",
    "test_behaviour_dump_execution.py::test_execution_behaviour_matches_golden",
    "test_claims_adam_batch.py::test_adam_batch_limit",
    "test_claims_adam_limit.py::test_adam_t_steps_limit",
    "test_claims_adam_relu.py::test_limit_has_no_atom_at_the_kinks",
    "test_claims_limits.py::test_gp_kernel_recursion_numeric",
    "test_claims_limits.py::test_netsor_master_theorem_numeric",
    "test_claims_muon_limit.py::test_muon_limit_numeric",
    "test_claims_nonsmooth.py::test_relu_mlp_init_limit_numeric",
    "test_claims_programs.py::test_degenerate_general_programs_numeric",
    "test_claims_programs.py::test_transpose_master_theorem_and_gia_numeric",
    "test_claims_programs.py::test_two_input_mlp_kernel_numeric",
    "test_coherence.py::test_gradient_rules_follow_the_envelopes_jointly",
    "test_confinement_null.py::test_shipped_detector_is_calibrated_on_pure_noise",
    "test_frontier_replicas.py::test_muon_gradients_do_not_grow_with_the_experts",
    "test_frontier_replicas.py::test_replica_derives_without_issues",
    "test_formalization_map.py::test_declared_certificate_bridges_exist_and_cover_every_certified_name",
    "test_hdit.py::test_joint_optimality_is_unchecked_for_multi_axis_derivations",
    "test_hdit.py::test_hdit_depth_from_code_gives_each_stack_its_own_axis",
    "test_hdit.py::test_hdit_stacks_found_by_building_two_depths",
    "test_hdit.py::test_shared_conditioning_couples_stack_depths",
    "test_lr_free.py::test_anytime_detects_confinement_and_then_decays_as_t_to_the_minus_half",
    "test_lr_free.py::test_anytime_fires_at_different_steps_across_conditions",
    "test_lr_free.py::test_anytime_first_check_is_after_one_memory_and_calibrated_on_noise",
    "test_optimizer_state.py::test_muon_resumes_identically_before_and_after_confinement",
    "test_release_dryrun.py::test_advance_plans_the_first_landscape_grid",
    "test_release_dryrun.py::test_collect_reports_every_gate_with_its_status",
    "test_release_dryrun.py::test_download_selects_files_and_tokenized_shards_verify",
    "test_release_dryrun.py::test_every_arm_and_architecture_finishes",
    "test_release_dryrun.py::test_hard_kill_resume_equals_the_uninterrupted_run",
    "test_release_dryrun.py::test_stop_resume_is_bitwise_and_passes_gate_1a3",
    "test_release_advance.py::test_ladder_runs_the_unit_global_seeds_between_the_global_grid_and_the_role_scans",
    "test_release_ladder.py::test_small_then_medium_ladder_in_one_root_gates_each_variant",
    "test_release_slurm.py::test_stage_scripts_submit_repository_relative_paths_from_any_subdirectory",
    "test_release_slurm.py::test_usr1_to_the_batch_shell_checkpoints_requeues_and_the_rerun_finishes",
    "test_release_tools.py::test_gate_1a2_runs_the_real_collect_flow",
    "test_release_tools.py::test_stage2_analysis_dry_run_and_planted_drift",
    "test_release_train.py::test_engine_arm_lint_has_no_unexpected_findings",
    "test_release_train.py::test_hard_kill_after_a_timer_checkpoint_resumes_without_duplicate_records",
    "test_release_train.py::test_real_trainer_steps_every_arm_and_parameter",
    "test_release_train.py::test_release_dims_trace_derives_and_sparse_execution_matches",
    "test_release_train.py::test_two_process_cpu_stop_and_resume_is_bit_exact",
    "test_rulecheck_differential_model.py::test_lean_rule_model_equals_rules_py",
))


def pytest_configure(config):
    for line in ("lean: runs Lean (`lake`); deselect with -m 'not lean'",
                 "slow: takes more than ~10 s; deselect with -m 'not slow'",
                 "reference: compares with a reference implementation that may not be installed"):
        config.addinivalue_line("markers", line)


def pytest_collection_modifyitems(items):
    for item in items:
        if any(m.kwargs.get("reason") == LEAN_SKIP_REASON for m in item.iter_markers("skipif")):
            item.add_marker(pytest.mark.lean)
        if item.nodeid.split("[", 1)[0] in SLOW:
            item.add_marker(pytest.mark.slow)


@pytest.fixture(scope="module")
def one_thread():
    """Small matrices: one intra-op thread is faster, in particular on a loaded machine (restored afterwards).
    A module opts in with `pytestmark = pytest.mark.usefixtures("one_thread")`."""
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(threads)

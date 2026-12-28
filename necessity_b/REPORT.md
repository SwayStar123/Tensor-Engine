# cl-necessity-b: test-necessity cuts, slices N4-N7

Base: origin/cl-bundle-fixes + merges of cl-smart-tests-b, -d1, -d2 (`06d9d30`). Rule: protect the last effective check
(owner rule 2026-12-28). Files changed on cl-codex-tests or cl-longtail-profile were skipped (50 of 203 slice files).
N5.md holds verdicts for four files only (lineage, module_conformance, lint_demo, derivation_certificate); lineage is
off-limits, so N5's other files are untouched.

Per-test decisions (verdict, applied / rejected / gone, surviving check, reason, planted faults) are in the worker
tables `W*.md`; the separate Sonnet review of every applied cut is in `review_*.md`. Review must-fixes were applied
and supersede the worker tables: restored `test_first_step_mhc.py` (profiled refusal), `test_orthogonaliser.py`
(Newton-Schulz facts the engine cites), the nine subleading / CLT-origin tests of `test_tp_lora.py`, the gradient-peak
LayerNorm control, `test_softmax_moments.py::test_peaked_root_uses_the_higher_degree_bracket` (only degree-16 check),
`test_probes.py` (SOAP singular basis); dead helpers, imports, the `skip` parameter of `removed_vocabulary_in` and the
now unread `Witness.highs` (tensor_engine/nondegeneracy.py) removed. Corrected survivor: the uncorrelated-addends cut
in `_b` rests on `test_a_sum_of_independent_lookups_is_sliced_by_their_joint_flip` + the `_sum` plant.

## Before / after (same machine, 4 vCPU; each pair run concurrently, single process; junit total seconds)

| file | slice | before s | after s | Δ s | cuts applied / rejected | pytest before | pytest after |
|---|---|---:|---:|---:|---|---|---|
| test_tp_parity.py | N7 | 343.7 | 112.8 | -230.9 | 8 / 9 | 111 passed | 107 passed |
| test_copies.py | N4 | 233.4 | 118.6 | -114.8 | 10 / 2 | 3 failed, 71 passed | 3 failed, 61 passed |
| test_frontend.py | N6 | 1408.5 | 1325.8 | -82.7 | 30 / 189 | 6 failed, 1146 passed, 9 skipped | 6 failed, 1126 passed, 9 skipped |
| test_gradient_peak.py | N7 | 235.5 | 184.7 | -50.8 | 6 / 1 | 34 passed, 1 xfailed | 35 passed, 1 xfailed |
| test_first_step_alignment.py | N6 | 2995.2 | 2946.5 | -48.7 | 1 / 5 | 26 passed | 25 passed |
| test_tp_limit.py | N7 | 660.9 | 623.7 | -37.2 | 4 / 11 | 140 passed | 133 passed |
| test_module_conformance.py | N5 | 2527.3 | 2490.5 | -36.8 | 9 / 40 | 1 failed, 166 passed | 1 failed, 157 passed |
| test_lint_precision.py | N7 | 246.4 | 210.4 | -36.0 | 9 / 0 | 38 passed | 38 passed |
| test_unread_positions.py | N6 | 452.5 | 417.2 | -35.3 | 1 / 14 | 165 passed | 165 passed |
| test_softmax_moments.py | N4 | 65.7 | 34.0 | -31.7 | 1 / 6 | 32 passed | 31 passed |
| test_claims_rates_general.py | N4 | 33.5 | 2.5 | -31.0 | 3 / 1 | 4 passed | 1 passed |
| test_preconditioner_rank.py | N6 | 225.5 | 195.5 | -30.0 | 2 / 5 | 21 passed | 17 passed |
| test_depth_coherence.py | N4 | 109.2 | 85.3 | -23.9 | 2 / 0 | 12 passed | 10 passed |
| test_release_stage1.py | N7 | 83.9 | 64.1 | -19.8 | 3 / 2 | 5 passed | 2 passed |
| test_identity_streams.py | N4 | 103.6 | 84.8 | -18.8 | 1 / 4 | 39 passed | 37 passed |
| test_measurable_breakit.py | N4 | 24.9 | 7.1 | -17.8 | 2 / 0 | 2 passed | 2 passed |
| test_backward_scale.py | N4 | 57.1 | 40.5 | -16.6 | 1 / 3 | 54 passed | 53 passed |
| test_damping.py | N7 | 243.9 | 227.3 | -16.6 | 5 / 3 | 2 failed, 75 passed | 2 failed, 68 passed |
| test_claims_limits.py | N7 | 17.2 | 4.2 | -13.0 | 2 / 1 | 4 passed | 3 passed |
| test_onset_step_breakit.py | N4 | 18.1 | 7.1 | -11.0 | 2 / 1 | 3 passed | 3 passed |
| test_claims_depthmix.py | N7 | 13.5 | 3.6 | -9.9 | 3 / 1 | 13 passed | 4 passed |
| test_derivation_certificate.py | N5 | 112.8 | 105.6 | -7.2 | 10 / 25 | 1 failed, 90 passed | 1 failed, 77 passed |
| test_hdit.py | N4 | 369.1 | 362.0 | -7.1 | 2 / 8 | 4 failed, 8 passed | 4 failed, 8 passed |
| test_tp_lora.py | N7 | 244.3 | 237.3 | -7.0 | 2 / 10 | 24 passed | 24 passed |
| test_lint_demo.py | N5 | 476.5 | 470.1 | -6.4 | 3 / 4 | 8 failed, 22 passed | 8 failed, 13 passed |
| test_sharing.py | N6 | 14.6 | 8.3 | -6.3 | 1 / 1 | 3 passed | 2 passed |
| test_coefficient_certificates.py | N7 | 245.7 | 241.5 | -4.2 | 5 / 8 | 165 passed | 121 passed |
| test_claims_norm_limit.py | N7 | 20.2 | 16.2 | -4.0 | 2 / 1 | 8 passed | 7 passed |
| test_derivation_certificate_b.py | N5 | 33.9 | 30.7 | -3.2 | 2 / 14 | 1 failed, 38 passed | 1 failed, 34 passed |
| test_private_docs.py | N7 | 6.2 | 3.2 | -3.0 | 10 / 0 | 1 failed, 12 passed | 3 passed |
| test_claims_update_actions.py | N4 | 10.7 | 7.7 | -3.0 | 8 / 5 | 57 passed | 29 passed |
| test_contract_execution.py | N4 | 13.3 | 10.7 | -2.6 | 1 / 0 | 31 passed | 30 passed |
| test_hyper_depth_tied.py | N6 | 56.9 | 55.0 | -1.9 | 1 / 0 | 7 passed | 3 passed |
| test_measure_signals_batched.py | N4 | 18.3 | 16.6 | -1.7 | 1 / 0 | 23 passed | 20 passed |
| test_frontend_cases_maps.py | N4 | 36.9 | 35.2 | -1.7 | 1 / 1 | 80 passed | 72 passed |
| test_claims.py | N7 (fix) | 66.9 | 65.6 | -1.3 | 0 / 0 | 424 passed | 424 passed |
| test_claims_trained_gain.py | N7 | 31.8 | 30.5 | -1.3 | 2 / 0 | 11 passed | 10 passed |
| test_spread_attention_check.py | N7 | 246.6 | 245.3 | -1.3 | 1 / 2 | 17 passed | 16 passed |
| test_qwen_flash_next.py | N4 | 190.6 | 189.3 | -1.3 | 1 / 2 | 4 passed | 4 passed |
| test_compression.py | N6 | 161.3 | 160.2 | -1.1 | 1 / 9 | 167 passed | 166 passed |
| test_tp_replicas.py | N7 | 4.2 | 3.4 | -0.8 | 1 / 0 | 5 passed | 3 passed |
| test_soap_spread.py | N6 | 3.0 | 2.2 | -0.8 | 3 / 1 | 9 passed | 3 passed |
| test_learning_rate_transfer_zero_readout.py | N4 | 4.2 | 3.5 | -0.7 | 1 / 0 | 14 passed | 6 passed |
| test_share_bound_properties.py | N7 | 7.7 | 7.1 | -0.6 | 1 / 1 | 7 passed | 6 passed |
| test_constraints.py | N7 | 14.7 | 14.1 | -0.6 | 1 / 0 | 41 passed | 38 passed |
| test_release_tree.py | N4 | 6.0 | 5.4 | -0.6 | 1 / 0 | 1 failed, 67 passed | 1 failed, 66 passed |
| test_grades.py | N7 | 8.4 | 7.9 | -0.5 | 1 / 2 | 242 passed | 241 passed |
| test_held_init_certificates.py | N6 | 70.0 | 69.6 | -0.4 | 1 / 4 | 15 passed | 14 passed |
| test_claims_compression.py | N6 | 13.3 | 12.9 | -0.4 | 11 / 3 | 55 passed | 44 passed |
| test_defn_leaves.py | N4 | 79.8 | 79.4 | -0.4 | 1 / 3 | 101 passed | 101 passed |
| test_claims_act_lower.py | N7 | 11.3 | 11.0 | -0.3 | 11 / 3 | 203 passed | 133 passed |
| test_depth_read_moment.py | N4 | 8.9 | 8.6 | -0.3 | 2 / 1 | 11 passed | 9 passed |
| test_refused_rules.py | N7 | 3.0 | 2.9 | -0.1 | 1 / 2 | 13 passed | 12 passed |
| test_muon_susceptibility.py | N6 | 2.7 | 2.6 | -0.1 | 1 / 1 | 2 passed | 1 passed |
| test_claims_depth_ray.py | N4 | 6.6 | 6.5 | -0.1 | 1 / 0 | 5 passed | 4 passed |
| test_claims_trained_deep_sym.py | N6 | 3.3 | 3.2 | -0.1 | 5 / 1 | 8 passed | 1 passed |
| test_tp_claim_bridge.py | N4 | 4.6 | 4.5 | -0.1 | 1 / 0 | 14 passed | 14 passed |
| test_storage_covariance.py | N7 | 5.4 | 5.5 | +0.1 | 2 / 0 | 15 passed | 12 passed |
| test_claims_transpose_limit.py | N7 | 2.4 | 2.5 | +0.1 | 1 / 1 | 5 passed | 4 passed |
| test_post_filter_descriptor.py | N4 | 3.4 | 3.5 | +0.1 | 1 / 0 | 7 passed | 4 passed |
| test_claims_adam_positions.py | N7 | 14.6 | 14.8 | +0.2 | 7 / 4 | 15 passed | 8 passed |
| test_generality_audit_frontend.py | N6 | 30.4 | 30.7 | +0.3 | 1 / 11 | 63 passed, 1 xfailed | 62 passed, 1 xfailed |
| test_delta_mixers_gate.py | N4 | 319.2 | 319.6 | +0.4 | 1 / 2 | 13 passed | 12 passed |
| test_claims_position_pairing.py | N6 | 0.5 | 1.6 | +1.1 | 4 / 1 | 5 passed | 1 passed |
| test_keymask_diagonal.py | N7 | 79.2 | 80.5 | +1.3 | 1 / 0 | 30 passed | 29 passed |
| test_nondegeneracy.py | N7 | 114.7 | 116.6 | +1.9 | 3 / 5 | 1 failed, 75 passed | 70 passed |
| test_claims_positivity.py | N7 | 492.4 | 495.0 | +2.6 | 5 / 4 | 1096 passed | 1091 passed |
| test_behaviour_dump.py | N6 | 6225.1 | 6250.4 | +25.3 | 5 / 4 | 51 passed | 41 passed |
| **total (68 files)** | | **19995** | **19043** | **-952** | | | |

Total saving: **952 worker-seconds** measured serially (4.8 %). Not visible in a serial run: `test_behaviour_dump.py`
is PER_TEST, so its 10 deleted units (recorded ~230 s) stop paying their own build in the suite.

Failures above are identical before and after except two deleted red tests whose content is a pin the rule lets go:
`test_nondegeneracy.py::test_preferred_supports_are_short` (LP row counts 64 vs pinned 62) and
`test_private_docs.py::test_the_formalization_checklist_states_the_single_source_count` (prose count). Pre-existing on
origin/cl-bundle-fixes itself (checked there): the certificate, copies (3), hdit, release_tree, damping (2), frontend (6)
failures; lint_demo's 8 and module_conformance's 1 fail identically at base.

`tests/test_plants.py` on the branch head (`-n 4`): `1608 passed, 223 warnings in 469.98s (0:07:49)`.

## For the lander / owner

- `tests/file_times.json` / `file_memory.json` (not edited, as instructed): behaviour_dump's deleted PER_TEST units
  leave rows; the base already fails `test_the_rows_are_the_units_the_suite_collects` (new `_b`/`_c` files, test_damped).
  Refresh with `--record-times` at landing.
- Rejected for scope, worth a decision: `test_pool_shared_gram.py` (798 s; private first-step pool predictor, only
  check), whole-file deletions needing `tools/release_files.txt` / table edits (`test_damping_observation.py`,
  `test_primcheck_coverage_b/_c.py`, `test_claims_readouts.py`, `test_claims_programs.py`), plant shrinks needing
  `tests/test_norm_eps_dominance.py`.
- Recorded times are stale for some files (`test_spread_attention_check.py` 4303 s recorded, 246 s measured; soundness
  plants 6-15 s, not 180-270 s).
- Not a cut: `tests/plants/refusals_8.py`'s `movement_rms` plant has no `end >= len` fault case (review N7a);
  `tests/test_lint.py` refers to a nonexistent `test_deep_transformer_directions_hold_on_the_executed_model`; the
  `validate_objectives` plant cannot see the fractional-dimensions guard (numpy raises anyway).

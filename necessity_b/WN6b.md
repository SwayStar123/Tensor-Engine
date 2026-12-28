# WN6b (branch cl-necessity-b, uncommitted)

No fault was planted: every applied cut rests on reading the named survivor.

## Needs a lead decision
- test_behaviour_dump.py is PER_TEST in tests/schedule.py: deleting a test leaves a stale row in file_times.json /
  file_memory.json and fails test_file_times. The file is restored to HEAD. The sound cuts are saved in
  reports/WN6b_behaviour_dump_cuts.patch (recorded times of the deleted units about 230 s); apply where rows may be dropped.
- tests/test_behaviour_dump_execution.py::test_execution_behaviour_matches_golden fails on this Linux box (Windows golden).
- tests/test_position_reduce.py (unmodified): 3 failures (DID NOT RAISE ValueError).
- tests/test_primchecked.py (unmodified): test_a_plain_run_of_a_differentially_run_op_is_checked failed in my run.
- test_code_check's repository test fails in the shared tree (violations/stale entries); none of the listed ones are in my files.

## test_behaviour_dump.py
| test | verdict | applied / rejected / gone | surviving check | reason |
|---|---|---|---|---|
| derivation golden shards (all) | SHRINK/RELAX | rejected | - | needs edit outside scope: tools/behaviour_dump.py, tests/derivation_grid.py, golden |
| derivation_failure_propagates[2] | DELETE | rejected (sound, patch) | golden byte compare + ERROR regex | stale rows |
| freeze_failure_propagates, frozen_rules_round_trip[3] | DELETE | rejected (sound, patch) | test-only tool plumbing | stale rows |
| certified_exchange_golden_keeps_premise | DELETE | rejected (sound, patch) | golden[deep_normalized_alpha_half]; test_exchange.py::test_exchange_certificates_keep_the_execution_arithmetic_premise | stale rows |
| model_builds_from_the_frozen_derivation | DELETE | rejected (sound, patch) | its copy_sites assert is vacuous (all frozen [[],[]]) | stale rows |
| table_dump_distinguishes_executed_contents, graph_dump_uses_only_live_axis_attributes | DELETE | rejected (sound, patch) | golden/execution.txt table_contents digests; "axes seq=1 positions=1" | stale rows |
| every_derivation_golden_file_is_a_shard | DELETE | rejected | - | only guard that no golden file goes unchecked |
| frozen_record_holds_every_field | DELETE | rejected | - | only check the frozen record is complete |
| param_groups_read_axes | DELETE | rejected | - | its survivor (execution golden) fails on Linux; cheap |

## test_preconditioner_rank.py
| test | verdict | applied / rejected | surviving check | reason |
|---|---|---|---|---|
| fixed_uses_above_the_fans (shampoo row) | SHRINK | applied (RANKED = shampoo2, soap) | Llama test eps; golden rank_auto R=256; fixed_uses_read_the_counted_rank[shampoo-1] | same spectrum reading |
| auto_refuses_undeclared_counts[3] | DELETE | applied | test_rank_reading.py::test_auto_refuses_unknown_base_counts | same refusal |
| llama test | DELETE | rejected; trace(check=False) instead | - | only check that traced counts feed Shampoo eps |
| uses_below / growing | DELETE | rejected | - | rank_reading covers crossovers, not per-preset coefficients |
| fixed_uses_read_counted_rank | SHRINK | rejected | - | distinct eps rules |
| fan_fixed_below, explicit_rank_one | DELETE | rejected | - | no equivalent check |

## test_first_step_alignment.py
| test | verdict | applied / rejected | surviving check | reason |
|---|---|---|---|---|
| overlap_of_independent_rows MC[3] | DELETE | applied: replaced by exact row_overlap test[2] | test_row_overlap_is_the_explicit_overlap_matrix_s | deterministic, both Gram orientations |
| non_finite, window_without_rows | DELETE | rejected | - | no plant covers |
| convolution_rows, refuted_first_step[4], release_proxy | SHRINK | rejected | - | distinct paths |
| verdict_reads_shift | KEEP | - | - | |

## test_unread_positions.py
| test | verdict | applied / rejected | surviving check | reason |
|---|---|---|---|---|
| all SHRINK rows | SHRINK | rejected | - | sub-second distinct index mappings |
| (speedup, no verdict) | - | applied: cached _traced shared by three tests | same asserts | |

## test_compression.py
| test | verdict | applied / rejected | surviving check | reason |
|---|---|---|---|---|
| pool_is_a_convex_combination | DELETE | applied | test_pool_matches_the_per_block_reference | exact equality on random inputs |
| pool_matches, attending_counts, finite_shift, refuses_masked, given_keys, noted_visibility, zero_weights | SHRINK | rejected | - | sub-second distinct op rules |
| window/block brute force, softmax_of_masked | DELETE | rejected | - | check shipped torch visible/keymask |

## test_claims_compression.py
| test | verdict | applied / rejected | surviving check | reason |
|---|---|---|---|---|
| block_softmax_weights_bounds, derivative_by_finite_differences | DELETE | applied | Proofs/Compression.lean block_softmax_{weights,derivative}_identity_holds; test_claims.py::test_generated_lean_is_current | pure-math illustration |
| convex_mean_plus_noise, convex_bounds | DELETE | applied | convex_mean_plus_noise_identity_holds, pooled_base_lower_identity_holds | same |
| sink_normalisation, masked_softmax_limit, visible_counts, attending_counts | DELETE | applied | sink_softmax_normalisation / keymask_restriction / keymask_{visible,attending}_counts _identity_holds | same |
| scaling_templates_power_identities | DELETE | applied | the *_scaling_holds theorems | float identities |
| a_logit_rms_rate_does_not_give_spread_derivative | DELETE | applied | the claim's Lean statement assumes only the entry envelope | illustration of a premise's necessity |
| area_and_claim_names | DELETE | applied | test_claims.py generated-file currency | prose/name pin |
| bounded_below_by_centred_signal, lean_templates_fill[9], overlapped_pool[3] | DELETE/SHRINK | rejected | - | run shipped ops / template filling |

## test_held_init_certificates.py, test_hyper_depth_tied.py
| test | verdict | applied / rejected | surviving check | reason |
|---|---|---|---|---|
| the_gap_executes | DELETE | applied | test_a_held_init_below_the_joint_maximum_stays_stated_with_its_gap | same gap against exact LP |
| constants_derived, gap, pretrained, certified_previous | SHRINK | rejected | - | cheap distinct rows |
| tied_input_written_stack SGD params | SHRINK | applied (ADAM only) | same test under ADAM, both eps | depth bound does not read optimizer |
| hyper positive test | KEEP | - | - | |

## test_sharing.py, test_soap_spread.py, test_probes.py
| test | verdict | applied / rejected | surviving check | reason |
|---|---|---|---|---|
| tied_embeddings_get_mup_head_multiplier | DELETE | applied | golden deep_modern_tied_pos (factors, rules); test_claims_linear.py::test_tied_head_is_derived_coherent | pinned exactly |
| tied_model_runs | SHRINK | rejected | - | needs a rewrite for about 4 s |
| population_participation[4], local_exponent | DELETE | applied | test_spread_exponent_of_a_power_law_spectrum | numeric illustration |
| many_samples_recover | DELETE | applied | none needed: sample_overlaps is read only by experiments/ | audit of experiment code |
| few_samples_flatten | DELETE | rejected | - | needs edit outside scope: tensor_engine/gradient_spectrum.py (identification becomes dead code, test_code_check) |
| muon_rank_agrees_with_soap | DELETE | applied | test_muon_rank_is_the_energy_participation_ratio; test_soap_rotated_decay_known_power_law | both exact |
| reported_variance, calibration_fires | DELETE | rejected | - | only check of the noise-scale variance, and its plant |
| non_diagonal[4], rademacher[3], effective_positions_nonfinite[3] | SHRINK/DELETE | rejected | - | distinct transforms; width law; claimed duplicate tests another function |

## test_claims_trained_deep_sym.py
| test | verdict | applied / rejected | surviving check | reason |
|---|---|---|---|---|
| claims_registered | DELETE | applied | test_claims generated-file currency; test_claims_trained_deep.py::test_claims_registered | |
| sign_symmetry, oblivious_kappa[3], stream_change, stream_init_part | DELETE | applied | Proofs/TrainedDeep.lean (E_ms_Sw, horth_of_sym, stream theorems) | MC of proved claims, read by no rule |
| adaptive_history_kappa | DELETE | rejected | - | unproved evidence cited by tensor_engine/claims/trained_deep.py |

## test_claims_position_pairing.py, test_muon_susceptibility.py
| test | verdict | applied / rejected | surviving check | reason |
|---|---|---|---|---|
| jensen, row_abs_sum, adam_gain, gaussian_position_bound | DELETE | applied | Proofs/PositionPairing.lean theorems | unlinked claims |
| deterministic_block_pairing | DELETE | rejected | - | whole-file deletion needs file_times.json edits |
| quintic_range | DELETE | applied | none needed: audit of experiments/ code | |
| certificate_integrand | DELETE | rejected | - | whole-file deletion needs file_times.json edits |

## Rejected, file unchanged
| file / test | verdict | reason |
|---|---|---|
| test_disk_cache (4) | SHRINK | the suite's cache tests; already minimal (claim of full-corpus build is false) |
| test_batch_norm_statistics | SHRINK | distinct statistics at their calibrated operating points |
| test_primcheck_coverage_a | DELETE | build shard whose dumps the coverage readers use |
| test_transpose_bounds: per_token_band[3] | DELETE | PER_TOKEN_STEP0_BACKWARD is read by backward_scale |
| test_transpose_bounds: unordered[2], norm_output[2] | DELETE | cited as measurements by tensor_engine/assumptions.py (outside scope) |
| test_transpose_bounds: ordered[2] | DELETE | would orphan _chi2_band, listed in tools/code_check_allow.py |
| test_transpose_bounds: vanishing share, wick_moments | DELETE | contrast case of the radial bound; oracle of the kept MC tests |
| test_embedding_max_norm, test_position_reduce, test_observed | SHRINK | sub-second distinct refusal paths |
| test_claims_schedules: weight_decay premise | DELETE | only shipped-op counterexample tied to DECAY_EQUILIBRIUM |
| test_kernel_regularity, test_first_step_respellings, test_float_decisions_lp, test_lean_differential_recurrence | SHRINK | sub-second distinct cases |
| test_lean_imports | DELETE/RELAX | the parser tests are the lint's planted faults |
| test_primchecked | DELETE | decides which conformance cases retire |
| test_primitive_isolation | DELETE | plant for the suite's leak check |

## Raw pytest summary lines
All with `PATH=$HOME/.elan/bin:$PATH python -m pytest <files> -q -p no:cacheprovider --basetemp=.../bt_WN6b`, in /home/user/Tensor-Engine.

- `tests/test_claims_compression.py tests/test_compression.py tests/test_held_init_certificates.py tests/test_hyper_depth_tied.py tests/test_identity_streams.py`: "264 passed, 1 warning in 242.61s (0:04:02)"
- `tests/test_preconditioner_rank.py`: "17 passed in 102.41s (0:01:42)"
- `tests/test_unread_positions.py`: "165 passed in 194.87s (0:03:14)"
- `tests/test_sharing.py tests/test_soap_spread.py tests/test_probes.py tests/test_claims_trained_deep_sym.py` (before few_samples was restored): "45 passed in 12.35s"
- `tests/test_soap_spread.py` (after restoring it): "3 passed in 2.41s"
- `test_first_step_alignment.py::{release_proxy, module_alignment} tests/test_claims_position_pairing.py tests/test_muon_susceptibility.py`: "4 passed, 8 warnings in 212.51s (0:03:32)"
- `tests/test_first_step_alignment.py -k row_overlap`: "2 passed, 23 deselected in 2.15s"; the full-file run hit my 590 s timeout with every test before release_proxy passing (the last two are in the line above).
- `tests/test_file_times.py::test_the_rows_are_the_units_the_suite_collects`: "1 failed" (units from other new test files lack rows; no unit from my files appears in the diff).
- `tests/test_code_check.py`: "1 failed, 199 passed, 4 xfailed in 143.24s" (the repository test; my one new violation, gradient_spectrum identification, is fixed by restoring few_samples).

## Files changed (tests/)
test_preconditioner_rank.py, test_first_step_alignment.py, test_unread_positions.py, test_compression.py,
test_claims_compression.py, test_held_init_certificates.py, test_hyper_depth_tied.py, test_sharing.py,
test_soap_spread.py, test_probes.py, test_claims_trained_deep_sym.py, test_claims_position_pairing.py,
test_muon_susceptibility.py. (test_behaviour_dump.py: restored, patch beside this report.)

# Review N4

| file | cut | verdict | reason |
|---|---|---|---|
| test_softmax_moments | delete test_peaked_root_uses_the_higher_degree_bracket | MUST-FIX (revert) | Only check of the degree-16 (`elevated`) bracket in `_root_basis`. Measured at (8, 2.0): degree 8 gap/low 1.3e-3 > 1e-4 (refuses), degree 16 9.5e-5. Survivors (test_root_brackets, test_eight_unit_logits, plant `_root` (8,1.0)/(8,3.0)) only reach degree 8 or n=2, so a broken degree-16 bracket (peaked softmax newly refused) passes all of them |
| test_softmax_moments | delete test_a_root_the_polynomials_cannot_resolve_is_refused | OK | plant `_root` refuses (8,3.0), same raise |
| test_backward_scale | delete reuse-adversary test | OK cut; MUST-FIX leftover | `import numpy as np` now unused: new ruff-F401, fails test_code_check |
| test_contract_execution | delete calculus_transfer audit | OK cut; MUST-FIX leftover | `_executed_contracts`, `update_contract`, `param_geometry` now dead; module docstring is a 197-char line |
| test_release_tree | delete _repository_paths + its test | OK cut; MUST-FIX leftover | `_literal_join` and `import ast` now dead |
| test_claims_update_actions | 8 deletions | OK cuts; MUST-FIX leftover | `ROUNDOFF` now dead. Survivors: test_claims_updates exact claim==rule tests, step-bound tests (ratio >= 0.99, op_norm), Lean claims |
| test_claims_rates_general | 3 Monte Carlo deletions | OK | Lean-proved, no engine rule reads |
| test_claims_depth_ray | registry test | OK | claims currency + exponent tests |
| test_copies | 7 deletes, 3 shrinks | OK | every removed call is a clean case of a plant in tests/plants/copies.py with identical arguments (deviation_misses with expected None equals `derived(...) is None`) |
| test_defn_leaves | hand replay | OK | linear bound + changed leaf |
| test_delta_mixers_gate | cut-reading test | OK | bottleneck rules equality; saturation row in test_tp_limit |
| test_depth_coherence | param shrink | OK | same rule, all readings on another graph |
| test_depth_read_moment | 2 | OK | test-local algebra; unequal sources in high-precision test |
| test_frontend_cases_maps | torch-vs-torch clamp | OK | never called engine |
| test_hdit | ordinal regex | OK | |
| test_identity_streams | 2 params | OK | identity_streams empty asserted for both; solve seeds only from it |
| test_learning_rate_transfer_zero_readout | seeds | OK | |
| test_measurable_breakit | 2 shrinks | OK | stricter assertion (pytest unused import is allowlisted, pre-existing) |
| test_measure_signals_batched | drop T8/T16 | OK | same cases at other sizes (comment line 25 is 128 chars) |
| test_onset_step_breakit | 3 | OK | exact statement/peak asserts kept (docstring line 74 is 139 chars) |
| test_post_filter_descriptor | equal-parts graft | OK | differently damped parts + zero cases |
| test_qwen_flash_next | line-number regex | OK | |
| test_tp_claim_bridge | sorted | OK | |

Outside this file list: tests/test_claims_position_pairing.py and tests/test_muon_susceptibility.py are deleted in the tree but still have rows in tests/file_times.json and file_memory.json, which test_file_times::test_the_rows_are_the_units_the_suite_collects rejects (read, not run).

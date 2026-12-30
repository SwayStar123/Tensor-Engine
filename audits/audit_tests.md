# Tests that do not test what they claim (2026-12-30, read-only, nothing run)

Base: `origin/master` b7a039b1a9, rechecked against the queued tip `origin/cl-r4-claims-text` 01613bc841. Only items that
survive on the tip are listed. Seconds: `rec25` = per-test time from `results/audit/dead_tests.md` (recorded 12-14);
`file` = whole file in `tests/file_times.json` (stale, see `audit_suite_time.md`); `est` = my guess.

## Summary

| action | items | seconds removable |
|---|---|---|
| delete | 8 | ~430 (291 rec25, 75 file, ~65 est) |
| strengthen or shrink | 9 | ~1,250 (rows S1, S2); ~1,500 more only if a box run supports S3 |
| maintainer decision, not counted | 1 (rulecheck corpus) | unknown (file 6,168 before the tip's cuts) |
| keep (flagged by a scan, then cleared) | 7 groups | 0 |

No scan hit showed a mock being asserted on, a broad `try/except: pass`, or a tolerance that lets an exponent sign flip
through. The problems are one-sided asserts, broad xfails, experiment or claim-only tests, and a few asserts on constants.

## Delete

| # | test (`tests/`) | what it claims / what is wrong | surviving check | s |
|---|---|---|---|---|
| D1 | `test_conformance.py::test_attnres_query_eps_holds_from_eight_blocks` | "AttnRes query eps conforms from 8 blocks". `xfail(strict, raises=AssertionError)`: the premise assert fails (rows are undetermined), so the gate and the eps-shift loop never run, and any other AssertionError is swallowed. | `test_conformance_cases.py::test_primitive_case` asserts `shallow == SHALLOW[...]` (the undetermined status). Fix the comment at L81. | 291 rec25 |
| D2 | `test_release_stage1.py` (5), `test_release_premises.py` (2), `test_release_seeds.py` (2) | Audits of `experiments/release`, which CLAUDE.md excludes. They do guard the demo harness, so say so when cutting. | None needed by the rule; no engine behaviour lost. | 49 file |
| D3 | `test_tp_finite_slopes.py`, `test_sphere_step_rank.py`, `test_damping_observation.py` | Test experiment scripts' helpers and CLI. | Same rule. `test_tp_finite_slopes` also uses `trace`, so check nothing is a sole frontend case. | 26 file |
| D4 | `test_feature_softmax.py::test_sharpness_deviation_is_empty_where_...` and any sibling calling it, the function `primitives/feature_softmax.py::sharpness_deviation`, `SHARP_FORWARD`, its plant in `plants/refusals_9.py` | Dead engine code: only the test and the plant call it (grep of `tensor_engine`, `tools`, `experiments`). Listed on 12-25, still there. | Nothing needed: not shipped behaviour. | ~10 est |
| D5 | `test_conformance.py::test_a_bad_measurement_raises_instead_of_vanishing[nan]` (and `[inf]`, or move inf and -1 into `BROKEN`) | Repeats the plant. | `plants/validate.py` `BROKEN` (NaN gives `UnsupportedMeasurementError`). Keep `[-1.0]`, which is not planted. | ~20 est |
| D6 | Numerical illustrations with no engine call: `test_claims_compression.py` (`block_softmax_weights_bounds`, `block_softmax_derivative_by_finite_differences`, `convex_mean_plus_noise_...`, `convex_bounds_and_sum_of_squares`, `sink_normalisation_and_derivative`, `masked_softmax_is_the_limit_...`, `visible_counts_...`, `attending_counts_...`), `test_claims_sums.py` (4 identity tests), `test_claims_coefficients.py` (2 `cross_entropy_gradient_*`), `test_recurrence.py::test_state_is_contracted_and_bounded` | Monte Carlo or enumeration of Lean-proved statements in test-local code. | The claim's Lean theorem (kernel check in `test_claims.py`) and each file's "rules compute from the claim" tests. Confirm the theorem per test before cutting; the `cross_entropy` claim text cites its test as a non-vacuity witness, so edit that text. | ~30 est |
| D7 | `test_conformance_coverage_replica.py::test_every_release_replica_is_gated`; `test_module_conformance.py::test_module_conformance_result_starts_without_unobservable_quantities`; `test_tp_primitives.py::test_a_normalised_first_position_read_has_an_infinite_second_moment_gradient` | A test constant against itself; a dataclass default; pure `torch.randn` with no engine call. | The parametrised replica tests over `MODELS`; the finding is in `findings_log`. | ~3 |
| D8 | `test_frontend.py::test_affine_free_layer_norm_cancellation_check[1,2]` | The seed is never read (`trace` fixes the RNG), so the three cases are identical. | case `[0]` | ~2 |

## Strengthen or shrink

| # | test | problem | action | s |
|---|---|---|---|---|
| S1 | `test_damped.py::test_the_damped_rows_hold_their_error_rate_under_the_null[1,3]` | Claims the gate holds its error rate. One-sided `rejections <= binom.ppf`, and per the 12-25 audit the fixed allowance dominates the t margin, so a miscalibrated margin cannot show (I did not re-derive this). 8 seed sets repeat "the clean engine passes". | Test the margin without the allowance (closed-form null if possible), then 1 seed set. Do not just cut seeds: that weakens power. | ~1,050 of 1,207 rec25 |
| S2 | `test_conformance.py::test_a_stream_start_carries_...[2]` | Measured asserts are one-sided (`measured < engine + MLP_SIZES`) or compare two identically executed graphs; an exponent too high passes. | Assert the `stated`/`decided` flags and the control arm only. | ~200 of 222 rec25 |
| S3 | `test_lineage.py` `_grows_as` at `GROWTH_SEEDS = 256` | Seed repetition for every case because one missed at 64. | 64 by default, 256 where a case misses; needs one box run. | ~1,500 est, not counted |
| S4 | `test_lineage.py::test_a_contract_of_repeats_of_a_growing_frame_is_not_read_clt` | Only `growth / 16**exponent < 1.15`; the derived exponent is never asserted, so an over-stated exponent passes. | Pin the exponent or make the growth check two-sided. | 0 |
| S5 | `test_claims_coefficients.py::test_sgd_readout_coefficient_is_exact_on_the_executed_mlp` | Claims "exact" with `abs=0.25`; a 20% coefficient error passes. | Band from the seeds (`tests/bands.py`). | 0 |
| S6 | `test_desiderata.py::test_plain_attention_under_independent_activations_leaves_attn_open` | `xfail(raises=AssertionError)` also swallows broken setup. | Raise a `DiagnosedMiss` for the one diagnosed departure, assert the rest outside it. | 0 |
| S7 | `test_bound_types.py::test_no_upper_only_term_is_read_witnessed` | `xfail` with no `raises`: any crash counts as the known failure. | `raises=` the specific error. | 0 |
| S8 | `test_tp_primitives.py::test_every_primitive_limit_has_a_value_check` | Claims every primitive has a value check; only compares dict keys, never resolves the named tests. | Resolve each name in `VALUE_CHECKED` to a collected test. | 0 |
| S9 | `test_conformance_coverage_replica.py::_open` users (`declared_p_eff`, `derived_p_eff` tests) | A model with no open lr skips; if both had none, the lr branches go unchecked with a green run. | Assert at least one model in `MODELS` has an open lr. | 0 |

## Maintainer decision

`test_rulecheck_differential_corpus.py` (12 shards): `Rules/Gen.lean` is generated from `rulelang`, the same source the
Python rules evaluate. So the corpus compares two evaluators over thousands of queries from `GRAPHS x OPTIMIZERS`, not two
statements of a rule. It is not tautological (it is the evaluator boundary), but it repeats it far past a spot check.
Candidate: one query per (kind, channel, arm), kept honest by `test_the_queries_reach_every_kind_channel_and_reading` and
the branch tests. I did not establish which kinds still have hand-written Lean. The tip already cuts this file's time.

## Keep (flagged, then cleared)

- `x == x` asserts (13): determinism, cache identity or two distinct objects.
- `test_frontend.py` / `_reach` tests with no assert: `trace(check=True)` is the default, so the graph-equals-model check is the assert.
- `test_tp_primitives.py` limit tests with no assert: the `Family` context asserts.
- `try/except: continue/pass` (8): narrow typed exceptions; the loops that could go empty guard a count.
- Skips: platform, missing tool or CUDA, each with a reason. Other strict xfails name a todo or owner and a `raises`.
- `test_claims_coefficients.py` `adam_*_bound_formula` (no engine call): the only numeric check of the certificate's unproved
  reductions (`coefficient_certificates.py` ~L1718 says so). The executed MLP bounds are too loose to replace them.
- Torch-versus-program checks of Lean statements (`prenorm_limit::executed_steps_are_the_program`,
  `recurrence::one_step_gradients_match_autograd`, hardsigmoid): they are the only tie of those statements to execution.

## Already fixed on the tip (do not redo)

The `init_law` grid on the conformance width/depth tests, the convolution padding-mode grid, the per-case mutants, the
softmax change audit, `release_rules_render_every_release_model`, the vanishing-eps case list, the positivity Monte Carlo
tests, the prose pins in `test_claims.py`, and `test_release_train` / `rows` / `calibration` / `design` /
`stream_reaches_compose`.

## Limits

An AST scan of all `test_*.py` for: no assert, only weak asserts, self-comparison, loose `abs/rel/atol`, skip/xfail,
try/except, mocks, parametrisations, and bodies that never touch engine or tool code. I read the flagged tests that looked
suspicious, not every hit and no unflagged test. A test that reimplements the engine while also importing it would be
missed. Mock-using tests were not opened one by one.

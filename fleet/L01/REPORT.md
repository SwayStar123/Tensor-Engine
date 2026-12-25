F200-L01 | DONE | 8 deletable rows (119 ids, ~470 lines, ~330 s) in tests/test_[a-f]*.py; most of the 146 files were only docstring-scanned

Scope: 146 files, 74,684 lines, 20,522 s recorded (master bbf02df). Every test's name, decorators and docstring were
scanned (3,510 functions); bodies were opened for about 20 files. Nothing was run. A file not listed is unjudged, not
cleared. Seconds are `tests/file_times.json` file rows; `~` is a pro-rata share by test count (the json has no
per-test rows for these files).

## Ledger

| file::id | lines | seconds | class | guarantee line | conf. |
|---|---|---|---|---|---|
| `test_adam_batch_feature_counterexample.py` (whole; 3 ids) | 34 | 7.1 | a | Imports no engine code: a torch autograd identity on six hand-written inputs. Nothing else in the repo names it. Nothing needed. | high |
| `test_damping_observation.py` (whole; 7 ids) | 115 | 6.8 | e | Tests `experiments.damping_observation` only (`DampingObserver`, `validate_damping_history`). Audit of experiments code; nothing needed. | high |
| `test_capture.py::test_capture_recorder_observes_executed_route_selection[bias,configuration]`, `::test_capture_recorder_records_selection_from_state_updating_loss_forward`, helper `_RoutedCaptureModule` | ~50 | ~3 | e | Tests `experiments.muon_capture._CaptureRecorder` / `_member_inputs`, imported nowhere in `tensor_engine/`. Nothing needed. | high |
| `test_demos_dryrun.py` (whole; 3 recorded ids) | 160 | 4.0 | e | Audits `experiments/demos` (`plan`, `predictions`, `analyze`) and `experiments/release` (`arms`, `sweep`); its currency check is of an experiments artifact (`predictions.json`). Nothing needed. | high |
| `test_cert_whatif.py` (whole; 3 ids) | 32 | 6.4 | e | Tests `tools/cert_whatif.py`'s set search, a what-if tool no engine rule or generator reads. Nothing needed. | high |
| `test_delta_rule_memory_laws.py::test_i_fixed_rank_keys_hold_the_rank_law_at_every_dk[seed 1,2]` (8 ids), `::test_i_full_rank_keys_fail_the_rank_law[seed 1,2]` (4 ids) | 2 | ~18 | c | The seed is only the generator's; the seed-0 ids of the same two tests keep the law and its negative control at both dk and theta. | high |
| `test_first_step_population.py::test_the_gain_gate_catches_the_target_mean_read_independent[sgd,adam]` | 7 | ~17 | b | Per-case mutant (`Linear._population` patched to 0). The clean `test_a_linear_chain_at_random_logits_sums_its_target_mean_over_the_uses` keeps the rule. I found no plant for `Linear._population` in `tests/plants/`, so the power moves to the conformance plant only by the CLAUDE.md rule. | medium |
| `test_first_step_norm_statistic.py` mutant tails of `test_the_backward_averages_the_inverse_statistic_over_the_chi2_law` (L82-84) and `test_a_per_head_norm_raises_the_gain_of_the_map_before_it` (L186-188) | 6 | ~0 | b | Per-case `concentrated(monkeypatch)` mutants appended to clean assertions, which stay. `tests/plants/refusals_3.py` guards `Norm._concentrates` and `refusals_6.py` guards `chi2_mean` (seen by grep, not read). | medium |
| `test_first_step_shared_scores.py` (whole; 1 id, 800 seeds) | 26 | 119.2 | g | Its docstring says a mutant dropping the shared score part "is not seen here (`test_score_row_law` sees it)". `test_score_row_law.py::test_score_rows_query_reads_the_executed_gradient_of_keys_with_shared_parts_or_several_scales[shared_beside_a_zero_key]` (33.4 s whole file) protects the rule. Lost: the end-to-end 8% agreement of W_out / W_v on this graph, and a second pin of the plain-attention key-side miss. | medium |
| `test_attention_block_grid.py::test_an_attention_block_derives_in_every_gauge_and_optimizer` (~48 of 56 ids) | ~35 | ~145 | a / c | Asserts only a finite positive RMS, rho in [0, 1] and finite logits over 17 optimizers x gauges. `test_behaviour_dump.py::test_derivation_behaviour_matches_golden[attn_plain,attn_scaled,attn_norm_unit]` pins the derivations; the execution golden pins logits per optimizer x gauge for `attn_unit` only, and `predicted_rms` under Adam only. Plain and scaled blocks would lose their build-and-run smoke check. | medium |

## Totals per class

| class | rows | ids | lines | seconds |
|---|---|---|---|---|
| a asserts nothing shipped | 1 (+1 shared with c) | 3 (+~48) | 34 (+~35) | 7 (+~145) |
| b per-case mutant | 2 | 2 + 2 tails | 13 | ~17 |
| c unread axis | 1 | 12 | 2 | ~18 |
| d MC of proved claim | 0 | | | |
| e test-only / experiments code | 4 | 16 | ~357 | ~20 |
| f finding kept as test | 0 | | | |
| g duplicate of cheaper test | 1 | 1 | 26 | 119 |
| h silent opt-out | 0 | | | |

High confidence only: 5 rows, 31 ids, ~393 lines, ~45 s. With the medium rows: ~119 ids, ~470 lines, ~330 s.

No d, f or h row: I did not check any test's claim against its Lean credit, so d is unexamined, not empty.

## Three strongest finds

1. `test_first_step_shared_scores.py`: 119 s and 800 seeds for a test whose own docstring says it cannot see the rule
   it names, and names the 33 s file that can.
2. `test_attention_block_grid.py` grid: ~145 s asserting finiteness over an optimizer x gauge grid whose derivations
   are already byte-pinned by the derivation golden.
3. Experiments and tool audits kept as tests (`test_damping_observation`, `test_demos_dryrun`, `test_cert_whatif`, the
   three capture-recorder tests, `test_adam_batch_feature_counterexample`): ~390 lines with no shipped behaviour behind
   them.

## Owner's call, not counted

- `test_code_check.py` (1,032 lines, 285 s, 203 ids): plants for `tools.code_check`, a repository lint, not a shipped
  check. Class e if the lint is not counted as a rule the suite relies on.
- `test_bands.py` (492 lines, 41 s): calibrates `tests.bands`, test-only code, but every measuring test's band rests on it.
- `test_disk_cache.py` costs 546.6 s for a suite cache, which CLAUDE.md exempts; the time, not the tests, is the question.
- `test_attend_init_moments.py` is one test at 1,217.9 s, above `LONGEST` = `SUITE_SECONDS / 3` = 1,200 s in
  `test_file_times.py`. I did not run it to see whether that gate fails on master.
- `test_dropout.py` drives its conformance through `experiments.dropout_noise` helpers (`build`, `derive`, `measure`,
  `train`), and `test_first_step_alignment.py::test_the_release_proxy_s_own_rows_read_through_it` through
  `experiments.lr_power`: not deletions, but shipped-path checks that depend on experiments code.

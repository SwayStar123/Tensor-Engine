F200-L03 | DONE | 16 ledger rows (~330 items, ~2,300 recorded s, mostly pro-rata) in tests/test_[p-z]*.py; only 6 rows high confidence

Read-only audit at master bbf02df, no tests run (bare VM). In scope: 147 files, 48,319 lines, 30,968 s in
`tests/file_times.json`. About 45 min: I opened the 12 heaviest files and every file matching a class pattern
(experiments imports, skips, seed/width parametrisation); the other ~110 files were not read, so this ledger is a
lower bound, not a clean bill.

Seconds: exact only for `PER_TEST` files (rows 3). Elsewhere `~` = file seconds x items / file items, which can be
far from the test's own cost.

## Ledger

| # | file::id | lines | seconds | class | guarantee line | conf. |
|---|---|---|---|---|---|---|
| 1 | test_spread_attention_check.py::test_each_normaliser_is_read_against_its_own_predicted_rms | 5 | ~253 | g | `tests/plants/validate.py:484` plants the same two calls (`Replayed(transformer, 0.7, factor=3.0/1.0, rising=True)`), run by `test_plants[tensor_engine.validate:spread_attention]` | high |
| 2 | test_spread_attention_check.py::test_one_seed_cannot_be_read | 3 | ~253 | g | same plant entry, second `Plant` (`seeds=1` raises ValueError, `seeds=2` silent) | high |
| 3 | test_rule_findings_grid.py::test_grid_carried_terms_dominate_except_where_the_logit_scale_changes[25 ids] | 16 | 898.6 | f (+a) | the predicate is computed in `tests/derivation_grid.py:169`, not shipped, against a hand-written exception; each grid tensor's forward/delta is in the derivation golden text (`derivation_grid.py:124`) | medium |
| 4 | test_rulecheck_differential_kinds.py::test_comparison_sees_each_new_kind_direction_mutated[51 ids] | 4 (+41 shared) | 383.8 | b | the comparison's power: `test_comparison_sees_a_wiring_bug[3]`; reach of every kind / arm: `test_the_queries_reach_every_kind_channel_and_reading`, `test_every_rule_set_branch_is_exercised` | medium |
| 5 | test_rulecheck_differential_model.py::test_comparison_sees_each_depth_stack_direction_mutated[3] | ~74 shared | ~122 | b | as row 4 | medium |
| 6 | test_rulecheck_differential_model.py::test_comparison_sees_a_dropout_wiring_bug | ~15 shared | ~41 | b | as row 4; its clean half is the corpus shards' | low |
| 7 | test_release_design.py (3 tests) | 61 | 8.2 | e | audits `experiments.release.design`; CLAUDE.md "not tests: audits of experiments/ code" | high |
| 8 | test_release_premises.py (4) | 81 | 8.4 | e | audits `experiments.release.premises` (its own docstring) | high |
| 9 | test_release_seeds.py (4) | 73 | 8.9 | e (+d) | `experiments.release.seeds`; one test is a Monte Carlo of the margin's power | high |
| 10 | test_release_stage1.py (5) | 100 | 32.3 | e | `experiments.release.coord` / `arms` gate plumbing | high |
| 11 | test_release_train.py (8) | 225 | 27.3 | e | `experiments.release.train` / `arms`; names read only, some may reach shipped groups | low |
| 12 | test_stream_reaches_compose.py (5) | 123 | 12.9 | f | a width-128 Llama measurement that validated `crossover.PATH_MIX`, on `experiments.release` code | medium |
| 13 | test_sequence.py: the two readers of `_beta_half_fit` (lines 413, 427) | ~50 | ~5 | f | a 3-seed `experiments.attn_seq_nonlazy` fit; bodies not read | low |
| 14 | test_piecewise.py: six seeded tests (30+30+20+20+20+20 ids) | ~75 | ~200 | c | random-tree fuzzing ("no fuzzers"); `core.le` / `core.witness` are proved (`Proofs/Core/Scale.lean`), but `exponents.py` still decides with its own `_violation` / `_positive_ray`, so these go only once it calls the core | low |
| 15 | test_typed_refusals.py::test_the_fast_cases_reach_every_layers_refusal | 5 | ~4 | e | depends on `experiments.fuzz.graphs` seed 12 for the DerivationError arm | low |
| 16 | test_probes.py::test_optimizer_response_detects_nonlinear_rademacher_incoherence[3 widths] | ~25 | ~0.7 | c | one rule over three widths; body half read | low |

Class h, marks to remove (no test deleted, 0 s):
- `skipif(not core.available())` at `test_plants.py:481`, `test_read_levels.py:25`, `test_vanish.py:17` can never
  skip: `conftest.check_core_built` aborts the run first. Dead opt-outs.
- `rulecheck_differential_shared.py:1637`: `test_every_branch_of_a_modelled_rule_is_exercised` skips without
  `sys.monitoring`, and `pyproject.toml` allows Python 3.11: the branch gate vanishes silently there.
- `tests/plants/validate.py:504`: `| (OWN_ROWS if FORKS else {})` drops plants where forking is unavailable.

## Totals per class

| class | rows | items | seconds |
|---|---|---|---|
| a asserts nothing shipped | 0 (secondary on row 3) | 0 | 0 |
| b per-case mutant | 3 | 55 | ~547 |
| c unread axis | 2 | 143 | ~201 |
| d MC of proved claim | 0 (secondary on row 9) | 0 | 0 |
| e test-only / experiments code | 6 | 25 | ~89 |
| f finding kept as test | 3 | 32 | ~917 |
| g duplicate of cheaper test | 2 | 2 | ~506 |
| h silent opt-out | 3 marks | 0 | 0 |
| total | 16 | ~257 tests / ~330 ids | ~2,260 |

High confidence only: rows 1, 2, 7-10 = 18 tests, 318 lines, ~564 s (506 of it pro-rata).

## Three strongest finds

1. **Rows 1-2: exact duplicates of a plant.** The plant imports `Replayed` from this very file and repeats both
   calls. Certain deletion; the saving is uncertain because the file has no per-test times.
2. **Row 4: 51 per-kind mutants (383.8 s recorded).** Each re-proves that the Lean comparison sees a shifted
   exponent, which three planted wiring bugs already show; reach is gated separately.
3. **Row 3: a finding kept as a test (898.6 s recorded).** It asserts a test-side predicate with one hand-written
   exception. Most of the recorded time is probably the shared derivation-grid cache build, which other readers
   would still pay.

## Not deletable, but where the time is

- `test_rulecheck_differential_corpus.py` (6,167.7 s, 12 shards) and `test_plants.py` (4,906.1 s, 1,513 units) are
  sanctioned by CLAUDE.md (differential boundary; plant per check). 109 plant entries carry `core=True`; whether a
  core soundness proof makes any redundant was not checked.
- `test_spread_attention_check.py` (4,302.9 s, 17 tests) is the third-heaviest unit in scope.
  `test_the_null_fires_at_most_at_the_level` runs the check 1,600 times and is the likely cause; a closed-form
  null would replace it. Unverified: needs per-test timing.
- `test_primcheck_coverage_d.py` (1,499.7 s, 1 test) replays every group; not examined beyond its 10 lines.

## Not covered

`test_uniqueness`, `test_pool_shared_gram`, `test_rule_memo`, `test_soundness`, `test_setup_oracle`,
`test_rules_data` (500-815 s each) were only grepped, and so were all files below ~300 s not named above.

# WN4a (test_plants, test_soundness, test_forward_state, test_copies)

Seconds below are from a loaded 4-core box (load ~13), for judging rows only, not timings.

## tests/test_copies.py

Surviving plants are clean readings in tests/plants/copies.py, run by test_plants keys `tests.copy_deviation_audit:<name>` (a clean case that fires or raises fails the key). The calls are identical to the deleted asserts, so no extra fault was planted.

| test | verdict | result | surviving check | reason |
| --- | --- | --- | --- | --- |
| a_fixed_sum_mixing_of_exact_copies_is_exact_at_init | DELETE | applied | deviation_misses clean `_SINKHORN` (expected None) | same Case |
| a_fixed_sum_mixing_s_change_..._survives (4) | DELETE | applied | surviving_product_missed clean, all four (drawn, change) pairs | same calls |
| a_hyper_connection_s_init_write_meets_the_branch_change | DELETE | applied | branch_change_missed clean | same call |
| a_shared_table_s_update_reaches_its_lookup... | DELETE | applied | lookup_update_missed clean | same call |
| an_init_deviation_through_a_shared_zero_init_map... | DELETE | applied | deviation_misses clean `_ZERO_MAP` | same Case |
| a_repeated_mhc_stream_from_exact_copies... | DELETE | applied | lp_misses_deviation and mixing_drops_stream_deviation clean on `_MHC` | same graph and args |
| a_stream_whose_branch_alone_updates_per_copy... | DELETE | applied | lp_misses_deviation clean branch_biased_stream | same call |
| a_stream_fed_by_another_streams_deviation... | SHRINK | applied (flow-set assert kept, renamed `..._shares_its_copy_flow`) | mixing_drops_stream_deviation clean (cross_fed_streams, A, M) | |
| copies_exact_at_init_keep_their_trained_deviation_in_the_lp | SHRINK | applied (renamed, `_in_the_lp` dropped) | lp_misses_deviation clean gained_mix | |
| a_centered_change_through_a_frozen_readout... | SHRINK | applied | centered_readout_understated clean | deviation_misses(CENTERED) kept |
| sinkhorn_exact_and_finite_residuals_match_theory | SHRINK | rejected | - | tiny torch ops, no saving |
| sinkhorn_copy_rule_matches_the_executed_projection | SHRINK | rejected | - | its (given, eps) grid already is the proposed set of cases; cheap |

7 delete rows and 3 shrink rows applied, 2 rejected.

Pre-existing failure (identical on a copy of HEAD's file): `test_new_affine_primitives_center_constant_and_varying_cotangents[depth-stack|depth-push|spatial-transform]` (TypeError 'Dim' object is not iterable / "x0 is not a residual stream" / IndexError in spatial_transform.py:52). Needs the lead's attention; not caused by these cuts.

## tests/test_plants.py (plant keys) - no edits

| key | verdict | result | reason |
| --- | --- | --- | --- |
| soundness:check_changes, check_fixed_sums, unchecked_extent | SHRINK | gone (already applied by 7259238) | now 6s, 15s, 1s (recorded 274/207/182 are stale) |
| validate:sinkhorn_logit_range | SHRINK | rejected | three distinct faults all retained by the report; reuse of bases needs edit outside scope: tests/test_norm_eps_dominance.py |
| validate:_checks | SHRINK | rejected | clean measurements already cached; cost is the powered MLP run for the STEEPER fault (calibrated seeds) |
| validate:_module_measured | SHRINK | rejected | cost is `_slices_lost`; probed depth ratios (1,2) and width axis: the first stops reaching the guard, the second is not cheaper |
| solve:state | SHRINK | rejected | already ~22s; distinct raise sites |
| setup_plan:setup_plan | SHRINK | rejected | per-law traces already cached; each fault is its own raise site with its own law or marker build |
| validate:fixed_id_law | SHRINK | rejected | ~20s; disagreement and missing-key sites both required |

Harness tests: KEEP rows, untouched.

## tests/test_soundness.py - no edits

| test | verdict | result | reason |
| --- | --- | --- | --- |
| no_declared_fact_is_refuted... | SHRINK | rejected | corpus already one site per declaration; hand-picking loses audit coverage with nothing surviving |
| a_window_cover_claim_holds_on_executed_average_pools | SHRINK | rejected | ~23s loaded; the only execution check of `covers`' boundary arithmetic over these configs |
| a_planted_wrong_declaration_is_refuted | SHRINK | rejected | rows cost <1s each after the shared corpus setup; the plant searches undeduplicated sites, so it does not guard that the deduplicated audit corpus catches the fault |
| the_extents_not_compared..._are_the_listed_ones, the_skipped_probes_are_the_listed_ones | RELAX? | rejected | already keyed by (kind, side, reason) / (kind, fact) -> reason; no incidental site spelling |

## tests/test_forward_state.py - no edits

| test | verdict | result | reason |
| --- | --- | --- | --- |
| cached_check_refuses_whatever_the_fresh_one / fresh_check_refuses... | SHRINK | gone | already merged into `test_the_cached_check_refuses_the_mutations_that_change_the_forward` |
| fold_dedup_does_not_change_the_fresh_verdict | SHRINK | gone (already applied) | only closure cell and block attribute remain |
| init_and_apply_multipliers_leave_the_forward_state... | SHRINK | gone (already applied) | current 6 cases are the proposed marker/free/tied/mlp x gauge matrix |

## Pytest summary lines (changed files and surviving checks)

- `pytest tests/test_copies.py -q -p no:cacheprovider` -> `3 failed, 61 passed in 89.40s (0:01:29)` (the 3 are pre-existing, above)
- `pytest tests/test_plants.py -q -k "copy_deviation_audit:"` -> `8 passed, 1600 deselected, 2 warnings in 214.40s (0:03:34)`
- (unchanged files, for row decisions) `pytest tests/test_plants.py -k <9 SHRINK keys>` -> `9 passed, 1599 deselected, 74 warnings in 1063.90s (0:17:43)`
- `pytest tests/test_soundness.py -k "planted_wrong or window_cover"` -> `88 passed, 56 deselected in 237.05s (0:03:57)`

## Files changed
- /home/user/Tensor-Engine/tests/test_copies.py

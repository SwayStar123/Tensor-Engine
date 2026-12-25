F200-L06 | DONE | 21 `slow` marks and 4 core skipifs are dead; 4 strict xfails hide asserts; 24 count-only `len` asserts and 20 one-sided measured bounds have a derived replacement

Static audit of `tests/` at master bbf02df. Nothing was run (the VM has no torch or core), so "dead" below means
dead by construction, not observed. No source file was edited.

Method: marks by grep, each site read. `len` asserts and one-sided bounds by an AST scan (`len_asserts.tsv`: 201
`assert len(x) == <number>`; `one_sided_bounds.tsv`: 582 one-sided comparisons against a float in 525 assert lines,
no `abs` / `approx`). Of those I read the 52 `len` rows whose expression is not used again after the assert, and
about 60 bound rows (every slope-vs-exponent and ratio-vs-prediction row I could find). **The other 149 `len` rows
and about 465 bound lines are unread**: most bound lines are closed-form claim checks, but that is a guess.

## 1. Marks

### `slow`: 21 sites, all dead
`slow` is not registered (`tests/conftest.py:113` registers `corpus` and `torch_threads` only), nothing reads it
(no `get_closest_marker("slow")`, no `-m` in README, `tools/land.py` or `tests/schedule.py`), and CLAUDE.md says
one suite, no tiers. Each site also raises `PytestUnknownMarkWarning`. Delete all:

| file:line | note |
|---|---|
| test_demos_dryrun.py:114 | |
| test_tp_limit.py:1209, 1254 | |
| test_zero_limit_loss.py:79 | |
| test_tp_exact_zeros.py:331 | |
| test_tp_grouped.py:15 | module-wide |
| test_tp_primitives.py:37, 1151 | 1151 repeats the module mark at :37 |
| test_o17_soundness.py:201 | two params |
| test_copy_sum.py:587, 616, 645 | |
| test_precision_stagnation.py:421 | one param |
| test_lint_demo.py:217, 233, 256, 308, 344, 372, 393 | |

### xfail: 17 decorator sites + 1 imperative helper, all strict
Strict means a dead one fails the train, so none can be silently dead. Problems:

| file:line | finding | proposed change |
|---|---|---|
| test_conformance.py:1938 | `raises=AssertionError` over 4 asserts and a mutation loop; whichever fails first hides the rest, including `c.engine == -2` and the `shift` detection loop | keep the derivation asserts (names, `undetermined is None`, `engine == -2`) live; put only `gate(rows, ...) == ([], [])` behind `slope_null.expected_miss` |
| test_desiderata.py:1450 | 3 asserts behind `raises=AssertionError`; the reason names only the `sigma` one | split: `"W_v" in d.unattained_delta` and the lazy / unmet assert live, the `sigma` assert alone xfailed |
| test_bound_types.py:94 | no `raises`: any error in `_untagged()` xfails. It is also the negation of the live test at :91 (`set(_untagged()) == EXPOSED`, `EXPOSED` non-empty at :85) | delete the test |
| test_code_check.py:670, 679 | no `raises`: a crash in `flagged` xfails | add `raises=AssertionError` |
| test_generality_audit_calculus.py:122 | `raises=ValueError`, so `lamb.lr == lion.lr` is never reached; the docstring calls the target "unverified p15 theory" | delete, or keep only as a refusal test (`pytest.raises(ValueError)`); an unverified rule is not a test target |
| test_generality_audit_primitives_b.py:93 | `raises=DerivationError`; `issues == []` unreached. Acceptable: it becomes live when the refusal goes | none |
| test_generality_audit_primitives_a.py:1 | docstring says "strict xfails"; the file has none | fix the docstring |

Fine as written (single assert or a narrowed raise): test_conformance.py:2267, test_routing.py:1932,
test_forward_check.py:1098, test_frontend_scan.py:709, test_code_check.py:708 and :720,
test_frontend_cases_layout.py:96, test_frontend_cases_undet.py:96 and :101 (guarded by `pytest.fail`),
test_generality_audit_frontend.py:107, slope_null.py:182 (`expected_miss`: preconditions stay live).

### skipif / skip: can it be true on a normal Linux box?

| file:line | condition | on Linux | proposed change |
|---|---|---|---|
| test_plants.py:481, test_read_levels.py:25, test_vanish.py:17, test_derivation_certificate.py:33 | `not core.available()` | never: `conftest.check_core_built` aborts the run first | dead, delete all four |
| test_defn.py:12 | `importorskip("torch")` | never: `conftest.py:48` imports torch | dead, plain import |
| test_frontend.py:1494, test_lint.py:907 | no CUDA | **true** on the train's box (no GPU) | these never run on a train; say so in `docs/todo.md` or drop them |
| test_core.py:128 | `platform != "win32"` | **always true** | runs only on the Windows reference machine; state that next to the execution golden |
| test_derive_cache.py:92, rulecheck_differential_shared.py:1637 | no `sys.monitoring` | **true** on Python 3.11, which `requires-python >= 3.11` allows | raise `requires-python` to 3.12, or abort like `corpus` |
| test_frontend.py:4074 | `growing_window` without sliding visibility | **always**: 8 of 24 cases skip | build the valid combinations in the parametrize list |
| test_conformance_coverage_replica.py:173 | model has no open lr | **true** for any such model | parametrize over the models `open_lrs` is non-empty for, and assert the derived set of the others |
| test_file_times.py:90 | session is not the whole suite | true on a partial run only | none |
| test_lean_cache.py:1161 | no `openssl` | true on a minimal image (present here) | abort instead of skip |
| lean_runner.py:36 | no `lake` | aborts unless `TE_REQUIRE_LEAN=0` | none |
| test_own_rows.py:32, test_lean_cache.py:701, 998, 2190, 2204, 2212, 2222, 2260, test_file_times.py:120, 148, 200, 210, 242, test_tp_parity.py:1521 | Windows-only conditions | never | none |

## 2. `assert len(x) == N`

Count-only (nothing else in the test reads the contents). Assert the contents:

| file:line | now | assert instead |
|---|---|---|
| test_frontend.py:7429 | `len(traced.integer_inputs) == 1` (the test's only assert) | the input's name |
| test_frontend.py:1113-1114 | `len(return_inputs) == 2`, `len(loss_inputs) == 1` | the tensor names, and `loss_inputs[0] in return_inputs` |
| test_frontend.py:2567 | `len(records) == 6` | `2 * len(models)`, and each record's dtype pair |
| test_frontend.py:3802 | `len(shape) == 1` | the shape itself |
| test_frontend_postnorm.py:231 | `len(branches) == 8` | the set of names, built from the model's blocks |
| test_frontend_cases.py:154 | `len(spans) == 3` | `set(names)` is the q / k / v slices |
| test_frontend_reach.py:498 | 2 constants | the two targets |
| test_defn_leaves.py:191 | `len(g.params) == 2` | `set(g.params)` |
| test_param_groups.py:376 | 2 groups | the groups are `sgd[0]` and `adam[1]` |
| test_position_reduce.py:174 | `len(graph.ops) == 1` | `graph.ops` equals its snapshot from before the refused call |
| test_executor.py:739 | 1 note | the note's text |
| test_fused_slices.py:481 | 3 slices | the slice names |
| test_netsor.py:178 | 3 `W` steps | their layers `[0, 1, 2]` |
| test_tp_parity.py:87, 1168 | 2 parts | the parts' parity keys |
| test_tp_parity.py:941 | 1 refusal | its message |
| test_release_stage1.py:61 | 1 look | which look |
| test_desiderata.py:311 (two) | 2 pivots | the pivot variables |
| test_batch_norm_statistics.py:352 | 2 links | the links |
| test_lean_cache.py:465 | 3 lines | the lines |
| test_tp_review_regressions.py:425 | history of 3 | the recorded steps |
| test_solve_lp.py:1288 | `len(passed) == 40` | the product of the loop's ranges, not a literal |
| test_rule_memo.py:677 | `len(computed) == 7` | the list of computed keys |

Delete: test_claims_linear.py:192 (the unpack `(coherent,) = ...` two lines below already requires one term).

Kept as they are (the count is the behaviour: a call counter of a memo or cache, or `len({...}) == 1` meaning all
equal): the other 27 of the 52 read. Unread: 149 rows whose expression is used again after the assert.

## 3. One-sided measured bounds

| file:line | now | derived value to assert |
|---|---|---|
| test_lineage.py:1900 | `growth / 8**e < 1.15` | `_grows_as(8**e, ...)`, two-sided, with the coherent sum's finite-size `excess` |
| test_lineage.py:2049 | `growth / 16**e < 1.15` | `_grows_as(16**e, ..., ratios=(4, 64))` |
| test_lineage.py:2143 | `< 1.15`, then `> 1/1.15` as a listed miss | one `_grows_as` band; 1.15 is not calibrated |
| test_depth_tied.py:304 | `slope < forward + 0.1` | `_centred(slopes, forward)`: L writes at L^-1 give exactly the forward exponent |
| test_depth_tied.py:315 | `< forward + 0.1` | `_centred(..., forward)` |
| test_depth_tied.py:316 | `> forward + 0.4` | `_centred(..., forward + 1/2)` (the docstring's coherent +1/2) |
| test_depth_tied.py:434 | `< engine + 0.1` | `_centred(..., engine)` |
| test_depth_tied.py:435 | `> engine + 0.4` | `_centred(..., engine + 1/2)` |
| test_depth_tied.py:504 | `attained < bound - 0.4` (two derived floats) | `bound - attained == Fraction(1, 2)` on the exact Monos |
| test_gradient_peak.py:179 | `mean < upper + 0.15`; the bracket's lower end is dropped | `lower - band <= mean <= upper + band` with the seeds' band; the helper lives in `experiments/`, so move it or delete the test |
| test_copy_sum.py:316 | `growth - (e - 1/2) > 0.3` | delete: `_at_slope(growth, e)` on the line above already pins it |
| test_soap_spread.py:39 | `slope(0.8) > exponent + 0.1` | the closed form of the finite-range slope (PR = H_n(a)^2 / H_n(2a)), as :37 does for a = 1 |
| test_soap_spread.py:38 | `0.05 < slope(1.3) < 0.2` | the same closed form |
| test_claims_trained_deep_sym.py:147 | untied `< 0.4` | band about 0 (L ms(sP) is Θ(1)) |
| test_claims_trained_deep_sym.py:148 | tied `> 0.7` | band about 1 |
| test_claims_trained_rules.py:233 | `< 0.5` | `_width_slopes(...).conforms(0.0)`, as :231 |
| test_claims_trained_rules.py:229, 297 | `> 0.5` | the derived growth exponent of gain / independent (not read off the test; needs the claim) |
| adam_programs.py:138, 140 | `slope < -0.25`, control `> -0.25` | `abs(slope + 1/2) < 0.25` and `abs(slope_c) < 0.25`: the docstring's s.e. already gives both sides |
| test_claims_trained_attention.py:324 | `< -0.5`, "no attainment asserted" | delete: an observation with no derived value |
| test_depth_zero_init.py:509 | random-init coherence slope `< 0.5` | the derived exponent (presumably 0; not checked) with the band used at :508 |

Two-sided but an order wide, same fix (band about the derived -1): test_claims_rates_pair.py:190, 216;
test_claims_trained_rules.py:260.

## Totals

| | sites | change proposed |
|---|---|---|
| `slow` | 21 | 21 deleted |
| xfail | 18 | 4 hide asserts or over-catch (split / narrow), 2 deleted, 1 stale docstring |
| skipif / skip | 29 | 5 dead, 7 can skip on Linux (2 CUDA, 1 Windows-only, 2 Python 3.11, 1 always-skipped cases, 1 per-model), 1 abort instead |
| `len(x) == N` | 201 found, 52 read | 24 strengthened, 1 deleted, 27 kept, 149 unread |
| one-sided bounds | 525 lines found, about 60 read | 20 strengthened, 2 deleted, 3 wide two-sided, about 465 unread |

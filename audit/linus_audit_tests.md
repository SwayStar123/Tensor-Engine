# Linus audit: tests/

Scope: `tests/` at master 982e7dd47. 416 `test_*.py`, 7470 top-level `def test_`, 174k lines. Read-only; nothing was run (no pytest, no torch import). Every line cited below was opened and read; prevalence numbers are grep counts over `tests/test_*.py` unless stated. Confidence: certain = I read the code and the claim is about what the code literally does; likely = read, but the consequence depends on something I could not execute; suspected = pattern-level.

Verdict up front: this is not a Goodharted suite in the usual sense. The core machinery (calibrated nulls, power checks, mutation tests, strict xfails, Lean differential) is better than most research code. The rot is elsewhere: (1) measured numbers written into tests as expectations under the label "tripwire", (2) two parallel statistical regimes, one rigorous and one "abs(slope) < 0.6", (3) goldens nobody can review, one of which is red by design on the only platform the suite runs on, (4) a quarter of the suite testing experiment scripts, not the engine.

## 1. Findings, worst first

### F1. Measured offsets are hard-coded as expectations; tests named for the exponent pass on the fitted number. (certain)
66 `Mean(<value>, <se>, <df>)` literals in 12 files (`grep -nE 'Mean\((-?[0-9.]+), *[0-9.e-]+'`), most of them recorded offsets (the 5 in test_conformance.py:1227-1255 are unit tests of `Mean` itself; I did not open the hits in test_propagation_measured / test_rule_findings / test_second_moment).
- `tests/slope_null.py:142-158` (`misses`): "A key with a recorded offset ... is gated instead two-sided around engine + offset". So the assertion becomes measured == engine + previously_measured.
- `tests/test_depthmix.py:204-206`:
  `# recorded offsets (regression tripwires, not tests of the exponent), measured on held-out seeds`
  `ZERO_QUERY_OFFSETS = {("tied", "read_attn0"): Mean(0.179, 0.023, 7), ("tied", "read_out"): Mean(0.150, 0.023, 7), ...}`
  used by `test_measured_zero_query_reads_of_a_tied_stack_do_not_shrink` (line 209), whose docstring opens "each read's slope is at the exponent the engine derives" and then admits "at L <= 32 every slope sits off its exponent beyond the band, gated around its recorded offset". All four keys are offset. The only exponent content left is `mean.rejects(other)`: closer to 0 than to -1/2. An offset of 0.18 on a gap of 0.5 is a third of the distance to the wrong answer.
- Same construction: `test_dropout.py:169-176` (W_out offset 0.150), `test_precision_accumulation.py:629-660` (34 `Mean(` literals in the file), `test_lipschitz.py:1834-1842` (NORM_OFFSETS), `test_gain_lr.py:159-162`, `test_muon_rank.py:241,279`, `test_depth_tied.py:295`, `test_hyper_depth_tied.py:77`.
Damage: CLAUDE.md says tests "compare against the derivation's predictions, never hand-written exponents, constants or cases" and the engine is "theory-only". These are fitted constants in the gate. Whether the engine's exponent is right at these sizes is exactly what the test stopped asking. The comment says so itself ("not tests of the exponent"); the test names do not.
Fix: either derive the subleading term and test that, or extend the sizes until the band covers the exponent (the docstring says L = 256 does it for depthmix: make that the slow test), or rename every such test `..._regression_tripwire` and move them out of anything called conformance. Do not let a function named `misses(measured, engine, offsets)` return "no misses" when the engine missed.
Checked by: reading slope_null.py:142-158, validate.py:138-167 (`Deviation`), and each cited table with its consuming test.

### F2. "Band's edge" tests demand that the engine MISS on one seed range. (certain)
`slope_null.py:161-166` `expected_miss`: `if not missed: pytest.fail("XPASS(strict)")` else `pytest.xfail`. Used for noise, not bugs:
- `test_lipschitz.py`, comment above `GROWING_EDGE` (~:1673): "the gated initialisations put these mlp constants' last slopes beyond their band (-0.047 to -0.058), held-out ones (seeds 1000 on) within (-0.010 to -0.034): gated apart" -> `GROWING_EDGE` = 6 mlp labels, each a parametrized test (`test_measured_constants_last_slope_at_the_band_edge`, ~:1700-1708) that fails if the slope conforms.
- `test_dropout.py:173-174` `MLP_EDGE` ("the held-out seeds put it beyond the band, the gated ones within (gated apart, stale)"), test at 245-250.
- `test_gain_lr.py:162,421-423` `TRAINED_EDGE`; `test_precision_accumulation.py:1259-1261` `BAND_EDGE`; `test_lipschitz.py:1895-1897` `NORM_EDGE`.
Damage: these pin which side of a 99.7% band a particular seed set lands on. They carry zero information about the engine and will flip on any torch/BLAS/seed-order change, in either direction, producing a red run that means nothing. It is cherry-picked seeds with extra steps. 5 files.
Fix: a marginal result is "not established". Add seed sets until `Mean.narrow`/power resolves it, or delete the edge rows. Never encode "seeds 0..7 say no, seeds 1000.. say yes" as a test.
Checked by: reading each table comment and consuming test.

### F3. The execution golden is red by design on Linux, where the whole suite runs. (certain that the docs say so; I did not run it, and cloud_leads/19.md and 26.md are older lead briefs)
`tests/test_behaviour_dump_execution.py:5-6` byte-compares `tests/golden/execution.txt` (9281 lines). CLAUDE.md:73,80 ("The one local run is the Windows execution-golden test", "regenerated on the Windows reference machine"); `docs/cloud_leads/19.md:44-46`: "Not the execution golden: list its expected diff against master's Linux dump", "rerun until every test has a passing run, except the Linux execution golden". Local agents are forbidden to run pytest, cloud agents run Linux.
Damage: the test that covers `EngineOptimizer` steps, traced graphs and `GraphModel` forward byte-for-byte has no automated green/red signal anywhere except one manual Windows run by the lead. In the cloud it is a standing expected failure eyeballed as a diff-of-diffs. A real regression hiding among platform float noise will be waved through. 56 commits have touched the file.
Fix: stop byte-comparing platform floats. Dump structure exactly and numbers with a stated relative tolerance (or as exact rationals / hex of deterministic integer ops), so one golden passes on both platforms; or keep a Linux golden next to the Windows one. A permanently-failing test is not a test.

### F4. derivation.txt: 37k-line golden, regenerated wholesale, unreviewable. (certain for the mechanics; likely for the damage)
`tests/test_behaviour_dump.py:17-25`: on mismatch, the failure message tells you to run `python tools/behaviour_dump.py derivation --update`. 36 commits touch `tests/golden/derivation.txt`; commit 47b48c818 changed 10199 lines of it in one PR, 4629cd67f 1119 lines. Lead prompts ask for "the derivation golden explained line by line" (`docs/cloud_leads/100.md:18`), which nobody does for 10k lines.
Damage: the golden asserts "what the code returned last time". It catches accidental drift in refactors (useful) and nothing else. Any wrong exponent that was wrong when frozen is now a protected behaviour, and a rule change that breaks 3 unrelated cells rides in with the 10k intended ones.
Fix: keep it as a refactor guard but (a) split per graph/optimizer so diffs are local, (b) make the update tool refuse unless each changed block is named in a changelog entry (the propagation prereg test does exactly this with `CHANGED`, test_propagation_prereg.py:19-60: copy that), (c) do not count it as correctness evidence anywhere.

### F5. Two statistical regimes: slope_null (calibrated) vs. `abs(slope) < 0.6` (not). (certain)
518 lines match loose literal tolerances (`abs(...) < 0.x`, `rel=0.x`, `atol=0.x`). Worst, on exponent claims:
- `tests/test_claims_trained_rules.py:211` `assert abs(_loglog_slope(widths, vals)) < 0.5`, `:215` `< 0.6`, `:370` `< 0.6  # Theta(1): width^0`. These are mean squares, so 0.6 lets an RMS exponent of 0.3 through; in the same test `> 0.5` (line 213, another quantity) is what counts as growth. Four or five widths, 32..256/512.
- `tests/test_claims_trained_deep.py:94-100`: `< 0.5` for "O(1) in width and in depth", `< 0.4` around -1.0; widths (32, 64, 128), depths (2..16), `_measure(n, 4, alpha)`.
- `tests/test_rule_findings.py:387-389`: docstring "Band: +-25%, holding the measured spread over these cases", `assert predicted > 2 and 0.75 < excess / predicted < 1.25`. That is a tolerance chosen after looking at the data, stated in the docstring.
- `tests/test_tp_limit.py:753` `abs(slope - exponent) < 0.1`, `test_claims_blocks.py:659,692` `rel=0.35`, `rel=0.4`.
Damage: CLAUDE.md "Every statistic is calibrated against its null at the operating point; detectors must be shown able to fire". `slope_null.Mean.rejects` enforces this; these tests predate or ignore it. A test named `test_trained_stack_has_the_engine_exponents` that cannot tell n^0 from n^(1/4) is misnamed.
Fix: route every slope assert through `slope_null.Mean` (`conforms` / `rejects(at=competing)`); lint for `abs(.*slope.*) <` in tests.

### F6. Conformance allowances are hand-set and the suite knows 7 wrong rules it cannot see. (certain)
`tensor_engine/validate.py:117` `SMALL_SIZES = 0.25`; per-case overrides `ATTNRES_SIZES = 0.3` (primitives/depth_read.py:415), `REDUCED_SIZES = 0.3` (feature_reduce.py:290), `SCORE_BIAS_SIZES = 0.2` (score_bias.py:21), each justified by a prose comment about "subleading terms", none derived. `tests/test_conformance.py:1836-1849` `UNSEEN_MUTATIONS` lists 7 rule mutations by n^(+-1/2) that go undetected, e.g. `("feature_reduce", "backward", -1)`: "the case needs of the order of 400 seeds (10 now)", `("sink_softmax", "param_activation", -1)`: "about 55 seeds (44 now)", `("score_bias", "delta", -1)`: "the derivation changes but no checked exponent moves".
Damage: for those rules the "numerical conformance test for every primitive" (CLAUDE.md) is decorative: a rule off by sqrt(n) passes. Credit for recording it; it is still a hole, and the feature_reduce row says outright that the shift "stays within the allowance and margin".
Fix: derive the allowance from the sizes (the subleading 1/n term is computable for these graphs) or widen the size range; give `score_bias`/`depth_read` delta a checked quantity that moves. Until then these 7 are todo P0, not a dict in a test file.

### F7. No way to require Lean: 26 files skip silently without `lake`. (certain for mechanism; likely for exposure)
`tests/lean_runner.py:36-38`: `LAKE = shutil.which("lake")`, `requires_lean = pytest.mark.skipif(LAKE is None, ...)`. 26 files use it, including `test_claims.py:378` (`assert "sorryAx" not in axioms`) and every `test_lean_differential*.py`. `conftest.py:353-360` has `--shard`, `--replicas`, `--changed-since`, `--expect-failure`, but no `--require-lean`. "Cloud VMs start bare."
Damage: a VM where elan failed to install reports the whole formal layer green-with-skips. The project rule is "no silent opt-outs" and "merge only on raw logs"; the only defence is a human reading the skip count.
Fix: `--require-lean` (or env) that turns the skipif into a `UsageError`, as `conftest.py` ~:733-737 already does for missing corpus packages ("aborts the run (never skips)"). Same for `test_xarch_smoke.py:21-22` (`pytest.skip("data/cifar-10-batches-py is absent")`).

### F8. ~26% of test lines test `experiments/`, not the engine; some pin fitted numbers. (certain)
89 files under tests/ (45.7k of 174k lines) import `experiments`; 29 (10.6k lines, may overlap) import `tools`; 76 `test_*.py` never mention `tensor_engine`. `tests/test_cross_arch_toys.py:1-2`: "The numbers of docs/research/cross_arch_constants.md ... regenerate", then tables of recorded outputs (`GATE` :14-16, `EXPOSURE`, `GATE_CONVERSION`, `ADAM_EXPOSURE` :69-74) and at :101 `assert gated_optimum(c_g)[0] * c_g == pytest.approx(2.0e-4, rel=0.1)  # the empirical product law of this toy`. `test_coupled_analysis.py` (549 s, the single most expensive file in `file_times.json`, all "fast") is a simulation study of `experiments.release` statistics.
Damage: change-detector tests for research toys and Slurm plumbing cost the same suite minutes and review attention as engine correctness, and a "17k tests green" headline says little about coefficients. The cross_arch tests are about constant conversion, which CLAUDE.md says the engine must never do.
Fix: move to `experiments/tests/` with their own tier; report engine-suite and experiment-suite counts separately; delete tests whose only assert is a recorded toy output.

### F9. The "fast" tier is 98 CPU-minutes. (certain from `tests/file_times.json`)
Sum of `fast` = 5884 s, `slow` = 5747 s, `lean` = 472 s. `test_coupled_analysis.py` 549 s fast, `test_conformance.py` 326 s fast, `test_routing.py` 225 s, `test_release_stage1.py` 210 s, `test_claims_positivity.py` 186 s. conftest.py:6 defines slow as "more than ~10 s" per test, so a file with a hundred 5 s tests is "fast".
Damage: task PRs run "fast tier + touched test files"; a fast tier this size cannot be run per PR. Also two slow mechanisms coexist: the `SLOW` nodeid list in conftest (`is_slow`, :697) and 251 inline `@pytest.mark.slow` in 90 files.
Fix: budget by file-seconds, not per-test; one mechanism for slow (the inline marker), delete the list or vice versa.

### F10. `@pytest.mark.slow` on a helper: dead marker, 8-seed-set executor sweep runs in the fast tier. (certain)
`tests/test_depthmix.py:170-171`:
```
@pytest.mark.slow
def zero_query_reads(seeds) -> tuple[dict, dict]:
```
Not a test; the mark does nothing. Its caller `test_measured_zero_query_reads_of_a_tied_stack_do_not_shrink` (:209) has no mark and is not in conftest's `SLOW` (only two other depthmix ids at conftest.py:135-136). 8 seeds x 2 graphs x depths 2..32 of `GraphModel` forwards in the fast tier (file total 26.6 s fast).
Fix: move the marker to the test.

### F11. Paper-reference compare silently drops `b_in`. (certain)
`tests/test_mlp_width.py:11`: `ROLE_OF = {"W_in": "input", "W_h1": "hidden", "W_out": "output", "b_in": "bias", "b_h1": "bias"}`; `engine_values` (:23-31) writes `values[(role, quantity)]` per param, so `b_h1` overwrites `b_in` for every quantity. TP5 Table 3's "all biases" row is checked on the hidden bias only; a wrong input-bias rule passes `test_tp5_table3` and `test_complete_d_p_epsilon`. Also a hand-written name->role dict in a project whose rule is "roles are derived from graph structure, never from names" (`parameter_roles` exists and is used elsewhere, e.g. test_behaviour_dump.py:42).
Fix: key by param, map to the paper's role through `roles.parameter_roles`, assert every param of the role.

### F12. Known disagreements assert only `!=`; the engine's side is unpinned outside CompleteP. (certain for the lines; likely for coverage gap)
`tests/test_mlp_width.py:38-40` and `tests/test_transformer_width.py:53-55`: `if key in ref.KNOWN_DISAGREEMENTS: assert got != claimed ...; continue`. `references.py:241-254` pins engine values (`DISAGREEMENT_ENGINE_VALUES`) only for COMPLETEP_* and COMPLETE_D_P_VECTOR_EPS_*; `("U_MUP","input","unit_adam_lr")`, `("MOONLIGHT_MUON","hidden","muon_lr")`, `("COMPLETE_D_P_TRANSFORMER","ln_f","adam_eps")` are not in it. For those cells any engine value other than the paper's passes these tests (the derivation golden may pin them indirectly: see F4 for what that is worth).
Fix: require every `KNOWN_DISAGREEMENTS` key to have a `DISAGREEMENT_ENGINE_VALUES` entry (or a stated gauge/identity relation), as `test_references_completep.py:124-127` already does.

### F13. Claims tests restate the claim definitions and grep Lean source for substrings. (certain)
- `.terms == <literal>`: 75 asserts in 38 files, e.g. `tests/test_claims_dropout.py:40`: `assert DROPOUT_FORWARD.terms == (((("x", F(1)),)), (("x", F(1)), ("ratio", F(1))))` : a copy of the data in `tensor_engine/claims/dropout.py`.
- Name/area change detectors: `assert AREA == "Dropout"` style in 9 files; `assert [c.name for c in CLAIMS] == [...]` in 9 (test_claims_dropout.py:32-36).
- Substring checks on Lean/statement text: 171 asserts in 45 files, e.g. `tests/test_claims_gaussian.py:57`: `assert "IndepFun" in claim.lean_identity or "prod" in claim.lean_identity`.
- Paren balancing as a Lean check: 6 files, `tests/test_claims_dropout.py:322`: `assert claim.lean_identity.count("(") == claim.lean_identity.count(")")`. The Lean build is the check; this is noise.
- Boilerplate copied per area: `test_claims_registered*` x11, `test_area_and_claim_names` x10, `test_claims_have_no_exponent_reading` x8, `test_lean_templates_fill` x7 (45 test names recur across files).
Damage: hundreds of asserts that can only fail when someone edits the claim, at which point they edit the test to match. They inflate the count and bury the real content of those files (exact finite-space identities and Monte Carlo checks, which are good).
Fix: one parametrized structural test over all areas in test_claims.py; delete per-area copies, literal `.terms` restatements, substring and paren asserts.

### F14. "Classifies ... fail-closed" test asserts nothing. (certain)
`tests/test_claims_positivity.py:628-636`:
```
@pytest.mark.slow
def test_forward_attainment_classifies_supported_graphs_during_derivation():
    """Every supported primitive and representative shared parameter route is classified fail-closed."""
    ...
    for graph in graphs:
        derive_for(graph, ADAM)
```
No assert, no inspection of any classification. It is a slow "does not crash" over every conformance graph (the conformance tests derive the same graphs; suspected redundant, not verified).
Fix: assert the classification each derivation records (and that an unclassifiable graph raises), or delete.

### F15. Strict xfails are the bug tracker. (certain for the count; judgement on damage)
22 `mark.xfail(` sites in `test_*.py` (some reused across parametrized cases); the generality-audit files alone hold 13 (`test_generality_audit_calculus.py` 5, `_primitives_a` 3, `_primitives_b` 2, `_frontend` 2, `_solver` 1), all added 2026-11-06 with docstrings like "xfail demonstrations of the must-fix findings". Others: `test_depthmix.py:280` ("depth_stack's backward gives the first entry the stack's typical entry's gradient, L^1/2 too small": a known wrong shipped rule), `test_fuzz.py:240` (delta -0.33 vs 0, "open"), `test_sequence.py:116,272`, `test_position_reduce.py:269`, `test_score_row_law.py:293`, `test_route_flips.py:161,164`.
They are strict with `raises=`, which is the right way to do it. But "must-fix" findings living as green-suite xfails is how must-fix becomes never-fix; and `test_depthmix.py:273-277` narrows its own loop (`+ (("embed",) if scale == "training" else ())`) to step around the known-wrong value.
Fix: a session-end line "N strict xfails (engine bugs)" in the pytest summary so the raw log shows the debt; a todo id in each reason; age limit.

### F16. Tests are welded to private solver internals. (certain for counts)
About 127 test files reference private names (grep on `<engine module>._name` or `import ... _name`; approximate); `solve._solve_axis` 72 times (test_solve_lp.py 34, test_desiderata.py 22, test_uniqueness.py 10), `solve._branch_requests` 33, `solve._solve_certificates` 30, `solve._solve_memo` 19; 131 `monkeypatch.setattr(<engine module>, ...)`; `tests/test_frontend.py:29-31` imports `_Recorder, _build_check_graph, _check_graph, _parameter_operation, _symbolic_trace, _validate_gqa_heads`; `tests/test_batch_duration.py:34-36` imports `_filter_gain, _memory_error, _squared_weight_ratio, _trained_scale`.
Damage: with "no backwards compatibility: update the repo's callers in the same change", every internal refactor of solve.py drags dozens of test edits, and the edits are made by the same agent that changed the code: the test follows the code instead of constraining it. Some uses are legitimate fault injection (e.g. `test_stream_sweeps.py:365` disabling `_constant_growth` to show the fallback message); calling `_solve_axis` directly 72 times is not.
Fix: give the LP a public entry (`solve.solve_axis`) if it deserves 72 direct tests; otherwise test through `derive_for`.

### F17. Monolith test files. (certain)
`tests/test_frontend.py`: 9770 lines, 419 tests, inline `nn.Module` classes; `tests/rulecheck_differential_shared.py` 3795 lines of shared helper; `step_constants_cases.py` 2698. With `--dist loadfile` a 9.7k-line file is one scheduling unit and one merge-conflict magnet for every frontend PR. test_frontend also imports `experiments.models.vit` (:27), so an engine test depends on the experiments tree.
Fix: split by op family (there are already test_frontend_reach / _gather / _moe); move the ViT into model_zoo or the test.

### F18. `test_frozen_rules_round_trip_plain_step` patches away derivation and parameterization. (certain; low severity)
`tests/test_behaviour_dump.py:44-52`: `monkeypatch.setattr(tensor_engine, "derive_for", lambda ...: SimpleNamespace(factors={}, numeric_scales={}))`, same for `parameterize`, `_model_cases`, `_optimizers`; then asserts the one hand-built `Rule` survives JSON. It tests the dump tool's serializer of one field on a fake, i.e. test infrastructure testing test infrastructure. Harmless, but it is the pattern: 2284 `monkeypatch` uses in 165 files, 804-line conftest with its own sharder and a 1890-line `test_lean_cache.py`.

## 2. What is actually good

- `tests/slope_null.py`: Student-t bands, explicit power computation (`Mean.power`), `rejects` asserts power >= 0.99 before it is allowed to reject, `narrow` fails loudly when underpowered, pilot/fresh seed separation (`fresh`, `planned`). This is how slope tests should be written; F5 is the complaint that half the suite does not use it.
- Mutation testing of the conformance gate: `test_conformance.py:1804-1831` shifts each primitive rule by n^(+-1/2) and requires the gate to fire or the derivation to refuse; silent ones must be listed (`UNSEEN_MUTATIONS`) and are strict. `test_fuzz.py` plants mutants and checks the calibrated gate flags the right op.
- The frontend's graph-equals-model check is itself negative-tested (`test_frontend.py:1366-1598`: wrong executor output, corruption in small entries, second output, gradients; `test_frontend_moe.py:422`). So the 135 bare `trace(...)` tests are not vacuous.
- Lean differential tests call `torch_ops` itself, cross the process boundary bit-exactly, and justify TOL = 1e-12 in the docstring (`test_lean_differential.py:1-15`). `test_claims.py` checks `sorryAx`, stale generated files, and that rules read coefficients from claims.
- `tests/references.py`: source-anchored paper tables, disagreements carry reasons, "now agrees; remove it" tripwire; `test_references_completep.py` pins both sides.
- xfails are strict with `raises=` everywhere I looked; no `importorskip`; `pytest.raises(..., match=)` 1287 vs 201 bare, 1 `raises(Exception)`; one `assert True` hit and it is `True in reached`. No shadowed duplicate test names within any file.
- `test_propagation_prereg.py`: predictions frozen before the rule change, every changed leaf must be listed with its explanation. That is the right way to run a golden.
- Missing corpus packages abort instead of skip (`conftest.py` ~:733-737).

## 3. Systemic patterns

1. **"Record it as a finding" has become the escape hatch.** When a measurement disagrees with the engine, the workflow produces an offset table, an edge table, a `Deviation`, an `UNSEEN_MUTATIONS` row or a strict xfail, plus a findings_log entry, and the suite goes green. Each is individually honest; collectively the suite's green means "nothing changed since we last wrote down what is wrong". Rule to add: a recorded offset/edge/unseen entry needs a todo id and counts toward a printed debt total in the pytest terminal summary; conformance tests may not take `offsets=`.
2. **Agents write the code and the test in the same change, and the cheapest passing test is one that restates the code** (claims `.terms ==`, name lists, substring greps, private-function calls, wholesale golden `--update`). The reviewer rule exists but reviews diffs, not "would this test fail if the code were wrong". Tool: mutation-score a sample of each PR's new tests in the cloud (the repo already has the mutant machinery in `test_conformance`/`fuzz`); reject tests that kill no mutant.
3. **Two eras of statistics.** Old `abs(slope) < 0.5` tests were never migrated to slope_null. Lint rule in `test_lint.py`: no literal tolerance on a slope/ratio assert outside slope_null; no `Mean(<literal>` outside its own unit tests.
4. **Byte-exact goldens of floats** force a reference machine, which forces a permanently red test elsewhere (F3), which trains everyone to ignore a red test. Tolerance-aware or exact-rational dumps remove the reference machine.
5. **Suite scope creep.** experiments/, release Slurm plumbing, lean cache, sharder, prebuild watchdog all live in one `tests/` with one count. Separate trees and separate headline numbers; budget the fast tier in file-seconds.
6. **CLAUDE.md's "never hand-written exponents" is ambiguous** and currently unenforceable: 356 asserts in 77 files compare against literal `n(...)`/`Mono.of(...)` exponents. For unit tests of a rule that is the only independent oracle and is fine; for gates it is not. Say which in the rule, then lint it.

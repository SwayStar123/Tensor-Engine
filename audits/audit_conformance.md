# Conformance machinery audit: ways a wrong rule passes (2026-12-30, read-only, nothing run)

Base: `origin/master` bbf02df8f5. Read: `tensor_engine/validate.py` (gate, fit, `measure`, `_checks`, `_update_checks`,
`_eps_checks`, `aligned_rows`, `module_conformance`, `confirmed`, `verify_traced`), `coverage.py`, `verification.py`,
`crossover.py` (crossing test), `tests/test_conformance*.py`, `tests/test_module_conformance.py` (gates only),
`tests/known_misses.py`, `tests/plants/{validate,first_step}.py`, `tests/step_constants_cases.py`.
Not read: the module recorder (`validate.py` 3030-3960), the assumption checks (5290-6320), `bounds.py` past its header,
`experiments/release/replica_gate.py`. Every number below is quoted from the repo's own comments; I ran nothing.

CONFIRMED-BY-READING = I traced the code path. SUSPECTED = the logic is read, the outcome on a box is a prediction.

| # | severity | status | one line |
|---|---|---|---|
| 1 | soundness | confirmed (logic), suspected (repro numbers) | A 1/2-unit exponent error passes a depth sweep at 2-16 blocks; `verify` defaults to 2-8 |
| 2 | soundness | confirmed | `coverage` credits "detected at power 0.8" assuming zero finite-size bias, while its gate concedes 0.25 |
| 3 | soundness | confirmed | A refuted `FIRST_STEP_ALIGNMENT` passes `test_primitive_case`; pool / compression / Adam `W_out` is one today, unlisted |
| 4 | quality | confirmed | The pass edge is allowance + k se (up to 2x allowance), but the guard and the calibration test read the allowance alone |
| 5 | quality | suspected | `measure` uses consecutive `manual_seed` seeds, which findings 2026-11-02 says understate SE; the SE is calibrated on numpy data only |
| 6 | quality | suspected | `conformance(graph, opt, axis)` does not check that `axis` moves an executed size: a misnamed axis passes every row |
| 7 | quality | confirmed | Derived bounds and engine-declared undetermined rows are accepted without a pin or a "seen" requirement in primitive cases |
| 8 | quality | confirmed | Coverage holes: SGD outside the MLP, depth outside Adam, batch and duration nowhere |
| 9 | quality | suspected | `confirmed` drops a confirmation row whose test count differs from the pilot's, failing or not |
| 10 | quality | confirmed | Known misses kept outside `tests/known_misses.py` |

Counts: soundness 3, wrong-coefficient 0, over-refusal 0, quality 7.

---

## 1. A 1/2-unit exponent error passes a depth sweep at 2-16 blocks (soundness)

**What.** Every depth conformance run in the suite and the library default fit the slope over 2-16 blocks (or 2-8),
where the repo's own measurement says a 1/2-unit fault shows as 0.12 in the fitted slope, inside every allowance used.

- `tests/test_module_conformance.py:47-50`: "an L^-1/2 init's stream slope is 0.35 +- 0.02 (0.12 at L <= 16, which 0.4
  passed)". That test was moved to `DEPTH_RATIOS = (8, 32, 128)` for this reason.
- Still at 2-16 blocks: `test_transformer_depth` (`ratios=(1, 2, 4, 8)`, `base_depth={"stream": 2}`,
  `DEPTH_SIZES = 0.25`), the `stream_map`, `hyper_residual`, `depth_push`, `depth_stack` cases (`SMALL_SIZES` 0.25 or
  `ATTNRES_SIZES` 0.3), `tests/test_conformance_coverage.py` (`DEPTH = (2, 4, 8)`, `ALLOWANCE = 0.4`).
- Library default: `validate.py:639` `STACK_RATIOS = (2, 4, 8)`, used by `verify_traced` (`validate.py:4558`), judged at
  `SMALL_SIZES` 0.25 (`coverage._outcome`).

**Reproducer (box).** The existing fault of
`test_user_module_conformance_measures_depth_stream_and_detects_wrong_multiplier`, at the default ratios:

```python
# names from tests/test_module_conformance.py
traced = trace(ReluStack, example, None, {"x": "BTF"}, axes={"width": (8, 16), "depth": (1, 2)}, objective=CROSS_ENTROPY)
d = derive_for(traced.graph, ADAM); rules = parameterize(d, ADAM)
sqrt_init = {n: replace(r, init_std=r.init_std + Mono.of(depth=Fraction(1, 2))) if n.endswith("proj.weight") else r
             for n, r in rules.items()}
checks = module_conformance(ReluStack, example, traced, d, sqrt_init, ADAM, ratios=validate.STACK_RATIOS,
                            seeds=MODULE_SEEDS)["depth"]
[f for f in fired(checks, validate.SMALL_SIZES) if f.startswith("forward blocks.stream")]
```

**Expected.** The stream's forward row fails: its true exponent is 1/2 above the derived one.
**Predicted actual.** Empty (error about 0.12 < 0.25 + k se). The planted rule is still caught by the deterministic
`init` row, so also check the same sweep with the fault at the derivation level, where no `init` or `update` row
exists: a wrong depth-sum rule is exactly this case.

**Cause.** `validate.py:639` (default), `validate.py:194` (one allowance for every axis and range),
`tests/test_conformance.py:95, 974`.
**Fix.** Derive the minimum range from the row: a sweep is read only where its leading correction is below the
departure it must see (the crossover calculus already has `Crossover.min_ratio(tolerance)`; a residual stream's 1/L
correction gives the same kind of bound). Below it the row is undetermined, not passed. Raise `STACK_RATIOS` to match.

## 2. `coverage` credits detection assuming zero finite-size bias (soundness)

**What.** `coverage.identified` (`coverage.py:76-84`) credits a side when the coefficient's 1/2 move shifts the row by
at least `SMALL_SIZES + slack + DEPARTURE` = 0.5, and `_cell` then writes "a larger lr by 0.5 in its exponent is
detected at power 0.8". `_outcome` (`coverage.py:62-73`) passes a row with `|measured - engine| <= 0.25 + k se`.
The 0.25 exists because a correct row's slope may sit up to 0.25 from its exponent. With that bias b opposing the
error, a 0.5 error measures 0.5 - b, and the row passes for every b >= 0.25 - k se. The stated power holds only at b = 0.

**Reproducer (no torch).**

```python
from tensor_engine.validate import Check, ERROR_RATE
from tensor_engine.coverage import _outcome, identified
c = Check("delta", "h", engine=0.0, measured=0.25, se=0.01, seeds=16)   # true exponent 0.5, bias -0.25
_outcome(c, ERROR_RATE)                 # Outcome.PASSED
identified(c, {1: 0.5, -1: -0.5})       # {"larger", "smaller"}: both sides credited
```

**Expected.** No credit: the same reading is produced by a rule 0.5 off with a bias the allowance admits.
**Actual.** `Outcome.PASSED`, both sides identified, cell text claims power 0.8.
Item 1's 0.12 for a 1/2 fault is a measured instance of such a bias.

**Fix.** A side is identified only where the move is at least `2 * allowance + slack + DEPARTURE` (the bias may sit on
either side), or the allowance is replaced by a derived per-row correction so that the bias term is zero by
construction. Rows with no spread and no bias (`init`, a sign-like step's `update`) can keep the present rule; say so
per row.
**Adjacent, already in todo.** "lr detection: a +-1/4 lr error is inside `SMALL_SIZES`" (todo L1307) is the smaller
error; this item is the 1/2 error the cell text claims to detect.

## 3. A refuted `FIRST_STEP_ALIGNMENT` passes `test_primitive_case` (soundness)

**What.** `aligned_rows` (`validate.py:6480-6483`) marks an own row whose stated premise the run refutes with both
`undetermined` and `refuted`; `gate` fails it (`validate.py:487`), and `coverage._outcome` returns `FAILED` for it.
`tests/test_conformance_cases.py::test_primitive_case`:

- L205-206 puts both "refuted" and "undecided" labels into `unaligned`;
- L213-214 accepts them as explained undetermined rows;
- L215 gates only `c.undetermined is None`, so a refuted row never reaches `gate`.

Only the undecided ones are pinned (`UNDECIDED`). A refuted one is pinned nowhere as a miss.
`test_primitive_case_alignment_verdicts_are_the_executed_inputs` (L269) even pins
`("pool", "compression", "adam", {"W_out": "refuted"})` as the expected label.

**Reproducer (box).**

```python
checks, d = tests.test_conformance_cases._case_run("pool", "compression", "adam")
[c for c in checks if c.refuted]                      # own W_out
validate.gate(checks, _cases()["pool"].allowance)[0]  # contains own W_out
```

**Expected.** The suite fails, or the row is a listed known miss (CLAUDE.md: a miss is "a failing test or a listed
known miss"). On a user model the same row makes `W_out`'s lr and multiplier `CONFORMANCE_FAILED`.
**Actual.** `test_primitive_case[pool-compression-adam]` is green; `tests/known_misses.py` has no pool entry; a new
refutation in any other case would also be green.

**Fix.** Gate refuted rows (pass every check with `refuted` to `gate_rows`), and list pool's `W_out` in
`known_misses.py` until the premise is no longer stated for that structure (the engine states an assumption its own
execution refutes).

## 4. The pass edge is allowance + k se, the guards read the allowance alone (quality)

**What.** `Check.failure` (`validate.py:408-409`) passes `|error| <= allowance + margin`; a row counts as powered while
`margin <= allowance` (`seeds_needed`, `validate.py:354`). So a powered row passes up to 2x its allowance.

- `ConformanceCase.__post_init__` (`validate.py:589`) only requires `allowance < SHIFT` (0.5).
- Seeds are set to the power rule's minimum for the weakest row times 1.25, so that row's margin is about 0.89 x
  allowance by construction. Transformer width: `TRANSFORMER_SIZES = 0.3`, `TRANSFORMER_SEEDS = powered_seeds(18)`
  ("18 needed at 16 seeds"): margin about 0.3 x sqrt(18/23) = 0.27, pass edge 0.57 > 0.5. At k about 4 the row's se is
  about 0.07, so a clean 1/2-unit error on it fails with probability about 0.16.
- Same shape wherever the allowance is 0.3 or 0.4: `ATTNRES_SIZES`, `REDUCED_SIZES`, `CONVOLUTION_SIZES`,
  `TIED_SIZES`, `MODULE_SIZES` 0.4, `test_conformance_coverage.ALLOWANCE` 0.4.
- `test_the_gate_holds_its_error_rate_and_sees_half_a_unit` (`tests/test_conformance.py:1668`) calibrates power at
  per-seed sd 0.05 and 16 / 48 seeds (se 0.007-0.0125), one test at the full `ERROR_RATE`. That is not the operating
  point (se about allowance / k, level split over the run's tests), which CLAUDE.md requires.

**Reproducer (no torch).** In that test's `_fires`, use sd such that `k * sd / sqrt(seeds) = 0.22` at the level
`ERROR_RATE / 100`, allowance 0.25, shift 0.5: predicted power about 0.7, and about 0.1 with a 0.1 opposing bias.

**Fix.** Define powered as `allowance + margin + z_power * se <= SHIFT - allowance` (or as `coverage` does, by
`power(DEPARTURE)`), refuse a case whose allowance cannot meet it, and calibrate the test at that edge.
**Adjacent, already in todo.** L670: "`ConformanceCase`'s 1/2 allowance bound is the deleted mutants' shift, not a
derived gap". This item adds the margin term and the calibration point.

## 5. Consecutive torch seeds in `measure` (quality, SUSPECTED)

**What.** `validate.measure` draws `torch.manual_seed(seed)` for `seed in range(seed_offset, seed_offset + seeds)`
(`validate.py:1428, 1442`; the module path the same, L3522-3523; the assumption checks, L5405 ff.). Findings 2026-11-02
(`docs/findings_log.md:6672`): consecutive integer seeds "give first-step statistics correlated over thousands of
seeds", block-mean variance 2.3-2.7x the independent value, "can understate such statistics' SE by up to ~1.5x";
`tests/step_constants_cases.hashed_seeds` exists for it. `Check.margin` is a Student t on the seeds' SE, and
`tests/test_conformance_se.py` checks that SE and the gate's level on numpy-generated lognormal data only.
The finding saw no effect on "the per-entry mean square", so the slopes of RMS rows may be clean; the own, update and
damped rows are first-step statistics.

**Reproducer (box).** MLP width run at many seeds; per-seed slopes from `validate.seed_slopes`; compare the variance of
block means over consecutive-seed blocks of 100 with var / 100, per quantity, against the same with seeds mapped
through `SeedSequence`.
**Expected.** Ratio 1 for every quantity. **If not:** the gate's level and every "powered" verdict are off by that
factor.
**Fix.** Hash the seed in `measure` and `_module_measured` (one helper), and add the torch-seeded null to
`test_conformance_se.py`.

## 6. `conformance` does not check its axis (quality, SUSPECTED)

**What.** `conformance` / `measure` build `Shape(base, AxisRatios({axis: ratio}), base_depth)`; `AxisRatios.__missing__`
returns 1 (`torch_model.py:59-62`) and nothing in `validate.py` compares `axis` with `graph.scaling_axes` (grep: no
hit; `module_conformance` does check against the trace's axes, L4383-4386). For an axis no executed size reads, every
ratio builds the same model, measured slopes are about 0 with a small se, and `Mono.get(axis)` is 0 for every row.

**Reproducer (box).**

```python
checks = conformance(mlp(), ADAM, "widht", **MLP_KWARGS)
off(checks, MLP_SIZES)     # predicted []: every row "conforms"
```

Also try `"batch"` and `"steps"`: `measure`'s `batch` is a fixed int, so the rules' batch factors would be executed
without the batch changing.
**Expected.** `ValueError`: not a scaling axis the measurement moves.
**Fix.** In `measure`: require `axis in d.graph.scaling_axes` and that the executed sizes differ across the ratios.
`test_primitive_case` would then also prove each case's axis names are the graph's.

## 7. Bounds and engine-declared open rows are accepted unpinned (quality)

- A `Deviation` must be seen in some run (`stale`). A derived `Bound` has no such requirement: an UPPER row whose slope
  sits any distance below its exponent passes forever unless it carries a floor. `test_mlp_width` and
  `test_transformer_depth` pin which rows are bounds; `test_primitive_case` pins none, so a regression that marks more
  rows one-sided loosens 40+ runs silently.
- `test_primitive_case` L207-214: the allowed undetermined set is computed from the engine (`first_step_crossed`,
  `first_step_unverified`) and from the checks themselves (every undetermined damped row whose text contains
  "rests on the unattained `" or " under ["). There is no floor on how many rows are actually gated.
- Depth: `test_transformer_depth` asserts every stream update's change is an UPPER bound
  (`GROWN_MAP_ATTAINMENT`), so a block lr that is too small along depth passes; its damped rows with an upper-only
  gradient are excluded. The findings own the cause (depth coherence); the consequence is that no test closes the
  lower side of a block's depth exponent.

**Fix.** Golden the (row, side, floor) set and the undetermined set per case run (a diff, as `UNDECIDED` already is for
one case), and require each bound without a floor to be seen open or carry a derived floor.

## 8. Coverage holes by optimizer and axis (quality)

Read from the parametrisations (`git grep "optimizers=("`, `conformance(`):

| axis | what runs | not run |
|---|---|---|
| width, MLP | every executed transform (`test_mlp_width`) | - |
| width, transformer | Adam, Muon, Dual, NorMuon, AdaMuon; batch 1 x 4 positions, so rank <= 4 < d_model | SGD, SOAP, Shampoo, Lion; the default full-rank reading (batch x positions >= width) |
| width, primitive cases | "adam" and "muon" only (`ConformanceCase.optimizers`) | every gradient-linear step |
| depth | transformer: Adam only; cases: Adam or Muon, one each | SGD and every other transform |
| heads, experts, groups, compression | one case each, Adam / Muon | - |
| batch, duration | none (every check observes init or step 1; `coverage` says "trained regime unchecked") | `sde` factors, beta clocks |

The SGD-specific parts (step sized by the init-scale gradient, `first_updates`; no eps) are executed on a transformer
or along depth by no conformance run. The rank readings users get by default are executed only in their rank-one or
rank-4 regime.

## 9. `confirmed` drops rows whose test count changed (quality, SUSPECTED)

`validate.py:4531-4536` keeps a confirmation row only if `(quantity, name, n_tests([c]))` is in the pilot's family.
A row `_checks` leaves undetermined has no floor or ceiling (`undetermined()`, L2504-2507), so its `n_tests` is 1; the
same row determined with a floor or ceiling is 2. Where the verdict differs between the pilot and the confirmation for
a seed- or data-dependent reason (`MIXED_ROUNDOFF`, `Executed.off_branch`, `above_eps`), the confirmation row is
dropped into `unchecked` ("not in the pilot's frozen family") whether or not it fails. Alignment flips are not
affected (`aligned_rows` keeps the floor).
**Fix.** Key the family on `(quantity, name)` and count a row's tests from its derived bound, not its verdict.

## 10. Known misses outside the one list (quality)

`tests/known_misses.py` says it is "the one list" and feeds `release_blockers`. Outside it:
`WIDTH_MISSES` (`tests/test_conformance.py:923`, AdaMuon own rows on the transformer), `CASE_MISSES` / `QUERY_UPDATE`,
`UNDECIDED`, `SHALLOW` (`tests/test_conformance_cases.py:72-97`), and pool's refuted row (item 3). They are strict
(`expected_miss`), so they cannot rot, but the list-only-shrinks check and the release check do not see them.
**Fix.** Move them into `MISSES` as groups the tests read with `listed`.

---

## Checked and cleared

- Seeds paired across ratios (`seed_slopes`): deliberate; the SE comes from across-seed slopes, so sharing a seed
  across widths does not bias it.
- `update` and `eps` rows compare the engine with itself by design; `coverage.CONSISTENCY` says so for `eps`, and
  `update` is the rules-versus-derivation check. Neither is credited as a check of a propagation rule.
- An "above" identity crossover is never "crossed" (`Crossover.past_ratio` returns 0): the slope then sits below the
  exponent and a two-sided row fails, so this errs toward a false failure, not a false pass.
- Undetermined, underpowered and unmeasured rows: `gate` keeps them out of "failing" but `off`, `gate_rows` and
  `verification.failed` charge them; the only test-side leak found is item 3.
- An unpredicted zero, a NaN, a missing ratio, unequal seed counts: all raise or fail (`_checks` L2390-2500, planted in
  `tests/plants/validate.py`).

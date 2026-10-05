# Deterministic sampled-map follow-up

This follow-up was checked without Lean builds and without regenerating
`tests/golden/execution.txt`.

## 1. Resume shortly before the anytime switch

**Cause.** `test_resumed_run_is_the_uninterrupted_run` asserted that the sampled-Muon
noise run switched specifically at step 15.  The checkpoint/resume invariant is exact,
but the time at which a stochastic confinement statistic crosses its threshold is a
derived sampling result, not a cross-platform constant.  On the Python 3.14 / torch
2.13 / NumPy 2.5 reference machine the uninterrupted run correctly did not switch.

**Fix.** The general resume test retains all exact comparisons.  A dedicated
near-switch test first runs the restoring problem to completion, asserts that the
detector actually switches, reads `t0`, and checks exact save/load continuations from
three steps and one step before that observed switch.  Thus the test continues to
exercise the intended boundary without assuming a sampled statistic's value
(`tests/test_optimizer_state.py:155-165`).

**Tests.** The focused optimizer-state test passes, and the full non-Lean result is
recorded below.

## 2. Group-filter compatibility (`settings2`)

**Cause.** `settings2` was `{"momentum": 0.8}` on an Adam group.  The generic group
option only changes transforms which expose a separate momentum setting (for example
Muon).  Adam's filter is configured by `betas`; consequently both Adam groups produce
the same executed transform and compatible lr-free state.  Rejecting that checkpoint
would not protect any state or execution invariant.

**Fix.** The rejection matrix now contains only settings that actually change the
filter (`betas` and `direction`).  A separate test documents that differing irrelevant
generic momentum values produce equal Adam transforms and may load each other's state
(`tests/test_optimizer_state.py:238-258`).

**Tests.** The new compatibility test and existing rejection cases pass.

## 3. Anytime weight-decay rule

**Cause.** The test replaced `ScheduleExponents.weight_decay` with the float `-0.25`.
Schedule entries are `Mono` exponent mappings; `sde.anytime` therefore correctly asks
the entry for its `tokens` exponent.  The production path was not at fault.

**Fix.** The test now installs `Mono.of(tokens=-0.25)`.  This remains deliberately
different from the learning-rate exponent, so all decay-order and rule-selection
assertions retain their discriminating power (`tests/test_optimizer_state.py:334`).

**Tests.** Both gradients in anytime and non-anytime modes pass in the focused and full
suites.

## 4. Confinement accuracy floor across shapes

**Cause.** The failed assertion expected `floor / sd` to grow by a particular factor
between 16x16 and 48x48 matrices.  That was an incidental consequence of the former,
history-dependent Monte Carlo sample counts.  Deterministic pilot-derived allocation
chooses an independent count for each shape; both its standard error and measured
interpolation residual can therefore change with shape.  No threshold property
requires their ratio to be monotone.

**Fix.** The test now states the protected property directly at both shapes: the map
accuracy floor is nonzero, then places a controlled statistic strictly between the
threshold with and without that floor.  At both shapes the shipped decision correctly
does not switch; it would switch if production omitted the floor.  The count rule is
unchanged because it did not break the confinement guarantee
(`tests/test_confinement_early.py:260-285`).

**Tests.** The focused two-shape test passes.

## Full non-Lean suite

Command:

```text
python -m pytest -q -m "not lean and not reference" -n 3 --dist loadfile -p no:cacheprovider
```

Final summary and every `FAILED` line (verbatim):

```text
FAILED tests/test_behaviour_dump.py::test_behaviour_matches_golden[execution]
1 failed, 3467 passed, 2 warnings, 42 errors in 1375.23s (0:22:55)
```

The requested execution golden was not regenerated.  Its failure is a platform
floating-point dump mismatch (5,840 changed lines at float-roundoff scale on this
Linux/Python 3.12/torch installation), not a failure of the changes above.

The 42 setup errors were also unrelated environment/version failures:

* Eight `tests/test_claims_positivity.py` cases error while formatting a `Fraction`
  with the `+` format specifier, which this environment's Python 3.12 `Fraction`
  rejects: `test_every_returned_term_is_attributed`,
  `test_attains_covers_every_returned_term`, `test_attains_has_no_stale_entries`,
  `test_roles_separate_the_uses_of_one_claim_term`, and the four
  `test_attains_has_every_op_kind` variants (`forward`, `delta`, `backward`, and
  `param_activation`).
* All 34 selected `tests/test_xarch_smoke.py` cases error in their module fixture
  because `data/cifar-10-batches-py/data_batch_1` is absent.  These are the 11
  `test_every_arm_trains` arms for each of `lora`, `resnet`, and `vit` (`sp`, `mup`,
  `hyperp`, `anytime`, `dog`, `dog-cos`, `prodigy`, `prodigy-cos`, `eprodigy-cos`,
  `adamg-cos`, and `adamg`), plus
  `test_lora_keeps_the_base_frozen_and_puts_only_adapters_in_the_groups`.

F200-S19 | DONE | conformance never reads weight-decay or beta rules (n^±1 plants pass), and the gate's "powered" rule passes a half-unit shift 20-96% of the time

# F200-S19: `tensor_engine/validate.py` lines 1-3391, planted wrong models

Master bbf02df, verified core built, CPU. No engine, test or doc edits. Scripts and raw logs are beside this file.

Scope: the first half holds the gate (`Check`, `gate`, `expect`, `stale`), the GraphModel path (`measure`,
`conformance`, `_checks`) and `_ModuleRecorder`. `module_conformance`, `_update_checks` and `aligned_rows` are in the
second half: the user-module check was read only as far as the recorder and not run.

Method: `conformance(mlp(), opt, "width", ratios=(2, 8, 32), seeds=12, edit_rules=...)` with one rule field of one
parameter shifted by n^±1/2 or n^±1, judged by `validate.gate` at the test suite's allowance (0.15). The sweep was
stopped after `W_h1` and part of `W_in` (about 200 runs of 672); the remaining parameters were not run.

## What the checks catch (controls)

| plant | Adam step 1 | Adam step 2 | Adam + decay 0.1 | SGD |
|---|---|---|---|---|
| multiplier ±1/2, ±1 | fired 4/4 | fired | fired | fired |
| init_std ±1/2, ±1 | fired 4/4 | fired | fired | fired |
| lr ±1/2, ±1 | fired 4/4 | fired | fired | fired |
| eps ±1/2, ±1 | fired 4/4 (damped row) | fired | fired | n/a (no eps) |
| weight_decay ±1/2, ±1 | **silent 4/4** | **silent** | **silent** | unseen |
| 1-beta1, 1-beta2 | **silent** or refused | **silent** or refused | **silent** or refused | unseen |

Other controls that held: a weight wrongly zero-initialised fails as a `Finding`; block lrs L^-1 and L^-2 too slow in
the depth transformer fail 32 rows through the first-step `own` rows, though the stream's change rows are open below
(`one_sided.py`). Polarity: no inverted verdict found; a NaN standard error fails, an infinite one raises.

## Findings

**1. V. Weight-decay rules are never checked on GraphModel.** `validate.py:1507` passes `decayed=None` to
`_class_changes`, and no row has a decay exponent. `W_h1.weight_decay` off by n^±1 passes with no decay executed
(default `base_weight_decay=None`, line 1314), and with decay 0.1 at steps 1 and 2. It fired only at decay 10.0 and
step 4, through an unrelated `grad W_in` row.
```
conformance(mlp(), ADAM, "width", **KW, step=2, base_weight_decay=0.1,
            edit_rules=shifted("W_h1", "weight_decay", Fraction(1)))   # gate: ([], [])
```
Fix: run the decay probe (`DECAY_PROBE`, the `decay` class quantity) on the GraphModel path as the module path does,
and have `expected_quantities` require a `decay` row for every parameter whose rule has a weight decay.

**2. V. Beta-clock rules are never checked.** No quantity reads `one_minus_beta1/2`; shifts of n^-1/2 and n^-1 pass
at steps 1, 2 and 4 wherever `check_betas` does not refuse the rendered value (`targeted.py`). Fix: a row per stepped
class whose exponent the clock sets (the moment's memory over steps), measured at a step past the clock; until then
report the clocks in an `unchecked` list as the module path does, not as a clean pass.

**3. V. "Powered" does not mean able to see the rule's smallest alternative.** `gate` (line 493) calls a check
powered when k·se ≤ allowance, so it fails only beyond allowance + margin ≤ 2 × allowance. `ConformanceCase` (line 587)
requires only allowance < `SHIFT`. Synthetic Gaussian slopes with a true half-unit error (`gate_arithmetic.py`, 4000
runs each):

| allowance | sd, seeds | fails | unresolved | passes silently |
|---|---|---|---|---|
| 0.25 | 0.30, 8 | 54% | 28% | 18% |
| 0.25 | 0.60, 32 | 62% | 5% | 33% |
| 0.49 | 0.20, 12 | 4% | 0% | 96% |

Shipped cases use 0.2-0.3. The power rule that would close this exists (`Check.seeds_for(DEPARTURE, POWER)`) but is
used only by `confirmed` (line 4515) and `coverage`. Fix: `gate` lists a check unresolved when
`power(SHIFT - allowance, level) < POWER`, and `ConformanceCase` drops the weaker allowance-only guard.

**4. W. Pooled rows are gated at a level their null does not hold.** `POOLED_TAILS` (line 2158) states 1.6-1.7x the
nominal level in the tails, and `gate` (line 482) gates them anyway. The depth run has 131 rows, so the per-test level
is 3.8e-4, inside that tail; most of its rows are pooled. This inflates false alarms, not passes. Fix: calibrate the
jackknife's null at the Bonferroni level actually used, or widen pooled margins by the stated factor.

**5. W. `Check.incomplete` passes the gate silently.** Line 496 lists `unmeasured` as unresolved but not
`incomplete` ("what the check cannot cover"); `gate([Check(..., incomplete="...")], 0.25)` returns `([], [])`. Fix:
treat it as `unmeasured` is treated.

**6. W. Structural-zero rows are dropped, not reported.** Lines 2477-2478 and 2503-2504 `continue` with no row, so a
direct `conformance` caller cannot tell a skipped row from one never measured; only `ConformanceCase.measure`'s
expected-set comparison guards it. Fix: return them as passing `Finding`s naming the predicted zero.

**7. W. One-sided rows rely on other rows for their open side.** A derived bound's open side admits any error
(`Check.band`, line 329; a full unit passes in `gate_arithmetic.py`). At step 1 the `own` and `update` rows covered it
in the depth plant. At step ≥ 2 those rows are not recorded (`first_step_rows`, line 564); the MLP lr plants still
fired there, but a too-slow block lr at step 2 in a depth run was not tested.

## Not found

Unobservable counted as a pass: `Unobservable` is only declared in this half, and its handling is at line 4456.
Undetermined rows never pass `off` or `misses`, though `fired` ignores them by design. No empty-recorder skip was found
in `_ModuleRecorder`: missing stream values and unreturned tensors raise.

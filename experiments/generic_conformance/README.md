# Generic conformance: design research and prototype

Question: can one harness driven by the calculus replace the per-case conformance code, choosing each run's design
(ratios, seeds) from the derivation and closed-form nulls, so that cases become data and most Monte Carlo disappears?

Short answer: the harness is already one (`validate.conformance` measures any graph; a `ConformanceCase` is data). What
is hand-set per case is its ratios and seeds, and those can be chosen (below: same verdicts on 853 rows, a third fewer
seeds). But Monte Carlo is not where the time goes: at least 45 % of the block is the same deterministic derived
offsets recomputed in separate workers. That is the first step.

Shipped code is unchanged. Results are written to `results/generic_conformance/` (gitignored). All seconds below are
one torch thread on a 4-core cloud box with up to four jobs running: ratios between designs hold, absolute values do
not compare with `tests/file_times.json`.

## Where the 22.6 ks goes (`tests/file_times.json`: `test_conformance.py` 14.0 ks, `test_conformance_cases.py` 8.6 ks)

| unit | s | what it runs |
|---|---|---|
| `test_state_direction_bends_are_the_same_under_each_case_optimizer` | 4305 | `state_direction_bends` per case and optimizer: no measurement |
| `test_conformance_cases.py` file unit = `test_primitive_case_misses_are_listed` (the file's one test without a kind) | 3015 | `case.deviations()` of every case: no measurement |
| `test_final_gain_bend_is_the_same_under_each_case_optimizer` | 2780 | `final_gain_mean` per case and optimizer: no measurement |
| `[feature_softmax]` | 2671 | 4 runs x 58 seeds, and its `deviations()` |
| `[depth_stack]`, `[hyper_residual]`, `[depth_push]`, `[depth_read]`, `[route]` | 2578 | 24-73 seeds on stacks and routers |
| `test_final_gain_gradient_mean_bends_its_width_slope` x 2 | 1318 | 8 seeds, and `final_gain_bend` |
| the other 18 case units | 364 | |
| the other ~290 tests of `test_conformance.py` | 5570 | |

The first three rows, 10.1 ks, call only `deviations()` and the bend functions: `derive_for`, then
`GraphModel.predicted_rms` through the primitives' quadrature. `functools.cache` holds a case's deviations per process
and each unit is its own worker, so one case's offsets are computed in its own unit, in the file unit and twice per
bend test. Sampled here: `feature_softmax` width / Adam at 2 seeds spent every stack sample after its first two
minutes inside `deviations()` (`final_gain_mean` -> `predicted_rms` -> `FeatureSoftmax.predict`): 16 minutes, unfinished
when stopped.

In the measured runs the seeds do dominate where each is expensive: `hyper_residual` depth / Adam costs 76 s at 2 seeds
and 195 s at 6 (30 s a seed, 17 s fixed) beside 48-75 s of checks; at its 73 seeds measurement is over 95 %.

## Prototype

`harness.py` runs one case run at a stated design through the shipped path (`validate.measure`, `_checks`,
`aligned_rows`, `expect`), timed by phase. `design.py` chooses the design:

- **Ratios.** Candidate ladders from the case's smallest ratio up; keep those with the fewest rows across a crossover
  of the derivation (`first_step_crossings`, `damped_crossings`: read off the derivation, nothing run).
- **Seeds.** A seed's slope is w . log q / 2 with least-squares weights w, and the ratios' draws are independent, so
  its variance is sum_i w_i^2 sigma_i^2 / 4, sigma_i^2 the seeds' variance of log q at ratio i. A 4-seed pilot on the
  union of the ladders gives every sigma_i^2, which prices every sub-ladder without running it; the seeds are the
  power rule's at that variance times `POWER_MARGIN`. A run left underpowered is topped up by the shipped
  `Check.seeds_needed` (at most twice).
- The gate, its level and its Student-t null are the shipped ones.

`compare.py` runs each case run at its own design and at the chosen one, with two planted faults: every row tilted by
`SHIFT` on each closed side (the tilt is one constant per seed, so the row's standard error is the measured one: no
run), and the case's primitive's forward rule raised by axis^1/2, derived and measured afresh in a new process.
`report.py` prints the table. `counts.py` reruns a case at other batch sizes.

    python -m experiments.generic_conformance.compare [KIND...]
    python -m experiments.generic_conformance.report

## Measurements: 10 cases, 18 runs

zero, mix, shortconv, scan, dropout, score_bias, stream_map, keymask, sink_softmax, pool; every axis and optimizer.

| | own design | chosen design |
|---|---|---|
| verdicts (853 rows: pass / fail / underpowered / undetermined) | | 0 differ |
| seeds, summed over runs | 311 | 204 (187 before 3 runs' top-up) |
| measurement s | 226.3 | 154.4 |
| derive + measure + checks s | 332.6 | 251.7 |
| the same with the pilot's two extra ratios | | 285.5 |
| as prototyped (pilot, then each round rerun from seed 0) | | 508.7 |
| rule plant detected | 18 / 18 | 18 / 18 |
| tilted closed sides the gate misses (of 1586) | 43 | 35 |

- Every run chose `(1, 4, 16)`. The closed form says why: the variance is ~ 1 / S_xx, a quarter of `(1, 2, 4)`'s.
  keymask goes from 64 seeds to 27 (measurement 99.7 s -> 47.2 s), sink_softmax from 44 to 19 (10.8 -> 6.7 s).
- It is a loss where seeds were already few: the largest size costs more than the seeds saved (dropout / Muon 4.8 s
  -> 10.2 s, mix / Muon 9.5 -> 13.3 s). The pilot's price assumed equal seconds per ratio, which Muon at 16x breaks.
- Along depth nothing is gained: stream_map 43.8 s -> 44.2 s (13 seeds at 16 blocks against 9 at 32).
- The pilot predicts the seeds: 15 of 18 runs needed no top-up; keymask 20 -> 27.
- No closed-form bound replaces the pilot. One Gaussian degree of freedom per ratio (sigma^2 = pi^2 / 2 = 4.93) asks
  51-94 seeds on the chosen ladders; the gated rows' largest sigma^2 was 0.32 (median over runs) and 1.23 (max).
- The seeds are set by one or two rows: a small parameter's gradient mean square and its damped row, which is a
  function of the same gradient (13 of 18 runs; keymask: `W_zi` needs 20 seeds, its forward, own and update rows 3-7).
- More data per seed does not help there: `hyper_residual` width / Adam at 8 seeds asks 24 seeds at batch 2 and 31 at
  batch 8 (one run each) (driving rows `S_res`, `S_pre`: 4 x 4 stream matrices, whose entry count the batch does not change).
- The rule plant was refused before any measurement in 5 of the 18 runs (`Infeasible`): the derivation rejects it.

Not measured: the six heavy units. Their designs were not rerun (30 s a seed here).

## Design

**What a case becomes.** `ConformanceCase` keeps its graph, axes, optimizers, counts (base, batch, seq: the derivation
reads them), allowance and deviations; `ratios` and `seeds` go, with the tests' seed constants
(`test_conformance.py`: 39 `seeds=` arguments, 18 `*_SEEDS` / `*_SIZES` constants; `ROUTED_FAST_SEEDS` and its test).
The chooser belongs in `validate`, not in the tests: `module_conformance` on a user's module has the same problem and
no one to hand-set its seeds. It needs `measure` to append seeds to a run (it has `seed_offset`; `Executed` must merge),
so that the pilot is the run's first seeds. Without that the chooser costs more than it saves (509 s against 333 s).

**Derived offsets once.** A case's offsets are a function of its graph and counts. Computed once per suite run and
shared across workers (a digest-keyed file under the run's basetemp, as `quad_table` is keyed on its sources' digest),
the file unit's 3015 s and the first computation of each bend test go. The two bend tests assert that an offset does
not depend on the optimizer by recomputing it under each; if the bend reads the optimizer only through the rendered
init (to be checked: `final_gain_bend` and `state_direction_bends` pass it to `derive_for` and `parameterize` only),
comparing the rendered inits replaces both recomputations.

**Closed-form nulls.** The gate's null is already closed form (Student t over seed slopes); the simulations left are
of that null at operating points: `test_the_damped_rows_hold_their_error_rate_under_the_null` (941 s) and
`test_conformance_se.py` (34 s). The pilot does not make them redundant. Not examined further here.

**Retirement.** Today a case retires whole (`retired(kind)`: every declared claim Lean-credited, the op primchecked).
With seeds chosen per run, retirement plugs in per row: a row whose exponent's certificate is certified, whose rule
instances are credited and whose upstream ops are primchecked leaves the gated set, and the seeds are the power rule's
over the rows left. Since one or two rows set the seeds, retiring those rows removes most of a run's measurement before
the case retires; an empty gated set is today's retirement.

## Savings

| change | s of the 22.6 ks | status |
|---|---|---|
| offsets once per suite run; bend tests compare rendered inits | up to 10.1 ks (3015 + 4305 + 2780) | read from the code and one sampled run; the bend tests' reduction rests on the unchecked premise above |
| widest crossover-free ladder, pilot-priced seeds | measurement -32 %, run -24 % on the 18 runs (their units: 207 s of the block) | measured; width only; needs seed-appending `measure` |
| the same on the heavy units (5.2 ks) | unknown; none expected along depth | not measured |
| per-row retirement | unknown | design only |
| lines | ~60 design literals and one test | the per-case code is already data |

## First step

Share each case's derived offsets across workers and replace the two bend tests' recomputation: no statistical change,
and the largest saving. Before it, time `deviations()` per case in isolation to split the 10.1 ks between the
first computation and the repeats.

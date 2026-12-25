# Golden and suite toil: measurements and prototypes (2026-12-25)

Research on master bbf02df, on a 4-vCPU / 15 GiB cloud VM (torch 2.14.1, Lean core built). No reference-box run was
possible here: everything about the 16-vCPU run is read from the tables or from a 70-file sample, and says so.
Prototypes are in `tools/`; none is wired into the suite or `tools/land.py`, and none is in `tools/release_files.txt`
(`test_every_file_of_head_is_listed_or_excluded` is red on this branch for that reason).

## What was measured

| | Now | With the prototype |
|---|---|---|
| `execution_rules.json` | 47.39 MB (97 % is premise statements: 109 distinct, repeated 63,692 times) | 1.66 MB, same loaded rules (`frozen_rules_pack.py`) |
| Derivation shards | 22.35 MB; 61 % is `^` crossover footers (56,920 lines, 1,349 distinct) | 8.20 MB structured, lossless on all 38 shards and on 869 historical versions (`golden_store.py`) |
| A golden commit's review | 50 commits since 12-01: 74,114 diff lines | 2,077 report lines; 36 of 50 are premise-set changes, 4 move a coefficient, 1 is a pure rename (`golden_verdict.py history`) |
| Two branches changing one shard | git conflicts on 317 of 426 real pairs (74 %) | 0 conflicts; all 426 merge to the real result (131 up to the order of a list the dump did not sort) |
| Execution golden | stale on master (88 lines short: `sgd_nesterov` runs); regenerated on Windows only | compared in a band `1e-6 + 1e-3 abs(x)`: Linux agrees on all but the Shampoo / SOAP rows, which a one-ulp change of the gradient also moves (`execution_compare.py`) |
| Suite projection | the 12-17 reference run took 14,027 s; its own rows replay to 8,005 s. It averaged 8.0 busy workers of 14 | a run trace that splits worker time and checks the replay against the wall (`suite_trace.py`) |
| Test selection | file-level reads: dropped | function footprints: 80 % of the work still runs for one commit, 100 % for a train of 5 (`unit_footprint.py`) |

## 1. Derivation goldens

**What the churn is.** `python tools/golden_verdict.py history`: of the 50 master commits since 12-01 that moved the
derivation golden, 36 only add or remove a premise on cases (typically one name on all 205 cases: 410 diff lines,
one report line), 4 move a coefficient, 4 add or remove cases, tables or refusals, 5 move report lines only (credit
counts, conventions, markers) and 1 is a pure rename. So "regenerate 30+ shards" is almost always "one premise more
on every case", not a rename, and a rename-only auto-accept would have fired once.

**Why branches conflict.** A case's premises are one `stated=[...]` line, so any two branches that each add a premise
change the same line of every case. Replaying consecutive golden commits as two branches off their common base
(426 shard pairs): git's merge conflicts on 317 (1,359 hunks) and is right on the other 109.

**Prototypes.**
- `tools/golden_store.py`: a shard as cases, name lists, table cells and footers (`parse` / `render`, byte-exact);
  `merge3`, a three-way merge by case, line key, name and cell, usable as a git merge driver
  (`merge-driver %O %A %B`); `encode`, a stored form holding each table as its difference from an earlier table of
  its case (22.35 -> 8.20 MB; gzipped 0.82 -> 0.38 MB).
- `tools/golden_verdict.py`: `classify` (coefficient / structure / premises / report / rename, each distinct move
  once with its count; a rename is accepted only if rewriting the base with it reproduces the head), `rename OLD NEW`
  (rewrites the shards without deriving: 36 shards in under a second), `covers` (every move of the combined tree's
  golden appears, with the same result, in a branch's own diff).

**Recommended flow.** The golden test already derives every shard on the train's combined tree. So:
1. Register `merge3` as the shards' merge driver in the train's worktree: premise-only branches stop conflicting.
   The merged text is only a proposal; the golden test checks it against the combined tree's dump.
2. Let the golden test write its dump where it differs (an output directory given by the train). A train whose only
   red nodes are golden shards runs `covers`: if every move is one a branch declared, the train commits the dump
   and needs no second run (the files are that run's own output). An undeclared move blocks and is printed.
3. The train prints `classify` for the reviewer: coefficient and structure moves in full, premises one line each.
4. Sort every name list the dump writes (`conventions` is not sorted today), so merges do not depend on order.
A branch then regenerates only where it wants to declare a coefficient move; today a full regeneration is 4.4 ks of
derivation (the shards' rows; Kimi HyperP alone 1,193 s).

**Not recommended: interning premises by index or hash in the shards.** A premise's name is its identity in the
engine (`Stated.name`), so no key survives a rename; index tables shift on every insertion and make diffs and merges
worse. The structured form above needs no such table.

## 2. Execution golden

**What is platform-sensitive.** `execution_rules.json` is not (exact rationals, premise text); `execution.txt` is.
Linux (this VM) against the Windows golden at the golden's own commit (efe0978, 9,185 lines, 27,543 floats),
`python tools/execution_compare.py`:

| Part | Floats | Bit-equal | Largest relative deviation |
|---|---|---|---|
| Traced graphs, graph lines, param groups, filters | 6,203 | 100 % | 0 |
| Optimizer steps, 22 transforms without an eigendecomposition | 7,595 | 71.5 % | 4.6e-5 |
| Model runs outside the Shampoo / SOAP family | 10,432 | 34.5 % | 1.1e-5; on signed sums and entries near zero up to 1.4, all inside the band's absolute part |
| Shampoo, Shampoo-asym, SOAP steps and the 30 model cases under them | 3,313 | 7.7 % | 2.0 |

The text is identical. Outside the Shampoo / SOAP family every float is within the band `1e-6 + 1e-3 |x|` (largest
0.46 of it, 99.9 % under 0.013); all 562 lines outside it are that family's. Those runs are not noisy, they are
ill-conditioned: `--conditioning` reruns the optimizer section with each gradient moved by one float32 rounding, on
one machine, and finds exactly those three transforms (1,660 to 1,920 bands; the other 22 within 0.037). In float64
Shampoo and Shampoo-asym become conditioned (eps regularises the rank-deficient statistics); SOAP does not (its
basis inside a degenerate eigenspace is arbitrary). So today's golden pins LAPACK's round-off for those rows.

**The band's power** (`--plants`, optimizer section): lr x 1.001 leaves the band in all 25 transforms (least 4.95
bands), beta1 - 0.01 in 24 of 24, beta2 + 0.005 in 20 of 21; eps 1e-8 -> 1e-6 in 4 of 20. The last is the cost of
any band: a fault that moves results by less than the platforms disagree is unseen. The group lines (lr, eps,
betas as text) stay exact, so a wrong setting is still caught; a wrong use of eps needs a case where eps matters.

**Also found.** The golden is stale on master: the dump has 88 more lines (22 `sgd_nesterov` runs), so
`test_execution_behaviour_matches_golden` is red there, and Adam-mini (columns) and AdEMAMix moved by up to 1.7 and
0.22 relative since the last Windows regeneration, unseen. The dump takes 964 s on master against 115 s at efe0978
(same VM); its time row is 18.6 s.

**Recommended.**
1. Compare with the band (text exact, lines aligned on their text); regenerate anywhere with `--keep`, which takes
   every agreeing line from the golden: at efe0978 a Linux regeneration rewrites 562 lines, not 3,246.
2. Gate the dump on `--conditioning`: a row a rounding moves out of the band is not pinned. Shampoo and its
   asymmetric form: run those rows in float64. SOAP: a full-rank first basis (statistics over at least the fan
   before the first rotation), or pin only what does not read the basis. This is the engine owner's call
   (`docs/todo.md`'s open questions already hold Shampoo's missing round-off control on a rank-deficient gradient).
3. Pack the frozen rules (`frozen_rules_pack.py`): 47.39 -> 1.66 MB, 52 KB gzipped, one premise per line.
The band is calibrated on one platform pair and one torch build; a third platform should rerun the comparison.

## 3. The projection

**The gap is not in the rows.** The table's last full refresh (40cc659, 2026-12-17, reference box, `-n 14`) records
its own wall: 3:53:47 = 14,027 s. That run's rows sum to 111,801 s and replay (`projected_run`) to 8,005 s. So the
run used 196,378 worker seconds for 111,801 s of tests: 8.0 busy workers of 14, where the replay keeps 13.97 busy.
The projection is optimistic by 1.75 against the very run it was recorded from. Today's table replays to 7,973 s
(2.21 h, not 1.7), ten units are above 1,200 s, so both budget gates of `tests/test_file_times.py` are red on master.

**What it is not** (replays of the 12-17 table, and a traced 70-file sample here, `-n 4`):
- Order from stale rows: ordering on the 12-12 table while units take their 12-17 seconds gives 8,522 s (+6 %);
  ordering with no times at all, 9,203 s.
- The memory budget as the tables describe it: the replay without a budget gives 7,971 s.
- Collection: 111 s in one process for 26,999 tests; 3.2 % of worker time in the sample.
- Phases the rows miss: rows count setup, call and teardown (sample: 43 + 6,037 + 117 s).

**What the replay cannot see**, each a candidate for the six missing workers:
- A worker shut down for its leftover memory is never replaced, and the replay sits on a cliff: every fresh worker
  0.5 GiB heavier than the table says gives 9,581 s, 1.5 GiB heavier 12,541 s; increases x 2 give 10,211 s. The
  retained rows sum to 13.5 GiB, about the point where workers start to go.
- Waiting inside units. In the 12-17 table two unrelated units took 4,302.9 and 4,304.8 s (23 s and 90 s on
  12-12): equal times are a shared wait, not work. A wait is in the row of whoever waited, so the replay schedules
  it as if it were work that parallelises.
- Rows are not additive. In the sample, 2,623 of 6,197 test seconds are inside shared builds (derivation cache
  1,396 s, disk cache 1,227 s), charged to whichever unit asked first: `test_premise_lint.py` (row 22 s) took
  1,243 s and one `test_codegen.py` test 610 s (file row 108 s), because the units that pay in a full run were not
  in the sample. The sample ran 2.17 x its replay; with its own measured seconds, still 1.37 x.
- Failed units keep their old rows, so a unit that fails slowly is projected at its last passing time.
- Rows are refreshed by hand between full runs: 91 master commits since 12-17, 9 of them patching a few rows. The
  execution dump's row is 18.6 s; on master it takes 964 s here (115 s at efe0978, same VM).

**Which of these it is needs one traced reference run**, which this VM cannot give. `tools/suite_trace.py`
(`-p tools.suite_trace`, `SUITE_TRACE=FILE`) records it: per worker, time in collection, in tests, between a unit's
tests, waiting for the scheduler and after shutdown; each shared lock's waits and long holds; measured seconds
against rows; the replay with the table's rows and with the run's own.

**Fix.**
1. Trace every train's run (the overhead is one JSON line per report) and gate on wall / replay: the projection is
   honest when that ratio is near 1, whatever the table says. The hour gate should read the last recorded wall.
2. Then remove what the trace names. If it is workers gone: replace a shut-down worker (xdist can start one), or
   run each high-retention unit in its own process. If it is waits: give each shared build its own unit, ordered
   like `FIRST` and `READERS`, so its cost has one row and readers start after it.
3. Record rows from every train's run, failed units included (flagged), instead of occasional full refreshes.
4. Even at 14 busy workers the rows give 2.2 h: the hour needs the ten units above 1,200 s cut (the five
   conformance units alone are 17,073 s), which is test design, not scheduling.

## 4. Selection and caching under trains

**Why the recorded-reads selection was dropped** (`tools/affected.py`, removed in 650f4b8). It selected test files by
the files they read. Every test imports `tensor_engine`, so any engine change selects everything; a train is a batch,
so its diff is the union of its branches'; and the table it needed (one full `--record-reads` run) was never
recorded. Of the 163 first-parent master commits since 12-16, 111 touch engine Python (about 11 files each), 12 only
Lean, 12 test helpers, 28 only tests, docs or tools.

**A finer scheme, measured: function footprints** (`tools/unit_footprint.py`). Each unit records the functions it
starts (`sys.monitoring`, one event per function per unit); a diff reaches a unit that started a function whose
definition changed. On the 70-file sample (3,687 row seconds): a unit starts a median 3,064 repository functions,
about 3,020 of them the engine's, out of 10,060 seen. Replayed on the same 163 commits:

| Train size | Trains | Mean share of the sample's seconds still run | Trains running everything |
|---|---|---|---|
| 1 | 163 | 80 % | 97 |
| 5 | 32 | 100 % | 29 |
| 10 | 16 | 100 % | 15 |

So it saves a fifth for single commits and nothing for a train. The cause is the engine's shape, not the recording:
every derivation runs the same solver, calculus and primitive core, so one changed function there is in every
unit's footprint. It is also not sound as recorded: a value memoised by an earlier unit of the worker is read
without its function starting, a child process is not traced (11 of 70 units start one), and recording needs the
shared derivation cache off. A sound version costs a process per unit and still selects everything. **No selection
scheme keyed on what changed pays under trains here; do not rebuild one.**

**What is sound under trains** is caching by exact content, where a hit means the same inputs, not "probably
unaffected":
- The train's golden run already is the regeneration (section 1): the largest cache win is not running it twice.
- The 66 Lean-backed test files hold 33,488 of the tables' 111,548 row seconds (30 %). Their inputs are the built
  Lean binaries and the fixtures given to them, both content-hashed already by Lake and `tools/lean_cache.py`. A
  verdict keyed on (binary hash, fixture bytes) in the shared cache is exact. Not prototyped: each such test must
  name its fixture, and the key must be per binary, not per tree: 67 of 163 commits touch `formal/`, so only 7 of 33
  trains of 5 (2 of 17 of 10) carry no Lean change at all.
- A derivation cache across runs keyed on the engine tree's hash hits only when no engine file changed: 32 % of
  commits, about no trains. Not worth building.

## Recommendations, by hours saved per train

A train is one full run: 3.9 h when the table was recorded, 4.4 h as reported now.

| # | Change | Saved per train | Basis |
|---|---|---|---|
| 1 | Trace the reference run and recover the missing workers (section 3, fixes 1-2) | up to 1.7 h (3.9 h -> the replay's 2.2 h) | measured gap; the cause is not yet located, so this is a ceiling |
| 2 | Cut the ten units above 1,200 s, starting with the two 4,30x s waits | 0.17 h for the two waits (8.6 ks of rows over 14 workers); the hour needs 61 ks of the 111.5 ks cut | the tables |
| 3 | The train accepts its own golden dump under `covers`, with `merge3` as merge driver | a full run (3.9 h) for each train that went red on a combined golden; 0.3 h of box time per branch regeneration (4.4 ks of derivation, longest shard 1,193 s) and the conflict round trips (74 % of pairs) | measured on history; how often a train went red for its golden is not in git |
| 4 | Banded execution golden, `--keep`, conditioning gate, packed rules | no suite time; removes the Windows step, 45.7 MB of the repo's largest file, and a test that is red on master today | measured |
| 5 | `golden_verdict classify` in the train's report | reviewer time: 74,114 -> 2,077 lines over 50 commits | measured |
| 6 | Exact-content verdict cache for Lean-backed tests | unknown, under 30 % of row seconds | not prototyped |
| - | Selection by what changed | 0 | measured: a train of 5 reaches everything |

Not done here: a reference-box trace; wiring any prototype into `tools/land.py` or the golden test; a third
platform for the band; tests for the prototypes (round trips and plants were run by hand, as reported above).

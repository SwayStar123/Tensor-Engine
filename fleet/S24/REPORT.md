F200-S24 | DONE | `finite_width.counted` certifies P_eff = uses where graph structure refutes its premise; a wrong lr branch is executed

Static read of `finite_width`, `crossover`, `effective_positions`, `min_width` at master bbf02df, with repros run
against the built core. No `depth_law` module exists on master (only `experiments/normalized_stream_depth.py` names
it): not audited. Three findings; the stop-at-10 limit was not reached.

Setup: `pip install -e '.[torch,dev]'`, `apt install libgmp-dev libuv1-dev cmake`, elan, `python tools/build_core.py`.
Without the core `counted(d)` is empty (no crossovers), so the repros need it.

## Findings

### 1. P: a counted P_eff after a mean-carrying activation is certified at T and decides the lr branch

- Where: `tensor_engine/finite_width.py:419-430` (`counted` falls back to `routed(count, share)`),
  `tensor_engine/effective_positions.py:224-235` (`routed`: `certified=True`, `error=0.0`, `scope=None`, so
  `EffectivePositions.misses`, line 118, checks nothing).
- Repro: `python fleet/S24/repro_counted.py` (the suite's own `_Narrow`: `down` reads `relu(up(norm(embed)))`,
  T = 2 x 32 = 64).
  - got: `down.weight: counted P_eff = 64 certified=True error=0.0`, meeting fan-in 99.5, and
    `branch(...)` executes `granularity^(1/2) n^(-1/2)` ("the builds compared sit before").
  - expected: the engine's own `gaussian` on the ReLU Gram (1/2 diagonal, 1/(2 pi) off it) gives P_eff = 11.40,
    meeting fan-in 16.9; `python fleet/S24/repro_mc.py` measures the sign response directly at P_eff = 9.26. The
    base fan-in is 32, so both builds sit after the meeting and the coherent branch `granularity n^-1` binds.
- Why it is not covered by the statement: `UNCORRELATED_INPUTS` is stated and says a shared mean breaks it, but the
  graph shows the premise false (a non-odd activation upstream), and the value is passed as certified and decides.
- General fix: give `routed` a scope checked by `misses`, as `IdScope` is: every op upstream of the read odd in its
  one input (`Primitive.odd_slots`), so the uses' inputs stay centred. Where that fails return a bracket
  `[1/T, 1]` with `certified=False`.
- Refusal that makes it sound: `_laws` marks the read "crossover undetermined: its input carries a mean across uses
  (not an odd map of a centred source)", as it does for a missed `IdScope`.

### 2. P: the same count is certified through token collisions

- Where: as finding 1; `_lookup` (`effective_positions.py:156`) already recognises the structure, but only a
  `collisions` law consults it.
- Repro: same script. got `up.weight: counted P_eff = 64 certified`; expected, by the engine's own
  `collisions(2, 32, vocab=256)`: 51.64 (certified bracket on 1/P_eff [0.01924, 0.01947]). `head.weight` (reads the
  stream of the same ids) is also counted at 64.
- Effect here is a meeting misplaced by 24% (fan-in 99.5 against 80.1); it grows with T / vocab, and with a
  unigram law.
- General fix: in `counted`, a read whose input `_lookup` resolves to a one-hot lookup gets `ceiling(...)`'s
  cotangent-free bracket (uncertified, deciding no side inside it) at the lookup's id count and the traced T.
- Refusal: where the ids' law is not given, undetermined with "its uses repeat token ids: declare `collisions`".

### 3. C: the hard-count crossover is labelled an upper bound, but P_eff <= T is not a property of the sign law

- Where: `tensor_engine/defn/bases.py:122` (`BaseCount("positions", ..., bound=True)`),
  `tensor_engine/crossover.py:709-710` (`conservative` from that bound), printed "(an upper bound)" at
  `crossover.py:232-233`.
- Repro: `python fleet/S24/repro_bound.py`. Two uses with inputs correlated 0.99 and cotangents d_1 = -d_2:
  got `gaussian: P_eff = 200 at T = 2`, meeting fan-in 313.2; the hard crossover's stated upper bound at
  P_eff = T is 2.14. `from_kernels` agrees (200, certified). In the `_Narrow` run the width crossover prints
  "crosses its leading 1 at 3.142x the base width (set by ... = 64 (an upper bound); constant 0.6366)" with no
  "not an upper bound" flag.
- It arises whenever inputs share a direction across uses (a mean) and the cotangents cancel along it (a batch
  statistic downstream).
- General fix: `bound=True` only under a stated premise (cotangents white across uses, or the input Gram's
  smallest eigenvalue at least tr S / T); otherwise `conservative=False`.
- Refusal: where the read's input is not centred by structure (finding 1's scope), print "not an upper bound".

## Checked and clean

- `SignAction`: C, V, meeting h = pi P_eff / 2 - 1, `deficit`, `delivered`, the three `onsets` (re-derived for a
  general odd F, damping included).
- `Crossover.min_ratio` / `max_ratio` against the two-term law, for a fan-in rate other than 1 and for an axis the
  fan-in shrinks along (granularity: the incoherent term leads, holds above, `_crossing` consistent).
- `_decided` / `_meeting` / `past`: two-sided read (straddle refused, both ends of a bracket used), `held` builds
  refused off their build, an infinite meeting refused rather than decided.
- `routed`'s closed form E[1 / (1 + Binomial(T - 1, q))]; `gaussian`'s Laplace integral; `from_kernels`' 1/n
  inversion and its refusal at the floor; `mixture` and `ceiling` brackets (uncertified, decide nothing).
- `collisions`: scope (`IdScope`, `_lookup`, Gaussian law) refuses a mismatched T, id count, growing vocab,
  non-odd or mixing op.
- `_pair`: the constant's low/high ends give the latest crossover; rounding is upward.
- `min_width`: `_moment`'s Lipschitz radius (p = 2 and 4), the Chebyshev window with an interval limit (both
  sides verified), `_least`'s certified return. `_kernels`, the residual window and `_used_once` were not read.

## Not done

- `coverage_max_ratio` was read but not re-derived. Repros 1 and 2 share one script.

# d6 makeup test on a pre-norm Adam GPT: pre-registration

Frozen before any confirmation run (commit of this file). Harness: `experiments/d6_makeup.py` (the shipped user-module
path: `GPT` traced with blocks stacked along depth, `Traced.init_` / `param_groups` with the engine's Adam rules at
the coherent end, base depth L0 = 4; torch Adam). CPU only.

## Question

Does the tuned optimum's makeup ratio m* = s*/d* = c*H*^½ agree across L ∈ {4, 8, 16, 32} (G1, P150), so that d6's
factor H^-½ is exact on this model? Secondary: P142 §4's three signs; the through-training validation hypergradient at
d6's predicted factor (P151); the coherence model (P151); the denominator floor (H) (P153); ρ_1 against ρ_T.

## Fixed protocol

- GPT width 64, head dim 16, vocab 256, context 64, batch 16, 1000 steps, 5 % linear warmup then cosine to 0,
  Adam (0.9, 0.99), base eps 1e-8, base lr 2^-7 at L0 = 4 (chosen on pilots at seeds 800–822, never reused).
- Data: bytes of the Python standard library; train on files with path crc32 % 20 ≥ 2, validate on the rest (16 fixed
  batches); probes on a fixed held-out batch of 32.
- Knob: k = log2 of the branch factor over the engine's coherent-end transfer: every branch-output parameter (c_proj,
  c_out, weight and bias) has init, lr and eps × 2^k (the P134c gauge; the engine certifies the reduction's optimizer
  half and derives the gauge for this graph: `depth_factors` states no d6 structure premise).
- Seeds: confirmation seeds 0–23, one init and batch stream per seed shared across (L, k) (paired).
- A diverged run counts at val = ln 256; its makeup statistics are missing.

## Measured (per run)

s = ‖ΣW‖/‖E‖, ρ_T (Gram ratio of the blocks' whole writes), dt = √(D/L)/‖E‖ in the centred metric ln_f reads (raw
kept), the same after step one (ρ_1), the lag-resolved Gram, val loss, and (H): the held-out tokens' ln_f input RMS
(centred), its minimum and 0.1 / 1 / 10 % quantiles over its median, and the median. m = s·c/dt with c = 2^k (L/L0)^e_coh,
e_coh the engine's coherent-end branch exponent (−1, read from the derivation).

## Estimators

- Per depth, k* = vertex of the quadratic through the seed-mean val curve's three grid points around its minimum
  (clamped to them); log2 m*, log2 s*, ρ_T* linear in k there. Uncertainty: 2000 whole-seed bootstrap draws.
- Slopes on log2 L of log2 m*, log2 s*, k* over the four depths.

## Frozen predictions and decision rules

1. **G1 (primary).** d6 predicts slope(log2 m*) = 0. Rejected if the 95 % interval excludes 0. Supported if the
   interval lies inside ±δ, δ = half the distance from d6's predicted k*-slope to the nearer end's (computed from the
   measured ρ_T* by `predicted_shift`; with ρ_T ≈ 0.1–0.2 this is about ±0.1). Otherwise inconclusive.
2. **Factor predictions.** k*(L) − k*(4): d6 at the measured ρ_T*, the ρ = 0 end ½ log2(L/4), the ρ = 1 end 0
   (`predicted_shift`). Reported with each deviation in bootstrap SE; no claim beyond the primary rule.
3. **P142 §4 three signs** on (L = 4: u, u + h) and (L = 32: v − h, v) with u, v, h fixed below: F_4(u+h) < F_4(u),
   F_32(v−h) < F_32(v), log s_4(u) > log s_32(v), each at a one-sided 0.05/3 bootstrap bound. All three resolved rejects
   flat makeup s* under unimodality and monotone makeup; anything else is inconclusive.
4. **Hypergradient (stage B).** At d6's predicted factor k̂(L) = k*(4) + d6's shift (ρ_T(L) for L > 32 taken as
   ρ_T*(32), g = 0), runs at k̂ ± 0.25 for L ∈ {16, 32, 64, 128}, seeds 0–7: R'(L) = (F(k̂+¼) − F(k̂−¼))/½ per
   unit log2 factor, seed-paired. d6 stationary at L if the 95 % interval contains 0.
5. **Coherence model.** Plateau a + b/L, power ρ0 (L/4)^-g, and α = ½ a/L, each fitted to ρ_T*(4…32); their
   ρ_T(64), ρ_T(128) frozen by `coherence_models` before stage B is read, then compared with stage B's ρ_T at k̂ (the
   model with the smallest squared error in SE units is reported, not claimed, if within 2 SE of another). P151's
   numbers for #351's harness (plateau 0.0409 / 0.0399, g = 0.22 0.0369 / 0.0317, α = ½ 0.0212 / 0.0105 at L = 64 /
   128) belong to that model; this harness gets its own from the fits.
6. **(H).** Bounded below on this model if the 0.1 % quantile of the ln_f input RMS over its median at each depth's
   grid point nearest k* does not fall with L: the slope of its log2 on log2 L has a 95 % interval above −0.1.
7. **ρ_1.** Reported against ρ_T*; no prediction (ρ_1 is not ρ_T; the floor ρ_t ≥ ρ_1 is refuted under Adam).

## Grids (from the 1000-step pilot)

Pilot (seeds 820–821, 1000 steps): L = 4 falls to k = 3 (2.09), L = 32 is lowest near k = 1 (2.08), L = 8 and 16 are
flat within seed noise (~0.02–0.03 nats per run) over k = 1–5. ρ_T ≈ 0.05–0.12, ρ_1 ≈ 0.01–0.04.

| L | k grid (stage A, seeds 0–23) |
|---|---|
| 4 | 1, 2, 3, 4, 5 |
| 8 | 1, 2, 3, 4, 5 |
| 16 | 0, 1, 2, 3, 4 |
| 32 | −1, 0, 1, 2, 3 |

A vertex clamped at a grid edge is reported as such; the grid is not grown (no optional stopping).
Three signs: u = 2, h = 1 at L = 4; v − h = 1, v = 2 at L = 32. Stage B's k̂ is computed by `predicted_shift` from stage
A's k*(4) and ρ_T* and frozen in a commit before its runs.

Commands: `python -m experiments.d6_makeup run results/d6_makeup/stageA.jsonl --depths L --ks=GRID --seeds 0:24
--steps 1000 --log2-lr=-7`, then `analyze results/d6_makeup/stageA.jsonl --pair 4:2:3,32:1:2`.

## Amendments (before any stage A analysis; review)

- A diverged run's makeup statistics are now masked (the masking was a no-op), and two rows of one cell are refused.
- Each depth's vertex is reported as interior, clamped, at the grid's edge or concave (no vertex: the minimum's grid
  point), at the point estimate and as bootstrap fractions.
- Rule 1's verdict is computed (`analyze` "G1"): log2 m* − k* is the same known function of L and ρ_T* under every
  hypothesis, so each hypothesis's m*-slope is its k*-shift slope less d6's, and δ in k units is δ in m* units.
- Rule 2 reports each prediction's deviation in bootstrap SE.
- Rule 4 (stage B): a t interval over the seeds, not a percentile bootstrap (8 seeds under-cover).
- The data are this Python's standard library (3.13.18 here); results are tied to it.

## Stage A executed; stage B frozen (before any stage B run)

- Stage A ran on six cloud VMs (seeds 0–3, …, 20–23), each at commit 5b64be49 with Python 3.13.18, rows pushed to
  `cl-d6-stageA-0` … `-5`: 480 of 480 runs complete (the grid is 4 depths × 5 k × 24 seeds; "600" in earlier notes
  was a miscount). The partial local rows were set aside (container restarts).
- Stage A gives k*(4) = 2.60, ρ_T*(4) = 0.128, ρ_T*(16) = 0.066, ρ_T*(32) = 0.068. Stage B's d6 factors
  (`predicted_shift`, ρ_T(64) = ρ_T(128) = ρ_T*(32), g = 0): k̂ = 3.337 (L = 16), 3.517 (32), 3.635 (64), 3.702 (128).
  Runs at k̂ ± 0.25, seeds 0–7, `results/d6_makeup/stageB_L.jsonl`, analysed by `hypergradient`.

## Diagnosis of the L = 32 rejection (pre-registered before any run of test 1)

Analysis only, on stage A:
- **Instability (2): ruled out.** 0 of 480 runs diverged; no run lies more than 4 MAD above its cell's median.
- **Identification (3): ruled out at L = 32.** Its seed-mean curve has curvature 0.046 nats/oct² and a minimum 0.023
  nats deep (about 4 cell SE). Per-seed k*(32) has median 1.29 (IQR 1.00–1.59) against k*(4)'s 2.28 (2.19–2.98), and
  the leave-one-seed-out m*-slope spans −0.65 to −0.60. L = 16 is the unidentified depth (concave in 83 % of
  resamples); without it the m*-slope is −0.82.

**Test 1: is the width too small for the depth (n = 64 ≈ 2L at L = 32)?** The protocol is unchanged (lr 2^-7 tuned at
n = 64, transferred by the engine's width rules; `--width`), with seeds 0–7 and L = 4 and 32 at n = 64, 128, 256.
- L = 32 grid k = 0…5 brackets both stage A's k*(32) = 1.2 and d6's 3.5. At n = 64 it reuses stage A's
  k = −1…3 and adds k = 4, 5.
- L = 4 grid k = 1…5 (stage A's at n = 64).
- Statistic: `width`: Δk(n) = k*(32) − k*(4) per width (vertex as in `analyze`), d6's shift at that width's ρ_T*,
  and the slope of Δk on log2 n, from whole seeds resampled and paired across widths.
- **Prediction if width is the cause:** Δk rises with n toward d6's shift (+0.9 at stage A's ρ_T; −1.39 at n = 64).
- **Decision:**
  - "width explains it": the slope's 95 % interval lies above 0 and Δk(256) is within 2 SE of d6's shift.
  - "explains part of it": the slope is above 0 but Δk(256) is still more than 2 SE from d6's shift.
  - "does not explain it": otherwise.
  - Test 4 (horizon, 3000 steps) runs only if the verdict is not "width explains it".

## Test 1 relaunch: amendment before any test-1 row (2026-11-27)

The first test-1 launch pushed no rows (account limit). Before relaunching:
- **The corpus depends on the environment.** `CodeBytes` reads every `.py` under the library directory, and that
  directory includes `dist-packages` (186 of 196 MB here), so the data are whatever packages the VM had installed.
  This VM does not reproduce stage A (L = 4, k = 1, seed 0: val 2.113 against 2.054; step-one probe embedding norm
  509.8 against 511.5; the same at stage A's commit 5b64be49 and with torch's PyPI wheel). Stage A's paired contrasts
  are unaffected (each seed ran every cell on one VM), but its six VMs' corpora are unknown.
- Rows now record the corpus digest (`corpus`); every test-1 VM installs one pinned package set and must print digest
  `b92220c0111bc31b` before running.
- The statistic and decision rule above are unchanged and are applied to two row sets:
  - (a) **primary, as pre-registered:** n = 64 from stage A plus new L = 32, k = 4, 5; n = 128 and 256 new.
  - (b) **disclosed sensitivity:** every width from the pinned environment (the n = 64 grid rerun: L = 4 k = 1…5,
    L = 32 k = −1…5, seeds 0–7).
  - If (a) and (b) give different verdicts, the result is reported as environment-sensitive, not as either verdict.

## Test 4 (horizon), pre-registered before any test-1 row was read

Runs only if test 1's verdict is not "width explains it" (on row set (a); also if (a) and (b) disagree).
- **Question:** is the L = 32 shift a short-horizon effect? The protocol is test 1's at n = 64 with 3000 steps
  (base lr 2^-7 kept, warmup and cosine stretched; no retuning), seeds 0–7, pinned environment (digest
  `b92220c0111bc31b`). Grids: L = 4 k = 1…5, L = 32 k = −1…5.
- Baseline: the same cells at 1000 steps, row set (b)'s n = 64 rows.
- Statistic: `width --by steps` on the two horizons: Δk(T) = k*(32) − k*(4) at T = 1000 and 3000, d6's shift at
  each horizon's ρ_T*, the slope of Δk on log2 T, seeds paired.
- **Prediction if the horizon is the cause:** Δk rises with T toward d6's shift.
- **Decision:** "steps explains it" (slope's 95 % interval above 0, Δk(3000) within 2 SE of d6's shift); "explains part
  of it" (slope above 0 only); "does not explain it" otherwise.

## Test 4 executed; test 4b pre-registered (before any 4b run)

- Test 4 ran 96/96 (L = 32 on seven VMs, `cl-d6-h3000-k*`; L = 4 locally), all at digest `b92220c0111bc31b`. Rule
  output: "steps explains it": Δk(1000) = −1.30 [−1.94, −0.33], Δk(3000) = +1.14 [0.20, 1.68] against d6's +1.27
  (−0.3 SE), slope on log2 T +1.54 [0.79, 1.81]. **The L = 4 vertex at 3000 steps is at the grid's edge** (the curve
  rises from k = 1; 6 of 8 seeds have their minimum at k = 1), so Δk(3000) is a lower bound and "within 2 SE of d6" is
  not established. Test 4's verdict stands as computed, with that flag; its grid is not grown.
- **Test 4b** (a new test, its own rule): L = 4, n = 64, 3000 steps, k = −2, −1, 0, seeds 0–7, pinned environment,
  pooled with test 4's L = 4 rows (k = −2…5) and the same L = 32 and 1000-step rows. Same statistic (`width --by
  steps`).
  - "confirmed": the rule gives "steps explains it" with both 3000-step vertices interior;
  - "overshoots d6": Δk(3000) more than 2 SE above d6's shift;
  - "unresolved": a 3000-step vertex still at an edge;
  - otherwise the rule's verdict.

## Test 4b executed

64/64 runs, digest `b92220c0111bc31b`. **"confirmed"**: Δk(3000) = +1.22 [0.20, 2.01] against d6's +1.27 (−0.1 SE),
both vertices interior (k*(4) = 0.92, k*(32) = 2.14), slope on log2 T +1.59 [0.76, 2.29]. The interval also holds the
ρ = 0 end (+1.5) and excludes the ρ = 1 end (0).

## Long horizons (tests 5–8), pre-registered before any of their rows (2026-11-27)

Theory and forecasts: `docs/research/d6_long_horizon.md`. n = 64, base lr 2^-7 at L0 = 4 for every horizon (not
retuned, as test 4: the factor k absorbs the horizon's lr shift; grids widened for it).
- **Corpus: the pinned package set.** `corpus-build ROOT` rebuilds digest `b92220c0111bc31b` from
  `d6_corpus/lock.txt` (verified on a fresh tree: the image's pillow 13.0.0.post1 is not on PyPI, 13.0.0's `.py`
  files are identical; the three `bin/*.py` scripts pip --target adds are dropped) and this Python's 3.13.18 standard
  library; `run` refuses any other digest. Kept over the standard library alone because it keeps the 488 pinned rows
  comparable (tests 1, 4, 4b) and is reproducible from the lockfile; the one machine dependence left is the standard
  library build, which the gate catches.
- **Statistic: `separation`** (new): per horizon and L, k*(L) − k*(4) (vertex as in `analyze`), each depth's seeds
  resampled on their own (unpaired: on test 4's rows pairing gave no gain, SE 0.49 paired against 0.47 unpaired, seed
  correlation of k*(4), k*(32) −0.13), 2000 draws; the residual from d6 at each draw's ρ_T*; F*(L) − F*(4) (the
  vertex's loss on the 3-point quadratic).

| test | cells (k grid) | seeds | rows |
|---|---|---|---|
| base, 3000 | L = 4 (−2…5) | 0–63 (0–7 from test 4/4b) | 448 new |
| 5: separation | L = 128, 3000 (0…5) | 0–31 | 192 |
| 6: separation, underpowered | L = 64, 3000 (0…5) | 0–15 | 96 |
| 7: third horizon | L = 4, 9000 (−4…3); L = 32, 9000 (−2…4) | 0–31; 0–15 | 256; 112 |

**Power** (measured SEs, 8 seeds, 3000 steps: vertex 0.31 at L = 4, 0.35 at L = 32, scaled by √(8/n)): at L = 128
SE(shift) ≈ √(0.11² + 0.175²) = 0.21, so the 95 % interval excludes the ρ = 0 end with probability 0.57 / 0.83 / 0.99
at gaps 0.46 / 0.6 / 0.91 if d6 is true (gap forecast 0.46–0.91). At L = 64 (SE 0.27, gap 0.26–0.53) the power is
0.13–0.5; that test is reported, not counted on. At 9000 steps SE ≈ 0.29.

**Decision rules** (each test on its own; an "edge" vertex at either depth makes it "unresolved", grids not grown):
- **5, 6:** "d6 separated from ρ = 0" if the residual's 95 % interval holds 0 and the shift's excludes ½ log2(L/4);
  "not separated" if both hold their value; "d6 rejected, ρ = 0 end not" / "… excluded too" otherwise.
- **7:** "d6 holds at 9000" if the residual's interval at L = 32 holds 0; "rejected" otherwise. Reported with it,
  no rule: k*(4) and Δk at 1000 / 3000 / 9000 (seeds 0–7 at 1000).
- **8: onset premise** (`d6_long_horizon.md`), on cells 5–7: in each, "depth helps" if F*(L) − F*(4) has its 95 %
  interval below 0. Refuted if any cell has depth helping and d6 rejected; supported if every cell has depth helping
  and d6 not rejected; a cell where depth does not help is "not tested" there.

Commands (`--corpus ROOT` on every run): `run OUT --depths L --ks=GRID --seeds A:B --steps T --log2-lr=-7`; analysis
`separation` over test 4b's L = 4 / 3000 rows plus all new rows (5, 6), and over the 9000-step rows (7).

**Amendment (before any new row; tests 5–8 unchanged).** Retrospective check of test 8's premise on old rows (pinned
digest, seeds 0–7, `separation` per width), run after the premise was committed in fef94f77:
- n = 64: 1000 steps, depth does not help (F*(32) − F*(4) = +0.004 [−0.013, +0.023]), d6 rejected; 3000 steps, depth
  helps (−0.032 [−0.045, −0.022]), d6 not rejected.
- n = 128, 1000 steps: depth does not help (+0.002 [−0.019, +0.027]), d6 rejected.
- **n = 256, 1000 steps: depth helps (−0.024 [−0.037, −0.013]) and d6 is rejected** (residual [−3.28, −2.91]).
So "depth helps" is not sufficient: the premise is contradicted on old rows at n = 256. Test 8 still runs on the new
cells as registered; the onset note records this.

**Amendment (rows split across VMs; before any 3000-step row of tests 5–6 is read).** Runs were split across extra
VMs after the 2-hour background cap killed long runs (same cells, seeds, commit and corpus; files `long_*-h*`). Some
workers also ran their full slice, so some (L, k, seed) exist twice. Rule, blind to values: keep the row from the
slice the seed was first assigned to (`long_128-k*-a/b`, `long_64-k*`), drop the helper's copy, and report the
duplicates' |Δ val| as a cross-VM reproducibility check.

## Tests 5–8 executed

All rows `complete` at digest `b92220c0111bc31b` (L = 4: 448 new + 64 from test 4/4b at 3000, 256 at 9000; L = 32:
112 at 9000; L = 64: 96; L = 128: 192). The 12 duplicated (L, k, seed) rows agree bitwise across VMs (max |Δ val| 0).
`separation` (2000 draws), vertices all interior:

| test | cell | k*(4) / k*(L) | ρ_T* (4 / L) | shift [95 %] | d6 | ρ = 0 end | shift − d6 [95 %] | F*(L) − F*(4) [95 %] |
|---|---|---|---|---|---|---|---|---|
| 5 | L = 128, 3000 | 0.82 / 2.02 | 0.176 / 0.018 | +1.20 [0.88, 3.04] | +1.96 | +2.5 | −0.76 [−1.06, 0.92] | +0.007 [−0.003, 0.015] |
| 6 | L = 64, 3000 | 0.82 / 2.32 | 0.176 / 0.023 | +1.50 [1.20, 2.04] | +1.66 | +2.0 | −0.16 [−0.45, 0.35] | −0.025 [−0.034, −0.017] |
| 7 | L = 32, 9000 | 0.14 / 1.15 | 0.192 / 0.063 | +1.01 [0.61, 1.43] | +1.05 | +1.5 | −0.04 [−0.43, 0.37] | −0.108 [−0.113, −0.104] |

- **5: "d6 not separated from ρ = 0".** The power assumption failed: SE 0.54, not 0.21. L = 128's curve has a shoulder
  (1.7118 / 1.7187 / 1.7186 at k = 2 / 3 / 4), so resampled minima jump between k = 2 and 4 (2.5–97.5 % 1.77–3.79).
  Depth does not help yet at L = 128 (1.712 against L = 64's 1.681).
- **6: "d6 not separated from ρ = 0"** (as powered for): d6 within 0.16, the ρ = 0 end inside the interval.
- **7: "d6 holds at 9000".** Not a registered separation claim, but its interval also excludes the ρ = 0 end (+1.5):
  ρ_T*(32) rose to 0.063 (forecast 0.009–0.035), widening the gap to 0.45. Reported: k*(4) = 2.52 / 0.82 / 0.14 and
  Δk(32) = −1.30 / +1.22 / +1.01 at 1000 / 3000 / 9000 steps.
- **8: neither refuted nor supported.** Depth helps at cells 6 and 7 and d6 holds there; at cell 5 depth does not
  resolve, so it is not tested. The premise was already contradicted on old rows (n = 256, 1000 steps).

## Test 9: separation at depth (pre-registered 2026-11-28, before any of its rows)

**Question:** does d6 beat Complete(d)P (the ρ = 0 end) at depth once the deep model is trained? Protocol of test 7
(n = 64, 9000 steps, base lr 2^-7 at L0 = 4, not retuned; pinned corpus `b92220c0111bc31b`); all rows new.

| cell | role | k grid | batch 1 seeds | batch 2 seeds |
|---|---|---|---|---|
| L = 4, 9000 | baseline | −4…3 | 32–127 | 128–191 |
| L = 64, 9000 | primary | −1…4 | 0–23 | 24–47 |
| L = 32, 9000 | replication of test 7 (fresh seeds) | −1…4 | 16–55 | 56–79 |

- **Grids.** k*(4, 9000) = 0.14 sits four points above the L = 4 grid's low edge (test 7 already widened it to −4),
  so it is kept. Forecast ρ_T*(64, 9000) = 0.041 (test 7's ρ_T*(32) = 0.063 × the 3000-step ratio
  ρ_T*(64)/ρ_T*(32) ≈ 0.66; range 0.023–0.063), so d6's shift at L = 64 is +1.68 / +1.41 / +1.17 against the ρ = 0
  end's +2.0 (gap 0.32 / 0.59 / 0.83). Predicted k*(64) is 1.1–2.5 under either law; −1…4 leaves two octaves below
  and 1.5 above. L = 32: d6 +1.05, ρ = 0 end +1.5 at test 7's ρ_T*; k* ≈ 1.2–1.7. Test 7's k = −2 point (0.2 nats
  above the minimum) is dropped.
- **Power.** Per-seed SD of the vertex, measured: 0.75 (L = 4, 9000, 32 seeds), 0.62 (L = 32, 9000), 0.67 (L = 64,
  3000); planned at 1.25× those. Batch 1's planned SEs: k*(4) 0.096, k*(32) 0.123, k*(64) 0.171, so SE_plan(shift) =
  **0.196 at L = 64, 0.156 at L = 32**. Power to exclude the ρ = 0 end if d6 is true, at SE_plan: L = 64 0.85 at the
  forecast gap 0.59 (0.37 / 0.99 at 0.32 / 0.83); L = 32 0.82 at gap 0.45. At the measured SDs: 0.96 and 0.95.
- **Margin: a pre-declared second batch.** After batch 1 is complete, `interim` (seeds and standard errors only, no
  location or verdict) is run once on its rows. A deep cell whose shift SE exceeds its SE_plan gets that depth's batch
  2; L = 4 gets its batch 2 if its k* SE exceeds 0.096 and some deep cell was extended. Batch sizes are fixed; there is
  no third batch and no other look. The final analysis uses every row of both batches.
- **L = 128 at 9000 is not run.** A run takes ~3 h (2× L = 64), so a 6-point grid at 24 seeds is ~430 CPU-hours (the
  whole of batch 1 again), and its only measured vertex SD (3000 steps, the k = 2…4 shoulder) is 0.54·√32 ≈ 3.1 per
  seed: SE 0.2 would need ~240 seeds. Unaffordable and unpowered; revisit if L = 64 separates.

**Statistic:** `separation --se-plan 32:0.156,64:0.196` on test 9's rows only (2000 draws, unpaired).

**Decision rules** (per deep cell; point vertex at a grid edge → "undetermined (edge vertex)", a non-finite interval →
"undetermined (non-finite interval)"; grids not grown):
- "d6 separated from ρ = 0": the residual (shift − d6) 95 % interval holds 0 and the shift's excludes ½ log2(L/4).
- both intervals hold their value: "not separated" if the shift SE ≤ SE_plan, else "undetermined (underpowered)".
- residual excludes 0, shift holds the ρ = 0 end: "not separated (d6 rejected, ρ = 0 end not)".
- both excluded: "undetermined (d6 and ρ = 0 end both rejected)".
- **ρ = 1 check:** "ρ = 1 end rejected" if the shift interval excludes 0.
- **Primary verdict** is L = 64's. L = 32 "replicates test 7's separation" if its verdict is "d6 separated from rho=0".
- **Undertraining diagnostic** (no rule): F*(L) − F*(4) and "depth helps" per cell, with the earlier horizons'.
- Disclosed sensitivity, no rule: L = 32 on test 7's rows pooled with test 9's (L = 4 seeds 0–127, L = 32 0–55).

Rows: `results/d6_makeup/sep_<slice>.jsonl` on branches `cl-d6-sep-<slice>`. A row present twice (helper VMs) keeps
the copy from its assigned slice; the duplicates' |Δ val| is reported. Commands, `--corpus ROOT` on each:
`run OUT --depths L --ks=GRID --seeds A:B --steps 9000 --log2-lr=-7`.

## Test 9 interim (before the final analysis)

Batch 1 complete: 1152 rows (L = 4 768, L = 32 240, L = 64 144), all `complete`, digest `b92220c0111bc31b`; the 288
(L, k, seed) rows run twice by helper VMs agree bitwise (max |Δ val| 0). `interim`: shift SE 0.152 at L = 64 (plan
0.196), 0.111 at L = 32 (plan 0.156); k* SE 0.065 / 0.088 / 0.137 at L = 4 / 32 / 64. **No batch 2.**
Disclosure: one earlier `interim` call ran on an incomplete merge (a fetch race dropped rows: 672 / 216 / 144); it
printed SEs only (shift SE 0.138 / 0.162), all under plan, so it could not have changed the batch-2 decision.

## Test 9 executed

`separation --se-plan 32:0.156,64:0.196` on the 1152 batch-1 rows, every vertex interior:

| cell | k*(4) / k*(L) | ρ_T* (4 / L) | shift [95 %] | d6 | ρ = 0 end | shift − d6 [95 %] | F*(L) − F*(4) [95 %] |
|---|---|---|---|---|---|---|---|
| L = 64 | 0.09 / 2.24 | 0.192 / 0.028 | +2.15 [1.91, 2.53] | +1.59 | +2.0 | +0.56 [0.33, 0.91] | −0.096 [−0.104, −0.090] |
| L = 32 | 0.09 / 1.35 | 0.192 / 0.060 | +1.27 [1.08, 1.52] | +1.07 | +1.5 | +0.19 [0.01, 0.44] | −0.108 [−0.112, −0.104] |

- **Primary (L = 64): "not separated (d6 rejected, ρ = 0 end not)".** **L = 32: the same**, so test 7's separation does
  not replicate. ρ = 1 end rejected at both; depth helps at both.
- Sensitivity (no rule), L = 32 pooled with test 7 (its k = −2 rows dropped to match the grid): +1.20 [1.03, 1.40]
  against d6 +1.06, "d6 separated from ρ = 0".

## Trajectory data (collected blind, 2026-11-28; no verdict here)

Why ρ_T might be the wrong ρ: the lr acts on the blocks' write **changes**, and a constant factor's optimum is set by
the whole **trajectory**. `run --traj DIR` (`Trajectory`) logs, at `checkpoints` (16 log-spaced ∪ 16 even, ~30), the
Grams of W(t), W(t) − W(0), W(t) − W(t_prev) and the run's own one-step change U(t), U W^T, E·W, the schedule value,
losses and per-block gradient norms. The run is bitwise unchanged (`state_sha`, `loss_sha`; `tests/test_d6_trajectory.py`).

Protocol of test 9 (n = 64, base lr 2^-7 at L0 = 4, pinned corpus `b92220c0111bc31b`), **fresh seeds 200–207** (no
earlier test used ≥ 200), every row instrumented:

| steps | L = 4 | L = 32 | L = 64 |
|---|---|---|---|
| 1000 | 1…5 (stage A) | −1…5 (test 1 (b)) | −1…5 (new; test 1's L = 32 range) |
| 3000 | −2…5 (tests 4, 4b) | −1…5 (test 4) | 0…5 (test 6) |
| 9000 | −4…3 (test 9) | −1…4 (test 9) | −1…4 (test 9) |
| 27000 | — | — | 0, 1.5, 3, 4.5 (coarse) |

No optimum, vertex or d6 prediction is computed from these rows before the trajectory estimator is pre-registered
against them. QA only: row counts, statuses, digests, fingerprints, instrumentation time. Rows:
`results/d6_traj/<slice>.jsonl` and `results/d6_traj/<slice>/*.npz` on branches `cl-d6-traj-<slice>`.

## D6g estimators (pre-registered 2026-11-28, before any fresh optimum, vertex or shift is read)

Theory round D6g (refereed): no Gram-only law identifies the optimum. The exact quantity is the signed unrolled
hypergradient, and the one salvageable coherence law uses the blocks' terminal factor-responses in validation
coordinates. No tuned optimum enters any estimator.

**Data added (fresh seeds, no optimum read):**
- `run --traj DIR --tangent-threads N` (`Tangent`): forward-mode tangents in k and in the global log2 lr at the run's
  own point. They go through the functional GPT and Adam (torch.func jvp over grad), beside the unchanged primal
  (bitwise: `state_sha`).
- Per checkpoint: the write tangents' Grams and cross with W, |dE|², the parameter tangent's norm per block (the
  growth monitor), and ⟨g(t+1), u(t)⟩ and P_ln (every `--traj` run).
- At T: the probe logits z_T, their tangents dz_T, and the Gram R of dz_T's parts. z_T is stored by every `--traj` run.
- Cells: k = 0 at every (L, T) of the grid table, seeds 200–207 (`tan_*`); k = ±¼ at the same cells and seeds (`fd_*`,
  paired: common batches and init).
- Gate (`gate_*`): L ∈ {4, 32, 64}, T = 1000, seeds 290–293, k = 0 tangent rows; plain rows at k = ±¼, ±1/16 and at
  log2 lr = −7 ± ¼, ± 1/16.

**Tangent check, before the gate's rows.** In float64 the jvp equals central differences at δ = 1e-8, for both
tangents (`tests/test_d6_trajectory.py`). Adam's few entries with |g| ≈ ε make the loss rough in k on a ~1e-5 scale,
so wider differences differ. At L = 4 and 60 steps (float64): k-jvp −0.0168 against differences −0.0200 / −0.0074 /
−0.0134 at δ = 1e-4 / 1e-2 / ¼. The exact derivative need not equal the bit-scale slope, and the gate decides which
one the primary uses.

**Gate rule** (`gate`): per gate cell and tangent, d = seed-mean (FD − jvp) at δ = 1/16, and its paired SE.
- The jvp passes in a cell if |d| ≤ max(2 SE, 0.2 · |seed-mean FD(1/16)|).
- **Primary uses the jvp if the k-tangent passes in all three gate cells, else the ±¼ central difference**
  (dz ≈ (z(+¼) − z(−¼)) / ½).
- Both versions are reported either way. The log2-lr tangent's gate result is reported, with no rule.

**Statistic: `d6g`.** Measured: `separation` on the fresh grid (2000 draws): the shift k*(L) − k*(4) per T and L ∈
{32, 64}, with its 95 % interval. Estimators per (L, T), each predicting Δk̂ = k̂(L) − k̂(4):
- **Primary:** F̂_{L,T}(k) = the seed and probe-token mean of CE(z_T + (2^k − 1)/ln 2 · dz_T, y), taken on that cell's
  harness k-grid; then `vertex`.
- **Secondary:** ½ log2(P_4 / P_L), with P the seed mean of ‖Σ_l (W_l(T) − W_l(0))‖² at k = 0, centred, on the probe.
- **Declared LayerNorm variant:** the same with P_ln, the token mean of |P⊥_h Σ_l ΔW_l|² / |h|², where h is the
  centred stream into ln_f.
- **Comparators:**
  - d6 (`predicted_shift`) at ρ_W(T) measured at k = 0 (seed mean), not at a tuned vertex.
  - d6 at ρ_eff = the Gram ratio of Σ_seeds Σ_i λ(t_i) Δτ_i G_U(t_i). Here Δτ_i are the trapezoid widths, in steps,
    over the checkpoints before T. This is the schedule-weighted one-step Gram (H_eff): fixed weights, no switch.

**Scoring** (per T ∈ {1000, 3000, 9000}, L ∈ {32, 64}; no other look):
- (a) whether the measured 95 % interval contains Δk̂;
- (b) whether sign(Δk̂ − ½ log2(L/4)) equals sign(measured shift − ½ log2(L/4)).
- Reported, no rule: the primary's seed-bootstrap SE and vertex types, the log2-lr diagnostic u* (the vertex of the
  lr-tangent synthetic CE on u ∈ −2…2 by ½), ρ_W, ρ_eff, and the log2 growth of the k-tangent's parameter norm.
- An "edge" vertex in either F̂ is reported as such; grids are not grown.
- **Not run:** L = 64 at 27000 has no L = 4 baseline, so it gets no tangent or ±¼ runs. Grid rows (`cl-d6-traj-t*`) were
  started before D6g and carry no z_T.

Commands (`--corpus ROOT` on each):
- Tangent: `run tan.jsonl --depths L --ks=0 --seeds 200:208 --steps T --log2-lr=-7 --traj DIR --tangent-threads N`.
- ±¼: `run fd.jsonl --ks=0.25,-0.25 … --traj DIR`.
- Analysis: `d6g GRID,TAN,FD --traj ROOT` and `gate GATE_ROWS`.

**Amendment (review, before any D6g row is read).** `d6g` takes row roles from the file names (`tan*`, `fd*`, else
grid) and resolves npz files by `traj_sha`: grid and tangent files share names at k = 0. A diverged tangent or ±¼ seed
leaves its cell's D6g estimators and is listed. A missing ±¼ pair is an error. Grid divergences follow `separation`
(val = ln 256). "Tangent growth" is of the norm, not its square. `Tangent` reads each group's betas, and the readout
follows the model dtype. Both are identical on the running float32 rows, whose groups all have betas (0.9, 0.99) at
L = 4, 32, 64. `tests/test_d6_trajectory.py` now also checks dz_T against float64 differences.

**Gate executed; amendment (before any fresh optimum, vertex or shift is read).** `gate` on seeds 290–293 at T = 1000:
- The k-tangent's parameter norm grows about 0.05–0.1 decades per step. At L = 32 it overflows (NaN) by step ~400.
  At L = 4 it reaches 1e11–1e15 by T, levelling off only as the cosine lr decays.
- The validation tangents are −5e10 (L = 4) and NaN (L = 32), against central differences of −0.04 to −0.08
  (L = 4, δ = ¼, 1/16).
- The log2-lr tangent behaves the same way.
- Cause: Adam's ε = 1e-8 amplifies tangents by about lr/ε on the entries with |g| ≈ ε. The exact derivative is valid
  only within ~1e-12 in k.
- The k-tangent fails in the L = 4 and L = 32 cells, so **the primary uses the ±¼ central difference** (the rule);
  L = 64's gate is still reported.
- The tangent runs carry no finite tangent, so they were stopped.
- The k = 0 cells' z_T and Trajectory now come from plain `--traj` runs (`tan0-*`). Their primal is bitwise the
  tangent runs' (`state_sha`).
- The log2-lr diagnostic u* uses paired log2 lr = −7 ± ¼ runs at k = 0 (`fdlr-*`, `--traj`, seeds 200–207, every
  cell), as dz ≈ (z(+¼) − z(−¼)) / ½.
- `d6g` reports the jvp curve only where every seed's dz_T is finite. A diverged k = 0 or paired seed leaves its cell.
- The dry run of `d6g` used seeds 296–299 only (L = 4, 8; 20 steps).

## D6g executed

**QA.** No row diverged and nothing was dropped.
- Grid: 480 unique rows. Its 24 bitwise-identical duplicates (a doubled local launch) were removed, keeping the first.
- k = 0 runs: 72; k = ±¼: 144; log2 lr ±¼: 144; T = 27000: 32 (coarse, not scored).
- All rows at digest `b92220c0111bc31b`. The 64 k = 0 runs whose cell is on the grid equal the grid's k = 0 rows
  bitwise (`state_sha`, `loss_sha`), across VMs and harness a2e5143 vs ecfbb4f.
- Gate: the k-tangent fails at L = 4, 32 and 64 (L = 64 on 2 of 4 seeds at the look: NaN).

`d6g` (2000 draws, 8 seeds per cell). The jvp curve is non-finite in every cell, so the primary is the ±¼ difference.
Measured shift k*(L) − k*(4), with 95 % interval; then each estimator's Δk̂; ✓ = inside the measured interval;
"sign" = whether the estimator's sign against ½ log2(L/4) matches the measured one:

| T | L | measured [95 %] | ½log2(L/4) | primary (±¼) | P | P_ln | d6 @ ρ_W(k=0) | d6 @ H_eff |
|---|---|---|---|---|---|---|---|---|
| 1000 | 32 | −1.49 [−2.01, −0.97] | 1.5 | −1.26 ✓ | +0.60 | −0.43 | +0.84 | +0.42 |
| 1000 | 64 | −1.52 [−2.03, −1.12] | 2.0 | −1.26 ✓ | +0.75 | −0.57 | +1.13 | +0.57 |
| 3000 | 32 | +1.63 [0.72, 2.47] | 1.5 | +0.07 | +0.60 | −0.44 | +1.17 ✓ | +1.16 ✓ |
| 3000 | 64 | +1.27 [0.93, 1.83] | 2.0 | +0.68 | +0.69 | −0.56 | +1.54 ✓ | +1.70 ✓ |
| 9000 | 32 | +1.41 [1.06, 1.92] | 1.5 | +0.01 | +0.87 | −0.60 | +1.12 ✓ | +1.03 |
| 9000 | 64 | +1.90 [1.48, 2.38] | 2.0 | +0.09 | +1.05 | −0.81 | +1.69 ✓ | +1.70 ✓ |

- **(a) Containment.**
  - Primary: 2 of 6 (T = 1000 only). At 3000 and 9000 it predicts 0.0–0.7 against measured +1.3–1.9.
  - P, P_ln: 0 of 6.
  - Comparators: d6 at ρ_W(k = 0) 4 of 6, d6 at H_eff 3 of 6. Both miss everywhere at T = 1000, where the measured
    shift is negative.
- **(b) Sign against ½ log2(L/4).** Every estimator gets 5 of 6. All fail at (3000, 32), the one cell where the measured
  shift is above the ρ = 0 end. Every estimator sits below ½ log2(L/4) in every cell, so (b) does not discriminate.
- Reported, no rule:
  - Primary SE 0.01–0.03. The vertex is at an edge for L0 at T = 1000 and for L = 64 at T = 3000.
  - ρ_W(k = 0) and ρ_eff fall with L in every cell.
  - u*(L0) −0.07 to −0.08; u*(L) −0.20 to −0.33.
- At L = 64 / 9000 on fresh seeds, d6 with ρ_W measured at k = 0 (+1.69) and the ρ = 0 end (+2.0) both lie inside the
  measured interval (8 seeds). Not separated.
- The affine synthetic CE extrapolates a ±¼-bit slope across a 5–7-bit grid. Its long-horizon miss is a miss of that
  linearisation, not a measurement of the hypergradient's sign.

## Test 11: powered separation at ρ_W(k = 0) (pre-registered 2026-11-28, before any of its rows)

**Question:** with d6's ρ read at k = 0 (no tuning information), is d6 separated from the ρ = 0 end at L = 64 once
trained? Protocol of test 9 (n = 64, base lr 2^-7 at L0 = 4, not retuned; corpus `b92220c0111bc31b`); plain `run`
rows (no `--traj`: a row's `rho` equals `traj_rho_W[-1]`, checked on D6g's rows); fresh seeds ≥ 300 (no earlier test
used any). This environment reproduces D6g's (L = 4, k = 1, seed 200, 1000 steps) row bitwise.

| cell | role | k grid | batch 1 seeds | batch 2 seeds |
|---|---|---|---|---|
| L = 4, 9000 | baseline | −2…2 | 300–523 (224) | — |
| L = 64, 9000 | **primary** | 0…4 | 300–347 (48) | 348–359 (12) |
| L = 4, 27000 | baseline | −3…2 | 600–631 (32) | — |
| L = 64, 27000 | second registered verdict | −1…4 | 600–607 (8) | — |

- **d6's prediction** per cell and draw: `predicted_shift` at the draw's seed-mean ρ (= ρ_W(T)) of its k = 0 rows, at L
  and at L0 (each depth's own resampled seeds). `separation --rho-k 0` (new; the old reading interpolates ρ_T at the
  vertex, test 9's leak).
- **Grids** (≥ 1.5 bits beyond both predictions). 9000: k*(4) in test 9's 95 % interval [−0.04, 0.22]; d6 at D6g's
  ρ_W(k = 0) +1.69, ρ = 0 end +2.0, so k*(64) ∈ [1.65, 2.22]: 0…4 leaves 1.65 / 1.78; L = 4's −2…2 leaves 1.96 / 1.78.
  27000: k*(4) = 2.52 / 0.82 / 0.14 at 1000 / 3000 / 9000 (steps −1.70, −0.68) forecasts −0.13, range [−0.55, 0.3];
  −3…2 leaves 2.45 / 1.7 (widened downward). d6's 27000 shift is 1.20–1.83 (below), so k*(64) ∈ [0.65, 2.3]; −1…4
  leaves 1.65 / 1.7. Design reads disclosed: D6g's coarse 27000 rows (seeds 200–207, k = 0, 1.5, 3, 4.5) give
  ρ_W(64, k = 0) = 0.067 and a seed-mean minimum between k = 1.5 and 3.
- **Power** (per-seed vertex SDs measured on test 9: 0.62 at L = 4, 0.65 at L = 64, 128 / 24 seeds; the D6g 8-seed SE
  0.23 implies ≈ 0.46, so test 9's are the conservative choice). One-sided power to exclude the ρ = 0 end if d6 is true,
  Φ(gap / SE − 1.96):
  - **Primary:** gap 0.31 (D6g, ρ_W(k = 0)). SE_plan = 0.31 / (1.96 + 1.036) = **0.1035** (power 0.85). Batch 1:
    SE 0.1026, power 0.856; with batch 2 SE 0.094, power 0.90.
  - **27000:** gap forecast conservatively 0.25 (ρ_W(64) on its 3000 → 9000 trend, ×0.78 per ×3: 0.018; ρ_W(4) 0.236:
    d6 +1.83), 0.80 at the coarse rows' ρ_W(64) = 0.067. Planned SE 0.255: power 0.16 / 0.50 / 0.88 at gap 0.25 / 0.5
    / 0.80. Underpowered unless the gap is near the coarse rows' value; reported as such, still a registered verdict.
- **CPU-hours** (median plain-row times: 0.076 / 1.35 h at L = 4 / 64, 9000; 0.23 / 3.63 h at 27000): primary
  324 + 85, 27000 175 + 44, batch 1 = **629 h**; batch 2 81 h; at most **710 h**. **L = 128 is not run**: ~2.7 h per
  9000-step run, and at its 3000-step shoulder (per-seed SD 3.1) even a per-seed SD of 1.0 needs ~100 seeds × 6 points
  ≈ 1600 h for SE 0.1. L = 64 / 27000 gets 8 seeds, not the ~100 its conservative gap would need.
- **Second batch:** once primary batch 1 (L = 4 and L = 64 at 9000) is complete, `interim --se-plan 9000:64:0.1035`
  is run once on it (seeds and SEs only). If the L = 64 / 9000 shift SE exceeds 0.1035, batch 2 runs; no other look,
  no third batch; the final analysis uses every row.

**Statistic:** `separation --rho-k 0 --se-plan 9000:64:0.1035,27000:64:0.255` (2000 draws, unpaired), on test 11's
rows only.

**Decision rules** (per deep cell; a point vertex at a grid edge → "undetermined (edge vertex)", a non-finite interval
→ "undetermined (non-finite interval)"; grids not grown):
- "d6 separated from ρ = 0": the residual (shift − d6) 95 % interval holds 0 and the shift's excludes ½ log2(L/4).
- both hold their value: "not separated" if the shift SE ≤ SE_plan, else "undetermined (underpowered)".
- residual excludes 0, shift holds ½ log2(L/4): "not separated (d6 rejected, ρ = 0 end not)" (= "d6 rejected").
- both excluded: "undetermined (d6 and ρ = 0 end both rejected)" (= "both rejected").
- **ρ = 1 check:** "ρ = 1 end rejected" if the shift interval excludes 0.
- **Primary verdict:** L = 64 / 9000. **Second registered verdict:** L = 64 / 27000.
- **Undertraining diagnostic** (no rule): dF = F*(L) − F*(4) and "depth helps" per cell.
- Reported, no rule: the residual against d6 at the vertex-read ρ_T (test 9's reading), and k*(4) at 27000.

Rows: `results/d6_makeup/t11_<slice>.jsonl` on branches `cl-d6-t11-<slice>`, one slice per helper VM. A row present
twice keeps the copy from its assigned slice; the duplicates' |Δ val| is reported. Commands, `--corpus ROOT` on each:
`run OUT --depths L --ks=GRID --seeds A:B --steps T --log2-lr=-7`.

**Amendment (review, before any test-11 row is read; rows already running are unchanged).**
- The per-seed SDs above mixed in test 7's L = 4 rows. Test 9's batch 1 alone (interim k* SEs 0.065 / 0.137 at 96 / 24
  seeds) gives **0.64 / 0.67**. Hence primary batch 1 SE 0.106, power **0.83**; with batch 2 SE 0.096, power 0.89 (so
  batch 2 is likely). 27000: SE **0.263**, power 0.16 / 0.48 / 0.86 at gap 0.25 / 0.5 / 0.80. SE_plan stays 0.1035 at
  9000; the 27000 one becomes 0.263: `--se-plan 9000:64:0.1035,27000:64:0.263`.
- Grids step by 1 in k. A "concave" point vertex (no quadratic minimum) is its grid point and is read as any other
  vertex, as in test 9; reported.
- `separation` now refuses an `se_plan` missing a deep cell.

**Platform amendment (owner, before any test-11 row was read).** The cloud-VM launch (c5c90d2, 16 helper VMs + 1) was
stopped about 45 minutes in on the owner's hold. No row was pushed; any written are discarded unread.
- **Platform: Vast.ai CPU, AMD EPYC 7742 64-Core Processor (one 256-thread box, instance 63057262), Python 3.13.18, torch 2.15.0+cpu.** Every row of test 11 comes from it: CPU path, the
  harness's dtypes, one core per line (`--workers 1`; `run` sets one torch thread). No CPU/CUDA or cross-platform mix.
- **Setup per box** (Python 3.13): `pip install -r experiments/d6_test11_requirements.txt && pip install --no-deps -e .`;
  corpus `git fetch origin cl-d6-corpus && git show FETCH_HEAD:d6corpus.tar.xz | tar -xJ` (→ `./d6corpus`, sha256
  16af9f00…5ce6; `run` refuses any digest but `b92220c0111bc31b`). `corpus-build` would need this image's
  python-build-standalone 3.13.18 (its `_sysconfigdata` is part of the corpus), so the tarball is the route.
- **Gate per box**, before its lines: `run /tmp/gate.jsonl --depths 4 --ks=1 --seeds 200:201 --steps 1000 --log2-lr=-7
  --workers 1 --corpus d6corpus`; its `state_sha` is recorded. A box whose sha differs from the other boxes' contributes
  no rows. Agreement with the cloud VMs' `ac4df2f15a8c8c7e` is reported, no rule.
- **Run lists** (supersede the slice table's file names): batch 1 `experiments/d6_test11_runs.txt` (1600 lines, one
  (L, k, seed) run each), batch 2 `experiments/d6_test11_runs_batch2.txt` (60 lines, only on the interim trigger). Rows
  `results/d6_makeup/t11_L*_T*_k*_s*.jsonl` on `cl-d6-t11-*`. A run present twice keeps the copy pushed first; the
  duplicates' |Δ val| is reported.
- **Cost per line** (one cloud-VM core, Xeon @ 2.1 GHz, 4 concurrent; medians of earlier rows; no k dependence beyond
  noise; Vast.ai cores will differ): L = 4 / 9000 ≈ 275 s; L = 64 / 9000 ≈ 4900 s (p90 5700); L = 4 / 27000 ≈ 830 s
  (3× the 9000 one, unmeasured); L = 64 / 27000 ≈ 14 500 s (p90 ~18 800). Peak per line (parent + worker) PSS ≈ 1.0 GB
  at L = 4, 1.3 GB at L = 64 (summed RSS 1.35 / 1.56 GB): a 64-core box running 64 lines needs ~85 GB.
- **Gate executed (owner, before any row was read):** corpus digest `b92220c0111bc31b`; `state_sha` `6e2c42745d21cdf8`, not
  the cloud VMs' `ac4df2f15a8c8c7e` (a different CPU's float paths; reported, no rule). Every row comes from this one box:
  128 single-threaded lines at once (OMP/MKL = 1) in the file's order; the gate run took 41 s (≈ 1.35× a cloud-VM core).
  Rows: `cl-d6-t11-batch1`.

## Test 12: paired local-slope replication (pre-registered 2026-11-29, before any of its rows; test 11 unread)

**Question:** test 11's, at L = 64 against L = 4 and T = 9000 only: is the optimum shift d6's (at ρ_W(k = 0)) or the
ρ = 0 end's? An independent estimator on separate seeds and a separate box. It is **a replication, not a cheaper test**: at
equal power it costs about what test 11's argmin grid does (144–300 against 240 L64/9000 runs), because the paired
noise is near-independent of the spacing (below; findings log 2026-11-29).

**Frozen points (D6g's rows only: seeds 200–207, its grid and k = 0 runs; nothing from test 11).** p4 = k*(4, 9000) =
−0.140; Δ_d6 = `predicted_shift(64, ρ_W(64) = 0.0236, ρ_W(4) = 0.2065)` = +1.690, Δ_ρ0 = +2.0; so p_d6 = 1.550,
p_ρ0 = 1.860, midpoint m = 1.705.

**Runs** (protocol of test 11: n = 64, base lr 2^-7, corpus `b92220c0111bc31b`, `run` rows; each seed's runs share its
init and batch stream):
- L = 64 at k ∈ {p_d6 ± 1, p_ρ0 ± 1, m ± 2} = {0.55, 2.55, 0.86, 2.86, −0.295, 3.705} (6 per seed).
- L = 4 at k ∈ {p4 ± 1, p4 ± 2} = {−1.14, 0.86, −2.14, 1.86} (4 per seed).
- Seeds 3200–3399 (no harness run used ≥ 823; a 20-step smoke test used 3900–3905). Stage 1: L = 64 3200–3223 (24),
  L = 4 3200–3295 (96). Stage 2: L = 64 3224–3249 (+26 → 50), L = 4 3296–3399 (+104 → 200).
- Run lists: `experiments/d6_test12_runs_stage1.txt` (528 lines, 144 at L = 64), `..._stage2.txt` (572, 156). Rows
  `results/d6_makeup/t12_*.jsonl` on `cl-d6-t12-*`. Platform: one box, recorded with its gate `state_sha` (the test 11
  gate command) before any row is read; a box whose sha differs from the others contributes no rows.

**Statistic: `slope`** (`local_slope`), per draw (2000; depths resampled on their own), on seed means F:
- secant slopes R_δ(p) = (F(p + δ) − F(p − δ)) / 2δ; ±1 arms (the owner's choice: slope noise ∝ 1/δ).
- cubic term, measured in test: b = (R_2(m) − ½(R_1(p_d6) + R_1(p_ρ0))) / 3 at L = 64, b_0 = (R_2(p4) − R_1(p4)) / 3 at
  L = 4 (a cubic's secant exceeds its derivative by F'''δ²/6).
- curvatures c, c_0: F'' at m / p4 of the cubic through each depth's seed-mean points.
- S_H = (R_1(p_H) − b) − (c / c_0)(R_1(p4) − b_0), H ∈ {d6, ρ0}: the L = 4 slope moves k*(4) to p4 − (R_1(p4) − b_0)/c_0,
  so S_H = 0 under H (to second order), S_ρ0 = +c·0.31 if d6 holds, S_d6 = −c·0.31 if ρ0 holds.
- shift estimate k̂*(64) − k̂*(4) = m − (½ΣR_1 − b)/c − p4 + (R_1(p4) − b_0)/c_0 (one Newton step), with its interval.
- Reported beside it: the same with b = b_0 = 0 (uncorrected); D6g's frozen cubic terms (b = −0.0007 ± 0.0032 at L = 64,
  +0.0010 ± 0.0013 at L = 4, seed bootstrap of its 8 seeds), which were not used: their uncertainty is 37–68 % of the
  gap signal c·0.31 and caps power at 0.19–0.44 whatever n.

**Two stages, O'Brien–Fleming (Lan–DeMets) spend of two-sided α = 0.05** at information fraction 24/50: z_1 = 2.829,
z_2 = 1.976. Each S is "0" if |S/SE| ≤ 1.96, "+" / "−" if S/SE is beyond ±z_j, else "?" (SE: the bootstrap SD).
Verdict on (S_d6, S_ρ0):
- (0, +): **"d6"**; (−, 0): **"ρ0"**; (+, +) or (−, −): **"neither"**; (−, +): **"neither (between the points)"**;
  the shift estimate locates the optimum in each case.
- (+, 0), (0, −), (+, −): "not separated (inconsistent with positive curvature)"; anything with "?" or (0, 0): "not
  separated"; c ≤ 0 or c_0 ≤ 0: "undetermined (no curvature)".
- **Stage 1** (`slope STAGE1 --points=-0.14:1.55:1.86 --z 2.829 --n-final 50 --z-final 1.976`): stop on "d6", "ρ0" or
  either "neither". **Futility** (non-binding): stop as "underpowered" if c ≤ 0 or the projected z = c·0.31 / (max SE of
  the two S × √(24/50)) is below 1.976, i.e. the observed curvature leaves stage 2 under even odds of a decision. Otherwise
  stage 2 runs once, and the final verdict is `slope ALL --points=-0.14:1.55:1.86 --z 1.976`.

**Power** (`experiments/d6_test12_power.py`: 200 simulated experiments per cell through `local_slope`, futility
included, MC SE ≤ 0.035; cubic curves with D6g-sized cubic terms). Noise model fitted to the measured σ_D at 2 and 4
bits (a per-seed random slope plus point noise; L = 64 R_2 ≈ R_1, as measured), 1.25× inflated: correct verdict
**0.95 / 0.98** (d6 / ρ0 true) at D6g's curvature c = 0.028, **0.57 / 0.72** at test 9's 0.015, where the wrong
hypothesis wins in ≤ 6 % and futility stops ≤ 6 %. Point-noise-only variant (`iid`; R_2 = R_1 / 2): 0.89 / 0.94 and
0.35 / 0.42, futility stopping 34–44 % at 0.015. L64/9000 runs: 144 at stage 1, ≤ 300 in all (test 11: 240).
- The two depths are resampled on their own, ignoring the batch streams seeds 3200–3223 share across depths
  (conservative if that covariance is positive). A stage-1 "0" uses 1.96, not a spent bound: stopping on "d6" / "ρ0"
  needs only the other S's rejection at z_1.

**Cost per line** (test 11's cloud-VM medians × 1.35 for an EPYC 7742 core): L = 64 ≈ 6600 s (p90 ~7700), L = 4 ≈ 370 s;
peak PSS 1.3 / 1.0 GB. Stage 1: 305 core-hours (~4 h on 128 cores); stage 2: 330.

**Comparison with test 11** (registered now; run when both are final):
- Verdicts map: "d6" ↔ "d6 separated from rho=0"; "ρ0" ↔ "not separated (d6 rejected, rho=0 end not)"; either
  "neither" ↔ "undetermined (d6 and rho=0 end both rejected)". **Agree** if the mapped verdicts match; a "not
  separated" / "undetermined (…)" in either gives no verdict comparison.
- Shifts: test 12's corrected shift against test 11's; **consistent** if their difference lies within 1.96·√(SE_11² +
  SE_12²).
- A disagreement is reported with both verdicts, both shifts and their difference, as (a) verdicts differ, shifts
  consistent: a threshold or power difference; or (b) shifts inconsistent: an estimator disagreement (argmin on a grid
  against a local quadratic with a measured cubic term; candidates named: curvature beyond third order, the linear
  k*(4) correction, the box). Neither test overrides the other; both stand in the findings log.
- **Platform (owner, before any test-12 row was read):** Vast.ai CPU, AMD EPYC 7K62 (one 192-core box, instance
  63140930), Python 3.13.18, torch 2.15.0+cpu; gate `state_sha` `6e2c42745d21cdf8` (test 11's box gives the same),
  corpus `b92220c0111bc31b`. Stage 1: all 528 lines at once in file order; rows on `cl-d6-t12-stage1`.

## Test 12 stage 1 executed

Rows `cl-d6-t12-stage1` (7a326dc): 528 of 528 lines, all `complete`, corpus `b92220c0111bc31b`, no duplicates; seeds
L = 64 3200–3223 (24), L = 4 3200–3295 (96). `slope … --z 2.829 --n-final 50 --z-final 1.976`:

| reading | S_d6 [95 %] (z) | S_ρ0 [95 %] (z) | shift [95 %] | b_L / b_L0 | c_L / c_L0 |
|---|---|---|---|---|---|
| corrected | −0.0002 [−0.0077, 0.0069] (−0.05) | −0.0011 [−0.0112, 0.0082] (−0.23) | +1.88 [1.48, 2.53] | −0.0017 / −0.0005 | 0.0169 / 0.0086 |
| uncorrected | −0.0009 [−0.0071, 0.0048] (−0.30) | −0.0018 [−0.0107, 0.0063] (−0.42) | +1.93 [1.60, 2.48] | 0 / 0 | same |

- Signs (0, 0): **"not separated"**. **Futility fires** (projected z = 0.0169 · 0.31 / (0.0050 · √(24/50)) = 1.51 < 1.976):
  test 12 stops as **"underpowered"**; stage 2 is not run. d6 (+1.69) and the ρ = 0 end (+2.0) both lie inside the
  shift interval.
- Why: c_L = 0.017 sits at test 9's curvature (the 0.015 scenario, planned power 0.57–0.72 before futility), not D6g's
  0.028; c_L0 = 0.0086 (planned 0.0135) doubles the L = 4 term's weight; the per-seed R_1 SD at p_ρ0 is 0.019 (planned
  0.012; 0.012 at p_d6) and the two L = 64 slopes correlate 0.35 (the noise model's shared slope implied more).

## Test 11 interim (before the final analysis)

Batch 1 complete (`cl-d6-t11-batch1`, 5675843): 1600 of 1600 rows, all `complete`, corpus `b92220c0111bc31b`, no
duplicates. `interim --se-plan 9000:64:0.1035` on the 9000-step rows (seeds and SEs only): k* SE 0.034 at L = 4 (224
seeds), 0.280 at L = 64 (48); **shift SE 0.282 > 0.1035: batch 2 runs** (`experiments/d6_test11_runs_batch2.txt`,
L = 64 seeds 348–359). The L = 64 per-seed vertex SD implied, ≈ 1.9, is ~3× the planned 0.67, so batch 2 (+12 seeds) can
bring the SE only to ≈ 0.25; the rule allows no third batch. No location, vertex or verdict was computed.

## Test 11 executed

Batch 2 (`cl-d6-t11-batch2`, 61d1bbf): 60 of 60 rows, `complete`, corpus `b92220c0111bc31b`, run on a Vast EPYC 7B12 whose
gate `state_sha` (6e2c42745d21cdf8) equals the batch-1 box's, so its rows count (the gate rule). 1660 rows in all, no
duplicates. `separation --rho-k 0 --se-plan 9000:64:0.1035,27000:64:0.263`, every vertex interior:

| cell | seeds (4 / 64) | k*(4) / k*(64) | ρ_W(k=0) (4 / 64) | shift [95 %] | d6 | ρ = 0 end | shift − d6 [95 %] | dF = F*(64) − F*(4) [95 %] |
|---|---|---|---|---|---|---|---|---|
| L64 / 9000 | 224 / 60 | −0.05 / 1.55 | 0.194 / 0.027 | +1.60 [1.33, 2.06] | +1.61 | +2.0 | −0.01 [−0.29, 0.44] | −0.090 [−0.097, −0.085] |
| L64 / 27000 | 32 / 8 | +0.13 / 2.91 | 0.157 / 0.068 | +2.78 [1.44, 3.93] | +1.07 | +2.0 | +1.70 [0.35, 2.88] | −0.173 [−0.181, −0.167] |

- **Primary (L64 / 9000): "undetermined (underpowered)".** Both intervals hold their value; shift SE 0.223 > 0.1035
  (per-seed vertex SD ≈ 1.7, planned 0.67). ρ = 1 end rejected; depth helps.
- **Second (L64 / 27000): "not separated (d6 rejected, ρ = 0 end not)".** ρ = 1 end rejected; depth helps. 8 deep
  seeds; 5 % / 6 % of the deep draws had an edge / concave vertex. k*(4, 27000) = +0.13 (forecast −0.13); ρ_W(4) = 0.157
  (forecast 0.236).
- Reported, no rule: with ρ_T read at the vertex (test 9's reading) the residuals are +0.02 [−0.24, 0.46] and
  +1.41 [0.16, 2.54].
- **Against test 12 (registered):** no verdict comparison (test 11 "undetermined (underpowered)", test 12
  "underpowered" by futility). Shifts **consistent**: +1.60 (SE 0.223) against +1.88 (SE 0.265), difference −0.28
  [−0.96, 0.40] (uncorrected test 12: −0.32 [−0.94, 0.30]).

## Test 13: powered separation at L = 64 / 27000 (pre-registered 2026-11-30, before any of its rows)

**Question:** at L = 64 against L = 4 and T = 27000 (the long-horizon cell), is the optimum shift d6's at ρ_W(k = 0) or
the ρ = 0 end's? Test 11's 8-seed cell rejected d6 (+2.78 [1.44, 3.93] against +1.07). Secondary: the horizon trend.
Protocol of test 11 (n = 64, base lr 2^-7 at L0 = 4, not retuned; corpus `b92220c0111bc31b`; plain `run` rows); the
argmin grid, which the noise finding makes the efficient design.

**Frozen from existing rows only** (tests 11 and 12 and D6g; nothing from test 13):
- ρ_W(k = 0) at 27000: L = 64 0.0675 (test 11's 8 seeds 0.0684 pooled with D6g's 8 seeds 0.0666), L = 4 0.1573 (test
  11, 32 seeds): d6 = +1.08, ρ = 0 end +2.0, gap 0.92. k*(4, 27000) = +0.13 (test 11, SE 0.12).
- Predicted k*(64) ∈ [1.21, 2.13]; test 11 measured 2.91. **Grids:** L = 64 −1…5 (7 points: ≥ 2.2 bits beyond both
  predictions and 2.1 above test 11's vertex), L = 4 −2…2 (≥ 1.87 bits beyond k*(4)). Step 1.
- **Noise** (test 11, measured): per-seed vertex SD 1.70 at L = 64 (1.71 at 9000 too), 0.67 at L = 4.

| cell | k grid | stage 1 seeds | stage 2 seeds |
|---|---|---|---|
| L = 4, 27000 | −2…2 | 4400–4463 (64) | 4464–4519 (+56 → 120) |
| L = 64, 27000 | −1…5 | 4400–4431 (32) | 4432–4459 (+28 → 60) |

Seeds 4400–4519: no harness run used them (and clear of the harness's probe generator 4242). Run lists:
`experiments/d6_test13_runs_stage1.txt` (544 lines, 224 at L = 64), `..._stage2.txt` (476, 196). Rows
`results/d6_makeup/t13_*.jsonl` on `cl-d6-t13-*`; per box the test 11 gate, a box whose `state_sha` differs from the
others' contributing no rows.

**Power** (`experiments/d6_test13_power.py`, normal model of the two-stage reading, L = 4 at twice the deep seeds): planned
at **1.25× the measured SDs** (2.12 / 0.84), final SE 0.285, power to separate (the right verdict, either truth) **0.88**;
at the measured SDs 0.96 (SE 0.228); at 1.5× 0.75 (SE 0.342). The wrong verdict in ≤ 2.5 %. (The model's futility uses the
planned SE, so it never fires there; the registered rule uses the observed one.)

**Two stages, O'Brien–Fleming (Lan–DeMets) at information fraction 32/60:** z_1 = 2.684 (α_1 = 0.00727), z_2 = 1.985
(α_2 = 0.04714). A value is held by the 95 % interval and excluded by the look's 1 − α_j interval (`separation --alpha`);
d6's prediction per draw from its seeds' k = 0 ρ_W (`--rho-k 0`), as test 11.
- **Stage 1:** `separation STAGE1 --rho-k 0 --se-plan 27000:64:0.285 --alpha 0.00727 --n-final 60 --z-final 1.985`.
  Stop on "d6 separated from rho=0", "not separated (d6 rejected, rho=0 end not)" or "undetermined (d6 and rho=0 end both
  rejected)". **Futility:** otherwise, stop as "underpowered" if the d6 / ρ = 0 gap over the shift SE projected to 60
  deep seeds is below 1.985. Otherwise stage 2 runs once ("unresolved at this look", an edge vertex, or a held pair,
  whether read "not separated" or "undetermined (underpowered)"; neither stops the study).
- **Final:** `separation ALL --rho-k 0 --se-plan 27000:64:0.285 --alpha 0.04714`, verdicts as test 11 (edge vertex
  → "undetermined (edge vertex)"; both held → "not separated" if SE ≤ 0.285, else "undetermined (underpowered)"; "unresolved
  at this look" cannot remain without a third look, and is reported as such).
- **ρ = 1 check**, **dF = F*(64) − F*(4)** ("depth helps") and the draws' edge / concave fractions, as test 11.
- **Horizon trend** (secondary): Δ = shift(27000, test 13) − shift(9000, test 11: +1.60, SE 0.223), SE √(SE_13² + 0.223²):
  "positive" / "negative" if its 95 % interval excludes 0, else "unresolved"; d6's predicted trend d6(27000, test 13's
  ρ_W) − 1.61 (test 11) "has the right sign" if it shares a resolved trend's sign.

**Cost per line**, uncontended 64-core EPYC 7B12 (batch 2's L64/9000 1.9 h at 60 concurrent; × 3.0 for 27000 steps and
× 0.069 for L = 4, both measured on test 11's box): L = 64 ≈ 20 500 s (5.7 h), L = 4 ≈ 1 400 s; peak PSS 1.3 / 1.0 GB.
Stage 1 ≈ 1 400 core-hours (≈ 22 h on 64 cores: the 224 deep lines are 3.5 waves of 5.7 h), stage 2 ≈ 1 230.

## Test 13 stage 1 executed

Rows `cl-d6-t13-stage1` (9871503): 544 of 544, all `complete`, corpus `b92220c0111bc31b`, no duplicates; four Vast Zen 2
boxes (EPYC 7702, 7452, 2× 7K62), each gate `state_sha` 6e2c42745d21cdf8, so all rows count. `separation --rho-k 0
--se-plan 27000:64:0.285 --alpha 0.00727 --n-final 60 --z-final 1.985`, both vertices interior:

| seeds (4 / 64) | k*(4) / k*(64) | ρ_W(k=0) (4 / 64) | shift [95 %] / [99.27 %] | d6 | ρ = 0 end | shift − d6 [95 %] / [99.27 %] | dF [95 %] |
|---|---|---|---|---|---|---|---|
| 64 / 32 | +0.29 / 4.00 | 0.157 / 0.063 | +3.71 [1.55, 4.74] / [1.23, 5.03] | +1.12 | +2.0 | +2.59 [0.44, 3.62] / [0.10, 3.91] | −0.173 [−0.176, −0.168] |

- **Verdict: "not separated (d6 rejected, ρ = 0 end not)"**, a stopping verdict at stage 1: the residual excludes 0 at
  the spent level, the shift holds the ρ = 0 end at 95 %. **Stage 2 is not run.** (The futility reading, z 1.40, is moot.)
- ρ = 1 end rejected; depth helps. Deep draws: 5.6 % edge, 2.9 % concave.
- **The noise was not as planned:** shift SE 0.86 (stage-1 plan ≈ 0.39); per-seed vertex SD 4.7 at L = 64, 2.0 at L = 4
  (test 11's 1.70 / 0.67). The deep seed-mean curve is a plateau from k = 2 to 5 (val 1.2414 / 1.2420 / 1.2405 /
  1.2420; k = 1: 1.2457, k = 0: 1.2558); d6's k*(64) ≈ 1.4 sits on its lower shoulder, ~0.003–0.004 nats above it.
- **Horizon trend:** Δ = +3.71 − 1.60 (test 11, 9000) = **+2.10 [0.36, 3.84], positive**; d6's predicted trend
  1.12 − 1.61 = −0.49: **the wrong sign**.

**Test 13, post-hoc note (D6h referee; no rule changed):** the deep 27000 curve is near-tied and non-convex past k = 2,
so the registered horizon-trend reading (+2.10) is not claimed as a size; the vertex-free contrast F(4) − F(2) at L = 64
is +0.0127 [0.0056, 0.0199] at 9000 (test 11) and −0.0009 [−0.0032, 0.0016] at 27000: the optimum moved right. The
registered verdict stands.

## Test 14: the 1000-step violation with the base lr tuned (pre-registered 2026-11-30, before any of its rows)

**Question (D6h, refereed):** every nonnegative-coherence equal-makeup law has −1 ≤ Δk ≤ ½ log2(L/4) + 1; the one
interval-level refutation is D6g's L = 64 / 1000 cell, Δk = −1.52 [−2.06, −1.12], measured at the fixed base lr 2^-7
while k*(4) = 2.43. Was k compensating for a mistuned base lr? No existing T = 1000 row has another base lr (only
2^-7 ± ¼ and ± 1/16 at k = 0; the pilots that chose 2^-7 were never pushed), so this needs runs.

**Phase 1, the joint vertex at L = 4, T = 1000:** log2 lr ∈ {−7, −6, −5, −4} × k ∈ {−2…4}, seeds 5200–5223 (24; fresh),
`experiments/d6_test14_runs_phase1.txt` (672 lines). `lrtune`: per lr the seed-mean k vertex and its loss, then the
vertex in log2 lr of those losses: lr*, and k*(4) at lr* (linear between the lrs' vertices). lr* is rounded to the
nearest ¼. If lr*'s vertex is at the lr grid's edge, one extension at the next lr out (−8 or −3), same seeds and k grid;
still at the edge: that edge lr is used and reported as such.

**Phase 2, the shift at lr*:** L = 4 and L = 64, T = 1000, base log2 lr = lr* at both (the engine transfers it along
depth, `param_groups`' reference depth L0), seeds 5300–5347 (48 at each depth, resampled unpaired), k grids K + {−3…3}
at L = 4 and K + {−3…4} at L = 64 (room for the ρ = 0 end and the +3 bound), K = round(k*(4) at lr*), k = 0 added if
absent (ρ_W is read there). Its run list follows mechanically from phase 1.

**Statistic:** `separation PHASE2 --rho-k 0` (2000 draws). Decision on the shift's 95 % interval, in this order:
- an edge vertex at either depth: "undetermined (edge vertex)";
- lower end above +3 (= ½ log2(64/4) + 1): "above the equal-makeup bound";
- lower end above −1: **"the violation was lr misfit"**;
- upper end below −1: **"equal makeup refuted at short horizon, base lr tuned"**;
- otherwise "unresolved". A half-width above 0.5 bit adds "imprecise" to the verdict without changing it.
- Reported, no rule: d6 at the phase-2 ρ_W(k = 0) (D6g's ρ gives +1.13) and its residual, the ρ = 1 / ρ = 0 ends, dF.

**Precision:** D6g's T = 1000 per-seed vertex SDs 0.68 (L = 4) and 0.27 (L = 64), 8 seeds each; planned at 1.5× (1.0 /
0.4): with 48 seeds the half-width is 1.96 √((1.0² + 0.4²)/48) = 0.30 bit (0.21 at the measured SDs), under the 0.5
required.

**Cost per line** (uncontended EPYC 7B12, the cloud-VM medians × 1.4 as batch 2 measured): L = 4 ≈ 60 s, L = 64 ≈ 750 s;
peak PSS 1.0 / 1.3 GB. Phase 1 ≈ 11 core-hours; phase 2 ≈ 336 × 60 s + 384 × 750 s ≈ 86 core-hours.

## Test 14 phase 1 executed

Rows `cl-d6-t14-phase1` (817d303): 672 of 672, `complete`, corpus `b92220c0111bc31b`; one Vast EPYC 7B12, gate `state_sha`
6e2c42745d21cdf8. `lrtune` (24 seeds): F* = 2.0964 / 2.1305 / 2.2304 / 2.5774 at log2 lr −7 / −6 / −5 / −4, k* =
2.75 / 2.11 / 1.25 / −2.0 (the last a concave curve). **lr* is at the grid's edge (−7)**: by the rule, one extension at
log2 lr −8, same seeds (5200–5223) and k grid (−2…4): `experiments/d6_test14_runs_phase1_ext.txt` (168 lines). lr* and K
are then read from all five lrs; still at the edge, −8 is used and reported as such.
- **Extension executed** (`cl-d6-t14-phase1-ext`, bf32af9; 168 of 168 `complete`, same box and gate): F* = 2.1792 at
  log2 lr −8, k* = 2.57. `lrtune` on all five lrs: **lr* = −6.79, interior** [−6.83, −6.74], rounded to **−6.75**;
  k*(4) at lr* = 2.62 [2.44, 2.76] (2.59 at −6.75), **K = 3**. Phase 2: `experiments/d6_test14_runs_phase2.txt` (720
  lines): L = 4 at k 0…6 (336), L = 64 at k 0…7 (384), log2 lr −6.75, seeds 5300–5347, 1000 steps.

## Test 14 executed

Rows `cl-d6-t14-phase2` (e60ef73): 720 of 720 (L = 4 336, L = 64 384), `complete`, corpus `b92220c0111bc31b`, log2 lr
−6.75, seeds 5300–5347; one Vast EPYC 7B12, gate `state_sha` 6e2c42745d21cdf8 (restarted once host-side; the 110
in-flight runs were rerun from scratch). `separation --rho-k 0`, both vertices interior (no edge or concave draws):

| seeds (4 / 64) | k*(4) / k*(64) | ρ_W(k=0) (4 / 64) | shift [95 %] | d6 | ρ = 0 end | shift − d6 [95 %] | dF [95 %] |
|---|---|---|---|---|---|---|---|
| 48 / 48 | 2.25 / 0.96 | 0.119 / 0.050 | −1.28 [−1.54, −1.10] | +1.19 | +2.0 | −2.47 [−2.74, −2.29] | +0.030 [+0.021, +0.040] |

- **Verdict (the rule, in order): "equal makeup refuted at short horizon, base lr tuned"**: no edge vertex; the lower
  end is not above +3 or −1; the upper end (−1.10) is below −1. Half-width 0.22 bit (≤ 0.5). The violation is not a
  base-lr misfit (D6g at 2^-7: −1.52 [−2.06, −1.12]); the upper end clears −1 by 0.10 bit.
- Reported, no rule: d6 at the phase-2 ρ_W is +1.19, residual −2.47; the ρ = 0 and ρ = 1 ends are both excluded
  (`separation`'s generic reading, "both rejected"). **Depth does not help** (dF +0.030): at 1000 steps L = 64 trains
  worse than L = 4, so the refutation holds in the undertrained regime.

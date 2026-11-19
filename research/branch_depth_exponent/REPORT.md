# The depth exponent of the branch-output factor: Block AttnRes and pre-norm, pre-registered

Pre-registered in `PREREGISTRATION.md` (commit `06ffb21`, pushed before any measurement run; only the pilot it records
ran earlier). Engine at `958e2b5`, unchanged. CPU only: 210 measurement runs, 13.1 CPU-hours of training, plus ≈ 1.0 for
the pilot (28 runs). No run diverged. Reproduce: `scan.py OUT`, then `analyze.py OUT --raw`.

## Short answer

| model | engine predicts | CompleteP (α = 1) predicts | measured (val, pre-registered) | measured (test) | verdict |
|---|---|---|---|---|---|
| Block AttnRes | 0 | −1 (by analogy) | **−0.74 ± 0.06** | −0.75 ± 0.06 | engine **fails**; CompleteP **fails** |
| pre-norm | −1 | −1 | **−0.66 ± 0.12** | −0.95 ± 0.17 | engine = CompleteP **fails** on val (2.7 SE); flagged: L = 4 surface flat, test passes |
| pre-norm control (declared −2) | (−1) | (−1) | −0.57 ± 0.11 | −0.56 ± 0.09 | declared −2 **fails** (as required); recovers the engine arm's exponent |

Exponent of L in the wo / w2 init and lr factor (init and lr together); ± is the OLS SE over 12 per-(L, seed) optima.

- **The test can fail, and it does.** The control arm planted a wrong exponent (−2) on pre-norm. Its declared value is
  rejected by 13 SE. Its measured exponent (−0.57 ± 0.11) agrees with the pre-norm engine arm's (−0.66 ± 0.12), on
  independent seeds. Its L = 32 optimum sat 3 octaves from the grid's starting centre, and the edge-growth rule found it.
- **Block AttnRes: the branch-output factor needs L^-0.74, not the engine's L^0.** The post-hoc reading (≤ −⅓) is
  confirmed and sharpened. The L = 4 surface is clearly curved (+0.073 / +0.079 nats 2 octaves either side, SE ≤ 0.013).
  CompleteP's −1 is also rejected (4.6 SE), but it is much closer. In loss terms, a constant tuned at L = 4 (k* = +1.9)
  transferred to L = 32:
  - by the engine's rule, it lands at k = +2: val 1.905 against the best 1.79, which loses 0.11 nats;
  - by CompleteP's, it lands at k = −1: 1.796, which loses ≈ 0.003.
- **Pre-norm: fails on val, with the pre-registered flag.** On val (the pre-registered selector), −0.66 ± 0.12 fails
  −1 at 2.7 SE. Reported alongside, as pre-registered:
  - the engine arm's L = 4 surface fails the not-flat check;
  - its test fit passes (−0.95 ± 0.17).

  Supporting evidence: the control arm, on independent seeds and with a curved L = 4 surface, measures −0.57 ± 0.11
  on val and −0.56 ± 0.09 on test. Post hoc, the cost is small: at L = 32, k = −1 (the rule's point) is the grid argmin.
- **Assumptions (step 4).** For AttnRes, the three stated assumptions were measured directly:
  - `uncorrelated depth sources` holds as stated (at init).
  - `query update as a readout` holds for the reads on average. The widest reads concentrate with depth: at
    k = +2, n_eff/n of the final read goes as L^-0.16; at each L's near-optimal k, as L^-0.09. This has the right
    sign but explains at most ≈ 0.16 of the 0.74.
  - `depth coherence policy` holds at init (HORTH). Its coherent sum over blocks fails: the blocks' changes add as
    L^-0.18 ± 0.07 less than coherently. That is the wrong sign to explain a falling optimum.

  **None of the three accounts for the departure, at the pre-registered k = +2 or at each L's near-optimal k. About
  −0.6 of the exponent is unexplained by the stated assumptions: an open engine question, not a bug found.** On pre-norm, the coherent sum's failure (L^-0.32 ± 0.02) matches the
  size and sign of the (unconfirmed) departure from α = 1.
- No engine bug found (no code path disagrees with the derivation's own outputs; the disagreement is with the depth
  scaling the derivation predicts).

## Setup (as pre-registered)

The models, data and optimizer are those of `research/attnres_depth`: width 64, one layer per block, Adam (0.9, 0.99),
ε 1e-8, batch 32 × 64, 400 steps, 5% warmup + cosine. Base lr is fixed per model at the engine's tuned L = 4 optimum
(attnres 2^-8, prenorm 2^-5.5). Over the engine's own coefficients, wo / w2 init std and lr are multiplied by
2^(k + δ log2(L/4)), with k on an octave grid. The grids started 5 wide and grew past edge minima: attnres L = 16 and 32
grew down to −2, the control at L = 16 and 32 up to +3 and +5. Seeds were fresh (10–12; control 20–22), because the
post-hoc scan's seeds 0–2 would reproduce its runs bit for bit.

## Pilot (recorded in the pre-registration)

The post-hoc scan's L = 4 "plateau" was its grid stopping at k = +3. At 400 steps the AttnRes L = 4 surface rises
0.04 nats at +4 and +5. At 1000 steps it is flatter (+5 within 0.008 of the minimum) and costs 2.5×. So: 400 steps.
The pre-registered run confirms the L = 4 surface is not flat for AttnRes (table below).

## Results

### Exponents

See the short-answer table and the raw `analyze.py` output below. Per-seed slopes:
- attnres −0.77, −0.77, −0.68;
- prenorm +0.16, +0.25, +0.62 (around −1);
- control +1.69, +1.41, +1.19 (around −2).

The seed-mean-curve slopes agree: −0.76, +0.22 and +1.43.

Per-depth seed-mean optima k*: attnres +1.90, +1.02, +0.35, −0.43 at L = 4, 8, 16, 32. That is a near-straight line of
slope −0.76 per doubling, with no sign of levelling off by L = 32.

### Pass criterion applied

| model | arm | vs engine | vs CompleteP | vs own declared | SE ≤ ¼ |
|---|---|---|---|---|---|
| attnres | engine | fail (13 SE) | fail (4.6 SE) | fail | yes |
| prenorm | engine | fail (2.7 SE; test: pass) | fail (same) | fail | yes |
| prenorm | control δ = −1 | fail | fail | fail (13 SE) | yes |

The control requirements:
- **(a)** Its measured exponent agrees with the engine arm's. The difference is +0.09 against a combined SE of 0.16.
- **(b)** Its declared −2 fails.

Both hold, so the measurement can detect a wrong exponent, and a verdict is drawn.

### L = 4 not-flat check

- attnres passes.
- The prenorm engine arm is **flat** by the pre-registered criterion. Its vertex is convex and inside the window,
  but the rises are not significant: +0.033 ± 0.020 at −3 and +0.020 ± 0.023 at +1.
  Its per-seed L = 4 optima spread from −0.70 to −1.95, and the test fit of one seed is concave. This is why the
  prenorm val and test exponents differ.
- The control's L = 4 cell has the same parameterization on other seeds, and it is not flat.

## The stated assumptions, measured (AttnRes; probes at k = +2, the L = 4 optimum, seed means)

| assumption | pre-registered probe and criterion | measured | holds? |
|---|---|---|---|
| `uncorrelated depth sources` (at init) | mean pairwise source cosine, \|cos\| ≤ 0.05 at step 0 | −0.005, 0.005, −0.001, 0.003 at L = 4..32 | **holds** (as stated, at init) |
| `query update as a readout` (reads stay spread) | n_eff/n ≥ ½ at the end, log-log slope in L ≥ −0.1 | mean over reads 0.89–0.90, slope +0.007; **final read** 0.94 → 0.67, slope −0.16 ± 0.03; lowest read 0.75 → 0.55, −0.15. At k*(L): mean −0.011, final read −0.09, lowest read −0.12 | **holds on average, fails for the widest reads** |
| `depth coherence policy`, HORTH | write–input cosine at step 0, \|cos\| ≤ 0.1 | 0.003–0.013 | **holds** |
| `depth coherence policy`, coherent sum over blocks | \|Σ Δw_b\| / Σ \|Δw_b\| slope in L within ±0.1 | 0.60, 0.47, 0.40, 0.42: slope −0.18 ± 0.07 (at k*(L): −0.20 ± 0.03) | **fails** |

Probes are pre-registered at k = +2 for every L. Since the optimum moves to k ≈ −0.4 at L = 32, they are also reported
at each L's seed-mean optimum rounded (k*(L) = +2, +1, 0, 0), from runs already in the scan. The conclusions are the
same.

Attribution (the pre-registered rule: a failing probe whose depth trend has the departure's sign):
- **Coherent sum.** Changes summing *less* coherently with depth mean a deep model's branch updates move the read
  less than counted. That would raise the optimal factor with L. The optimum falls instead, so this failure cannot
  explain the departure. Corrected for it, the unexplained part grows to ≈ −0.9.
- **Concentrating widest reads.** A source read with weight 1/n_eff rather than 1/n is read (n/n_eff) more strongly:
  ≈ 1.07× at L = 4 and 1.5× at L = 32, an exponent of ≈ −0.16. This is the right sign, but only about a fifth of the size,
  and it holds only for the reads with the most sources. Averaged over all reads, the weights stay as spread at L = 32
  as at L = 4.
- **Outside the stated scope.** In training the sources correlate, and more so with depth:
  - mean source cosine peaks at 0.17, 0.25, 0.31, 0.40 at L = 4, 8, 16, 32;
  - at the end it is 0.03, 0.06, 0.08, 0.11 (slope +0.58);
  - the reads' RMS over their sources' falls as L^-0.32 at init (≈ the uncorrelated n^-½) but only as L^-0.13 at the
    end;
  - at k*(L), end-of-run cosine goes as L^+0.74 and read RMS as L^-0.10.

  `uncorrelated depth sources` is stated for init only, so this is not a failure of the assumption as stated. It is
  the largest depth trend among the probes, and the obvious candidate for the unexplained −0.6: how the read's scale and
  its change are counted once the sources are correlated. It is untested: confirming it needs a derivation, not a fit.
- **Consistency check.** At fixed k the final hidden state's relative change is insensitive to k on AttnRes
  (d log2 / dk ≈ ±0.03), so it cannot test the exponent there.

Pre-norm (the departure from α = 1 is on val only):
- HORTH holds: write–input cosine ≤ 0.012 at step 0.
- The coherent sum fails: sum ratio 0.60 → 0.31, slope −0.32 ± 0.02.
- That failure has the departure's sign, and its size matches: +0.32, against +0.34 ± 0.12 (engine arm) and
  +0.43 ± 0.11 (control).
- The consistency check agrees. The final change falls as L^-0.31 at fixed k, and its sensitivity to k is
  0.57–0.89 / octave. Restoring a depth-flat change takes Δk ≈ 0.31 / 0.7 per doubling, so the implied exponent is
  ≈ −1 + 0.45 ≈ −0.55.

So if pre-norm departs from α = 1 at this size, the reason is that the blocks' changes do not sum fully coherently: the
`depth coherence policy`'s coherent-sum reading. CompleteP's α ∈ [½, 1] family covers this case.

## Caveats

- One width (64), 400 steps, base lr tuned at L = 4 with k = 0 only (the k–lr surface is not scanned jointly).
- Probes are pre-registered at k = +2 for every L. The k*(L) rows use one rounded k per L, not the exact optimum.
- The model replaces KDA / MLA / LatentMoE by attention + dense MLP, one layer per block (as `attnres_depth`).
- The fit assumes k* linear in log2 L. AttnRes shows no curvature over L = 4..32, but asymptotic behaviour is not
  measured.

## Raw: `analyze.py OUT --raw`

```

### branch-output depth exponent (val)

| model | arm | declared | slope of k* | SE | measured exponent | engine | CompleteP | vs engine | vs CompleteP | vs declared | seed-mean-curve slope | per-seed slopes |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| attnres | engine | +0 | -0.740 | 0.056 | -0.740 | +0 | -1 | fail | fail | fail | -0.764 | -0.77 -0.77 -0.68 |
| prenorm | engine | -1 | +0.341 | 0.124 | -0.659 | -1 | -1 | fail | fail | fail | +0.219 | +0.16 +0.25 +0.62 |
| prenorm | control (engine -1) | -2 | +1.430 | 0.107 | -0.570 | -1 | -1 | fail | fail | fail | +1.428 | +1.69 +1.41 +1.19 |

per-depth optima k* (seed-mean curve; per-seed):
  attnres delta=+0 L=4: +1.90; +1.93 +1.76 +1.78
  attnres delta=+0 L=8: +1.02; +0.90 +1.39 +0.67
  attnres delta=+0 L=16: +0.35; +0.21 +0.47 +0.68
  attnres delta=+0 L=32: -0.43; -0.42 -0.49 -0.48
  prenorm delta=+0 L=4: -0.78; -0.70 -1.02 -1.95
  prenorm delta=+0 L=8: -1.18; -0.33 -1.15 -1.67
  prenorm delta=+0 L=16: -0.21; -0.26 -0.08 -0.38
  prenorm delta=+0 L=32: -0.37; -0.20 -0.56 -0.31
  prenorm delta=-1 L=4: -1.30; -1.77 -1.25 -1.17
  prenorm delta=-1 L=8: -0.02; -0.24 +0.15 +1.00
  prenorm delta=-1 L=16: +1.51; +1.48 +2.06 +1.18
  prenorm delta=-1 L=32: +2.95; +3.29 +2.82 +2.73
  prenorm delta=-1 flagged per-seed fits: L8s22:clamped

### branch-output depth exponent (test)

| model | arm | declared | slope of k* | SE | measured exponent | engine | CompleteP | vs engine | vs CompleteP | vs declared | seed-mean-curve slope | per-seed slopes |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| attnres | engine | +0 | -0.745 | 0.061 | -0.745 | +0 | -1 | fail | fail | fail | -0.781 | -0.85 -0.77 -0.62 |
| prenorm | engine | -1 | +0.054 | 0.168 | -0.946 | -1 | -1 | pass | pass | pass | +0.159 | +0.15 +0.24 -0.23 |
| prenorm | control (engine -1) | -2 | +1.437 | 0.088 | -0.563 | -1 | -1 | fail | fail | fail | +1.456 | +1.64 +1.43 +1.24 |

per-depth optima k* (seed-mean curve; per-seed):
  attnres delta=+0 L=4: +1.97; +2.05 +1.86 +1.74
  attnres delta=+0 L=8: +1.27; +1.29 +1.62 +0.84
  attnres delta=+0 L=16: +0.39; +0.20 +0.69 +0.61
  attnres delta=+0 L=32: -0.34; -0.40 -0.40 -0.25
  prenorm delta=+0 L=4: -0.46; -0.54 -0.77 +1.00
  prenorm delta=+0 L=8: -1.04; -0.41 -1.05 -1.55
  prenorm delta=+0 L=16: -0.17; -0.35 +0.07 -0.18
  prenorm delta=+0 L=32: -0.22; -0.07 -0.33 -0.21
  prenorm delta=+0 flagged per-seed fits: L4s12:concave
  prenorm delta=-1 L=4: -1.27; -1.48 -1.32 -1.10
  prenorm delta=-1 L=8: -0.04; -0.26 +0.08 +1.00
  prenorm delta=-1 L=16: +1.53; +1.60 +1.64 +1.38
  prenorm delta=-1 L=32: +3.06; +3.37 +2.94 +2.89
  prenorm delta=-1 flagged per-seed fits: L8s22:concave

### L = 4 not-flat check (val rise 2 octaves from the argmin, mean ± SE over seeds)

attnres delta=+0: argmin +2, vertex +1.90; k=+0: 0.0733 ± 0.0023; k=+4: 0.0791 ± 0.0129 -> not flat
prenorm delta=+0: argmin -1, vertex -0.78; k=-3: 0.0327 ± 0.0204; k=+1: 0.0198 ± 0.0232 -> flat
prenorm delta=-1: argmin -1, vertex -1.30; k=-3: 0.0451 ± 0.0104; k=+1: 0.0618 ± 0.0179 -> not flat

### assumption probes (engine arms, k = the L = 4 centre; seed means; reads with n >= 2)

| model | L | k | step | n_eff/n (all reads) | n x max weight | n x newest | source cos | read/source RMS | final read n_eff/n | final read cos | write coherence (sum ratio) | pair cos of block changes | write-input cos | final change |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| attnres | 4 | +2 | 0 | 1.000 | 1.00 | 1.00 | -0.005 | 0.563 | 1.000 | 0.001 | nan | nan | 0.003 | 0.000 |
| attnres | 4 | +2 | 20 | 0.946 | 1.38 | 0.82 | 0.168 | 0.692 | 0.984 | 0.296 | 0.802 | 0.502 | 0.410 | 5.642 |
| attnres | 4 | +2 | 40 | 0.834 | 1.76 | 0.57 | 0.156 | 0.666 | 0.904 | 0.250 | 0.742 | 0.420 | 0.363 | 6.061 |
| attnres | 4 | +2 | 100 | 0.845 | 1.72 | 0.61 | 0.123 | 0.646 | 0.921 | 0.206 | 0.696 | 0.317 | 0.308 | 5.311 |
| attnres | 4 | +2 | 200 | 0.879 | 1.60 | 0.81 | 0.062 | 0.621 | 0.942 | 0.128 | 0.631 | 0.199 | 0.198 | 4.013 |
| attnres | 4 | +2 | 400 | 0.892 | 1.55 | 0.93 | 0.032 | 0.602 | 0.938 | 0.086 | 0.599 | 0.141 | 0.141 | 3.470 |
| attnres | 8 | +2 | 0 | 1.000 | 1.00 | 1.00 | 0.005 | 0.474 | 1.000 | 0.005 | nan | nan | 0.013 | 0.000 |
| attnres | 8 | +2 | 20 | 0.976 | 1.29 | 0.90 | 0.245 | 0.690 | 0.989 | 0.372 | 0.753 | 0.473 | 0.530 | 6.474 |
| attnres | 8 | +2 | 40 | 0.900 | 1.65 | 0.70 | 0.226 | 0.679 | 0.883 | 0.309 | 0.679 | 0.383 | 0.460 | 5.627 |
| attnres | 8 | +2 | 100 | 0.874 | 1.75 | 0.68 | 0.164 | 0.644 | 0.845 | 0.243 | 0.606 | 0.277 | 0.361 | 4.778 |
| attnres | 8 | +2 | 200 | 0.883 | 1.71 | 0.81 | 0.096 | 0.587 | 0.869 | 0.142 | 0.516 | 0.159 | 0.236 | 3.996 |
| attnres | 8 | +2 | 400 | 0.882 | 1.73 | 0.91 | 0.061 | 0.553 | 0.879 | 0.092 | 0.468 | 0.103 | 0.166 | 3.406 |
| attnres | 16 | +2 | 0 | 1.000 | 1.00 | 1.00 | -0.001 | 0.372 | 1.000 | 0.004 | nan | nan | 0.009 | 0.000 |
| attnres | 16 | +2 | 20 | 0.989 | 1.21 | 0.96 | 0.308 | 0.689 | 0.992 | 0.411 | 0.715 | 0.436 | 0.592 | 7.967 |
| attnres | 16 | +2 | 40 | 0.960 | 1.41 | 0.86 | 0.291 | 0.668 | 0.890 | 0.362 | 0.650 | 0.369 | 0.539 | 6.459 |
| attnres | 16 | +2 | 100 | 0.924 | 1.64 | 0.81 | 0.224 | 0.620 | 0.804 | 0.295 | 0.583 | 0.285 | 0.451 | 5.838 |
| attnres | 16 | +2 | 200 | 0.902 | 1.81 | 0.92 | 0.123 | 0.538 | 0.775 | 0.168 | 0.457 | 0.154 | 0.291 | 4.574 |
| attnres | 16 | +2 | 400 | 0.896 | 1.84 | 0.98 | 0.083 | 0.497 | 0.815 | 0.110 | 0.396 | 0.098 | 0.209 | 3.683 |
| attnres | 32 | +2 | 0 | 1.000 | 1.00 | 1.00 | 0.003 | 0.292 | 1.000 | 0.001 | nan | nan | 0.006 | 0.000 |
| attnres | 32 | +2 | 20 | 0.994 | 1.19 | 0.97 | 0.342 | 0.673 | 0.995 | 0.431 | 0.675 | 0.411 | 0.624 | 9.103 |
| attnres | 32 | +2 | 40 | 0.977 | 1.36 | 0.91 | 0.403 | 0.711 | 0.957 | 0.469 | 0.699 | 0.463 | 0.654 | 11.802 |
| attnres | 32 | +2 | 100 | 0.921 | 1.87 | 0.82 | 0.285 | 0.620 | 0.724 | 0.384 | 0.610 | 0.354 | 0.543 | 7.878 |
| attnres | 32 | +2 | 200 | 0.911 | 1.92 | 0.88 | 0.160 | 0.511 | 0.664 | 0.252 | 0.493 | 0.214 | 0.400 | 5.449 |
| attnres | 32 | +2 | 400 | 0.903 | 1.99 | 0.94 | 0.108 | 0.458 | 0.668 | 0.176 | 0.422 | 0.143 | 0.313 | 4.474 |
| prenorm | 4 | -1 | 0 | nan | nan | nan | nan | nan | nan | nan | nan | nan | -0.012 | 0.000 |
| prenorm | 4 | -1 | 20 | nan | nan | nan | nan | nan | nan | nan | 0.842 | 0.485 | 0.422 | 8.256 |
| prenorm | 4 | -1 | 40 | nan | nan | nan | nan | nan | nan | nan | 0.830 | 0.419 | 0.415 | 13.102 |
| prenorm | 4 | -1 | 100 | nan | nan | nan | nan | nan | nan | nan | 0.749 | 0.326 | 0.362 | 8.328 |
| prenorm | 4 | -1 | 200 | nan | nan | nan | nan | nan | nan | nan | 0.655 | 0.173 | 0.253 | 5.879 |
| prenorm | 4 | -1 | 400 | nan | nan | nan | nan | nan | nan | nan | 0.600 | 0.109 | 0.168 | 4.617 |
| prenorm | 8 | -1 | 0 | nan | nan | nan | nan | nan | nan | nan | nan | nan | 0.000 | 0.000 |
| prenorm | 8 | -1 | 20 | nan | nan | nan | nan | nan | nan | nan | 0.786 | 0.590 | 0.563 | 6.676 |
| prenorm | 8 | -1 | 40 | nan | nan | nan | nan | nan | nan | nan | 0.745 | 0.475 | 0.469 | 11.260 |
| prenorm | 8 | -1 | 100 | nan | nan | nan | nan | nan | nan | nan | 0.634 | 0.308 | 0.349 | 5.616 |
| prenorm | 8 | -1 | 200 | nan | nan | nan | nan | nan | nan | nan | 0.519 | 0.143 | 0.219 | 4.031 |
| prenorm | 8 | -1 | 400 | nan | nan | nan | nan | nan | nan | nan | 0.467 | 0.092 | 0.145 | 3.463 |
| prenorm | 16 | -1 | 0 | nan | nan | nan | nan | nan | nan | nan | nan | nan | 0.003 | 0.000 |
| prenorm | 16 | -1 | 20 | nan | nan | nan | nan | nan | nan | nan | 0.794 | 0.623 | 0.595 | 5.402 |
| prenorm | 16 | -1 | 40 | nan | nan | nan | nan | nan | nan | nan | 0.781 | 0.582 | 0.561 | 10.352 |
| prenorm | 16 | -1 | 100 | nan | nan | nan | nan | nan | nan | nan | 0.581 | 0.326 | 0.372 | 4.568 |
| prenorm | 16 | -1 | 200 | nan | nan | nan | nan | nan | nan | nan | 0.427 | 0.120 | 0.204 | 3.352 |
| prenorm | 16 | -1 | 400 | nan | nan | nan | nan | nan | nan | nan | 0.370 | 0.074 | 0.126 | 2.845 |
| prenorm | 32 | -1 | 0 | nan | nan | nan | nan | nan | nan | nan | nan | nan | 0.005 | 0.000 |
| prenorm | 32 | -1 | 20 | nan | nan | nan | nan | nan | nan | nan | 0.794 | 0.665 | 0.656 | 4.951 |
| prenorm | 32 | -1 | 40 | nan | nan | nan | nan | nan | nan | nan | 0.689 | 0.572 | 0.573 | 5.569 |
| prenorm | 32 | -1 | 100 | nan | nan | nan | nan | nan | nan | nan | 0.517 | 0.283 | 0.362 | 3.352 |
| prenorm | 32 | -1 | 200 | nan | nan | nan | nan | nan | nan | nan | 0.362 | 0.106 | 0.197 | 2.751 |
| prenorm | 32 | -1 | 400 | nan | nan | nan | nan | nan | nan | nan | 0.310 | 0.067 | 0.123 | 2.395 |

### end-of-training probe slopes in L (log2-log2 OLS over L = 4..32; values per L)

attnres k=+2 write sum ratio (end): 0.599 0.468 0.396 0.422; slope -0.175 ± 0.072
attnres k=+2 final change (end): 3.470 3.406 3.683 4.474; slope +0.121 ± 0.049
attnres k=+2 n_eff/n, mean over reads (init): 1.000 1.000 1.000 1.000; slope +0.000 ± 0.000
attnres k=+2 n_eff/n, mean over reads (end): 0.892 0.882 0.896 0.903; slope +0.007 ± 0.005
attnres k=+2 n_eff/n, lowest read (init): 1.000 1.000 1.000 1.000; slope -0.000 ± 0.000
attnres k=+2 n_eff/n, lowest read (end): 0.750 0.702 0.628 0.553; slope -0.148 ± 0.014
attnres k=+2 n_eff/n, final read (init): 1.000 1.000 1.000 1.000; slope -0.000 ± 0.000
attnres k=+2 n_eff/n, final read (end): 0.938 0.879 0.815 0.668; slope -0.158 ± 0.033
attnres k=+2 source cos, mean over reads (init): -0.005 0.005 -0.001 0.003
attnres k=+2 source cos, mean over reads (end): 0.032 0.061 0.083 0.108; slope +0.575 ± 0.092
attnres k=+2 read/source RMS, mean over reads (init): 0.563 0.474 0.372 0.292; slope -0.320 ± 0.018
attnres k=+2 read/source RMS, mean over reads (end): 0.602 0.553 0.497 0.458; slope -0.134 ± 0.005
attnres k=k*(L) (+2 +1 +0 +0) write sum ratio (end): 0.599 0.491 0.428 0.398; slope -0.197 ± 0.029
attnres k=k*(L) (+2 +1 +0 +0) final change (end): 3.470 3.605 4.127 4.921; slope +0.171 ± 0.032
attnres k=k*(L) (+2 +1 +0 +0) n_eff/n, mean over reads (init): 1.000 1.000 1.000 1.000; slope +0.000 ± 0.000
attnres k=k*(L) (+2 +1 +0 +0) n_eff/n, mean over reads (end): 0.892 0.890 0.868 0.876; slope -0.011 ± 0.006
attnres k=k*(L) (+2 +1 +0 +0) n_eff/n, lowest read (init): 1.000 1.000 1.000 1.000; slope -0.000 ± 0.000
attnres k=k*(L) (+2 +1 +0 +0) n_eff/n, lowest read (end): 0.750 0.713 0.612 0.602; slope -0.117 ± 0.025
attnres k=k*(L) (+2 +1 +0 +0) n_eff/n, final read (init): 1.000 1.000 1.000 1.000; slope -0.000 ± 0.000
attnres k=k*(L) (+2 +1 +0 +0) n_eff/n, final read (end): 0.938 0.877 0.823 0.775; slope -0.092 ± 0.001
attnres k=k*(L) (+2 +1 +0 +0) source cos, mean over reads (init): -0.005 0.000 0.001 0.004
attnres k=k*(L) (+2 +1 +0 +0) source cos, mean over reads (end): 0.032 0.079 0.128 0.150; slope +0.740 ± 0.173
attnres k=k*(L) (+2 +1 +0 +0) read/source RMS, mean over reads (init): 0.563 0.507 0.483 0.367; slope -0.193 ± 0.048
attnres k=k*(L) (+2 +1 +0 +0) read/source RMS, mean over reads (end): 0.602 0.557 0.519 0.485; slope -0.104 ± 0.002
attnres L=4: d log2(final change) / dk = -0.035
attnres L=8: d log2(final change) / dk = -0.040
attnres L=16: d log2(final change) / dk = +0.024
attnres L=32: d log2(final change) / dk = +0.023
prenorm k=-1 write sum ratio (end): 0.600 0.467 0.370 0.310; slope -0.320 ± 0.017
prenorm k=-1 final change (end): 4.617 3.463 2.845 2.395; slope -0.313 ± 0.027
prenorm k=k*(L) (-1 -1 +0 +0) write sum ratio (end): 0.600 0.467 0.388 0.321; slope -0.297 ± 0.016
prenorm k=k*(L) (-1 -1 +0 +0) final change (end): 4.617 3.463 5.060 3.987; slope -0.009 ± 0.132
prenorm L=4: d log2(final change) / dk = +0.889
prenorm L=8: d log2(final change) / dk = +0.760
prenorm L=16: d log2(final change) / dk = +0.647
prenorm L=32: d log2(final change) / dk = +0.573

### raw (seed-mean val / test per k)

attnres delta=+0 L=4: +0:2.0845/2.0333  +1:2.0249/1.9747  +2:2.0113/1.9534  +3:2.0508/1.9942  +4:2.0904/2.0292
attnres delta=+0 L=8: +0:1.9436/1.8983  +1:1.9261/1.8762  +2:1.9246/1.8698  +3:1.9913/1.9301  +4:2.0115/1.9540
attnres delta=+0 L=16: -2:1.9706/1.9211  -1:1.8968/1.8471  +0:1.8430/1.7984  +1:1.8663/1.8144  +2:1.9088/1.8559  +3:1.9411/1.8798  +4:1.9743/1.9141
attnres delta=+0 L=32: -2:1.8449/1.8043  -1:1.7963/1.7523  +0:1.7932/1.7426  +1:1.8432/1.7944  +2:1.9047/1.8502  +3:1.9348/1.8775  +4:1.9721/1.9095
prenorm delta=+0 L=4: -3:2.0323/1.9828  -2:2.0113/1.9595  -1:1.9996/1.9497  +0:2.0114/1.9563  +1:2.0194/1.9584
prenorm delta=+0 L=8: -3:1.9724/1.9298  -2:1.9293/1.8817  -1:1.9264/1.8763  +0:1.9706/1.9150  +1:1.9682/1.9172
prenorm delta=+0 L=16: -3:1.9449/1.9018  -2:1.8961/1.8517  -1:1.8571/1.8136  +0:1.8642/1.8151  +1:1.8713/1.8250
prenorm delta=+0 L=32: -3:1.8966/1.8467  -2:1.8356/1.7915  -1:1.8114/1.7652  +0:1.8197/1.7710  +1:1.8280/1.7741
prenorm delta=-1 L=4: -3:2.0254/1.9779  -2:1.9953/1.9404  -1:1.9804/1.9279  +0:2.0273/1.9780  +1:2.0422/1.9904
prenorm delta=-1 L=8: -3:2.0397/1.9870  -2:1.9860/1.9296  -1:1.9362/1.8788  +0:1.8994/1.8502  +1:1.9320/1.8784
prenorm delta=-1 L=16: -3:2.0585/2.0197  -2:1.9838/1.9383  -1:1.9204/1.8745  +0:1.8651/1.8162  +1:1.8493/1.7930  +2:1.8426/1.7922  +3:1.8665/1.8145
prenorm delta=-1 L=32: -3:2.1049/2.0599  -2:2.0283/1.9827  -1:1.9628/1.9139  +0:1.8964/1.8457  +1:1.8427/1.7959  +2:1.8116/1.7628  +3:1.7970/1.7479  +4:1.8175/1.7658  +5:1.8454/1.7881

```

<details><summary>Every run</summary>

```
### every run (model delta L lr k seed val test train-last-50 secs status)

attnres delta=+0 L=4 lr=2^-8.0 k=+0 seed=10 val=2.0775 test=2.0273 train50=2.0434 61.6s complete
attnres delta=+0 L=4 lr=2^-8.0 k=+0 seed=11 val=2.0773 test=2.0299 train50=2.0261 62.8s complete
attnres delta=+0 L=4 lr=2^-8.0 k=+0 seed=12 val=2.0988 test=2.0427 train50=2.0381 59.8s complete
attnres delta=+0 L=4 lr=2^-8.0 k=+1 seed=10 val=2.0225 test=1.9772 train50=1.9866 62.5s complete
attnres delta=+0 L=4 lr=2^-8.0 k=+1 seed=11 val=2.0409 test=1.9950 train50=1.9908 61.3s complete
attnres delta=+0 L=4 lr=2^-8.0 k=+1 seed=12 val=2.0113 test=1.9519 train50=1.9410 60.6s complete
attnres delta=+0 L=4 lr=2^-8.0 k=+2 seed=10 val=2.0083 test=1.9515 train50=1.9670 60.8s complete
attnres delta=+0 L=4 lr=2^-8.0 k=+2 seed=11 val=2.0000 test=1.9439 train50=1.9467 61.3s complete
attnres delta=+0 L=4 lr=2^-8.0 k=+2 seed=12 val=2.0255 test=1.9648 train50=1.9561 63.0s complete
attnres delta=+0 L=4 lr=2^-8.0 k=+3 seed=10 val=2.0361 test=1.9715 train50=1.9811 64.1s complete
attnres delta=+0 L=4 lr=2^-8.0 k=+3 seed=11 val=2.0722 test=2.0191 train50=2.0225 62.7s complete
attnres delta=+0 L=4 lr=2^-8.0 k=+3 seed=12 val=2.0442 test=1.9919 train50=1.9862 60.6s complete
attnres delta=+0 L=4 lr=2^-8.0 k=+4 seed=10 val=2.0833 test=2.0215 train50=2.0345 61.2s complete
attnres delta=+0 L=4 lr=2^-8.0 k=+4 seed=11 val=2.1033 test=2.0429 train50=2.0552 59.7s complete
attnres delta=+0 L=4 lr=2^-8.0 k=+4 seed=12 val=2.0847 test=2.0231 train50=2.0187 58.2s complete
attnres delta=+0 L=8 lr=2^-8.0 k=+0 seed=10 val=1.9460 test=1.8986 train50=1.9092 109.8s complete
attnres delta=+0 L=8 lr=2^-8.0 k=+0 seed=11 val=1.9520 test=1.9124 train50=1.9054 110.0s complete
attnres delta=+0 L=8 lr=2^-8.0 k=+0 seed=12 val=1.9327 test=1.8840 train50=1.8731 112.3s complete
attnres delta=+0 L=8 lr=2^-8.0 k=+1 seed=10 val=1.9424 test=1.8913 train50=1.8941 111.8s complete
attnres delta=+0 L=8 lr=2^-8.0 k=+1 seed=11 val=1.9314 test=1.8820 train50=1.8772 112.4s complete
attnres delta=+0 L=8 lr=2^-8.0 k=+1 seed=12 val=1.9046 test=1.8554 train50=1.8454 115.1s complete
attnres delta=+0 L=8 lr=2^-8.0 k=+2 seed=10 val=1.9357 test=1.8813 train50=1.8833 113.4s complete
attnres delta=+0 L=8 lr=2^-8.0 k=+2 seed=11 val=1.9343 test=1.8756 train50=1.8817 114.3s complete
attnres delta=+0 L=8 lr=2^-8.0 k=+2 seed=12 val=1.9039 test=1.8525 train50=1.8481 114.0s complete
attnres delta=+0 L=8 lr=2^-8.0 k=+3 seed=10 val=1.9782 test=1.9161 train50=1.9241 114.5s complete
attnres delta=+0 L=8 lr=2^-8.0 k=+3 seed=11 val=1.9593 test=1.8975 train50=1.9057 114.2s complete
attnres delta=+0 L=8 lr=2^-8.0 k=+3 seed=12 val=2.0365 test=1.9765 train50=1.9725 113.4s complete
attnres delta=+0 L=8 lr=2^-8.0 k=+4 seed=10 val=1.9885 test=1.9201 train50=1.9401 112.6s complete
attnres delta=+0 L=8 lr=2^-8.0 k=+4 seed=11 val=2.0216 test=1.9652 train50=1.9653 112.7s complete
attnres delta=+0 L=8 lr=2^-8.0 k=+4 seed=12 val=2.0243 test=1.9768 train50=1.9737 109.6s complete
attnres delta=+0 L=16 lr=2^-8.0 k=-2 seed=10 val=1.9754 test=1.9248 train50=1.9384 318.4s complete
attnres delta=+0 L=16 lr=2^-8.0 k=-2 seed=11 val=1.9766 test=1.9317 train50=1.9276 316.0s complete
attnres delta=+0 L=16 lr=2^-8.0 k=-2 seed=12 val=1.9599 test=1.9067 train50=1.8994 320.0s complete
attnres delta=+0 L=16 lr=2^-8.0 k=-1 seed=10 val=1.8960 test=1.8574 train50=1.8602 317.9s complete
attnres delta=+0 L=16 lr=2^-8.0 k=-1 seed=11 val=1.8933 test=1.8458 train50=1.8414 315.0s complete
attnres delta=+0 L=16 lr=2^-8.0 k=-1 seed=12 val=1.9011 test=1.8381 train50=1.8326 316.7s complete
attnres delta=+0 L=16 lr=2^-8.0 k=+0 seed=10 val=1.8334 test=1.7929 train50=1.7980 305.8s complete
attnres delta=+0 L=16 lr=2^-8.0 k=+0 seed=11 val=1.8575 test=1.8109 train50=1.8026 304.6s complete
attnres delta=+0 L=16 lr=2^-8.0 k=+0 seed=12 val=1.8381 test=1.7915 train50=1.7807 311.5s complete
attnres delta=+0 L=16 lr=2^-8.0 k=+1 seed=10 val=1.9005 test=1.8538 train50=1.8649 310.6s complete
attnres delta=+0 L=16 lr=2^-8.0 k=+1 seed=11 val=1.8690 test=1.8158 train50=1.8140 310.5s complete
attnres delta=+0 L=16 lr=2^-8.0 k=+1 seed=12 val=1.8293 test=1.7735 train50=1.7631 307.4s complete
attnres delta=+0 L=16 lr=2^-8.0 k=+2 seed=10 val=1.9225 test=1.8821 train50=1.8857 314.0s complete
attnres delta=+0 L=16 lr=2^-8.0 k=+2 seed=11 val=1.8981 test=1.8291 train50=1.8344 311.4s complete
attnres delta=+0 L=16 lr=2^-8.0 k=+2 seed=12 val=1.9057 test=1.8564 train50=1.8502 317.8s complete
attnres delta=+0 L=16 lr=2^-8.0 k=+3 seed=10 val=1.9232 test=1.8679 train50=1.8812 317.2s complete
attnres delta=+0 L=16 lr=2^-8.0 k=+3 seed=11 val=1.9745 test=1.9070 train50=1.9123 313.5s complete
attnres delta=+0 L=16 lr=2^-8.0 k=+3 seed=12 val=1.9254 test=1.8644 train50=1.8634 321.5s complete
attnres delta=+0 L=16 lr=2^-8.0 k=+4 seed=10 val=1.9655 test=1.9201 train50=1.9295 317.5s complete
attnres delta=+0 L=16 lr=2^-8.0 k=+4 seed=11 val=1.9937 test=1.9237 train50=1.9303 319.9s complete
attnres delta=+0 L=16 lr=2^-8.0 k=+4 seed=12 val=1.9637 test=1.8985 train50=1.8987 308.5s complete
attnres delta=+0 L=32 lr=2^-8.0 k=-2 seed=10 val=1.8409 test=1.8047 train50=1.8079 998.4s complete
attnres delta=+0 L=32 lr=2^-8.0 k=-2 seed=11 val=1.8449 test=1.8056 train50=1.7946 990.1s complete
attnres delta=+0 L=32 lr=2^-8.0 k=-2 seed=12 val=1.8487 test=1.8027 train50=1.7902 999.9s complete
attnres delta=+0 L=32 lr=2^-8.0 k=-1 seed=10 val=1.7823 test=1.7365 train50=1.7418 992.6s complete
attnres delta=+0 L=32 lr=2^-8.0 k=-1 seed=11 val=1.8131 test=1.7673 train50=1.7557 979.3s complete
attnres delta=+0 L=32 lr=2^-8.0 k=-1 seed=12 val=1.7935 test=1.7532 train50=1.7414 980.7s complete
attnres delta=+0 L=32 lr=2^-8.0 k=+0 seed=10 val=1.7846 test=1.7410 train50=1.7441 1276.9s complete
attnres delta=+0 L=32 lr=2^-8.0 k=+0 seed=11 val=1.7894 test=1.7489 train50=1.7379 1278.6s complete
attnres delta=+0 L=32 lr=2^-8.0 k=+0 seed=12 val=1.8056 test=1.7378 train50=1.7302 1277.6s complete
attnres delta=+0 L=32 lr=2^-8.0 k=+1 seed=10 val=1.8271 test=1.7853 train50=1.7892 1286.8s complete
attnres delta=+0 L=32 lr=2^-8.0 k=+1 seed=11 val=1.8609 test=1.8086 train50=1.8093 1053.5s complete
attnres delta=+0 L=32 lr=2^-8.0 k=+1 seed=12 val=1.8417 test=1.7892 train50=1.7819 1052.3s complete
attnres delta=+0 L=32 lr=2^-8.0 k=+2 seed=10 val=1.9174 test=1.8666 train50=1.8731 1044.3s complete
attnres delta=+0 L=32 lr=2^-8.0 k=+2 seed=11 val=1.9152 test=1.8565 train50=1.8623 1044.0s complete
attnres delta=+0 L=32 lr=2^-8.0 k=+2 seed=12 val=1.8814 test=1.8276 train50=1.8173 1049.8s complete
attnres delta=+0 L=32 lr=2^-8.0 k=+3 seed=10 val=1.9189 test=1.8690 train50=1.8742 1040.9s complete
attnres delta=+0 L=32 lr=2^-8.0 k=+3 seed=11 val=1.9708 test=1.9139 train50=1.9243 1044.8s complete
attnres delta=+0 L=32 lr=2^-8.0 k=+3 seed=12 val=1.9149 test=1.8495 train50=1.8433 1048.2s complete
attnres delta=+0 L=32 lr=2^-8.0 k=+4 seed=10 val=1.9409 test=1.8770 train50=1.8857 1008.1s complete
attnres delta=+0 L=32 lr=2^-8.0 k=+4 seed=11 val=1.9817 test=1.9236 train50=1.9278 1002.4s complete
attnres delta=+0 L=32 lr=2^-8.0 k=+4 seed=12 val=1.9938 test=1.9279 train50=1.9263 1000.5s complete
prenorm delta=-1 L=4 lr=2^-5.5 k=-3 seed=20 val=2.0327 test=1.9926 train50=1.9928 38.3s complete
prenorm delta=-1 L=4 lr=2^-5.5 k=-3 seed=21 val=2.0066 test=1.9594 train50=1.9917 38.5s complete
prenorm delta=-1 L=4 lr=2^-5.5 k=-3 seed=22 val=2.0370 test=1.9818 train50=1.9998 38.0s complete
prenorm delta=-1 L=4 lr=2^-5.5 k=-2 seed=20 val=2.0097 test=1.9619 train50=1.9628 38.4s complete
prenorm delta=-1 L=4 lr=2^-5.5 k=-2 seed=21 val=1.9690 test=1.9202 train50=1.9545 39.3s complete
prenorm delta=-1 L=4 lr=2^-5.5 k=-2 seed=22 val=2.0072 test=1.9391 train50=1.9563 39.7s complete
prenorm delta=-1 L=4 lr=2^-5.5 k=-1 seed=20 val=2.0074 test=1.9612 train50=1.9620 37.6s complete
prenorm delta=-1 L=4 lr=2^-5.5 k=-1 seed=21 val=1.9461 test=1.8979 train50=1.9274 39.2s complete
prenorm delta=-1 L=4 lr=2^-5.5 k=-1 seed=22 val=1.9876 test=1.9247 train50=1.9441 41.0s complete
prenorm delta=-1 L=4 lr=2^-5.5 k=+0 seed=20 val=2.0616 test=2.0127 train50=2.0177 38.2s complete
prenorm delta=-1 L=4 lr=2^-5.5 k=+0 seed=21 val=1.9857 test=1.9519 train50=1.9806 39.3s complete
prenorm delta=-1 L=4 lr=2^-5.5 k=+0 seed=22 val=2.0347 test=1.9696 train50=1.9911 42.2s complete
prenorm delta=-1 L=4 lr=2^-5.5 k=+1 seed=20 val=2.0444 test=1.9924 train50=1.9957 39.9s complete
prenorm delta=-1 L=4 lr=2^-5.5 k=+1 seed=21 val=2.0427 test=2.0004 train50=2.0311 41.6s complete
prenorm delta=-1 L=4 lr=2^-5.5 k=+1 seed=22 val=2.0394 test=1.9784 train50=2.0006 36.8s complete
prenorm delta=-1 L=8 lr=2^-5.5 k=-3 seed=20 val=2.0344 test=1.9751 train50=1.9756 55.0s complete
prenorm delta=-1 L=8 lr=2^-5.5 k=-3 seed=21 val=2.0289 test=1.9829 train50=2.0121 53.0s complete
prenorm delta=-1 L=8 lr=2^-5.5 k=-3 seed=22 val=2.0557 test=2.0030 train50=2.0195 53.4s complete
prenorm delta=-1 L=8 lr=2^-5.5 k=-2 seed=20 val=1.9738 test=1.9191 train50=1.9197 55.7s complete
prenorm delta=-1 L=8 lr=2^-5.5 k=-2 seed=21 val=1.9711 test=1.9215 train50=1.9488 54.8s complete
prenorm delta=-1 L=8 lr=2^-5.5 k=-2 seed=22 val=2.0130 test=1.9483 train50=1.9638 56.3s complete
prenorm delta=-1 L=8 lr=2^-5.5 k=-1 seed=20 val=1.9195 test=1.8707 train50=1.8668 57.0s complete
prenorm delta=-1 L=8 lr=2^-5.5 k=-1 seed=21 val=1.9329 test=1.8785 train50=1.9015 53.5s complete
prenorm delta=-1 L=8 lr=2^-5.5 k=-1 seed=22 val=1.9562 test=1.8873 train50=1.9009 54.9s complete
prenorm delta=-1 L=8 lr=2^-5.5 k=+0 seed=20 val=1.8782 test=1.8386 train50=1.8333 54.6s complete
prenorm delta=-1 L=8 lr=2^-5.5 k=+0 seed=21 val=1.8682 test=1.8233 train50=1.8462 54.5s complete
prenorm delta=-1 L=8 lr=2^-5.5 k=+0 seed=22 val=1.9518 test=1.8888 train50=1.9084 54.8s complete
prenorm delta=-1 L=8 lr=2^-5.5 k=+1 seed=20 val=1.9375 test=1.8900 train50=1.8901 55.1s complete
prenorm delta=-1 L=8 lr=2^-5.5 k=+1 seed=21 val=1.9084 test=1.8612 train50=1.8906 53.9s complete
prenorm delta=-1 L=8 lr=2^-5.5 k=+1 seed=22 val=1.9502 test=1.8840 train50=1.9046 53.9s complete
prenorm delta=-1 L=16 lr=2^-5.5 k=-3 seed=20 val=2.0626 test=2.0307 train50=2.0263 105.0s complete
prenorm delta=-1 L=16 lr=2^-5.5 k=-3 seed=21 val=2.0307 test=1.9976 train50=2.0239 106.5s complete
prenorm delta=-1 L=16 lr=2^-5.5 k=-3 seed=22 val=2.0821 test=2.0310 train50=2.0454 105.1s complete
prenorm delta=-1 L=16 lr=2^-5.5 k=-2 seed=20 val=1.9976 test=1.9531 train50=1.9491 107.2s complete
prenorm delta=-1 L=16 lr=2^-5.5 k=-2 seed=21 val=1.9606 test=1.9224 train50=1.9537 107.3s complete
prenorm delta=-1 L=16 lr=2^-5.5 k=-2 seed=22 val=1.9932 test=1.9393 train50=1.9605 106.0s complete
prenorm delta=-1 L=16 lr=2^-5.5 k=-1 seed=20 val=1.9171 test=1.8762 train50=1.8753 105.6s complete
prenorm delta=-1 L=16 lr=2^-5.5 k=-1 seed=21 val=1.9091 test=1.8702 train50=1.8953 104.1s complete
prenorm delta=-1 L=16 lr=2^-5.5 k=-1 seed=22 val=1.9349 test=1.8770 train50=1.8966 105.7s complete
prenorm delta=-1 L=16 lr=2^-5.5 k=+0 seed=20 val=1.8476 test=1.8032 train50=1.8013 103.9s complete
prenorm delta=-1 L=16 lr=2^-5.5 k=+0 seed=21 val=1.8662 test=1.8187 train50=1.8412 105.1s complete
prenorm delta=-1 L=16 lr=2^-5.5 k=+0 seed=22 val=1.8814 test=1.8265 train50=1.8455 105.0s complete
prenorm delta=-1 L=16 lr=2^-5.5 k=+1 seed=20 val=1.8403 test=1.7948 train50=1.7980 105.6s complete
prenorm delta=-1 L=16 lr=2^-5.5 k=+1 seed=21 val=1.8408 test=1.7883 train50=1.8120 106.7s complete
prenorm delta=-1 L=16 lr=2^-5.5 k=+1 seed=22 val=1.8670 test=1.7959 train50=1.8113 104.1s complete
prenorm delta=-1 L=16 lr=2^-5.5 k=+2 seed=20 val=1.8278 test=1.7873 train50=1.7805 105.3s complete
prenorm delta=-1 L=16 lr=2^-5.5 k=+2 seed=21 val=1.8221 test=1.7888 train50=1.8063 104.7s complete
prenorm delta=-1 L=16 lr=2^-5.5 k=+2 seed=22 val=1.8777 test=1.8006 train50=1.8209 105.6s complete
prenorm delta=-1 L=16 lr=2^-5.5 k=+3 seed=20 val=1.8529 test=1.8018 train50=1.8021 104.8s complete
prenorm delta=-1 L=16 lr=2^-5.5 k=+3 seed=21 val=1.8358 test=1.8072 train50=1.8286 105.4s complete
prenorm delta=-1 L=16 lr=2^-5.5 k=+3 seed=22 val=1.9106 test=1.8345 train50=1.8550 104.7s complete
prenorm delta=-1 L=32 lr=2^-5.5 k=-3 seed=20 val=2.0821 test=2.0390 train50=2.0408 216.5s complete
prenorm delta=-1 L=32 lr=2^-5.5 k=-3 seed=21 val=2.1052 test=2.0608 train50=2.0941 215.2s complete
prenorm delta=-1 L=32 lr=2^-5.5 k=-3 seed=22 val=2.1273 test=2.0800 train50=2.0941 213.6s complete
prenorm delta=-1 L=32 lr=2^-5.5 k=-2 seed=20 val=2.0219 test=1.9741 train50=1.9712 213.9s complete
prenorm delta=-1 L=32 lr=2^-5.5 k=-2 seed=21 val=2.0153 test=1.9716 train50=2.0064 212.3s complete
prenorm delta=-1 L=32 lr=2^-5.5 k=-2 seed=22 val=2.0479 test=2.0024 train50=2.0091 213.3s complete
prenorm delta=-1 L=32 lr=2^-5.5 k=-1 seed=20 val=1.9559 test=1.9127 train50=1.9061 213.1s complete
prenorm delta=-1 L=32 lr=2^-5.5 k=-1 seed=21 val=1.9610 test=1.9131 train50=1.9431 214.7s complete
prenorm delta=-1 L=32 lr=2^-5.5 k=-1 seed=22 val=1.9715 test=1.9159 train50=1.9284 215.2s complete
prenorm delta=-1 L=32 lr=2^-5.5 k=+0 seed=20 val=1.8868 test=1.8368 train50=1.8343 210.9s complete
prenorm delta=-1 L=32 lr=2^-5.5 k=+0 seed=21 val=1.8965 test=1.8549 train50=1.8770 211.1s complete
prenorm delta=-1 L=32 lr=2^-5.5 k=+0 seed=22 val=1.9059 test=1.8454 train50=1.8649 209.9s complete
prenorm delta=-1 L=32 lr=2^-5.5 k=+1 seed=20 val=1.8391 test=1.7969 train50=1.7939 211.8s complete
prenorm delta=-1 L=32 lr=2^-5.5 k=+1 seed=21 val=1.8445 test=1.8047 train50=1.8230 208.6s complete
prenorm delta=-1 L=32 lr=2^-5.5 k=+1 seed=22 val=1.8445 test=1.7862 train50=1.8036 214.9s complete
prenorm delta=-1 L=32 lr=2^-5.5 k=+2 seed=20 val=1.8109 test=1.7610 train50=1.7613 215.3s complete
prenorm delta=-1 L=32 lr=2^-5.5 k=+2 seed=21 val=1.7999 test=1.7622 train50=1.7789 215.4s complete
prenorm delta=-1 L=32 lr=2^-5.5 k=+2 seed=22 val=1.8241 test=1.7651 train50=1.7801 210.1s complete
prenorm delta=-1 L=32 lr=2^-5.5 k=+3 seed=20 val=1.7830 test=1.7434 train50=1.7315 214.4s complete
prenorm delta=-1 L=32 lr=2^-5.5 k=+3 seed=21 val=1.7937 test=1.7529 train50=1.7709 212.6s complete
prenorm delta=-1 L=32 lr=2^-5.5 k=+3 seed=22 val=1.8142 test=1.7475 train50=1.7650 214.9s complete
prenorm delta=-1 L=32 lr=2^-5.5 k=+4 seed=20 val=1.7886 test=1.7399 train50=1.7335 204.4s complete
prenorm delta=-1 L=32 lr=2^-5.5 k=+4 seed=21 val=1.8303 test=1.7814 train50=1.8045 205.1s complete
prenorm delta=-1 L=32 lr=2^-5.5 k=+4 seed=22 val=1.8337 test=1.7760 train50=1.7929 205.3s complete
prenorm delta=-1 L=32 lr=2^-5.5 k=+5 seed=20 val=1.8190 test=1.7730 train50=1.7714 206.0s complete
prenorm delta=-1 L=32 lr=2^-5.5 k=+5 seed=21 val=1.8523 test=1.8018 train50=1.8260 202.5s complete
prenorm delta=-1 L=32 lr=2^-5.5 k=+5 seed=22 val=1.8650 test=1.7896 train50=1.8155 200.0s complete
prenorm delta=+0 L=4 lr=2^-5.5 k=-3 seed=10 val=2.0213 test=1.9781 train50=1.9896 37.7s complete
prenorm delta=+0 L=4 lr=2^-5.5 k=-3 seed=11 val=2.0413 test=1.9847 train50=1.9829 35.0s complete
prenorm delta=+0 L=4 lr=2^-5.5 k=-3 seed=12 val=2.0342 test=1.9858 train50=1.9764 36.2s complete
prenorm delta=+0 L=4 lr=2^-5.5 k=-2 seed=10 val=2.0035 test=1.9581 train50=1.9682 36.7s complete
prenorm delta=+0 L=4 lr=2^-5.5 k=-2 seed=11 val=2.0180 test=1.9635 train50=1.9563 38.1s complete
prenorm delta=+0 L=4 lr=2^-5.5 k=-2 seed=12 val=2.0125 test=1.9569 train50=1.9457 38.1s complete
prenorm delta=+0 L=4 lr=2^-5.5 k=-1 seed=10 val=1.9637 test=1.9194 train50=1.9295 36.3s complete
prenorm delta=+0 L=4 lr=2^-5.5 k=-1 seed=11 val=1.9931 test=1.9478 train50=1.9380 35.1s complete
prenorm delta=+0 L=4 lr=2^-5.5 k=-1 seed=12 val=2.0420 test=1.9818 train50=1.9787 36.4s complete
prenorm delta=+0 L=4 lr=2^-5.5 k=+0 seed=10 val=1.9660 test=1.9185 train50=1.9319 37.0s complete
prenorm delta=+0 L=4 lr=2^-5.5 k=+0 seed=11 val=2.0316 test=1.9768 train50=1.9739 38.1s complete
prenorm delta=+0 L=4 lr=2^-5.5 k=+0 seed=12 val=2.0366 test=1.9737 train50=1.9672 36.1s complete
prenorm delta=+0 L=4 lr=2^-5.5 k=+1 seed=10 val=2.0064 test=1.9642 train50=1.9687 36.6s complete
prenorm delta=+0 L=4 lr=2^-5.5 k=+1 seed=11 val=2.0364 test=1.9669 train50=1.9748 38.1s complete
prenorm delta=+0 L=4 lr=2^-5.5 k=+1 seed=12 val=2.0156 test=1.9442 train50=1.9390 37.6s complete
prenorm delta=+0 L=8 lr=2^-5.5 k=-3 seed=10 val=1.9601 test=1.9140 train50=1.9216 55.6s complete
prenorm delta=+0 L=8 lr=2^-5.5 k=-3 seed=11 val=1.9732 test=1.9287 train50=1.9252 54.8s complete
prenorm delta=+0 L=8 lr=2^-5.5 k=-3 seed=12 val=1.9838 test=1.9467 train50=1.9302 55.2s complete
prenorm delta=+0 L=8 lr=2^-5.5 k=-2 seed=10 val=1.9423 test=1.8920 train50=1.9024 54.0s complete
prenorm delta=+0 L=8 lr=2^-5.5 k=-2 seed=11 val=1.9142 test=1.8674 train50=1.8606 53.7s complete
prenorm delta=+0 L=8 lr=2^-5.5 k=-2 seed=12 val=1.9314 test=1.8858 train50=1.8745 54.4s complete
prenorm delta=+0 L=8 lr=2^-5.5 k=-1 seed=10 val=1.9314 test=1.8832 train50=1.8970 56.0s complete
prenorm delta=+0 L=8 lr=2^-5.5 k=-1 seed=11 val=1.9045 test=1.8576 train50=1.8527 56.3s complete
prenorm delta=+0 L=8 lr=2^-5.5 k=-1 seed=12 val=1.9432 test=1.8880 train50=1.8786 56.1s complete
prenorm delta=+0 L=8 lr=2^-5.5 k=+0 seed=10 val=1.9377 test=1.8888 train50=1.9025 57.2s complete
prenorm delta=+0 L=8 lr=2^-5.5 k=+0 seed=11 val=1.9579 test=1.9004 train50=1.9010 54.7s complete
prenorm delta=+0 L=8 lr=2^-5.5 k=+0 seed=12 val=2.0161 test=1.9558 train50=1.9470 55.9s complete
prenorm delta=+0 L=8 lr=2^-5.5 k=+1 seed=10 val=1.9375 test=1.8901 train50=1.9033 54.6s complete
prenorm delta=+0 L=8 lr=2^-5.5 k=+1 seed=11 val=1.9747 test=1.9195 train50=1.9183 52.8s complete
prenorm delta=+0 L=8 lr=2^-5.5 k=+1 seed=12 val=1.9924 test=1.9419 train50=1.9333 52.9s complete
prenorm delta=+0 L=16 lr=2^-5.5 k=-3 seed=10 val=1.9434 test=1.9004 train50=1.9092 104.9s complete
prenorm delta=+0 L=16 lr=2^-5.5 k=-3 seed=11 val=1.9300 test=1.8862 train50=1.8822 105.1s complete
prenorm delta=+0 L=16 lr=2^-5.5 k=-3 seed=12 val=1.9612 test=1.9188 train50=1.9056 104.8s complete
prenorm delta=+0 L=16 lr=2^-5.5 k=-2 seed=10 val=1.8881 test=1.8486 train50=1.8507 105.1s complete
prenorm delta=+0 L=16 lr=2^-5.5 k=-2 seed=11 val=1.8840 test=1.8360 train50=1.8294 105.6s complete
prenorm delta=+0 L=16 lr=2^-5.5 k=-2 seed=12 val=1.9161 test=1.8705 train50=1.8532 105.1s complete
prenorm delta=+0 L=16 lr=2^-5.5 k=-1 seed=10 val=1.8423 test=1.8035 train50=1.8042 105.9s complete
prenorm delta=+0 L=16 lr=2^-5.5 k=-1 seed=11 val=1.8495 test=1.8052 train50=1.7983 104.9s complete
prenorm delta=+0 L=16 lr=2^-5.5 k=-1 seed=12 val=1.8796 test=1.8320 train50=1.8190 107.5s complete
prenorm delta=+0 L=16 lr=2^-5.5 k=+0 seed=10 val=1.8396 test=1.7961 train50=1.8012 107.3s complete
prenorm delta=+0 L=16 lr=2^-5.5 k=+0 seed=11 val=1.8290 test=1.7802 train50=1.7742 106.6s complete
prenorm delta=+0 L=16 lr=2^-5.5 k=+0 seed=12 val=1.9240 test=1.8690 train50=1.8564 108.3s complete
prenorm delta=+0 L=16 lr=2^-5.5 k=+1 seed=10 val=1.8616 test=1.8310 train50=1.8297 105.0s complete
prenorm delta=+0 L=16 lr=2^-5.5 k=+1 seed=11 val=1.8511 test=1.7981 train50=1.7944 106.7s complete
prenorm delta=+0 L=16 lr=2^-5.5 k=+1 seed=12 val=1.9014 test=1.8459 train50=1.8401 106.5s complete
prenorm delta=+0 L=32 lr=2^-5.5 k=-3 seed=10 val=1.8808 test=1.8282 train50=1.8322 221.5s complete
prenorm delta=+0 L=32 lr=2^-5.5 k=-3 seed=11 val=1.8996 test=1.8460 train50=1.8398 219.3s complete
prenorm delta=+0 L=32 lr=2^-5.5 k=-3 seed=12 val=1.9094 test=1.8659 train50=1.8530 215.9s complete
prenorm delta=+0 L=32 lr=2^-5.5 k=-2 seed=10 val=1.8266 test=1.7844 train50=1.7880 221.8s complete
prenorm delta=+0 L=32 lr=2^-5.5 k=-2 seed=11 val=1.8309 test=1.7869 train50=1.7764 219.6s complete
prenorm delta=+0 L=32 lr=2^-5.5 k=-2 seed=12 val=1.8493 test=1.8032 train50=1.7931 220.9s complete
prenorm delta=+0 L=32 lr=2^-5.5 k=-1 seed=10 val=1.7956 test=1.7534 train50=1.7557 223.1s complete
prenorm delta=+0 L=32 lr=2^-5.5 k=-1 seed=11 val=1.8083 test=1.7643 train50=1.7544 219.9s complete
prenorm delta=+0 L=32 lr=2^-5.5 k=-1 seed=12 val=1.8303 test=1.7779 train50=1.7664 222.0s complete
prenorm delta=+0 L=32 lr=2^-5.5 k=+0 seed=10 val=1.8146 test=1.7673 train50=1.7717 223.3s complete
prenorm delta=+0 L=32 lr=2^-5.5 k=+0 seed=11 val=1.8376 test=1.7824 train50=1.7746 224.6s complete
prenorm delta=+0 L=32 lr=2^-5.5 k=+0 seed=12 val=1.8069 test=1.7634 train50=1.7489 222.5s complete
prenorm delta=+0 L=32 lr=2^-5.5 k=+1 seed=10 val=1.8062 test=1.7595 train50=1.7652 218.6s complete
prenorm delta=+0 L=32 lr=2^-5.5 k=+1 seed=11 val=1.8370 test=1.7774 train50=1.7729 217.2s complete
prenorm delta=+0 L=32 lr=2^-5.5 k=+1 seed=12 val=1.8407 test=1.7855 train50=1.7758 219.3s complete
```

</details>

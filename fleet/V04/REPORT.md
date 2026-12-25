# F200-V04 report

`F200-V04 | NEGATIVE | P1 holds on the MLP (1/n beats n^-1/2 60-1800x held-out) but fails on the transformer's primary read; P2 and P3 fail their frozen criteria; both controls pass`

Base master bbf02df. `PREREG.md` was committed (34ae1c5) before any run. 120 runs, 3 seeds each, none missing
(`run.py`; verdicts and every number below: `python analyze.py` -> `results.md`). Nothing here is an engine input.
The definitions of P_eff (Gram participation ratio), signal share and "read" are this task's readings (PREREG).

## Verdicts (frozen criteria, eta 0.03, seed means)

| prediction | MLP fast | MLP slow | transformer fast | transformer slow |
|---|---|---|---|---|
| 1. 1/P_eff - a(t)/n width-free (readout read) | PASS (held-out err median 1.8 %, max 7.3 %; SSE 0.025 vs 1.51 for n^-1/2) | PASS (0.7 %, 1.3 %; 0.0015 vs 2.78), but the net never learned: this is the init law | FAIL (median 10.4 % > 10 %) | FAIL (max 32 % > 25 %) |
| 1. same, mid read (secondary) | PASS | PASS | PASS (2.3 %, 14 %) | PASS (4.9 %, 23 %) |
| 2. fall to a width-free plateau ~ k | FAIL | NOT REACHED (loss ratio 1.000) | FAIL | FAIL |
| 3. signal share floor ~ lr | FAIL at n = 256, 1024; PASS at 64 | not tested | FAIL (slopes 0.43, 0.40) | not tested |

- **P1.** MLP: c(t) moves 0.014 -> 0.104 -> 0.058 while a(t) stays 0.9-2.3, and removing a(t)/n cuts the five-width
  spread from 13-110 % to 1.3-6.7 %. Transformer readout read: P_eff is ~3-4 at init (every last-position feature
  shares one position embedding) and its width dependence is non-monotone seed noise (n = 128 sits above both
  neighbours), not a 1/n term; from t = 125 the uncorrected spread is already 4-10 %, so those times say nothing about
  the form. The failure is of the criterion on a read with almost no 1/n term to see, not evidence for another law.
- **P2.** MLP fast: P_eff falls 63.5 -> 9.6 (n = 1024, t = 250), then climbs again to 14.4-17.0 at t = 2000 for
  n >= 256: above 3k = 12 and not a plateau (+25 % from t = 1000). Width-free part holds (max/min 1.18). Transformer
  fast: ends at 2.07-2.12 for every width (width-free, order k) but starts at 3.3-4.3, overshoots to ~11 at t = 64 and
  is still falling at t = 2000 (-20 % from t = 1000): no halving, no plateau. In every fast cell sub-criterion (b)
  width-free passes; "fall" and "plateau" are what fail.
- **P3.** MLP slopes 0.98 / 0.73 / 0.72 (n = 64 / 256 / 1024), inside [0.7, 1.3], but the share is still rising at
  eta = 0.01 (s(2000)/s(1000) = 3.0, 3.6), so it is not a floor. Transformer: slopes 0.43 and 0.40, floors 0.08-0.30.
  Sublinear in lr everywhere but the narrowest MLP. The share estimate is noisy (32 minibatches).

## Controls

- **L (lazy NTK MLP): PASS** on both tasks. P_eff(t)/P_eff(0) within 0.9 % (fast) and 0.3 % (slow) at n >= 256;
  P_eff(n,0) = 22.9, 34.8, 46.6, 56.8, 63.5 rising in n; P_eff(1024, 2000) = 1.05 x the raw-input read's.
- **R (raw input): PASS.** Exactly constant in t; 60.24-60.29 (MLP) and 60.07-60.33 (tokens) across n. The small
  spread across n is a script artefact: the probe set is drawn after the weights, so it differs by width.

## Deviations and limits

- P1's "median over t" is taken of the worse of the two held-out widths (stricter than the wording).
- Wall time ~75 min, over the ~45 min target: the transformer n = 1024 runs took ~700 s each; no seed was dropped.
- eta = 0.03 was blind; the MLP slow task (He2 targets) did not start learning in 2,000 steps, so it tests nothing
  beyond init. The transformer slow task reached loss ratio 0.46-0.48.
- `out/*.json` holds the per-run rows and `run.log` the run times; `python run.py` regenerates them (~25 min, 4 cores).

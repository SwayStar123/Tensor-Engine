# Which unit-gauge factor absorbs out8's lr shift: 2^(4−1) factorial

Validation only; no engine change. `PREREG.md` (`9ad1063`) holds P152's design verbatim and was committed before any
measurement. One amendment came from the edge rule (`PREREG.md`, last section). Anything not registered is marked
*post hoc*.

## Registered verdicts

| verdict | result |
|---|---|
| V0 (G against 0) | G = Δ_MMMM − Δ_UUUU = **+1.50 ± 0.41**, z +3.07: **FAIL against 0**, so the μP out8 shift reproduces like-for-like |
| V1 F (init / forward) | C_F = +0.30 ± 0.18, z +1.44: passes against 0, but 2.776·k·SE_C = 0.59 > 0.375, so **unresolved** |
| V1 R (lr ray) | C_R = **+0.97 ± 0.18**, z +4.60: **contributes** |
| V1 E (ε) | C_E = +0.26 ± 0.18, z +1.23: **unresolved** (same bound) |
| V1 D (decoupled shrink) | C_D = −0.04 ± 0.18, z −0.19: **unresolved** (same bound) |
| V2 sole cause | **H_R: yes.** H_F, H_E, H_D: no |
| V3 interactions | I_FR=ED +0.20, I_FE=RD +0.06, I_FD=RE +0.24 (± 0.18, \|z\| ≤ 1.11): **all pass**, no interaction |

Σ_X C_X = +1.4966 ≡ G (the fraction identity). k = 1.177, and a prediction passes iff \|Δ − p\| ≤ 2.776·k·SE.

**Reading.** The lr ray is the only factor that contributes. Under V2's registered rule it is the sole cause.
- F, E and D are *not shown absent*: the factorial's SE_C (0.18) is too large for the registered 0.375-octave
  absence bound.
- The registered rule cannot exclude effects of up to ≈ 0.6 octave from any of them.

## Per-cell shifts (out8 − dense, octaves of h)

Each column gives the hypothesis's prediction, the verdict and z. The relative form compares Δ_c with Δ_MMMM where
X_c = M and with Δ_UUUU otherwise.

| cell FRED | Δ ± SE | H_F | H_R | H_E | H_D | relative form (F, R, E, D) |
|---|---|---|---|---|---|---|
| MMMM | +1.65 ± 0.41 | +2.09 pass | +2.09 pass | +2.09 pass | +2.09 pass | – |
| UUUU (#356) | +0.15 ± 0.07 | +0.15 pass | +0.15 pass | +0.15 pass | +0.15 pass | – |
| UUMM | +0.07 ± 0.24 | +0.15 pass | +0.15 pass | +2.09 FAIL | +2.09 FAIL | pass, pass, FAIL, FAIL |
| MMUU | +1.13 ± 0.30 | +2.09 pass | +2.09 pass | +0.15 FAIL | +0.15 FAIL | pass, pass, pass, pass |
| UMUM | +0.65 ± 0.18 | +0.15 pass | +2.09 FAIL | +0.15 pass | +2.09 FAIL | pass, pass, pass, pass |
| MUMU | +0.28 ± 0.32 | +2.09 FAIL | +0.15 pass | +2.09 FAIL | +0.15 pass | pass, pass, pass, pass |
| UMMU | +1.13 ± 0.21 | +0.15 FAIL | +2.09 FAIL | +2.09 FAIL | +0.15 FAIL | FAIL, pass, pass, FAIL |
| MUUM | +0.16 ± 0.16 | +2.09 FAIL | +0.15 pass | +0.15 pass | +2.09 FAIL | FAIL, pass, pass, FAIL |

H_R's relative form passes in all six fresh cells; every other hypothesis fails in at least one. These are reports,
not verdicts. z values are in `logs/analyze.txt`.

## Controls

- **(i) Identities:** 32/32 pass (MMMM = the μP engine groups at 2^h, i.e. lr 2^h, ε 1e-8, wd 0.1; UUUU =
  `unit_arm.groups` at 2^(h+3.5); both variants, all 8 window points).
- **(ii) Repro:** UUUU dense at h = −8.5, seed 1 gives val 1.9766122698783875, identical to #356 (Δ = 0). UUUU
  therefore reuses `U.jsonl`.
- **(iii) Gauge clone:** in all 8 cells, out8 with the head ×8 in init and lr and ×⅛ in ε and λ equals dense
  **bitwise** after 20 steps (max \|Δlogits\| = 0). The renderer is correct.
- **(iv) Plant** (MMMM dense, every lr ×2^0.375, seeds 4–6 against 1–3):
  - measured −0.72 ± 0.20 against a truth of −0.375: pass (z −1.51);
  - against 0: FAIL (z −3.13), so the plant is **valid**;
  - *post hoc:* the point estimate is 0.35 octave from the truth, which reflects MMMM's noisy, flat curves (dense
    SE 0.19 there, against 0.05 in UUUU).

## Diagnostics (no verdict; `logs/analyze.txt`)

- **ε share** (update-weighted ε/(√v̂+ε)): ≤ 1.1% for every group, cell and step. It reaches ~1% only for F_M cells
  with E_U, where ε_g = 1.1e-7–1.9e-7. ε is not binding anywhere, consistent with the referee's forecast that
  \|C_E\| < MDE.
- **Final norm gain mean at each cell's best out8 point**, *post hoc* reading:
  - R_U cells: 3.78–3.99;
  - R_M cells: 0.86–1.63;
  - for dense the range is 0.66–1.44.
  - Under R_U the final norm gain can grow ×4 and restore part of the ×8 logit scale without a larger h. This is the
    mechanism the referee forecast for C_R.

## Post hoc (not registered)

- **Means by level of R:**
  - R = M cells: Δ = 1.65, 1.13, 0.65, 1.13 (mean 1.14);
  - R = U cells: Δ = 0.15, 0.07, 0.28, 0.16 (mean 0.17).
- **Spread within R = M:** the R = M cells spread more than their SEs suggest (UMUM +0.65 against MMMM +1.65). The
  residual contrasts that would explain it (C_F +0.30, I_FD=RE +0.24) are each below their SE threshold. With 3 seeds
  this design cannot apportion that residual.
- **G versus history:** G = 1.50, against the historical +2.09 − 0.15 = 1.94. MMMM's +1.65 ± 0.41 passes against
  +2.09.

## Cost

- 366 fresh runs: 7 cells × 48, the plant 24, and 6 edge-extension runs. #356 contributed 48 UUUU runs.
- No divergences or crashes.
- **3.374 worker CPU-h** including the controls (cap 4.0); mean 33.0 CPU-s per run.
- Wall time 55 min on 4 single-threaded workers (sweeps 3252 s, controls 69 s).

## Files

- `PREREG.md`; `cells.py`, `train.py`, `controls.py`, `sweep.py`, `analyze.py`.
- `drive.py`: runs the registered order and the edge rule. It was added after the PREREG commit and only sequences
  `sweep.py` / `analyze.py --edges`.
- `results/F.jsonl` and `results/controls.json`: raw data.
- `logs/`: `controls.log`, `sweep.log` and `analyze.txt`.

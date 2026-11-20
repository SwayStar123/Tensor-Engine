# Pre-registration: which unit-gauge factor absorbs out8's lr shift (2^(4−1) factorial)

Committed before any measurement run. Validation only; no engine change.

Source: the referee report `pro_answers/verify/P152.md` (branch `pro-answers` at `704eb12`), section "Pre-registered
experiment", copied verbatim below (§1–§11). Amendments only by a rule stated here (the edge rule, the cap), each its
own commit.

**Functionality checks before this commit** (not used in any estimate):
- one 400-step #356 run (`structural_unit_gauge/run.py`, dense, c = 2⁻⁵, seed 1) on this VM: val 1.9766122698783875,
  bit-identical to #356's `U.jsonl`. Control (ii) is rerun formally by `controls.py`;
- 2 AdamW steps of UMUM `dense_out8` at h = −8.5 (renderer and diagnostics smoke test), and the groups of MMMM, UUUU
  and UMUM printed at h = −8.5.

## Implementation (fixed before any run)

- **Code** (this directory; engine untouched):
  - `cells.py`: factor levels, executor per cell, AdamW groups at h (§2–§3). a^U_g = the unit model's multiplier at
    the group's first use; a^F_g = the cell model's.
  - `train.py`: #356's `run.run` loop (data order, schedule, 256 val windows, torch AdamW, 1 thread) on a cell, plus
    the §9 diagnostics.
  - `controls.py`: controls (i)–(iii) → `results/controls.json`. `sweep.py`: jobs → `results/F.jsonl`, under the cap.
  - `analyze.py`: #356's `analyze.py` functions imported unchanged (vertex, optimum, shift, verdict); k = 1.177.
- **Setup** (as #356): engine `4f63a7f` (`cl-weak-force-premise`), `absolute_lr_adam` at `979dbb3`,
  `p131_checks` (`cl-verify-p131`), char TinyShakespeare (md5 `6fb458f1232090904fb40fe944165e91`), torch 2.15.0+cpu,
  4 single-threaded workers.
- **Choices the design leaves open, fixed here:**
  - Control (iii) runs in all 8 cells (each renderer at both F levels), at the cell's own R, E, D.
  - Head W_eff RMS = a^F × stored RMS (out8's graph-constant ×⅛ excluded).
  - ε share: Σ\|u\|·ε/(√v̂+ε) / Σ\|u\| over the group's coordinates, u = m̂/(√v̂+ε), torch's bias-corrected v̂, after
    steps 1, 40 and 400.
  - Contrast coding x = +1 at M, −1 at U; I_XY = ¼Σ x_X x_Y Δ_c.
  - Per-cell relative form under H_X: Δ_c is compared with Δ_MMMM if X_c = M, else Δ_UUUU (SE in quadrature).
  - Edge rule per (cell, variant), seeds 1–3 (plant: 4–6): 2 more half-octave points on the side whose end is the
    seed-mean or any seed's best point; at most 2 extensions; UUUU extensions, if any, run fresh into `F.jsonl`.
  - CPU: each run's process CPU time (trace included) plus the controls'; `sweep.py` starts a job only if spent +
    in-flight × mean run CPU ≤ 4.0 h.
  - Order: controls; MMMM (dense, out8); plant; UUMM, MMUU; UMUM, MUMU; UMMU, MUUM; each cell's edge extensions
    straight after it.
- **Reproduce:** `PYTHONPATH=<4f63a7f>:<979dbb3>/research/absolute_lr_adam:<cl-verify-p131>/pro_answers/verify/p131_checks`,
  `P131_DATA=<tinyshakespeare>`; `python controls.py`; `python sweep.py 4 MMMM:dense:-10,…,-6.5:1,2,3 …`;
  `python analyze.py [--edges]`.

## Design (verbatim from P152.md)

**Title.** Which part of the unit configuration absorbs out8's shift: a 2^(4−1) factorial on the #356 harness.
Validation only; no engine change; engine pin 4f63a7f; harness `common.py` at 979dbb3, as in #356.

**1. Question.**
- #356 measured the out8 optimum shift at +0.15 ± 0.07 under `GraphModel(unit=True)`. The older ER arm gave
  +2.09 ± 0.22, a different executor with a different estimator.
- The two configurations differ in four factors: F, R, E and D. Which of them carries the difference?

**2. Units and rendering.**
- h is the log₂ of the W-coordinate peak lr of a fan-in-128 matrix.
- For each stepped group g:
  - a^U_g is its unit base gain at its first use: 1/√128 for wq, wk, wv, wo, w1, w3 and out; 1/√352 for w2; 1 for tok
    and the 9 RMSNorm gains.
  - a^F_g is the cell executor's forward multiplier at that use.
- Stored values:
  - lr η_g = 2^h·r_g/a^F_g;
  - ε_g = a^F_g·ε_W,g;
  - AdamW decay λ_g = κ_D·0.1·2^h/η_g, so every group's shrink per step is 1 − κ_D·0.1·2^h·w_t.
- Everything else as #356: betas (0.9, 0.95), batch 16, 400 steps, 2% warmup then cosine to 10%, data order, 256 val
  windows, torch AdamW.

**3. Factors** (level M = the ER arm's, level U = the unit arm's):

| factor | M | U |
|---|---|---|
| F (init and forward) | GraphModel μP gauge, base_std = trace (PyTorch default init, multipliers 1, no op constants; = module to 3e-15) | `GraphModel(unit=True, seq_len=32)` (unit entries, base gains, SiLU and attention op constants) |
| R (lr ray, W units) | r_g = 1 | r_g = a^U_g·√128 (vectors and lookup ×2^3.5, w2 ×√(128/352)) |
| E (ε, W units) | ε_W,g = 1e-8 | ε_W,g = 1e-8/a^U_g |
| D (decoupled shrink) | κ_D = 1 | κ_D = √128 |

Identities, asserted group by group before any run:
- MMMM gives ER's stored lr 2^h, ε 1e-8 and wd 0.1 for every group.
- UUUU gives exactly `unit_arm.groups(model, 2^(h+3.5))`.

**4. Cells.**
- The half fraction I = FRED: MMMM, UUUU, UUMM, MMUU, UMUM, MUMU, UMMU, MUUM.
- Each cell runs `dense` and `dense_out8`, seeds 1, 2, 3, on 8 half-octave points:
  - dense: h ∈ {−10.0, …, −6.5};
  - out8: h ∈ {−9.0, …, −5.5}. This covers both hypotheses' out8 optima, ≈ −8.25 and ≈ −6.3.
- UUUU reuses #356's `U.jsonl` (seeds 1–3, its window h ∈ {−10, …, −6.5}) once control (ii) passes.

**5. Controls, run first.**
- (i) The two identities above.
- (ii) Repro: UUUU dense at h = −8.5 (c = 2⁻⁵), seed 1, must reproduce #356's val to ≤ 1e-6. If it fails, UUUU is
  rerun at priority 2.
- (iii) Exact gauge control:
  - In both F_M and F_U, `dense_out8` gets the head's stored init ×8, its lr ×8, its ε ×⅛ and its λ ×⅛, keeping the
    logit ×⅛.
  - Compare it with `dense` at seed 1, h = −8.5, after 20 steps: max \|Δlogits\| on a fixed batch must be ≤ 1e-6·RMS.
    The scalings are powers of two, so the expected difference is bitwise zero.
  - A FAIL means the renderer is wrong, and nothing runs.
- (iv) Plant:
  - MMMM dense with every η_g ×2^0.375, λ_g held, so the shrink follows: an exact translation.
  - Seeds 4, 5, 6 on the dense window. Truth −0.375 against MMMM dense seeds 1–3.
  - Valid iff it is recovered (\|Δ+0.375\| ≤ 2.776kSE) and the 0 prediction FAILs.

**6. Estimator, null and verdict rule.**
- #356's `analyze.py`, unchanged:
  - the vertex is the parabola through the best seed-mean point and its two neighbours;
  - SE = sd(per-seed vertices)/√3;
  - SE_shift = √(SE_v² + SE_d²).
- k = 1.177, #356's registered null. Per `pr356.md` item 7 it is conservative.
- A prediction p passes iff \|Δ−p\| ≤ 2.776·k·SE.
- The edge rule is #356 §3's, per (cell, variant). A cell still at an edge is unresolved.
- Contrasts:
  - G = Δ_MMMM − Δ_UUUU.
  - C_X = (mean Δ over the 4 cells with X = M) − (mean over X = U), with SE_C = ¼√(Σ_cells SE²).
  - The interaction pairs I_{FR=ED}, I_{FE=RD} and I_{FD=RE} are defined likewise on x_X·x_Y.
  - In this fraction Σ_X C_X ≡ G (`check4.log`).

**7. Predictions** (out8 − dense shift in octaves; the historical endpoints are +0.15 and +2.09):

| cell | H_F (init/forward) | H_R (lr ray) | H_E (ε) | H_D (shrink) |
|---|---|---|---|---|
| MMMM | +2.09 | +2.09 | +2.09 | +2.09 |
| UUUU | +0.15 | +0.15 | +0.15 | +0.15 |
| UUMM | +0.15 | +0.15 | +2.09 | +2.09 |
| MMUU | +2.09 | +2.09 | +0.15 | +0.15 |
| UMUM | +0.15 | +2.09 | +0.15 | +2.09 |
| MUMU | +2.09 | +0.15 | +2.09 | +0.15 |
| UMMU | +0.15 | +2.09 | +2.09 | +0.15 |
| MUUM | +2.09 | +0.15 | +0.15 | +2.09 |

- **Relative form** (used for the verdicts): under H_X, Δ_c = Δ_UUUU + [X_c = M]·G. So C_X = G ≈ +1.94, the other
  three C_Y = 0, and every I = 0.
  - Any two hypotheses differ by ±G in exactly four cells, with opposite signs paired across the fold-over pairs.
- **Additive mixture:** C_X = δ_X, with Σδ = G.
- **Plant:** −0.375 under every hypothesis.
- **Power:** at a cell SE of 0.07–0.10, the minimum detectable contrast is 0.16–0.23 octave (`check4.log`).
- **Referee forecast** (heuristic, not a test):
  - C_R is positive and the largest.
  - \|C_E\| is below the MDE, since the W-floors are ≤ 3.8e-7.
  - No sign is forecast for C_F or C_D.
  - The reason for C_R: the final norm gain's maximal Adam travel is ≈ Σ_t η w_t = 220.6·η. That is 7.7 under R_U at
    h = −8.34, but 0.65 under R_M. Only R_U restores the ×8 logit scale without raising h.

**8. Verdicts.**
- **V0.** G must FAIL against 0. Otherwise report "the μP out8 shift does not reproduce like-for-like; nothing to
  attribute" and stop.
- **V1, per factor X:**
  - *contributes* if C_X FAILs against 0 with the sign of G;
  - *opposes* if it FAILs with the opposite sign;
  - *absent* if it passes, the plant is valid, and 2.776·k·SE_C ≤ 0.375;
  - otherwise *unresolved*.
- **V2, H_X sole cause:** X contributes, the other three C_Y pass against 0, and all three I pass against 0.
- **V3, interactions:** any I that FAILs is reported as its aliased pair, with no main-effect-only reading.
- **Per cell:** each Δ_c is tested against each column and against the relative form. These are reported, not
  verdicts.

**9. Diagnostics** (logged in every run, no verdict):
- at step 400, the final `norm.weight` mean and the head's W_eff RMS;
- at steps 1, 40 and 400, each group's update-weighted mean of ε_g/(√v̂+ε_g).

**10. Cost and order.**
- The median GraphModel dense/out8 run takes 35.9 s when it is not contending with b64 (`check5.log`).
- 7 fresh cells × 48 runs, plus the plant (24) and the controls, come to about 361 runs, or 3.6 CPU-h on 4
  single-threaded workers.
- Hard cap: 4.0 CPU-h of worker CPU time.
- Order: controls; MMMM; plant; then the pairs (UUMM, MMUU), (UMUM, MUMU), (UMMU, MUUM). Each cell's edge extensions
  run straight after that cell.
- If the cap cuts a pair, fit the additive model by least squares on the completed cells, report its rank, and mark
  V2/V3 unresolved.

**11. Stage 2** (separate registration after stage 1): tied (opposite-sign contrast −0.64) and res4 (+0.67), run on the
cells that split the winning factor.


## Amendment (mechanical, by the edge rule)

- MMMM `dense_out8`: seed 2's best point was the window's high end (−5.5), so h ∈ {−5.0, −4.5} ran for seeds 1–3
  (6 runs). After it, no (cell, variant) was at an edge. No other cell or the plant needed an extension.

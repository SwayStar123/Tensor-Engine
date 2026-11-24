# S3 v2 hand-back: width-transfer test, revised after referee

Work dir: `<scratch>/work3/S3`
New files: `DETAILS_v2.md`, `sim_v2.py`, `sim_v2.out`, `sim_v2.jsonl` (4000 replications per cell, seed 20261125). No repo edits.

All referee corrections are accepted; none could be shown wrong. Every theorem is "in M" (quadratic loss in per-class log2 lr, H width-free).

## 1. What changed
- **Statistic replaced.** The g-trend test is withdrawn. I reproduced the referee's refutation: on the registered cubic law it rejects 0.999–1.000 at step 1 with δ̂ = −0.050; with curvature ×2^(−0.15x) and centre offset 0.5 / 1.0 it rejects 1.000 with δ̂ = +0.052 / +0.103.
- **What the class statistic reads.** The class optimum moves by loc_c = (Hδ)_c/H_cc per doubling, not δ_c. Power uses the curvature share s_c = H_cc/κ, not w_c.
- **Wording.** T2: the PROTOCOL's stated reading fails in M unless H1 ≥ 0. T3 carries the cross term x·eᵀHδ. T7's per-class margin τ is a chosen definition. "Idealised gate bounds the shipped gate's power" is heuristic.
- **P3 dropped as a test** (section 5).

## 2. The registered statistic: class optimum location
Per class, width and seed: the class lr × 2^(d·u), u ∈ (−2, −1, 0, 1, 2), at the transferred base lr, centred on the class's proxy optimum.
- Per width: cubic through the five seed-mean losses; c*_k = its interior minimum, c = −b1/(b2 + √(b2² − 3·b1·b3)).
- θ_c = Σ a_k c*_k (OLS width slope). In M, θ_c = −loc_c.
- se by delta method on per-seed scores, t with n − 1 df. At the centre, se(θ_c) = 0.106·r/(d·s_c·√n). Simulation sd against it: 0.050 [0.053], 0.027 [0.027], 0.009 [0.009] (r 0.1, d 1, n 16, s 0.05 / 0.1 / 0.3).
- Guard "located": every width has an interior minimum inside the scan range and curvature shown positive (one-sided 0.01). No ratio is formed otherwise, which removes the heavy tail.
- Null: class optimum location width-free. Trend test two-sided at 0.05/C; equivalence |θ_c| < τ = 1/12 by TOST at 0.05 a side.
- Invariance is exact for cubic shapes only. Shape change beyond cubic still biases it, as it does the shipped gate.

Size under the referee's counterexamples (nominal trend level 0.017):

| case | d | trend (new) | within τ | v1 g-trend |
|---|---|---|---|---|
| registered cubic law, n 16 | 1 | 0.014 | 1.000 | 1.000 |
| same, n 40 | 1 | 0.019 | 1.000 | 1.000 |
| curvature ×2^(−0.15x), offset 0.5 | 1 | 0.016 | 1.000 | 1.000 |
| same, offset 1.0 | 1 | 0.016 | 1.000 | 1.000 |
| curvature ×2^(+0.1x), offset 1.0 | 1 | 0.018 | 1.000 | 1.000 |
| cubic and curvature trend together | 1 | 0.015 | 1.000 | 1.000 |
| curvature trend, offset 1.0 | 0.5 | 0.000 | 0.027 | 1.000 |

- Last row: the optimum sits on the scan edge, the class is "not located" (0.053 located) and nothing is claimed. Centring on the proxy optimum removes this.
- Across all plain-null cells the trend rate is 0.000–0.033 against 0.017. The level is approximate, not proved.
- The equivalence rate at |θ| = τ is at most 0.061 against 0.05.

## 3. Power (simulation, guard included; closed form in brackets)
Trend at loc = ¼, d = 1 (scan ±2 octaves), level 0.05/3:

| r | n | s 0.02 | s 0.05 | s 0.1 | s ≥ 0.3 |
|---|---|---|---|---|---|
| 0.1 | 8 | 0.011 [0.123] | 0.634 [0.732] | 1.000 | 1.000 |
| 0.1 | 16 | 0.166 [0.329] | 0.987 [0.993] | 1.000 | 1.000 |
| 0.1 | 40 | 0.743 [0.812] | 1.000 | 1.000 | 1.000 |
| 0.3 | 8 | 0.000 | 0.005 [0.087] | 0.183 [0.359] | 1.000 |
| 0.3 | 16 | 0.001 | 0.067 [0.222] | 0.724 [0.801] | 1.000 |
| 0.3 | 40 | 0.008 | 0.520 [0.633] | 0.996 [0.999] | 1.000 |

The closed form overstates power where the guard bites (low s). It fails there and is reported as failing.

Equivalence shown at loc = 0, d = 1:
- r 0.1: 0.058 / 0.817 / 1.000 at s 0.05 / 0.1 / 0.3 (n 16).
- r 0.3: 0.002 / 0.824 / 1.000 at s 0.1 / 0.3 / 0.6 (n 16); 0.063 / 0.999 at s 0.1 / 0.3 (n 40).

Seeds for trend power 0.8 at loc = ¼ (closed form; 1.12 GPU-h per class-seed):

| r | d | s 0.02 | s 0.05 | s 0.1 |
|---|---|---|---|---|
| 0.1 | 1 | 40 | 9 | 5 |
| 0.1 | 2 | 14 | 5 | 4 |
| 0.3 | 1 | 328 | 55 | 16 |
| 0.3 | 2 | 101 | 19 | 7 |

Simulation at the tabulated n gives 0.751, 0.730 and 0.797 in the three cells checked, so add about 15% seeds. Optimum jitter of 0.1 octave leaves size at 0.017–0.019 and power unchanged to 0.01.

## 4. Classes and which are powered
Defined from structure (`roles.role_writes` and the graph), never names:
- **Q0**: matrices whose input stream has the token embedding as its only trained upstream writer (on dense, block 0's q/k/v reads).
- **H**: the logit writer. **R**: every other hidden matrix.
- **E + G** (embedding, gains): not scanned.

Shares are known only at CPU shape, width 64, from the referee's read of `work3/NUM/A.jsonl` (9 rows there now, Q0 only): Q0 cross-curvature share 0.044–0.06; first-order gain shares E 0.005, G 0.005, R 0.26–0.31, H 0.62–0.67.

- **R, H** (s about 0.3–0.6 if curvature follows gain): trend power 1.000 at 8 seeds for r ≤ 0.3. Equivalence needs 16 seeds at r = 0.3 (0.82–1.0).
- **Q0 at s = 0.05**: 9 seeds at r = 0.1 (10 GPU-h); 55 seeds at r = 0.3 with d = 1 (62 GPU-h), or 19 with d = 2 (21 GPU-h). At s = 0.02: 40 / 14 seeds (r 0.1), 328 / 101 (r 0.3).
- Equivalence for Q0 is out of reach at r = 0.3: 0.000 at n 40 with d = 1, 0.057 with d = 2.
- A larger step buys seeds roughly as 1/d², but d = 2 scans ±4 octaves; the cubic reading and finiteness must hold there.
- **E + G** at share about 0.005 sit below every floor. No statement is made on their lr exponents.
- Inside R, a ¼ error on one role reads (its curvature share of R)/4.

## 5. Registered design
**P1 (no new runs).** Gate 2.1 unchanged. Meaning: the base-lr optimum stays within grid tolerance. Not an exponent test.

**P2 (new).** Class location test, dense Engine arm.
1. Proxy pre-scan at 256: Q0, R, H at d = 1, `PROXY_SEEDS`; 36 runs, 0.55 GPU-h. Gives each class's scan centre and κ_c, and with phase P's r̂ the closed-form se.
2. Pre-scan rule, fixed before any wider scan loss is read: n_c = seeds for trend power 0.8 at loc ¼, plus 15%, rounded up to 8 / 16 / 24 / 40.
   - If n_c > 40 at d = 1: use d = 2 where the proxy scan at ±4 is finite and its cubic misfit is not shown at 0.05.
   - If still > 40: the class is "not powered", gets no width runs, and is reported so.
   - r̂ > 0.3 changes nothing else; P1's registered power (computed at 0.3) is then reported as not met.
3. Runs: class × `WIDTHS[1:]` × `COMPARED[:n_c]` × scan points, via `arm_d_config`'s `group_lr` generalised to a width.
4. Looks: n_c/2 then n_c, shares ¼ and ¾ of every test's level. Stop when "within" or "trend" holds.
5. Divergences are evidence.
   - "Within" needs every run finite.
   - A one-sided Fisher exact test (level 0.005) compares diverged counts at the two upper scan points, 2048 against 256. Rejection reads "divergence edge moved down" and counts as FAIL.
   - Seeds are dropped from the fit only when that test does not reject; the count is reported.
   - An optimum outside the range gets two more points on that side, at most 3 times, then "beyond range": FAIL with direction.
6. P4 role split: only inside a class whose trend is shown; its m roles each at (0.05/C)/m.

**P3 dropped.** The referee's objection stands: at K = 16, Q0 sees at most 17 vectors, so the suspect behaviour cannot occur.
- A larger K keeps the behaviour, but then only the decay of the finite-size term distinguishes it.
- Fitting θx + A·2^−x inflates se 3.54×. For Q0 at s = 0.05 that needs 71 seeds (80 GPU-h) at r = 0.1 and 638 seeds (716 GPU-h) at r = 0.3, on a decay law that is toy-only.
- Widths above the loaded count (20,519) need n ≥ 32,768.
- **No control at this budget separates token-resolution finite size from an exponent error for Q0.**

**Cost on dense:** pre-scan 0.55 GPU-h; R and H at 8 seeds 18.0 GPU-h (256 runs); Q0 from 9.0 (8 seeds) to 44.9 (40 seeds). Total 27.5–63.5 GPU-h, 5–11% of the 558 GPU-h plan.

**Pseudocode:** `sim_v2.py::location` is the verdict function to port into `experiments/verdicts.py`; `se_closed` and `seeds_needed` are the pre-scan rule for `plan.py`.

## 6. Current run set against new runs

| statement | runs |
|---|---|
| Gate 2.1 (Engine within ±τ; SP "falls"), relabelled | existing |
| Regret of the transferred lr per width in nats with interval, Engine and SP: κ̂_k(m̂*_k − m0)²/2 − se(b)²/4a, against both the transferred grid point and the fitted proxy optimum | existing, analysis only |
| r̂ and κ̂ per width; width trend of curvature or cubic term | existing, analysis only |
| Which class moved; any lr-exponent statement | P2, 27.5–63.5 GPU-h |
| Role inside a class | P4, on a shown trend |
| Token-resolution finite size against exponent error | not available at this budget |

## 7. Interpretation

| P1 | P2, class c | reading |
|---|---|---|
| pass | every scanned class within τ | base and class optima fixed to ±τ over 256–2048, finite size included; nothing on E, G |
| pass | trend shown and within τ | a shift below τ; counted within, estimate reported |
| pass | trend, not within | gate passed by dilution or cancellation; c's optimum moves θ_c per doubling: an lr-exponent error (c's own, or another class's through H_cg/H_cc) or finite size |
| fail | every scanned class within | cross-curvature, E or G, an init / multiplier / ε / wd rule, or shape beyond cubic |
| fail | trend in c | as the third row, localised; split by role |
| any | divergence edge moved, or beyond range | FAIL for c, with direction |
| any | not located / not powered | no statement for c |

## 8. Not separable
1. Any finite-size effect from an lr-exponent error on 256–2048 at V = 50,304. For Q0 no affordable control exists.
2. Which class's exponent is wrong when H has cross terms.
3. E and G; errors on low-curvature roles inside R; errors below τ.
4. Init, multiplier, ε and wd exponents.
5. Shape change beyond cubic over the scan range.

Open premises: r and the curvature shares at the demo shape (the pre-scan measures both); H width-free; Gaussian seeds. The shipped gate itself was still not simulated.
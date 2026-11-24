# S3 v2: width-transfer test, revised after referee (`work3/REF_S3/HANDBACK.md`)

Supersedes `DETAILS.md` sections 4(b), 5, 6, 7. Unchanged and referee-confirmed: the gate description, costs, T1, T6,
the idealised-gate power numbers. New files: `sim_v2.py`, `sim_v2.out`, `sim_v2.jsonl` (4000 replications per cell,
seed 20261125). Every theorem below is "in M" (quadratic loss in per-class log2 lr, H width-free); none is a statement
about the network.

## 1. Corrections accepted

- T2 (wording): the PROTOCOL's stated reading (slope within [-max delta_p, -min delta_p]) fails in M unless H1 >= 0.
  It also touches SP's gated "falls": with a negative w_c the predicted sign can be wrong.
- T3: with proxy misfit e = l0 - l*_256 (1'He = 0), the loss increment at x is x e'H delta + x^2 delta'H delta/2. The
  v1 number 0.5625 is the e = 0 case.
- T5: the class optimum moves by loc_c = (H delta)_c/H_cc per doubling, not delta_c. It equals delta_c only for an error
  supported on c alone or a block-diagonal H. Every power statement uses the curvature share s_c = H_cc/kappa, not w_c.
- T7: base statement holds in M for the exact proxy optimum and equals |theta| <= tau only for linear drift; the
  transferred grid point is itself up to h/2 off. The per-class margin tau is a chosen definition (each class given
  its own Delta_c = kappa_c h^2/8), not a consequence.
- T8: withdrawn as a defence of the g-trend statistic. Its hypothesis (the whole loss surface width-free) is stronger
  than the null worth testing (optimum location width-free). Reproduced [numerical, `sim_v2.out` V1]: on the registered
  cubic law the v1 statistic rejects 0.999-1.000 at step 1 with delta_hat = -0.050; with curvature x 2^(-0.15x) and
  centre offset 0.5 / 1.0 it rejects 1.000 with delta_hat = +0.052 / +0.103 (referee: +0.052, +0.104).
- T9: a tautology in M; "token-resolution finite size depends on V/n, an exponent error does not" is [heuristic].
- "The idealised gate bounds the shipped gate's power" is [heuristic]; the shipped gate was not simulated.
- v1's se formula is dropped with the statistic.

## 2. The statistic: class optimum location

Per class c, width k, seed: the class's lr times 2^(d u), u in (-2, -1, 0, 1, 2), at the transferred base lr, the scan
centred on the class's proxy optimum (section 4). Four new runs per class, width and seed where the centre coincides
with a W2 run; five otherwise.
- Per width: cubic through the five seed-mean losses (4 parameters, 1 df); c*_k = its interior minimum,
  c = -b1/(b2 + sqrt(b2^2 - 3 b1 b3)). Exact for any cubic loss shape, so a cubic term or a curvature that changes with
  width leaves it unmoved [proved for cubic shapes; higher-order shape change still biases it, as it does the shipped
  gate, whose interpolant also reproduces cubics only].
- theta_c = sum_k a_k c*_k (OLS width slope). In M: theta_c = -loc_c.
- se: delta method on per-seed scores, s_i = -(db1 + 2c db2 + 3c^2 db3)/p''(c), t with n - 1 df.
  Closed form: Var c*_k = v'Cov(beta)v/p''^2, v = (0, 1, 2c, 3c^2); at the centre se(theta_c) = 0.425 sigma/(d kappa_c sqrt n)
  = 0.106 r/(d s_c sqrt n). Simulation sd against it: 0.050 [0.053], 0.027 [0.027], 0.009 [0.009] (r 0.1, d 1, n 16,
  s 0.05 / 0.1 / 0.3).
- Guard: "located" needs, at every width, an interior minimum inside the scan range and fitted curvature shown
  positive (one-sided t at 0.01). Otherwise no ratio is formed: this removes the heavy tail the referee found.
- Null: class optimum location width-free (theta_c = 0). Tests: trend, two-sided at 0.05/C; equivalence
  |theta_c| < tau, TOST at 0.05 a side.

Size under the referee's counterexamples [numerical, V1; nominal trend level 0.017]:

| case | d | located | trend (new) | within tau | v1 g-trend |
|---|---|---|---|---|---|
| registered cubic law, sd 0.3, n 16 | 1 | 1.000 | 0.014 | 1.000 | 1.000 |
| same, n 40 | 1 | 1.000 | 0.019 | 1.000 | 1.000 |
| same, n 16 | 0.5 | 1.000 | 0.018 | 1.000 | 0.162 |
| curvature x 2^(-0.15x), offset 0.5, s 0.3, r 0.1, n 16 | 1 | 1.000 | 0.016 | 1.000 | 1.000 |
| same, offset 1.0 | 1 | 1.000 | 0.016 | 1.000 | 1.000 |
| same, offset -1.0 | 1 | 1.000 | 0.011 | 1.000 | 1.000 |
| curvature x 2^(+0.1x), offset 1.0 | 1 | 1.000 | 0.018 | 1.000 | 1.000 |
| cubic and curvature trend together, offset 0.5 | 1 | 1.000 | 0.015 | 1.000 | 1.000 |
| curvature trend, offset 1.0 | 0.5 | 0.053 | 0.000 | 0.027 | 1.000 |

Last row: the optimum sits on the scan's edge, so the class is not located and nothing is claimed; re-centring at the
proxy optimum (section 4) removes it. Over all null cells of V2 the trend rate is 0.000-0.033 (nominal 0.017; the
excess sits at low curvature) and the equivalence rate at |theta| = tau is <= 0.061 (nominal 0.05). The
delta-method level is approximate, not proved.

## 3. Power under the corrected formulas [numerical; closed form in brackets]

loc = (H delta)_c/H_cc = 1/4, trend at 0.05/3, d = 1 (scan +-2 octaves), guard included:

| r | n | s 0.02 | 0.05 | 0.1 | 0.3 | 0.6 |
|---|---|---|---|---|---|---|
| 0.1 | 8 | 0.011 [0.123] | 0.634 [0.732] | 1.000 | 1.000 | 1.000 |
| 0.1 | 16 | 0.166 [0.329] | 0.987 [0.993] | 1.000 | 1.000 | 1.000 |
| 0.1 | 40 | 0.743 [0.812] | 1.000 | 1.000 | 1.000 | 1.000 |
| 0.3 | 8 | 0.000 | 0.005 [0.087] | 0.183 [0.359] | 1.000 | 1.000 |
| 0.3 | 16 | 0.001 | 0.067 [0.222] | 0.724 [0.801] | 1.000 | 1.000 |
| 0.3 | 40 | 0.008 | 0.520 [0.633] | 0.996 [0.999] | 1.000 | 1.000 |

The closed form (noncentral t on the delta-method se) overstates power where the guard bites (low s): it is reported
as failing there. Equivalence |theta_c| < tau shown at loc = 0, d = 1: r 0.1: 0.058 / 0.817 / 1.000 at s 0.05 / 0.1 / 0.3
(n 16), 0.589 / 0.999 (s 0.05 / 0.1, n 40); r 0.3: 0.002 / 0.824 / 1.000 at s 0.1 / 0.3 / 0.6 (n 16), 0.063 / 0.999
(s 0.1 / 0.3, n 40).

Seeds for trend power 0.8 at loc = 1/4 (closed form, fixed n, two-sided 0.05/3; 1.12 GPU-h per class-seed):

| r | d | s 0.02 | s 0.05 | s 0.1 | s 0.3 |
|---|---|---|---|---|---|
| 0.1 | 0.5 | 243 | 42 | 13 | 4 |
| 0.1 | 1 | 40 | 9 | 5 | 3 |
| 0.1 | 2 | 14 | 5 | 4 | 3 |
| 0.3 | 0.5 | 2159 | 348 | 90 | 13 |
| 0.3 | 1 | 328 | 55 | 16 | 5 |
| 0.3 | 2 | 101 | 19 | 7 | 4 |

Simulation at the tabulated n (guard included): 0.751 (r 0.1, d 1, s 0.05, n 9), 0.730 (r 0.3, d 1, s 0.1, n 16),
0.797 (r 0.1, d 2, s 0.02, n 14): 0.00-0.07 under the target; add about 15% seeds.
Optimum jitter nu = 0.1 octave (V4): size 0.017-0.019; power at loc 1/4 unchanged to 0.01 at n 16.

## 4. Classes, and which are powered

From structure (`roles.role_writes` and the graph; never names):
- Q0: matrices whose input stream has the token embedding as its only trained upstream writer (on dense: block 0's
  query / key / value reads).
- H: the logit writer. R: every other hidden matrix.
- E + G (token embedding, gains): not scanned.

Curvature shares are unknown at the demo shape. CPU shape, width 64 [numerical, referee's read of `work3/NUM/A.jsonl`;
9 rows there now, Q0 only]: Q0 cross-curvature share 0.044-0.06; first-order gain shares E 0.005, G 0.005,
Q0 0.016-0.020, R 0.26-0.31, H 0.62-0.67.
- R, H (s about 0.3-0.6 if curvature follows gain): powered at 8 seeds for r <= 0.3 (power 1.000, equivalence 0.82-1.0
  at 16 seeds for r = 0.3).
- Q0 at s = 0.05: r = 0.1 needs 9 seeds at d = 1 (10 GPU-h), 5 at d = 2; r = 0.3 needs 55 at d = 1 (62 GPU-h), 19 at
  d = 2 (21 GPU-h). At s = 0.02: 40 / 14 seeds (r 0.1), 328 / 101 (r 0.3). Equivalence for Q0 is out of reach at
  r = 0.3 at any registered seed count (0.000 at n 40, s 0.05, d 1; 0.057 at d 2).
- A larger step buys se proportional to 1/d, seeds about 1/d^2, but d = 2 scans +-4 octaves of the class lr: the cubic
  reading and finiteness must hold over that range (checked on the proxy pre-scan).
- E + G at share about 0.005: below every floor at any registered step and seed count. No statement is made about
  the embedding's or the gains' lr exponent. Inside R, a 1/4 error on one role reads (its curvature share of R)/4.

## 5. Registered design

P1 (no new runs). Gate 2.1 unchanged. Meaning: the base-lr optimum stays within grid tolerance. Not an exponent test.

P2 (new). Class location test on dense, Engine arm.
1. Proxy pre-scan (width 256 only): classes Q0, R, H; u d with d = 1, seeds `PROXY_SEEDS`; 36 runs, 0.55 GPU-h. Gives
   the class proxy optimum c0_c (scan centre, rounded to half an octave), kappa_c, and with phase P's r_hat the
   closed-form se.
2. Pre-scan rule, fixed before any wider scan loss is read: n_c = seeds for trend power 0.8 at loc 1/4, plus 15%,
   rounded up to 8 / 16 / 24 / 40. If n_c > 40 at d = 1: d = 2 where the proxy scan at +-4 is finite and its cubic
   misfit (1 df) is not shown at 0.05; if still > 40: the class is "not powered", no width runs, reported so. A
   proxy r_hat > 0.3 changes nothing else: seeds follow the rule (they grow as r^2); P1's registered power (computed
   at r = 0.3) is then reported as not met.
3. Runs: class x width in `WIDTHS[1:]` x `COMPARED[:n_c]` x the scan points (`arm_d_config` generalised to a width,
   `group_lr`). The 256 scans extend the pre-scan to the same seeds.
4. Looks: half of n_c, then n_c, shares 1/4 and 3/4 of every test's level (union bound). Stop when "within" or
   "trend" holds.
5. Divergences are evidence. A diverged scan run is a missing value. "Within" needs every run of every used seed
   finite. Per class, a one-sided Fisher exact test (level 0.005, outside the looks) compares diverged counts at the two
   upper scan points, 2048 against 256; rejection reads "the class's divergence edge moved down with width", reported
   with the trend verdict and counted as FAIL. Seeds with a diverged run are dropped from the location fit only when
   that test does not reject, and the drop count is reported. An optimum outside the scan range at a wider width gets
   two more points on that side (at most 3 times, as `EXTENSION_ROUNDS`), then "beyond range": FAIL, direction stated.
6. P4, role split: only inside a class whose trend is shown; its m roles each tested at (0.05/C)/m.

P3 (reduced vocabulary): dropped as a test. The referee's objection stands: at K = 16 block 0's readers see <= 17
vectors, so the fans the rounds single out cannot occur, and a shrinking trend can also come from a vanished H_cc.
A larger K (V_K a few hundred, fans still large) keeps the behaviour but then token-resolution finite size is of the
same order inside the grid (toy law about 0.9 K/n per doubling [numerical, toy]), and only its decay distinguishes
it: fitting theta x + A 2^-x inflates se 3.54 x, so for Q0 at s = 0.05 it needs 71 seeds (80 GPU-h) at r = 0.1 and
638 seeds (716 GPU-h) at r = 0.3 [V5], on a decay law that is not derived. Widths above the loaded count (20,519)
need n >= 32,768. No control at this budget separates token-resolution finite size from an exponent error for Q0.

Levels: per class the equivalence claim is at 0.05 a side; "every scanned class within tau" is an intersection-union
claim at 0.05; trend claims hold family-wise at 0.05 over the C scanned classes (approximately: the delta-method rate
reached 0.033 against 0.017 in the worst simulated null cell).

Cost on dense: pre-scan 0.55 GPU-h; R and H at 8 seeds 18.0 GPU-h (256 runs); Q0 by the rule: 9.0 (8 seeds) to 44.9
(40 seeds). Total 27.5-63.5 GPU-h, 5-11% of the 558 GPU-h plan.

Pseudocode: `sim_v2.py::location` is the verdict function to port into `experiments/verdicts.py` (inputs seeds x
widths x points); `se_closed` and `seeds_needed` are the pre-scan rule for `plan.py`.

## 6. What the current run set already supports

| statement | runs | status |
|---|---|---|
| Gate 2.1: base-lr optimum drift within +-tau, Engine; "falls", SP | existing | registered; relabel only |
| Regret of the transferred lr per width in nats, with interval: kappa_k (m*_k - m0)^2/2 - se(b)^2/4a from the block's quadratic (bias 4 r^2 Delta/(28 n) removed), against the grid point actually transferred and against the fitted proxy optimum | existing | analysis only |
| The same for SP, as the scale of what a wrong exponent costs | existing | analysis only |
| r_hat, kappa_hat per width; a width trend of kappa or of the cubic term (shape change) | existing | analysis only |
| Which class moved, any lr-exponent statement | P2: 27.5-63.5 GPU-h | new runs |
| Role inside a class | P4, on a shown trend | new runs |
| Token-resolution finite size against an exponent error | none at this budget | not available |

## 7. Interpretation

| P1 | P2, class c | reading |
|---|---|---|
| pass | every scanned class within tau | base and class optima fixed to +-tau over 256-2048, finite size included. Says nothing on E, G |
| pass | trend shown and within tau | a shift below tau: counted within, estimate reported |
| pass | trend, not within | the gate passed by dilution or cancellation; class c's optimum moves by theta_c per doubling: an lr-exponent error (c's own, or another class's through H_cg/H_cc) or finite size. Not separated |
| fail | every scanned class within | the base optimum moves but no scanned class's does: cross-curvature, E or G, an init / multiplier / eps / wd rule, or shape beyond cubic |
| fail | trend in c | as the third row, localised to c; split by role |
| any | divergence edge moved, or beyond range | FAIL for c with direction |
| any | not located / not powered | no statement for c; its lr is cheap to get wrong in this range only if kappa_c is shown small, which "not located" does not show |

## 8. Not separable

1. Any finite-size effect from an lr-exponent error, on 256-2048 at V = 50,304. For Q0, the class the earlier rounds
   point at, no affordable control exists (section 5).
2. Which class's exponent is wrong when H has cross terms: theta_c reads (H delta)_c/H_cc.
3. E and G; errors inside R on roles of small curvature share; errors below tau.
4. Init, multiplier, eps and wd exponents (lr scans only).
5. Shape changes beyond cubic across the scan range.

Open premises: r and the curvature shares at the demo shape (the pre-scan gives both); H width-free (the scan gives
kappa_c per width); Gaussian seeds.

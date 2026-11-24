# S3 (round 3, target 3): a width-transfer test that can fail informatively

Files here: `calibrate.py` / `calibrate.out` (noise from round 2's CPU grids; loaded token count from the declared
unigram), `sim.py` / `sim.out` / `sim.jsonl` (4000 replications per cell, seed 20261124, 85 s). Labels: [proved] =
algebra or normal theory under a stated model; [heuristic]; [numerical] = seeded simulation or a read of a file.
No number below is fitted into a rule; the noise model is an assumption with a bracket.

## 0. The registered gate, exactly

Paths: `experiments/demos/plan.py`, `experiments/verdicts.py` (not `demos/verdicts.py`), `experiments/release/analyze.py`,
`experiments/release/sweep.py`.

- Runs. Proxy 256: 9 half-octave points round the arm's centre, seeds 1-3 (`PROXY_SEEDS`), seed 1's best grid point is
  the transferred lr (`proxy_optimum`; up to 3 two-point extensions). Widths 512-2048: 7 points centred on it, seed 1
  (`W1`), same extension rule. Compared seeds 2..n+1 (`COMPARED`) run seed 1's finite block (`sweep.finite_block`: the
  consecutive half-octave points with finite loss round seed 1's best), look by look, `LOOKS` = 8/16/24/40.
- Statistic (`verdicts.optimum_drift`): theta = sum_k a_k m*_k, a = z/(z.z), z = centred log2 width: a = (-.3, -.1, .1, .3);
  m*_k = argmin of the local cubic interpolant (`exact_pieces`) through the expected losses on the block. Point
  estimate: the interpolant argmin of the finite seed means. Bounds: per width `argmin_reach` (slope and gap t-tests
  where every seed is observed, else certified sign tests), then `joint_reach` over the box; shares of the 0.05 level
  `DRIFT_LEVELS` = slope 0.006, gap 0.024, joint 0.015, sign 0.005 (proved level, `claims.DRIFT_LEVEL`, Gaussian seeds).
- Decision (`plan.drift_test`, `width_gate`): Engine "none": PASS iff both bounds inside +-TAU, TAU = h/(2D) = 1/12
  octave per doubling (`verdicts.drift_tolerance`: transfer over D = 3 doublings misses by |beta| D <= h/2, excess loss
  <= kappa h^2/8). SP "falls": upper bound < 0. FAIL = not shown. `BeyondGrid` decides without the test. muP: 3 seeds,
  descriptive. Looks: look k at `SPENDING` = 1/3/6/10 twentieths of each share, stop at the first pass (union bound).
- Registered noise law (`coupled_optimum.CALIBRATION_LAWS["cubic"]`): L = 1 + 2x^2 + cubic, sd 0.3 per run, tilt 0.1:
  kappa h^2 = 1, r = sigma/(kappa h^2) = 0.3. Registered power at drift 0: 0.80-0.96 (looks), size <= 0.002.
- Cost [numerical, `plan.cost_table`, `sweep.config_gpu_hours`]: a run is 0.0152 / 0.0354 / 0.0651 / 0.165 GPU-h at
  256 / 512 / 1024 / 2048 (one run at every width: 0.2807). Dense, 40 seeds: Engine 1,254 runs, 83.5 GPU-h (W2 1,182
  runs, 79.5); SP the same; muP 102 runs, 9.1; dense 176 GPU-h; all three variants 558 (641 with contingency).

What it tests: H0 |theta| >= tau against |theta| < tau, theta the base-lr optimum's OLS drift. Nothing in it reads
which group moved the optimum.

## 1. Model M and what each statistic reads

Classes c of trained groups; l = per-class log2 lr = m (base) + c (class multiplier, 0 in the arm as shipped);
x = log2(n/256). Near the optimum
  L_n(l) = L*_n + 1/2 (l - l*_n)' H (l - l*_n),   l*_n = l*_256 - delta x - phi(n),
delta_c = the engine's lr exponent for class c minus the right one; phi = finite-size shift (phi -> const as n -> inf).
H symmetric PSD, taken width-free. kappa = 1'H1 (base curvature), w = H1/kappa (sum 1), kappa_c = H_cc.

T1 [proved in M] Base optimum m*(x) = 1'H l*(x)/kappa, so drift theta = -w.delta - w.dphi/dx. The gate reads one linear
   functional of (delta + dphi/dx). Check [numerical, G7]: 200 random (H, delta, o), max error 2.8e-16.
T2 [proved; counterexample] w_c can be negative and exceed 1: H = [[1,-2],[-2,5]] (det 1) has w = (-1/2, 3/2);
   delta = (1/4, 0) drifts +0.125 (the wrong sign), delta = (0, 1/4) drifts -0.375 (outside [-1/4, 0]). So PROTOCOL's
   prediction rule ("the slope is read within [-max delta_p, -min delta_p]") is false in general. Strongest true
   replacement: it holds iff H1 >= 0 componentwise (e.g. H diagonal, or with nonnegative entries).
T3 [proved] Blind directions: any delta with 1'H delta = 0 leaves theta = 0 and the base-lr regret 0, yet costs
   x^2 delta'H delta/2 against per-class retuning (Cauchy-Schwarz: (1'H delta)^2 <= kappa delta'H delta). Example above:
   delta = (3/4, 1/4): drift 0, loss 0.5625 at x = 3 with kappa = 2 (9 x the gate's Delta = kappa h^2/8 = 1/16).
T4 [proved] Class gradient at the transferred point, g_c(x) = dL/dc_c at (m0, c = 0): g(x) = H(l0 - l*_256) + x H delta
   (+ H phi). Its width slope is H delta. theta = -(sum_c slope g_c)/kappa: the gate's drift is the sum of the class
   slopes; they can cancel.
T5 [proved] Conditional class optimum c*_c(x) = -g_c/kappa_c has slope -(H delta)_c/kappa_c = -delta_c - sum_{g != c}
   H_cg delta_g/H_cc: the class's own exponent error at full size, undiluted by w_c, exact when H is block-diagonal;
   with the class block of H measured, H^-1 slope(g) = delta exactly. Check [numerical, G7]: 5.6e-16, 5.3e-15.
T6 [proved] Planted arm = scan. An arm with class S's exponent shifted by +-d has, at width x and the transferred lr,
   D+- = L(+-d) - L(0) = +-d x g_S + (d x)^2 kappa_S/2. So D+ + D- = (d x)^2 kappa_S and D+ - D- = 2 d x g_S: option (c)
   at the zero-shot point is option (b)'s central difference with step a = d x. Check: 1.1e-14.
T7 [proved] Regret and drift are one margin. Regret of the exact proxy optimum at width k: R_k = kappa_k (m*_k -
   m*_0)^2/2; R_k <= kappa_k h^2/8 iff |m*_k - m*_0| <= h/2; for a linear drift the binding width is the last:
   |theta| <= h/(2D) = tau. The same holds per class: own-lr regret kappa_c (delta_c D)^2/2 <= kappa_c h^2/8 iff
   |delta_c| <= tau. So tau is the margin in exponent units too, with no new constant.
T8 [proved, nonparametric] If every rule transfers exactly, L_n(m, c) is width-free for all (m, c), so any functional
   (including a finite difference at any step a, whatever the cubic terms) is width-free. The quadratic model is
   needed only to read a trend as an exponent, not for the null.
T9 [proved: non-identifiability] From losses at widths 256-2048 on one corpus, (delta, phi) and (0, phi + delta x)
   give the same law of every statistic. Separation needs a restriction on phi (a decay inside the grid) or a second
   axis on which they differ. Token-resolution finite size depends on V/n; an exponent error does not (the Engine's
   rules as rendered do not read V: check this by rendering at the reduced V).

## 2. Noise model (assumption, to be replaced by the proxy seeds)

Per run: seed offset (cancels in every within-seed contrast) + iid sigma + per-seed optimum jitter nu (octaves).
r = sigma/(kappa h^2).
- CPU shape [numerical, `calibrate.out`; T = 128, B.S = 1024, 2 seeds, 7 quarter-octave points]: kappa = 0.18 (w64),
  0.13 (w256) nats/octave^2; sigma = 0.010-0.016 (w64), 0.018 (w256) nats (residual about each seed's quadratic /
  paired seed difference); r = 0.21-0.36 and 0.54-0.57; predicted 7-point vertex sd 0.04 and 0.10 octave (round 2
  quotes 0.13).
- Scaling to the demo [heuristic]. sigma = validation x run interaction (variance ~ 1/val tokens: 32,768 -> 10.5M,
  negligible) + data-order noise + init noise. Data order: linearised, variance ~ sum_t eta_t^2 Sigma/b. Lower end:
  tokens independent, b x 256, steps x 4: sd x 1/32. Upper end: Adam noise-dominated per coordinate (update noise does
  not fall with b), only the step count averages: sd x 1/2. Init noise: not reduced by batch, unknown; carried by nu.
  kappa at 512 steps unknown; take 0.13-0.5. Bracket: sigma 0.0003-0.009 nats, r from 0.003 to 0.28. Tables use
  r = 0.03, 0.1, 0.3 (the registered law, the top of the bracket) and 0.6 (CPU unscaled, stress); nu = 0 or 0.1.
- Replacement. From phase P (9 points x 3 seeds at 256): sigma_hat^2 = residual mean square of the seed x lr table after
  lr means, seed means and a per-seed linear tilt (14 df; sigma_hat/sigma in [0.69, 1.30] at 90%); kappa_hat = twice the
  quadratic coefficient of the seed-mean block. The scan's own first look gives kappa_c and its noise directly.
- The demo-shape probe has no lr sweep (REPORT line 22), so it checks none of this.

## 3. Loaded token count [numerical, declared unigram, `calibrate.out`]

Operational: V_step = #{v : B S p_v >= 1} (in the batch every step on average; same as T p_v >= 512) = 20,519.
Others: 1 - exp(-B S p_v) >= 1/2: 25,712; T p_v >= 256: 30,475; mass 0.5 / 0.9 / 0.99 in 246 / 11,030 / 35,043 tokens.
n > V_step needs n >= 32,768: 16 x the demo's widest, ~250 x its FLOPs per run. Out of budget. A top-K map (ids past
rank K -> one id) leaves "other" mass 0.72 / 0.66 / 0.61 / 0.55 / 0.50 at K = 16 / 32 / 64 / 128 / 256.

## 4. The options

Idealised gate in the simulation: seed-mean quadratic fit per width (7-point block, or the 3 points round the
centre = the local reading), delta-method se from per-seed scores, TOST at 0.05 a side. It bounds the shipped gate's
power from above (the shipped bounds are union bounds).

### Current gate (G0) [numerical; closed form beside]
P(pass) against the true drift theta (any mixture of -w.delta and finite size), n = 40:

| r | block | theta 0 | 0.04 | 0.0625 (= 1/4 x w 0.25) | tau | 0.10 | 0.125 |
|---|---|---|---|---|---|---|---|
| 0.1 | 3-pt | 1.000 | 1.000 | 0.987 [0.993] | 0.062 [0.046] | 0.000 | 0.000 |
| 0.3 | 3-pt | 0.999 | 0.929 [0.963] | 0.530 [0.553] | 0.051 [0.046] | 0.002 | 0.000 |
| 0.3 | 7-pt | 1.000 | 1.000 | 1.000 | 0.053 [0.046] | 0.000 | 0.000 |
| 0.6 | 3-pt | 0.835 [0.945] | 0.545 [0.632] | 0.235 [0.223] | 0.051 [0.045] | 0.011 | 0.001 |

[..] = refined closed form: se^2 = sum_k a_k^2 (Var b/4a^2 + v_k^2 Var a/a^2 + nu^2)/n averaged over the grid offset
q ~ U(-h/2, h/2). The plain form (no curvature noise) overstates the 3-point power (0.863 against 0.530 at r 0.3,
theta 0.0625); it matches the 7-point fit to 0.02.
Reading: (i) a 1/4 exponent error on classes of total weight < 1/3 has |theta| < tau and passes with probability
0.53-1.0; (ii) rules right with finite-size drift 0.10 fails with probability 1. Both failure modes of the brief.

### (a) widths above the loaded count / reduced vocabulary
- Statistic: fit u_k = c + theta x_k + A 2^-x_k (finite size halving per doubling, round 2 section 1.5) and test theta.
  [proved, G4] se(theta) with the decay term = 1.58 s on x = 0..3 against 0.447 s slope-only: 3.5 x (12 x the seeds).
  0.88 s on 5 widths, 0.56 s on 6, 0.29 s on 8. A decaying term biases the plain slope by -0.29 A on x = 0..3.
- The halving law is [numerical, toy]: V = 128: -0.72, -0.45, -0.22, -0.11 from n = 128, i.e. about -0.9 V/n per
  doubling. For that to sit under tau/2 at the proxy needs V <= 256/22, K about 12-16. With K = 128 the three demo
  doublings would still read -0.45, -0.22, -0.11.
- Full vocabulary: n >= 32,768; not runnable. Reduced vocabulary: new data path, no bigger models; the cost is in
  the design below (P3). It changes the task; only quantities T9 says are vocabulary-free carry over.
- Outcome meaning: a trend that survives K << n is not token resolution. It is still not shown to be an exponent.

### (b) per-class lr scan
- Statistic: per seed and width, the class's lr times 2^(+-a) at the transferred base lr, plus the centre run (W2 has
  it): g = (L+ - L-)/2a, k = (L+ + L- - 2 L0)/a^2. b = OLS width slope of g, kbar = width mean of k,
  delta_hat_c = mean(b)/mean(kbar).
- Null/alternative: trend test H0 slope(g_c) = 0 (t, exact for Gaussian seeds); equivalence H0 |delta_c| >= tau against
  |delta_c| < tau by Fieller: one-sided t-tests of E[b - tau kbar] < 0 and E[b + tau kbar] > 0 (linear in the per-seed
  data, so exact; both together imply kappa_c > 0).
- Theory: exponents right and no finite size: slope 0. Planted delta on c: slope kappa_c delta_c, delta_hat = delta_c
  (T5), whatever w_c.
- Power [proved in M + noise model]: sd(b) = sqrt(0.2 (r^2/2a^2 + kappa_c^2 nu^2)), se(delta_hat) =
  sqrt(0.1) r h^2/(a w_c sqrt n) = 0.079 r/(a w_c sqrt n) (nu = 0, kappa_c = w_c kappa). Simulation against closed form
  [G2]: trend power at delta 1/4, a = 1, r 0.3: n 8, w 0.1: 0.734 [0.725]; n 16, w 0.1: 0.973 [0.976]; n 8, w 0.2:
  0.999 [0.999]; size 0.045-0.054 [0.050]; equivalence size at delta = tau 0.035-0.052 (level 0.05).
  Least class weight for trend power 0.8 at delta 1/4 / equivalence power 0.9 at delta 0 (a = 1) [G8]:

  | r | n 8 | n 16 | n 24 |
  |---|---|---|---|
  | 0.03 | 0.011 / 0.038 | 0.007 / 0.025 | 0.006 / 0.021 |
  | 0.1 | 0.037 / 0.125 | 0.024 / 0.086 | 0.019 / 0.070 |
  | 0.3 | 0.111 / 0.379 | 0.072 / 0.255 | 0.057 / 0.207 |
  | 0.6 | 0.222 / 0.758 | 0.144 / 0.509 | 0.115 / 0.414 |

  Power goes as a w_c/r: a = 2 halves every entry, a = 1/2 doubles it.
- Cost: 2 runs per class, width and seed: 0.56 GPU-h per class-seed. Three classes, 8 seeds: 192 runs, 13.5 GPU-h;
  16 seeds: 384 runs, 26.9 GPU-h. New runs; the machinery exists at the proxy only (`plan.arm_d_config`'s `group_lr`).
- Limits: reads lr rules only; finite size enters as H phi exactly like an exponent (T9); a flat class (kappa_c ~ 0)
  is undetermined, and then its exponent error is cheap by T7.

### (c) planted wrong exponent
- At 256 a planted arm is the Engine arm (lr ~ (256/n)^(1 -+ d)): it shares the proxy runs.
- Drift version: slope(planted) - slope(engine) = -+ w_S d: it measures w_S (the gate's sensitivity), not the engine's
  exponent, and finite size cancels only to first order in d [heuristic]. P(both planted arms separated), d = 1/4 [G1]:

  | r, block | n | w 0.05 | 0.1 | 0.2 | 0.3 | 0.5 | 0.7 |
  |---|---|---|---|---|---|---|---|
  | 0.1, 3-pt | 8 | 0.05 | 0.42 | 0.93 | 1.00 | 1.00 | 1.00 |
  | 0.3, 3-pt | 8 | 0.00 | 0.01 | 0.06 | 0.21 | 0.52 | 0.72 |
  | 0.3, 3-pt | 40 | 0.01 | 0.23 | 0.82 | 0.98 | 1.00 | 1.00 |
  | 0.3, 7-pt | 8 | 0.22 | 0.91 | 1.00 | 1.00 | 1.00 | 1.00 |
  | 0.6, 3-pt | 40 | 0.00 | 0.01 | 0.14 | 0.43 | 0.79 | 0.90 |

  Closed-form lower bound 2 Phi(w d/se - t) - 1, se = sqrt(0.4 r^2 h^2/(S2 n)), S2 = 28 (7-pt), 2 (3-pt): within 0.05
  on the 7-point rows; the 3-point rows fall short of it for the curvature-noise reason above.
- Cost: 2 arms x 3 widths x 7 points = 3.72 GPU-h per seed; 40 seeds 149 GPU-h (1,680 runs), 8 seeds 30 GPU-h.
- Against (b) [proved in M]: z for d = 1/4 is 1.12 w sqrt(n)/r (3-pt) or 4.18 (7-pt) for (c), 3.16 a w sqrt(n)/r for
  (b) at 0.56 GPU-h per seed: (b) is 52 x (3-pt) or 2.2 x (7-pt) cheaper per unit z^2, and reads delta, not w.
  Use (c) only as the scan (T6).

### (d) regret at the transferred lr
- Estimand: R_k = E L_k(m0) - min_m E L_k(m). No new runs: W2 has the block and the zero-shot point.
- Estimators at true regret (2u/h)^2 Delta [G3, 7-point block, in units of Delta; sim mean +- sd]:

  | r, n | u | true | grid min | parabola | parabola, corrected | cross-fit |
  |---|---|---|---|---|---|---|
  | 0.3, 8 | 0 | 0 | 0.000 | 0.0016 [bias 0.0016] | -0.000 | -0.07 +- 0.53 |
  | 0.3, 8 | 0.125 | 0.25 | 0.02 | 0.252 +- 0.04 | 0.250 | -0.23 +- 0.85 |
  | 0.3, 40 | 0.25 | 1 | 0.21 +- 0.30 | 1.001 +- 0.04 | 1.001 | -0.01 +- 0.52 |
  | 0.3, 40 | 0.5 | 4 | 4.01 +- 0.54 | 4.000 +- 0.08 | 4.000 | 4.00 +- 0.78 |

  [proved] Grid-based estimators (grid min, cross-fit) read regret against the best grid point: exactly 0 for
  |u| < h/2 on the mean curve, so they cannot see regret below Delta. The parabola estimator b^2/4a is biased up by
  sigma^2/(2 kappa n sum u_j^2) = 4 r^2 Delta/(28 n) (0.0016 Delta at r 0.3, n 8; sim 0.0016), removed by subtracting
  se(b)^2/4a. Cross-fitting is biased low and 6-20 x noisier.
- Test: by T7 "R_k <= Delta_k at every width" is |m*_k - m*_0| <= h/2 at every width (intersection-union, no
  multiplicity). At the last width it is the gate's margin; power equals the gate's to 0.01-0.07 (G3 test rows:
  r 0.3, n 40, 3-pt, theta 0.0625: 0.565 against the gate's 0.530).
- So (d) with the protocol's Delta is a reparametrisation of gate 2.1, not a new test. Worth keeping from it: report
  R_k in nats with its interval (parabola estimator), beside SP's zero-shot regret. An absolute margin in nats would
  differ, but no theory-derived one exists.

### (e) others
- Difference in differences against muP: muP's update exponents equal the Engine's on every dense group
  (`predictions`: muP "none", no mismatched updates), so the contrast tests no exponent. Against SP: finite-size terms
  depend on the arm's embedding / read lr relation (round 2 section 1.5: frozen against trained embedding flips the
  sign), so they do not cancel [heuristic negative, no theorem].
- TOST with a registered margin: gate 2.1 already is one (tau), and T7 carries tau to class exponents.
- Vocabulary contrast (the second axis of T9): the same class scan on a top-K corpus. An exponent error predicts the
  same delta_hat_c on both corpora; token resolution predicts it shrinks like K/n.
- Hierarchy: gate first, class scan always (it is cheap and the gate's pass is otherwise uninterpretable), split a
  class by role only where its trend is shown.

## 5. Recommended registration

P1 (keep; relabel). Gate 2.1 unchanged (statistic, tau, looks 8/16/24/40, spending, level proof). Registered meaning:
"the transferred base lr stays within the grid's tolerance over three doublings". Not a test of exponents. Add the
regret R_k in nats with a 90% interval (corrected parabola estimator) for Engine and SP.

P2 (new, primary for exponents). Class scan of the Engine arm, dense.
- Classes: the partition of the engine's lr groups by structural role kind, from `roles.role_writes` (never names),
  pooled to C = 3 on dense: groups reading token ids and gains (lr n^0), hidden matrices (lr n^-1), the logit writer.
- Runs: for class c, width in WIDTHS, seed in COMPARED[:n], sign in +-: `config(variant, "engine", width,
  proxy_optimum, seed)` with `group_lr = {g: sign * SCAN_STEP for g in class}`, SCAN_STEP = 1 octave. Centre runs are
  W2's zero-shot points. Pilot: seed 2 first; if a +1 run diverges at any width the class runs at SCAN_STEP = 1/2
  (decided on divergence only, before any loss is read).
- Looks: n = 8 then 16, shares 1/4 and 3/4 of each test's level (union bound, as `SPENDING`).
- Per class, at tau = `plan.TAU`: (i) equivalence, each side at 0.05 x share; (ii) trend, two-sided at (0.05/C) x share.
- Cost: 13.5 GPU-h at 8 seeds, 26.9 at 16 (192 / 384 runs): 2.4-4.8% of the 558 GPU-h plan.

P3 (new, the separation arm; optional if the budget is tight). P2 repeated on the top-K corpus, K = 16: proxy grid
9 x 3 runs, then centre + 6 scan runs per width and seed, 8 seeds: 27 + 224 runs, about 16.1 GPU-h. Statistic per
class: delta_hat_c^K, and the paired-free contrast delta_hat_c^V - delta_hat_c^K (independent runs, se in quadrature).

P4 (on failure only). A class whose trend is shown is split by role (same runs per sub-class, 8 seeds): gatekeeping, so
no extra level.

Total new: 30-43 GPU-h on dense (5-8% of plan).

Pseudocode (`verdicts.py`):

    def class_scan(plus, minus, centre, axis, step, tolerance, level, trend_level):
        """plus/minus/centre: seeds x widths losses (complete seeds only; a diverged run -> "undetermined")."""
        g = (plus - minus) / (2 * step)
        k = (plus + minus - 2 * centre) / step**2
        z = axis - axis.mean(); a = z / (z @ z)
        b, kbar = g @ a, k.mean(axis=1)                     # per seed
        lo = lambda v, q: interval(v, q)[0]; hi = lambda v, q: interval(v, q)[1]   # one-sided t bounds, n - 1 df
        return {"delta": b.mean() / kbar.mean(), "curvature": kbar.mean(),
                "within": hi(b - tolerance * kbar, level) < 0 and lo(b + tolerance * kbar, level) > 0,
                "trend": abs(b.mean()) / (b.std(ddof=1) / sqrt(len(b))) > t_isf(trend_level / 2, len(b) - 1),
                "flat": lo(kbar, level) <= 0}

`plan.py`: `SCAN_STEP = 1`, `SCAN_LOOKS = (8, 16)`, `SCAN_SPENDING = (Fraction(1, 4), Fraction(3, 4))`, phase "S" after
W2's first look listing the runs above (`arm_d_config` generalised to a width), `scan_gate(rows, variant, cls)`
calling `class_scan` at `COMPARED[:n]` with `level = LEVEL * share`, `trend_level = LEVEL * share / C`, stopping at
the first look where "within" holds; the regret line from `verdicts` (b^2/4a - se(b)^2/4a per width on the block).

## 6. Interpretation

| P1 gate | P2 class c | P3 (top-K) | reading |
|---|---|---|---|
| pass | within tau, every class | - | lr exponents right to +-tau per class at 256-2048, finite size included; the strongest positive statement available |
| pass | trend in some class | same delta_hat | the gate passed by dilution or cancellation (T1-T3); an exponent error or a non-token finite-size effect in that class; not separated |
| pass | trend | delta_hat shrinks toward 0 | token-resolution finite size in that class; exponent not contradicted |
| fail | within tau, every class | - | the base optimum moves but no class's own optimum does: cross-curvature (H off-diagonal), an init / multiplier / eps / wd rule, or non-quadratic shape; lr exponents not implicated |
| fail | trend in class c | same delta_hat | exponent error or non-token finite size in c, size delta_hat_c; split by role (P4) |
| fail | trend in class c | shrinks | token resolution; the failure is not an exponent error |
| any | flat (kappa_c not shown > 0) | - | undetermined for c; its lr error costs little there (T7) |

Power at the budget (G5, looks): P2 equivalence at delta 0 passes with probability 1.00 (w 0.2), 0.96 (w 0.1), 0.18
(w 0.05) at r 0.1; 1.00 (w 0.5), 0.56 (w 0.2), 0.02 (w 0.1) at r 0.3. Trend at delta 1/4, 16 seeds: 1.00 / 1.00 / 1.00
(r 0.1; w 0.2 / 0.1 / 0.05) and 1.00 / 0.97 / 0.46 (r 0.3). P1 with looks, 3-point reading: pass 1.00 / 0.98 / 0.49 /
0.035 at theta 0 / 0.04 / 0.0625 / tau (r 0.3), mean seeds 15 / 23 / 35 / 40.

Illustration [G6, n 16, r 0.1]: hidden +1/4 at w_H 0.2: gate passes 0.986, scan reads +0.250 and shows the trend with
probability 1. Emb -1/4 with hidden +1/8 (cancelling): gate passes 1.000, scan reads -0.250 and +0.125. Rules right
with a finite-size shift on one class: gate fails with probability 1, scan localises it and reads it as -0.33: the
scan alone does not separate it (T9).

## 7. What cannot be separated at this budget

1. An exponent error from a finite-size effect that does not depend on the vocabulary and does not decay inside
   256-2048 (the head count grows 4 -> 32 with width at head dim 64; depth; the mean collapse). Any trend P3 leaves.
2. Whether a trend that vanishes at K = 16 would also vanish at V = 50,304 for n >> 20,519: not runnable.
3. Errors along H's null directions, and on flat classes: invisible, and by T7 cheap in this range.
4. Init, multiplier, eps and weight-decay exponents: the scan moves lr only. They show as a P1 failure with every
   class within tau, unlocalised. (A scan of eps / wd multipliers is the same design; `group_lr` has no analogue yet.)
5. Errors below tau per class; and a class of weight under the table's floor (w < 0.09 at r 0.1, < 0.26 at r 0.3 for
   equivalence at 16 seeds).
6. The quadratic reading (T4-T7) outside a neighbourhood: a = 1 octave is not small. The null (T8) is unaffected; the
   conversion of a trend into exponent units is.

Assumptions to check: H width-free (the scan gives kappa_c per width: test its trend); Gaussian seeds (as
`GAUSSIAN_DRIFT_SEEDS`); the rendered rules do not read V (render at K); the noise bracket (section 2).

## 8. Flags on the givens

- `verdicts.py` is `experiments/verdicts.py`; `release/analyze.py` is `experiments/release/analyze.py`.
- PROTOCOL's prediction rule (slope within [-max delta_p, -min delta_p]) is false without H1 >= 0 (T2).
- The registered noise law (r = 0.3) sits at the top of the scaled CPU bracket; the CPU value unscaled is 0.2-0.6.
- Round 2's n_res (33, 66, 138, 419) is not reproduced by the literal formula in its text on the declared table
  (`calibrate.out` prints a different count); not used here.

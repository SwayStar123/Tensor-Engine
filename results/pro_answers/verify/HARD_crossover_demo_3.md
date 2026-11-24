# HARD_crossover_demo_3: referee

Referee of `results/pro_answers/HARD_crossover_demo_3-claude.txt` (branch `claude/modest-planck-s9gabm`, 4f14797) against
its brief (`pro-answers`), round 2's referee (`cl-ref-crossover-demo-2`), the demo-shape probe (`cl-probe-demo-fans`),
`experiments/demos/PROTOCOL.md` and `experiments/release/PROTOCOL.md` (gate 2.1) and PR #418 at its head 3999f38.
Independent of the authors: every number below is re-derived by hand or produced by the scripts in
`HARD_crossover_demo_3.d/` (README there). None imports their code, and their referee notes are not used. Nothing is
fitted.

**Bottom line.** The mechanism, the rate bound, the lr-optimum identity, the counterexample pair and the refusals stand.
Seven things do not stand as written:

1. The floor h ≥ 37.7 is an init statement, not "any step". The 28.6 version rests on a measured eigen-share. A
   worst-case floor from declared inputs alone is proved below and replaces both past init.
2. "Collapse excluded for 12-30 steps" excludes a fan of 43, which is above the readers' own floor, under one off-diagonal
   model. The worst-case floor excludes the deeper reads' collapsed level (P_eff ≤ 6) through step 31, for any cotangent.
3. "No group-local statistic fixes w" is too wide. In the answer's own class the missing quantity is the group's own
   lr curvature at the shared optimum: group-local as a function, global only through the operating point.
4. The four-run estimator at steps of ½ is biased by 1.9× and 4.3× on the answer's own pair (stated: 10-25%).
5. The gate's pass rates under a diluted error are the idealised gate's. The shipped gate at r = 0.3 passes a ¼ error
   on weight ¼ with probability 0.02, not 0.53-1.0.
6. The class scan's error control holds only where each class curve is cubic over four octaves. On a flat-bottomed
   curve a true shift of ¼ reads 0.01-0.09, so it declares "within". The demo protocol already rejected this kind of
   statistic for gate 2.1.
7. The engine rule amends objects PR #418 does not have, puts demo-specific numbers from a heuristic map into a Stated
   text, and has the engine emit a test's class partition.

Round 3 also leaves out the one option that separates an exponent error from a finite-size effect at the demo shape:
round 2's referee's step-level test (§5).

## How it was checked

- **Hand**: T1.2, T1.4-T1.6, T2.1-T2.3, the four-run estimator's variance, M1-M6, the scan's standard error, costs.
- **Executed, shipped arm**: `plan.config("dense", "engine", ...)`, `arms.build`, `torch.optim.AdamW` on the engine's
  groups as `release/train.py`, float64, real text, 8 × 128, 40 updates, 5 runs (`f1_exec.py`).
- **Executed, engine path**: a three-group network rendered by `trace` / `derive_for` / `parameterize`, stepped by
  `EngineOptimizer(ADAM)`, float64, 96 seeds (`f2_exec.py`); its class curves (`f3_curves.py`).
- **Executed, shipped gate**: `power.runs`, `plan.look`, `plan.width_gate` (`verdicts.optimum_drift`, looks 8 / 16 / 24 /
  40 at 1 / 3 / 6 / 10 twentieths) on model M, 300 draws per cell (`gate_shipped.py`).
- **numpy**: `f1_floor.py`, `f2_identity.py`, `f3_scan.py`, `probe_read.py`.
- **Corpus**: a fourth shard (FineWeb-Edu `sample/100BT/003_00000`, 16M tokens, the release tokeniser and split).
- **Controls**: one or more per central claim, named beside its result. Each fired.
- **Not run**: nothing trained at 256 × 1024 (the probe's JSON is read), no GPU, no lr sweep on the Llama arm, the
  answer's `w1`/`w3` rebound, its NUM/ harness row sums, P1b's estimator.

## Verdicts

| # | Claim | Verdict | Basis |
|---|---|---|---|
| V1 | block 0's token readers do not share the stream's mean; embedding steps at base, writers at 256× base | CORRECT | §1: executed lr ratios 1 and 256 (704 for `w2`) at widths 128, 256; mean share within 5% of init over 40 updates. Control: block 2's `w1` input reaches 0.93 by update 8 |
| T1.2 | rate bound on the mean share | CORRECT (proved) | §1: hand, with a tighter constant; 0.0094, 0.0143, 0.0385, 0.0573 at t = 4, 8, 16, 20; holds in 5 of 5 runs with a factor 4 to spare at t = 16 |
| T1.6 | floor P_eff ≥ 1/p_max = 24.65, h ≥ 37.7, "any cotangent at any step" | CORRECT at init for cotangents independent of the table; "any step" NARROWED | §1: 24.50 on this shard; executed sign step 0.0405-0.0436 against c_max/P 0.0408-0.0415. Control: a common feature component of 0.05 reads 0.057-0.074 |
| T1.6 | "proved floor h ≥ 28.6 with the measured Gram" | NARROWED | arithmetic right; it is a bound given a measured eigen-share (64 held-out sequences, t ≤ 32), not a derived floor |
| T1.2 | collapse excluded for 12 (signal) to 30 (white) steps at 2⁻⁸ | arithmetic CORRECT (13 / 34 with the exact per-step c_A); as an exclusion of collapse NARROWED | §1: the map reproduces (s 0.030, 0.174); 43 is above the floor 37.7. Replacement: worst-case floor, P_eff ≥ 18.1, 12.2, 8.4, 5.8 at t = 8, 16, 24, 32 |
| T1.4, T1.5, T1.7 | fan identities; no 1/n term in the executed step | CORRECT | §1: hand; executed white step 0.0070-0.0083 against 0.0072-0.0081 |
| V2, V3 | probe reads: smallest cell, step factors 1.15 / 1.10 / 1.06, width trend | CORRECT | `probe_read.py` on the probe's JSON |
| T2.1 | s*(δ) − s₀ = −w·δ, w = H1/1ᵀH1 | CORRECT (proved); its range NARROWED | §2: remainder 0.06 ε²; EngineOptimizer, 96 seeds, two networks: six of six groups within 3 se. Controls: diagonal and gradient shares miss at first order; another group's weight misses by up to 23 se. On the answer's network A the shift per unit δ is 0.139, 0.095, 0.056 at δ = −0.1, +0.1, +0.5 |
| T2.3 | weights unbounded and of either sign | CORRECT | hand |
| T2.6 | no group-local statistic determines w | NARROWED to: no step-1 or lr-free statistic or share | §2 |
| T2.7 | the pair: 0.116 and 0.825 at matched step-1 statistics | CORRECT | §2: 0.1143 and 0.8243 from the printed 4-digit parameters; statistics equal to 5 digits |
| §2.5 | four-run estimator: sd r/(8ab); 4 seeds at r = 0.3 | CORRECT | §2: 0.0500, 0.1498 |
| §2.3, §2.5 | "stencil bias 10-25% at half- to one-octave steps" | REJECTED as a general figure | §2: 0.49 for 0.114 and 1.56 for 0.824 at ½ on the answer's pair; at most 10% on an engine-rendered network |
| §2.4 | crossover channel per unit weight; \|w\| ≤ 2τ keeps it inside τ | arithmetic CORRECT; its premise (iv) fails in the answer's own pair | §2 |
| M1-M6 | what the gate reads | CORRECT | hand |
| V5, §3.2 | gate pass rates under dilution (0.999 / 0.929 / 0.530 / 0.051 / 0.002 at r = 0.3) | REJECTED for the shipped gate at r = 0.3; CORRECT at r = 0.1 | §3: shipped 0.933 / 0.300 / 0.023 / 0.000 / 0.000 |
| V5 | a finite-size drift of 0.10 fails with every rule right | CORRECT | §3: 0 of 300 pass at both noise levels |
| P1 | keep gate 2.1 as a tolerance check on the transferred lr | CORRECT in content; NARROWED against PR #418 | §3, §5 |
| P1b | transfer regret in nats | CORRECT (bias κ Var(m̂)/2 by hand); estimator not run | §3 |
| P2 | class scan: levels hold (in cubic M) | CORRECT in M | §3: "within" at θ = τ at most 0.050; FAIL at most 0.019 against 0.0167 (4000 draws) |
| P2 | class scan as a registered test | REJECTED | §3: the statistic is not the optimum's slope off cubic curves |
| §3.4 | cost 34-79 GPU-h | arithmetic CORRECT; NARROWED | §3: 101 with R and H at the 16 seeds §3.5 allows |
| §3.5 | power: R and H at 8-16 seeds, Q0 only at low noise | CORRECT in M with the stated curvature shares; the shares UNVERIFIED | §3 |
| V6 | no design at this budget separates exponent error from finite size for Q0 | NARROWED to designs that read the lr optimum | §5 |
| §4 | emit the floor with no crossover | NARROWED: at init, as a certified end of PR #418's span | §4 |
| §4 | emit the class partition with each derivation | REJECTED | §4 |
| §4 | refuse a trained fan, any per-group weight, any drift | CORRECT | §4: already PR #418's behaviour |
| §4 | Stated texts | REJECTED as written | §4 |

## 1. Block 0's token readers (focus 1)

- **Constants** (`f1_floor.py` A): π₂ 0.007769 (1/π₂ 128.7), π₂/π₃ 32.33, 1/p_max 24.50; 20,644 tokens with one expected
  occurrence per step. The answer has 0.0077317, 32.73, 24.65 and 20,519 on its shard: within 1.3%.
- **Mechanism, executed** (`f1_exec.py`; widths 128 and 256, 2⁻⁸ and 2⁻⁷, 5 runs). The embedding's and block 0's
  attention gain's lr are base × 1.000; every matrix's lr × fan-in is 256 base (704 for `w2`); betas (0.9, 0.95) on
  every group. On a fixed probe batch the token readers' mean share stays within 5% of its init value (0.0093 →
  0.0096) and their Gram's top eigen-share within 1.5% (0.0536 → 0.0536) over 40 updates. Control: block 2's `w1` input goes
  0.013 → 0.93 by update 8.
- **T1.2, hand.** Adam moves a coordinate by at most a_t = Σ_k lr_k c_A(k) (β₁² < β₂; decoupled decay only rescales).
  With N(e) = √n e/‖e‖: ‖N(e + Δ) − N(e)‖ ≤ √n ‖Δ‖/√(‖e‖‖e + Δ‖), so each feature moves by at most √n b/√(1 − b),
  b = a√n/‖e‖, and the gain multiplies the share by at most ((1 + a)/(1 − a))². The answer's 2a is this with slack.
  Executed: the largest entry move is 0.99999 a_t (premise tight), s is 0.0096 against the bound 0.042 at t = 16.
- **The floor.** For a token-summed cotangent a independent of a Gaussian table, the sign step's own-output change is
  n⟨s⟩(1 + (2/π)(n − 1) R), R = Σ_u (c_u/P) a_u²/Σ_u a_u² ≤ c_max/P, at any n (hand: E[E_uj sign(Σ_v a_v E_vj)] =
  √(2/π) a_u/‖a‖). Executed sign steps at n = 256 on real counts (3 seeds): white 0.0070-0.0083 (identity
  0.0072-0.0081), token-blind mean 0.025-0.033 (0.031), top token alone 0.0405-0.0436 (c_max/P 0.0408-0.0415). So the
  floor is exact and attained, and the executed step carries no 1/n term (T1.7).
  - Control: with a common feature component of weight 0.05 the token-blind mean reads 0.057-0.074 and at 0.2 it reads
    0.21-0.24, above c_max/P. Orthogonality is load-bearing.
  - **Not "any step".** Orthogonality is exact only for a fresh table in the width limit. A cotangent that depends on
    the features is bounded by the Gram's top eigen-share instead, which at init is 0.0461 at n = 256 and 0.0445 at
    1024 (h ≥ 33.1, 34.3), not 0.0415. Past init neither is derived. The 28.6 uses the probe's measured 0.053.
- **"Collapse excluded for 12-30 steps."** The map reproduces: a fan of 43 needs s = 0.0300 under a token-blind mean
  and 0.174 under white cotangents, excluded through t = 13 and 34 at 2⁻⁸ (9, 19 at 2⁻⁷; 22, 61 at 2⁻⁹) with the
  per-step c_A; the answer's 12 / 30, 8 / 17 and 20 / 56 use c_A ≤ 1.165. But 43 is no collapse for these reads: their
  proved floor is 37.7 and their init level is 50, while the collapsed reads sit at P_eff 1-16 at t = 8 and 1-6 from
  t = 16 (probe). And a mean share does not bound a fan: aligning the two commonest tokens' rows raises the top
  eigen-share by p₂ and the mean share only by 2 p₁p₂.
- **Strongest true replacement: a worst-case floor from declared inputs** (`f1_floor.py` E; proved). For every
  cotangent, batch and dataset, while only Adam's per-coordinate bound holds,

      1/P_eff,t ≤ λ_max(S_t)/tr S_t ≤ ((1 + a_t)/(1 − a_t))² (√λ₀ + (Σ_u (c_u/P) b_u²/(1 − b_u))^½)²,   b_u = a_t √n/‖E₀,u‖,

  λ₀ the init Gram's top eigen-share on the batch. Proof: Rayleigh; ‖C^½ N(E_t)‖_op ≤ ‖C^½ N(E₀)‖_op + ‖C^½ (N(E_t) −
  N(E₀))‖_F with the row bound above; the gain's operator norm over its least entry.

  | base lr | P_eff ≥ at t = 4, 8, 12, 16, 24, 32 (n = 256) | above 16 / 6 / 2 through t = |
  |---|---|---|
  | 2⁻⁷ | 19.6, 15.1, 10.4, 7.2, 3.6, 1.9 | 7 / 18 / 31 |
  | 2⁻⁸ | 20.6, 18.1, 14.9, 12.2, 8.4, 5.8 | 10 / 31 / 56 |
  | 2⁻⁹ | 21.2, 19.8, 17.9, 16.2, 13.2, 10.8 | 16 / 56 / 106 |

  n = 1024 differs by under 4%. So the deeper reads' collapsed level (≤ 6 from t = 16) is excluded for the token
  readers through t = 31 at 2⁻⁸ with no model of the cotangent or of the off-diagonals. Executed (shipped arm, 5 runs,
  41 probes each): the bound holds at every step; the measured eigen-share does not move, so the bound is loose by a
  factor 1.7 at t = 16 and 5 at t = 40. Control: block 2's `w1` input exceeds it from update 3-4 (0.93 against 0.064 at
  t = 8). Like the answer's bound it is vacuous from t ≈ 60: no whole-run exclusion is proved (the answer's X2
  stands).
- **Probe** (`probe_read.py`): 603 cells, least 25.98 (pooled) and 26.66 (row), largest pooled 2786; step factors at
  t = 8-16: median 1.151 / 1.096 / 1.062, 90th percentile 1.359 / 1.245 / 1.213 at 256 / 512 / 1024. All as quoted. In
  step size that is a fall of 0.071 and 0.046 octaves over the two doublings at the median (0.126, 0.037 at the 90th
  percentile): about τ, read directly at the step.
- T1.5 is a ratio of expectations (hand: with D_u = c_u μ_u + √c_u σ_u z both sums are linear in the two parts).

## 2. The lr-optimum identity (focus 2)

- **T2.1, hand.** g(s, δ) = 1ᵀ∇F(s1 + δ) has ∂_s g = 1ᵀH1 > 0 and ∂_δ g = (H1)ᵀ: the implicit function theorem gives
  ds*/dδ = −H1/1ᵀH1. `f2_identity.py` A, six random non-quadratic F on four groups, 30 directions:
  |shift + w·δ|/ε² is 0.058-0.063 at ε = 0.2 to 0.025 (second order). Controls: H_gg/tr H as the weight misses by 5.8%
  of ε and the gradient share by 13%, against 0.02% for the identity.
- **The pair** (`f2_identity.py` B, own recursion). Group 0's gain 1.47091, own curvature 0.57188, own noise 0.06045,
  gain share 0.3253, row share 0.0764-0.0765 and L₀ 2.9487 in both networks; s* −2.256 and −2.745; w₀ 0.1143 and 0.8243
  (the answer's 0.116 and 0.825 carry more digits of the parameters). CORRECT.
- **What the pair shows, and what T2.6 does not.** (H1)₀ is group 0's share of its mode's rate times that mode's
  curvature in the shared lr: one function of the shared lr, the same in A and B. It reads 0.00149 at s*_A and 0.01726
  at s*_B, and 0.00556 in both at a common lr (control). The whole gap is the operating point, which the rest of the
  network sets, and c (0.01305, 0.02094), the shared curve's curvature, which gate 2.1's runs measure. T2.6's family
  only says a share needs its denominator. So: no step-1 or lr-free statistic or share fixes w (T2.7, correct), and the
  missing quantity is the group's second-order lr response at the shared optimum, not something non-local in kind.
- **First order is not the demo's range.** In network A the shift per unit δ is 0.112 at δ = 0.01, 0.139 at −0.1,
  0.095 at +0.1 and 0.056 at +0.5. §2.4's channel has δ from 0.05 to 0.56 octaves: its premise (iv) fails in the
  answer's own example by a factor 2. The table is arithmetic per unit weight, as the answer says, and no more.
- **Four-run estimator.** Noise: per-seed sd 0.0500 and 0.1498 at r = 0.1 and 0.3 with a = b = ½ (r/(8ab)); 4 seeds
  resolve 0.17 at 2 se, 9 give ±0.05 (iid). CORRECT. Bias (`f2_identity.py` C, no noise, exact c):

  | step a = b | ⅛ | ¼ | ½ | 1 | true |
  |---|---|---|---|---|---|
  | A | 0.132 | 0.192 | 0.493 | 2.00 | 0.114 |
  | B | 0.875 | 1.024 | 1.564 | 2.94 | 0.824 |

  At the recommended ½ it reads 4.3× and 1.9× the weight, and it would call A's 0.114 above 0.17. Smaller steps cost
  seeds as (ab)⁻²: at ⅛ the same precision needs 256× the runs.
- **Executed, engine-rendered network** (`f2_exec.py`: embedding → hidden → ReLU → read, rules tok lr 1, hidden and read
  lr n⁻¹; EngineOptimizer(ADAM); 96 seeds, common random numbers; planted δ = ±½ on one group's lr; seed bootstrap se):

  | network | group | four-run w at ½ (c: the shared curve's cubic fit) | at ¼ | direct shift per unit δ | gap at ½ |
  |---|---|---|---|---|---|
  | rendered rule | embedding | 0.328(9) | 0.300(26) | 0.361(10) | +0.033(11) |
  | | hidden | 0.272(9) | 0.236(25) | 0.247(24) | −0.024(25) |
  | | read | 0.328(9) | 0.319(26) | 0.328(19) | 0.000(21) |
  | embedding lr 16× lower | embedding | 0.057(10) | 0.070(22) | 0.045(9) | −0.013(12) |
  | | hidden | 0.443(15) | 0.415(43) | 0.463(13) | +0.020(16) |
  | | read | 0.479(13) | 0.526(40) | 0.506(17) | +0.028(21) |

  - The identity holds on the engine's path: six of six within 3 se, the largest gap 10% of the weight.
  - Controls: another group's weight as the prediction misses by z = +7.1 and −3.1 (rendered rule) and −23 and +23
    (slow embedding); where two groups' weights coincide (0.328 and 0.328; 0.443 and 0.479) it cannot fire and does not.
  - Here the stencil bias at ½ is at most 10%, as the answer found on its toys. On its pair it is 90-330%. The bias
    is the network's third derivatives, which nothing in the design bounds.
  - c is the weak link, as the answer says: 0.071(13), 0.100(5) and 0.122(2) from the ¼ stencil, the ½ stencil and
    the cubic fit on the rendered rule, and the weights' sum is 0.93(2) against 1.

## 3. The registration (focus 3)

- **M1-M6** are algebra and hold: the base drift is −w·(δ + φ′); H = [[1, −2], [−2, 5]] with δ = (¼, 0) drifts +0.125;
  1ᵀHδ = 0 is invisible; a class's conditional optimum moves by (Hδ)_c/H_cc; (δ, φ) and (0, φ + δx) give the same data.
- **The shipped gate on M** (`gate_shipped.py`: quadratic curves, κh² = 1, iid noise sd r, seed 1's grids and
  extensions as `plan` runs them, 300 draws per cell):

  | r | true drift 0 | 0.04 | 0.0625 | τ | 0.10 | 0.25 |
  |---|---|---|---|---|---|---|
  | 0.3: pass | 0.933 | 0.300 | 0.023 | 0.000 | 0.000 | 0.000 |
  | 0.3: mean compared seeds | 34.1 | 39.5 | 39.9 | 40 | 40 | 40 |
  | 0.1: pass | 1.000 | 1.000 | 0.860 | 0.003 | 0.000 | 0.000 |
  | 0.1: mean compared seeds | 13.0 | 17.0 | 32.8 | 39.9 | 40 | 40 |
  | the answer's idealised gate, r = 0.3, 3-point / 7-point | 0.999 / 1.000 | 0.929 / 1.000 | 0.530 / 1.000 | 0.051 / 0.053 | 0.002 / 0.000 | |
  | the answer's idealised gate, r = 0.1, 3-point | 1.000 | 1.000 | 0.987 | 0.062 | 0.000 | |

  - The shipped gate spends its level on four shares and four looks and is far below the idealisation at r = 0.3. A
    ¼ error on classes of weight 0.16 passes with probability 0.30, on weight ¼ with 0.02. The answer's "0.53-1.0 for
    weight up to ¼" holds only near r = 0.1 (0.86-1.0).
  - Size at τ: 0 and 1 of 300. A drift of 0.10 never passes: "fails with every rule right" is correct.
  - Controls: drift 0 passes; at 0.25 the last look's bounds put the slope beyond τ in 300 of 300 draws.
- **P1 and P1b.** A TOST of the transferred lr against ±τ is a sound statement about transfer whatever causes a drift,
  and the regret κ(offset)²/2 is the quantity τ was derived from. PR #418's head already registers the Engine and μP as
  "undetermined, not tested", no verdict, slope and bounds descriptive. So P1 is not "gate 2.1 unchanged": it is a new
  line (§6).
- **P2, the class scan** (`f3_scan.py`, the design re-implemented from §3.4's text).
  - In M (class curve quadratic, 4000 draws per cell): "within" at θ = τ at most 0.050 (0.05); FAIL at θ = τ at most
    0.019 (0.0167, Monte Carlo se 0.002); sd of θ̂ as 0.106 r/(s√n). Power at a shift of ¼ with the guard: r 0.1, s 0.05:
    0.22 / 0.87 / 1.00 at 8 / 16 / 40 seeds (the answer's closed form without the guard: 0.49 / 0.82); r 0.3, s 0.1:
    0.30 / 0.95 at 16 / 40 (0.44 / 0.86); s 0.3: 0.98 at 8. "Within" at 0: r 0.1, n 16: 0.05 / 0.84 / 1.00 at s 0.05 /
    0.1 / 0.3 (0.058 / 0.817 / 1.000). The answer's tables hold in M. Controls: 0 → within, ¼ → FAIL.
  - **Off cubic curves the statistic is not the optimum's slope.** A least-squares cubic through five points one
    octave apart follows a moving minimum only as far as the curve is cubic over four octaves. For L = (u − c)⁴ the
    fitted minimum moves like c³. A fixed curve moved along its lr, no noise, no shape change with width
    (`f3_scan.py shape`; three class offsets):

    | curve | true τ reads | true ¼ reads | gate 2.1's estimand at true ¼ |
    |---|---|---|---|
    | registered cubic, c = 0.8 | 0.083 | 0.250 | 0.250 |
    | parabola + wall, 0.4v² + 0.05·4^v | 0.073-0.081 | 0.229-0.248 | 0.249-0.250 |
    | flat bottom, v⁴/4 | 0.002-0.015 | 0.013-0.078 | 0.167-0.207 |
    | 0.2v² + v⁴/4 | 0.014-0.021 | 0.046-0.090 | 0.210-0.271 |
    | registered double well | −0.008 to 0.027 | −0.008 to 0.037 | 0.212-0.269 |
    | executed class curves (`f3_curves.py`, 48-seed means): embedding / hidden / read | 0.08-0.12 / 0.07-0.15 / 0.08-0.10 | 0.28-0.29 / 0.24-0.34 / 0.25-0.27 | 0.22-0.28 / 0.20-0.31 / 0.25-0.26 |

    A flat bottom reads a shift of 3τ as inside τ: "within" is declared with probability → 1 as seeds grow. The
    answer's "bias of up to 0.017" is its own wall law's; no shape change is needed for the failure. The executed
    network's class curves are flat on the low-lr side (the hidden matrix's loss moves 5% over 5.5 octaves below its
    optimum): there a move of exactly τ reads 0.07-0.15, on either side of the margin, and gate 2.1's estimand reads
    0.00-0.18 on the same curves (they carry about 3·10⁻⁴ of seed noise, which a flat bottom turns into location).
    A margin of τ on a class's location is not resolvable on such curves by either statistic.
  - The demo protocol rejected this design for gate 2.1 ("one parabola per width, delta-method t on the vertex slope:
    rejected: the vertex's shape bias", size 1.00 on the double well). The release protocol's reason applies verbatim:
    a cubic fit "carries a shape bias seeds do not shrink".
  - If a class scan is wanted it should be gate 2.1's own test on the class axis (half-octave grid, local interpolant,
    `verdicts.optimum_drift`): level at any curve, and its bounds decide "beyond τ". That is `gate_shipped.py` at noise
    r/s_c:

    | r/s_c | no shift: shown within ±τ (mean seeds) | shift ¼: shown beyond τ at 40 seeds |
    |---|---|---|
    | 0.1 | 1.000 (13.0) | 1.000 |
    | 0.3 | 0.933 (34.1) | 1.000 |
    | 0.333 | 0.830 (36.6) | 1.000 |
    | 1.0 | 0.000 (40) | 0.000 |

    A class is decidable only for r/s_c up to about 0.3: s_c ≥ 0.3 at r = 0.1, s_c ≈ 1 at r = 0.3. The answer's "R and
    H at 8-16 seeds for r ≤ 0.3" is the cubic statistic's power. On flat class curves the estimand itself is off by
    about τ (above; the release protocol states 0.06 per doubling for its toy), so the margin could not be τ.
  - Cost: 1.40 GPU-h per class-seed (0.0152 + 0.0354 + 0.0651 + 0.165 per point, five points; `plan cost` gives the same
    per-run figures and 558 GPU-h for the plan). 34-79 is R and H at 8 seeds and Q0 at 8-40; with R and H at 16, which
    §3.5 allows, it is 101. Seven half-octave points cost 1.4× more.
  - Whatever the statistic, a class FAIL is "exponent error or finite size" (M5), as the answer says. The scan cannot
    do what the brief asked of target 3.

## 4. The engine rule (focus 4)

- **Written against the wrong object.** R11, R16, R17, `MEETING_PAST_STEP_ONE`, `MEETING_OPTIMUM` and a kind "bounded"
  are round 1's §6. PR #418 has none of them (round 2's referee said so of round 2's §5.2). In PR #418 "bounded" is
  `EffectivePositions.bounded`: P_eff ≤ uses per step.
- **The structural predicate exists.** "A use whose input is a function of the token alone" is
  `effective_positions._lookup` / `IdScope`, and on dense it covers exactly block 0's `wq`/`wk`/`wv`.
- **Emit**: for those reads, at init, the cotangent-free end of the certified span: 1/P_eff ≤ E c_max/T (the answer's
  floor), under `SIGN_LAW`'s own premise (cotangents independent of the table) and for every cotangent law. It needs no
  new assumption and no "orthogonal token features": the identity is exact at finite n in expectation over the table.
  Today `collisions` brackets only the white law.
- **Past init**: nothing, as now (`FIRST_STEP_SIGN_LAW`: "advisory past step one"). The worst-case floor of §1 is true
  and derived, but it reads the run's summed lr and feeds no coefficient; if it is ever reported it must be computed
  from declared inputs, never written into a text.
- **Stated texts: rejected as written.** `TOKEN_INPUT_FLOOR` says "at every step" under a premise that holds at init;
  it carries "about 0.03", "about 12 steps at 2⁻⁸, 8 at 2⁻⁷, 20 at 2⁻⁹", which are the demo's schedule, betas and table
  through a heuristic map. CLAUDE.md: constants from theory, nothing specific to one setup.
- **The class partition does not belong in a derivation.** It is a test's design. CLAUDE.md, current focus: the
  engine's job ends at coefficients. The demo's plan can build it from `roles.role_writes` and `_lookup`.
- **Refusals** (trained fan, per-group weight, drift): right, and already what PR #418 does.

## 5. Round 2's referee (focus 5)

| overlap | round 2's referee | round 3 | reconciled |
|---|---|---|---|
| block 0's `wq` input | s ≤ 0.01 in every run | mechanism and bound | agree; here s 0.0093-0.0107 over 40 updates |
| the Engine's drift | always undetermined; PR #418's "none on the plateau" rejected | undetermined | agree; PR #418's head now reads the hard use count and registers "undetermined, not tested" |
| a planted δ moves the slope by about −δ | toys: −0.13 to −0.29 per ±0.25 | −w δ | the same law: round 2's toys have w ≈ ½-1 for the read |
| arm differences | SP − Engine slope tests the prediction rule | rejected: finite-size terms do not cancel | both: it measures a weight (T2.1), not an exponent; SP's δ = 1 on every matrix is still 12τ |
| small-vocabulary anchor | n ≥ 16 V separates ±0.25 by 20σ | rejected: the readers' fans cannot occur there | different questions: the anchor tests the asymptotic exponent; it certifies nothing at V = 50,304. X12 is too strong |
| regret in nats | recommended | P1b | agree |
| the step, not the optimum | per read, the executed step across widths against `SignAction` at the measured P_eff | not weighed | open in round 3; see below |
| k* | 4 at 2⁻⁸ | 4-5 | agree |
| engine items | written against round 1's §6 | the same | §4 |

**The step-level test.** Round 3's V6 ("no design at this budget separates an exponent error from a finite-size effect
for block 0's token readers") is true of every design that reads the lr optimum (M5). It is not true of the step. The
engine derives lr exponents from "each update moves its layer's output by Θ(1)". That is measurable per read and per
width with no sweep: the executed own-output step at one base lr. An exponent off by ¼ moves it by ¼ octave per
doubling; the finite-size term is the factor √(1 + h/n) at the same batch's measured count. The probe already holds
the data to t = 16: block 0's token readers' factor falls 0.07 and 0.05 octaves over the two doublings (median), the
collapsed reads' by at most 0.035 (h ≤ 27). It tests the derivation's premise at the trained state, which is where an
engine exponent could be wrong. It does not test whether Θ(1) steps keep the optimum fixed: that is P1.

## 6. Recommendation (focus 6)

**The demo registers**

1. **Engine and μP drift: "undetermined, not tested"**, as PR #418's head. No slope interval, no verdict on exponents.
2. **Transfer tolerance** (the answer's P1, renamed; existing runs): gate 2.1's test unchanged, reported as "the
   transferred base lr is shown within ±τ per doubling over 256-2048: shown / not shown". Not a gate: "not shown" stops
   nothing and refutes nothing. Registered power from §3's table (0.93 at drift 0 and r = 0.3; 0.30 at 0.04).
3. **Transfer regret in nats** (P1b; existing runs), Engine and SP, per width, against the proxy optimum.
4. **Step conformance** (new; a few short runs per width, CPU-sized as the probe was): per read, the executed
   own-output step at the transferred base lr at updates 1, 8, 16, 32 and later probes, widths 256-2048, three seeds or
   more. Statistic: its slope in octaves per doubling, beside ½ log₂((1 + h_n/n)/(1 + h_2n/2n)) at the measured
   in-batch count. Null band from the seed scatter, calibrated with a planted ±¼ on one class's lr exponent. Block 0's
   token readers are reported with their measured fan and no prediction above the floor.
5. **SP "falls"** stays, read against zero; the SP − Engine slope is reported, not tested.
6. **No class scan as specified, and no class verdict at margin τ.** If per-class locations are wanted: gate 2.1's
   interpolant on the class axis, reported with its bounds as a diagnostic, only for a class whose proxy pre-scan
   shows r/s_c ≤ 0.3, and read as "moved: exponent error or finite size".
7. **No four-run weight as a decision.** If run, at steps ≤ ¼ with the bias stated; it decides nothing at ½.

**The engine emits**

1. For lookup reads (`_lookup`), at init: the cotangent-free ceiling 1/P_eff ≤ E c_max/T as a certified end of
   `EffectivePositions`' span.
2. Nothing past init: no trained fan, no weight, no drift, no class partition, no collapse-exclusion step counts.

## Limits

- The executed checks are at 8 × 128 (shipped arm) and on a three-group network (engine path). Nothing here was
  trained at the demo shape.
- The shipped gate was simulated on quadratic curves with iid noise only (no tilt, no divergence, no cubic term).
- The class curves of §3 are one small network's; they show the scan's statistic can misread, not how the Llama's
  class curves look.
- The step-conformance test is designed, not simulated. Its null band is unmeasured.
- Not checked: the `w1`/`w3` rebound numbers, the front model and QK-norm clock (reported failing by the answer), the
  harness row sums of §2.4, option (c)'s planted-arm power, the answer's wall law.
- One shard, 16M tokens.

# R2 / O5: the trained Gram — why the fans collapse, and k*

Labels: [proved] / [heuristic] / [numerical]. Numerics check, never feed, the formulas. All scripts and logs are in
this directory. Torch runs: shipped Engine arm through round 1's `TRAIN/common.py`, width <= 128, S <= 64, B <= 8,
V = 50304, <= 40 steps, 1 thread, head dim 16. NUM2's width-256 log (`work2/NUM2/A/runA.log`) is quoted where marked.

## 0. Rendered Engine arm (read from the built groups, `groups.out`) [numerical read]

| group | init std | lr | fan-in x lr |
|---|---|---|---|
| `tok` | 1 | base | (no fan sum) |
| hidden (wq, wk, wv, wo, w1, w3, w2) | 1/sqrt(3 fan_in) | base·256/n | base·256·(fan_in/n): 1 or 2.75 at base 2^-8 |
| `out` | (1/sqrt(3·256))·(256/n) | base·256/n | base·256 |
| norm gains | 1 | base | — |

eps = 1e-8·256/n (hidden, tok), 1e-8 (head); betas (0.9, 0.95). Stream at init = embedding (rms 1) plus branches of
rms 0.03-0.1. Logit variance at init = 256/(3n)·... = 1/3 at n = 256 (loss ln V + 1/6 = 10.99, as measured).

Units: Lambda_t = (base/2^-8)·sum_{t'<t} sched(t'), the cumulative lr in units where "hidden lr x n = 1". TRAIN
schedule (256 steps, 5 warmup): Lambda = 0.2, 0.6, 1.2, 2, 3, 4, ... at t = 1, 2, 3, 4, 5, 6. Demo schedule (512
steps, 10 warmup): Lambda_t = t(t+1)/20 for t <= 10.

## 1. The shared direction

### 1.1 What it is [numerical, `p_w128_real.out`, `show.py`]
- It is the stream's **mean over positions**. Mean share s = |E_p h_p|^2 / E_p|h_p|^2 of the head's input:
  0.015, 0.014, 0.023, 0.078, 0.36, 0.84, 0.95, 0.973, 0.978 at t = 0..8 (width 128, S = 64, B = 8, lr 2^-8).
  The top eigen-share follows it (0.05 -> 0.99).
- The pre-norm stream's mean squared norm goes 141 -> 1442 (t=5) -> 29,100 (t=8) -> 352,000 (t=40): the writers
  pump one common vector 15-50x larger (per coordinate) than the embedding. RMSNorm then makes it the input of every
  later read. Token information sits in the remaining 1 - s.
- Writers: the four `wo` lead (mean output along the final mean direction 0.36-0.75 at t=3, 1.2-11.5 at t=5), the
  `w2` follow (0.26 -> 4.1) and dominate after t ~ 16. The embedding's own mean (share pi_2) is passive.
- The common-mean cotangent share at the final stream stays 0.003-0.011 throughout (0.0079 at t=0 = pi_2): the
  cotangent mean does not need to grow. What grows is the **input** mean of every writer.
- Seed 2: 0.018, 0.061, 0.36, 0.86 at t = 2..5 (seed 1: 0.023, 0.078, 0.36, 0.84). The process is deterministic
  to +-0.02.

### 1.2 Mechanism and law

Notation: a matrix W (fan-in f, lr eta), inputs a_p, output cotangents delta_p, batch gradient G = sum_p delta_p a_p^T,
sigma = |abar|^2/E|a|^2 the input mean share, tau = |sum_p delta_p|^2 / sum_p |delta_p|^2 (1 for white cotangents;
1 + B·S·(target collision) for the cross-entropy cotangent W^T(pi - 1_y): 5-6 at B·S = 512, 2028 at the demo).

**P1 [proved] rate bound.** |(Delta W a)_i| <= eta·c_A·||a||_1 for any input a, c_A = 1 at step 1 and
c_A <= (1-b1)/sqrt((1-b2)(1-b1^2/b2)) = 1.165 at any step (Cauchy-Schwarz on the two EMAs; bias-corrected, finite t
no larger). With the rendered lr, eta·f = base·256·(f/n): width-free. No shared component can be written faster.

**P2 [proved for Gaussian rows; `kappa.py`] coherence of one sign step on the mean input.** Row i of G is
(sum_p delta_pi)·abar + sum_p delta_pi (a_p - abar). With Gaussian coordinates, sign(G_i)·abar = c_1 cos_i |abar| sqrt(f),
c_1 = sqrt(2/pi), and
    kappa^2 := E_i cos_i^2 = E_z[ sigma tau z^2 / (sigma tau z^2 + (1 - sigma) b) ] = 1 - psi(c),
    c^2 = (1 - sigma) b / (sigma tau),   psi(c) = c sqrt(pi/2) e^{c^2/2} erfc(c/sqrt 2),
b = (bulk gradient energy)/(white value) (1 for white cotangents). So one step writes the direction
-(batch-mean cotangent) with size kappa·c_1·eta·f·rms(abar) per coordinate. tau makes it persistent across steps:
the share of the batch-mean cotangent that is the population mean is (tau-1)/tau.
  Check at the Engine init, width 128, B = 8, S = 64, 4 batches, kappa measured as rms(sign(G) abar)/||abar||_1
  against the formula on that batch's (sigma, tau, b):
  `wo` 0.39-0.43 vs 0.44-0.48; `wv` 0.33-0.39 vs 0.37-0.41; `w2` 0.23-0.26 vs 0.23-0.25; `wq`/`w1`/`w3`
  0.20-0.22 vs 0.10-0.13 plus an incoherent floor 1/(c_1 sqrt f) = 0.11 (in quadrature 0.15-0.17).
  The formula is 5-15% high for `wo`/`wv`, right for `w2`, 20-30% low for the token readers.
  Width 64 (`kappa_w64_S64.out`): `wo` 0.42-0.47 vs 0.35-0.42, `wv` 0.40 vs 0.36-0.37, `w2` 0.27 vs 0.27; floor 0.155.
  Declared-law ingredients [heuristic]: sigma_wo = pi_2/(pi_2 + H_S/S) (uniform causal attention; T1.6) = 0.094
  (S=64; measured 0.086-0.102), 0.154 (S=128), 0.513 (S=1024); tau = 1 + B·S·pi_2 = 5.0 (measured 5.1-5.6), 8.9,
  2028; giving kappa_o = 0.50, 0.65, 0.99. `wv` reads tau_v ~ tau·S/H_S (the attention transposes a sum over later
  positions): measured 27-31 (formula 67: attention is not uniform; factor 2.3 unexplained).

**P3 [heuristic] onset recursion (`model.py`).** Mean channel of one attention branch: a normalised stream mean of
rms m gives ybar = W_v mhat (rms rho·m, rho = 1/sqrt 3 from the rendered std) and a branch mean W_o ybar. Each step
adds, along the common direction d = -(mean cotangent): from `wo`, kappa_o c_1 (eta n) rms(ybar); from `wv`,
kappa_v c_1 (eta n) m times c_1 rho (W_o on a sign-like vector aligned with W_o^T d). The gains accumulate:
    A(Lambda) = c_1 rho (kappa_o + c_1 kappa_v) Lambda + c_1^2 kappa_o kappa_v Lambda^2,
    mu_l = mu_{l-1} + A·m_{l-1},  m = mu/sqrt(1 + mu^2),  mu_0^2 = pi_2/(1 - pi_2),  s = mu_L^2/(1 + mu_L^2),
over the L = 4 blocks (plus the init branches' random-direction means, (rho^2 m)^2 each, in quadrature). MLP
branches are omitted: their first-order mean gain carries E silu(u) = 0.078 and is < 10% of A while s < 0.3; they
take over after the collapse. Linear regime: s = pi_2·prod_l(1 + A_l)^2, so s = 1/2 needs prod(1 + A) ~ 8.
  There is no within-pass loop: the growth is the depth product of gains that each grow like Lambda and Lambda^2.

  s(t), TRAIN schedule, lr 2^-8 (model columns by kappa_o = kappa_v = kappa):

  | t | Lambda | kappa=1 (P1 bound) | 0.63 | 0.5 | 0.31 | w128 S64 | w64 S64 | w256 S128 (NUM2) |
  |---|---|---|---|---|---|---|---|---|
  | 2 | 0.6 | 0.200 | 0.048 | 0.030 | 0.017 | 0.023 | 0.030 | 0.035 |
  | 3 | 1.2 | 0.902 | 0.432 | 0.200 | 0.047 | 0.078 | 0.126 | 0.191 |
  | 4 | 2.0 | 0.990 | 0.921 | 0.776 | 0.224 | 0.359 | 0.583 | 0.775 |
  | 5 | 3.0 | 0.998 | 0.987 | 0.964 | 0.700 | 0.843 | 0.904 | 0.949 |
  | 8 | 6.0 | 1.000 | 0.999 | 0.998 | 0.986 | 0.978 | 0.978 | 0.969 |

  lr 2^-9, width 256 (NUM2): 0.128, 0.456, 0.808 at t = 4, 5, 6 (Lambda 1.0, 1.5, 2.0); model at kappa 0.5:
  0.107, 0.421, 0.776. lr 2^-7, width 256 (NUM2): 0.151, 0.862 at t = 2, 3 (Lambda 1.2, 2.4).
  Band: with kappa in [0.31, 0.63] (P2's values for S = 64..128, minus its measured 5-30% error) the model brackets
  every measured s_t for t = 2..5 at widths 64-256. It **fails** from t ~ 8 on: it saturates at s -> 1, the runs
  at 0.97-0.98 and then decay (§4). It is an onset law only. At B = 2 it is too fast (measured Lambda* 3.7, model
  2.2 with P2's kappa 0.36).

**P4 width.** [heuristic] Every increment is (eta·fan_in)·(an O(1) statistic of shares and collision counts): eta ∝ 1/n
with fan_in ∝ n for hidden matrices; the head's rate relative to its init, eta_h/sigma_w, is width-free too. The
only width dependence is the incoherent floor 1/(c_1 sqrt f) of P2 (a smaller width is slightly faster).
[numerical] s crosses 1/2 at t = 3.8 (width 64), 4.3 (128) at S = 64; 3.5 (256, S = 128); round 1: top share
0.64-0.97 at t = 8 at widths 256 and 512. So the trained fans are width-independent to leading order under this
parameterization, and the crossover is passed uniformly.

**P5 Lambda-scaling.** [numerical] s = 1/2 at Lambda* = 2.3 (lr 2^-8), 2.1 (2^-9), 2.45 (2^-7), width 128, S = 64;
1.6 at width 256, S = 128 (NUM2; 1.75 at lr 2^-7). Steps and base lr trade through Lambda only, within 15%.
**Batch / sequence.** [numerical] B = 2, S = 64 and B = 8, S = 16 (both 128 positions): Lambda* = 3.7 each
(1.6x later than 512 positions): the position count B·S decides, not B or S alone, at this size. [heuristic] through kappa(sigma, tau):
more positions raise tau, longer sequences raise sigma_wo; kappa -> 1 at the demo shape, so Lambda* -> the P1 end.

## 2. The fan given the spike

Normalised input x_p = sqrt(1-s) xi_p + sqrt(s) u, u a fixed unit-rms direction orthogonal to the features, the
residual part with count P_0 (1/P_0 = E_{p,q}[S0_pq^2]) and mean share mu_0 = |E xi|^2/n (pi_2 for token features,
0 for centred ones).

**F1 [proved, algebra]** 1/P_x(s) = s^2 + 2 s (1-s) mu_0 + (1-s)^2/P_0; for token features (S0_pq in {0,1})
1/P_x(s) = s^2 + (1 - s^2) pi_2. (Round 1's `(1-Σλ)^2/P_res` is the mu_0 = 0 case.)
  Check on round 1's raw width-256 table, s := top eigen-share, P_0 read once at t = 0, 45 (kind, t) cells:
  measured/formula geometric mean 0.90, range 0.42-1.22 (`px_check.out`); block 1-3 readers and head 0.81-1.02;
  the low cells are `w2` (a second direction). E.g. b1.w1: 1.31/1.35 (t=8), 1.77/1.76 (32), 3.92/4.47 (128).
**F2 [proved, algebra]** Population gradient with common-mean cotangent share gamma and token-part signal energy
theta (theta = b_2c = 2.41e-4 for the declared target law, gamma = pi_2 = 0.0077):
    1/P_Gbar(s) = [s^2 gamma + 2 s(1-s) gamma mu_0 + (1-s)^2 theta/P_Gbar0] / [s gamma + (1-s) theta]  ->  s once s gamma >> (1-s) theta.
  gamma/theta = 32, so half the population gradient lies on the spike already at s = 0.03. Check: round 1's measured
  P_Gbar against 1/s (blocks 1-3, head, t >= 8): 1.32/1.16, 1.40/1.33, 2.50/2.13, 2.39/2.62 (b1.w1); 1.04/1.03,
  1.18/1.15, 2.80/1.68, 2.49/2.28 (head).
**F3 [proved: Gaussian cotangents, bulk concentrated (P_0 >> 1)] step-1 in-batch estimand (T1.1), expectation of the
ratio.** White cotangents:
    1/P_eff(s) = s + 2(1-s)/P_0 - (s + (1-s)/P_0)·psi(sqrt((1-s)/s)),      ratio of expectations: s^2 + (1-s^2)/P_0.
  With a common-mean cotangent (share gamma, P positions) the same ratio is a 2-D Gaussian integral
  (`fan_spike.closed_general`); for gamma·P·s >> 1 it is F2 (deterministic, no gap).
  h(s) = (pi/2) P_eff(s) - 1.
  Checks (`fan_spike.out`), real unigram counts, exact Monte Carlo of the T1.1 quotient / closed form / roe:

  | s | P=1024 white: MC, closed, roe | gap | P=262144, gamma=.0077: MC, closed, roe | gap |
  |---|---|---|---|---|
  | 0 | 112.4, 109.3, 108.3 | 1.04 | 41.8, 40.4, 34.3 | 1.22 |
  | 0.1 | 58.4, 56.9, 53.0 | 1.10 | 9.93, 9.59, 9.27 | 1.07 |
  | 0.31 | 12.72, 12.76, 9.51 | 1.34 | 3.27, 3.20, 3.17 | 1.03 |
  | 0.5 | 5.69, 5.61, 3.91 | 1.46 | 2.04, 1.99, 1.99 | 1.03 |
  | 0.8 | 2.23, 2.21, 1.56 | 1.43 | 1.27, 1.25, 1.25 | 1.02 |

  (MC se 0.3-1.2%.) The roe/exact gap peaks at 1.46 near s = 0.5-0.64 for white cotangents (a chi^2_1 share on one
  atom, the M3 mechanism), and closes to 1.02-1.07 when the cotangent mean dominates the spike (demo batch).
  Direct sign-matrix MC (n = 512, P = 1024, 96 rows, 6 seeds): P_eff = 14.2 +- 0.9, 6.09 +- 0.30, 2.31 +- 0.08 at
  s = 0.31, 0.5, 0.8; T1.1 exact on the same Grams 13.5, 5.89, 2.26; roe 10.2, 4.11, 1.59 (rejected, z = 4.4-9).
  (At s = 0 the sample Gram's 1/n must be removed, as round 1 found: 121 +- 6 against 1/(1/97.4 - 1/512) = 120.)
**F4 [proved, white Gaussian cotangents, any PSD rest]** P_eff <= 1/(s_1 (1 - psi(sqrt((1-s_1)/s_1)))), s_1 the top
eigen-share (drop the other terms of the numerator, Jensen on the denominator). s_1 = 0.31, 0.5, 0.64, 0.97:
P_eff <= 14.2, 5.8, 3.6, 1.28; h <= 21.3, 8.1, 4.6, 1.0. Round 1's in-batch P_eff sits below it in every collapsed
cell (1.41 <= 1.87, 3.03 <= 6.56, 4.18 <= 9.62 for b1.w1).
**F5 accumulated estimand.** [proved under round 1's M1, M3] T2.2 with F1, F2: h_acc + 1 is the weighted harmonic
mean of (c_2/c^2) P_x(s) and P_Gbar(s), so 1/s - 1 <~ h_acc <= 1.0087/(s^2 + (1-s^2) pi_2) - 1.
  Expectation of the ratio for the accumulated estimand: **not derived**. The step-1 gap is F3's. For later steps
  the row's accumulated coefficient on the spike atom is still one Gaussian per row, so the gap does not average
  out (round 1's case E: 0.78-0.89 on the coherent term at T = 1..500, lambda = 0.1). F3's white gap (1.10 at
  s = 0.1, <= 1.46) bounds it on the noise side [heuristic]; on the signal side it is <= 1.07 (table).
**F6 cotangent-column dependence (T2.1's added premise).** A^2 = nD + n(n-1)C needs only exchangeable coordinates
[proved, round 1]; the premise is needed for the Stein form of C. For a quadratic row the gradient after an
accumulated Delta W is G^0 + Delta W·C_hat (C_hat the batch covariance). Split C_hat into its diagonal (own-column
dependence: the entry's gradient depends on its own past update through x_pj^2) and off-diagonal (coherent
curvature feedback).
  - [heuristic] share of the feedback energy in the own-column part: eps_col = P_G (h+1)/(n (n+h)), P_G the count of
    independent positions in C_hat (<= 1/(1/P + pi_2)). CPU and demo, collapsed reads (h <= 12): 0.02-0.03 at
    n = 256, 4e-4 at 2048; block-0 token readers (h ~ 129): 0.17 at 256, 0.02 at 1024.
  - [numerical, `coldep*.out`: quadratic rows, real unigram, Adam, P = 1024, 6 seeds] own-column part alone moves
    the accumulated fan by -5% / -9% / -8% (n = 256) and -1.5% / -3% / -5% (n = 1024) at T = 5 / 20 / 60
    (58.2 -> 55.3, 46.4 -> 42.0, 43.7 -> 40.4; 54.8 -> 54.0, 41.6 -> 40.2, 38.7 -> 36.6): it shrinks D and C nearly
    in proportion. Removing it from the full feedback changes h by -0.5% +- 4% at T = 5 (154.1 vs 154.8).
  - The coherent part is not small: with full feedback the accumulated fan is 154 against 58 at T = 5 and has no
    finite value by T = 20-60 (C -> 0 or < 0) in this realizable toy at eta_0 = 1: the loss cancels the coherent part
    of the accumulated update. So T2.2 with frozen kernels describes a **step's** action (or a window shorter than
    the population gradient's correlation time, 1-4 steps in round 1), not the run's accumulated update.
    Bound not proved; this is the open half of O5.

## 3. k*

Fans below the widths: at the demo shape every derived step-1 fan is already <= 116 < 256 (round 1 V1), so
k*(w >= 256) = 0 for "below w". The useful thresholds are the plateau ones. Share needed (`thresholds.out`):

| fan target | white, exact (F3) | common-mean cotangent, demo P (F3) | noise side (F5) |
|---|---|---|---|
| h <= 128 (F secant = tau) | s >= 0.071 | 0 | 0.009 |
| h <= 57 (Q) / 51 (rule's "none") | 0.156 / 0.169 | 0.015 / 0.020 | 0.099 / 0.108 |
| h <= 12 | 0.403 | 0.117 | 0.265 |

s runs from 0.03 to 0.8 within one unit of Lambda, so all thresholds fall within about one step of each other:
    k*(target) = min{ t : (base/2^-8)·sum_{t'<t} sched(t') >= Lambda*(s_target) },
    linear warmup over w_s steps: k* ~ sqrt(2 w_s Lambda*/(base/2^-8)) while k* <= w_s.
Lambda* from P3: 0.49 / 0.80 (s = 0.1 / 0.5) at kappa = 1 [proved lower bound within the model's mean channel];
0.98 / 1.59 at kappa = 0.5; 1.58 / 2.57 at 0.31. It depends on B, S through kappa(sigma(S), tau(B·S)) (P2), on the
token law through pi_2 (seed share, tau, sigma), on b1, b2 only through c_A in [1, 1.165], and not on width (P4).

- **CPU shape** (TRAIN: B = 8, S = 128, 256 steps, lr 2^-8): model k*(s = 1/2) = 4 (kappa 0.5-0.63), 5 (0.31).
  Measured: s = 0.19 at t = 3, 0.78 at t = 4 (NUM2, width 256). "Between step 2 and step 8" reproduced; s_t at
  t = 2 within the band (0.017-0.04 vs 0.035), at t = 8 the model reads 0.99-1.00 against 0.97, at t = 32 it fails
  (-> 1 against 0.83-0.90).
- **Demo shape** (B = 256, S = 1024, warmup 10): kappa_o = 0.98-0.99 by P2, so Lambda*(1/2) in [0.80, 1.6]:
  k* = 4-6 at lr 2^-8, 6-8 at 2^-9, 3-4 at 2^-7 (with the CPU kappa 0.31: 7, 10, 5). k* scales like
  (base lr)^-1/2 inside the warmup. [heuristic; measured at demo warmup on CPU: s = 0.51 at t = 6, 0.94 at t = 8,
  width 128, S = 64, B = 8.] So k* <= 10 << 512 for every lr in the range, at every width 256-2048 (P4).
- Reads that do **not** collapse: block 0's wq, wk, wv (input = normalised embedding rows). Mean share 0.008-0.009
  at every t <= 40 here; unweighted P_x 115-145 to t = 256 in round 1. [proved bound] an embedding entry moves at
  most c_A·base·sum sched <= 0.0045·t; nothing forces a shared direction on it. Their fan stays between the signal
  side and the noise side 129.5 only under a premise: P_Gbar >= 1/p_max = 24.6 [proved, Rayleigh]; P_Gbar <= 129.3
  iff the token-conditional gradient energy per token, mu_v^2, is at most ∝ 1/p_v; if training moves the population
  gradient onto rare tokens faster than that, P_Gbar and the fan exceed 129.5 (up to (pi/2) P_Gbar - 1). Not
  decided here.
  Block 0's w1/w3 (input = norm(embedding + block-0 attention)): share 0.010 -> 0.11 (t=8) -> 0.15 (t=16) -> 0.03
  (t=40); F1 gives P_x = 33-38 at 0.15 (round 1 measured 34 at t=8). Block 0's `wo`: 0.10 -> 0.36 -> 0.17.
  The embedding: no fan sum, no crossover (round 1 C4).

## 4. Persistence

- [numerical] s of the head input: 0.98 (t = 8-16), 0.84 (32), 0.76 (40) at width 128; 0.97, 0.83-0.90 (32),
  0.64 (64) at width 256 (NUM2); round 1's top share 0.31-0.59 at t = 256 (run end). The softmax is near-unigram
  from Lambda ~ 6 (KL(p || pibar) 3.18 -> 0.96, 1/sum pibar^2 = 79).
- [heuristic] Why it decays: once the unigram is fitted the mean channel has no gradient left, the mean vector
  stops growing (weight decay removes < 15% of it over the run), and the writers keep adding token-specific output
  at the same width-free rate, so s = mu^2/(mu^2 + token part^2) falls. A lower bound on s_t is **not derived**
  (the mean logits W·mbar need only an aligned head, not a large s).
- [proved under M1, M3 and the premise s_t >= s_min for k* <= t <= T] run-long noise-side count
  1/P_x,run = sum_t w_t^2/P_x(s_t) / sum_t w_t^2 (C is additive over steps): the steps before k* carry 0.15%
  (k* = 4), 0.7% (7), 1.9% (10) of the demo schedule's weight, so P_x,run <= 9.9 and h <= 9.0 at s_min = 0.31
  (<= 3.0 at s_min = 0.5). Step-1 in-batch form: h <= 21.3 (F4, white), <= 4.1 on the signal side.
  s_min = 0.31 is round 1's measured minimum, not a derived number.

## 5. Counterexamples [numerical: width 128, S = 64, B = 8, lr 2^-8, V = 50304, same arm]

- **False: "no common mean, no collapse."** Uniform ids with uniform targets (nothing to learn): the mean share
  stays <= 0.05 for 16 steps, but the top eigen-share goes 0.014 -> 0.20 (t=10) -> 0.51 (12) -> 0.90 (16). The
  stream collapses onto one zero-mean direction, about 5x later in Lambda (10-14 against 2.3). P_x reads 1/top^2
  either way.
- **True, weaker:** the fast collapse (Lambda* = 1-3) needs the persistent common-mean cotangent. i.i.d. tokens from
  the real unigram (common mean, no context): s = 0.18, 0.65, 0.91 at t = 3, 4, 5, faster than real text. Uniform
  unigram with a learnable permutation bigram (signal, no common mean): s = 0.03 (t=12), 0.16 (t=24), top share
  0.10, 0.21: no collapse within Lambda = 22.
- **False: "a head bias prevents it."** A head bias at 256x base lr learns the unigram sooner (KL 1.15 against 2.47
  at t = 4) but s is unchanged through t = 5 (0.023, 0.078, 0.35, 0.81); later it dips (0.49 at t = 9) and returns
  (0.95 at t = 12). A bias at the base lr changes nothing (s equal to 4 digits through t = 8). The collapse is driven by the writers' input means, not by the unlearned unigram alone.
- **Centred cotangents** [proved, one line]: if sum_p delta_p = 0 exactly in every batch (a batch-centring layer after
  the matrix), G does not see the common input component and that matrix cannot write along a mean; its own fan is
  the bulk's, P_0/(1-s)-type. Not the demo.
- **Parameterization:** the rate is (lr x fan-in) per step. Any hidden lr with lr·n·k* << 1 (e.g. lr ∝ n^-3/2 at
  large n, or a warmup much longer than Lambda*) delays the collapse in proportion; width-independence of k* is
  specific to lr ∝ 1/fan_in.
- **Strongest true statement** [heuristic + the checks above]: under a per-entry sign-type step with
  lr·fan_in = Theta(1), any rank-one component of a writer's gradient that persists over steps is amplified through
  the depth product of P3 until it dominates the normalised stream, in Lambda* = O(1/kappa) units of cumulative lr,
  independent of width; real text supplies one such component at step 1 (the unigram mean: input share pi_2,
  cotangent share pi_2, tau = 1 + B·S·pi_2), pure noise supplies one later.

## 6. Failed / open
- P3 is an onset model: wrong after s ~ 0.9 (no saturation below 1, no decay), too fast at B = 2, MLP branches and
  the direction's rotation omitted. kappa's declared-law ingredients are heuristic (tau_v off by 2.3x).
- No lower bound on s_t after the collapse; no law for the zero-mean direction that pure noise grows.
- Expectation of the ratio for the accumulated estimand: only bracketed.
- The coherent curvature feedback on the accumulated update (F6) is unquantified; the own-column part is small.
- Demo-shape numbers for k* are model values; nothing was run at B·S = 262,144.
- Not run: `p_w32` (head-dim constraint). B = 2 / S = 16 / bias runs were first lost to an argument-order bug and
  rerun.

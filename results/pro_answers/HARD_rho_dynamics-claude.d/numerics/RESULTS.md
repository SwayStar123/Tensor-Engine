# Write coherence rho_T: numerical tests of framework.md (C1-C9)

Files: `core.py` (model, optimizer, measurement), `exps.py` (experiments), `analyze.py` (tables), `out/*.json` (raw),
`TABLES_FULL.md` (every table, all rows). All numbers are mean ± sd over **3 seeds** unless stated; with 3 seeds the
sd itself is uncertain by ~50%, and a 10-seed recheck of one null showed a 3-seed sd too small by 4x (below).

## Conventions (exact)

- Stream: `h_1 = E x / sqrt(d0)`, `E_ij ~ N(0,1)` **frozen**, `x ~ N(0, I_32)` (d0 = 32).
- Block: `h_{l+1} = h_l + c W2_l relu(W1_l u_l)`, `u_l = h_l / rms(h_l)` (no gain), hidden size m = n.
  `W1 ~ N(0, 2/n)`, `W2 ~ N(0, 1/n)`: the per-unit write `xi_l` has RMS coordinate 1 at init (measured 1.00). E4: `W2 = 0`.
- Readout: `f = w^T u_{L+1} / n`, `w_i ~ N(0,1)` trainable (f = O(n^-1/2) at init; **not** zero, so step 1 has a hidden gradient).
- Loss `0.5 mean (f-y)^2`, fresh batch each step. Teachers: `lin` y = x_1; `he2` y = (x_1^2-1)/sqrt2; `relu` y = standardised relu(x_1).
- Optimizer: per-entry lr `eta/n` for every W1 and W2 (a fully aligned sign step moves a pre-activation by ~0.8 eta),
  readout lr 0.05 (depth-free, never varied). `sign`: p -= lr sign(batch grad). `adam`: (.9, .999), eps 1e-12, bias-corrected
  (step 1 is identical to sign; verified). `null`: p -= lr * iid random ±1 on every tensor.
- Measurement on a held-out probe batch (P = 128, or 64 in the closed loops), Gram pooled over probe inputs **and**
  coordinates, per training history: `G[l,l'] = <.,.>/(P n)`. `U_l = c (xi_l + a_l)`, `xi_l = W2(0) relu(W1(0) u_l(T))`,
  `a_l = own + local + second`, own = dW2 relu(W1(0)u), local = W2(0)[relu(W1(T)u) - relu(W1(0)u)], second = dW2 [same].
  `rho = (Q/D-1)/(L-1)`; `r_xx, r_xa, r_aa` = offdiag(G_xx), 2 offdiag(G_xa), offdiag(G_aa), each over (L-1) D, so
  `rho = r_xx + r_xa + r_aa`; `kappa` = that ratio for G_aa alone; `f = tr G_aa / D`; `theta = sqrt(tr G_aa / tr G_xx)`;
  makeup `s = ||h_{L+1}-h_1|| / ||h_1||`; `dtil = sqrt(D/L)`.
- Sizes: E1 n in {128, 512, 2048}, B = 256. E2 n = 512, B = 256. E2f, E4, E5, history test n = 256, B = 256.
  Closed loops n = 256, B = 128. E9 n in {128, 512, 1024} at L = 64 (n = 2048 at L = 64 hit the memory limit; planned n = 4096 dropped).
- Deviations from the request: the machine was shared (other jobs took 2+ of 4 cores), so several grids were cut after the
  first pass: E4 uses L in {4, 16, 64}; E5 has all three teachers only at L = 32; the old-law loop has 2 eta0 values, not a
  2-decade sweep; Adam and he2 in E1 only at T in {1, 5}; null at T in {0, 1, 5}.

## Null calibration (do this first)

rho of the random-sign control equals rho at init to 4 digits (E1, null rows): random updates of the same per-entry size
add no coherence (kappa of the null a_l = 0.000 ± 0.001). The null is therefore the init value of `r_xx`:

| n (L=16) | null rho, 3 seeds | null rho, 10 other seeds |
|---|---|---|
| 128 | -2e-4 ± 1.2e-3 | not run |
| 512 | 0.3e-4 ± 2.7e-4 | 6e-4 ± 1.9e-3 |
| 2048 | 8.9e-4 ± 2.1e-4 | -3e-4 ± 8e-4 |

So the null sd is ~2e-3 at n = 512 and ~8e-4 at n = 2048 (roughly n^-1/2; the 3-seed sds were lucky). **Anything below
~2e-3 at n <= 512 is noise.** This covers every `r_xx` in this report and most T = 1 `rho` values at alpha = 1/2.

## Verdicts

**C1 identity: supported (exact). C1 factorisation rho = kappa f: REFUTED at alpha = 1/2, T >= 2 (linear teacher).**
Identity residual <= 4e-17 over all rows; Q from the stream agrees with the Gram sum to 6e-9. But
rho/(kappa f) (E2, sign, lin, n = 512):

| alpha | T | L=4 | L=16 | L=64 |
|---|---|---|---|---|
| 1/2 | 5 | 0.44 ± 0.07 | 0.55 ± 0.05 | 0.58 ± 0.13 |
| 1/2 | 20 | 0.77 ± 0.05 | 0.81 ± 0.04 | 0.77 ± 0.01 |
| 3/4 | 5 | 0.73 ± 0.03 | 0.92 ± 0.02 | 0.96 ± 0.01 |
| 1 | 5 | 0.89 ± 0.02 | 0.99 ± 0.01 | 1.00 ± 0.00 |

The whole gap is the cross term `r_xa` (init part against trained part), which is **negative**. At alpha = 1/2 it does not
shrink relative to `r_aa` with depth (r_xa/r_aa = -0.52, -0.39, -0.31 at L = 4, 16, 64, T = 5); at alpha = 1 it vanishes
(-0.11, -0.01, -0.00). At T = 1 the ratio is noise at every alpha (e.g. 0.35 ± 0.43).

**C2: G_xx offdiag -> 0 is consistent (not distinguishable from the null); the cross term is the same order as G_aa at
T >= 2 and width-independent. Supported as posed ("not obviously zero"), with the answer: it is not zero.**
E1 (L = 16, c = eta = L^-1/2, sign, lin), r_xa / r_aa:

| T | n=128 | n=512 | n=2048 |
|---|---|---|---|
| 1 | 1.5 ± 1.7 | 0.35 ± 0.43 | 0.24 ± 0.44 |
| 2 | -0.50 ± 0.60 | -0.76 ± 0.02 | -0.84 ± 0.07 |
| 5 | -0.38 ± 0.22 | -0.39 ± 0.06 | -0.40 ± 0.05 |
| 20 | -0.25 ± 0.13 | -0.18 ± 0.02 | -0.21 ± 0.03 |

Absolute r_xa at T = 5: -0.0119, -0.0128, -0.0141 for n = 128, 512, 2048 (r_aa = 0.045, 0.033, 0.036): no decay with n.
At T = 1 r_xa = 0.0040, 0.0010, 0.0006: decaying, within noise of zero. Adam at T = 5: -0.32, -0.20, -0.21.
**Teacher-dependent:** with `he2` the ratio at T = 5 is +0.73 ± 0.80, +0.30 ± 0.33, +0.15 ± 0.40 (not negative, not resolved).
`r_xx` after training is -1e-3 to -2e-3 at every n and T >= 2, consistently negative over seeds but inside one to two
null sd: **inconclusive** whether it has a nonzero limit; it is 5-10x smaller than r_xa either way. A 1/sqrt(n) vs 1/n
fit of offdiag(G_xx) is not possible beyond the null scaling above.

**C3: per-step c-independence holds only approximately; theta ~ eta T: linear in eta at T = 1, NOT linear in T; f = theta^2/(1+theta^2) holds to 0-12%.**
- eta: theta/(eta0 T) at T = 1 is 0.075, 0.075, 0.075, 0.074, 0.072 for eta0 = 0.25..4 (L = 16). Supported.
- T: the same ratio at T = 20 is 0.055, 0.034, 0.024, 0.020, 0.022: theta grows sublinearly in T once the loss moves. Refuted as "eta*T*const".
- c: at fixed eta, c0 = 0.25 -> 4 (16x) gives theta 0.058 -> 0.099 at T = 1 (about c^0.19), and at T = 20
  0.91 -> 0.45 (sign), 1.37 -> 0.53 (Adam), i.e. the other direction. kappa also moves (0.63 -> 0.39 at T = 1). So theta is
  c-independent to within a factor ~2 over 16x in c, not exactly.
- f/(theta^2/(1+theta^2)) = 1.00 at small theta, up to 1.12 at theta ~ 1 (the diagonal cross term, f_cross ~ -0.05).

**C4 alpha family: supported for theta and kappa; exponent of rho only approximately (pre-asymptotic, and bent by r_xa and by saturation of f).**
Log-log slopes over L = 4..64 (E2, n = 512, sign, lin; Adam and he2 in TABLES_FULL.md agree within their larger sds):

| alpha | T | rho (pred -(2-2a)) | f (same pred) | theta (pred a-1) | kappa (pred 0) |
|---|---|---|---|---|---|
| 1/2 | 1 | rho <= 0 in one seed | -0.97 ± 0.09 | -0.49 ± 0.04 | 0.05 ± 0.07 |
| 1/2 | 5 | -0.90 ± 0.07 | -0.98 ± 0.04 | -0.53 ± 0.03 | 0.02 ± 0.01 |
| 1/2 | 20 | -0.83 ± 0.03 | -0.80 ± 0.02 | -0.49 ± 0.01 | -0.03 ± 0.01 |
| 3/4 | 5 | -0.31 ± 0.03 (pred -0.5) | -0.44 ± 0.03 | -0.28 ± 0.02 | 0.03 ± 0.01 |
| 3/4 | 20 | -0.33 ± 0.03 (pred -0.5) | -0.32 ± 0.03 | -0.26 ± 0.02 | -0.04 ± 0.00 |
| 1 | 5 | +0.10 ± 0.01 | 0.00 ± 0.01 | 0.01 ± 0.02 | 0.07 ± 0.01 |
| 1 | 20 | +0.04 ± 0.02 | -0.01 ± 0.01 | 0.00 ± 0.02 | 0.03 ± 0.01 |

theta follows L^(alpha-1) within 0.03 everywhere. kappa is depth-free to |slope| <= 0.07 (a small positive drift,
0.46 -> 0.53 from L = 4 to 64, is resolved). The rho slope at alpha = 3/4 is -0.3, not -0.5: at these depths theta is
0.4-1.2 so f is saturating, and r_xa/r_aa is still changing with L. The headline claim (rho_T depends on the lr/c rule,
not only on graph, data, optimizer, T) is **supported**: at L = 64, T = 5, rho = 0.0054, 0.068, 0.43 for alpha = 1/2, 3/4, 1.

**Coordinator's primary loop (eta depth-free, c = [L(1+(L-1)rho)]^-1/2): prediction supported.** E3b/E3c, n = 256, sign, lin.

| T | eta | rho* at L=4, 16, 64 | L=128, 256 | kappa f at L=64 | slope of c* (all L) | slope c* (L>=16) | slope theta | slope f | slope kappa |
|---|---|---|---|---|---|---|---|---|---|
| 1 | 0.1 | 0.009, -0.000, 0.001 | - | 0.0004 | -0.51 ± 0.02 | -0.52 ± 0.03 | 0.02 ± 0.02 | 0.03 ± 0.04 | 0.08 ± 0.03 |
| 1 | 1.0 | 0.055, 0.050, 0.034 | - | 0.032 | -0.69 ± 0.03 | -0.71 ± 0.05 | -0.03 ± 0.02 | -0.05 ± 0.04 | 0.12 ± 0.03 |
| 5 | 0.1 | 0.001, -0.005, 0.006 | 0.0035, 0.0057 | 0.010 | -0.56 ± 0.01 | -0.64 ± 0.06 | 0.07 ± 0.02 | 0.14 ± 0.05 | 0.07 ± 0.04 |
| 5 | 0.3 | 0.009, 0.050, 0.064 | 0.049, 0.043 | 0.067 | -0.76 ± 0.06 | -0.89 ± 0.11 | -0.08 ± 0.09 | -0.15 ± 0.15 | 0.05 ± 0.01 |
| 5 | 1.0 | 0.27, 0.33, 0.36 | 0.34, 0.37 | 0.36 | -0.96 ± 0.08 | -0.98 ± 0.06 | -0.02 ± 0.12 | -0.03 ± 0.11 | 0.10 ± 0.06 |
| 20 | 0.3 | 0.11, 0.090, 0.078 | - | 0.083 | -0.76 ± 0.06 | -0.81 ± 0.16 | -0.17 ± 0.04 | -0.25 ± 0.05 | -0.06 ± 0.08 |
| 20 | 1.0 | 0.26, 0.29, 0.29 | - | 0.29 | -0.93 ± 0.03 | -0.96 ± 0.08 | -0.01 ± 0.05 | 0.00 ± 0.01 | 0.01 ± 0.04 |

- theta, f, kappa are depth-free within noise, except T = 20, eta = 0.3 where theta drifts down (slope -0.17 ± 0.04).
- rho* tends to a constant ~ kappa f > 0 and c* ~ 1/L once J = 1 + (L-1) rho* >> 1 (eta = 1: J = 23 at L = 64, slope -0.96;
  L = 128 -> 256 local slope -1.01). For small kappa f the drift is long: eta = 0.1, T = 5 has J = 1.4 at L = 64, 2.5 at
  L = 256, and its local c* slope from 128 to 256 is only -0.84. alpha = 1/2 is not a fixed point; it is the J ~ 1 regime.
- At small L, rho* sits well below kappa f because of r_xa (T = 5, eta = 0.3, L = 4: rho* = 0.009 vs kappa f = 0.069,
  r_xa = -0.059); under c ~ 1/L the cross term dies with depth (r_xa = -0.003 at L = 64), so the limit is kappa f.
- Makeup: at the fixed point s = dtil identically (c^2 Q = D/L), so s = sqrt(1+theta^2)-ish and depth-free: 1.00-1.13 for
  eta <= 0.3, 1.4-1.7 for eta = 1.
- Uniqueness: 270 of 276 loops met the tolerance (|drho| < 1e-3 + 1% rho) within 2-7 iterations, and the starts rho = 0
  and rho = 1 then agree to <= 7e-3, with one exception: T = 20, eta = 0.3, L = 32, where two converged starts of one seed
  end 0.036 apart (rho* ~ 0.076), i.e. **two distinct fixed points**. **Failures:** T = 5, eta = 0.3, L = 16, seed 2 is a
  **period-2 cycle** (rho = 0.041 <-> 0.069) from both starts; four more loops (one at L = 64, three at L = 256) did not
  meet the tolerance in 10 iterations (0.094 <-> 0.097 type). The map is
  discontinuous (sign), so a fixed point need not exist per seed. Seed spread of rho* is large at eta = 1, T = 5 (0.34 ± 0.12).
- n = 256 with L up to 256 is not a width-first limit; E9 says n matters little at L = 64 (below).

**Open loop with eta depth-free (E2f, n = 256): at alpha = 1/2 the stream blows up; at alpha = 1 everything is depth-free.**

| eta | alpha | T | rho at L=4, 16, 64 | s at L=4, 16, 64 | slope of s | ||h_{L+1}||^2/||h_1||^2 at L=64 |
|---|---|---|---|---|---|---|
| 0.3 | 1/2 | 5 | 0.016, 0.057, 0.065 | 1.09, 1.48, 2.39 | 0.28 ± 0.02 | 6.7 |
| 0.3 | 1/2 | 20 | 0.106, 0.075, 0.085 | 1.41, 1.58, 2.77 | 0.22 ± 0.04 | 9.0 |
| 1.0 | 1/2 | 5 | 0.28, 0.36, 0.48 | 2.3, 4.1, 11.5 | 0.60 ± 0.15 | 140 |
| 1.0 | 1/2 | 20 | 0.22, 0.32, 0.49 | 2.1, 5.0, 19.1 | 0.83 ± 0.02 | 373 |
| 0.3 | 1 | 20 | 0.26, 0.29, 0.29 | 1.01, 0.81, 0.76 | -0.10 ± 0.03 | 1.5 |
| 1.0 | 1 | 20 | 0.37, 0.41, 0.41 | 1.48, 1.33, 1.26 | -0.06 ± 0.03 | 2.6 |

rho does not decay with L at alpha = 1/2 with fixed eta. Makeup grows; the exponent is below 1/2 while J ~ 1 (eta = 0.3) and
**above** 1/2 at eta = 1 (0.83), because theta itself then grows with depth (slope 0.27 ± 0.03) and kappa too (0.25).

**C5 (old law, eta = eta0 L^-1/2 (1+(L-1)rho)^1/2): two regimes exist; the subcritical branch has the wrong sign. Partly refuted.**
Only eta0 = 0.3 and 3 were run (n = 256, T = 5); the threshold kappa theta0^2 = 1 itself is **untested**.

| eta0 | kappa theta0^2 | rho* at L = 4, 8, 16, 32, 64 | C5 prediction from the L = 4 constants |
|---|---|---|---|
| 0.3 | 0.05-0.08 | -0.006, -0.013, -0.005, -0.002, -0.001 (sd 0.012, 0.002, 0.002, 0.002, 0.001) | +0.014, 0.007, 0.004, 0.002, 0.001 |
| 3.0 | 8-29 (sd as large as the mean) | 0.45, 0.47, 0.57, 0.60, 0.66 (sd 0.04-0.11) | 0.47, 0.46, 0.46, 0.46, 0.46 |

Supercritical: rho* -> const is right in kind; it still rises with L (slope 0.15 ± 0.06) because kappa rises (0.51 -> 0.71)
and theta0 is not constant (theta0^2 = 15-40, seed sd of the same size). Subcritical: kappa f matches C5's positive root
to 10-20%, but the realised rho* is negative or zero within noise, since r_xa <= -kappa f there; "rho ~ r/L with r > 0" is
not what happens at these depths. All 60 loops converged, both starts agreeing to 1e-2. theta0 depth-free: holds to ~20%
at eta0 = 0.3 (0.114 -> 0.128), not at eta0 = 3.

**C6: not tested as a closed loop.** Only its read-off: the two expressions for phi agree at large L but not at small L
(alpha = 1/2, T = 5: L rho/(1+(L-1)rho) = 0.19 vs 1 - D_init/Q = 0.31 at L = 4; 0.26 vs 0.26 at L = 64), and phi is
roughly depth-free along alpha = 1/2 with eta ~ L^-1/2 (0.19-0.26 at T = 5, 0.43-0.53 at T = 20). Inconclusive.

**C7 zero-init branch output: supported (exact).** max |rho - kappa| = 1e-16 over all E4 rows. Values (n = 256):

| opt, teacher | alpha | T | L=4 | L=16 | L=64 |
|---|---|---|---|---|---|
| sign, lin | 1/2 | 1 | 0.75 ± 0.11 | 0.74 ± 0.06 | 0.77 ± 0.06 |
| sign, lin | 1/2 | 20 | 0.68 ± 0.02 | 0.70 ± 0.03 | 0.72 ± 0.04 |
| sign, lin | 1 | 20 | 0.63 ± 0.01 | 0.67 ± 0.01 | 0.70 ± 0.03 |
| adam, lin | 1 | 20 | 0.38 ± 0.11 | 0.33 ± 0.15 | 0.27 ± 0.02 |
| sign, he2 | 1/2 | 1 | 0.92 ± 0.08 | 0.88 ± 0.15 | 0.92 ± 0.07 |
| sign, he2 | 1/2 | 20 | 0.23 ± 0.11 | 0.48 ± 0.10 | 0.67 ± 0.09 |

Zero-init kappa is 0.65-0.9, higher than the Gaussian-init kappa (0.4-0.6), nearly depth-free for the linear teacher and
alpha-independent at T = 1 (step 1 is identical for all alpha: only W2 moves). It depends on teacher, on T and on the
optimizer (Adam at T = 20, alpha = 1: 0.27-0.38), and for he2 at T = 20 it is **depth-dependent** (0.23 -> 0.67).

**C8 kappa structure: the lag picture is supported at alpha = 1/2; "near-constant at alpha = 1" is REFUTED beyond T = 1.**
Mean cosine of (a_l, a_l') by lag (n = 256, sign, lin, B = 256):

| L | alpha | T | lag L/32 | L/8 | L/4 | L/2 | 3L/4 | 31L/32 |
|---|---|---|---|---|---|---|---|---|
| 32 | 1/2 | 1 | 0.76 | 0.66 | 0.55 | 0.40 | 0.29 | 0.21 |
| 64 | 1/2 | 1 | 0.74 | 0.64 | 0.55 | 0.41 | 0.30 | 0.19 |
| 64 | 1/2 | 20 | 0.57 | 0.51 | 0.44 | 0.30 | 0.15 | 0.00 |
| 32 | 1 | 1 | 0.70 | 0.67 | 0.63 | 0.57 | 0.51 | 0.49 |
| 64 | 1 | 1 | 0.68 | 0.66 | 0.64 | 0.60 | 0.55 | 0.52 |
| 64 | 1 | 5 | 0.83 | 0.80 | 0.76 | 0.64 | 0.50 | 0.36 |
| 64 | 1 | 20 | 0.74 | 0.66 | 0.58 | 0.43 | 0.25 | 0.06 |

(sd 0.01-0.06.) At alpha = 1/2 the profile is a function of |l-l'|/L (L = 32 and 64 collapse to 0.02) and decays. At
alpha = 1 it is flatter at T = 1 only (0.68 -> 0.52, still a decay); by T = 20 it decays as much as alpha = 1/2 (0.74 -> 0.06).
Two things the diffusion/ODE picture as stated does not have: (i) the cosine at the smallest lag is 0.57-0.85, not -> 1,
and does not rise from L = 32 to 64, i.e. each a_l carries a block-private component of 15-40% of its energy; (ii) for he2
at T = 20 far-apart writes are **anti-aligned** (-0.13 ± 0.03 at alpha = 1/2). kappa itself:

| alpha (L=32) | teacher | B | T=1 | T=5 | T=20 |
|---|---|---|---|---|---|
| 1/2 | lin | 256 | 0.52 ± 0.02 | 0.51 ± 0.01 | 0.39 ± 0.02 |
| 1/2 | lin | 1 | 0.67 ± 0.01 | 0.49 ± 0.02 | 0.56 ± 0.04 |
| 1/2 | he2 | 256 | 0.65 ± 0.17 | 0.47 ± 0.02 | 0.27 ± 0.02 |
| 1/2 | relu | 256 | 0.55 ± 0.06 | 0.52 ± 0.02 | 0.39 ± 0.05 |
| 1 | lin | 256 | 0.61 ± 0.04 | 0.67 ± 0.01 | 0.52 ± 0.01 |
| 1 | lin | 1 | 0.87 ± 0.01 | 0.67 ± 0.01 | 0.66 ± 0.06 |
| 1 | he2 | 256 | 0.75 ± 0.21 | 0.54 ± 0.04 | 0.43 ± 0.04 |

kappa in (0.27, 0.87) throughout; never near 0 or 1. It falls with T at B = 256, is higher at B = 1, and is lower for he2
at T = 20; lin and relu agree. Components at alpha = 1/2, L = 32, B = 256, T = 5: pair-coherence own 0.58, local 0.21,
second 0.54, with energy shares own 0.42, local 0.32 (the "local" part, W2(0) on the feature change, is the incoherent one).
No kernel recursion or quadrature was computed, so "computable" is untested.

**C9 order of limits: no width dependence seen at L = 64 for n = 128..1024; weak evidence.** (T = 5, sign, lin, B = 128.)

| alpha | n | rho | r_xa | kappa | theta |
|---|---|---|---|---|---|
| 1/2 | 128 | 0.0046 ± 0.0009 | -0.0032 ± 0.0007 | 0.51 ± 0.02 | 0.129 ± 0.004 |
| 1/2 | 512 | 0.0091 ± 0.0075 | -0.0026 ± 0.0008 | 0.53 ± 0.01 | 0.153 ± 0.043 |
| 1/2 | 1024 | 0.0080 ± 0.0050 | -0.0033 ± 0.0004 | 0.55 ± 0.01 | 0.145 ± 0.031 |
| 1 | 128 | 0.371 ± 0.018 | -0.0004 ± 0.004 | 0.686 ± 0.004 | 1.12 ± 0.08 |
| 1 | 512 | 0.415 ± 0.039 | -0.002 ± 0.001 | 0.701 ± 0.013 | 1.28 ± 0.21 |
| 1 | 1024 | 0.411 ± 0.039 | -0.002 ± 0.001 | 0.699 ± 0.026 | 1.27 ± 0.20 |

kappa rises 0.51 -> 0.55 with n at alpha = 1/2 (about 2 sd); everything else is flat within noise, including L/n = 1/2.
E1 at L = 16 is likewise flat from n = 128 to 2048 (kappa 0.47, 0.51, 0.52 at T = 5: the same small rise). An 8x range in n cannot rule out L = o(n^p).

## Realized vs pooled (P162's caveat)

Every rho above is from the Gram pooled over probe inputs for one training history. Its spread (n = 256, L = 32, sign, lin),
6 data histories at a fixed init vs 6 inits at a fixed history:

| alpha | B | T | rho over histories | rho over inits | range over histories |
|---|---|---|---|---|---|
| 1/2 | 256 | 5 | 0.011 ± 0.003 | 0.013 ± 0.003 | 0.006..0.015 |
| 1/2 | 1 | 5 | 0.013 ± 0.008 | 0.007 ± 0.002 | 0.005..0.026 |
| 1/2 | 1 | 20 | 0.045 ± 0.013 | 0.028 ± 0.005 | 0.025..0.060 |
| 1 | 256 | 5 | 0.38 ± 0.07 | 0.43 ± 0.01 | 0.26..0.44 |
| 1 | 1 | 5 | 0.21 ± 0.11 | 0.14 ± 0.02 | 0.13..0.39 |
| 1 | 1 | 20 | 0.43 ± 0.06 | 0.39 ± 0.04 | 0.33..0.48 |

**For B = 1 the realized rho varies by history** by a factor up to 3-5 (T = 5), more than across inits; the variation is
mostly in theta/f (how far the weights moved), kappa varies less (0.55 ± 0.10). At B = 256 history and init spreads are
comparable, except alpha = 1, T = 5 where history spread (0.07) exceeds init spread (0.01). At T = 1 the spread is small in all cases.

## What is noise / not shown

- All T = 1 rho values at alpha = 1/2 (1e-3 scale) and every r_xx are at the null level.
- The sign of r_xa for he2, the 1/sqrt(n) vs 1/n question for G_xx, and the C5 threshold are unresolved.
- Negative r_xa was seen for lin (sign and Adam) at every n; I did not derive it, and it is not seen for he2.
- One model family (ReLU MLP blocks, frozen embedding, d0 = 32), one readout lr, T <= 20, three seeds.

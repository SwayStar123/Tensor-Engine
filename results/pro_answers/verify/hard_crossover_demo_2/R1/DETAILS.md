# R1 / O1: the loss-optimal base lr of a sign-type optimizer with feedback, and its width drift

Labels: [proved] / [heuristic] / [numerical]. Drift = octaves of optimum base lr per width doubling, positive = rises.
Scripts and logs are in this directory: `core.py` (simulator + recursion), `curve.py`, `ref_repro.py/.out`,
`toys.py`, `toys1-3.out`, `pair.py`, `pair_stats.out`, `pair_drift.out`, `formula.py/.out`, `marg.py/.out`,
`demo.py`, `demo_nsr.out`, `demo_unigram.out`, `demo_sim*.out`, `softmax.py`, `sm_*.out`.

## 1. Model class and the functional (NSR)

Class. m iid rows; W (m x n) from 0; atoms v with law p; features x_v in R^n; residual r = W X^T - A;
L = (1/2m) sum_v p_v |r_v|^2. Batch: counts c ~ Mult(P, p), label noise tau: G = (c*r - sqrt(c) tau zeta) X.
Step: W -= (eta0 s_t / n) u_t; u from SGD-momentum, sign, Adam.

Whitened function space [proved algebra]: rt = r D^(1/2), D = diag p; M_n = D^(1/2) X X^T D^(1/2) / n = Q Lam Q^T
(trace ~ 1); z = rt Q; L = |z|^2 / 2m. The population gradient is Gbar = P z Lam^(1/2) Y (Y the right singular
basis), so per row and per entry
  signal power  S_t = sum_k lam_k e_k,   e_k = E z_k^2
  noise power   N_t = sum_k lam_k N_k,   N_k = (tau^2 + sum_v q_vk^2 rho_v / p_v - e_k) / P,  rho_v = sum_k q_vk^2 e_k
  rho^2(t) = S_t / N_t,   1/P_Gbar(t) + 1/n = sum lam^2 e / sum lam e,   1/P_x + 1/n = sum lam^2 / (sum lam)^2.
So round 1's kernel numbers are the 0th-2nd moments of the joint spectral measure (lam_k, e_k) and of (lam_k).

Closure (the only approximations): entries of G exchangeable and Gaussian; cross-mode correlations of z dropped;
the entrywise map replaced by its Bussgang decomposition at the current rho^2:
  u = (c_s Gbar + c_n Noise) / sigma_N + nu xi,   xi white in weight space.
  SGD: c_s = c_n = 1 (no normaliser), nu = 0.
  sign: c_s = c_n = sqrt(2/pi) / sqrt(1 + rho^2), nu^2 = 1 - 2/pi.
  Adam(b1, b2): v_ij = sigma_N^2 (1 + rho_f^2 + r_ij^2), r ~ N(0, rho_p^2), rho_p^2 the part of the signal that
    persists over the momentum window (per mode: E mz^2 / E z^2); gains kappa E(1+r'^2)^(-3/2) on the persistent
    signal and kappa E(1+r'^2)^(-1/2) on fresh parts, both / sqrt(1 + rho_f^2); kappa = 0.985347 and the white
    long-run variance use c_2 = 0.979326 (round 1's exact quadratures). Momentum is carried exactly per mode.
Recursion per mode k (state: second moments of (z, EMA z, EMA noise)):
  z_k <- z_k - a s_t lam_k (g_s muhat^z_k + g_n muhat^eps_k) + white of variance a^2 s_t^2 nu^2 lam_k / n,
  g = c / sqrt(N_t) (normalised optimizers), a = eta0.
Functional: L_T(a) = (1/2) sum_k e_k(T) + unlearnable constant; eta0* = argmin_a L_T(a).

What one step reads [proved inside the closure]:
  E dL = - a s g_s sum lam_k e_k + (1/2) a^2 s^2 [ g_s^2 sum lam_k^2 e_k + g_n^2 sum lam_k^2 N_k + nu^2 sum lam_k / n ].
  The aligned gain reads the first spectral moment (trace: no crossover; this is T3.0). The curvature cost reads
  the second moments (1/P_Gbar + 1/n, 1/P_x + 1/n) and the white part nu^2/n: this is the fresh action A^2 with its
  1 + h/n. The per-step-greedy optimum is Q. Over T steps e_k(t) is transported (fast modes deplete first), so
  L_T reads the whole joint measure: sum_k e_k(0) exp(-2 a lam_k Gamma_T) + floor, Gamma_T = sum_t s_t g_t.

Width enters in three places only: the spectrum Lam_n; the white term nu^2/n; e_k(0; n).
Under Gaussian-coordinate features (round 1's M1) Lam_n is the generalised Marchenko-Pastur law of the population
spectrum at aspect N/n. A cluster of N_c near-degenerate population modes spreads to (1 +- sqrt(N_c/n))^2: first
order in n^(-1/2). The second moment's 1 + N/n (the h of F and Q) is second order. Population modes beyond rank ~n
are unresolved: their sample curvature is (tail mass)/n.

## 2. Loss curve and optimum against simulation [numerical]

`curve.py`, uniform V = 128, n = 256, T = 128: NSR/simulation loss ratio over lr 2^-6..2^7: SGD 0.956-1.005,
sign 0.957-1.005, Adam 1.001-1.104 (before the persistence split of the Adam gains: up to 2.3).

Referee toys (REF_T2), NSR from feature draws independent of the referee's (`ref_repro.out`):
  gaussA Adam  128..2048   referee -1.163 -0.859 -0.447 -0.238   NSR -1.062 -0.867 -0.398 -0.189
  gaussA SGD               referee -1.276 -0.870 -0.469 -0.226   NSR -1.189 -0.899 -0.429 -0.205
  gaussA T=512 Adam 256..  referee -0.911 -0.451 -0.289          NSR -0.979 -0.420 -0.223
  teacher Adam 64..1024    referee +0.875 +1.015 +0.722 +0.315   NSR +0.959 +0.980 +0.737 +0.333
  teacher SGD              referee +1.154 +1.083                 NSR +1.141 +1.082 +0.786 +0.324
  orth Adam                referee -0.026 -0.006 -0.005          NSR +0.001 +0.000 +0.000
Absolute optima agree within 0.02-0.14 octaves (0.06 at gaussA n = 128 Adam).
F predicts +0.21 +0.13 +0.076 +0.041 for gaussA and +0.17 .. +0.03 for the teacher toy.

New toys (`toys1-3.out`; 8 seeds, paired SE; NSR from independent draws). Drift per doubling 64->128->256->512:
  A1 unif V32 sign             meas -0.813(44) -0.403(17) -0.211(12)   NSR -0.884 -0.434 -0.176
  A2 unif V32 sign tau=4       meas -0.441(20) -0.271(14) -0.142(11)   NSR -0.437 -0.277 -0.128
  A3 unif V32 Adam tau=.1 T256 meas -0.802(57) -0.351(23) -0.153(13)   NSR -0.928 -0.361 -0.163
  B1 Zipf V512 sign            meas +0.883(45) +0.896(52) +0.581(26)   NSR +0.971 +0.795 +0.605
  B2 Zipf V512 Adam            meas +1.089(35) +1.209(36) +0.659(29)   NSR +1.138 +1.056 +0.695
  B3 Zipf V512 SGD             meas +1.157(38) +1.253(32) +0.690(24)   NSR +1.231 +1.149 +0.750
  C1 Zipf V512 spike.3 shared target Adam T256
                               meas +1.193(69) +1.006(74) +0.502(79)   NSR +1.131 +1.117 +0.709
  C2 unif V64 spike.5 sign     meas +0.120(34) -0.010(36) -0.052(17)   NSR +0.358 +0.027 -0.074   FAILS at n = V
  D1 Zipf V2048 Adam P256      meas +0.962(30) +0.991(20) +1.031(39)   NSR +1.060 +0.956 +1.060
  D2 Zipf(1.5) V2048 sign tau=.3 P256
                               meas +0.222(59) +0.113(40) +0.123(17)   NSR +0.449 +0.238 +0.258   FAILS (2x)
  E1 unif V256 sign T32 tau=.3 meas +1.249(60) +1.130(71) +0.339(48)   NSR +1.224 +1.079 +0.365
  E2 unif V256 Adam const lr   meas +1.328(14) +1.188(14) -0.127(19)   NSR +1.284 +1.188 -0.081   sign flips at n = V
  F1 teacher V2048 sign        meas +0.861(42) +0.833(33) +0.613(32)   NSR +0.929 +0.878 +0.595
  G1 orth V64 sign             meas +0.033(5)  +0.008(4)  +0.016(5)    NSR +0.031 +0.016 +0.008
  G2 orth V64 Adam             meas -0.068(10) -0.033(7)  -0.024(8)    NSR -0.001 -0.000 -0.000   FAILS (misses O(N/n))
Failures and their boundary: (i) few modes carry the gradient (heavy head / spike with sign; P_Gbar of a few):
the per-row normaliser is not self-averaging; (ii) n = V edge; (iii) Adam with exactly width-invariant spectrum:
a negative term of about -0.07 (N/n) is missed.

Softmax heads (`softmax.py`, Vin = 64 Gaussian-feature tokens, trained head, teacher softmax(log pi + 2g)):
  V_out = 16, sign, n = 64..512: measured -0.103(14) -0.098(49) -0.134(43); row-wise NSR (second-order expansion at
  the teacher, H -> diag q) +0.506 +0.320 +0.194: FAILS, wrong sign. The run does not reach the teacher's quadratic
  basin (loss 0.10-0.18), so the curvature is not the teacher's. No softmax functional is claimed.
  V_out = 16, Adam: measured -0.279(27) -0.207(41) -0.184(39); row-wise NSR +0.217 +0.070 +0.023: FAILS.
  V_out = 1024, sign, n = 32..256: measured +0.343(150) -0.092(90) -0.181(43); row-wise NSR +0.251 +0.110 +0.128: FAILS.
  The sign flips at n = Vin = 64, not at V_out: a linear head's classes are separate rows, so the loaded modes are
  the input atoms. (REF_T3's V sits behind a fixed n-dim readout, a bottleneck: there V > n is unresolved.)
  All three measured heads follow the resolution rule of section 6 in sign.

## 3. Drift decomposition [heuristic; numerical check]

Reduced functional (no memory, g constant): stationarity sum_k w_k = a F'(a), w_k = kappa_k e_k exp(-kappa_k),
kappa_k = 2 a Gamma_T lam_k. Differentiating in log n:
  drift = - [ <(kappa - 1) delta>_w + f_n - <phi>_w ] / <kappa>_w,
  delta_k = dlog lam_k/dlog n, phi_k = dlog e_k(0)/dlog n, f_n = dlog floor/dlog n at fixed a.
`formula.out` (SGD, uniform tokens): formula / NSR = -0.747/-0.910, -0.349/-0.450, -0.169/-0.247 (T = 128);
-0.975/-1.019, -0.461/-0.499, -0.229/-0.269 (T = 512); <kappa>_w = 2.9-6.5. It carries 65-95% of the drift.
- Spectral term: the optimum reads the width slope of the curvature of the marginal modes (kappa of order 1-6,
  the slowest loaded modes at the horizon). Resolved degenerate cluster: delta > 0 at its lower edge
  (sqrt(g)/(1-sqrt(g)), g = N_c/n): drift < 0, measured at 0.4-0.65 of the lower-edge slope. Unresolved tail:
  delta ~ -1: drift > 0, up to ~ +1 (SGD, Adam), ~ +0.6-0.9 (sign).
- Floor term: the white part gives floor ~ (1 + h'/n), h' = (nu^2/c^2) N_eq: (pi/2 - 1) N_eq for sign, 0.0087 N_eq
  for Adam(0.9, 0.95). It is the only F-like term: + h'/((n + h') <kappa>). G1 isolates it: measured secant
  +0.019(2), NSR +0.019, F (h = 100) +0.16.
- Failed candidate: "the drift is the width slope of the late population gradient's Rayleigh share,
  lam_marg(n) = sum lam^2 e_T / sum lam e_T, read at each width's optimum" (`marg.out`): correlation -0.15, sign
  agreement 0.41 over 27 doublings. The optimum moves the residual measure; a one-number late statistic per width
  does not determine the drift.

Why the referee toys did what they did:
- gaussA (V = 128 <= n): resolved degenerate cluster; the lower MP edge (1 - sqrt(V/n))^2 rises with n; the optimum
  falls. First order in sqrt(V/n) against F's second order: -0.24 against +0.041 at 1024 -> 2048 (6x).
- teacher (V = 1024 > n, W* in R^(m x n)): n loaded modes sharing a fixed trace: marginal curvature ~ 1/n: +1.
- orthogonal features: Lam_n width-free; only the floor term is left: |drift| <= 0.03.
- SGD shows the same because the spectrum, not the entrywise map, carries the width dependence.
- REF_T3's toy (trained hidden n x n matrix, relu, fixed readout, softmax) is outside the class and was not
  recomputed. Its signs follow the resolution rule [heuristic]: V = 4096 > n: positive at every doubling;
  V = 16: positive only while n < Vin = 64, then within +-0.2 of zero.

## 4. Step-1 statistics do not determine the drift [numerical counterexamples]

Pair II (`pair.py`; uniform V = 64, P = 64, tau = 1, T = 128; same features, same noise). A: flat mode energies.
B: energy on three modes with the same 0th, 1st, 2nd spectral moments, slow atom at 0.7, 0.6, 0.5 of the mean
curvature at n = 128, 256, 512. Measured step-1 statistics (4 seeds; `pair_stats.out`):
  n=128  A: rho^2 .490(7)  P_x 63.7  P_Gbar 65.2(1.1)  h(1) 102.6(1.5)   B: .494(19)  63.7  61.0(6.1)  96.3(3.5)
  n=256  A: .494(6)  63.7  64.9(.7)  101.9(1.2)                          B: .518(49)  63.7  64.9(4.0)  101.7(2.5)
  n=512  A: .497(6)  63.9  64.6(.3)  101.8(.7)                           B: .499(44)  63.9  63.7(.9)   101.5(.5)
Optimum drift 128->256->512 (8 seeds):
  sign  A -0.753(15) -0.386(6)     B +0.048(40) -0.005(34)
  Adam  A -0.915(24) -0.437(11)    B -0.097(64) -0.125(49)
(NSR fails on B, three loaded modes: +0.09 +0.18.)
Pair I (nothing tuned per width): A uniform V = 128, unit targets, tau^2 = 1; B two-level law (40 tokens at 1/80,
160 at 1/320), target energies (0.625, 2.5), tau^2 = 0.4375. rho^2 0.249/0.254, P_x 127/128, P_Gbar 127/127 at
every width; the directly measured h(1) differs (202 against 257: the ratio-of-expectations law misses it).
  sign  A -0.474(36) -0.670(14)    B +1.026(54) -0.582(23)
  Adam  A -1.148(41) -0.865(13)    B +1.226(35) -1.229(32)     (NSR B: +1.092 -1.096)
Minimal extra input that does determine it inside the class: the joint spectral measure (lam_k(n), e_k(0)) of the
read's sample Gram at each width, i.e. where the residual sits relative to the resolved modes.

## 5. Demo shapes (Adam (0.9, 0.95), T = 512, demo schedule, 256 -> 2048, P = 262144; no weight EMA, no decay)

NSR on a declared family: N uniform atoms, shared feature direction of share s, shared-target share b, rho0^2 in
{0.3, 30} (`demo_nsr.out`). Secant per doubling (first doubling in brackets):
  trained position-mixed reads, P_x 1.2-6.5 (s .3-.9, N 8-16)   -0.003 .. -0.107   [-0.003 .. -0.197]
  block-0 w2/wo-like, P_x 35 (s .1, N 64)                        -0.141 .. -0.255   [-0.246 .. -0.441]
  token reader, 128 degenerate atoms (P_x 84 at n = 256)         -0.49 .. -0.55     [-0.82 .. -1.05]
  token reader on the counted unigram table, V = 50304 >> n, iid per-token targets, fixed Gaussian features
  (`demo_unigram.out`)                                           +0.69 (rho0^2 .3), +1.08 (rho0^2 40)
  F at the same P_x: +0.001 .. +0.085.
Simulation at the demo shape (5 seeds): s = .6, N = 16, bulk targets, rho0^2 = .3: measured -0.133(20) -0.067(13)
-0.033(9), secant -0.078(5); NSR -0.168 -0.075 -0.048, secant -0.097.
  s = .6, N = 16, shared targets, rho0^2 = 30: measured -0.120(19) -0.069(16) -0.033(10), secant -0.074(5); NSR secant -0.092.
  s = .3, N = 16, bulk targets, rho0^2 = 30: measured -0.120(8) -0.069(17) -0.027(15), secant -0.072(6); NSR secant -0.100.
NSR overstates these three by 25-40% (first doubling z = -1.7, -2.3, -7.4); sign and order are right.
Adam's floor term is below +0.001 at these fans. So inside the class F and Q's positive drift is absent for Adam at
T = 512; what is left is the spectral term, whose sign is set by resolution.

Premises of every number in this section: fixed Gaussian-coordinate features with a width-independent population
spectrum (M1 + W); linear read, quadratic loss; exchangeable entries; one read. The real network's token readers
have trained embeddings in front of them (features are not fixed), and its curvature is the softmax's; neither is
in the class.

## 6. Sign statement

Inside the class (checked on 15 toys, 2 pairs, the referee toys):
  S-  every loaded population mode of the read is resolved at the proxy (N_load < n) and clustered: drift <= 0;
      size ~ 0.4-0.65 of dlog2 (1 - sqrt(N_c/n))^2 per doubling; with N_c <= 16 at n >= 256: secant >= -0.11.
  S+  loaded modes beyond rank n (N_load > n): drift > 0, +0.5 .. +1.2.
  S0  width-invariant sample Gram (orthogonal features): only the floor term: sign +0.02 .. +0.03 at N = n = 64,
      Adam -0.07 N/n .. 0.
  Mixed spectra change sign across doublings (E2 at n = V; pair I B: +1.2 then -1.2).
F and Q are not the law in any of them; under the premise that makes h exist (M1) the spectral term is first order
and F's is second order.

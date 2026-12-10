# ADV: breaking the fixed-Q width exponents at Q >> n

Read and think only; no code run. Every number is hand arithmetic (shown). Labels: REFUTED / CROSSOVER /
CONSTANT-ONLY / NO EFFECT / OPEN. Papers: `docs/papers/` quoted from the repo; engine statements read from
`tensor_engine/{effective_positions,assumptions,calculus,counts}.py` (read only).

## 0. Verdict

- **No exponent the engine derives for a dense Llama at the release is refuted by a natural program.** Every route
  either keeps its exponent (Frobenius, signal, per-entry reads), or changes it only in a quantity the coefficient
  derivation does not use as its binding criterion (operator norm, stable rank, in-batch coherence, fresh-input
  isometry of polar steps).
- **Where the exponent of a *read* genuinely changes at Q >> n** (the fixed-Q TP value is no longer the value):
  (i) operator norm / stable rank of the noise gradient, slope 1 -> 1/2; (ii) the fresh-input effect of a full-rank
  polar update, slope -1/2 -> 0; (iii) a sign-like update's in-batch output, amplitude slope 1 -> 1/2. All three are
  CROSSOVERs at Q ~ n or Q ~ P_eff; the release sits 128-1024x past the first and (if P_eff = Q) 160x past the third.
- **The one thing I could not close (OPEN, most damaging):** (iii) depends on the *declared* P_eff. If the demo graph
  declares P_eff = T = 1024 (per sequence, as `PER_TOKEN_POSITIONS` suggests) the engine's own sign-step crossover fan
  h = pi P_eff/2 - 1 = 1607 lies INSIDE the release widths [256, 2048]; if P_eff = Q it is 411,774. Section C.
- Not Q-driven but inside the release range: Adam's random-walk displacement c sqrt(k/n) crosses O(c) at n = k c^2
  (k = 512 steps), Section D; and all release widths are below 20 tokens per parameter, Section I.

## 1. Release constants (hand computed)

| quantity | n=256 | 362 | 512 | 1024 | 2048 |
|---|---|---|---|---|---|
| Q/n (Q = 262144) | 1024 | 724 | 512 | 256 | 128 |
| V/n (V = 50304) | 196.5 | 139 | 98.3 | 49.1 | 24.6 |
| T/n (T = 1024) | 4 | 2.83 | 2 | 1 | 0.5 |
| k/n (k = 512 steps) | 2 | 1.41 | 1 | 0.5 | 0.25 |
| non-embedding params 49 n^2 | 3.21M | 6.42M | 12.8M | 51.4M | 205.5M |
| embed + unembed 2 V n | 25.8M | 36.4M | 51.5M | 103.0M | 206.0M |
| D/N total (D = 2^27 = 134.2M) | 4.63 | 3.14 | 2.09 | 0.87 | 0.326 |
| D/N non-embedding | 41.8 | 20.9 | 10.4 | 2.61 | 0.653 |

Per layer: attention 4n^2 (heads n/64 x 64 = n), SwiGLU 3 n (11n/4) = 8.25 n^2, total 12.25 n^2 x 4 layers = 49 n^2.
Q/n >> 1 over the whole range; the first crossover, Q = n, is at n = 262144, 128x above the top width.

Zipf law used below (s = 1, V = 50304): H_V = ln 50304 + 0.5772 = 10.8257 + 0.5772 = 11.403;
f_r = 1/(11.403 r); p_c = sum f^2 = zeta(2)/H^2 = 1.6449/130.03 = 0.01265; 1/p_c = 79.0; sqrt(p_c) = 0.1125.
A real corpus is not exactly Zipf-1; every Zipf number is conditional on that law.

## A. Route (a): batch gradient spectrum, operator vs Frobenius (REFUTED for op-norm reads; NO EFFECT for F reads)

Setup. G = (1/Q) sum_q g_q x_q^T, m x n, per-sample ||g x^T||_F = 1 (so gamma sigma = 1/n at m = n), samples independent,
noise part N, signal part S = E[g x^T] with ||S||_F = c = B_noise^(-1/2) (c^2 = 1/B_noise: the standard noise scale).

- Frobenius: E||N||_F^2 = (1/Q^2) sum_{q,q'} E[g_q.g_q' x_q.x_q'] = (1/Q^2) Q (m gamma^2)(n sigma^2) = 1/Q, any n, Q.
  Signal/noise = c^2 Q = Q/B_noise. Exponent in n: none. Same as fixed Q. **NO EFFECT.**
- Operator norm of N, m = n:
  - Q << n (TP regime): rank Q, flat: ||N||_op = 1/Q (each of Q terms has norm 1/Q); stable rank F^2/op^2 = Q.
  - Q >> n: N = (1/Q) Gamma X^T with Q >> n is a square n x n matrix with iid entries of variance 1/(n^2 Q) (Gaussian
    model): ||N||_op = 2 sqrt(n) sqrt(1/(n^2 Q)) = 2/sqrt(nQ); stable rank = (1/Q)/(4/(nQ)) = n/4.
  - Matching at Q = n: 1/Q = 1/n and 2/sqrt(nQ) = 2/n (within the factor 2 of a Wigner edge): consistent.
  - Release: 2/sqrt(nQ): n = 256 -> 2/sqrt(6.71e7) = 2/8192 = 2.44e-4; n = 2048 -> 2/sqrt(5.37e8) = 8.63e-5.
    Slope d ln op / d ln n = -1/2 over the range (fixed-Q TP value: ||N||_op = sqrt(mn)/Q -> n^+1 in raw units,
    i.e. 0 in the normalisation above where per-sample F = 1; the *relative* exponent changes by -1/2).
  - op/F = 2/sqrt(n): 0.125 (n = 256), 0.0442 (n = 2048); stable rank 64 -> 512 (slope +1).
- Signal spikes vs the noise edge (BBP, n x n): a spike of strength s_i is above the bulk iff s_i > 1/sqrt(nQ)
  (= 1.2e-4 at n = 256; 4.3e-5 at 2048). With r signal directions s_i = c/sqrt(r), detectable iff
  r < c^2 n Q = nQ/B_noise. At Q = B_noise this is r < n: **all** true signal directions of rank < n are detected;
  at Q = B_noise/10, r < n/10.
- Classification: the fixed-Q statement "the batch update is low rank and its norm is Theta(1) in op norm" is REFUTED
  at Q >> n (it is full rank with stable rank n/4). The engine reads F (Adam eps, LARS/LAMB), per-entry sign
  statistics, and for spectral steps `r = min(R, fan_in, fan_out)` (`calculus.Orthogonal`, default `rank="full"`
  = R >= every fan, which IS the Q >> n value). So the engine already encodes min(Q, n) for polar steps. Net: **NO
  EFFECT on a coefficient; the engine's default matches Q >> n.**

## B. Polar / spectral updates (Muon, Shampoo, SOAP) at Q >> n (CROSSOVER at Q = n; NO EFFECT on the lr exponent)

Setup. Exact polar step Delta W = eta U V^T of G = S + N, m = n. Then (hand check of the three pieces):

1. Isometry: all n singular values are 1, so ||Delta W x'|| = eta ||x'|| for *every* x' (not only aligned ones).
   Fixed-Q TP (rank Q update, Q << n): fresh x' gives eta ||V_Q^T x'|| = eta sqrt(Q/n) ||x'|| (CLT-suppressed); in-batch
   x gives eta ||x||. At Q >> n the suppression is gone: fresh/in-batch = 1. Fresh-effect exponent slope -1/2 (n > Q)
   -> 0 (n < Q). Release: slope 0 over [256, 2048] (flat), Q/n = 128..1024 past the crossover.
2. In-batch coherent share of the noise-driven step: G x_q = (1/Q)(n g_q) + (1/Q) sum_{q' != q} g_q' (x_q'.x_q)
   = gamma (n/Q) g_hat + gamma sqrt(n/Q) xi. Dividing by the typical singular value s = gamma sqrt(m/Q):
   Delta W x_q = eta [ sqrt(n/Q) g_hat + xi ] (m = n). Coherent share sqrt(n/Q) = 0.0312 (n = 256), 0.0884 (n = 2048),
   slope +1/2. TP (Q fixed, n -> inf): share -> 1 (slope 0). So the "in-batch is aligned (LLN)" class is REFUTED for the
   *noise* part of the step at Q >> n: the in-batch output change is a random isometry plus a sqrt(n/Q) coherent piece.
3. Useful progress is eta ||S||_* over the detected spikes (independent of the bulk): of the n unit directions only
   r_true <= nQ/B_noise carry signal; the other n - r_true are noise at the same magnitude. Fresh-input noise
   Theta(eta ||x'||) per step, n-independent.

Consequence for the engine. Every term is Theta(eta sqrt(m/n) ||x||) with an n-independent constant: both the useful
and the noise part share the polar normalisation, so the lr exponent derived from "update moves its output by
Theta(1)" is the same in both regimes. What does change is the *constant* (share of the step that is signal):
r_true/n, an n-dependent constant if r_true is fixed (e.g. r_true ~ 79 for the first layer, Section E): slope -1 over
the range if the signal rank is n-independent and the noise share dominates. This is a CONSTANT-ONLY drift of the
optimal base lr with n unless r_true grows like n. **Classification: CROSSOVER (Q = n, far behind the release), NO
EFFECT on exponent.** (Newton-Schulz quintic: 3.4445^5 = 485 >= 1/s_rel with s_rel = bulk/||G||_F ~ 1/sqrt(n) = 0.0625..0.022,
so the shipped quintic also lifts the bulk to O(1); the exact polar and the quintic agree here.)

Shampoo / SOAP: L = E[G G^T] at Q >> n is full rank with flat MP spectrum (eigenvalue ratio (1 +- sqrt(n/Q))^2 =
(1 +- 0.0312)^2 at n = 256): L^(-p) is a scalar on the noise part, so the step is Frobenius-normalised SGD on the bulk and
a whitened step on spikes. Same classification (the engine's `FLAT_GRADIENT_SPECTRUM` stated assumption is *true* for
the noise part at Q >> n, false for the signal part).

## C. Route (c): sign / Adam in-batch coherence vs population signal (OPEN: depends on the declared P_eff)

The engine already has the right object: `effective_positions.py`: "A^2 = n <s> (1 + (2/pi)(n - 1)/P_eff), crossover fan
h = pi P_eff/2 - 1"; `SIGN_UPDATE_OPERATOR`: tested gain n/sqrt(t), t = min(P_eff, n); `PER_TOKEN_POSITIONS`: "the
graph's positions ... is not grown with the tokens per step B: grown with B the lr counts B^1/2 twice".

Hand computation of the in-batch gain at the release for both declarations:

| declaration | A^2/(n<s>) at n=256 | at n=2048 | amplitude slope of A over n | crossover fan h |
|---|---|---|---|---|
| P_eff = Q = 262144 | 1 + 0.6366 x 255/262144 = 1.000619 | 1.004970 | 0.501 | 411,774 |
| P_eff = T = 1024 | 1 + 0.6366 x 255/1024 = 1.1585 | 1 + 0.6366 x 2047/1024 = 2.2725 | 0.663 | 1607 |

(A^2 = 256 x 1.1585 = 296.6 and 2048 x 2.2725 = 4654; ratio 15.69; ln 15.69/ln 8 = 1.324 for A^2, 0.662 for A.)
Fixed-Q TP (n -> inf at fixed P) gives amplitude n^1; incoherent regime n^(1/2). So at P_eff = Q the in-batch amplitude
exponent is **1/2, not 1**, over the whole release range: the width exponent of an in-batch-criterion lr is -1/2 there.

Two criteria, two exponents (hand derivation). Per-entry gradient: signal s_e per unit noise, noise-dominated entry sign
mean 0.8 s_e (0.8 = sqrt(2/pi)), with s_e = c sqrt(Q) = sqrt(Q/B_noise), n-independent if B_noise is.
- In-batch (memorised) output: eta n 0.8/sqrt(Q) + eta sqrt(n) xi  (coherent + incoherent): binding lr
  eta_inb = 1/sqrt(n) for n << Q.
- Fresh / population output: coherent part eta n 0.8 s_e: binding lr eta_pop = 1/(0.8 s_e n) = sqrt(B_noise/Q)/(0.8 n).
- Both bind (stability needs eta <= min). eta_pop/eta_inb = 1/(0.8 s_e sqrt(n)): < 1 iff s_e sqrt(n) > 1.25, i.e.
  n Q/B_noise > 1.57. At Q = B_noise this is n > 1.57; the in-batch criterion binds only if B_noise > 0.64 n Q = 4.3e7
  tokens at n = 256 (2.8e8 at n = 2048): far above the critical batch of any run at D = 1.3e8 (Power Lines
  B_opt = 0.0306 D^0.383 sequences = 39.5 sequences = 81k tokens at D = 1.34e8; arithmetic: 0.383 ln(1.342e8) = 0.383 x 18.715 = 7.168; e^7.168 = 1296; x 0.0306 = 39.7).
- So **in the release the population criterion binds and the exponent is -1, the engine's value.** The in-batch
  criterion would give -1/2 (P = Q) or -0.66 locally (P = T, mixed branch).

Classification: CROSSOVER in the in-batch read (threshold n = 1.57 P_eff; slope 0.501 at P = Q); NO EFFECT on the lr
exponent *if* the engine's maximal-update criterion is the population signal. OPEN (decisive check, no run needed):
which of the two the derivation uses for the sign-like step's "update moves its output by Theta(1)" at the demo graph,
and what `Graph.positions` is for the Llama graph (T or B T). If it is the in-batch read with P_eff = T, the
engine's lr slope in [256, 2048] is a mixed -0.66 inside a crossover at 1607, and the fixed-Q TP justification (n -> inf
at fixed P) does not apply. Sub-point (update entry): in the signal regime |u| = 1; in the noise regime the momentum-
averaged |u| = sqrt((1 - beta1)/(1 + beta1)) = sqrt(0.1/1.9) = 0.229 (rms): CONSTANT-ONLY (factor 4.4), exponent 0.

## D. Adam random walk (CROSSOVER at n = k c^2, inside the release; exponent unchanged)

Noise-dominated entries move as an accumulated sum sum_s g_s/sigma regardless of beta1 (each gradient is weighted once
in total: sum_t (1 - beta1) beta1^(t-s) = 1): displacement eta sqrt(k) per entry, independent of Q (sign saturates).
With eta = c/n and init std n^(-1/2): relative displacement c sqrt(k/n) on a fresh input (CLT, sqrt n coordinates).
- k = 512: n = 256 -> 1.414 c; 512 -> 1.0 c; 2048 -> 0.5 c. Slope -1/2 = the fixed-k TP exponent (which says it
  vanishes). It does not vanish at the release: = O(c) for n <= k c^2 = 512 c^2 (c = 0.5: 128; 1: 512; 2: 2048).
- Against the coherent drift (population signal, output coordinate): coherent eta k n 0.8 s_e, random eta sqrt(k n);
  ratio random/coherent = 1/(0.8 s_e sqrt(k n)), > 1 only if s_e < 1/(0.8 sqrt(k n)). At s_e = 1, n = 256, k = 512:
  1/(0.8 x 362) = 0.0035. So the walk is relatively small when SNR is O(1) (Q ~ B_noise); it matters in absolute
  terms (O(c) against the init), not against the signal.
- Classification: **CROSSOVER (k vs c^2 n), exponent same (-1/2), constant O(1)**. It breaks "the CLT part is
  negligible" at the release, not any exponent. Not a Q >> n effect (Q-independent).

## E. Route (b): token cross-talk, embedding-reading matrices (NO EFFECT on exponents; CROSSOVER in who is LLN)

Setup. First matrix reads token embeddings x_v (iid, V = 50304 rows). G_pop = sum_v f_v gbar_v x_v^T, response of a
fresh occurrence of token u: Delta W x_u = -eta [ n f_u gbar_u (self, LLN) + sum_{v != u} f_v gbar_v (x_v.x_u) (cross) ],
x_v.x_u = sqrt(n) z. If gbar_v are independent with equal norm, cross rms = sqrt(n) sqrt(p_c) gbar.
- cross/self for rank r: sqrt(p_c)/(sqrt(n) f_r) = 0.1125 x 11.403 r/sqrt(n) = 1.283 r/sqrt(n); equals 1 at
  r* = sqrt(n)/1.283: n = 256: 12.5; n = 2048: 35.3 (r* ~ n^(1/2)).
- Mass of occurrences whose self term wins (r < r*): H_12/H_V = 3.103/11.403 = 0.272 (n = 256);
  H_35/H_V = (3.555 + 0.577 + 0.014)/11.403 = 0.364 (n = 2048). So 64-73% of occurrences see a cross-dominated response.
- Sign (Adam) version: coherence of sign(G_ij) with the token's term is 0.7979 f_r/sqrt(p_c) = 0.622/r; coherent
  beats incoherent iff n (0.622/r) > sqrt(n), r < 0.622 sqrt(n): 9.9 (n = 256), 28.2 (n = 2048).
- Why exponents do not change: the normalising (binding) token is the top one: f_1 = 0.0877, eta n f_1 gbar = 1 gives
  eta = 1/(0.0877 n gbar); the cross term at that eta is 1.283/sqrt(n) = 0.080 (n = 256), 0.028 (n = 2048): the
  TP-vanishing n^(-1/2). First-order loss decrease eta ||G_pop||_F^2 = eta n p_c ||gbar||^2 is pure self-terms. Cross-talk
  is zero-mean on first order. **NO EFFECT.**
- Embedding input rank is not Theta(n): participation ratio of E[x x^T] = 1/(p_c + 1/n) = 1/(0.01265 + 0.00391) = 60.4
  (n = 256), 1/(0.01265 + 0.00049) = 76.1 (n = 2048). The first-layer update is effectively rank ~ 60-80 at every
  width: this is the fixed-V TP regime (V_eff = 79 < n), not V >> n. (Real corpora differ from Zipf-1.)
- Per-row exposure for the (un)embedding: row r has Q f_r = 22,988/r occurrences per step. Row count > n iff
  r < 22,988/n = 89.8 (n = 256), 11.2 (n = 2048); mass H_90/H_V = 5.083/11.403 = 0.446 vs H_11/H_V = 3.021/11.403 =
  0.265: slope ln(0.265/0.446)/ln 8 = -0.249. So 55-73% of occurrences belong to rows with Q_row < n (the fixed-Q TP
  regime) even at Q = 262144; Q >> n holds only for the top ~10-90 tokens. Per-entry SNR of a row is
  Delta sqrt(Q f_v): n-free; entries have sign accuracy by count, not by n. The engine's `effective_positions.collisions`
  already carries batch x seq_len uses with the token law. Classification: **NO EFFECT; CROSSOVER r* ~ n^(1/2)
  (cross) and r* ~ n^-1 (per-row Q_row = n).**

## F. Adam epsilon at Q >> n (NO EFFECT on exponent; CONSTANT-ONLY in Q)

rms of a mean-reduced entry: g_rms^2 = signal^2 + noise^2/Q. Both pieces carry the same width exponent iff c is
n-independent (c = B_noise^(-1/2); the engine's premise "update moves the function by Theta(1)" with per-sample
||g x^T|| = Theta(1) gives it). Then n_c = (g_rms/eps)^2 changes by Q only in its constant. Example (mu-P readout rows with
1/n multiplier, rare token f = 1e-5): g_rms = sqrt(f/Q) = sqrt(3.8e-11) = 6.2e-6, / n: 2.4e-8 (n = 256), 3.0e-9 (n = 2048)
against eps = 1e-8: ratio 2.4 -> 0.30. That is the engine's own eps ~ n^(-1) rule (eps tracks what it is added to), which
cancels it exactly; a fixed eps = 1e-8 across widths would not. For SP-style rows (no multiplier) g_rms = 6.2e-6 >> eps; the
smallest tokens still satisfy sqrt(f_min/Q) with f_min = 1.7e-6: 2.6e-6 >> 1e-8. Tuning eps at a different Q0 moves it by
sqrt(Q/Q0). **NO EFFECT** (assuming B_noise(n) is n-free: I derived it, did not verify it. Power Lines'
`B_crit` finding is a power law in D, `docs/papers/power_lines.md` Finding 5; width independence is not quoted there).

## G. Route (d): revealing and W0^T g (NO EFFECT; no natural adversary at the release shapes)

Lemma E1 says an m x n matrix queried n times is revealed. At the release every matrix is queried Q >= 128 n times in
step 1. What fresh-W0 reads exist? Uniform bands on gain ||W0^T g||^2/||g||^2 for g arbitrary, rho = fan_out/fan_in
(P60c: unconditional for rho <= rho_bar < 1: [(1 - sqrt rho)^2, (1 + sqrt rho)^2]):
- W_q, W_k, W_v per head (64 x n): rho = 64/n = 0.25 (n = 256): [0.25, 2.25]; 0.03125 (n = 2048): sqrt = 0.1768,
  [0.8232^2, 1.1768^2] = [0.678, 1.385]. Uniform over **every** g, so training cannot break it.
- down proj (n x 2.75 n): rho = 0.364, sqrt = 0.603: [0.157, 2.57].
- Full square W_q, W_o (n x n, rho = 1): hard edge; the bound is vacuous (s_min^2 ~ n^-2). Natural g has gain
  ~1 (P60c measured [0.58, 3.6] with Q ~ 2.6e5 >> d, SGD/Adam/AdamW); the gain of a generic g is 1 +- O(n^-1/2).
- up / gate (n -> 2.75 n) and unembedding (n -> V, rho up to 196): kernel of W0^T has dimension (rho - 1) fan_in.
  The unembedding's g = p - y has ||U^T e_y||^2 = row norm^2 = n x (1/n) = 1 exactly: a coordinate vector, not
  adaptive to U. Gain 1, **NO EFFECT**.
- Quenched minimum over Q tokens (RMSNorm denominators): ||W x||^2/||x||^2 has mean 1, variance 4/n (MP rho = 1
  fourth moment 2, i.e. (2/n) x 2), min over Q: 1 - sqrt(4/n) sqrt(2 ln Q) with sqrt(2 ln 262144) = 5.0: 0.375 (n = 256),
  0.779 (n = 2048): a +0.35 local slope of a *tail* statistic whose limit is 1; its n-exponent is the vanishing n^(-1/2)
  correction. Not an exponent change; matters for small-n finite effects only.

## H. Route (e) attention, route (h) others

- (e) QK-norm with head_dim 64 fixed: score = tau q_hat.k_hat, q_hat.k_hat ~ N(0, 1/64); max over T = 1024 keys =
  sqrt(2 ln 1024/64) = sqrt(13.86/64) = 0.465 tau. No n anywhere: heads grow, not the softmax's dimension. T = n at
  n = 1024 is an *unread* coincidence. **NO EFFECT.** The T x T attention-score rank is <= 64 per head < T at every n.
- (h1) Extreme statistics over Q tokens: max_{q,j} |x_qj| = sqrt(2 ln(Q n)): ln(262144 x 256) = 18.0 -> 6.00;
  ln(262144 x 2048) = 20.1 -> 6.34. d ln/d ln n = 0.026 (log, not power). **NO EFFECT** (relevant to amax scaling in
  unit-scaling/FP8 only as a log).
- (h2) Router / top-k over experts: scores of rows independent given x_q, bias b_e = w_e.mu_x is Theta(1) and quenched;
  loads converge to p_e(b_e) at Q >> n exactly as at fixed Q. **NO EFFECT.** Expert-choice top-k over Q tokens picks
  quantile (a/N) -> z = 2.0 sigma for a/N = 6/256 = 2.3%, n-free.
- (h3) Global-norm clipping at 1.0: raw unembedding gradient signal F^2 ~ p_c ||h_bar||^2 = 0.0127 n kappa (kappa the
  common-mode share of ||h||^2/n), noise F^2 ~ n/Q = 0.0078 at n = 2048. Signal > 1 for n kappa > 79: clip binds early
  at wide n. Q-independent; Adam is scale-invariant to a constant clip factor, SGD is not. Outside the engine. OPEN
  only for SGD demos.
- (h4) Summed-not-averaged statistics: loss is mean-reduced; a sum-reduced loss multiplies SGD gradients by Q (a
  constant at fixed Q). **NO EFFECT.**

## I. Route (f): duration, width bottleneck, tokens per parameter (CONSTANT-ONLY; OPEN on regime)

D = 2^27 against parameters (Section 1): D/N total = 4.63 (n = 256) down to 0.326 (n = 2048); D/N non-embedding
41.8 -> 0.653. Power Lines studied TPP 20-1280 ("Studied TPP from 20 to 1280" `docs/papers/power_lines.md`, [intro:46]);
its compute-optimal TPP is about 20.6 (`bal:149-154`), i.e. N_opt = 134.2M/20.6 = 6.5M: **every release width except
n = 256's non-embedding count is above the compute-optimal size for this D**, n = 512 (10.4 TPP non-embedding) and up are
outside the fitted TPP range. The loss is data-limited.
- Fitted law: tau_opt = 1.084 TPP^(-0.527) [app:203-204], tau = B/(eta lambda D) with mu-P-adjusted eta = eta_tilde/n.
  lambda_opt = B TPP^0.527/(c eta D) in non-embedding N: TPP ~ n^-2, eta ~ n^-1: lambda_opt ~ n^(-1.054 + 1) = n^-0.054;
  over 8x: 8^-0.054 = e^(-0.112) = 0.894. **CONSTANT-ONLY, about 11% drift of the base weight decay**, from a fitted law
  that the theory-only engine cannot use as an input, and which is extrapolated out of its fitted TPP range.
- Bjorck et al. (`docs/papers/token_horizons.md`): LR*(N, D) = C N^-0.23 D^-0.32 (fitted, GPT-3, SP). Their own
  recommendation for mu-P is to substitute N ~ n_layer d_model^2 and keep **only the depth factor**:
  "LR*(n_layer, D) = C n_layer^-alpha D^-beta" [discussion:23]: no width term, consistent with the engine's width exponent
  (no refutation); but also *no evidence at TPP < 1*. The engine's SDE tau = B/(eta lambda D) held constant is a different
  convention (base, not adjusted, eta); both give a constant base-lr exponent in width.
- Mean-field note: the TP limit at fixed steps k = 512 with fresh data has finite-width corrections in k/n =
  0.25..2 (Section D). Super-consistency of the Hessian (`docs/papers/super_consistency.md`) is the relevant transfer
  mechanism; I did not find a Q-dependent term. **NO EFFECT on the exponent; OPEN whether width benefit saturates
  (loss, not coefficient).**

## J. Route (g): MoE per-expert exposure (CROSSOVER at n = Q a/N_e; outside n <= 2048)

Expert e sees Q_e = Q a/N_e tokens per step. Per-expert rank of its gradient: min(Q_e, n); update tests as Section A-C
with Q -> Q_e. Threshold n* = Q_e. Hypothetical (not the release; N_e, a are assumptions): N_e = 256, a = 6:
Q_e = 262144 x 6/256 = 6144; N_e = 384, a = 8 (Kimi-like): 5461. Q_e/n = 24 (n = 256) .. 3.0 (n = 2048): past the crossover
but only by 3x at the top; Zipf-like expert load imbalance makes some experts' Q_e < n inside the same model.
At n >= 6144 (true DeepSeek width 7168 at the same Q) all experts are in the TP (rank Q_e) regime. The engine has
`ROUTED_EFFECTIVE_POSITIONS` (1 + Binomial(P - 1, k/N)). **CROSSOVER; slope 0 vs -1/2 as in Section B inside the Q_e > n
side.** Classification does not change an exponent the engine reads (polar: isometry both sides).

## K. Ranked table (most damaging first)

| # | candidate | label | what changes | release-range local slope | decisive check |
|---|---|---|---|---|---|
| 1 | C: in-batch sign gain vs declared P_eff | OPEN / CROSSOVER | in-batch amplitude exponent 1 -> 1/2; lr -1 -> -1/2 if the in-batch criterion binds | A: 0.501 (P = Q), 0.663 (P = T); h = 411,774 or 1607 | what `Graph.positions` the Llama demo declares and whether the criterion is in-batch or population |
| 2 | D: Adam random walk | CROSSOVER | O(c) relative size at n <= 512 c^2, k = 512 | -1/2 (same exponent as TP), value 1.41 c -> 0.5 c | the tuned base c = eta n |
| 3 | B: polar fresh-input isometry, noise share | CROSSOVER (Q = n) / CONSTANT-ONLY | fresh effect -1/2 -> 0; signal share r/n | 0 (flat); coherent share +1/2; signal share -1 if r_true const | engine default `rank="full"` already matches |
| 4 | A: op norm / stable rank of noise gradient | REFUTED (not read) | slope 1 -> 1/2 | -1/2 (op), +1 (stable rank n/4) | none: Frobenius reads unchanged |
| 5 | I: TPP < 20, tau_opt | CONSTANT-ONLY | base wd drifts n^-0.054 | -0.054 (0.894 over 8x) | none the engine can use |
| 6 | E: token cross-talk / per-row exposure | NO EFFECT, CROSSOVER r* | which tokens are LLN | r*: +1/2 (cross), -1 (row count); mass slope -0.249 | none |
| 7 | J: MoE | CROSSOVER (n* = Q a/N_e = 6144/5461) | per-expert regime | outside range | per-expert counts at the demo |
| 8 | F, G, H | NO EFFECT / CONSTANT-ONLY | logs, bands, eps | ~0 | none |

## L. What I tried and failed to break

1. SGD with Frobenius / signal reads: signal/noise = Q/B_noise independent of n (A). The population self vs cross split
   is n-free once B_noise is.
2. A natural width dependence of B_noise: tried the first layer (c = sqrt(p_c) kappa, n-free for V_eff < n), isotropic
   teacher (c = Theta(1)), per-sample F = Theta(1) by mu-P. No n-dependence found. This is the load-bearing assumption
   for Sections C, F; I did not verify it by experiment.
3. Adam per-entry SNR transition: s_e = sqrt(Q/B_noise) has no n; the transition is at Q = B_noise, not Q ~ n^a. Update
   entry changes only by the constant 0.229 vs 1.
4. Embedding rows: sign accuracy by count Q f_v not by n; common-mode logit shift is LLN at every Q.
5. Revealing: bands uniform for every g at rho = 64/n, 0.364; no natural g at rho = 1 or V/n (G).
6. Attention T >= n: nothing reads T vs n (H).
7. Router/top-k and clipping: Q-independent or n-free (H).
8. ε: the engine's n^-1 rule absorbs the Q^(-1/2) level, the exponents of the two terms in g_rms agree.
9. A natural loss producing the P60c d^-2 gain at square shape: only the P60c adversarial constructions (batch-coupled
   spectral loss, query-adaptive quadratic); natural training stayed in [0.58, 3.6] per the referee report.
10. A Q-dependent exponent change in the lr of Adam/SGD for a *dense Llama*: not found; the closest are #1 and #2.

Open questions I could not settle without running: (a) #1 (the declared P_eff and the criterion); (b) B_noise(n);
(c) whether a real corpus has the Zipf-1 p_c = 0.01265 (changes Section E numbers, not its structure);
(d) the c in Section D.

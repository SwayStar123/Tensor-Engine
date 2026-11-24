# forward_hybrid: the GDN / KDA mixer blocks in the forward law at init

Piece `forward_hybrid` of HARD_kappa_certificate (target 1, hybrid mixers; the hidden law seen by the two forward-only
roles `out.weight` and final `norm.weight`). Checkout `36fae2e`; PR #440 read from the worktree `S/wt440` (`0fe4ec4`).
Checks (numpy, one thread, never a source of a certificate constant):
`results/pro_answers/HARD_kappa_certificate.d/forward_hybrid/{mixer.py, e1_moments.py, e2_gram_dependence.py,
e3_constants.py, e4_position_zero.py}` and their `.log` files.
Labels: **proved** (proof here, or a named classical fact), **proved (code reading)** (a statement about what the
engine computes, read from the source, not executed), **numerical** (Monte Carlo over the declared law, a check or an
illustration), **heuristic**. `S/out/map.md` did not exist while this was written: the engine facts in section 0 are
my own reading and should be reconciled with it.

## Results in one table

| # | statement | label |
|---|---|---|
| R1 | One delta mixer enters the stream only through the T x T matrix G^ = (1/n) sum_h Psi_h, n = 4w heads, Psi_h i.i.d. given the input token Gram Sigma, a bounded function of a head's 258 x 64 Gaussian rows N(0, Sigma) and 768 taps. Particle = one head with its 64 channels (m = 4). | proved; identification with the particle program: code reading |
| R2 | KDA at init, in the program's leading order, is GDN with the decay logit's variance set to 0: `f_down z` is of order r^-1/2, so decay = exp(-5 sigmoid(-4)) = 0.913994, deterministic. The "deterministic limit" clause of `KAPPA_PARTICLE_BIAS` is vacuous for the two forward-only roles. | proved (code reading) |
| R3 | At the model's own width the same `f_down` gives decay logits of variance 1/r (r = width / 256): 1 at the proxy, 0 in the limit. A limit-to-execution gap with no small parameter at the proxy, outside F_X. | proved (law); its size on kappa: open |
| R4 | Psi_h is PSD with diagonal < 1: m_j <= 2^j in the max-entry norm, m_2 <= 4096 in Frobenius. Sol's bound applies to the head average with no regularity of the mixer at all. Numerical Frobenius moments: m_2 = 14.6, m_4 = 219, m_6 = 3425 (GDN; KDA 14.6, 222, 3501). | bound proved; values numerical |
| R5 | Exact factorisation Gamma(Sigma) = E[Psi] = kappa_sigma(Sigma) ∘ Omega(Sigma) (Hadamard): gate kernel times normalised-read kernel; Gamma_tt = 0.293379 x E[ms_t / (ms_t + eps)]. | proved; 0.293379 by quadrature |
| R6 | The mixer kernel does not preserve block-diagonality: for two independent sequences Gamma[s, t'] = +0.041 (GDN), +0.043 (KDA) against a diagonal of 0.29 (SiLU's positive mean in v, q, k). Dense blocks map a zero cross-sequence Gram to exactly zero in the limit. | proved (nonzero / zero); values numerical |
| R7 | Output RMSNorm: position 0 is o_0 = beta c v_0, normalised output chi_eps(x) v_0 / rms(v_0), x = beta c rms(v_0), chi_eps(x) = x / sqrt(x^2 + eps): a smoothed sign of width sqrt(eps) / sd(x) = 0.052. 7.5% of heads are below eps there; eps removes 10.4% of position 0's output energy. | formula proved; numbers numerical |
| R8 | E[(ms(o_t) + eps)^-p] is bounded uniformly in eps iff p < (t + 1) / 2: the 64 channels do not regularise the output norm (vanishing order min(t + 1, 64)), unlike the q / k L2 norm (order 64). | upper half heuristic (engine's `DELTA_RULE_ROWS`), numerical check; t = 0 divergence proved |
| R9 | Clamp (1e-12) and decay cap: probabilities <= 1e-339 and 2.4e-46 per row; removed by localisation at a cost <= 1e-19 ||X||_L2. | proved (crude constants) |
| R10 | Sigma -> E[F | Sigma] is real-analytic on Sigma > 0 for any bounded F (no smoothness of the mixer needed); exact L2 norm of the j-th score, j! sqrt(g_j). Useless as a constant: 128.5, 2.3e4, 5.2e6, 1.2e14 for j = 1, 2, 3, 6 per unit of one Gram entry. | proved |
| R11 | With a unit diagonal, a j-th Gram derivative needs j (not 2j) derivatives per position. The pathwise (IBP) bound is inflated by Lambda_{t,j} = E[(E ms_t / (ms_t + eps))^(j/2)]: 41 / 8.8e3 / 2.6e6 at t = 0 for j = 2 / 4 / 6, still 1.3e3 at t = 15, j = 6 (chi^2_64: 1.2). | lemma proved; Lambda numerical |
| R12 | The head average alone is not the obstacle (prefactor 1/64, 64 times better than dense attention's KV groups). The obstacle is the composition delta block -> next delta block: the next block's law as a function of its input Gram through the output RMSNorm. No route here gives a constant within 3 orders of the allowance at third order. | heuristic (assembled from the above) |
| R13 | Mixed-order lemma: a block of multiplicity m expanded to order k in 1 / n contributes Lambda_k B_k / (m V)^k, Lambda = (4, 4, 5). Stream averages (m = 256) need only two Gram derivatives. | proved |
| R14 | The engine's GDN refusals (`smooth_reach`, `degenerate_at_init`, `_tail_guard`, `CLAMP_BRANCH_PARTICLES`) are about the step line and the backward pass; none applies to the forward value the two forward-only roles read. | proved (code reading) |

## 0. Engine facts used

- Mixer: `experiments/models/llama.py:61-97`. heads = width / 64 (`:68`); taps `randn(heads, 64, 4) / 2` (`:71`,
  `KERNEL = 4` `:21`); q, k = `F.normalize(silu(short_conv(W z)))` (`:86-87`); v = `silu(short_conv(W z))` (`:88`);
  beta = sigmoid(b_proj z) (`:89`); decay = `bounded_decay(a_proj z - 4)` (GDN, `:93`) or
  `bounded_decay(f_up(f_down z) - 4)` (KDA, `:91`; `DECAY_BIAS = -4` `:22`); output
  `F.rms_norm(delta_rule(...), (64,), eps=1e-6)` (`:94-95`, `OUTPUT_NORM_EPS` `:26`); gate = sigmoid(g_proj z)
  (`:96`); return `wo(gate * o)` (`:97`). Block: `x + mixer(attn_norm(x))`, `nn.RMSNorm(width)` with default eps
  (`:160-168`).
- Scan: `tensor_engine/torch_ops.py:33-58`: S <- alpha_t S; S <- S - beta_t k_t (k_t^T S); S <- S + beta_t k_t v_t^T;
  o_t = S^T q_t; state zero before position 0, one scan per batch element.
- Short conv: `tensor_engine/primitives/shortconv.py:275-285`, y_t[c] = sum_{j<4} w[c, j] x_{t-j}[c], zero padding on
  the left: causal, depthwise, per sequence; positions 0, 1, 2 see 1, 2, 3 taps.
- `bounded_decay`: `tensor_engine/activations.py:86-87, 118-124, 149-159`: min(exp(-5 sigmoid(x)), 1 - 2^-24). Smooth
  except for the float32 cap, a kink at logit -18.245 (`e3_constants.log`).
- Layer pattern: `experiments/demos/plan.py:29-33, 40`: depth 4; hybrids (delta, delta, delta, attention); dense four
  attention blocks. Attention: `llama.py:31-58`, kv_heads = heads / 4 (`:37`), QK-norm = RMS norm over 64 channels.
- Init (engine arm, `experiments/demos/PROTOCOL.md:298-325`): linear maps std n^-1/2 with base 1 / sqrt(fan-in)
  (`primitives/linear.py:638-643`), so every preactivation row of wq, wk, wv, b_proj, a_proj, g_proj is N(0, Sigma)
  with unit variance; taps std 1/2 (`shortconv.py:227-229`); `f_down` std n^-1 (`PROTOCOL.md:322`), `f_up` std 1/8.
- Particle program: `Layout.vsize = round(base * virtual)` for growing dims (`tensor_engine/tp/tape.py:327`); a
  matrix with two growing sides is a `GrownMatrix`, Gaussian init never materialised (`tp/program.py:210, 490-520`);
  a parameter with one growing side is an explicit array drawn at the virtual shape (`program.py:520-541`); the
  delta rule is unrolled exactly with dk = 64 fixed (`primitives/delta_rule.py:733-783`); the norm over a fixed
  statistic with particle rows keeps its eps (`primitives/norm.py:670-727`); a smooth map is expanded around its
  width-leading inputs (`tp/series.py:821-`). Step and held-out batches run as one forward (`tp/kappa.py:465-476`):
  at B = 1, P = 32 the forward has two sequences, T = 64 token columns. Token ids are uniform over the id input's
  size (`kappa.py:139-157`).
- Sizes at virtual width w (base sizes at the proxy: width 256, heads 4, kv heads 1, SwiGLU hidden 704): stream
  N = 256 w particles, heads n = 4 w, each with its 64 real channels, kv heads w.

Notation. T = 64 token columns in two sequences of P = 32. z = attn_norm(x), an N x T array;
Sigma = z^T z / N, the token Gram, with unit diagonal (default eps is machine eps: Sigma_tt = 1 - O(1e-16)).
sigma = sigmoid. alpha_0 = exp(-5 sigma(-4)) = 0.913994. t = 1/w only where F_X(t) is meant.

## 1. Exact block structure

**Theorem 1 (one mixer, given its input) — proved for the Gaussian network; code reading for the program.**
Condition on the stream rows (hence on Sigma). For each head h in [n], n = 4w, draw independently

- rows q~_c, k~_c, v~_c, g~_c in R^T for c in [64], and b~, a~ in R^T (GDN) — 258 rows, i.i.d. N(0, Sigma);
- taps w^q, w^k, w^v in R^{64 x 4}, i.i.d. N(0, 1/4), independent of everything.

Put, per sequence and per channel, u^x_t[c] = sum_{j < 4, t - j >= 0} w^x[c, j] x~_c[t - j] for x in {q, k, v},

    q_t = N(silu(u^q_t)), k_t = N(silu(u^k_t)), N(y) = y / max(|y|, 1e-12),  v_t = silu(u^v_t),
    beta_t = sigma(b~_t), alpha_t = min(exp(-5 sigma(a~_t - 4)), 1 - 2^-24),  gate_t[c] = sigma(g~_c[t]),
    o_t = sum_{s <= t} beta_s c_ts v_s,   c_ts = q_t^T Phi(t, s) k_s,
    Phi(t, s) = prod_{r = t..s+1} (I - beta_r k_r k_r^T) alpha_r   (Phi(t, t) = I),
    o^_t = o_t / sqrt(|o_t|^2 / 64 + 1e-6),   Phi_h[c, t] = gate_t[c] o^_t[c],   Psi_h = Phi_h^T Phi_h / 64.

Then the mixer's output rows are, given all heads, i.i.d. N(0, G^) over the N stream particles, with

    G^ = (1/n) sum_{h = 1}^n Psi_h,   Psi_h i.i.d. given Sigma, each a function of 16512 Gaussians N(0, Sigma (x) I)
                                       and 768 taps.

*Proof.* wq has i.i.d. N(0, 1/N) entries and is used once, on the T columns of z, so its (h, c) rows applied to z
are i.i.d. N(0, z^T z / N) by rotation invariance; likewise wk, wv, g_proj (64 rows per head), b_proj, a_proj (one
row per head). The matrices are independent, so the rows are. The scan formula is the unrolling of
`torch_ops.py:48-57`. wo has i.i.d. N(0, 1 / (64 n)) entries, is used once and is independent of its input, so its N
output rows are i.i.d. N(0, sum_{h,c} Phi_h[c, .] Phi_h[c, .]^T / (64 n)). The program draws the same objects:
`GrownMatrix` for the six matrices (both sides grow), explicit (4w, 64, 4) taps, the unrolled scan over the real 64
channels. ∎

Remarks (all proved).
- **Particle and multiplicity.** The particle of the only fixed-multiplicity average is a head with its 64 channels:
  m = 4, n = 4w = 128, 256, 512. A channel is not a particle: the 64 channels of a head are coupled by the two L2
  norms, the key contractions and the output norm. The per-head statistic Psi_h is a non-Gaussian function of a
  finite block and does not change with w, given Sigma.
- **The head average is not the only width-dependent step of the block.** Three averages: Sigma (N = 256w stream
  particles, m = 256, through the fluctuation of the previous stream's Gram), the head average (m = 4), and the
  Gram of the N output rows N(0, G^) added to the stream (m = 256). The second and third belong to `forward_dense`'s
  residual chain; only G^ and the map Sigma -> law(Psi) are specific to the hybrid.
- **Degree.** o_t is multi-affine in q_t, in each v_s, beta_s, alpha_s and quadratic in each k_r, of total degree at
  most 4t + 4 (128 at t = 31). On the domain |q| = |k| = 1, beta, alpha in (0, 1) every Phi(t, s) is a contraction,
  so |c_ts| <= 1, and D^j of one factor (I - beta k k^T) alpha in k vanishes for j >= 3.
- **Conv.** Causal (tap j reads t - j), zero-padded per sequence: each sequence has its own position 0.

**Proposition 1.2 (KDA) — proved (code reading).** In the particle program at init, KDA's decay is the constant
alpha_0 at leading order, so KDA's Psi_h is Theorem 1's with a~ replaced by 0 (and the cap never active).

*Proof.* `f_down` has std (1/16) r^-1 on a fan-in of 256 r, so f_down z has rows of variance Sigma / r: its series
has leading order r^-1/2 (its LLN part is zero, an odd moment). `f_up` (fan-in 64 fixed, std 1/8) keeps that order.
The decay logit is -4 + r^-1/2 (...) and `series.smooth` expands `bounded_decay` around the leading input -4
(`tp/series.py:821-834`): the order-0 coefficient is exp(-5 sigma(-4)); the r^-1/2 fluctuation is carried at a lower
order and cannot enter an order-0 coefficient. ∎

**Corollary 1.3 (the fixed-size shared map, forward-only roles).** `KAPPA_PARTICLE_BIAS`'s clause (a fixed-size map
shared across heads, random rank-d Gram after its own step) is about f_down after an f_down step. For `out.weight`
and the final `norm.weight` no f_down step is taken, f_down contributes nothing at leading order, and the limit of
the hidden law is deterministic. The clause is vacuous there: no "init-averaged" reading is needed. **proved (code
reading).**

**Proposition 1.4 (what f_down is at the model's own width) — proved.** In the network of width n = 256 r (not the
program), h = f_down z has 64 rows i.i.d. N(0, Sigma / r), shared by all heads. Given h, the logit perturbations
f_up h are i.i.d. over (head, channel) N(0, K_h) with K_h = h^T h / 64, a Wishart(64, Sigma) / (64 r): mean Sigma / r,
relative fluctuation of order 1/8 not averaged by any width, overall scale 1/r.
(i) The limit is deterministic (K_h -> 0), not random.
(ii) After averaging over h the mixer law has an expansion in integer powers of 1/r: the heads' law depends on h
only through K_h, smoothly (the logit is Gaussian and `bounded_decay` is smooth with bounded derivatives,
`e3_constants.log`), and every moment of a Wishart is a polynomial, so E_h phi(K_h) = sum_k r^-k p_k + remainder.
(iii) At the proxy r = 1 the per-(head, channel, token) decay logit has variance 1, the same as GDN's per-(head,
token) logit; the limit has variance 0. So "the limit stands for the finite width" (`KAPPA_AT_INIT`) carries an
O(1/r) = O(1) correction for KDA's decay at the proxy, which no particle-bias certificate addresses: F_X(t) is the
particle expansion of the limit object, and this is the limit-to-execution gap P411 names. Its effect on kappa is
**open** (not computed here).

**Proposition 1.5 (factorisation of the mean kernel) — proved.** Gamma(Sigma) := E[Psi_h | Sigma] satisfies

    Gamma_st = kappa_sigma(Sigma_st) Omega_st,  kappa_sigma(rho) = E[sigma(Z_1) sigma(Z_2)], corr(Z_1, Z_2) = rho,
    Omega_st = E[o^_s . o^_t] / 64,

and Gamma_tt = E[sigma(Z)^2] E[ms_t / (ms_t + eps)], E[sigma(Z)^2] = 0.293379 (Gauss-Hermite), ms_t = |o_t|^2 / 64.

*Proof.* The gate rows g~_c are independent of all other rows and taps and i.i.d. over c, so
E[gate_s[c] gate_t[c] o^_s[c] o^_t[c]] = kappa_sigma(Sigma_st) E[o^_s[c] o^_t[c]]; sum over c. ∎
Check (`e1_gdn.log`): Gamma_tt = 0.2935 at t = 31; 0.2629 at t = 0 against 0.293379 x (1 - 0.1042) = 0.2628.

**Proposition 1.6 (a common mode: the kernel map does not preserve block-diagonality).**
(a) **proved.** Let Sigma be block-diagonal over the two sequences (distinct tokens, in the limit). For s, t' in
different sequences Gamma_st' = (1/4) E_taps[M(s) . M(t')] / 64, M(s) = E[o^_s | taps], which is not zero: SiLU is not
odd (E silu(Z) = 0.2066 > 0 for every symmetric input law), so v_s, q_s, k_s all have a positive mean along the
all-ones channel direction, c_ts has a positive mean and o^_s inherits it.
(b) **numerical** (`e4_gdn.log`, `e4_kda.log`, two independent 16-position sequences, 60000 heads): the mean of the
cross block is +0.0412 (GDN), +0.0425 (KDA), se 5e-5; pairing sequence 2 with another head's taps still gives +0.0310:
three quarters of it is the mean itself, one quarter the shared taps. By position: 0.0006 at (0, 0'), 0.026 at
(3, 3'), 0.073 at (15, 15'), against a diagonal of 0.293.
(c) **proved.** A dense block maps a block-diagonal Gram to a block-diagonal mean kernel: attention's output is
sum_r p_sr v_r with v linear and centred in z and p independent of v, so its cross kernel is
sum p p Sigma_rr' = 0; SwiGLU's is E[silu(a_s) silu(a_t')] Sigma_st' = 0 (the w3 factor is centred).
(d) **heuristic, for the orchestrator and `forward_dense`.** For `out.weight` under any step,
a is proportional to sum over (step s, held-out t') of the final feature kernel K(s, t') weighted by r(s) . r(t').
In dense with distinct tokens that kernel is 0 in the limit, so E[a] is carried by token coincidences between the
two batches (expected number 32 x 32 / vocabulary: 0.02 at the 50304-id probe, B = 1) plus an O(1/N) finite-width
term; in the hybrids it is carried by (a), of order 0.04 per pair. If this is right, at B = 1 dense's A_g is a
rare-event mean with a relatively large 1/w term and the hybrid's A_h is not, so the paired ratio compares two
different mechanisms. I did not trace the dense functional; this needs `forward_dense`'s confirmation.

## 2. The head average: boundedness, moments, and what it needs from downstream

**Theorem 2 — proved.** Psi_h is positive semidefinite with 0 <= (Psi_h)_tt < 1 and |(Psi_h)_st| < 1. With
xi = Psi_h - Gamma(Sigma):

    max-entry norm:  |xi|_max <= 2,              m_j <= 2^j              (m_2, .., m_6 <= 4, 8, 16, 32, 64);
    Frobenius norm:  |xi|_F <= 64 sqrt(2),       m_2 <= 4096,   m_j <= 4096 (64 sqrt 2)^(j-2).

Hence for every f in C^6 on the compact convex set K = {PSD, diagonal <= 1}, conditionally on Sigma,

    | E f(G^) - f(Gamma) - D^2 f(Gamma) : C_2 / (2n) - (D^3 f : C_3 / 6 + D^4 f : Wick_4(C_2) / 24) / n^2 |
        <= n^-3 [ L_4 (m_4 + 3 m_2^2) / 24 + L_5 (m_5 + 10 m_3 m_2) / 120
                  + L_6 (m_6 + 15 m_4 m_2 + 10 m_3^2 + 15 m_2^3) / 720 ]                    (sol, P411)

with L_j the sup over K of |D^j f| in the dual of the norm used for m_j, and n^-3 = w^-3 / 64.

*Proof.* sum_c o^_t[c]^2 = 64 ms_t / (ms_t + eps) < 64 and gate in (0, 1) give the diagonal; Cauchy-Schwarz the
off-diagonal; |Psi|_F <= tr Psi < 64 for a PSD matrix, |Psi - Gamma|_F^2 <= |Psi|_F^2 + |Gamma|_F^2 since
<Psi, Gamma> >= 0, and E |xi|_F^2 = E |Psi|_F^2 - |Gamma|_F^2 <= 64^2. The expansion is sol's, whose only
hypotheses are conditionally i.i.d. summands with six moments and f in C^6 on the segments; K is convex. ∎

So the head average needs **no regularity of the mixer**: kinks, clamps and the eps are irrelevant to this step. All
its difficulty is in L_4..L_6 of the continuation, i.e. downstream.

Numbers (`e1_gdn.log`, `e1_kda.log`; Sigma = I, two sequences of 32, 16000 heads; centre from half the heads,
moments on the other half). **numerical**; the rigorous column is Theorem 2.

| norm | m_2 | m_3 | m_4 | m_5 | m_6 | sol's bracket: coefficients of (L_4, L_5, L_6) | times m^-3 = 1/64 |
|---|---|---|---|---|---|---|---|
| max-entry, proved | 4 | 8 | 16 | 32 | 64 | 2.667, 2.933, 3.644 | 0.0417, 0.0458, 0.0569 |
| max-entry, numerical GDN | 0.099 | 0.033 | 0.011 | 0.0040 | 0.0015 | 1.7e-3, 3.0e-4, 6.0e-5 | 2.7e-5, 4.8e-6, 9.4e-7 |
| Frobenius, proved | 4096 | 3.7e5 | 3.4e7 | 3.0e9 | 2.7e11 | 3.5e6, 1.5e8, 6.2e9 | 5.5e4, 2.4e6, 9.7e7 |
| Frobenius, numerical GDN | 14.55 | 56.2 | 219 | 863 | 3425 | 35.6, 75.3, 179 | 0.556, 1.18, 2.80 |
| Frobenius, numerical KDA | 14.60 | 56.6 | 222 | 877 | 3501 | 35.9, 76.2, 182 | 0.561, 1.19, 2.84 |

|xi|_F is concentrated near 3.8 (m_j ~ 3.8^j) while |Gamma|_F = 5.14 (GDN), 5.43 (KDA); entry sd 0.070 (diagonal),
0.059 (off-diagonal). The Frobenius pairing is the tight one for a delocalised fluctuation (64 |xi|_max ~ 20 against
|xi|_F ~ 3.8), but only its numerical moments are small: the proved Frobenius bound is 281 times the numerical m_2
and 8e7 times the numerical m_6. A proved bound close to 14.6 would need the variance of Psi's entries, a
16512-dimensional integral of a non-polynomial with no closed form I can give. **Open.**

**Lemma 2.1 (mixed orders) — proved.** The weights lambda = (1/3, -2, 8/3) at t_i = (2, 1, 1/2) / V annihilate every
quadratic in t. So for any c_1, c_2 and k in {1, 2, 3}: if |F(t_i) - X_inf - sum_{l < k} c_l t_i^l| <= C_k t_i^k at
the three nodes, then |E_X - X_inf| <= Lambda_k C_k / V^k with Lambda_1 = Lambda_2 = 4, Lambda_3 = 5
(sum_i |lambda_i| (V t_i)^k). A block of multiplicity m expanded to order k in 1/n therefore contributes at most

    Lambda_k B_k / (m V)^k,   B_1 = L_2 m_2 / 2,   B_2 = L_3 m_3 / 6 + L_4 (m_4 + 3 m_2^2) / 24,   B_3 = sol's bracket.

| multiplicity | k = 1 | k = 2 | k = 3 |
|---|---|---|---|
| m = 1 (dense attention's kv heads) | 6.25e-2 | 9.77e-4 | 1.91e-5 |
| m = 4 (delta mixer heads) | 1.56e-2 | 6.10e-5 | 2.98e-7 |
| m = 256 (stream) | 2.44e-4 | 1.49e-8 | 1.14e-12 |

(prefactors Lambda_k / (m V)^k at V = 64). Consequence: a stream average (m = 256) can be closed at k = 1 or 2,
which needs only 2 or 4 derivatives of its continuation, at a prefactor still 60 to 1e6 times smaller than a head
average's at k = 3. Six derivatives are needed only along head averages. (`S/out/abstract.md` A3 gives the sharp
kernels for an order below the node count; this lemma is the crude version, enough for budgeting.)

## 3. Regularity of the per-head map

### 3.1 Ledger

Derivative sups on the real line (`e3_constants.log`, sympy derivatives on a 1e-4 grid; **numerical** evaluation of
closed forms), j = 1..6:

| function | 1 | 2 | 3 | 4 | 5 | 6 |
|---|---|---|---|---|---|---|
| silu | 1.100 | 0.500 | 0.308 | 0.500 | 0.658 | 1.50 |
| sigmoid | 0.250 | 0.0962 | 0.125 | 0.128 | 0.250 | 0.408 |
| exp(-5 sigmoid) (uncapped decay) | 0.302 | 0.166 | 0.228 | 0.351 | 0.688 | 1.72 |

(to j = 12: 1036, 302, 3948.)

| op | singular set | law near it | consequence | label |
|---|---|---|---|---|
| silu, sigmoid, gates beta, gate | none | bounded derivatives (table) | benign | proved |
| short conv | none (bilinear in taps and rows) | unbounded Gaussian taps, all moments finite | benign; at position 0 u = w g is a product of two Gaussians (log-divergent density at 0) | proved |
| `F.normalize` of q, k (clamp at 1e-12) | \|silu(u)\| -> 0, 64 channels at once | vanishing order 64 (up to logs): E \|silu(u)\|^-p < inf for p < 64; typical \|silu(u)\|^2 ~ 64 x 0.06..0.36 | derivatives of N of order j integrable for j <= 63 and small: the 64-channel law regularises this norm | order 64: proved from channel independence; moments: heuristic |
| the clamp's kink \|y\| = 1e-12 | a sphere | P <= (5e-6)^64 < 1e-339 per row at Sigma = I (Lemma 3.2) | removed by localisation | proved (crude) |
| decay cap 1 - 2^-24 | logit = -18.245 | GDN: P(a~ <= -14.245) = 2.41e-46 per (head, token); KDA: probability 0 at leading order | removed by localisation | proved |
| delta rule | none (polynomial; contraction on the domain) | \|c_ts\| <= 1 | benign; degree 4t + 4 | proved |
| output RMSNorm, eps = 1e-6 | o_t = 0: codimension min(t + 1, 64) in the coefficients a_s = beta_s c_ts | P(ms_t <= x) ~ x^((t+1)/2); 7.5% of heads below eps at t = 0, 0.3% at t = 1, 1.6e-4 at t = 2 | the dominant op (3.3, 4) | see Prop. 3.3 |

**Lemma 3.2 (the clamp is never reached) — proved, crude.** At a window Gram with lambda_max <= 4 (always, four
unit-diagonal tokens) and at position 0 with Sigma_00 = 1: |silu(u)| <= 1e-12 forces |u| <= 3.72e-12 or u < -31
(for u in [-1, inf) |silu(u)| >= 0.269 |u|; on [-31, -1] |silu(u)| >= 31 / (1 + e^31) > 1e-12).
P(|w g| <= d) <= P(|w| <= sqrt d) + P(|g| <= sqrt d) <= 2.4 sqrt(d) = 4.6e-6, and
P(u < -31) <= P(chi^2_4 > 38.4) + Phi(-5) <= 4e-7. The 64 channels of a row are independent given Sigma, so
P(|silu(u_t)| <= 1e-12) <= (5e-6)^64 < 1e-339. For other positions and Grams the first term is
<= 2.4 sqrt(d) lambda_min(Sigma_window)^-1/4 (conditional variance of the newest row given the window). ∎

**Corollary (localisation).** Let Psi~ be Psi with the clamp replaced by plain normalisation and the cap removed.
P(Psi~ != Psi) <= p_bad := 64 x 2.41e-46 + 128 x 1e-339 per head. Coupling the n <= 512 heads of each of the three
delta blocks, any read X with a second moment changes by at most 2 |X|_L2 sqrt(3 x 512 p_bad) <= 1e-20 |X|_L2 at
each width, hence the extrapolated value by at most 5e-20 |X|_L2. **proved.** This is a derived replacement, for
this model's q / k rows, of PR #440's Stated `CLAMP_BRANCH_PARTICLES` (`S/wt440/tensor_engine/assumptions.py`): even
a Jacobian jump of size 1 / eps = 1e12 on the crossing rows is weighted by a probability below 1e-339. The input it
reads: a vanishing order of the clamp's input law (here 64 independent channels with a sqrt-type small-ball bound).

### 3.3 The output RMSNorm

**Proposition 3.3.**
(a) **proved.** At the first position of a sequence S_0 = beta_0 k_0 v_0^T, so o_0 = beta_0 c_0 v_0 with
c_0 = q_0 . k_0, and

    o^_0 = chi_eps(x) v_0 / rho_0,  x = beta_0 c_0 rho_0,  rho_0 = rms(v_0),  chi_eps(x) = x / sqrt(x^2 + eps),
    (Psi)_00 = chi_eps(x)^2 (1/64) sum_c gate_0[c]^2 v_0[c]^2 / rho_0^2.

The normalised read at position 0 is the direction of v_0 times a smoothed sign of q_0 . k_0.
chi_eps^(j)(x) = eps^(-j/2) h^(j)(x / sqrt eps), h(y) = y / sqrt(1 + y^2), with L1 norms of h^(j), j = 1..6:
2, 2, 3.44, 9.39, 35.8, 174 (`e3_constants.log`).
(b) **numerical** (`e4_gdn.log`): sd(x) = 0.0192, median |x| = 0.0086, density of x at 0: 37.9 (0.73 / sd),
P(x^2 <= eps) = 7.5%, sqrt(eps) / sd(x) = 0.052, E sign(x) = +0.16; c_0 has mean +0.034, sd 0.124, density 3.5 at 0.
E[eps / (ms_0 + eps)] = 10.4%: eps removes a tenth of position 0's output energy (1% at position 1). **The eps
matters at leading order at position 0.** The kernel's sensitivity there is d Gamma_00 / d ln eps ~ -1.7% (from
p_x(0) sqrt(eps) pi / 2).
(c) **t = 0 proved given a positive continuous density of c_0 at 0 (numerical: 3.5); general t heuristic**, the
engine's own Stated `DELTA_RULE_ROWS` (`assumptions.py:1780-1786`). o_t = V_t^T a with V_t the (t + 1) x 64 matrix of
values and a_s = beta_s c_ts linear in q_t, so ms_t >= sigma_min(V_t)^2 |a|^2 / 64 and {o_t = 0} needs the t + 1
linear functionals of q_t to vanish together: P(ms_t <= x) ~ C_t x^(min(t+1, 64)/2). Hence

    sup_{eps > 0} E[(ms_t + eps)^-p] < inf   iff   p < (t + 1) / 2;   with eps: <= eps^-p, and ~ eps^((t+1)/2 - p)
    for p > (t + 1) / 2.

Check (`e1_gdn.log`): P(ms_t <= 1e-6), 1e-5, 1e-4: t = 0: 0.074, 0.22, 0.55 (slope 1/2); t = 1: 2.8e-3, 3.0e-2, 0.21
(slope 1); t = 2: 1.9e-4, 3.3e-3, 6.2e-2 (slope 3/2); t = 3: 0, 2.2e-4, 1.4e-2.
(d) **The 64-channel law does not regularise this norm.** A chi^2_64-type statistic would have every negative
moment below order 32. Here the statistic is |V_t^T a|^2 with only t + 1 scalar coefficients carrying the q / k
randomness: order t + 1, and even at late positions a broad lower tail (next table).

Inflation of the normaliser's j-th derivative relative to a constant statistic,
Lambda_{t,j} := E[(E ms_t / (ms_t + eps))^(j/2)] (**numerical**, `e4_gdn.log`, 120000 samples per position; KDA in
`e4_kda.log`; chi^2_64 gives 1.01, 1.03, 1.10, 1.21 for j = 1, 2, 4, 6):

| t | E ms_t | j = 1 | 2 | 3 | 4 | 5 | 6 | j = 6 at eps = 1e-12 |
|---|---|---|---|---|---|---|---|---|
| 0 | 3.9e-4 | 4.3 | 41 | 5.6e2 | 8.8e3 | 1.5e5 | 2.6e6 | 1.0e21 |
| 1 | 1.3e-3 | 2.7 | 18 | 2.5e2 | 5.1e3 | 1.2e5 | 3.4e6 | 7.6e15 |
| 2 | 2.8e-3 | 2.1 | 9.2 | 90 | 1.7e3 | 4.6e4 | 1.5e6 | 1.1e8 |
| 3 | 5.1e-3 | 1.8 | 6.0 | 40 | 5.8e2 | 1.6e4 | 5.9e5 | 6.6e6 |
| 4 | 6.9e-3 | 1.7 | 4.4 | 22 | 2.2e2 | 4.0e3 | 1.0e5 | 1.6e5 |
| 8 | 1.1e-2 | 1.4 | 2.8 | 8.0 | 37 | 2.7e2 | 2.8e3 | 3.0e3 |
| 15 | 1.3e-2 | 1.4 | 2.4 | 6.0 | 23 | 1.4e2 | 1.3e3 | 1.4e3 |

(the eps = 1e-12 column is sample-limited for t <= 5, where the true value diverges as eps -> 0.) KDA is milder at
late positions (t = 8: 4.5e2 at j = 6) because its decay is constant.

Which directions carry this inflation (**proved** for the stated bounds; the moment claims on sigma_min **heuristic**):
- v, beta and GDN's scalar decay are *radial*: |d a / d beta_r| <= |a| (1 + t) / beta_r, d a_s / d alpha_r = a_s / alpha_r
  for s < r, and o is linear in V, so the derivatives of o^_t in these inputs are bounded by powers of
  1 / sigma_min(V_t), 1 / beta, 1 / alpha (alpha >= e^-5), not by 1 / rms(o_t). This is the engine's
  `DeltaRule.radial_inputs`.
- q and k (128 of a head's 258 rows, and two of its three tap sets) are *not*: d a / d q_t = M_t is not proportional
  to a. Only they carry Lambda_{t,j}.

## 4. Dependence of the head law on the input Gram

Composition of blocks needs Sigma -> E[P(Psi) | Sigma] for polynomials P of degree <= 6: Gamma in C^6, the covariance
in C^4, the third and fourth cumulants in C^2, when the Gram's own fluctuation is expanded to third order; C^2 or C^4
of Gamma when it is closed at k = 1 or 2 (Lemma 2.1).

**Theorem 4.1 (existence; the score route) — proved.** Let F be bounded and measurable on the head block (R = 16512
rows; the taps are independent of Sigma). Then Sigma -> E_Sigma F is real-analytic on {Sigma > 0}; no kink, clamp or
eps matters for existence. Quantitatively, for a symmetric direction H, A = Sigma^-1/2 H Sigma^-1/2 with eigenvalues
a_i, and LR_s the likelihood ratio of N(0, (Sigma + s H) (x) I_R) to N(0, Sigma (x) I_R),

    E[LR_s LR_s'] = prod_i (1 - s s' a_i^2)^(-R/2) =: g(s s') = sum_j g_j (s s')^j,
    | d^j/ds^j E_{Sigma + sH} F at 0 | <= sd(F) |d_s^j LR at 0|_L2 = sd(F) j! sqrt(g_j),
    g_1 = (R/2) |A|_F^2,   g_j ~ g_1^j / j!.

*Proof.* Whiten; for one row and one eigen-direction the ratio of N(0, 1 + sa) to N(0, 1) is
(1 + sa)^-1/2 exp(x^2 sa / (2 (1 + sa))) and E[rho_s rho_s'] = (1 - s s' a^2)^-1/2 by a Gaussian integral
((1 + sa)^-1 + (1 + s'a)^-1 - 1 = (1 - s s' a^2) / ((1 + sa)(1 + s'a))); rows and directions multiply. g is analytic
near 0, so LR_s is analytic in L2 and d_s^j d_s'^j g(s s') at 0 = (j!)^2 g_j. E[d^j LR] = 0 for j >= 1, so F may be
centred; Cauchy-Schwarz. ∎

Nondegeneracy constant: only through |A|_F <= |H|_F / lambda_min(Sigma). For repeated tokens Sigma is singular;
condition on the id pattern and work on the quotient (the expectation over ids is a finite mixture).

Values. One entry, H = e_s e_t^T + e_t e_s^T at Sigma = I: a = +-1, g_j = C(R + j - 1, j), j! sqrt(g_j) = 128.5,
2.3e4, 5.2e6, 1.3e9, 1.2e14 for j = 1, 2, 3, 4, 6 (`e3_constants.log`). The whole fluctuation of an N-particle Gram
has E |A|_F^2 ~ T (T - 1) / N = 4032 / (256 w), so g_1 ~ 1.3e5 / w = 4.1e3 at w = 32: the head block has enough rows
to tell Sigma^ from its limit, so no total-variation-type argument can work at these widths; a useful bound has to
use the smoothness of F in most directions. **The score route certifies existence and nothing numerical.**

**Lemma 4.2 (Stein forms; unit diagonal) — proved.** For X ~ N(0, C), C > 0, a != b, and F in L2:

    d E F / d C_ab = E[F ((C^-1 X)_a (C^-1 X)_b - (C^-1)_ab)]                      (no derivative of F)
                   = E[(C^-1 X)_a d_b F]      if F is weakly differentiable in x_b   (one derivative, on b only)
                   = E[d_a d_b F]             if twice.

A token Gram has unit diagonal exactly (eps-free stream norm), so every admissible direction H has zero diagonal,
and a j-th derivative of E_Sigma F along H is a sum over j pairs (s_i, t_i), s_i != t_i, and rows r_i of
E[prod_i d_{r_i, s_i} d_{r_i, t_i} F]: **at most j derivatives fall on one position, not 2j.**
*Proof.* The third form is the heat equation for the Gaussian density; the second follows by Stein's identity
E[d_a G] = E[(C^-1 X)_a G] with G = d_b F, the first by applying it again; extension by density. ∎

**Proposition 4.3 (the pathwise route and its inflation) — heuristic for the constant, numerical for its size.**
Using the third form everywhere, the q / k-row terms of a j-th Gram derivative that touch token t carry up to j
derivatives of the output norm at position t, hence the factor Lambda_{t,j} of 3.3 relative to an otherwise identical
mixer whose output statistic is constant: 41 (j = 2), 8.8e3 (j = 4), 2.6e6 (j = 6) at position 0, of the same order
at positions 1 to 3, and still 1.3e3 at j = 6 for the late positions. In natural units the position-0 factor is
0.73 |h^(j)|_L1 (sqrt(eps) / sd x)^(1-j): P411-astra's eps^-13/2 = 1.6e41 for one factor becomes 2.6e6 once the law
of x and the unit diagonal are used. It is the bound that diverges as eps -> 0, not the derivative: by Theorem 4.1
the derivative has a finite limit.

**Proposition 4.4 (an eps-free mixed route, and why it also fails) — proved bound, useless size.** Use the third form
on the 130 radial rows (v, gate, beta, decay), where F's derivatives are bounded by sigma_min(V_t)^-1-type factors,
and the first form on the 128 rough rows (q, k). The rough part of the j-th derivative along one entry is bounded by
sd(F) j! sqrt(C(128 + j - 1, j)) = sd(F) x (11.3, 182, 3.6e3, 8.2e4, 6.0e7) for j = 1, 2, 3, 4, 6, i.e. with
sd(F) ~ 0.06: 0.7, 11, 2.2e2, 5e3, 3.6e6. The same sizes as Lambda_{0,j}, now uniform in eps, but for a full
fluctuation direction the L2 bound has g_1 = 64 x 4032 / N = 31 at w = 32 and is again vacuous.

**What would be sharp (heuristic).** The roughness sits in t + 1 scalars per position (x at position 0). Conditioning
on everything but q~_{., t} and integrating chi_eps^(j) back against the conditional density of x gives a bound
uniform in eps, each integration costing one derivative of that density: a factor of order 1 / sd(x) in natural
units, so O(C_j) instead of Lambda_{0,j}. It needs a lower bound with negative moments on the Malliavin covariance
of c_0 = k_0 . N(silu(u)) in the 64 Gaussians u (nondegenerate away from |c_0| = 1) and on the conditional variance
s_0 = 1 / (Sigma^-1)_00 >= lambda_min(Sigma) of token 0 given the others. Not carried out. **Open; this is the
single missing estimate on the hybrid side.**

Check of smoothness uniform in eps (**numerical**, `e2_gram_dependence.log`): see section 8.

## 5. Numbers at the demo shape

Per-mean budget (P411): |E_X - X_inf| <= 4.33% of the centre if all of it goes to width.

**5.1 The head average of one delta block, per unit downstream L_j** (numerical Frobenius moments, m = 4, V = 64):

    k = 3:  2.98e-7 x (35.6 L_4 + 75.3 L_5 + 179 L_6) = 1.06e-5 L_4 + 2.24e-5 L_5 + 5.34e-5 L_6
            i.e. M_X contribution (1/64)(35.6 L_4 + 75.3 L_5 + 179 L_6) = 0.556 L_4 + 1.18 L_5 + 2.80 L_6;
    k = 2:  6.10e-5 x (9.37 L_3 + 35.6 L_4) = 5.7e-4 L_3 + 2.2e-3 L_4;
    k = 1:  1.56e-2 x 7.27 L_2 = 0.114 L_2.

With the proved max-entry moments: M_X contribution 0.0417 L_4 + 0.0458 L_5 + 0.0569 L_6 in the l1-type dual norm.
A single block passes the budget alone iff, in Frobenius units of the centre, L_6 <~ 800 (k = 3), or L_4 <~ 20
(k = 2), or L_2 <~ 0.38 (k = 1). At a "factorial scale" L_j = j! l^j x centre the k = 3 contribution is
(13.3 l^4 + 141 l^5 + 2014 l^6) x centre = 2171 x centre at l = 1: **one delta block's head average sits at the
2270 allowance exactly when the continuation's Frobenius radius of analyticity in the block's output Gram is 1**
(three blocks: l <= 0.84). That radius is `forward_dense`'s to bound. **heuristic** (the scale; the coefficients are
numerical).

**5.2 Against dense attention.** Dense attention's independent units are its kv heads with their four query heads:
w of them, m = 1 (kv_heads = heads / 4, base 1), so the same bracket carries 1 instead of 1/64. Its per-unit Gram
contribution is not bounded (v is Gaussian, not normalised) but has all moments; with comparable m_j the dense
block's head average is **64 times worse** than a delta block's at k = 3, 16 at k = 2, 4 at k = 1 (l <= 0.5 at the
factorial scale). Dense has four such blocks, each hybrid one (its last block) and three delta blocks. Its per-head
map is smooth with moderate constants (softmax of bounded scores, an RMS norm of 64 Gaussian channels: chi^2_64).
**proved** (multiplicities), **heuristic** (comparable moments; `forward_dense` owns them).

**5.3 Which op dominates, and by how much.** The output RMSNorm with eps = 1e-6 after the delta rule, through the
path "head average of delta block l -> stream Gram -> law of delta block l + 1". There L_j of block l's continuation
contains D^j_Sigma of block l + 1's kernel, and:

| route for D^j_Sigma of the next block's law | j = 2 | j = 4 | j = 6 | label |
|---|---|---|---|---|
| pathwise, P411-astra's single factor (m + eps)^-1/2, no law | — | — | 1.6e41 | proved (as a derivative of that factor) |
| pathwise with the law of x and the unit diagonal: Lambda_{0,j} | 41 | 8.8e3 | 2.6e6 | numerical |
| same, late positions (t = 15) | 2.4 | 23 | 1.3e3 | numerical |
| mixed Stein, one Gram entry, x sd(F) = 0.06 | 11 | 5e3 | 3.6e6 | proved bound, numerical sd |
| full score, one Gram entry, x sd(F) | 1.4e3 | 8e7 | 7e12 | proved bound, numerical sd |
| chi^2_64 normaliser (dense QK-norm) | 1.03 | 1.10 | 1.21 | closed form |

So, relative to the same network with a chi^2_64-type normaliser there, the hybrid's third-order bound is larger by
about **1e3 (every position) to 3e6 (the first four positions of each sequence)**; at second order 20 to 9e3; at
first order 2 to 40. If the regular part of the bound sits at the allowance (5.1 at l ~ 1), the hybrid side exceeds
2270 x centre by **3 to 6.5 orders of magnitude at third order**. **Order of magnitude, heuristic**: the regular part
is not computed here, the first positions weigh about 6% of the Gram entries and 1/32 of the held-out loss directly,
and Lambda bounds the pathwise integrand, not the derivative itself.
The stream's own fluctuation (m = 256) is harmless even so: 1.14e-12 x 2.6e6 = 3e-6 at k = 3, or k = 1 with
Lambda_{0,2} = 41 at a prefactor 2.4e-4.

**5.4 What would fix it.**
1. *A different treatment of the eps, not a different eps* (the model is given): the 1-D density argument of
   section 4, uniform in eps. Expected to replace Lambda_{0,j} by O(1) constants. Not done.
2. *Radial bookkeeping*: only q / k rows are rough (3.3); v, beta, decay need sigma_min(V_t)^-1, not 1 / rms(o_t).
   A bound that puts Lambda on all 258 rows overstates.
3. *More head particles per unit virtual width.* The particle count of the head dim is `round(base * virtual)` with
   base 4; the limit (heads -> inf at head dim 64) does not depend on it. A per-dim multiplier c on heads turns m = 4
   into 4c and the head-average path's M_X into c^-3 of it: c = 16 buys 3.6 orders, c = 64 buys 5.4, at a cost linear
   in c on the scans. It also relaxes the gate rank count 2BP < 4cw. The same for dense's kv heads (m = 1), which
   need it more. This changes X(w), not X_inf. **proved** (scaling), cost not measured.
4. *Raising V*: the k = 3 contribution falls as V^-3; 3 to 6.5 orders need V x 10 to x 150. Not affordable.
5. *Localisation* does not help: the heads below eps are a fixed 7.5% of the particles at position 0, not a rare
   history; their contribution to G^ is already bounded (Theorem 2). Localisation removes only the clamp and the cap.
6. *Lower order where it is cheap* (Lemma 2.1): close every m = 256 average at k = 1 or 2.

## 6. What the hybrid blocks do to the forward-only reduction

- **Reuse of a matrix: none.** Each of wq, wk, wv, b_proj, a_proj / (f_down, f_up), g_proj, wo is applied once per
  forward (the joint batch is one application). **proved.**
- **Fixed-size per-head parameters: the taps** (and KDA's f_up rows), shared by all positions and by the step and
  held-out sequences. They are part of the head particle (Theorem 1), so the reduction stands, but they correlate
  the two sequences inside a head (a quarter of Prop. 1.6's common mode). **proved.**
- **Fixed-size shared map: f_down.** Zero at leading order at init; nothing to average (Cor. 1.3). **proved (code
  reading).** The gap to the executed proxy is Prop. 1.4.
- **Non-smooth ops whose expectation might not be C^3 in the Gram: none.** Every expectation of a bounded function
  of the head block is analytic in Sigma > 0 (Theorem 4.1); clamp and cap are below 1e-45. What fails is a
  *usable constant*, not differentiability.
- **Position-0 degeneracy.** The first position of each sequence has a sign-like read whose eps zone holds 7.5% of
  heads. For eps > 0 the map is smooth, F_X's expansion exists, and the head average is unaffected (bounded). The
  strongest true replacement of "eps bounds its derivatives" (`FIXED_EPS_PARTICLES`) for the forward law is:
  *the forward value needs no derivative bound at all for the head average; for composition the eps-uniform density
  bound of section 4 is the missing estimate; the eps-dependent bound is eps^((1-j)/2) p_x(0) |h^(j)|_L1, i.e.
  Lambda_{0,j}.*
- **A structural asymmetry between the paired models** (Prop. 1.6): the delta mixers create a common mode across
  tokens and sequences, dense blocks do not. This does not break the reduction but it changes what E[a] is made of
  on each side of the paired ratio at B = 1. **heuristic consequence, flagged.**

**The engine's GDN refusals are about the step, not the forward law. — proved (code reading).**
- `LimitModel.record_reach` / `smooth_reach` (`tp/program.py:923-931`, `primitives/norm.py:827-850`): the distance
  ratio of the *step's change* of a normaliser's input to its singularity in c. For `out.weight` and the final
  `norm.weight` no mixer input moves: reach 0, no refusal.
- `degenerate_at_init` (`program.py:915-921`, `norm.py:768-810`): recorded at init, refused only "and the step moves
  it" (`program.py:930-931`). Particle rows at order 0 are not marked at all (`norm.py:797-798`): the engine already
  treats the eps as part of the limit there.
- `_tail_guard` (`norm.py:852-893`): refuses the *gradient pulled back through* the norm ("its forward value
  stands"); `FIXED_EPS_PARTICLES` (`assumptions.py:1769-1777`) is about the pulled-back gradient's moments. Neither
  role's gradient passes through a mixer (`out.weight`: residual times features; `norm.weight`: back through `out`
  only).
- The q / k clamp (`norm._clamped_l2`, PR #440's `CLAMP_BRANCH_PARTICLES`): a statement about rows crossing the
  threshold under untracked particle error. For this model it is dischargeable by Lemma 3.2 for the forward and for
  the step alike.
So for the two forward-only roles the open refusals are irrelevant if the step is exact; what remains is exactly the
width bias of the forward hidden law, sections 2 to 5.

## 7. A Stated replacement for the hybrid blocks (inputs it would read)

For a delta-mixer block in a forward-only certificate:
1. head multiplicity m_h and the bound of Theorem 2 (proved; reads only "PSD, diagonal < 1", i.e. an eps-kept RMS
   norm followed by a (0, 1) gate and a fresh output matrix);
2. the localisation mass p_bad (Lemma 3.2; reads the clamp eps, the cap, the channel count 64, the decay logit law);
3. the downstream L_4..L_6 in the output Gram (from `forward_dense`), *including* the next delta block's
   Sigma-derivatives, for which the only available numbers are Lambda_{t,j} (numerical) or the bounds of 4.1 / 4.4;
4. refusal conditions: head dim growing (the block is then not a fixed finite block), an output norm without eps and
   with vanishing order <= 2j at the order j used (the Lambda's diverge), a step that moves a mixer input (the
   existing refusals), a singular token Gram not reduced to its id pattern.
Items 1 and 2 are certificates today; item 3 is not.

## 8. Checks

- `e1_*.log`: moments, the small-ball slopes, Gamma's diagonal against Prop. 1.5.
- `e3_constants.log`: derivative sups, the cap's kink and mass, |h^(j)|_L1, the score constants.
- `e4_*.log`: Lambda_{t,j}, the law of x, the cross-sequence kernel and its control.
- `e2_gram_dependence.log`: Gamma(Sigma(rho)) on a 4-position sequence, Sigma(rho) = I + rho (e_0 e_1^T + e_1 e_0^T),
  rho in {0, +-0.1, +-0.2, +-0.4}, common random numbers, 48000 heads, eps in {1e-2, 1e-6, 1e-30}.
  Results (**numerical**): Gamma_00 does not move with rho, to every printed digit, at each eps (0.00926, 0.26283,
  0.29356): position 0 reads only position-0 Gaussians, whose law N(0, 1) does not depend on the off-diagonal
  (**proved**; it also shows the eps dependence of the level: 0.2936 -> 0.2628 -> 0.0093). Gamma_01(rho) at
  eps = 1e-6 / 1e-30: value at 0 0.0150 / 0.0155, first difference 0.0530 / 0.0538, second 0.035 / 0.026, third
  0.12 / 0.18 (the last two at the noise level). Gamma_12: 0.0312 / 0.0315, -0.025 / -0.029, -0.09 / -0.12.
  So the kernel's Gram derivatives through position 0 are of order 0.05 to 0.2 and do not move as eps goes from
  1e-6 to 1e-30, while the pathwise bound's factor goes from 41 to 2.9e4 (j = 2) and from 5.6e2 to 2.9e8 (j = 3).
  The bounds of section 4 overstate the true derivatives by 2 to 3 orders already at j = 2: the missing estimate is
  a matter of proof technique, not of the mixer being rough in the Gram.

## 9. Failed or open

- No certified M_X for either hybrid: the composition constant through the output RMSNorm is missing (section 4).
- No proved Frobenius moment near the numerical one (Theorem 2 is 281 times loose at m_2).
- Prop. 3.3(c) for t >= 1 and the negative moments of sigma_min(V_t) are the engine's Stated premise, checked
  numerically, not proved.
- Prop. 1.6(d) (what carries E[a] on each side at B = 1) is a heuristic that I could not confirm without the dense
  functional.
- Prop. 1.4(iii): the size of KDA's limit-to-execution gap on kappa is not computed.
- All numerics are at Sigma = I (block 0, distinct tokens) or block-diagonal; deeper blocks see a Gram with the
  common mode of Prop. 1.6 and causal correlations, not sampled here.

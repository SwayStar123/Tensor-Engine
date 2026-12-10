# Prover B: joint limit n -> infinity, Q = Q(n) -> infinity

Labels: PROVED / SKETCH (gap named) / CONJECTURE / REFUTED / QUOTED (source:anchor). "Classical" = textbook fact used
without re-proof (named). Nothing was run; every number is hand-computed. I read the earlier-round RESULT.md §3.11 only
through the PLAN's summary of it and `assumptions.py:712-740`, the p60c referee report, and the repo's TP4/TP4b notes.

## 1. Setting

Width n; a trainable matrix W: R^{n_in} -> R^{n_out}, rho = n_out/n_in (note: P60c's correction, p60c.md §1:
"The trivial, unconditional case is `fan_out/fan_in = rho <= rho_bar < 1`, with band `[(1 - sqrt rho)^2, (1 + sqrt rho)^2]`").
Release ratios: SwiGLU up/gate rho = 8/3 (or 4), down rho = 3/8, q/k/v/o rho = 1, readout rho = V/n in [24.6, 196].

Tokens x_q, q <= Q, iid from nu (or drawn from a fixed set); nu_Q = empirical measure. Mean-reduced loss
L = (1/Q) sum_q l_q. For a layer with input h_q = h(x_q) and backward signal g_q (entry scale s_g):

  grad_W = (1/Q) G H^T,   SGD: dW = -eta (1/Q) G H^T,   (dW h(x))_i = -eta n_in * int g_i(x') K(x', x) dnu_Q(x'),

K(x,x') = <h(x),h(x')>/n_in. Everything in the engine's derivation is a statement about such objects.

**The two decisions that the fixed-Q TP limit hides.** TP's theorems fix Q: QUOTED docs/papers/tp4.md:19 ("Depth L,
training time t, batch size are Θ(1) in n"); TP4b tp4b.md:26 ("Depth L, training time t, and batch size are fixed
constants; batch/minibatch enters only through the error signals ε_t"); TP4b Ex. 2.4.6 (tp4b.md:269): "For batch size >1
K_Q is not linear in sgn(χ); SignSGD with large batch is *not* equivalent to batch size 1 with tiny LR." So Adam/sign at
Q > 1 is a genuinely different program even at fixed Q, and no source covers Q(n) -> infinity.

Notation for a read: a_{n,Q} = the finite-width value of a coefficient/size; a_{inf,Q} = its fixed-Q TP limit (n -> inf
first); a_{inf,inf} = its Q -> infinity limit (the population program).

## 2. Theorems (hypotheses first)

### Hypotheses

- [H1] Field structure. Tokens live in a measurable space S; every width-n tensor has coordinates that are iid copies of a
  random *field on S* (conditionally on finitely many deterministic ν-indexed fields), as in TP Setup 7.2 with a
  continuous data index. Engine: structurally (the traced program is in the TP class); the field index is declared data.
- [H2] Pseudo-Lipschitz primitives, constants uniform in x in S (sub-Gaussian fields). Engine: from primitive rules;
  fails for discontinuous selections (top-k) which are already stated elsewhere.
- [H3] Averaged batch dependence. The batch axis meets only per-token maps and sum/mean reductions; no spectral,
  inverse, sort, rank or argmax primitive over the batch axis; the loss is the nu_Q-mean of per-token losses. Engine:
  structurally decidable on the graph (a batch-axis taint analysis). Attention mixes tokens within a sequence (T of them),
  which is a bounded-per-token-influence dependence only if T is fixed in n; at the release T = 1024 ~ n (not covered, §7).
- [H4] Population signal. Per layer, the population alignment Lambda_pop = E_nu[g_i(x') K(x',x)] (SGD), resp.
  mu_ij = E_nu[g_i h_j] with mu_ij/tau_ij != 0 a.s. (Adam), is non-null with n-free law, tau_ij^2 = Var_nu(g_i h_j).
  Engine: not at all (it is the alignment premise; a data/loss fact).
- [H5] k fixed (SKETCH extension to k <= c log Q in §3.7).
- [H6] log Q <= c n (Q <= e^{cn}); not needed under [H1'] = S compact in a fixed dimension with Lipschitz fields.
- [H7] Row-weak-coupling (backward reads at t >= 1): dependence of coordinate g_i on rows r_{i'} (i' != i) of W0 is through
  nu_Q-averages of bounded-Lipschitz functionals of the fields, with influence of row i' at most C n^{-1/2} per
  coordinate, uniformly in Q. Engine: implied by [H3] + [H2] in the intended class, not machine-checked (gap G1).

### Theorem 0 (the framework: uniform convergence in Q) PROVED

If sup_Q |a_{n,Q} - a_{inf,Q}| -> 0 as n -> inf (uniform in Q) and a_{inf,Q} -> a_{inf,inf} as Q -> inf, then
a_{n,Q(n)} -> a_{inf,inf} along every path Q(n) -> inf, and equals the fixed-Q limit for Q(n) = Q. Conversely, if the two
iterated limits differ, or the second limit fails to exist, uniformity fails and a path with a different limit exists
(Moore-Osgood). Proof: |a_{n,Q(n)} - a_{inf,inf}| <= sup_Q|a_{n,Q} - a_{inf,Q}| + |a_{inf,Q(n)} - a_{inf,inf}|. For the
converse, choose Q(n) with |a_{n,Q(n)} - a_{inf,Q(n)}| >= delta for infinitely many n. ∎
Consequence: the question is *which reads are uniform in Q*. Reads are sorted by a single criterion: whether they are
(A) integrals of per-token fields against nu_Q, or LLN averages over the coordinate index with per-summand Lipschitz
functionals (uniform: error depends on n and log Q only), or (B) functionals of the rank / inverse / spectrum of the
Q x Q token Gram, or of adaptively fed-back batch data with per-token influence O(1) (not uniform; the natural scale is Q/n).

### Theorem 1 (Q1, SGD: the update's effect; Q-uniform) PROVED at initialisation; trained steps SKETCH

Assume [H1],[H2],[H6] and h_q, h(x) = a layer's input fields at init (coordinates iid given the layer below; at later
steps: induction hypothesis [IH], gap G2). Then with probability >= 1 - 4Q e^{-c n min(t, t^2)} (all q <= Q, fixed x):

  |<h_q,h(x)>/n_in - K(q,x)| <= t,  and  (dW h(x))_i = -eta n_in [ Lambda^Q_i(x) + R_i ],
  Lambda^Q_i(x) = int g_i(x') K(x',x) dnu_Q(x'),   |R_i| <= t (1/Q) sum_q |g_{q,i}|.

(a) *In-batch and fresh are the same read at leading order*: x = x_p in the batch changes Lambda^Q by the self term
  (1/Q) g_{p,i} K(p,p), relative size 1/Q. (b) Lambda^Q_i(x) = Lambda^pop_i(x) + O_P(Q^{-1/2} sd_nu(g_i K)). So the
  coherent (LLN, Θ(n_in)) effect keeps its exponent along every path iff Lambda^pop != 0 [H4]; the constant moves from
  the Q-sample value to the population value with a Q^{-1/2} sampling error and an n-uniform one.

Proof. K^n(q,x) - K = mean of n iid centred variables phi(z_j(q)) phi(z_j(x)) - E, each sub-exponential with norm
<= C L^2 (phi L-Lipschitz, z Gaussian) [H1,H2]. Bernstein (classical: Vershynin HDP Thm 2.8.1) gives
P(|.| > t) <= 2 exp(-c n min(t^2/C^2, t/C)). A union bound over q <= Q gives the stated probability; [H6] makes it
nontrivial. Substituting into (dW h(x))_i = -(eta/Q) sum_q g_{q,i} <h_q,h(x)> gives the formula with R_i = (1/Q) sum_q
g_{q,i} n_in (K^n - K). Under [H1'] (S compact in R^d, h Lipschitz in x): net of mesh t has (C/t)^d points, no Q at all. ∎

### Theorem 2 (Q2 at the first backward pass: Q-uniform, tall or wide) PROVED

Assume W0 has iid N(0, s^2) entries and is used once in the forward pass; g_q = F(z_q, theta_q) with z_q = W0 h_q and
theta_q independent of W0 given z_q (true at init for per-token losses: everything downstream sees W0 only through z_q).
Let u_q = h_q/|h_q|, R_q = |W0^T g_q|^2 / (s^2 n_in |g_q|^2). Then for every q <= Q simultaneously, with probability
>= 1 - 2Q e^{-c n eps^2}:

  1 - eps <= R_q <= 1 + eps + (1 + eps) rho,   (no assumption on Q vs n; rho = n_out/n_in arbitrary).

This is the fixed-Q sharp interval at Q = 1 (QUOTED p60c.md bottom line item 2: upper end 1 + rho + 2 sqrt(rho)
cos(pi/(Q+1)) at Q = 1 is 1 + rho; lower end s_min^2(I_1 + sqrt(rho) S_1) = 1), now valid for all tokens of an arbitrarily
large batch at once.
Proof. Rows r_i of W0 are iid N(0, s^2 I). Split r_i = (r_i.u) u + P r_i with P = I - u u^T; the two parts are independent,
z_{q,i} = |h_q| r_i.u, so g depends on W0 only through the u-components. Hence W0^T g = u (sum_i g_i r_i.u) + sum_i g_i P r_i,
and conditionally on g the second term is N(0, s^2 |g|^2 P): its squared norm is s^2|g|^2 chi^2_{n_in-1}. The first term has
squared norm (g.z)^2/|h|^2 in [0, |g|^2 |z|^2/|h|^2] and |z|^2/|h|^2 = s^2 chi^2_{n_out}. Chi-square concentration
(Laurent-Massart, classical) gives the bounds; divide by s^2 n_in |g|^2. ∎
Remark: this is also what makes natural training at Q ~ 2.6e5 >> d stay in [0.58, 3.6] (QUOTED p60c.md "Natural
training") at step 0. The adversary of P60c (Q-dependent collapse) is outside [H3].

### Theorem 3 (Q2 for all steps: global envelope, any Q, any g, any optimiser) PROVED (classical bound)

For Gaussian W0 with iid N(0, s^2) entries, with probability >= 1 - 2e^{-n t^2/2}, for ALL g simultaneously:
  rho <= 1:  s^2 n_in (1 - sqrt rho - t)^2 |g|^2 <= |W0^T g|^2 <= s^2 n_in (1 + sqrt rho + t)^2 |g|^2.
  rho > 1 : only the upper bound (a lower bound fails: ker W0^T has dimension n_out - n_in).
This is the Davidson-Szarek / Gordon singular-value bound (classical; also the QUOTED p60c.md §1 band). Consequently
*no Q(n) path and no loss can raise the exponent of any backward product above its CLT value, and for rho <= rho_bar < 1
none can lower it either*; the constant lies in [(1-sqrt rho)^2, (1+sqrt rho)^2] for every g, trained or not.
Equal for g adaptive in any way (the bound is deterministic given the operator-norm event). ∎ (the transposed use W0 g'
at rho > 1 follows by exchanging roles.)

### Theorem 4 (Q2 trained: mean-square read is Q-free; concentration is the gap) PROVED for row-separable; SKETCH otherwise

Suppose coordinate i of the backward signal is Phi_i = Phi(Psi r_i, scalars), Psi: R^{n_in} -> L^2(nu_Q), (Psi r)(x) = r.h(x)
(the whole data-indexed field of row i; Phi may depend on all of it, e.g. through averages over the batch). Rows are iid, so
exactly (no Q or rank condition):

  E |sum_i Phi_i r_i|^2 = n_out E[Phi^2 |r|^2] + n_out (n_out - 1) |E[Phi r]|^2,
  |E[Phi^2 |r|^2] - s^2 n_in E Phi^2| <= |Phi|_{L^4}^2 s^2 sqrt(2 n_in),
  E[Phi r] = s^2 Psi^* E[grad Phi]   (Gaussian integration by parts, Phi Lipschitz).

The first line is the TP prediction: CLT term (diagonal) plus the coherent Z-dot term |s^2 sum_q c_q h_q|^2, c_q = E d Phi/d z_q.
For token-averaged Phi, c_q = O(1/Q), so Z-dot^2 = s^4 n_in sum_{q,p} c_q c_p K(q,p) is a smooth nu_Q x nu_Q functional
(type A, Q-uniform). Variance/concentration needs [H7] (SKETCH; gap G1): with [H7], Efron-Stein over rows gives
Var(|W0^T g|^2) <= C n_out^2 s^4 n_in^2 / n_out uniformly in Q because each row's influence on a token-averaged functional
is bounded by its own Lipschitz size, not multiplied by the number of tokens. The P60c adversary violates [H7]: its per-token
influence is O(1) (a spectral function of the batch, e.g. L = (1/2) s_min(Y)^2, QUOTED p60c.md §2 verdict (4)).
Note: the proof deliberately avoids Lemma E1 and Lemma T (those need J <= n); the exact conditioning is replaced by
expectation algebra over iid rows. ∎ (first two lines)

### Theorem 5 (Q4, Adam, ε -> 0: signal fraction is monotone in Q) PROVED for step 1; SKETCH for the EMA clocks

Step 1, ε = 0: dW = -eta sign(G), G_ij = (1/Q) sum_q X_q, X_q = g_{q,i} h_{q,j}, mean mu_ij, variance tau_ij^2, iid over fresh
batches, sub-exponential with parameter b_ij. Then (Bernstein, classical)
  P(sign G_ij != sign mu_ij) <= 2 exp(-c Q min(mu_ij^2/tau_ij^2, |mu_ij|/b_ij)) =: p_ij(Q).
Fresh-input effect: (dW h(x))_i = -eta sum_j sign(mu_ij) h_j(x) + E_i, |E_i| <= 2 eta sum_j 1[flip_j]|h_j(x)|, and
(1/n) sum_j E|1[flip_j] h_j| <= E_{ij}[p_ij(Q)]^{1/2} |h|_{L^2} -> 0 as Q -> inf by dominated convergence iff
P(mu_ij = 0) = 0 (null entries have p = 1/2 forever). If the density of |mu|/tau at 0 is <= D, E p(Q) <= C D Q^{-1/2}.
The fields (g_i), (h_j) have n-free laws [H1], so E p(Q) is n-free: the sign-agreement fraction depends on Q, not on n.
In-batch advantage (token p): shifts P(sign) by ~ X_p/(tau sqrt Q) * phi(SNR): size Q^{-1/2}, against 1/Q for SGD.
Consequences: (i) coherent fresh-input effect Θ(n) is *increasing* in Q (smoothed sign -> population sign); (ii) entries with
mu_ij = 0 stay CLT-class (n^{1/2}) at all Q: a structural zero (never-seen token row; symmetry) is the only way a sign
changes class; (iii) the exact large-Q limit is sign(E_nu[g h^T]), whose action on h(x) is an LLN over j for each fixed
i, with n summands and bounded-by-Q-free Hoeffding rate, so it needs no Q-vs-n condition. ε > 0: u = m/(sqrt v + ε);
signal-dominated entries have sqrt v -> |mu| (not the token RMS) as Q grows, so ε must be compared with |mu|; this changes
the ε coefficient by the n-free ratio |mu|/tau (a constant), the exponent not. Gap G3: EMA (β1, β2) weights across
steps with batches iid: sums of Q-averaged terms, same bounds with Q -> Q/(1-β) effective; not written out. ∎

### Theorem 6 (Q3: rank and spectrum) PROVED (a),(b); SKETCH (c)

(a) Frobenius / entrywise reads are type A: |dW|_F^2 = eta^2 n_in n_out iint K_g K_h dnu_Q dnu_Q (SGD, with K_g the
    g-gram); for Adam sign updates |dW|_F^2 = eta^2 n_in n_out exactly, whatever Q and the rank. No rank enters.
(b) For every x: |dW|_op >= |dW x|/|x|, |dW|_op <= |dW|_F. The exponent of |dW|_op can sit anywhere between those; it
    is fixed by the stable rank of the *population* cross-covariance mu (n-law property), not by min(Q, n).
(c) Noise bulk. dW_noise = (1/Q) sum_q eps_q g_q h_q^T has |.|_op ~ s_g n / Q for Q <= n and ~ 2 s_g sqrt(n/Q) for Q >= n
    (hand check: Q = 1 gives n s_g, rank-1; Q = n gives s_g from both; matches). A rank-1 population signal has
    |.|_op = n s_g m. Ratio noise/signal = 1/(mQ) (Q <= n), 1/(m sqrt(nQ)) (Q >= n): small for all large Q whenever m
    (the n-free alignment) is Θ(1). Spectral reads (polar factor of Muon, nuclear norms, sign-SVD) change direction only
    below the BBP-type threshold m sqrt(Q) ≲ 1, which is the null-signal case of [H4]. SKETCH: the bulk bound for
    non-Gaussian noise needs the matrix-Bernstein / Bai-Yin edge with heavy-tailed g (gap G4).
    Muon at Q >= n: polar(G) is orthogonal, so |dW x| = eta |x|: coordinates Θ(1) with or without alignment; exponent
    unchanged, constant (cos theta -> 1) changed.

## 3. Proofs not inlined above

### 3.1 Why the pointwise Gaussian/TP step cannot be repeated for a transcript of Q >= n

At init the TP master theorem conditions W0 on the transcript {W0 h_q}. For Q <= n_in the answers have free Gram, the
remainder is a fresh Gaussian on the orthogonal complement. For Q >= n_in, span{h_q} = R^{n_in} (hidden features of a
d-dim data manifold, with rich nonlinearity, span R^n once ~n tokens are used) so W0 is *determined* by the transcript:
every read of W0 that is not a smooth functional of the transcript can be steered. Thm 2 and Thm 4 avoid conditioning on
the whole transcript: Thm 2 conditions on ONE answer per token; Thm 4 uses independence of rows.

### 3.2 Why separable mean-reduced loss tames the feedback (the influence count)

Let F(zeta_1..zeta_Q) be a token-average functional (1/Q) sum_p psi(zeta_p) K_{p,.}: |dF/dzeta_p| ~ 1/Q. A row i' of W0
changes all zeta_{p,i'} at once, each by at most |h_p| s ~ n^{-1/2}: total change of F <= sup_p|dzeta| = O(n^{-1/2}),
*independent of Q*. A spectral/inverse functional of the batch has |dF/dzeta_p| = O(1) and total change O(Q n^{-1/2}):
this is where Q enters and why the natural scale is Q/n (P60c's d* >= 4Q - 2).

### 3.3 Why Theorem 1's exponent needs H4 and cannot be removed (see CE1).

### 3.4 Data-indexed (population) limit program: assessment of the frameworks asked about

- *Population TP with index = measure.* Right object for type-A reads: in the Q = inf program each coordinate is an iid copy
  of a Gaussian *process* on S; sums over tokens are integrals. Not available as a Bolthausen conditioning program (the
  conditioning set is all of S, which spans R^n). My route needs only the row-iid structure (Thm 4) plus ν_Q-average influence
  bounds, so the program is a *mean-field over rows i, with data as an infinite-dimensional but non-adaptive index*.
- *Literature used, not relied on.* Mei-Misiakiewicz-Montanari (arXiv 1902.06015): from the abstract, "kernel ridge
  regression can be recovered as a special limit of the mean field analysis", with dimension-free bounds for two-layer nets
  (the hidden matrix has fan-in d fixed: rank saturation never occurs there, so it does not address n x n hidden layers).
  Nguyen-Pham (arXiv 2001.11443): "We develop a mathematically rigorous framework for multilayer neural networks in the
  mean field regime"; population/online data; I did not read the theorems and cite them only as the existing framework in which
  a data measure replaces the batch index. Neither bounds a hidden-matrix transpose read at Q >= n.
- *Random-matrix / proportional (Q/n = gamma).* Classical Marchenko-Pastur edges (1 ± sqrt gamma)^2 for the Gram. They
  alter constants of type-B reads only. Hand check in §5 CE2.
- *Effective rank.* Replace Q by d_eff(lambda) = tr[K_Q (K_Q + lambda)^{-1}] in type-B reads (CONJECTURE: with lambda of order
  n^{-1/2} the interval of P60c at Q -> d_eff). If the token kernel has effective rank r(n) << min(Q,n) the type-B threshold is
  r(n) vs n, not Q vs n.
- *Duration.* Worth separating: per-step Q matters only through type-A averages (Q -> inf harmless) and the SNR m sqrt(Q);
  duration enters through k (influence growth e^{Ck}), through revisiting a fixed token set (memorisation, relevant when
  the token set size N ~ n_in, then K_N^{-1} reads) and through the parameter-count n^2 vs Q k only in the fixed-set case.
  With fresh iid tokens and k fixed, total tokens Qk vs n^2 is irrelevant at the level of exponents.

### 3.5 Muon / sign reads of the update at Q >= n: see Thm 6(c).

### 3.6 In-batch vs fresh: (a) in Thm 1 and its Adam analogue in Thm 5. In-batch memorisation is an O(1/Q) (SGD) or O(Q^{-1/2})
(Adam) effect, so at Q ~ 2.6e5 the coherent update acts on in-batch and fresh tokens identically to ~0.2% (SGD) / ~0.2%·phi(SNR) (Adam).

### 3.7 k growing (SKETCH, gap G5)

Per-token influence of step-s data on W_t is (eta/Q) times a product of Lipschitz factors, <= (eta/Q) e^{C (t-s)}. [H7]
holds as long as e^{Ck}/Q <= n^{-1/2}·(allowed relative error); so k <= (log Q)/C works in the unconditionally-Lipschitz
case, and contractive dynamics (stable lr) give all k. TP's own errors grow with t as well (tp4.md:19). So duration, not Q per
step, is the axis along which the fixed-k theorem degrades; Q helps (averaging) until the dependence becomes adaptive.

## 4. Verdict table

"Unchanged": exponent in n identical to the fixed-Q TP limit along every Q(n) -> inf under the hypotheses of §2.

| Quantity | SGD | Adam (ε -> 0 / ε>0) |
|---|---|---|
| Q1 update entry size | unchanged (Thm 1; entry = eta s_g Lambda; constant: sample -> pop, Q^{-1/2} change) | unchanged: |sign| = 1 entries; constant none (ε=0); ε>0: constant changes with |mu|/tau, exponent unchanged (Thm 5) |
| Q1 effect on in-batch x | unchanged; self-term relative 1/Q (Thm 1a) | unchanged; self-advantage Q^{-1/2} (Thm 5) |
| Q1 effect on fresh x (LLN vs CLT) | LLN class iff Lambda^pop != 0 [H4]; else exponent CHANGES (CE1) | LLN class iff P(mu=0)=0; coherent fraction increases with Q; zero-signal entries stay CLT |
| Q2 W0^T g, rho <= rho_bar < 1 | unchanged, constant in [(1-√ρ)^2,(1+√ρ)^2] for every g and Q (Thm 3) | same (optimiser-free) |
| Q2 W0^T g, rho >= 1, step 0, per-token | unchanged, constant in [1, 1+ρ] (Thm 2) | same |
| Q2 W0^T g, rho >= 1, trained | unchanged under [H3]+[H7] (Thm 4 first two lines proved; concentration SKETCH); CHANGES for constructed non-averaged losses (QUOTED P60c) | same; open for Adam beyond [H7] |
| Q3 rank min(Q,n) | no exponent change: Frobenius/linear reads type A (Thm 6a); op-norm set by population stable rank (6b) | sign update: Frobenius exact eta n; op-norm = n·(signal fraction) vs 2√n for noise rows; unchanged exponent when fraction Θ(1) |
| Q3 inverse / K_Q^{-1} / polar reads | constant changes with gamma = Q/n; hard edge at gamma = 1 (CE2); exponent CHANGES at the edge | same |
| Q4 Adam SNR | n/a | sign agreement depends on Q via mu sqrt(Q)/tau, not on n; class changes only for structural zeros; OPEN for the EMA clocks (G3) and when the n-law of mu/tau drifts |

## 5. Obstructions and counterexamples (hand-checked)

**CE1 (noise-dominated update; exponent changes; REFUTED claim "exponents are Q-independent").** Trainable vector w in R^n,
w0 = 0, f(x) = w.h(x)/n, linear loss l_q = -y_q f(x_q), y_q = ±1 fair, independent of x; take K ≡ 1 (h ≡ 1-vector).
Then g_q = -y_q h_q/n and dw = (eta/(nQ)) sum_q y_q h_q, so df(x) = eta (1/Q) sum_q y_q K(q,x) = eta (1/Q) sum_q y_q.
Mean 0, variance eta^2/Q: rms eta Q^{-1/2}. At Q = 1: rms eta (fixed-Q TP: Θ(1)); at Q = 100: 0.1 eta; Q = n^a: n^{-a/2}.
Population gradient Lambda^pop = 0. With P(y = +1) = (1+m)/2 the signal is eta m and the noise eta sqrt((1-m^2)/Q): the
crossover is Q ~ m^{-2}; if m = n^{-b}, the exponent flips along Q = n^{2b}. This is exactly [H4].
Not a pathology of choice: at a stationary point of the population loss every update is of this type.

**CE2 (inverse read at proportional Q/n).** Z: n x Q iid N(0,1), K_Q = Z^T Z / n (Q x Q token gram of iid features).
Marchenko-Pastur (classical): nonzero spectrum edges (1 ± sqrt(Q/n))^2. Q/n = 1/4: [0.25, 2.25], lambda_min^{-1} = 4. Q = n: lambda_min ~ n^{-2} (hard
edge), lambda_min^{-1} ~ n^2. Q = 4n: rank n < Q: 3n zero eigenvalues, K_Q^{-1} undefined. So any read containing K_Q^{-1}
(Lemma T's answer-determined part x^T G_n^{-1}(·) from the earlier round; polar factors; least squares in-batch fits) has a
constant (1-√γ)^{-2} that blows at γ = 1 and an exponent that changes there. Release: γ = Q/n in [128, 1024]: past the edge; the
engine derives no such read from a mean-reduced separable loss under [H3], so it does not enter, but it cannot be certified
either by TP's fixed-Q argument. (Frobenius-type reads in the same model are smooth: tr K_Q/Q = tr(HH^T)/(nQ) = n·mean.)

**CE3 (P60c adversary; QUOTED).** p60c.md bottom line item 1: "no dimension-free lower bound on the backward gain holds once
the transcript can recover W0"; at k = d gain s_min(A)^2 = O(d^-2) (exact to 1e-12), k = 2d: kernel vector, gain ~1e-30.
The most natural variant: p60c Y (7), "GD on 1/2 ||A a||^2 over a trainable vector: one query per orientation per step",
rho = 4: 2.2e-4, 8.8e-7, 2.5e-13 at t = 10, 20, 50. Violates [H3]/[H7]? This loss is not a nu_Q-mean of per-token terms
with fixed Lipschitz influence: the vector a is trainable and each step queries the same rows adaptively; it is a *k-growing*
(t=50) obstruction, not a Q obstruction (one query per step). This confirms §3.4: the real threshold variable is
adaptive influence count (steps × tokens with O(1) influence), not Q.

**CE4 (embedding rows; data law with atoms).** Token ids with law p_t over V atoms; row t of E gets update
-eta nu_Q(t) avg g (SGD) or ±eta (Adam, if seen). Q p_t << 1 means the row is almost never updated; this is a V/p_t vs Q
condition on data, no n anywhere. Not an exponent in n; stated so Q p_min vs 1 is not confused with Q vs n.

**Not a counterexample, checked.** One might fear that for Q >> n the self term (n/Q) K_pp g_p (SGD in-batch) is swamped:
it is, by the population term, which is the point of Thm 1a; with tokens pairwise orthogonal in feature space (K_{qp} =
δ_{qp}, e.g. one-hot embeddings) the population term is the embedding row-lookup and has no n-contraction at all. The exponent then is
that of a fan_in = 1 lookup, which the engine's primitive rule already encodes; Q enters only via p_t.

## 6. Does width transfer need Q/n fixed or Q fixed?

**Q fixed, and large (Q >= Q_0, SNR m sqrt(Q) >> 1 at the largest width and at every width).** Under [H1]-[H5] the
fixed-Q exponents survive every path Q(n) (Thm 0 + Thms 1, 2, 3, 5, 6): the engine's coefficients are the *population-program*
exponents. What changes along Q is a constant (sampling error Q^{-1/2}, Adam sign agreement), and the noise/signal ratio
Q^{-1/2}/m, which is n-free at fixed Q. Holding Q/n fixed instead makes noise ratio ∝ n^{-1/2}: the SNR drifts with width, so any
hyperparameter that depends on gradient noise (lr at fixed duration, Adam ε via |mu| vs tau, critical batch) would change
with n for reasons that have nothing to do with width scaling. Therefore: fix Q (the release protocol), and make Q so large
that all widths are signal dominated: the check is a per-width measurement of the batch-noise scale against Q (a validation,
not an input). Q/n fixed would be the right protocol only for studying type-B reads (inverse/spectral), which the engine does not
rely on under [H3]. At the release Q/n = 128..1024 (all width-signal-dominated if m >= 0.1), the experiment sits in the
type-A regime; P60c's constructed-loss obstruction is excluded structurally by [H3] and numerically (natural [0.58, 3.6]).

## 7. Open gaps

- G1 (key): prove [H7]-based concentration for the trained backward product (Thm 4 variance) for token-averaged functionals of
  row fields, uniformly in Q, in the multi-layer non-row-separable case (coupling through downstream layers at O(1/n) per row).
  Route: Efron-Stein / Gaussian Poincare on the row-field map with the influence count of §3.2; needs a Lipschitz bound of the
  downstream layers in the L^2(nu_Q) norm. Not done.
- G2: induction hypothesis [IH] that after training steps coordinates of h are still iid-given-deterministic-fields, uniformly in Q
  (propagation of chaos with a data-indexed field; Nguyen-Pham style, for n x n matrices). Not done.
- G3: EMA clocks and ε > 0 for Adam with Q >= n (SNR-dependent effective batch Q/(1-β)).
- G4: non-Gaussian noise-bulk edge bound for Thm 6(c) (heavy-tailed g, Zipf tokens).
- G5: growth of influence with k, and the multi-epoch fixed-token-set regime (memorisation threshold N ~ n_in, K_N^{-1}).
- G6: attention: within-sequence mixing with T = 1024 ~ n and d_head = 64 fixed (not mean-field in the head dimension); the
  token-mixing average (softmax weights) has per-token influence a_{ts} not 1/T; [H3] must be refined to T-block structure.
- G7: checkability. Engine can decide [H1] [H2] [H3] structurally (batch-axis taint check), cannot decide [H4] (data), [H7] (needs
  Lipschitz certificates) or the n-law of mu/tau; those are premises. A measurable post-hoc diagnostic exists for [H4]: |mu|sqrt(Q)/tau
  per layer from two independent half-batches (not an engine input).
- Honest bottom line: no theorem here removes the P60c obstruction for *arbitrary* losses; it is excluded by [H3], which is a graph
  property. Theorem 4 remains partly SKETCH.

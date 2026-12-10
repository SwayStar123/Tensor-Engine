# H2_a: decay coherence of an orthogonalised (Muon) step, spiked-mean model

Notation. Weight n x m, n <= m (else transpose), c = n/m in (0,1]. Step u = Q(M), Q = exact polar factor, M = G + E.
Noise E: i.i.d. N(0, sigma^2), sigma^2 = v/B' (B' = tokens per step; momentum rescales it, see 3). G = sum_i s_i u_i v_i^T
(rank k) or full-rank. Reduced scale theta_i = s_i / (sigma sqrt(m)). |Q|_F^2 = n exactly (R_eff below when noise has low rank).
rho_bar := |E u|_F^2 / E|u|_F^2 (coherent share); r_u = rho_bar / (1 - rho_bar). a = 1 - lr wd, N = 1/(1-a).

Sources. Not run anywhere (read-only task). Random-matrix quotes below were fetched from arxiv.org/html/1103.2221v2 through a
summarising fetch tool, not from TeX: treat the formula text as "as returned, unverified against the source"; I checked
internally that eqs (10),(11) vanish at theta = c^{1/4} (they do). Everything else is my derivation.

## 0. Hypotheses (referred to below)
- H1 proportional limit: n, m -> inf, n/m -> c in (0,1]; k fixed (H-a) or specified (H-b).
- H2 noise: E i.i.d. Gaussian N(0, sigma^2). (Only T1 needs the Gaussian/orthogonal invariance; T2-T4 are expected to hold for
  i.i.d. entries with finite moments by universality, UNPROVED here. BGN 1103.2221 prove the singular-value / overlap limits
  for non-Gaussian bi-unitarily-invariant-free i.i.d. noise; see their stated hypotheses.)
- H3 mean: G fixed over the window of N steps (stationarity of the mean). Real training moves G; see 7(g).
- H4 exact polar (not Newton-Schulz). NS quintic replaces sign(s) by psi(s) with psi != 1 on [0, big]; g, kappa change, the
  structure below does not (from memory, unverified: NS5 coefficients 3.4445, -4.7750, 2.0315, output singular values in ~[0.7, 1.2]).
- H5 noise entries independent of G and of time except through the momentum filter (engine's K_noise handles that).

## 1. Quoted random-matrix input (BGN, arXiv 1103.2221, Sec. 3.1, Gaussian example)
X_n: n x m, i.i.d. zero-mean Gaussian entries of variance 1/m, n/m -> c in (0,1]; support edges a = 1 - sqrt(c), b = 1 + sqrt(c).
P_n = rank r perturbation with singular values theta_i. As returned:
- (9) sigma_i(X+P) -> sqrt((1+theta_i^2)(c+theta_i^2)/theta_i^2) if theta_i > c^{1/4}; -> 1 + sqrt(c) otherwise.
- (10) r = 1, P = theta u v^*: |<u~, u>|^2 -> 1 - c(1+theta^2) / (theta^2 (theta^2 + c)) if theta >= c^{1/4}, else 0.
- (11) |<v~, v>|^2 -> 1 - (c + theta^2) / (theta^2 (theta^2 + 1)) if theta >= c^{1/4}, else 0.
- Theorems 2.8-2.10 (general noise): phase transition at theta_bar = (D_mu(b^+))^{-1/2}; overlaps given through D, phi.
In my units the threshold is s_i > sigma (n m)^{1/4}: THRESHOLD = sigma (nm)^{1/4}. (Square: s > sigma sqrt(n), half the noise
operator norm 2 sigma sqrt(n).) Left overlap uses the shorter side n (u in R^n).

## 2. The polar mean: exact structure, two limits

T1 (PROVED; H2 Gaussian, G rank k <= n-2, any n, m, no limit needed). E Q(G+E) = sum_{i<=k} g_i u_i v_i^T with
g_i = E u_i^T Q v_i in [-1, 1]. Hence |E u|_F^2 = sum g_i^2 <= k and
  rho_bar = sum g_i^2 / n <= k/n,   r_u <= k / (n - k).
Proof. (i) Q(P M P'^T) = P Q(M) P'^T for orthogonal P, P' and law(E) invariant, so for (P,P') stabilising G (identity on span u_i, span v_i;
arbitrary O(n-k) x O(m-k) on the complements) E Q = P (E Q) P'^T. A vector/matrix fixed by all rotations of a complement of
dimension >= 2 is 0, so every block of E Q touching a complement vanishes. (ii) (P,P') flipping u_i and v_i together fixes G, which gives
(EQ)_{ij} = -(EQ)_{ij} for i != j: diagonal only. (iii) |E Q|_op <= E|Q|_op = 1 (convexity), so |g_i| <= 1 and |E Q|_F^2 = sum g_i^2 <= k.
(iv) E|u - Eu|_F^2 = |Q|_F^2 - |EQ|_F^2 = n - sum g_i^2 (|Q|_F^2 = n a.s., n <= m, full rank). QED.
Same proof for full-rank G: E Q = U g(S) V^T, g_i a function of the whole spectrum (diagonal in G's own frame; rho_bar = sum g_i^2 / n).
Not proved: g_i >= 0 (expected: u^T Q v correlates positively with u^T M v).

T2 (linear response, below threshold). DERIVED UNDER APPROXIMATION: first-order perturbation about E (interchange of E and
derivative assumed; remainder O(|G|^2) not bounded). With E = U S [I 0] V_full^T, G~ = U^T G V_full = [G1 | G2]:
  dQ~ = [ Lambda | S^{-1} G2 ],   Lambda_ij = (G1_ij - G1_ji) / (s_i + s_j)
(checked: for the wide case the first block of (MM^T)^{-1/2} dM + d[(MM^T)^{-1/2}] M reduces to (G1_ij - G1_ji)/(s_i+s_j)). By
Haar-invariance of U, V, E dQ = kappa G (Schur: the O(n) x O(m) action on n x m matrices is irreducible), kappa fixed by a rank-one
test G = g a b^T with a, b uniform on spheres; with E a_i^2 b_j^2 = 1/(nm), E[a_i b_i a_j b_j] = 0 (i != j):
  E u^T dQ v = g/(sigma sqrt(m)) * kappa_c,
  kappa_c = c * INT INT rho_c(x) rho_c(y) / (x + y) dx dy + (1 - c) * INT rho_c(x)/x dx,
rho_c = limiting law of singular values of X (variance 1/m, MP edges 1 -/+ sqrt c); diagonal terms are O(1/m).
Limits: c -> 0: kappa_c -> 1 (Q ~ M / (sigma sqrt m)). c = 1: kappa_1 = E[1/(x+y)], x,y i.i.d. quarter-circle on [0,2]. Numeric
values NOT computed here (no execution): Jensen gives kappa_1 >= 1/(2 E x) = 3 pi / 16 = 0.589; a second-order hand Taylor
estimate gives ~0.70 (unverified). So in the linear regime
  g_i = kappa_c theta_i,   |E u|_F^2 = kappa_c^2 |G|_F^2 / (sigma^2 m),   rho_bar = kappa_c^2 r_adam,
  r_adam := |G|_F^2 / (n m sigma^2) = B' |G|_F^2 / (n m v)   (any rank).
Note sum_i theta_i^2 = n r_adam exactly.

T3 (above threshold). DERIVED UNDER APPROXIMATION (second-order perturbation in 1/theta + BGN overlaps (10),(11)):
  g(theta) = sqrt(o_L o_R) + bulk,  o_L = 1 - c(1+theta^2)/(theta^2(theta^2+c)),  o_R = 1 - (c+theta^2)/(theta^2(theta^2+1)),
  g(theta) = 1 - (1+c)/(2 theta^2) + O(theta^-4) for theta >> 1.
Derivation: M = s u v^T + E. To O(1/s^2): Q = uv^T + a... with a = P_perp E v / s, b = P_perp E^T u / s; u^T Q v = 1 - |a|^2/2 - |b|^2/2 +
(zero-mean cross term a^T Q_perp b, since a, b are independent of E_perp); |a|^2 = sigma^2 n/s^2 = c/theta^2, |b|^2 = sigma^2 m/s^2 = 1/theta^2.
This agrees with sqrt(o_L o_R) = 1 - (c/theta^2 + 1/theta^2)/2 + ..., i.e. the bulk part of sum_j <u,u~_j><v~_j,v> is O(theta^-4) there.
Consequence (important): the mean does NOT switch off at the BBP threshold. Below it, the outlier part is 0 but the
bulk carries the linear response kappa_c theta; g is smooth (conjecture) and interpolates kappa_c theta -> 1. The "lost below the
threshold" intuition is true for the OVERLAP of the top singular vectors, false for E Q. (BGN Thm 2.10 concerns the top
singular vectors only.) CONJECTURE: g concave, hence g(theta)^2 <= min(1, kappa_c^2 theta^2) (not proved, not numerically checked).

## 3. Momentum and window coherence

Momentum. Nesterov input g_t + beta m_t with m_t = beta m_{t-1}+(1-beta) g_t (Keller-style lerp): mean G, noise variance
sigma^2 [ (1-beta^2)^2 + beta^4 (1-beta)/(1+beta) ] (independent-g_t noise). So theta_eff = varsigma(beta) theta with
  varsigma(beta) = [ (1-beta^2)^2 + beta^4 (1-beta)/(1+beta) ]^{-1/2};  beta = 0.95: varsigma = 5.7 (arithmetic by hand).
Polar is scale-invariant so only the mean/noise ratio matters. The noise in M_t is still i.i.d. Gaussian in entries (sum of
Gaussians), but correlated in time; that goes into K_noise.

T4 (PROVED under stationarity of u_t and H3). Let C(d) = E<u_t,u_{t+d}>/U^2 and rho_bar as above. Writing u_t = Eu + w_t,
C(d) = rho_bar + (1 - rho_bar) f~_d with f~_d := E<w_t,w_{t+d}>/E|w|^2, hence
  K_a = rho_bar (1+a)/(1-a) + (1 - rho_bar) K_noise,   K_noise := 1 + 2 sum_d a^d f~_d.
(1 + 2 sum_{d>=1} a^d = (1+a)/(1-a).) Approximation (stated): K_noise = the engine's zero-mean value
(`decay_correlation_factor` at the shape, with f at rho_d), i.e. f~_d = f(rho_d); the noise part's lag correlation depends weakly on theta
(a spike changes the noise's local spectrum). Exact if one replaces f by the conditional-on-spike map.
Phase boundary: coherent (K_a (1-a) = Theta(1)) iff rho_bar (1+a) >~ (1-a) K_noise-share, i.e. rho_bar >> 1 - a = lr wd = 1/N,
equivalently N rho_bar >> 1. Radius: R^2 = K_a (lr)^2 n / (1-a^2).
Regimes in k, n, m, s_i, v/B', beta, a:
  rho_bar = (1/n) sum_i g(varsigma s_i / (sqrt(v/B') sqrt(m)))^2
  - all theta_eff,i << 1:  rho_bar = kappa_c^2 r_adam varsigma^2 (same as Adam/SGD up to kappa_c^2 <= 1).
  - theta_eff,i >> 1 for the k spikes:  rho_bar -> k/n.
  - N rho_bar >> 1 iff n <~ k N (saturated spikes).

## 4. Width scaling, Adam vs Muon (hypotheses H-a, H-N)
Adam (entrywise, eps -> 0, settled second moment): E u_ij = mu_ij / sqrt(mu_ij^2 + sigma^2) so rho_bar_Adam = mean_ij mu_ij^2/(mu_ij^2+sigma^2)
(= the entry correlation; r_adam/(1+r_adam) for flat entries).
Rank-1 flat mean: mu_ij = s/sqrt(nm), per-entry SNR^2 q^2 = mu^2/sigma^2 = theta^2/n.
- If entry SNR q is width-free (the natural muP-type reading: signal and per-sample noise of delta x^T carry the same width scalings,
  q^2 = B' eps_delta eps_x with eps = |mean|^2/|per-sample|^2 of the backward / forward vectors): Adam rho_bar = q^2/(1+q^2) = Theta(1);
  Muon theta^2 = n q^2 -> inf, rho_bar = k/n -> 0 (T1 bound saturated). Muon becomes diffusive, Adam does not: YES, under
  H-a with k width-independent and noise full-rank (B' >> n).
- If q^2 ~ 1/n (all spikes below threshold): both are linear, same scaling, ratio kappa_c^2: no divergence between them.
- In general Muon rho_bar <~ min(k/n, kappa_c^2 r_adam) (second argument conjecture of 2). Muon is never more coherent than Adam up to constants.
spectral/muP scaling (docs/papers/spectral.md: ||dW||_* = Theta(sqrt(n_l/n_{l-1})); muon_scalable.md Lemma updaterms: RMS of exact-polar
update = sqrt(1/max(A,B)), so |u|_F^2 = min(A,B) consistent with n): the learning-rate scale multiplies u and cancels in rho_bar,
which depends only on (k, n, m, theta, B'). Under the engine's horizon reading lr wd ~ X^0 (N fixed):
  N rho_bar ~ k N / n   (token-rich, spikes saturated):  decays as 1/n.
  Moonlight/Kimi settings: wd 0.1 and peak lr 4.2e-4 (muon_scalable.md [3:113-118]) give N = 1/(lr wd) ~ 2.4e4 steps, so a single
  saturated spike is coherent (N rho_bar >> 1) up to n ~ 2.4e4 k, and a width sweep inside that range reads coherent.
(H-b) full-rank power-law mean, theta_i = theta_1 i^{-alpha}, theta_1 = q sqrt(n) (q width-free):
  k* = #{theta_i > 1} = theta_1^{1/alpha} = (q sqrt n)^{1/alpha};
  rho_bar ~ (1/n) [ k* + kappa^2 sum_{i>k*} theta_i^2 ] ~ (k*/n)(1 + kappa^2/(2alpha-1)) for alpha > 1/2
  (APPROXIMATION: g^2 replaced by 1 above threshold, kappa^2 theta^2 below; isolated-spike g used for a spectrum of k* ~ n^{1/(2alpha)} spikes,
  valid while k* << n, i.e. alpha > 1/2; the true g_i of a full-rank G depends on the whole spectrum through the free convolution).
  Hence rho_bar ~ q^{1/alpha} n^{1/(2alpha) - 1}: width exponent -(1 - 1/(2alpha)), from -1 (alpha -> inf: rank-one) to 0 as alpha -> 1/2. Muon's
  decay is NOT universal 1/n: a heavy-tailed gradient spectrum keeps the coherent share, hence "Muon hidden weights become
  diffusive" needs k width-independent (alpha large). For alpha < 1/2 the sum is tail-dominated (linear regime):
  rho_bar = kappa_c^2 r_adam n^0.
This is an open data premise (k, or alpha): not graph data.

## 5. Low-rank minibatch noise (B' tokens, noise rank <= B' x (batches in the momentum window))
Per-sample gradient delta_b x_b^T has rank 1, so E has rank R_E <= B' N_eff (N_eff ~ (1+beta)/(1-beta) by participation of the EMA
weights; the whole history has full weight support but NS5 does not lift tiny singular values, 480-fold gain at most, from
memory unverified). When R_E >= min(n,m) the i.i.d.-entry picture is the right first model (but entries are NOT i.i.d. when the
input covariance is anisotropic: E = Sigma_delta^{1/2} Z Sigma_x^{1/2}; the polar is not covariant under whitening, so thresholds
and kappa_c change; GAP, not derived). When R_E = B'' < min(n, m) (small batch, small expert exposure, n >> B''):
- |Q|_F^2 = rank(M) = R_eff := min(n, m, B'' + k), not n.
- Noise singular values are flat at sqrt(nmv)/B'' (B'' near-orthogonal rank-one terms of Frobenius norm sqrt(nmv)/B''), vs the
  i.i.d. edge sigma (nm)^{1/4}-scale: the spike threshold moves up by ~ (nm)^{1/4}/sqrt(B'') >> 1, but crossing is now in SAMPLE space.
- DERIVED UNDER APPROXIMATION (commuting Gram factors): M = Delta X^T/B'', Delta = Q_D A, X = Q_X C (A, C B'' x B'' Gram roots).
  Delta^T Delta = |xi|^2 (I + (B'' eps_delta/(1-eps_delta)) 1 1^T/B''...) is a rank-one spike in sample space whose BBP
  parameter is B'' eps_delta (eps_delta = |mu_delta|^2 / E|delta|^2). Polar(M) = Q_D polar(A C^T) Q_X^T, and A, C commute approximately
  so polar(AC^T) ~ I: u ~ sum_b w_b delta_b x_b^T /(|delta||x|), a per-sample normalised sum of rank-one gradients.
  Mean share: rho_bar = B'' eps_delta eps_x / (B'' ...) = r_adam in the linear regime (B'' eps << 1) and saturates at
  1/R_eff ~ k/B'' above it. Independent of n, m.
Conclusion: when n, m >> B'' the coherent share does not decay with width (rho_bar ~ k/B''), so width transfer at fixed token batch does
not make Muon diffusive; N rho_bar = k N/(B'' N_eff) is width-free. T1's k/n bound is still true but is replaced by k/R_eff
(T1 applied to rank R_eff: |Eu|_F^2 <= k <= R_eff rho_bar-wise). Exposure axis: for an MoE expert B''_e = B' k_act/N_exp, so
rho_bar grows as granularity N_exp grows, while width scaling at fixed N_exp does not shrink it.

## 6. Does the engine's entrywise-correlation map capture a low-rank mean? (Q4)
Facts (derived):
(a) f(rho) is exact for G ~ i.i.d. Gaussian: A = G + E, B = G + E' with G independent of the noise and i.i.d. entries of variance
    rho/(1-rho) sigma^2 (rho = entry correlation) is the map's input; then E<Q(A),Q(B)>/E|Q|^2 = |E_E Q(G+E)|_F^2 / n averaged over G:
    exactly rho_bar for the random-isotropic mean G (MP spectrum), all rho. It is a "random mean", not a fixed one.
(b) First order: Hermite/Mehler: coefficient of rho^1 in f is |E[Q(A) (x) A]|_F^2 / E|Q|^2 = nm kappa_u^2 / n = kappa_c^2 (Stein:
    E[Q_ij A_kl] = E[dQ_ij/dA_kl] = kappa_u delta delta, kappa_u = kappa_c / sqrt m at sigma = 1). Truth in the linear regime:
    rho_bar = kappa_c^2 r_adam, with rho = r_adam/(1 + r_adam) ~ r_adam. They agree at first order for ANY rank. Error is second
    order in rho: it depends on sum theta_i^4, not only on |G|_F.
(c) Wrong case: rank-k mean with theta >> 1. Entry correlation rho = k theta^2/(k theta^2 + n). Map: f(rho) ~ kappa_c^2 k theta^2/n for
    k theta^2 << n; truth k/n (T1, T3). The map OVERSTATES the coherent share by ~ kappa_c^2 theta^2 (factor 50 at theta = 10 if kappa ~ .7). At
    theta = q sqrt(n) (entry SNR q width-free) the map gives f(q^2/(1+q^2)) = Theta(1) vs truth k/n: overstatement by a factor ~ n/k, i.e. K_a
    (1-a) = Theta(1) (coherent) vs ~ k N/n (diffusive). Direction: the map errs toward COHERENT.
(d) The opposite sign is possible only for spectra flatter than MP; I could not determine it without evaluating the free-probability
    integral (flat G = s * orthogonal, theta -> inf: truth g^2 = 1 - 2 c_1/theta^2, map 1 - b/(1+theta^2) with b from the map's
    behaviour at rho -> 1; constants not derived). UNDETERMINED.
Correct input: the singular-value distribution of G / (sigma sqrt m) (spectral, not entrywise): rho_bar = (1/n) sum g_i^2 with
g_i from the rectangular free convolution of the mean spectrum with the quarter-circle (BGN D-transform), or numerically
E_E[Q(G + E)] at the shape with the declared spectrum. That is a measured expectation, no data, so it fits the engine's rules, but the
INPUT (spectrum of the mean gradient) is a property of data and model, not of the graph.
Related engine note: `step_correlation.decay_correlation_factor` docstring says a mean adds a lag-independent rho_d and K_a ~ 1/(1-a):
true for SGD (f linear); for Muon the lag-independent rho_d means coherent share f(rho) which (c) shows is not the mean's share when
the mean is low-rank.

## 7. What the engine can certify, premise text, counterexamples

Certifiable from graph + descriptor:
- |u|_F^2 = R_eff = min(n, m, rank of M_t) (the engine already derives a per-step gradient rank R, `read_rank`; momentum lifts it, `LAG_LIFT`).
- Descriptor fact: Q has operator norm <= 1 (claim `muon_operator_norm`), hence |E u|_F^2 <= rank(E u) (no isotropy needed). The only
  non-graph number is k := rank(E u).
- Monotonicity along width at fixed tokens: widening only grows R_eff (token-rich) or leaves it (token-limited); so
  N rho_bar <= k N / R_eff does not increase with width. Therefore `coherent=False` (horizon reading) is SAFE under widening once it holds at the
  base width; `coherent=True` is NOT safe. A conservative engine rule: for a rank-saturating step the coherent declaration needs
  an extra stated premise (k, or "stays coherent": k N / R_eff >> 1 at the LARGEST transferred width).
- Not certifiable: lower bounds on rho_bar (SNR above threshold, data), k (data), mean stationarity (training).

Draft premise (engine style, name `decay coherence of an orthogonalised step`):
"The learned part of a weight stepped by an orthogonalised update u = polar(G + E) (|u|_F^2 = R, the counted rank; E the
minibatch noise, G its mean over the decay memory 1 / (lr wd)) is coherent only through the rank of the mean: |E u|_F^2 <=
rank(E u) <= k, so the coherent share is rho <= k / R, K_a = rho (1 + a) / (1 - a) + (1 - rho) K_noise (claim
`weight_decay_equilibrium` (d)), and K_a (1 - a) = Theta(1) iff rho / (lr wd) = Omega(1), i.e. k / R = Omega(lr wd).
The engine certifies the bound given k; k is stated: a width-independent count of directions of the expected gradient above the noise
scale sigma (nm)^{1/4}, sigma^2 = v / (B' effective samples), with the expected gradient constant over the memory. At fixed lr wd the
coherent share k / R falls as 1 / R with width in the token-rich regime and not at all once R is the batch's token rank; the
engine therefore reads `DecayRun.coherent = True` for this step as holding at every transferred width only if k / R >> lr wd there."

Counterexamples.
(g) The mean G_t moves (the loss surface changes as W learns): C_mean(d) = <E u_t, E u_{t+d}> / |E u|^2 < 1 over lags ~ N; then
    K_a replaces rho_bar (1+a)/(1-a) by rho_bar (1 + 2 sum a^d C_mean(d)), smaller. Declaring coherent is then wrong even at k/R >> 1/N when the
    gradient mean decorrelates within N steps (e.g. the late-phase cosine/WSD decay with small lr: N fixed but the loss geometry drifts). H3 is
    an extra assumption beyond k.
`coherent=True` wrong at a transferred width:
  1. Dense Llama-type MLP/attention matrix, Muon, token-rich batches (B' >> n), base width n_0 with k N / n_0 >> 1 declared coherent;
     at n = X n_0 with n > k N the share k/n < lr wd: diffusive, K_a = Theta(1). The horizon vs fixed-point reading differ by the factor
     step-share (the engine's L^(alpha-1)-type factor): wrong lr wd by exactly that factor. Example numbers (illustrative): N ~ 2.4e4
     (Moonlight peak lr, wd 0.1), k ~ 5: coherent for n <~ 1.2e5, diffusive beyond; k ~ 0.5 would already be borderline near 1e4.
  2. Heavy-tailed (alpha ~ 1/2) spectrum: share does not decay (width exponent -(1 - 1/(2alpha)) ~ 0): `coherent=True` right but
     `coherent=False` (diffusive) wrong, see below.
  3. Kimi-style Muon with wd: the wd gives N rho_bar = O(10-1e2) for a few saturated spikes at k/n ~ 1e-3: coherent regime; but at the
     width extrapolated 8x with k fixed, N rho_bar falls 8-fold: a base-width declaration crosses the boundary at n ~ k N.
`coherent=False` wrong:
  4. Token-limited groups: MoE expert at exposure B'_e = B' k_act / N_exp << n: R_eff = B'_e N_eff, rho_bar ~ k / R_eff; width-free, and
     it grows with granularity N_exp. With B' = 4M tokens, k_act = 8, N_exp = 256 a hidden n ~ 7e3 is still token-rich (~1.3e5 tokens), but
     at smaller B' or larger N_exp the expert is token-limited and N k / R_eff >> 1: diffusive declaration wrong, and the axis matters:
     coherence is axis-dependent (granularity vs width), so one boolean per group is not enough.
  5. Small widths with kN/n >> 1 (small-model base runs in the transfer): `coherent=False` at the base is wrong, while the
     transferred large model really is diffusive: the horizon reading is right ONLY at large widths, so the base run's c is
     measured in the wrong regime (the base constants then do not transfer).
  6. Linear regime (all theta < 1: very noisy, small batch tokens-per-step but n small): rho_bar = kappa_c^2 r_adam; whether it is coherent
     depends on N r_adam, the same quantity as for Adam; declaring diffusive is wrong when kappa_c^2 r_adam N >> 1.
Attention q/k/v/o and MLP up/down/gate: no graph-derivable k; q/k gradients are products of attention-logit gradients with low
effective rank per head, o/v mix heads; I make no claim on their k. Embedding / norm / vector parameters run Adam in these
setups (entrywise rule applies).

## 8. Candid gaps
- kappa_c numerics, g(theta) between the linear and saturated limits (T2-T3 interpolation), concavity, and sign of g_i are not
  proved and not evaluated (no execution allowed). The map-vs-truth sign for flat spectra (6d) is undetermined.
- The BGN formulas are as returned by a fetch tool; verify against TeX before any Lean/engine use.
- i.i.d.-noise (H2) fails for anisotropic data: GAP; the low-rank-noise regime (5) is a heuristic with commuting Gram factors, not a proof.
- NS5 (not exact polar) changes kappa_c, g, saturation level; the engine's `branch` / orthogonaliser descriptors would need psi-dependent versions.
- The decomposition K_a = ... (T4) is exact; its use needs K_noise at the spike-conditioned noise, here approximated by the engine's zero-mean value.

# Decay coherence and depth write coherence: what theory decides (2026-12-10)

Sources here: audit, literature, H1_a/b (window), H2_a/b (Muon), H3_a/b (depth; two independent attempts each),
referee_adversarial/cold (must-fix folded in). Nothing run. PROVED / APPROX / CONJ. Code: origin/master 878daeeac3.

## 0. Answer

1. `DecayRun.coherent` conflates two thresholds. MEAN-DOMINATED (the learned part is its mean, not a random walk) and
   BOX-COHERENT (it fills the box lr U/(lr wd)). The fixed-point reading needs the first plus a mean share invariant
   along the axis, not the second (D2, T6d).
2. Open loop, mean-dominance is "samples per decay memory B/(lr wd) >~ B_P/2" (B_P the simple noise scale); a restoring
   force raises the ratio by up to (h + wd)/wd, and a drifting mean lowers it (T2, T4, T5). So no SNR alone certifies
   either regime. The ratio Rr is a base-run quantity: it stays stated (P1), and the engine transports it.
3. On the engine's iso-horizon family Rr is invariant along batch, duration and MoE exposure (T6a, given `ISO_HORIZON`).
   The horizon reading is regime-free along every axis (T6d). Those coefficients never need the bool.
4. Muon: the mean share is at most rank(mean)/rank(update) (PROVED under invariant noise). With a width-free mean rank,
   hidden weights drift toward diffusive with width (APPROX). Exponents are unaffected today; only K_a's constant moves.
5. Depth: rho_T = rho_V beta/(1 + beta) with beta(L) ~ L^-2(1-alpha) (APPROX). The shape is derived; rho_V and
   beta_0 stay stated. The power law rho_0 L^-g with g = 2(1 - alpha) is only its beta << 1 branch, which decay
   retention pushes past practical depths (T8).
6. F1 (both depth attempts): `depth_law` uses one whole-write ratio for every coefficient, but learned changes add with
   rho_V = Theta(1). This matches the engine's logged failure of the rho = 0 end, where depth-free hidden lr gave
   makeup x1.3-2.4.
7. Release (AdamW, alpha = 1, `noise_dominated`): no coefficient changes. The theory makes their batch, duration and
   exposure decay rules regime-free, conditional on `ISO_HORIZON`.

## 1. Engine facts (audit.md; referee-checked)

- `DecayRun.coherent` (`decay_reading.py:65-79`, read at :206) acts only where a group's step share is X^e_s < 1
  (e_s < 0): alpha < 1 block matrices and pre-norm gains along depth, MoE `W_down` along granularity (a known miss).
  With `coherent=False` past the edge the wd is Undetermined and `param_groups` refuses. `DecayRun` and `training=`
  are mutually exclusive (`parameterization.py:476-478`).
- `decay_correlation_factor` (`step_correlation.py:50`) is zero-mean only (documented); no coefficient reads it.
  `RunCoherence` has no non-test caller. The release declares neither.
- `noise_dominated` fixes A/sigma = 1/2 in absolute units (`sde.py:437`). Read open loop at B = D = 1, that implies
  Rr_0 = 1/(2c) (c = lr wd steps): a second, conventional source for P1's number. P1 must override it.

## 2. Definitions

Coupled decay W_{t+1} = a W_t - lr u_t, with eps := lr wd = 1 - a and N := 1/eps.
- Horizon c = eps T; retention q = a^T ~ e^-c.
- B is the batch in the unit the noise scale uses (sequences or tokens, declared).
- u_t = m_t + u~_t, where m_t = E u_t over the run's sampling.
- Learned part L_T := W_T - a^T W_0 = -lr sum_{p<T} a^p u_{T-1-p}.

Stationary case (m constant; Gamma(d) = E<u~_t, u~_{t+d}> summable):
- U^2 = E|u|^2.
- Mean share s := |m|^2/U^2, the plateau of the engine's C(d) = E<u_t, u_{t+d}>/U^2.
- K_fl := 1 + 2 sum_{d>=1} a^d Gamma(d)/Gamma(0).
- S_u := sum_{d in Z} Gamma(d), the zero-frequency power.
- The engine's K_a := (1 - a^2) R^2/(lr U)^2 = 1 + 2 sum a^d C(d), with R^2 = E|L_T|^2 (claim
  `weight_decay_equilibrium`, part (d), `claims/schedules.py:393`).
- Box := lr U/eps.
- Mean-to-spread ratio Rr := |E L_T|^2 / E|L_T - E L_T|^2.

**D1 (regimes along a family X, eps = eps(X)).**
- DIFFUSIVE: Rr -> 0, equivalently s = o(eps K_fl). K_a = Theta(1) additionally needs K_fl = Theta(1), which fails
  for slow memory.
- NEUTRAL: Rr = Theta(1).
- MEAN-DOMINATED: Rr -> infinity. The learned part is lr |m|/eps = sqrt(s) x box.
- BOX-COHERENT: mean-dominated with s = Theta(1), so K_a (1 - a) = Theta(1).
- In between (eps K_fl << s << 1) K_a grows without bound, yet K_a (1 - a) -> 0.

**D2 (decay coherence, the content `DECAY_FIXED_POINT` needs).** Mean-dominated at every transferred size, and
s(X)/s(X0) = Theta(1). The premise's current "coherent mean step of size U" is the stronger s = 1 case.

**D3 (depth).** U_l = I_l + V_l, where I_l is block l's write through its own init weights and V_l the change from
its own updates.
- e_I = |I_l|^2, e_V = |V_l|^2.
- Learned/init ratio beta = e_V/e_I.
- rho_V: the learned writes' Gram ratio, sum_{l != l'} <V_l, V_l'> = (L - 1) rho_V sum_l |V_l|^2.
- rho_T: the engine's whole-write ratio.

## 3. Window coherence

**T1 (exact identities; PROVED).** Hypotheses: H1 stationary u with summable autocovariance; H2 E<W_0, u_j> = 0.
- (a) E L_T = -lr m (1 - q)/eps. Its T -> infinity limit, -lr m/eps, is the balance m = -wd E W.
- (b) K_a = s (1+a)/(1-a) + (1-s) K_fl = (1-s) K_fl (1 + Rr).
- (c) Rr = r_u (1+a)/((1-a) K_fl) x (1 - q)/(1 + q), with r_u := s/(1-s). As eps -> 0 and q -> 0,
  Rr -> 2|m|^2/(eps S_u).
- (d) R^2 = theta x box^2, theta := (1-a) K_a/(1+a) in [0, 1].
- Check: i.i.d. u in {0, 2} gives K_a = 1/(1-a), claim (d)'s own counterexample to `DECAY_EQUILIBRIUM`.
- T1 holds with feedback: Gamma is then the closed-loop covariance.

**T2 (open-loop linear steps; PROVED).** Hypotheses: H1, H2; H3 g_t = mu + xi_t with xi i.i.d., mean 0, Cov Sigma/B,
and mu NOT responding to W; H4 u_t = P sum_k phi_k g_{t-k}, P frozen, phi summable. Covers SGD, heavy ball and EMA.
Adam with settled v and P = diag(1/(sqrt v_i + eps_Adam)) is APPROX, with error ~ (1 - beta2)(kappa_4 - 1) per
coordinate, an estimate.
- Definitions:
  - Phi = sum phi_k, Psi = sum phi_k^2;
  - per-step SNR r_1 = B/B_P, B_P := tr(P Sigma P)/|P mu|^2 (P = I: McCandlish's B_simple, mccandlish.md tex:185-194,
    H ~ I);
  - filtered SNR r_f = (Phi^2/Psi) r_1.
- (a) K_a = [r_f/(1+r_f)] (1+a)/(1-a) + K_fl/(1+r_f), with K_fl = (1/Psi) sum_{k,l} phi_k phi_l a^|k-l|. For an EMA
  this is (1 + a beta)/(1 - a beta), matching `DECAY_EQUILIBRIUM_TANGENT`.
- (b) Rr = r_f (1+a)/((1-a) K_fl) as q -> 0.
  - Limit: Rr -> 2 N_s/B_P for every summable filter, where N_s := B/(lr wd) is the samples per decay memory. The
    filter's DC gain multiplies mean and noise alike, so momentum does not help mean-dominance.
  - SGD exactly: Rr = (1+a) N_s/B_simple.
  - EMA: Rr = r_1 (N + N_beta - 1)(1 + (a + beta)/(1 + a beta)), N_beta = 1/(1 - beta).
- (c) Box-coherent iff r_f = Theta(1), i.e. B >~ B_P Psi/Phi^2. For an EMA: B_P (1 - beta)/(1 + beta).
- (d) For Adam B_P depends on B: r_i = B mu_i^2/sigma_i^2, r_P = sum r_i/(1+r_i) / sum 1/(1+r_i). It is
  B-independent only at weak signal (r_i << 1).
- (e) Per-step noise dominance (B < B_simple, `noise_dominated`) is compatible with a mean-dominated learned part:
  eps ~ 3e-5 and B ~ 1e6 tokens give N_s ~ 3e10.

**T3 (sign family; PROVED under H5: Gaussian sign argument per coordinate, frozen mu_i, sigma_i).** Covers sign
descent, Lion (phi_0 = 1 - b1, phi_k = b1 (1 - b2) b2^(k-1)) and Adam with v tracking g^2.
- (a) E u_i = erf(sqrt(r_f/2)), so s = erf^2(sqrt(r_f/2)).
- (b) C(d) = s + (2 e^-r_f/pi) sum_{n>=1} rho_d^n He_{n-1}(sqrt r_f)^2/n!, with rho_d the filter autocorrelation.
- (c) Without momentum, at weak signal: mean-dominated iff r_1 >~ pi eps/(2(1+a)). If 1 - s is exponentially small,
  i.e. r_1 >~ 2 ln(1/eps), the step is mean-dominated at any eps.
- (d) For mu_i Gaussian across coordinates, the engine's arcsin map at rho_tot(d) = (r_f + rho_d)/(1 + r_f) is exact.
- (e) The zero-mean `decay_correlation_factor` misses s (1+a)/(1-a), so it is wrong whenever s >> eps K_fl.

**T4 (nonstationary; PROVED).** Hypothesis: H2 only.
- (a) Two-time form: E|L_T|^2 = lr^2 sum_{p,q} a^(p+q) [<m_{T-1-p}, m_{T-1-q}> + Gamma(T-1-p, T-1-q)]. Schedules
  (cosine) replace a^p by products of (1 - lr_t wd).
- (b) Drift cap: with |m_t| = M and nonnegative mean correlation rho_m, the mean part is lr^2 M^2 K_m/(1 - a^2), and
  K_m <= min(2N, 2 tau_int) to within a factor 2. A mean that decorrelates faster than N steps adds like noise.
  Mean-dominance needs tau_mu >~ N.
- (c) Under full-batch GD the update correlation is a functional of the DMFT kernels Phi(t,s), G(t,s) (dmft.md
  D:1766-1773, decay at D:1423-1435). Those are order parameters of the limit (D:267), so tau_mu and S_u are
  trajectory and data properties, not graph data.

**T5 (restoring force; PROVED for SGD on a quadratic, APPROX for Adam with frozen P).** Hypotheses: mode curvature h,
noise sigma^2/B, coupled decay lambda, lr (h + lambda) << 1.
- Learned part: the ridge point wbar = h w*/(h + lambda) plus an OU ball of variance lr sigma^2/(2B(h + lambda)).
- Criterion: Rr = 2B h^2 w*^2/(lr sigma^2 (h + lambda)).
- At equilibrium mu_eq = lambda wbar and the closed-loop K_fl = lambda/(h + lambda). Hence
  **Rr = Rr_T2(mu_eq) (h + lambda)/lambda**: open-loop T2 at the equilibrium SNR UNDERestimates Rr by the curvature
  factor.
- An SNR read at W = 0 overstates r_1 by ((h + lambda)/lambda)^2.
- With T4(b): SNR alone certifies neither regime. Diffusion also needs a curvature bound; mean-dominance also needs
  tau_mu.

**T6 (transport along axes).**
- (a) Iso-horizon family. PROVED given `ISO_HORIZON` / `noise_dominated`'s scalings and the weak-signal Adam limit of
  T2(d).
  - Scalings: A ~ sigma D^-1/2 read at the parameter's own B and D; eps ~ B/D (c fixed); exposure scales B and D
    alike.
  - Then r_1/eps, hence Rr, is invariant along batch, duration and exposure, at fixed or slow memory, to leading order
    in eps.
  - The mean and spread parts of R scale identically, so these decay factors are regime-free.
  - Off the family (per-token mean fixed as experts multiply), Rr ~ exposure.
- (b) Width, Adam/SGD (APPROX, TP limit). The per-entry mean and the per-sample fluctuation carry one power of n, so
  r_1 = Theta(1). This fails when the limiting mean vanishes (random labels, loss floor): r_1 ~ n^-kappa.
- (c) Width, orthogonalised steps (Muon, spectral):
  - PROVED: if the momentum mean G is constant over the memory and the noise is bi-orthogonally invariant, then
    E polar(G + E) = sum_i g_i u_i v_i^T with |g_i| <= 1, so s <= rank(G)/min(n, m).
  - PROVED (Stein): weak signal gives g_i ~ mu_1 theta_i, where theta_i = sigma_i(G)/(sigma_E sqrt m) and mu_1 is the
    mean normalised noise singular value (8/(3 pi) for a square matrix). The engine map's slope at 0 is therefore
    64/(9 pi^2) ~ 0.72.
  - APPROX: strong signal g_i = 1 - (1 + m/n)/(2 theta_i^2).
  - APPROX: with a width-free mean rank k and per-entry SNR, s -> k/n and Rr ~ 2kN/(n K_fl). Muon hidden weights go
    diffusive past n* = 2kN/K_fl at fixed lr wd; Adam's do not.
  - APPROX: a power-law mean spectrum sigma_i(G) ~ i^-gamma (gamma > 1/2) gives s ~ n^{1/(2 gamma) - 1}.
  - Low-rank token noise (rank r_E < min(n, m), disjoint support) gives s = k/(k + r_E) exactly. Real minibatch noise
    is data-aligned, so invariance is a hypothesis.
- (d) Depth, fixed beta, under P3:
  - Horizon reading (eps fixed): Rr is fixed, so the reading is self-consistent in every regime.
  - Fixed-point reading (eps ~ X^e_s, box held): R_X/R_0 lies in [sqrt(Rr_0/(1+Rr_0)), 1] and is monotone (PROVED
    open loop). It holds the radius iff the base is mean-dominated.
  - Diffusive base: the decay that holds R scales as X^(2 e_s). Under it Rr grows, so the target must be checked too.
  - General case: eps is the positive root of eps^2 - zeta (1-s) K_fl eps/2 - zeta s = 0, zeta = (lr U/R)^2.
  - Slow memory (1 - beta ~ eps) breaks s-invariance.

## 4. Depth write coherence (H3_a, H3_b agree)

**T7 (init writes).** Hypotheses: independent zero-mean last maps; feed-forward stream. PROVED at T = 0: the I_l are
martingale differences, so rho_II = 0 up to O(n^-1/2). APPROX at T > 0: trained earlier blocks depend on later inits
through backprop (the init-learned cross term H7, unproved). Fails for tied blocks, shared biases and post-norm.

**T8 (shape of rho_T; APPROX).** Hypotheses: width-first DMFT, one-matrix blocks, multiplier L^-alpha with alpha in
[1/2, 1], maximal update (|sum V_l| = Theta(1)), rho_V bounded below in L, T fixed in L, H7.
- (a) Learned writes share one backward stream gradient, so rho_V is a continuum kernel ratio, Theta(1) in L (lazy
  linear SGD ~0.84, arithmetic); Adam/sign contract it by Mehler to (2/pi)-1 times the gradient cosine, still Theta(1).
- (b) rho_T = rho_V beta/(1 + beta), with beta(L) = beta_0 (L/L0)^-2(1-alpha) (e_V ~ L^-2, e_I ~ L^-2alpha).
  - -2(1 - alpha) = 2 e_s, the derived step-share exponent.
  - Decay retention multiplies e_I by q^2, so beta_0 includes e^{2c}.
  - The power law rho_0 (L/L0)^-g with g = 2(1 - alpha) is the beta << 1 branch only, i.e. L >> L0 beta_0^{1/(2(1 -
    alpha))}. That is about e^{c/(1-alpha)}, e.g. ~400 at c = 3, alpha = 1/2.
  - At practical depths with decay, rho_T ~ rho_V (g_eff ~ 0).
- (c) The engine's sum exponent max(1/2, 1 - g/2) is right and equals alpha at g = 2(1 - alpha). The law then cannot
  select alpha; a desideratum does (Complete(d)P D3, TP VI feature diversity).

**F1 (CONJ; direction supported by code and log).**
- What the code does: `depth_factors` interpolates every coefficient by one whole-write ratio (`depth_law.py:3-10`,
  `_transfer`), while `rules.depth_coherence` routes the blocks' own update-built changes (`rules.py:275-284`). Those
  are V_l, whose ratio by T8(a) is rho_V = Theta(1) at every alpha.
- What the log shows (findings_log 2026-11-21): the rho = 0 end's Adam exponents ("branch multiplier L^-½,
  depth-free hidden lr") are TP VI's unstable (1/2, 0) (tp6.md:147) and failed; the implied rho_V there (0.40-0.50)
  is flat in L and T (a consistency check, not evidence).
- Proposal: learned-change coefficients (lr, eps, decay along the update) read rho_V, at the coherent end, CompleteP's
  lr L^(alpha-1). Multiplier and init read rho_T.
- Falsifiable check: the hidden-lr factor of `depth_factors` at alpha = 1/2 should be L^-1/2 x const.
- Separately, `TRAINED_DEPTH_COHERENCE` (`assumptions.py:977`) asks the whole-write ratio to be bounded below. That
  holds only at alpha = 1 or beta >> 1; its conclusion needs only rho_V. This is a wording fix worth its own todo.

**T9 (link to decay coherence).** There is none through rho_V: all blocks see the same batch, so diffusive
accumulation keeps the cross-block cosine. The exception is independent per-block noise such as dropout. The link
runs through beta: decay forgets the init, so beta grows as e^{2c}.

## 5. Decision procedure

Every decision below is a certified row: a rule instance plus the stated premises P1-P4 as facts (CLAUDE.md, verified
core). Per decayed group G and transferred axis X:
1. **Filter.** From `Transform.momentum_filter` and the correlation map, compute Phi, Psi, rho_d, K_fl(a) and the
   plateau (T2a, T3).
2. **Exponents.** exp_X(Rr) = exp_X(r_f) - exp_X(eps).
   - exp_X(eps): 0 under the horizon reading, e_s under the fixed-point reading.
   - exp_X(r_f): batch, tokens and exposure from `TrainingScale` (T6a, premise `ISO_HORIZON`); width and depth 0
     under P3. For Muon, width gives exp(k) - 1 under P3.
3. **Regime-free.** Record Decided("decay regime invariant along X") resting on its premises: unconditionally for the
   horizon reading (T6d); `ISO_HORIZON` for batch, duration and exposure; P3 for width and depth.
4. **Readings where eps moves (fixed point).** From the stated base Rr_0 (P1), evaluate Rr at every size in the range
   with the reading's exponents, as `holds_at` does for the remnant.
   - Mean-dominated throughout (Rr >= M, M a declared margin): fixed point, with radius band (1 + 1/Rr_0)^-1/2 (P1,
     P2, P3).
   - Diffusive throughout under the radius-holding eps ~ X^(2 e_s) (Rr <= 1/M everywhere): that reading, and
     `DECAY_EQUILIBRIUM` decided.
   - Otherwise: Undetermined, with the crossover size.
5. **K_a.** K_a = (1 - s) K_fl (1 + Rr) replaces the zero-mean factor wherever a radius constant is reported.
6. **Depth law.** Use the shape of T8(b), with beta's exponent 2 e_s from the derivation and (rho_V, beta_0) stated
   (P4). Pending F1, use rho_V for learned-change coefficients.
7. **No estimates.** P1 missing keeps today's refusal. The engine never estimates Rr_0 or B_P.

## 6. What stays stated (premise text)

P1 `base decay ratio` (replaces `DecayRun.coherent`; per group; overrides `noise_dominated`'s A/sigma convention for
this use):
"At the base run's horizon c, group G's learned part W_T - a^T W_0 has mean-to-spread ratio Rr_0 = |E L|^2 / E|L -
E L|^2, the declared value: E over the run's sampling, the mean step balancing decay (E u = -wd E W). Theory relates
it to the closed-loop zero-frequency noise power, Rr = 2|E u|^2 (1-q)/(eps S_u (1+q)); open loop it is 2 B/(lr wd
B_P), and a restoring force raises it by up to (h + wd)/wd. The engine transports Rr_0 along the axes; it neither
estimates nor checks it."

P2 `decay drift time`:
"Group G's mean update keeps its direction for tau_mu >= 1/(lr wd) steps at every size where the fixed-point reading
is used; a shorter tau_mu makes it add as a random walk of size lr |E u| sqrt(tau_mu/(lr wd)). Not derived: tau_mu is
an order parameter of the training dynamics."

P3 `decay ratio invariance`:
"Along width and depth, Rr of group G changes only through lr wd: its mean update and the zero-frequency power of its
fluctuation per step are the same at every transferred size, the per-entry mean and per-sample fluctuation of its
gradient scaling alike with a non-vanishing limiting mean. For an orthogonalised step, the momentum's mean rank k(n)
is declared instead, and the noise is taken bi-orthogonally invariant and full rank (then s <= k/min(n, m))."

P4 `learned write coherence` (replaces `RUN_DEPTH_COHERENCE`'s asserted (rho_0, g)):
"At the tuning horizon T the blocks' learned writes (each depth unit's write change from its own updates, in the
stream metric before the final norm) have Gram ratio rho_V(T), bounded below uniformly in L, and learned/init write
energy ratio beta_0 at the base depth (decay retention included): both asserted at the base run, equal at the target
run, never reused along the duration axis. The depth dependence is derived: rho_T(L) = rho_V beta/(1 + beta),
beta = beta_0 (L/L0)^(2 e_s), init writes uncorrelated across blocks."

## 7. Release models (AdamW; audit.md section 4)

- **Llama-type, DeepSeek-V4.1-Flash, Kimi K3 (reduced)** all run `parameterize(..., ADAM, training=noise_dominated(...))`
  at alpha = 1, so no block share is below 1 along depth. No coefficient depends on `coherent` or `RunCoherence`; none
  changes.
- **What the theory adds:** batch, duration and expert-exposure decay factors (lr wd ~ B/D) are regime-free given
  `ISO_HORIZON` (T6a); width under the horizon reading is regime-free unconditionally (T6d); depth at alpha = 1 has
  rho_T -> rho_V beta/(1 + beta) > 0 (T8), consistent with `TRAINED_DEPTH_COHERENCE`; the cosine-to-10% schedule
  breaks `DECAY_STEP_STATIONARITY`'s constant lr, and T4(a) is the exact replacement.
- **Within-group heterogeneity no bool expresses (DeepSeek, Kimi):** a rare-token embedding row or rarely routed expert
  has Rr ~ 2 x (expected visits per decay memory), shot-noise diffusive at every size; since K_a is a Frobenius average,
  a coherent fraction >~ lr wd of a group's entries already breaks K_a = Theta(1).
- **Kimi K3 with Muon (its paper recipe, not the AdamW arm):** T6(c) applies, but along width the horizon reading
  changes no exponent; only the radius constant (1 + Rr) moves between base and target.

## 8. Counterexamples to the user's declaration

1. **Loss floor / label noise** (the alpha = 1/2 pre-norm task, findings_log 2026-11-24): late in training the mean
   gradient falls to lambda wbar (T5) and its direction wanders at the floor (tau_mu < N), so a `coherent=True` set
   from early behaviour fails P2. The executed fixed-point arm's optimum drifted with depth (descriptive).
2. **Muon hidden matrices with a width-free mean rank.** They are mean-dominated at the base width and diffusive past
   n* (T6c, APPROX).
3. **Rare-token embedding rows and rarely routed experts.** Diffusive at every size (section 7).
4. **MoE experts off the iso-horizon family.** Rr ~ exposure k/N_e, and Bernoulli routing adds count noise. A
   mean-dominated dense base turns diffusive at many experts.
5. **`coherent=False` is wrong** for B >~ B_P (large or full batch: box-coherent); sign/Lion at r_1 >~ 2 ln(1/eps);
   slow memory (Rr = 2(1+b) r_1/(b eps), 1 - beta = b eps); stiff directions (h >> wd raises Rr by (h + wd)/wd, T5).
6. **Depth.** A stated g = 0 is wrong at alpha < 1 past the crossover, g = 2(1 - alpha) before it. The derived shape
   fails for zero-init last maps (I = 0, rho_T = rho_V), tied blocks (rho_II = 1), nGPT/mHC streams and dropout.

## 9. Open problems

1. Derive P3 for Adam/SGD from the TP limit (`tensor_engine/tp/`): r_1 as a ratio of limit expectations.
2. Find tau_mu and the closed-loop S_u from DMFT. If tau_mu = Theta(1/lr), P2 reads wd >~ a constant.
3. Adam beyond frozen P; Muon with proportional rank, data-aligned noise and Newton-Schulz (test: the exact-polar slope
   64/(9 pi^2) against `shape_map`; the BGN formulas came through a summarising fetch).
4. F1: run the falsifiable check. If it holds, split `depth_law` into rho_T (multiplier/init) and rho_V (learned
   changes), and fix `TRAINED_DEPTH_COHERENCE`'s wording.
5. Depth: rho_V beyond the first step, the cross term H7, two-map, MoE and normed-stream blocks.
6. Reconcile P1 with `noise_dominated`'s A/sigma = 1/2 convention, which implies Rr_0 = 1/(2c) open loop.
7. Literature (literature.md): no paper decides the regime. Kosson et al.'s equilibrium assumes the diffusive case
   (E<u, w> = 0); Wang & Aitchison use the coherent one for W_ij ~ 1/lambda (adamw_wd.md L:955-966) and the diffusive
   one for r = sqrt(2 gamma) (L:1544-1608). At fixed tau the two scales coincide, so their experiments cannot separate
   the regimes. Web-fetched quotes (Straight-to-Zero, Andriushchenko et al., Li-Lyu-Arora, Defazio) are unverified.

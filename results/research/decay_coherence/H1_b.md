# H1_b: when does a decay window add coherently? (SGD, momentum, Adam, sign, Lion)

Labels: PROVED (derivation given), APPROX (named approximation), CONJ. Hypotheses are H1, H2, ... Notation: eps := lr wd = 1-a (not Adam's eps),
N = 1/eps, a = 1-eps. W_{t+1} = a W_t - lr u_t. Remnant a^t W_0 dropped (t >> N, or E<W_0,u_j> = 0 and q = a^t small).
Engine anchors quoted from origin/master: claim `weight_decay_equilibrium` (d) (`claims/schedules.py`), `DECAY_EQUILIBRIUM`,
`DECAY_FIXED_POINT` (`decay_reading.py`), `TrainingScale` / `ISO_HORIZON` (`sde.py`). No code was run; every formula below
was checked by hand against claim (d)'s own examples (uniform {0,2} gives K = 1/(1-a); one-pole K = 1 + 2 kappa a r/(1-a r)).

## 0. Summary and two corrections to the working hypothesis

1. Exact identity (PROVED, H1 only): the stationary mean of the learned part is E W = -lr E[u]/eps. Always "a coherent mean step".
   The only question is how large the fluctuation Var W is: Var W = lr^2 S_u / (2 eps) (1+o(1)), S_u the zero-frequency power of u.
   So coherence is a ratio of the mean's square to the zero-frequency spectrum of the update (T1).
2. K_a decomposes exactly: K_a = s (1+a)/(1-a) + (1-s) K_fl, s = |E u|^2 / E|u|^2 = the PLATEAU C_inf = lim_d C(d) of the
   engine's own autocorrelation C(d) (T1). theta := (1-a) K_a/(1+a) in [0,1] satisfies R^2 = theta (lr U / eps)^2.
3. CORRECTION A. Two different thresholds were conflated. "Box-coherent" (theta = Theta(1), the DECAY_FIXED_POINT text: mean step of
   size U) needs s = Theta(1), i.e. per-step filtered SNR r_f >~ 1, i.e. the BATCH B >~ B_simple (T2). "Mean-dominated radius"
   (R_mean^2 >= R_fluct^2, the learned part is lr E u / eps rather than lr U / sqrt(2 eps)) needs only r_f >~ eps, i.e. the
   SAMPLES in the decay memory N_s = B/(lr wd) >~ B_simple/(1+a) ~ B_simple/2 (T2). Between them (eps << r_f << 1) is the
   regime LLM training lives in (B < B_simple, N_s >> B_simple): R = sqrt(s) x box, not box.
4. CORRECTION B. The hypothesis "K_a(1-a) = Theta(1) iff r >> 1-a" is false as stated; K_a(1-a) ~ s ~ r_f in the intermediate
   regime. The right boundary variable is Rr := R_mean^2/R_fluct^2 = 2 N_s Phi^2/(B_P Psi K_fl) (-> 2 N_s/B_P as eps -> 0 for ANY filter).
5. On the engine's iso-horizon family Rr is invariant along batch, duration and MoE exposure (T5.1, PROVED from the stated scalings),
   and along width for share-1 groups (APPROX, H_TP): the batch/duration/width exponents do not depend on the regime. Coherence only
   matters where eps itself moves: the fixed-point reading along depth.
6. The fixed-point reading is self-consistent iff the BASE is mean-dominated (Rr_0 >~ 1), then the weight scale moves by at most
   the factor (1+1/Rr_0)^(-1/2) (T5.3, PROVED under H_inv, fixed-beta, no drift cap). The horizon reading is self-consistent in
   both regimes. This matches the engine's default policy (horizon unless declared) and sharpens what `coherent=True` must assert.
7. Not decidable from graph + descriptors: the base SNR r_1 = B/B_simple per group, its depth/width invariance, and the drift
   correlation time (DMFT order parameter, T4.4). Draft premises in section 6.

## 1. Definitions

Stationary state S: u_t stationary with mean m = E u_t (in the stationary law of (W_t, data), feedback included), covariance
Gamma(d) = E<u~_t, u~_{t+d}>, u~ = u - m, S_u := sum_{d in Z} Gamma(d) (assumed absolutely summable: H1). U^2 = |m|^2 + Gamma(0).
C(d) = E<u_t,u_{t+d}>/U^2 = s + (1-s) gamma(d), s := |m|^2/U^2, gamma(d) = Gamma(d)/Gamma(0).

D1 (box fraction). theta_a := (1-a) K_a/(1+a) in [0,1] (K_a <= (1+a)/(1-a) since |C|<=1; the engine's K_a = (1-a^2) R^2/(lr U)^2, R^2 =
E|W - a^t W_0|^2). Then R = sqrt(theta_a) x lr U/eps: the learned part as a fraction of the box lr U/(lr wd) of `decay_box`.
D2 (mean fraction). Cm := |E W|^2 / E|W|^2 (remnant dropped) = R_mean^2/R^2, R_mean = lr|m|/eps. Rr := R_mean^2/(R^2 - R_mean^2) = Cm/(1-Cm).
Along a family of runs indexed by X (width, depth, B, D, ...) with eps = eps(X), s = s(X):
- COHERENT (box-coherent): theta_a = Theta(1) (equivalently s = Theta(1), T1). Learned part ~ lr U/eps; K_a = Theta(1/eps).
- DIFFUSIVE: Rr -> 0, equivalently K_a = Theta(1) and s = O(eps) (T1). Learned part ~ lr sqrt(S_u/(2 eps)).
- MEAN-DOMINATED: Rr >= 1 (Cm >= 1/2). Contains COHERENT. The strictly intermediate regime is eps << s << 1 (Rr >> 1 but theta << 1).
- NEUTRAL: Rr = Theta(1): mean and fluctuation of the learned part are of one size (the boundary).
Consistency with the engine texts. `DECAY_FIXED_POINT` ("learned part is a coherent mean step of size U over the memory") is D1 with theta=Theta(1)
at the strong reading, but what its fixed-point rule uses (holding the box) is correct iff R/box is constant along the axis (T5.3),
i.e. iff s and the filter are constant and Rr is large; theta = Theta(1) itself is not needed. `DECAY_EQUILIBRIUM` (K_a = Theta(1)) holds
for diffusive AND for neutral/intermediate regimes along axes with constant eps (K_a = K_fl(1+Rr) there, T2), so it does not
discriminate; it fails only when eps -> 0 along an axis with Rr -> inf, or s = Theta(1) (K = Theta(N)). Also K_a is only bounded below
by 0 (anticorrelated steps), so "K_a = Theta(1)" is an upper statement unless a lower bound is stated.

## 2. Stationary theorem

T1 (PROVED; H1: stationarity, sum|Gamma|<inf, <W_0,u_j> orthogonal in expectation; no linearity needed).
 E W_t = a E W_{t-1} - lr m  =>  E W = -lr m/eps  (exact).
 Var: W - a^t W_0 = -lr sum_{j<t} a^(t-1-j) u_j, so E|.|^2 = lr^2 sum_{p,q<t} a^(p+q) E<u_p,u_q>. As t->inf with <u_p,u_q> = |m|^2 + Gamma(p-q):
 R^2 = lr^2 [ |m|^2/eps^2 + (Gamma(0) + 2 sum_{d>=1} a^d Gamma(d))/(1-a^2) ]       (the sum over p,q of a^(p+q) c(p-q) = (c(0)+2 sum a^d c(d))/(1-a^2)).
 With K_fl := 1 + 2 sum a^d gamma(d): K_a = (1-a^2)R^2/(lr U)^2 = s (1+a)/(1-a) + (1-s) K_fl, exactly (check: C(d) = s + (1-s)gamma(d) into 1+2 sum a^d C(d)).
 Hence theta_a = s + (1-s) theta_fl, theta_fl := (1-a)K_fl/(1+a) in [0,1], and
 Rr = R_mean^2/R_fl^2 = (|m|^2/Gamma(0)) (1+a)/((1-a) K_fl) = r_f/theta_fl, with r_f := |m|^2/Gamma(0) = s/(1-s).
 Plateau form: if C(d) -> C_inf and sum|C(d) - C_inf| < inf then K_a = C_inf (1+a)/(1-a) + 1 + 2 sum a^d (C(d) - C_inf), so
 theta_a -> C_inf as eps -> 0 (dominated convergence), and s = C_inf. And Rr -> 2|m|^2/(eps S_u).   [S_u = Gamma(0) K_fl(a=1)]
 Weak-signal: for r_f << 1, K_a = K_fl (1 + Rr) + O(r_f) with Rr = r_f (1+a)/(eps K_fl).
 Consistency with claim (d): i.i.d. u in {0,2}: m=1, U^2=2, s=1/2, K_fl=1: K_a = (1+a)/(2 eps) + 1/2 = 1/eps. OK (the claim's "K = 1/(1-a)").

T2 (linear steps; PROVED, H2: g_t = mu + xi_t, xi i.i.d. mean 0, cov Sigma/B; H3: u_t = P sum_{k>=0} phi_k g_{t-k} with P frozen and phi summable;
stationary after burn-in; Adam: P = diag(1/(sqrt(v_i)+eps_Adam)) with v settled, see APPROX below).
 Filter gains Phi = sum phi_k, Psi = sum phi_k^2, A(d) = sum_k phi_k phi_{k+d}, rho_d = A(d)/Psi (the engine's momentum-filter autocorrelation).
 m = Phi P mu; Gamma(d) = (tr(P Sigma P^T)/B) A(d); S_u = (tr(P Sigma P^T)/B) Phi^2 (sum_d A(d) = Phi^2).
 Per-step SNR r_1 := |P mu|^2 B / tr(P Sigma P^T) = B/B_P, B_P := tr(P Sigma P^T)/|P mu|^2 (preconditioned simple noise scale; P=I: McCandlish
 B_simple = tr(Sigma)/|G|^2 [mccandlish.md tex:185-194, H ~ I]). Filtered SNR r_f = (Phi^2/Psi) r_1.
 (a) s = r_f/(1+r_f); K_fl = (1/Psi) sum_{k,l} phi_k phi_l a^|k-l| (one-pole phi_k ~ beta^k: K_fl = (1+a beta)/(1-a beta), matching
     `DECAY_EQUILIBRIUM_TANGENT` and claim (d)'s kappa=1; one tap + tail: 1 + 2 kappa a r/(1-a r)). So
     K_a = r_f/(1+r_f) (1+a)/(1-a) + K_fl/(1+r_f).      [exact; SGD: Phi=Psi=1, K_fl=1; EMA/heavy ball: Phi^2/Psi = (1+beta)/(1-beta)]
 (b) Phase boundary, exact constants. Rr = (Phi^2/Psi) (B/B_P) (1+a)/((1-a) K_fl) =: Rr. Mean-dominated iff Rr >= 1 iff r_f >= theta_fl.
     For fixed filter and eps -> 0: K_fl -> Phi^2/Psi (zero-frequency gain), hence Rr -> 2 N_s/B_P, N_s := B/eps (samples in one decay memory).
     This limit is filter-independent for every summable filter (the window sum sees only the filter's DC gain, which multiplies mean
     and noise alike). Box-coherent (theta=Theta(1)) iff s=Theta(1) iff r_f = Theta(1) iff B >~ B_P Psi/Phi^2 (heavy ball/EMA: B >~ B_P (1-beta)/(1+beta)):
     momentum helps box-coherence by averaging (1+beta)/(1-beta) batches, and does NOT help mean-dominance (Rr limit is beta-free).
     Slow memory (1-beta = b eps): K_fl -> 2/((1+b) eps), Rr = 2 (1+b) r_1/(b eps).
 (c) McCandlish. CORRECTED statement (PROVED from (b)): the radius is mean-dominated iff N_s = B/(lr wd) >= B_simple/(1+a) (~ B_simple/2, constant exact at
     eps -> 0); the memory-samples criterion is for mean-dominance only. For SGD exactly: Rr = (1+a) N_s/B_simple. Box-coherence is a per-step statement:
     iff B >= B_simple (B_simple = tr Sigma/|G|^2 separates noise-dominated from deterministic steps). Regime map (SGD, K_fl=1):
        B >> B_simple             : theta ~ 1, learned part ~ lr U/eps, K_a ~ 2/eps
        B_simple eps/2 << B << B_simple : eps << s ~ B/B_simple << 1, mean-dominated, R = lr|m|/eps = sqrt(s) lr U/eps (intermediate)
        B << B_simple eps/2       : diffusive, R = lr U/sqrt(2 eps), K_a ~ 1
     So Malladi/Complete(d)P's "B < B_simple" (`TrainingScale.noise_dominated`) is the per-step statement r_1 << 1, which is compatible
     with a mean-dominated learned part. It does not imply diffusive.
 (APPROX, Adam). Adam settled-v: v_i = mu_i^2 + s_i^2 (s_i^2 = sigma_i^2/B), P_i = 1/sqrt(v_i) (+eps_Adam in the denominator): linear in g, so T2 holds with
 m_i = Phi mu_i/sqrt(v_i), Gamma_i(0) = Psi s_i^2/v_i = Psi/(1+r_i), so r_P = [sum_i r_i/(1+r_i)] / [sum_i 1/(1+r_i)], r_i = B mu_i^2/sigma_i^2 (per-coordinate SNR; mean enters P).
 B_P^Adam = B/r_P -> n/sum_i (mu_i^2/sigma_i^2) as r_i << 1 (the coordinate-whitened simple noise scale; = B_simple for isotropic noise).
 The nonlinearity is only the static saturation r -> r/(1+r) in m, not the temporal structure. Neglected: dependence of v_t on g_t and on past noise
 (relative second-moment error of order (1-beta2)(kappa_4-1)/8 per coordinate, kappa_4 the noise kurtosis; an estimate, not proved).
 Bias correction and eps_Adam are inside P. The sign limit (beta2 -> 0, v = g^2) is section 3.

## 3. Sign family (sign descent, Lion, Adam with v tracking |g|)

H4: per coordinate the sign argument c_t = sum_k phi_k g_{t-k} is Gaussian: noise Gaussian (B large enough for CLT; heavy tails violate), mean Phi mu.
 Lion: c_t = (1-b1) g_t + b1 m_{t-1}, m EMA(b2): phi_0 = 1-b1, phi_k = b1 (1-b2) b2^(k-1); Phi = 1, Psi = (1-b1)^2 + b1^2 (1-b2)/(1+b2). Sign descent: phi = delta_0.
 u = sign(c) so U^2 = 1 exactly. Write r_f = Phi^2 mu^2/(Psi s^2) = (Phi^2/Psi) r_1, x = sqrt(r_f).
T3 (PROVED, H4 + frozen mu_i, s_i per coordinate; Mehler / Hermite expansion).
 (i) m_i = E sign(c) = erf(x/sqrt 2) = erf(sqrt(r_f/2)) (the stated E sign(mu + s z) = erf(mu/(sqrt2 s)), with the filter's effective SNR); s_i = m_i^2.
 (ii) Lag correlation. For (Z,Z') standard normal with correlation rho and f(z) = sign(z+x), Mehler gives E f(Z)f(Z') = sum_n rho^n c_n^2/n!, c_n = E f^(n)(Z).
      f' = 2 delta(z+x) so c_0 = m and c_n = 2(-1)^(n-1) He_(n-1)(x) phi_G(x), phi_G(x) = e^(-x^2/2)/sqrt(2 pi) (He_k(-x) = (-1)^k He_k(x), phi_G^(k) = (-1)^k He_k phi_G).
      Hence C(d) = m^2 + (2 e^(-r_f)/pi) sum_{n>=1} rho_d^n He_(n-1)(sqrt r_f)^2 / n!, rho_d = filter autocorrelation (the engine's rho_d).
      Check x = 0: first term (2/pi) rho_d, the arcsin series' leading term. Check rho_d = 1: sum of c_n^2/n! = E f^2 = 1.
 (iii) Plateau: C_inf = m^2 = erf^2(sqrt(r_f/2)); s = C_inf; theta_a -> m^2 as eps -> 0 (T1); K_a = m^2 (1+a)/(1-a) + 1 + 2 sum a^d (C(d) - m^2).
 (iv) Phase boundary. For i.i.d. sign (beta=0): K_fl = 1, Rr = m^2 (1+a)/(eps (1-m^2)). Weak signal: m^2 = (2/pi)(r_1 - r_1^2/3 + ...), so mean-dominated iff
      r_1 >~ pi eps/(2(1+a)) (-> pi eps/4): the sign update is (2/pi) as efficient as a linear one at weak signal. Box-coherent iff r_1 = Theta(1);
      saturation (1-m^2 ~ 2 erfc(sqrt(r_1/2))) is exponentially small, so mean dominates for any eps once r_1 >~ 2 ln(1/eps).
      With momentum, eps -> 0: Rr -> 2 m^2/(eps S_u), S_u = (2 e^(-r_f)/pi) sum_{n>=1} He_(n-1)^2 S_n/n!, S_n = sum_{d in Z} rho_d^n, S_1 = Phi^2/Psi.
 (v) Layer average. If mu_i are N(0, sigma_mu^2) ACROSS coordinates (H5; fixed in time) then the coordinate-average C(d) is exactly (2/pi) arcsin(rho_tot(d)),
      rho_tot(d) = (r_f + rho_d)/(1 + r_f), r_f = Phi^2 sigma_mu^2/(Psi s^2): the engine's Mehler map f = (2/pi) arcsin applied to the filter autocorrelation PLUS a
      lag-independent mean share (the engine docstring's "a mean adds a lag-independent rho_d" is exactly this, with the filtered SNR). Plateau C_inf = (2/pi) arcsin(r_f/(1+r_f)).
      General f: K_a = 1 + 2 sum a^d f(rho_tot(d)), plateau f(r_f/(1+r_f)).
 Where the engine's zero-mean formula (`decay_correlation_factor`, f(rho_d)) fails:
  (1) it sets C_inf = 0, hence K_a = K_fl = Theta(1): wrong by the additive term C_inf (1+a)/(1-a), which is >> K_fl as soon as C_inf >> eps (the whole intermediate regime).
      To first order in r_f the mean adds f'(0) r_f (1+a)/(1-a) (f'(0) = 2/pi sign, 1 linear), exactly the plateau.
  (2) with deterministic mu_i, (ii) differs from (v) at O(r_f^2): (2/pi)(r_f - r_f^2/3) vs (2/pi)(r_f - r_f^2). At large r_f 1 - (2/pi)arcsin(rho_tot) ~ (2/pi) sqrt(2/(1+r_f)) decays
      polynomially against the exponential approach 1 - erf^2 of (iii): the arcsin law over-predicts fluctuation for sparse/heavy-tailed signal (mu_i not Gaussian across coordinates).
  (3) the map takes unit-variance Gaussian pairs: for Adam the preconditioner contains the mean (v = mu^2 + s^2), changing the amplitude as in T2 APPROX.
 Hypotheses H4 (Gaussian noise), H5 (Gaussian signal across coordinates, v) are not checked by the engine.

## 4. Nonstationary drift

T4.1 (general, PROVED; H1' only: E<W_0,u_j> = 0). With C(s,t) := E<u_s,u_t> (non-Toeplitz), age indices p,q:
  R_T^2 := E|W_T - a^T W_0|^2 = lr^2 sum_{p,q=0}^{T-1} a^(p+q) C(T-1-p, T-1-q);   K_a(T) := (1-a^2) R_T^2 / (lr^2 Ubar_T^2), Ubar_T^2 = (1-a^2) sum_p a^(2p) E|u_{T-1-p}|^2.
  Split C(s,t) = <m_s,m_t> + Gamma(s,t), m_t = E u_t. Coherent part R_coh^2 = lr^2 |sum_p a^p m_{T-1-p}|^2; E W_T = -lr sum a^p m_{T-1-p} exactly.
  Toeplitz case recovers T1. Stationary statements are not implied by slow lr schedules (eps(t) varying): the same formula holds with a^p -> prod of a's.
T4.2 (cap by the drift time; PROVED bound + exact exponential case). Let |m_t| = M with correlation rho_m(d) = <m_s,m_{s+d}>/M^2 (stationary). The coherent
  part is R_coh^2 = lr^2 M^2 K_m/(1-a^2), K_m = 1 + 2 sum a^d rho_m(d). Since a^d <= 1: K_m <= min((1+a)/(1-a), 1 + 2 sum|rho_m(d)|) = min(2N, 2 tau_int) up to O(1), tau_int the integrated
  drift correlation time. For rho_m(d) = e^(-d/tau): K_m = (1 + a e^(-1/tau))/(1 - a e^(-1/tau)) ~ 2/(eps + 1/tau) in [min(N,tau), 2 min(N,tau)].
  So the coherent sum is ~ min(N, tau_mu), and R_coh = lr M N / sqrt(1 + N/tau_mu): for tau_mu << N a drifting mean adds like noise (random walk of
  lr M tau_mu steps), R_coh ~ lr M sqrt(N tau_mu). A mean that decorrelates faster than the decay memory is DIFFUSIVE regardless of its size: "coherent"
  needs tau_mu >~ N, a statement about training dynamics, not about SNR. (T1's m is the stationary mean; if m_t drifts, T1 does not apply and the cap does.)
T4.3 (OU/quadratic model; PROVED exactly, then APPROX for Adam). H6: loss 1/2 (W-W*)^T H (W-W*), eigenmode k with curvature h, SGD with noise xi_t i.i.d. variance s^2 = sigma^2/B per
  mode, coupled/decoupled decay lambda = wd (so W_{t+1} = W_t - lr[h(W_t - w*) + xi_t] - lr lambda W_t), chi = lr (h+lambda) << 1, q = 1-chi.
  Stationary mean wbar = h w*/(h+lambda) (ridge point); y_t = W_t - wbar: y_{t+1} = q y_t - lr xi_t, V = Var y = lr^2 s^2/(1-q^2) ~ lr s^2/(2(h+lambda)).
  Update u_t = h(W_t - w*) + xi_t = m + h y_t + xi_t with m = h(wbar - w*) = -lambda wbar (the balance E W = -lr m/eps of T1). Gamma(0) = s^2 + h^2 V,
  Gamma(d) = h^2 q^d V - h lr q^(d-1) s^2 (d>=1; E[xi_t y_{t+d}] = -lr q^(d-1) s^2). Summing: Gamma(0) + 2 sum a^d Gamma(d) = s^2 lambda/(h+lambda) (to leading order in chi, eps),
  so the fluctuation is anticorrelated (restoring force cancels noise at low frequency) and R_fl^2 = lr^2 s^2 lambda/((h+lambda) 2 lr lambda) = lr s^2/(2(h+lambda)) = V. OK (matches Var y directly).
  Result: coherent part = wbar (ridge solution), diffusive part = y (noise ball). Criterion:
     Rr_k = wbar_k^2 / V_k = 2 B (h_k + lambda) wbar_k^2 / (lr sigma_k^2) = 2 B h_k^2 w*_k^2 / (lr sigma_k^2 (h_k + lambda)).
  Mean-dominated mode iff the equilibrium displacement exceeds the SGD noise ball. For lambda << h it is lambda-free (2 B h w*^2/(lr sigma^2)); for lambda >> h it falls like 1/lambda
  (decay shrinks wbar and widens nothing). In terms of the mean gradient at equilibrium mu_eq = -lambda wbar (r_1 = B lambda^2 wbar^2/sigma^2): Rr = r_1 (1+a)/(eps K_fl) with K_fl = lambda/(h+lambda).
  Consequence ("B_simple grows during training"): at W = 0 the gradient is -h w* and r_1(0) = B h^2 w*^2/sigma^2; at equilibrium r_1 = r_1(0) (lambda/(h+lambda))^2: a base SNR read from
  early gradients overestimates the equilibrium one by ((h+lambda)/lambda)^2 for h >> lambda. B_simple is not a constant over the run (McCandlish: varies "substantially during training").
  APPROX (Adam): linearise with frozen P: replace lr -> lr P, H -> P H, Sigma -> P Sigma P in modes of PH; v depends on the state, so P is only approximately frozen.
  Anchor to the engine's finding (findings_log 1812-1830, per audit.md): "measured coherent part lr |mean u|/(lr wd) matches the radius within 10%" is exactly E W = -lr m/eps; the
  label-noise exponent -0.40 (not -1/2) is Rr between 0 and inf mixing the two radius laws.
T4.4 (DMFT). dmft.md [D:1766-1773]: d/dt W^l = gamma0 N^(..) sum_mu Delta_mu g_mu^{l+1} phi_mu^{l T} (gradient flow on P samples); hence the Frobenius inner product of the updates at times t and s
  (PROVED, algebra) is N^2 sum_{mu,alpha} Delta_mu(t) Delta_alpha(s) G_{mu alpha}(t,s) Phi_{mu alpha}(t,s) with the two-time kernels Phi, G ([D:267]) that are order
  parameters of the limit, so C(s,t) (normalised) is a deterministic functional of the DMFT solution for full-batch GD; weight decay enters as e^(-lambda(t-s)) ([D:1423,1433-1435]) = our a^p, so K_a(T) is the
  decay-weighted double integral of Delta Delta G Phi. For one-pass SGD the TP substitution table ([D:1791-1793, 1800-1802]) gives the same objects with E[Z^{x_s} Z^{x_t}], E[Z^{dh_s} Z^{dh_t}].
  Implications (APPROX/CONJ): (1) in muP the limit exists, so theta, Rr and the drift time tau_mu are Theta(1) in n wherever the kernels are nondegenerate: coherence is width-invariant at leading order
  (derived from existence of the limit, not checked here); (2) their VALUES need the solution of the self-consistent equations for a specified data law and loss (dmft.md alg:MC_DMFT [D:688-715]),
  not graph + optimizer descriptors; (3) they depend on the training trajectory through Delta(t), so the stationary theorem T1-T3 is a leading-order model valid only where tau_mu >~ N is separately known.
  Nothing here was checked against `tensor_engine/tp/`; whether `tp/` can read C(s,t) is an open check.

## 5. Axes

Setup for T5. Along a family X: eps = eps(X); per-step SNR r_1(X) = B/B_P; fixed filter (FIXED/HYBRID class: beta1 fixed) or slow filter (1-beta1 = b eps, SLOW class).
T5.1 (iso-horizon; PROVED from the stated scalings). Engine family (`ISO_HORIZON`, `TrainingScale.noise_dominated`, audit §2): A(B,D) = A_0 (D/D_0)^(-1/2) independent of B, step noise
  sigma_step = sigma B^(-1/2), eps = eps_0 (B/D)/(B_0/D_0) (c = eps D/B fixed). Then r_1 = A^2 B/sigma^2 = r_1(0) (B/D)/(B_0/D_0) and r_1/eps is invariant.
  Fixed beta: Rr -> 2 r_1/eps limit (T2b) invariant, and s ~ r_f = (Phi^2/Psi) r_1 ~ eps falls (the family sits on the line s ~ eps: K_a = K_fl (1+Rr) = Theta(1) with an invariant constant).
  Slow memory: Rr = 2(1+b) r_1/(b eps) invariant, s = r_f/(1+r_f) with r_f = 2 r_1/(b eps) invariant (box coherence is invariant too).
  MoE expert at exposure x = k/N_e: B_e = B x, D_e = D x, A_e read at D_e (`sde.py`: exposure scales both), so r_1 = B_e A_e^2/sigma^2 = B/D and eps are x-independent: Rr invariant.
  Consequence: R_mean and R_fluct scale identically along the family (R_fl/R_mean = Rr^(-1/2)), so the batch/duration/exposure decay factors are the same in every regime. The regime enters only the
  base constant 1+Rr in K_a. Hypotheses: the ISO_HORIZON premise itself and A/sigma read per the same parameter; off the family (NO_ISO_HORIZON_FAMILY) nothing is claimed. Also a plain
  routing-count noise term (extra variance a(1-a) gbar^2/B per expert for Bernoulli routing, APPROX) is not in the family.
  Caveat on the engine's convention: `mean_noise_ratio = 0.5` is A/sigma "where every scaled axis equals 1 (absolute units)", so B_simple = (sigma/A)^2 per entry in absolute units; r_1 needs B in samples,
  i.e. the unit of B must be declared; the engine cannot get Rr from it.
T5.2 (width, share-1 groups; APPROX, H_TP). eps ~ n^0. Per-entry mean E[dh_i x_j] and per-sample fluctuation of dh_i x_j both scale as the same power of n in the TP limit (dh = Theta(1/n) readout-scaled,
  x = Theta(1) for SGD; Adam normalises the pair, leaving the ratio), so r_1 = Theta(1) per entry for hidden, input and output weights for SGD and Adam ALIKE, UNLESS the limiting mean vanishes
  at leading order (signal-free: random labels, label-noise floor; then r_1 ~ n^(-kappa)). Layer-level B_P is a ratio of two Frobenius sums with the same n-scaling. Then Rr, K_a = K_fl(1+Rr) are n-invariant, so
  DECAY_EQUILIBRIUM's K_a = Theta(1) along width holds in either regime (D1/D2 matter only through constants). Mean gradient is low-rank (rank <= P samples) while per-step noise spans the same span for a finite training set and
  new directions online: irrelevant for K_a (a per-coordinate sum) but decisive for Muon (H2). Embedding rows (rarely seen), see section 7.
T5.3 (depth; PROVED under H_inv). Residual block, multiplier L^(-alpha), step share X^(-rho) (X = L, rho = 1-alpha).
  H_inv: r_1 (hence r_f at fixed filter) is depth-independent: the multiplier scales mean and noise of a block gradient entry by the same factor and Adam divides it out; in the alpha=1
  continuum limit each block is a time-slice of an adjoint-times-activation product with unchanged mean/noise statistics (APPROX; not derived, the engine itself says P_noise/B is "not derived along width and depth").
  Fixed beta1. Stationary (T >> N at every size). Drift time tau_mu >= N at every size (else cap, T4.2).
  Horizon reading: eps fixed, so theta, s, K_a, Rr fixed: R = sqrt(theta) lr U/eps ~ X^(-rho) in either regime (self-consistent, status = base property).
  Fixed-point reading: eps_X = eps_0 X^(-rho), box lr U/eps held. Then s_X = s_0 (H_inv), theta_fl(eps) is increasing in eps (d/da of ln[(1-a)(1+a b)/((1+a)(1-a b))] = -2/(1-a^2) + 2b/(1-a^2 b^2) < 0, because
  1 - a^2 b^2 - b(1-a^2) = (1-b)(1+a^2 b) > 0), so theta_fl(X) <= theta_fl(0). With theta = s + (1-s) theta_fl:
       R_X^2/R_0^2 = theta_X/theta_0 in [s/theta_0, 1] = [Rr_0/(1+Rr_0), 1].
  So R_X/R_0 lies in [sqrt(Rr_0/(1+Rr_0)), 1] and falls monotonically to sqrt(s) box = sqrt(Cm_0) R_0 as X grows. It stays within the factor (1+1/Rr_0)^(-1/2) of the base iff the BASE is mean-dominated
  (Rr_0 >> 1), whatever s is (s << 1 allowed). For a diffusive base (Rr_0 << 1) the held box shrinks R by about sqrt(Rr_0): the diffusive part falls as X^(-rho/2) while the box is held (the
  `DECAY_FIXED_POINT` sentence "falls as step_share^(1/2)"), so the reading does not hold R there.
  Corollary: for a diffusive base, holding R instead needs eps ~ X^(-2 rho) (radius law eps = (lr U)^2 K/(2 R^2)); in general the wd that holds radius R is the positive root of
  eps^2 - zeta (1-s) K_fl eps/2 - zeta s = 0, zeta = (lr U/R)^2 (from 1/zeta = s/eps^2 + (1-s) K_fl/(2 eps)): exponent rho when mean-dominated, 2 rho when diffusive, crossing in between.
  Slow memory (SLOW class): r_f ~ 1/eps grows as eps falls, s drifts to 1: R_X = sqrt(theta_X) box grows; the fixed-point reading's box is then not constant. It needs fixed beta (or Phi^2/Psi constant).
  Range: N_X = N_0 X^rho grows toward T (c_X = c_0 X^(-rho)); the engine's `holds_at` margin checks the box against the remnant but not drift tau_mu >= N_X; T >> N is H of T1.
T5.4 (self-consistency answer). Coherence at the base persists to larger sizes in the fixed-point reading IF H_inv and tau_mu >= N_X hold: Rr_X = Rr_0 X^rho (grows). It fails if the base is not
  mean-dominated (the reading then raises R's mean part against a diffusive base), if r_1 falls along depth, or if tau_mu < N_X.

## 6. Decidability and draft premises

Derivable from graph + descriptors + existing inputs (PROVED here, ready for a claim): T1 identity (E W = -lr E u/eps, K_a = s(1+a)/(1-a) + (1-s)K_fl); the plateau reading of C(d); K_fl and Rr from the
optimizer's momentum filter (`Filter`: Phi, Psi, rho_d, S_n) and correlation map f (f'(0), plateau f(r_f/(1+r_f)) under H5, or the exact sign map T3(ii)); T5.1 (batch/duration/exposure
regime-independence on the family); T5.3 (horizon always self-consistent; fixed point iff Rr_0 >= threshold, monotone in X so the check is at the base). Needing a base number: r_1 = B/B_P per group, an O(1) base constant
of the same kind as the base lr (a user measurement from the small run; the engine consumes and transfers it, never estimates it). Must stay Stated: H_inv (depth/width/expert invariance of r_1),
tau_mu >= N_X (drift cap), Gaussian noise (H4), Gaussian signal (H5) or the fixed-mu_i law, frozen P, T >> N.
API consequence: `DecayRun.coherent: bool` becomes `DecayRun.snr` (per group base B/B_P, plus the unit of B); the engine computes Rr_0 and the reading's validity factor (1+1/Rr_0)^(-1/2) instead of a bool.

Draft premise 1 (replaces the bool; engine style):
  DECAY_COHERENCE. "The fixed-point reading holds because a group's learned part is dominated by its stationary mean displacement lr E[u]/(lr wd), not by fluctuation: with a = 1 - lr wd, N_s = B / (lr wd)
  the samples one decay memory spans, and B_P = tr(P Sigma P^T)/|P mu|^2 the group's preconditioned simple noise scale (B_simple for a linear step) at the base run's stationary state, the base ratio
  Rr_0 = 2 N_s Phi^2 / (B_P Psi K_fl) (-> 2 N_s / B_P) is at least the declared margin, and this ratio does not fall at any transferred size (the engine derives its invariance along batch, duration and exposure
  on the iso-horizon family and its growth as lr wd falls along an axis; invariance of B/B_P along width and depth is not derived). The mean displacement is lr E[u]/(lr wd) exactly; the premise concerns only
  the size of the fluctuation about it. B_P is read at the equilibrium state, where the mean gradient is lambda E W, not at initialisation."
Draft premise 2 (drift):
  DECAY_DRIFT_TIME. "The group's mean update changes over the run with correlation time tau_mu >= 1/(lr wd) at every size the fixed-point reading is used; a shorter tau_mu adds lr E[u] sqrt(tau_mu / (lr wd)) of
  random-walk size instead of lr E[u]/(lr wd) (`decay coherence drift cap`). Not derived: tau_mu is an order parameter of the training dynamics (the two-time kernel of the infinite-width limit)."
Draft premise 3 (noise law): "Per-step gradient noise is stationary, Gaussian and independent across steps; sign-like steps use the exact Hermite correlation map for a fixed per-coordinate mean or the arcsin map
  for a mean Gaussian across coordinates."

## 7. Counterexamples

(a) Label-noise / loss floor. As the model approaches its floor the equilibrium mean gradient is lambda E W (T4.3), r_1 -> B lambda^2 wbar^2/sigma^2: tiny at late times, though r_1(0) at the first steps is large.
    `coherent=True` read from early gradients overstates Rr at the stationary state by ((h+lambda)/lambda)^2. A wider net reaches the floor sooner, so the error grows with width. Engine data: the c=10 label-noise task (findings_log 1786-1810) is
    "optimum was not depth-free", consistent with a diffusive/neutral regime. Rr = 2 B (h+lambda) wbar^2/(lr sigma^2) is the check, not a graph property.
(b) Pre-norm gains / shared scalars. A gain's gradient sums over all B S tokens in the step (not B), so r_1 is much larger than a matrix entry's (high Rr), but its curvature h is large: relaxation 1/(lr h) << N, the update's mean is
    tied to the equilibrium (m = -lambda wbar), and `coherent=True` with U = the whole update ignores that s = (lambda wbar)^2/U^2 may be << 1. Whether the gain is mean-dominated needs the OU criterion Rr_k, not the share alone.
(c) Rarely-seen embedding / unembedding rows (token frequency p, B tokens per step). Step event probability q = 1-(1-p)^B ~ Bp: u = c 1[event]: s = q, Rr = (1+a) q/eps ~ 2 (visits per decay memory) (exact for i.i.d. events: K_a = q(1+a)/eps + 1 - q).
    Rows with fewer than ~1/2 expected visits per window are DIFFUSIVE/shot-noise at every size; Rr changes along vocabulary, data and exposure axes (p moves), so `coherent=True` is wrong for them and the group has no single regime.
(d) MoE experts. Exposure x = k/N_e at fixed per-token mean gradient (not the engine's family): r_1 ~ x B A^2/sigma^2 falls with N_e while eps is held: Rr ~ x, a base-mean-dominated dense run becomes diffusive at many experts;
    plus the Bernoulli routing count noise adds variance a(1-a) gbar^2/B so r_1 <= x B/(1-x) saturates. Invariance (T5.1) requires the engine's exposure scaling of A.
(e) Large vs small batch. Large B (B > B_simple): s = Theta(1), K_a = Theta(1/eps): the `noise_dominated` premise and the SDE batch rule are off (Malladi/Complete(d)P: fails at large B), while `coherent=True` is right. Small B with
    B << B_simple eps/2: `coherent=True` wrong (diffusive). The pair (`noise_dominated`, `coherent=True`) is consistent only as mean-dominated (Rr >= 1), NOT as box-coherent (r_f ~ 1): the box lr U/eps then overstates R by 1/sqrt(s);
    exponents are right if s is constant along depth.
(f) Long training, shrinking mean gradient: along the iso-horizon family it is compensated (A ~ D^(-1/2), eps ~ B/D); within one run at fixed eps the mean falls with the loss (late tail), Rr drifts to 0 and tau_mu < N when the loss
    plateaus slowly: `coherent=True` at the base's horizon can be wrong for the tail. A cosine decay to 10% makes eps(t) vary; the T1 plateau argument needs an eps(t)-weighted version (T4.1).
(g) `coherent=False` wrong: B >~ B_simple regimes (full-batch or very large B, s = Theta(1)); signal-dominated first steps (before equilibrium, B_simple small); sign/Lion at strong SNR (1 - m^2 exponentially small: mean dominates even at tiny eps);
    slow-memory classes (1-beta ~ eps) with large averaging gain (Rr = 2 (1+b) r_1/(b eps), b small).
(h) Width at fixed alignment fails if the leading-order mean vanishes (T5.2): then r_1 ~ n^(-kappa) and Rr falls with n: coherent at base, diffusive in the limit.
(i) Failure of the decomposition itself: u not summable (long-memory noise, S_u infinite) or tau_mu infinite; heavy-tailed noise breaks H4 (sign map).

## 8. Gaps (candid)

- r_1 invariance in width and depth (H_TP, H_inv) is a scaling-heuristic from the TP limit, not proved; T5.1 is proved only from the engine's stated iso-horizon scalings.
- Adam: frozen-P treatment is an approximation; the interaction between v_t and u_t (and between eps_Adam, bias correction and the noise) is estimated, not proved. Muon / matrix-level coherence is H2's.
- T4.3 is exact only for a quadratic with constant isotropic-per-mode noise; real Sigma depends on W and the loss floor. T4.2 gives the cap, not the drift time.
- DMFT claim T4.4 about computability is an implication of kernels being order parameters, unchecked against `tp/`.
- The definition of mean-dominated depends on the layer's R^2 = sum over coordinates, so mixed regimes within a group (rare/frequent rows, T7c) are averaged: the group-level Rr hides a distribution of per-coordinate Rr_i.
- No experiment was run; checks were by hand against claim (d)'s examples only.

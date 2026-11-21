# LIMIT.md — the infinite-width limit object and the Gram of block writes (sign / Adam, pre-norm residual MLP stack)

> ERRATUM (after referee, see ../referee/REFEREE.md M1 and the main answer 3.5): the statements in 2.4 ("any T") and
> 6.1 that noise parts are orthogonal to every other block's drift hold at T = 1 only. For T >= 2 a normed read
> feeds every block's noise into the later backward vectors; noise-drift orthogonality then holds only where
> c = Theta(1/L) and is otherwise a premise. Noise-noise orthogonality stands.


Scripts (numpy only, same directory): `limit_t1.py` (finite-n simulation vs limit recursion), `asym.py` (closed forms,
small-lr quadrature, variance-reduced recursion), `volterra.py` (alpha = 1/2 depth continuum), `ode1.py` (alpha = 1).

## 0. Labels, model, conventions

Labels.
- PROVED*  = a consequence of the NE(x)OR^T Master Theorem (TP IVb Thm 2.6.10, `docs/papers/tp4b.md` 5.3; nonlinear
  outer products Def 4.2.12, ibid. 2.2) for pseudo-Lipschitz phi' and update function Q (smoothed sign, or Adam with
  eps > 0, smooth phi), followed by the eps -> 0 / phi -> ReLU limit OF THE LIMIT OBJECT (dominated convergence; every
  sign argument below is atomless except the structural zero of ReLU, where sign(0) = 0 is used consistently).
  What is NOT proved is the exchange of that limit with n -> infinity for exact sign and exact ReLU (TP IVb
  Assumption 2.3.2 excludes both; Remark 2.8.4 expects it). So PROVED* = proved for the smoothed model, formula for
  sign/ReLU = its limit, exchange OPEN, and checked here by finite-n Monte Carlo (section 9).
- PROVED   = elementary, proof given, no TP needed (or exact at finite n).
- HEURISTIC = derivation at Tensor Programs VI Appendix F level (depth continuum, T >= 2 structure).
- OPEN.

Model. Width n, depth L. h_1 = embedding of the input, coordinates iid N(0, q0), frozen (remark 2.6 for a trained
embedding). For l = 1..L:
  v_l = h_l / s_l, s_l = rms(h_l);  z_l = W1_l v_l;  g_l = W2_l phi(z_l);  h_{l+1} = h_l + c g_l;  U_l := c g_l.
W1_l, W2_l have iid N(0, sigma1^2/n), N(0, sigma2^2/n) entries, phi = ReLU (general phi: replace the Gaussian
integrals). Output f = (1/n) r . N(h_{L+1}), r iid with E r^2 = R, independent of everything (f_0 -> 0; TP IVb
Assumption 3.1.1), frozen in sections 1-6. chi_b = l'(f, y_b); s_b = sign(chi_b).
Scaled backward vector delta_l := n df/dh_l:
  delta_{L+1} = (r - v <v, r>)/s_{L+1},   delta_l = delta_{l+1} + (c/s_l)(I - v_l v_l^T/n) W1_l^T b_l,
  b_l := phi'(z_l) . W2_l^T delta_{l+1}   (so dL/dz_l = chi c b_l / n).
<x, y> := lim x.y/n. Sign step (B = 1), per entry lr eta/n:
  dW2_l = -(eta2/n) s sign(delta_{l+1}) (x) sign(phi(z_l)),   dW1_l = -(eta1/n) s sign(b_l) (x) sign(v_l).
The positive factor c never enters a sign (C3, section 5). gamma^2 := sigma2^2 E phi(z)^2 = sigma1^2 sigma2^2 / 2.
Time 0 = init, time t = after t steps. "Probe" = the input on which the writes are read.

TP calculus used (Z^x = the coordinate random variable of x): for W with N(0, sigma^2/n) entries
  Z^{W y} = Zhat^{W y} + Zdot^{W y},   Zhat Gaussian with Cov(Zhat^{Wy}, Zhat^{Wy'}) = sigma^2 <y, y'>, independent
  of every Zhat of another matrix and of every Zhat^{W^T .};
  Zdot^{W y} = sum over backward vectors w (with W^T w in the program) of Z^w * [Pi^{-1} E(Zhat^{W^T .} Z^y)]_w,
  Pi_{ww'} = <w, w'> (Stein's lemma form: valid for non-smooth dependence, one w: Zdot = Z^w E[Zhat^{W^T w} Z^y]/<w,w>).
This is exactly the adjunction <W y, w> = <y, W^T w> (TP IVb Lemma 4.8.3).

## 1. Initialization (time 0)

1.1 PROVED* (standard; gradient independence holds exactly here because r is independent, mean zero, and f_0 -> 0):
all Zdot terms vanish at time 0. Hence, for one input,
  Z^{h_l} = Z^{h_1} + c sum_{k<l} ghat^0_k,  ghat^0_k iid N(0, gamma^2) (variance is depth-independent BECAUSE of the
  norm: z_k ~ N(0, sigma1^2) at every block),
  q_l := E h_l^2 = q0 + (l-1) c^2 gamma^2          (exact at every finite L).
  Z^{delta_l} = Z^{delta_{l+1}} + (c/s_l) betahat_l,  betahat_l = Zhat^{W1_l^T b_l} ~ N(0, sigma1^2 E b_l^2), fresh;
  p_l := E delta_l^2 = p_{l+1}(1 + c^2 gamma'^2/q_l), gamma'^2 = sigma1^2 sigma2^2 E phi'^2.
  ReLU: gamma' = gamma, so p_l q_l = R for all l (p_l = R/q_l), exactly.
1.2 PROVED*. delta has independent increments downward in depth, so for l <= l'
  E[delta_l delta_l'] = p_l',   cos(delta_l, delta_l') = sqrt(p_l'/p_l) = sqrt(q_l/q_l') =: r_{ll'}.
  c = c0 L^-1/2:  q(tau) = q0 + c0^2 gamma^2 tau (tau = l/L), r(tau,tau') = sqrt(q(min)/q(max)); with
  a := c0^2 gamma^2/q0 (init branch energy over embedding energy = squared init makeup), r = sqrt((1+a min)/(1+a max)).
  c = c0/L:  q -> q0, r -> 1, with 1 - r = O(a|tau-tau'|/L).
  So C8's "delta is a diffusion in tau at alpha = 1/2, cosine decays with |tau - tau'|" is exact, in closed form.
1.3 PROVED*. Two inputs x, x' (equal q0), rho_l = cos(h_l(x), h_l(x')):
  q_{l+1} rho_{l+1} = q_l rho_l + c^2 gamma^2 khat(rho_l),  khat(rho) = (sqrt(1-rho^2) + (pi - arccos rho) rho)/pi,
  continuum: q rho' = c0^2 gamma^2 (khat(rho) - rho) >= 0 (rho increases with depth; rho = 1 fixed).
  Backward: Pi_l(x,x') := E delta_l(x) delta_l(x') = Pi_{l+1}(x,x') (1 + c^2 sigma1^2 sigma2^2 k0(rho_l)/(s_l s_l')),
  k0(rho) = E phi'(z)phi'(z') = 1/4 + arcsin(rho)/(2 pi)  (the W1^T-image covariance is sigma1^2 <b, b'>, and
  <b, b'> = k0 sigma2^2 Pi_{l+1}). Independent increments again: E delta_l(x) delta_l'(x') = Pi_{max(l,l')}(x,x').

## 2. One sign step, B = 1, probe = the training input: the exact limit

2.1 PROVED*. Define on the time-1 stream H_l := Z^{h_l^1}, S_l^2 = E H_l^2, V_l = H_l/S_l, and
  omega_l := E[V_l^0 V_l],  theta_l := <sign(v_l^0), v_l^1> = sqrt(2/pi) omega_l,
  zeta_l := Zhat^{W1_l v_l^0} ~ N(0, sigma1^2),  uhat_l := Zhat^{W2_l^T delta_{l+1}} ~ N(0, sigma2^2 p_{l+1}),
  b_l = 1{zeta_l > 0} uhat_l,  (zeta_l, Zhat1_l) ~ N(0, sigma1^2 [[1, omega_l],[omega_l, 1]]) independent of uhat_l.
Then
  (i)  Z^{W1_l(0) v_l^1} = Zhat1_l + mu_l b_l,
       mu_l = E[betahat_l V_l]/E[b_l^2] = (c^2 sigma1^2/(S_l s_l)) sum_{k<l} [ nu_k - eta2 s kappa_k sqrt(2/(pi p_{k+1})) ];
  (ii) z_l^1 = Zhat1_l + 1{zeta_l>0} ( mu_l uhat_l - eta1 s theta_l sign(uhat_l) );
  (iii) Z^{g_l^1} = ghat^1_l + D_l,   D_l := nu_l delta_{l+1}^0 - eta2 s kappa_l sign(delta_{l+1}^0),
       nu_l = E[uhat_l phi(z_l^1)]/p_{l+1},   kappa_l = E[1{zeta_l>0} phi(z_l^1)],
       ghat^1_l ~ N(0, sigma2^2 E phi(z_l^1)^2), Cov(ghat^1_l, ghat^0_l) = sigma2^2 E[phi(zeta_l) phi(z_l^1)];
  (iv) H_{l+1} = H_l + c (ghat^1_l + D_l);  omega_l = (q0 + c^2 sum_{k<l} Cov(ghat^1_k, ghat^0_k))/(S_l s_l).
Proof. (i): the only W1_l^T-image is W1_l^T b_l; the lower blocks wrote D_k, k < l, functions of delta_{k+1}^0, and
delta_{k+1}^0 contains (c/s_l) betahat_l for every k < l; E[betahat_l delta_{k+1}] = (c/s_l) sigma1^2 E b_l^2 and
E[betahat_l sign(delta_{k+1})] = that times sqrt(2/(pi p_{k+1})). (ii): dW1_l v^1 = -eta1 s sign(b_l) theta_l, and
theta_l = sqrt(2/pi) omega_l because V^0 is Gaussian and V^1 = (jointly Gaussian part) + (drift, independent of V^0,
odd). (iii): dW2_l phi(z^1) = -eta2 s sign(delta_{l+1}) <1{z^0>0}, phi(z^1)>; the only W2_l^T-image is
W2_l^T delta_{l+1}^0, giving Zdot = delta_{l+1} E[uhat_l phi(z_l^1)]/p_{l+1}. QED.
The recursion (i)-(iv) is closed and deterministic; `limit_t1.particles` evaluates it by sampling the Z's.

2.2 PROVED*. THE GRAM. ghat^1_l is independent of every delta and of ghat^1_l' (l' != l). Therefore, for l != l',
  G_{ll'} := <U_l, U_l'> = c^2 E[D_l D_l'],   G_{ll} = c^2 (sigma2^2 E phi(z_l^1)^2 + E D_l^2),
and with (X, Y) = (delta_{l+1}, delta_{l'+1}) Gaussian, correlation r = r_{l+1,l'+1} (1.2):
  E[D_l D_l'] = nu_l nu_l' r sqrt(p p') - eta2 s sqrt(2/pi) r (nu_l kappa_l' sqrt(p) + nu_l' kappa_l sqrt(p'))
                + eta2^2 kappa_l kappa_l' (2/pi) arcsin r,          p = p_{l+1}, p' = p_{l'+1}.
The exact noise/drift form: U_l = c(noise_l + drift_l), noises mutually orthogonal and orthogonal to all drifts,
  rho_1 = sum_{l != l'} E[D_l D_l'] / ((L-1) sum_l (sigma2^2 E phi(z_l^1)^2 + E D_l^2)).
This is "Model I" of P162 (rho = tau^2 r/(a0^2 + tau^2)) EXACTLY, with
  a0^2 = mean_l sigma2^2 E phi(z_l^1)^2  (private energy; = gamma^2 up to the O(eta) change of z's law),
  tau^2 = mean_l E D_l^2  (drift energy),   r = sum_{l != l'} E[D_l D_l'] / ((L-1) sum_l E D_l^2)  (drift Gram ratio),
and NO neglected cross term: in the hat/dot split the cross Gram is identically zero off the diagonal.
R (readout scale) and s (the sign of the loss derivative) cancel: no data-law or loss dependence at T = 1, B = 1,
probe = train, beyond q0.

2.3 PROVED*. The user's split U_l = c(xi_l + a_l), xi_l := W2_l(0) phi(W1_l(0) v_l^1), is NOT the noise/drift split:
  xi_l  = ghat^xi_l + nu^xi_l delta_{l+1}^0,   nu^xi_l = E[uhat_l phi(Zhat1_l + mu_l b_l)]/p_{l+1}
          (= k0(omega_l) sigma2^2 mu_l to first order in mu),
  a_l   = own_l + local_l,  own_l = -eta2 s kappa_l sign(delta_{l+1}^0),
          local_l = W2_l(0)[phi(z_l^1) - phi(W1_l(0) v_l^1)] = ghat^loc_l + (nu_l - nu^xi_l) delta_{l+1}^0.
Off the diagonal (l != l', either order):
  (a) <xi_l, xi_l'> = c^-2 G^xx = nu^xi_l nu^xi_l' E[delta_{l+1} delta_{l'+1}]            != 0 when l, l' >= 2;
  (b) <xi_l, a_l'>  = nu^xi_l ( (nu_l' - nu^xi_l') E[delta_{l+1} delta_{l'+1}]
                                - eta2 s kappa_l' sqrt(2/pi) E[delta_{l+1} delta_{l'+1}]/sqrt(p_{l'+1}) )  != 0, l >= 2;
  (c) <a_l, a_l'>   = the remaining terms of 2.2 (own-own = eta2^2 kappa kappa' (2/pi) arcsin r, etc.).
nu^xi_1 = 0 (frozen embedding), so pairs with xi_1 vanish; every other block of the Gram is nonzero already at T = 1,
for l' > l and for l' < l alike. Mechanism (the one suspected in the task): delta_{k+1}, k < l, contains
c W1_l^T b_l; the lower blocks write along sign(delta_{k+1}); W1_l(0) reads that back as mu_l b_l (a descent
direction for z_l); W2_l(0) maps it to nu^xi_l delta_{l+1}. Signs: mu_l, nu^xi_l, nu_l - nu^xi_l and the own part all
have the sign of -s: the cross term is POSITIVE, the init map re-reading the trained stream reinforces the
trained writes. This is the nonlinear/sign version of TP VI's linear-case coefficient b^l (docs/papers/tp6.md 5.2,
Appendix D: b^{l+1} = L^{-2 alpha} sum_m (b^m + c^m), same order as c^l at alpha = 1/2).
Also ghat^loc_l (variance sigma2^2 E[(phi(z^1) - phi(ztilde))^2] ~ eta1^2 sigma2^2/pi) is an INCOHERENT part of the
trained write a_l of the same order as its coherent part (coherent share of the local part = 1/pi at small lr).

2.4 COUNTEREXAMPLE to C1's hypothesis and C2(a), with the strongest true replacement.
  False: "init parts xi_l are mutually orthogonal and orthogonal to trained parts at infinite width". True only at
  T = 0, or for block 1, or as a -> 0 (branch energy negligible against the embedding), or at alpha = 1 (2.5 below).
  At fixed L and lr eta: G^xx_off = O(c^6 eta^2 l l'), G^xa_off = O(c^4 eta^2 l), G^aa_off = O(c^2 eta^2): same order
  in eta. At alpha = 1/2 all three are O(c^2/L) per pair: same order in L.
  Numbers (section 9): L = 6, a = 1.2: off-diagonal sums xx : 2 xa : aa = 0.21 : 2.02 : 4.95 (finite n agrees);
  small-lr continuum, shares of r_1: a = 0.11: 0.2% : 8% : 91%; a = 1.2: 8% : 39% : 53%; a = 11: 28% : 49% : 23%.
  So rho = kappa_a f (C1) underestimates rho by 9% / 47% / 77% of the true value at these makeups.
  Replacement (PROVED*, any T, section 6): split each write into its TP noise part (all Zhat of the block's last
  matrix) and drift part (Zdot + weight-change terms). Noise parts are exactly mutually orthogonal and orthogonal to
  every drift part of every other block; rho_T = r_T tau_T^2/(a0_T^2 + tau_T^2) with the drift Gram ratio r_T.
  The drift of block l lies in span{delta^s_{l+1}, sign-type functions of delta^s_{l+1} : s < T}; part of it comes
  through W(0).

2.5 PROVED*. When the xi cross terms vanish: mu_l = O(c^2 l eta). (i) c = c0/L (alpha = 1): mu_l = O(1/L) -> 0,
  xi_l is pure noise in the limit (TP VI Appendix F "1/L branches": Zdot = 0), C1 holds asymptotically, but a_l still
  contains the incoherent ghat^loc. (ii) alpha = 1/2: mu_l sqrt(L) -> m(tau) != 0 (section 3.2).

2.6 Remarks. Trained embedding (sign step on h_1): adds -eta_E s sign(delta_1) to H_1, so mu_1 != 0 and a common
  drift along sign(delta_1) enters every block's input; structure unchanged (delta_1 joins the Gaussian family).
  Trained readout does not matter at T = 1.

## 3. alpha = 1/2 (c = c0 L^-1/2, eta_i = e_i L^-1/2): the depth continuum at T = 1

3.1 HEURISTIC (continuum limit of the PROVED* recursion; verified numerically against it to 3 digits, section 9).
Write nu_l sqrt(p_{l+1}) = L^-1/2 nbar(tau), mu_l sqrt(R) = L^-1/2 mbar(tau). The time-1 stream moves by Theta(1):
  S(tau)^2 = q(tau) + c0^2 X(tau),  X(tau) = int_0^tau int_0^tau k,   C(tau) = q0 + c0^2 gamma^2 int_0^tau khat(omega),
  omega = C/(S sqrt q),   kappa(tau) = sigma1 (1+omega)/(2 sqrt(2 pi)),   k0 = 1/4 + arcsin(omega)/(2 pi),
  mbar(tau) = (c0^2 sigma1^2/(S sqrt q)) int_0^tau (nbar - e2 s kappa sqrt(2/pi)) sqrt(q) dt,
  nbar(tau) = k0 ( sigma2^2 mbar/sqrt(q) - e1 s (2/pi) omega sigma2 ),
  k(tau,tau') = nbar nbar' r - e2 s sqrt(2/pi) r (nbar kappa' + nbar' kappa) + e2^2 kappa kappa' (2/pi) arcsin r,
  r = sqrt(q(min)/q(max)).
A Volterra system in tau (`volterra.py`). The diagonal is gamma^2 (1 + O(1/L)), so
  rho_1 (L - 1) -> r_1 := (1/gamma^2) int_0^1 int_0^1 k(tau, tau') dtau dtau'.
3.2 Small lr (e -> 0; omega = 1, S^2 = q), closed form. The ODE for mbar integrates exactly (the q' term cancels):
  drift_l = -s L^-1/2 [ A(tau) deltabar_{l+1} + B sign(delta_{l+1}) ],  deltabar = delta/sqrt(p),
  A(tau) = A_xi(tau) + A_loc,  A_xi = (2/pi)(e1 sigma2 + e2 sigma1)(1 - (1 + a tau)^-1/2)   [through W(0)],
  A_loc = e1 sigma2/pi  [W2(0) on the feature change],   B = e2 sigma1/sqrt(2 pi)  [own part],
  K(tau,tau') = A A' r + sqrt(2/pi) r B (A + A') + (2/pi) B^2 arcsin r,     r_1 = (1/gamma^2) int int K + O(e^3).
  K > 0 everywhere: at T = 1, B = 1 there is no cancellation, rho_1 > 0 strictly.
3.3 Item 4, answer: rho_1 L -> r_1, an explicit functional of (e1 sigma2, e2 sigma1, a = c0^2 gamma^2/q0, gamma^2);
  G^xa and G^xx_off contribute AT LEADING ORDER (through A_xi); they vanish only as a -> 0.
  r_1 is quadratic in the lr only to leading order: at e = (0.5, 0.7), c0 = 1 the exact constant is 0.279 against the
  quadratic 0.331 (the stream rotates by Theta(e) between time 0 and time 1).

## 4. kappa

4.1 PROVED* (closed form). Own parts only (e.g. only W2 trained): the own write of block l is
  -eta2 s kappa_l sign(delta_{l+1}^0), so its pair cosine is (2/pi) arcsin r_{ll'} and, with equal amplitudes
  (small lr), at alpha = 1/2
  kappa_own(a) = int int (2/pi) arcsin sqrt((1 + a min)/(1 + a max)) = 2 J(a)/a^2,
  J(a) = y^2/4 + 1/2 - (2/pi)[ (y - y^2/4) arcsin(y^-1/2) + (3/4) t ] - t^3/(2 pi),   y = 1 + a, t = sqrt(a).
  kappa_own is decreasing in a, kappa_own -> 1 as a -> 0 (1 - kappa_own = O(sqrt a)), kappa_own -> 1/2 as
  a -> infinity. So at T = 1, B = 1: 1/2 < kappa_own < 1, a function of the init makeup a ONLY (depends on c0, hence
  on the base constant: C4's point). Checked against quadrature to 5 digits.
4.2 PROVED*. General: kappa of the drift parts = int int K / int K(tau,tau); kappa of the user's a_l is smaller
  again because of the incoherent ghat^loc in its diagonal:
  ||a_l||^2 L -> e2^2 sigma1^2/(2 pi) + e1^2 sigma2^2/pi + 2 e1 e2 sigma1 sigma2/pi^2  (small lr), and
  K_aa = A_loc^2 r + 2 sqrt(2/pi) A_loc B r + (2/pi) B^2 arcsin r.
4.3 When is kappa = 1 / 0 (T = 1, B = 1)?
  kappa_drift = 1 iff all drift writes are parallel iff r == 1 and the mix of deltabar and sign(delta) is the same at
  every depth: a -> 0 at alpha = 1/2; alpha = 1 with depth-constant (nu_l, kappa_l) (small lr); or exactly, at any
  finite n, zero-init W2 (4.4). kappa = 0 is impossible at T = 1, B = 1 in this stack (K > 0; the skip path makes
  delta positively correlated across depth, the lower bound over a is 1/2 for the own part). kappa = 0 needs a
  different graph/data mechanism (P162's token-selected private directions), not this dense Gaussian stack.
4.4 PROVED (finite n, exact). C7: W2_l(0) = 0. Then b_l = 0, delta_l = delta_{L+1} for all l, dW1 = 0 at step 1
  (sign(0) = 0), and U_l(1) = -c eta2 s kappa_l sign(delta_{L+1}), kappa_l = <sign(phi(z_l^0)), phi(z_l^1)> > 0:
  all writes exactly parallel, Q/D = (sum kappa_l)^2/sum kappa_l^2, rho_1 = 1 - O(depth variance of kappa_l) and
  rho_1 = 1 exactly iff the kappa_l are equal. (At T >= 2 the blocks differ: W1 starts moving, delta_l differ.)
4.5 Data-law dependence.
  - T = 1, B = 1, probe = train: none (q0 only).
  - T = 1, B = 1, probe x' != x (PROVED*, same derivation): the write on x' is c(ghat_l(x') + D_l^{x'}), with
    D_l^{x'} = nu_l(x') delta_{l+1}^0(x) - eta2 s kappa_l(x') sign(delta_{l+1}^0(x)): the DIRECTIONS are those of the
    training input's backward pass, only the amplitudes depend on the probe:
    kappa_l(x') = E[1{zeta_l(x)>0} phi(z_l^1(x'))]  (small lr: sigma1 (1 + rho_l)/(2 sqrt(2 pi)), rho_l = rho_l(x,x'),
    positive even at rho = 0 because ReLU has a mean), theta_l(x') = sqrt(2/pi) rho_l, k0 -> k0(rho_l),
    mu_l(x') = (c^2 sigma1^2/(S_l(x') s_l(x))) sum_{k<l} [nu_k(x') - eta2 s kappa_k(x') sqrt(2/(pi p_{k+1}))].
    The probe-averaged Gram is E_{x'} of these: it depends on the law of the kernel rho(x, x') seen from the
    realized training input.
  - General B, later steps: through the batch kernel and the chi_b (section 5.3, 6).
4.6 WHICH STATISTIC (P162 (b)). The limit computes the REALIZED Gram conditional on the batch history: at fixed B and
  T the infinite-width Gram is a deterministic function of the realized batch inputs and labels through their kernel
  values {<h_1(x_b), h_1(x_b')>, <h_1(x_b), h_1(x')>} and the chi_b, integrated over the probe law. Width does not
  average over the batch. It is batch-independent (hence equal to the pooled E Q/E D) iff those kernel values are the
  same for every realizable batch: e.g. T = 1, B = 1 with a probe kernel law that is the same from every training
  point (isotropic continuous inputs; or tokens with dense Gaussian embeddings, where rho(x,x') = 1{x = x'} and the
  probe average is pi(x) G(1) + (1 - pi(x)) G(0): batch-independent iff the token law is uniform); or B -> infinity
  (population gradient). Otherwise the three statistics (law of (Q-D)/D, (EQ-ED)/ED, population optimum) differ, as
  in P162; in this stack the realized values all lie in a positive band (K > 0), not on the atoms {0, 1}.

## 5. Magnitudes (item 3) and general batch

5.1 PROVED (finite n, exact): the sign step is invariant under g -> lambda g, lambda > 0. Given the forward/backward
  state, dW does not depend on c, on |chi|, or on R. So theta_l := ||a_l||/||xi_l|| depends on c ONLY through the
  state: the init makeup a (which sets r, omega, the probe kernels) — not through the size of the gradient. C3 is
  true in that sense and false as "exactly c-independent": at small lr and probe = train,
  theta^2 = [eta2^2 sigma1^2/(2 pi) + eta1^2 sigma2^2/pi + 2 eta1 eta2 sigma1 sigma2/pi^2]/gamma^2  exactly
  c-independent (PROVED*); at Theta(1) total stream movement (alpha = 1/2 with e = Theta(1), or alpha = 1) kappa_l,
  omega_l depend on a. theta ~ eta T: at T = 1 linear in eta to leading order; for T > 1 only ||own|| <= eta2 T <|phi|>
  (PROVED, triangle inequality, finite n); equality needs sign(delta^s) constant in s.
5.2 Adam. Step 1 with bias correction is the sign step for every (beta1, beta2), eps = 0 (PROVED). Later steps:
  the update of entry (i,j) is Q_t(g^0_ij, .., g^t_ij), homogeneous of degree 0 jointly, so 5.1 holds verbatim
  (c-invariant given the states). In the limit the weight change acts on a feature vector y as the nonlinear outer
  product (TP IVb 2.2)  -eta Psi_t((delta^{s,b}_i)_{s,b}),  Psi_t(d) = E'[ Q_t( (sum_b chi^s_b d^{s,b} phi'^{s,b})_s ) y' ],
  expectation over an independent copy (phi', y') of the feature coordinates: a coordinatewise, odd, 0-homogeneous
  function of the coordinate's whole delta history. Momentum/second-moment memory replaces "sum over s of
  sign(delta^s)" by this single function; it is not a sum of per-step signs and not a tensor product.
  eps > 0: Q depends on g/eps; with g_ij ~ chi c delta_i phi_j/n the update is c-invariant iff eps is scaled with the
  gradient, eps proportional to c/n (times the delta scale): this is the hidden eps x m_N^-1 m_L^-alpha rule
  recorded in docs/research/complete_d_p.md (Table "AdamW eps"). With eps fixed, theta acquires c-dependence.
  SGD (contrast, PROVED*): dW2 = -lr chi c delta (x) phi / n: own part = -lr chi c <phi^0, phi^1> delta_{l+1},
  theta proportional to lr c |chi| sqrt(R/q): scales with c; the write direction is delta itself (pair cosine r, not
  (2/pi) arcsin r), and the limit stays Gaussian.
5.3 General B at T = 1 (PROVED*). dW2_l acts on y as -eta2 Psi2(delta_{l+1}^1, .., delta_{l+1}^B) coordinatewise,
  Psi2(d) = E[ sign(sum_b chi_b d_b phi(zeta^b)) y' ]  over the batch-correlated Gaussian (zeta^b) and y'.
  It is NOT a tensor product for B >= 2; the TP calculus handles it as a nonlinear outer product (TP IVb Def 4.2.12,
  Master Theorem 2.6.10; the integrated program replaces it by this expectation). B = 1: Psi2 = s sign(d) kappa.
  For W1 the inputs are Gaussian at time 0, so the expectation is closed:
  Psi1(b^1..b^B) = sqrt(2/pi) (u . c')/sqrt(u^T C u),  u_b = chi_b b^b, C_bb' = <v^b, v^b'>, c'_b = <v^b, v'>:
  per row, sign descent with Gaussian inputs acts as C-normalized gradient descent.
  Dot terms: Zdot^{W2(0) y} = sum_b delta^b_{l+1} [Pi^{-1} E(uhat^. y)]_b (Pi the batch backward kernel, full rank).
  The write on a probe is c(ghat_l + psi_l(delta_{l+1}^1, .., delta_{l+1}^B)), psi_l odd; the Gram is
  E[psi_l psi_l'] over Gaussians with covariance Pi_{max(l,l')}(b,b') (1.3). No arcsin closed form for B >= 2
  (quadrature in B dimensions); data-law dependence enters through C, Pi and the chi_b (signs AND relative sizes).

## 6. T >= 2: structure

6.1 PROVED* (same theorem, fixed L, T, B). Every vector is a function of the Gaussian hats; for B = 1
  U_l(T) = c( ghat^T_l + sum_{s<T} [ nu^{T,s}_l delta^s_{l+1} - eta2 s_s kappa^{T,s}_l sign(delta^s_{l+1}) ] )   (sign-SGD)
  with kappa^{T,s}_l = <sign(phi(z_l^s)), phi(z_l^T)> and nu^{T,.}_l = Pi^{-1} E[uhat^._l phi(z_l^T)]; noise parts
  orthogonal across blocks and to all drifts, so rho_T = r_T tau_T^2/(a0_T^2 + tau_T^2) as in 2.2/2.4.
  New at s >= 1: delta^s is no longer Gaussian and no longer has independent increments:
  delta^s_l = delta^s_{l+1} + (c/S)(I - v v^T)[ betahat^s_l + (Zdot along v_l^{s'}, s' <= s)
              - eta1 sum_{s'<s} s_{s'} sign(v_l^{s'}) <sign(b_l^{s'}), b_l^s> ]  (+ trained readout: delta_{L+1} moves),
  i.e. the backward stream acquires drift in span{v^{s'}, sign(v^{s'})} and the forward stream drift in
  span{delta^s, sign(delta^s)}. Pair kernels E[sign(delta^s_l) sign(delta^{s'}_l')] have no arcsin form; the
  recursion over (step, depth) is deterministic and closed but must be evaluated by particles/quadrature.
6.2 HEURISTIC. alpha = 1/2, fixed T: diagonal stays gamma^2 (1 + O(1/L)) (the norm pins the variance of z; the
  drift energy is O(T^2 e^2/L)), each block's drift is O(T e L^-1/2), so rho_T L -> r_T = (1/gamma^2) int int k_T,
  k_T the pair kernel of the T-step drift densities: a McKean-Vlasov forward-backward system in depth with T time
  replicas. Under sign/Adam it is non-Gaussian (TP VI says so: docs/papers/tp6.md, Claim E.1 remarks, main.tex
  1812-1820, "Skorohod", "Ito calculus will lead to the wrong predictions"); under SGD it is the Gaussian system of
  TP VI Def E.1. r_T <= const T^2 (HEURISTIC; the own-part bound of 5.1 is rigorous). Not derived here: OPEN in closed
  form, computable at fixed L by the shipped particle calculator.
6.3 Statement for (d): what a horizon-Gram producer on tensor_engine/tp must contract (not verified against the
  code; requirement only). Run the program to T under the declared batch protocol; forward the terminal parameters on
  the probe; take each block's TERMINAL write value U_l(T) — the full series of the block output, i.e. the image
  under W(T) = W(0) + sum of updates INCLUDING the W(0)-image's dot part and hat part — and contract
  D = sum_l <U_l, U_l>, Q = <sum_l U_l, sum_l U_l> over particles and probe law. `Trace.movement` (endpoint
  differences) is wrong twice: it drops a0^2 (the hat energy) and it replaces the hat by ghat^T - ghat^0, an
  incoherent O(eta^2) energy. A producer that treats W(0) x at the trained input as a fresh Gaussian (decoupled
  backward weights) drops A_xi, i.e. 9% to 77% of rho in the examples of 2.4.

## 7. alpha = 1 (c = c0/L, eta = Theta(1)) at T = 1

HEURISTIC (ODE limit of the PROVED* recursion; checked, section 9). r -> 1, all delta_l -> delta_top = Z^r/sqrt(q0),
mu_l -> 0, noise sum c sum ghat -> 0. With a_tau := eta1 s sqrt(2/pi) omega(tau), on {zeta > 0} z^1 = Zhat1 -/+ a_tau
with probability 1/2 each (sign of uhat), so
  nu(tau) sqrt(p) = sigma2 sqrt(2/pi) E[1{zeta>0}(phi(Zhat1 - a) - phi(Zhat1 + a))]/2,
  kappa(tau) = E[1{zeta>0}(phi(Zhat1 - a) + phi(Zhat1 + a))]/2,   corr(zeta, Zhat1) = omega(tau) = sqrt(q0)/S(tau),
  H(tau) = H_1 + c0 [N(tau) delta_top - eta2 s K(tau) sign(delta_top)],  N = int nu, K = int kappa,
  S^2 = q0 + c0^2 [N^2 p - 2 eta2 s N K sqrt(2p/pi) + eta2^2 K^2],  p = R/q0,
  rho_1 -> [N(1)^2 p - 2 eta2 s N(1) K(1) sqrt(2p/pi) + eta2^2 K(1)^2] / int_0^1 (sigma2^2 E phi(z^1_tau)^2 + E D_tau^2) dtau.
rho_1 tends to a constant in (0,1) (g = 0): the trained fraction f is Theta(1), reduced by the init noise in the
denominator, by the incoherent ghat^loc, and by the depth variation of the mix (nu(tau), kappa(tau)).
Convergence in L is slow, O(L^-1/2): 1 - (2/pi) arcsin r ~ (2/pi) sqrt(2(1 - r)) and 1 - r = O(1/L) (the cosine of
signs has a square-root cusp at r = 1). No data dependence at T = 1, B = 1, probe = train (C8's "depends on data
law" enters only via probe/batch kernels and later steps).

## 8. Order of limits (item 5)

In docs/papers (verified there):
- width_depth_commute.md (Hayou-Yang): for 1/sqrt(L) ResNets WITHOUT normalisation, AT INITIALIZATION only, the
  covariance kernel converges as min(n, L) -> infinity with rate C(n^-1/2 + L^-1/2) (Thms 1-3); the paper says its
  technique says nothing about training. commutative_width_depth.md: general block scalings, init only;
  commutativity during training is "only a heuristic conjecture" there.
- tp6.md (TP VI): width first, then depth ("1 << depth << width"); nonlinear statements are claims with heuristic
  proofs, rigorous only for linear SGD. Nothing proved for sign/Adam.
- infinite_depth_dynamics.md (Yao-Wu-Gao): sequential n then L, online SGD, one-matrix branches. Its claim that the
  reused-weight (W, W^T) coupling is O(L^-2) per layer against O(L^-1) drift is already flagged "SUSPECTED (gap)" in
  our notes. RECORDED DISAGREEMENT: section 2.3 here (mu_l = sum over ALL lower blocks k < l, each contributing
  c^2 x update, total Theta(c^2 l eta), same order as the direct update) and TP VI's linear computation
  (b^l = Theta(l L^-2alpha) ~ c^l) both give the coupling the same order as the drift after accumulation over lower
  blocks; the finite-n Monte Carlo at L = 6 and L = 24 sees mu_l sqrt(L) = Theta(1), growing with l (section 9).
  Their per-layer count appears to keep only the adjacent block. Not adjudicated against their TeX: OPEN.
- completep.md: no theorems; D2's "the v^l are strongly correlated across layers so the sum is Theta(L)" is the
  r = 1 assumption, true at alpha = 1 and false at alpha = 1/2 (there r(tau,tau') < 1 and, more importantly, the
  drift is L^-1/2 below the noise).
What this derivation needs: n -> infinity at fixed (L, T, B) (PROVED* per fixed L), then L -> infinity of a
deterministic recursion (HEURISTIC, numerically verified at T = 1). Nothing here controls L-dependence of the
O(n^-1/2) TP error: joint limits are OPEN.
Where the answer would change (finite width). PROVED (exact, any n, init): E<ghat_l, ghat_l'> = 0 for l != l'
(W2_l' is independent of everything in block l and below), so the init writes give NO bias to Q - D; their
fluctuation is ~gamma^2 n^-1/2 per pair with random sign, i.e. rho fluctuates by ~1/(L sqrt(n)) at init (sum of
~L^2 weakly dependent mean-zero terms over (L-1) L gamma^2). Against the signal: alpha = 1/2, rho_T ~ r_T/L: the
floor is negligible iff sqrt(n) >> 1/r_T, uniformly in L (HEURISTIC for T >= 1: assumes the trained cross terms have
relative error O(n^-1/2) uniformly in depth). There is no "1/n floor"; the candidate obstruction to commuting is the
depth-accumulated TP error in the dot terms (sums of L terms each known only to O(n^-1/2)), which would need
L = o(n) or L = o(sqrt n) type conditions: OPEN.

## 9. Monte Carlo record

(sigma1, sigma2, q0) = (1.2, 1.3, 1), gamma^2 = 1.2168, B = 1, probe = train, s = +1.
A. Finite n vs limit recursion (`python3 limit_t1.py 3000`; L = 6, c = 6^-1/2, eta = (0.5, 0.7), n = 3000, 3 seeds;
   limit by 10^6 particles):
     mu_l      limit  0.003 -0.095 -0.179 -0.233 -0.277 -0.306    finite -0.008 -0.118 -0.195 -0.198 -0.250 -0.326 (+-0.02)
     nu^xi_l   limit  0.003 -0.073 -0.129 -0.166 -0.184 -0.197    finite -0.007 -0.094 -0.140 -0.128 -0.164 -0.223 (+-0.02)
     nu_l      limit -0.209 -0.282 -0.331 -0.358 -0.366 -0.371    finite -0.213 -0.304 -0.338 -0.321 -0.350 -0.404 (+-0.02)
     kappa_l   limit  0.491  0.491  0.483  0.471  0.458  0.445    finite  0.493  0.492  0.476  0.457  0.463  0.454 (+-0.01)
     off-diagonal sums / c^2:  G 7.19 vs 7.12+-0.13;  G^xx 0.21 vs 0.14+-0.14;  G^xa (one-sided) 1.011 vs 1.020+-0.05;
                               G^aa 4.95 vs 4.95+-0.07;   trace 10.19 vs 10.20
     rho_1: limit 0.1411; finite 0.1410, 0.1409, 0.1372.
   L = 24, eta = (1.2, 1.7)/sqrt(24), n = 2000, 2 seeds: mu_l sqrt(L) at l = 1, 13, 24: limit 0.01, -0.58, -0.78;
     finite -0.15, -0.54, -0.69;  off-diagonal G 33.8 vs 33.2, 32.2;  G^xa 5.36 vs 4.6, 4.9;  rho_1 (L-1) 1.053 vs
     1.024, 1.018.  (The xi cross terms are present at finite width and do not decay with depth.)
B. kappa_own(a) closed form vs quadrature: a = 0.001, 0.5, 2, 50, 10^6: 0.98927, 0.78759, 0.66537, 0.51576, 0.50000:
   identical to 5 digits.
C. alpha = 1/2 constant, c0 = 1 (a = 1.217), e = sc (0.5, 0.7); rho_1 (L-1)/sc^2:
     sc = 1:   recursion L = 12, 50, 200, 800: 0.230, 0.267, 0.277, 0.2789(8);  continuum (3.1) 0.2790;
               small-lr quadrature (3.2) 0.3314 (not the limit at this lr: stream rotation).
     sc = 0.2: recursion L = 12, 50, 200: 0.274, 0.311, 0.323(2);  continuum 0.3223.
     sc = 0.01: continuum 0.3307 -> quadrature 0.3314.
D. alpha = 1 (`ode1.py`), c0 = 2, eta = (0.5, 0.7): ODE limit rho_1 = 0.1388; recursion at L = 16, 64, 256: 0.1403,
   0.1366, 0.1365 (particle noise ~1-2%; the O(L^-1/2) cusp correction of section 7 is of the same size). Agreement
   at the 2% level only.
Not checked numerically: B >= 2, probe != train, T >= 2, Adam with memory, the joint limit.

## 10. Verdicts on the framework's conjectures (this piece)

C1: the identity rho = [offdiag G]/((L-1) tr G) is trivially true; its hypothesis is FALSE (2.4). Replacement: the
    noise/drift split, for which the product form is exact (PROVED*).
C2: (a) G^xx offdiag -> 0: FALSE for T >= 1 (true at T = 0). (b) G^xa != 0 already at T = 1, both orders of (l, l'),
    positive, leading order at alpha = 1/2, -> 0 at alpha = 1 and as a -> 0.
C3: TRUE as invariance of the step given the state (PROVED, finite n); theta exactly c-free only at small lr.
C4 (this piece's part): rho_1 L -> r_1 at alpha = 1/2 and rho_1 -> const at alpha = 1: consistent (HEURISTIC limits of
    PROVED* recursions, verified); the constants depend on (e, a): on base constants, not on (graph, data, T) alone.
C7: TRUE at T = 1, exact at finite n, with the amplitude caveat (4.4).
C8: delta is a martingale in reverse depth with cos = sqrt(q_min/q_max) (PROVED*); kappa_own in (1/2, 1) closed
    form; kappa = 0 not attainable here at T = 1, B = 1; data-law dependence only through probe/batch kernels (T = 1).
C9: width-then-depth is what is derived; joint limit OPEN; init floor is a 1/(L sqrt n) fluctuation, not a bias.

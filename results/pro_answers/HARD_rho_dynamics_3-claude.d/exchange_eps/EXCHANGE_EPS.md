# EXCHANGE_EPS.md — the width limit at the shipped optimizer: one Adam step with eps > 0 (T = 1), B = 1 and B >= 2

Round 3, target 1. Builds on `results/pro_answers/HARD_rho_dynamics_2-claude.d/exchange/EXCHANGE.md` (accepted by the
owner's referee, `owner_referee2.md` section 1); its sections are cited as EX.n, `attention/ATTN.md` as ATTN,
`limit/LIMIT.md` as LIMIT, `horizon/HORIZON.md` as HORIZON. Repo head read: b19bc5b (= origin/cl-train-v43 10bb50f +
results files). Nothing in the repo was edited; no pytest, no Lean was run. Scripts and outputs: this folder.

Labels: PROVED (complete proof here) / PROVED MODULO (external theorem quoted with source lines, hypotheses checked) /
GAP (missing step named) / HEURISTIC / NUMERICAL. "MT" is the one external theorem of EX.2.1 / EX.2.1b: TP III's
NETSOR⊤ Master Theorem for polynomially bounded Borel nonlinearities and tests (`docs/papers/tp3.md:121-122`:
"Assume all nonlinearities phi used in Nonlin are polynomially bounded. Then for any fixed k and any polynomially
bounded psi ... (1/n) sum psi(h^1_alpha..h^k_alpha) -> E psi(Z^{h^1}..Z^{h^k}) a.s."), in the repo's Lean form
`netsor_measurable_master_rate_identity` (`docs/formalization.md:1052`: "Borel polynomially bounded phi, psi
[N:186-200]: `netsor_measurable_master_rate` (G5a, P76 Thm A), limit `limLaw`"). As in round 2, three things are on
paper only: the encoding of the initial vectors, the identification of `limLaw` with the Z-recursion, the coupling.

## 0. Results

| # | Statement | Label |
|---|---|---|
| A | Engine: Adam eps is outside the root, bias-corrected, per group; hidden n x n eps = base_eps (n/n0)^-1 (L/L0)^e with e = -1/2 / -1 at the independent / aligned end, the same exponents as the gradient entry; ratio eps/gradient is width- and depth-free; at the default base it is ~1e-11 | read from code and calls (section 1) |
| T1 | Network -> eps-recursion (3.1), T = 1, B = 1, eps > 0, exact ReLU, RMS norm, Gaussian h_1 and r, any loss with l'(., y) continuous at 0 and l'(0, y) != 0 | PROVED MODULO MT |
| OUT | Uniform outer law of large numbers for a Lipschitz-in-the-row outer nonlinearity (deterministic) | PROVED |
| A-eps | Theorem A at eps > 0: signs, amplitude floor, every pair kernel >= 0, rho_1 >= c1/(1 + e_max)^2 with explicit c1, makeup bounds | PROVED (recursion); for networks PROVED MODULO MT |
| S-eps | Step-one stream displacement >= c L eta2 sigma1 (2 k0 P1/3)/(1 + e_max); and <= c L e^{2a} (sigma2 eta1/E1 + eta2 M/(sqrt2 E2)) for its coherent part | PROVED (recursion) |
| W | Where eps changes the picture. For the T = 1, B = 1 recursion (probe = train, frozen embedding and read, width first at fixed L) with eta2 > 0, a <= a_max and E1, E2 of common order E = eps/(gradient entry scale): \|\|c sum_l D_l\|\| = Theta(c L/(1 + E)). At c = c0 L^-1/2 the step-one displacement is bounded in L iff E >~ sqrt(L), i.e. eps_A ~ L^-beta with beta <= 0. The engine ships beta = 1/2: E depth-free, step-one sqrt(L) growth stays | PROVED (recursion; two-sided step-one bound); T >= 2 OPEN; engine exponents read |
| T2 | Network limit for B >= 2 (any fixed B, extra probe inputs allowed), eps > 0: no rank, sign or input condition | PROVED MODULO MT |
| T3 | Network limit for B >= 2, exact sign (eps = 0), under the no-atom condition (NA); (NA) holds if the input kernel is positive definite and every limit loss derivative is nonzero | PROVED MODULO MT |
| A-B | Theorem A for B >= 2: Gram split and ReLU-mean amplitude floor survive; own part is coherent with r for one-signed loss derivatives; no floor uniform over batches (counterexample); a floor for one-signed batches | first three PROVED (limit); counterexample PROVED for eps > 0 (eps = 0: exactly cancelling losses only); floor: GAP (signs of the dot coefficients nu^{p,b}) |

## 1. What the engine ships (file:line at b19bc5b; calls made read-only in the checkout)

1. Step. `tensor_engine/calculus.py:1454-1468` (`Elementwise.moments`): `m <- b1 m + (1-b1) g`, V updated,
   `root = (v / v_correction).sqrt()`, returns `m / m_correction, root + eps` for `power == 1`; `:1470-1475`
   (`execute`) divides them. Bias corrections `:407-420`. Applied as `matrix.sub_(u, alpha=group["lr"])`
   (`tensor_engine/torch_optim.py:274`). `ADAM = Chain(Elementwise(), "adam")` (`calculus.py:3276`), so `power = 1`,
   `moment = ENTRY` (`:1258`, `:1263`). Hence, exactly at every n and for every (beta1, beta2) in [0,1) x [0,1):
   step one is dW_ij = -lr g_ij/(|g_ij| + eps), eps OUTSIDE the root, one eps per param group (`torch_bridge.py:91-92`).
   Note `docs/papers/tp4b.md:75`: TP IVb's own example is m/sqrt(v + eps^2), and its footnote says the variant
   sqrt(v) + eps "is not differentiable at v = 0 and so does not satisfy Assumption 2.3.2"; `tp4b.md:142` excludes
   relu. So TP IVb's theorems as stated cover neither the shipped eps placement nor ReLU. They are not used here.
2. Exponent. `calculus.py:1436-1441` (`Elementwise.eps`): eps's exponent = the gradient entry's exponent
   (`ADAM_DAMPING`, `claims/calculus.py:634-642`: the quantity eps is added to is degree-1 homogeneous in the
   gradient); rendered by `parameterization.py:263` and `torch_bridge.py:92` (`base_eps * rule.eps.value(ratios)`).
   Call `derive_for(prenorm_mlp_stack(), ADAM, Assumptions(depth_coherence=how))`, `parameterize`:
   INDEPENDENT: `W_a`, `W_b`: init n^-1/2, lr n^-1, eps L^-1/2 n^-1; `res` L^-1/2.
   ALIGNED: eps L^-1 n^-1; `res` L^-1. (`W_e` eps n^-1; `W_out` eps 1.) The derivation goldens print the gradient
   exponent, which eps copies: `tests/golden/derivation/deep.txt:248-256` (deep / adam / default: hidden grad =
   L^-1 n^-1), `:3908-3916` (depth_half, the Beta = 1/2 preset: branch and gradient L^-3/4 n^-1; it shows eps copying
   the gradient, not the INDEPENDENT end, whose L^-1/2 rests on the derive call above). W_q / W_k eps n^-3/2: `owner_referee2.md` 5d, not re-read.
3. Rendered values (`GraphModel` + `torch_model.param_groups(model, 1e-2, DEFAULT_EPS, optimizer=ADAM, ...)`, base
   d_model = 64, 4 blocks; then width x4, depth x4): W_a std 0.125 -> 0.0625 (sigma1 = sigma2 = 1), W_out std
   0.125 -> 0.03125 (so r := n W_out has R = n0 = 64), lr 1e-2 -> 2.5e-3, hidden eps 1e-12 -> 1.25e-13
   (INDEPENDENT) / 6.25e-14 (ALIGNED), branch factor 1 -> 0.5 / 0.25. `base_eps` has no default in `param_groups`
   (`torch_bridge.py:22-23, 64-65`); the repo's measured steps use `DEFAULT_EPS = 1e-12` (`torch_optim.py:39`), its
   codegen example 1e-8 (`codegen.py:13`).
4. Map to the round-1 normalisation (f = <r, N(h_{L+1})>_n, r = n W_out; delta = n df/dh; chi = dLoss/df):
   dLoss/dW2_ij = (chi c/n) delta_{l+1,i} x_{l,j}, dLoss/dW1_ij = (chi c/n) b_{l,i} v_{l,j} (checked against autograd,
   `net_eps.py`, max relative error 8e-16). With c = c_base (L/L0)^e and eps_A = base_eps (n0/n)(L/L0)^e:
       eps_A = epshat c/n,  epshat = base_eps n0/c_base,   lr = eta/n,  eta = base_lr n0,
       g/(|g| + eps_A) = s q(a_i b_j/eps),  q(x) := x/(|x| + 1),  eps := epshat/|chi|,  s = sgn chi.          (1.1)
   The dimensionless damping of block l is  e_l := eps2/(sigma1 sqrt(p_{l+1})) = eps2 sqrt(q_{l+1})/(sigma1 sqrt R)
   (eps over the product of the entry scales of delta_{l+1} and x_l). In engine constants, default base std:
       e_l = base_eps sqrt(n0 q_{l+1})/(c_base |chi| sigma1),   q_{l+1} = mean square of the stream entering block l+1.
   Width-free: exactly. Depth-free: up to sqrt(q_{l+1}/q0) in [1, sqrt(1 + a)], a = c^2 L gamma^2/q0, which is
   depth-free at the independent end and -> 0 at the aligned end. This holds at BOTH ends because eps and the branch
   factor carry the same depth exponent. Size at the defaults (base_eps 1e-12, n0 = 64, q ~ 1): e ~ 1e-11/|chi|
   (1e-7/|chi| at base_eps 1e-8). So STEP ONE at the repo's `DEFAULT_EPS`, c_base = 1 and chi = l'(0, y) = O(1) is
   sign-like to ~10 digits; `param_groups` has no default base eps, and at later steps chi shrinks on fitted
   examples, so nothing is claimed beyond step one. Step one is "damped" only if the user's base eps is of the order
   c_base |chi|/sqrt(n0). This agrees with PR #383 (shipped path matches
   the eps = 0 recursion at width 1024, `owner_referee2.md` section 3). The engine states the guard reading itself
   (`calculus.py:964-969`, `assumptions.py:1299-1307`: "the damped quantity is not below its damping").

## 2. The network and the outer law of large numbers

### 2.1 Network (B = 1; B >= 2 in section 7)
EX.1 verbatim ((N0), (N1): time-0 forward and backward; exact ReLU, m_l = 1{z_l > 0}, RMS norm, h_1 iid N(0, q0),
r iid N(0, R), W1_l, W2_l iid N(0, sigma_i^2/n)), with the step and the second pass replaced by
(N2e) W1_l' = W1_l - (eta1 s/n) [q(b_{l,i} v_{l,j}/eps1^n)]_ij,  W2_l' = W2_l - (eta2 s/n) [q(delta_{l+1,i} x_{l,j}/eps2^n)]_ij;
(N3e) H_1 = h_1; S_l^n = ||H_l||_n, v_l^1 = H_l/S_l^n, w_l = W1_l v_l^1,
      z_l^1 = w_l - eta1 s o1_l,  o1_{l,i} := (1/n) sum_j q(b_{l,i} v_{l,j}/eps1^n) v^1_{l,j},
      x_l^1 = relu(z_l^1), y_l = W2_l x_l^1,
      g_l^1 = y_l - eta2 s o2_l,  o2_{l,i} := (1/n) sum_j q(delta_{l+1,i} x_{l,j}/eps2^n) x^1_{l,j},   H_{l+1} = H_l + c g_l^1.
By (1.1) this is one shipped Adam step with eps^n_i = epshat_i/|chi^n|, chi^n = l'(f_0, y), f_0 = a_{L+1}. Assumed:
c > 0; eta_i >= 0; and the loss hypothesis (LH): l'(., y) is continuous at 0 and l'(0, y) != 0. Then, since f_0 -> 0
(time-0 coupling, which does not involve the step), chi^n -> l'(0, y), eps_i^n -> eps_i := epshat_i/|l'(0, y)| > 0 and
s^n = s := sgn l'(0, y) eventually. The case l'(0, y) = 0 is not in T1 (eps and s have no limit); it is covered by
T2's form q(chi^n a_i b_j/epshat), where the limit is the no-step recursion. Conventions: ||.||_n, <.,.>_n as EX.1.

### 2.2 Lemma OUT (uniform outer LLN; deterministic) — PROVED
Let a, b >= 1, Q: R^a x R^b -> R, F: R^a -> R and constants B_Q, Lam, B_F, Lam_F with
 (Q1) |Q(u, w)| <= B_Q (1 + |w|^2);  (Q2) |Q(u, w) - Q(u', w)| <= Lam |u - u'| (1 + |w|^2);
 (F) |F| <= B_F, |F(u) - F(u')| <= Lam_F |u - u'|.
For each n let U_i in R^a, W_j in R^b (i, j <= n; any dependence between them) satisfy
 (H1) A_n := (1/n) sum_j (1 + |W_j|^2) <= Abar and (1/n) sum_i |U_i|^2 <= M_U for all large n;
 (H2) (1/n) sum_j Q(u, W_j) -> F(u) for every u in a countable dense set D of R^a.
Then, with y_i := (1/n) sum_j Q(U_i, W_j):   (1/n) sum_i (y_i - F(U_i))^2 -> 0.
Proof. Fix rho, dlt > 0 and a finite dlt-net N in D of the ball {|u| <= rho}. For |u| <= rho choose u' in N with
|u - u'| <= dlt: |(1/n) sum_j Q(u, W_j) - F(u)| <= Lam dlt A_n + |(1/n) sum_j Q(u', W_j) - F(u')| + Lam_F dlt. By (H2)
on the finite set N,  limsup_n sup_{|u| <= rho} |(1/n) sum_j Q(u, W_j) - F(u)| <= (Lam Abar + Lam_F) dlt.  For
|U_i| > rho use |y_i - F(U_i)| <= B_Q A_n + B_F and #{i: |U_i| > rho} <= n M_U/rho^2 (Markov). Hence
limsup_n (1/n) sum_i (y_i - F(U_i))^2 <= ((Lam Abar + Lam_F) dlt)^2 + (B_Q Abar + B_F)^2 M_U/rho^2. Let dlt -> 0, then
rho -> infinity. QED.
Remarks. (i) If F(u) = E Q(u, W) with E(1 + |W|^2) = A < infinity then (F) holds with B_F = B_Q A, Lam_F = Lam A.
(ii) The lemma is the on-paper, almost-sure form of the repo's `Outer.outer_lln`
(`formal/TensorEngine/Proofs/Programs/Outer/Basic.lean:160`; `docs/formalization.md:1059-1060, 1146, 1359`: "a
uniform conditional LLN for outer nonlinearities (1/n) sum_j Q(R_i, R_j) -> F(R_i)", in probability, class `Regular`
= (Q1), (Q2) plus pseudo-Lipschitz in w). The repo uses it for the same purpose on other networks
(`claims/adam_batch.py:184-193`, `adam_batch_pw_limit`: executed Adam, eps > 0, relu' under `KinkFree`, a
two-hidden-layer MLP without norm or residual). The pre-norm stack is not one of those instances.
(iii) Nothing is assumed about independence of U and W: b_l, v_l, v_l^1 are functions of the same Gaussian fields.

## 3. The eps-recursion and the ideal program

### 3.1 The recursion (the eps-version of LIMIT.md 2.1)
Time 0 as EX.3.2(a)-(c): gamma^2 = sigma1^2 sigma2^2/2, q_l = q0 + (l-1) c^2 gamma^2, s°_l = sqrt(q_l), p_l = R/q_l;
zeta_l ~ N(0, sigma1^2), uhat_l ~ N(0, sigma2^2 p_{l+1}), betahat_l ~ N(0, gamma^2 p_{l+1}), ghat0_l ~ N(0, gamma^2);
Z^{delta_{l+1}} = Z^r/s°_{L+1} + sum_{k>l} (c/s°_k) betahat_k ~ N(0, p_{l+1}); Z^{b_l} = 1{zeta_l > 0} uhat_l.
    T(t) := E[q(t Z) Z] = t E[Z^2/(1 + |t||Z|)],  Z ~ N(0,1):  odd, increasing, |T(t)| <= min(|t|, sqrt(2/pi)).
Time 1, for l = 1..L, with V_l = Z^{H_l}/S_l, S_l^2 = E (Z^{H_l})^2, omega_l := E[Z^{v_l} V_l]:
 (i)   Z^{w_l} = Zhat1_l + mu_l Z^{b_l},  (zeta_l, Zhat1_l) ~ N(0, sigma1^2 [[1, omega_l],[omega_l, 1]]) independent of uhat_l,
       mu_l = (c^2 sigma1^2/(S_l s°_l)) sum_{k<l} [nu_k - eta2 s tau_k],   tau_k := E[delta_{k+1} Psi2_k(delta_{k+1})]/p_{k+1};
 (ii)  Z^{z_l^1} = Zhat1_l + 1{zeta_l > 0} ( mu_l uhat_l - eta1 s omega_l T(uhat_l/eps1) );
 (iii) Z^{g_l^1} = ghat1_l + D_l,  D_l := nu_l delta_{l+1} - eta2 s Psi2_l(delta_{l+1}),
       Psi2_l(d) := E[ q(d relu(zeta_l)/eps2) relu(Z^{z_l^1}) ]   (odd in d; expectation over (zeta_l, Zhat1_l, uhat_l)),
       nu_l = E[uhat_l relu(Z^{z_l^1})]/p_{l+1},  ghat1_l ~ N(0, sigma2^2 E relu(Z^{z_l^1})^2),
       Cov(ghat1_l, ghat0_l) = sigma2^2 E[relu(zeta_l) relu(Z^{z_l^1})];
 (iv)  Z^{H_{l+1}} = Z^{H_l} + c (ghat1_l + D_l),  omega_l S_l s°_l = q0 + c^2 sum_{k<l} Cov(ghat1_k, ghat0_k).
Gram: for l != l', G_{ll'} = c^2 E[D_l D_l'], (delta_{l+1}, delta_{l'+1}) centred Gaussian with variances p_{l+1},
p_{l'+1} and correlation r_{ll'} = sqrt(q_{min+1}/q_{max+1}); G_ll = c^2 (sigma2^2 E relu(Z^{z_l^1})^2 + E D_l^2).
The exact-sign recursion is the case T(t) = sqrt(2/pi) sgn t, Psi2_l(d) = kappa_l sgn d (then tau_k = kappa_k
sqrt(2/(pi p_{k+1}))): LIMIT.md 2.1. The only changes are the two coefficient FUNCTIONS: the W1 route acts through
omega_l T(./eps1) instead of theta_l sgn, the own part through Psi2_l instead of kappa_l sgn.

### 3.2 Ideal program P_eps and its Z's — PROVED from the Z rules quoted in EX.2.1 (equivalently EX.2.1b)
P_eps = the ideal program P of EX.3.1 ((I0), (I1) unchanged; sgn lines deleted) with
(I3e) H~_1 = h_1; v~_l^1 = H~_l/S_l, w~_l = W1_l v~_l^1, z~_l^1 = w~_l - eta1 s Psi1_l(b~_l), x~_l^1 = relu(z~_l^1),
      y~_l = W2_l x~_l^1, g~_l^1 = y~_l - eta2 s Psi2_l(delta~_{l+1}), H~_{l+1} = H~_l + c g~_l^1,
      Psi1_l(u) := E[q(u Z^{v~_l}/eps1) Z^{v~_l^1}],  Psi2_l(d) := E[q(d Z^{x~_l}/eps2) Z^{x~_l^1}],  S_l := (E (Z^{H~_l})^2)^1/2.
Each constant and each function is defined from Z's of EARLIER lines, so the definition is a recursion. Psi1_l, Psi2_l
are fixed (n-independent) functions with |Psi1_l| <= E|Z^{v^1}| <= 1, Lip(Psi1_l) <= E|Z^v Z^{v^1}|/eps1 <= 1/eps1,
|Psi2_l| <= E|Z^{x^1}|, Lip(Psi2_l) <= E|Z^x Z^{x^1}|/eps2 (|q| <= 1, q is 1-Lipschitz). So P_eps is a NETSOR⊤ program
with initial vectors h_1, r, matrices W1_l, W2_l and Nonlin lines that are linear combinations, relu, the step
1{. > 0} (only in m~_l), the product m~_l u~_l, and bounded Lipschitz functions. MT applies; the Borel
(discontinuous) class is needed for exactly one function, the ReLU step in the backward pass.

Z's. Time 0: EX.3.2(a)-(c) verbatim (those lines are unchanged). Time 1, by induction on l with the claim
  (J_l)  Z^{H~_l} = Z^{h_1} + c sum_{k<l} (ghat1_k + D_k),  D_k = nu_k Z^{delta_{k+1}} - eta2 s Psi2_k(Z^{delta_{k+1}}),
         Psi2_k odd; ghat1_k in the group G(W2_k); D_k measurable w.r.t. Z^r and {betahat_j : j > k}.
- S_l > 0 and omega_l in (0, 1]: D_k is independent of Z^{h~_l} (a function of Z^{h_1} and the groups G(W2_j)) and
  Z^{h~_l} is centred, so E[Z^{H~_l} Z^{h~_l}] = q0 + c^2 sum_{k<l} Cov(ghat1_k, ghat0_k) >= q0 > 0 (the covariances are
  sigma2^2 E[relu relu] >= 0, ZHat rule); Cauchy–Schwarz gives S_l >= q0/s°_l and omega_l = that/(S_l s°_l) in (0, 1].
- Psi1_l(u) = omega_l T(u/eps1). D_k (k < l) is independent of Z^{v~_l} and E D_k = 0 (odd function of a symmetric
  variable), so E[q(u Z^{v_l}/eps1) D_k] = 0; the rest of V_l is jointly Gaussian with Z^{v_l} ~ N(0,1), covariance
  omega_l; regress: E[q(uZ/eps1) V_l] = omega_l E[q(uZ/eps1) Z].
- (i): the only earlier W1_l^T-use is beta~_l, so by (ZD) Z^{w~_l} = Zhat1_l + mu_l Z^{b~_l}, mu_l = E[betahat_l V_l]/
  E (Z^{b_l})^2, and Cov(zeta_l, Zhat1_l) = sigma1^2 omega_l (ZHat). betahat_l is independent of Z^{h_1} and of all
  ghat1_k; for k < l, (betahat_l, Z^{delta_{k+1}}) is centred Gaussian with covariance (c/s°_l) gamma^2 p_{l+1}, so for
  any odd Borel Phi of linear growth E[betahat_l Phi(delta_{k+1})] = (c/s°_l) gamma^2 p_{l+1} E[delta Phi(delta)]/p_{k+1}
  (regression; no smoothness). With Phi = D_k: E[delta D_k]/p_{k+1} = nu_k - eta2 s tau_k. Divide by E b^2 =
  sigma2^2 p_{l+1}/2. (ii) follows, using T(0) = 0 on {zeta_l <= 0}.
- (iii): the only earlier W2_l^T-use is u~_l: Z^{y~_l} = ghat1_l + nu_l Z^{delta_{l+1}} with nu_l as stated; Z^{x~_l} =
  relu(zeta_l); so Psi2_l is the stated function, odd because q is. (J_{l+1}) follows. (iv) is the display above.
- Gram: for l != l', ghat1_l is centred, in G(W2_l), independent of (ghat1_l', D_l, D_l').
All pivots are those of EX.2.1b (1, sigma1^2/2, p_{l+1}, sigma2^2 p_{l+1}/2 > 0), so the same reduction to `limLaw`
applies with "sgn" replaced by the functions Psi; not run in Lean.

### 3.3 Limits in eps — PROVED (dominated convergence, induction on l; rates not proved)
(a) eps1, eps2 -> 0: T(u/eps1) -> sqrt(2/pi) sgn u, Psi2_l(d) -> kappa_l sgn d pointwise with uniform bounds, so every
    constant of 3.1 converges to that of LIMIT.md 2.1. With T1 below and EX Theorem 1 this gives, at T = 1, B = 1:
    lim_{eps->0} lim_n = lim_n lim_{eps->0} (both equal the exact-sign recursion). Not proved: uniformity in n for
    eps_n -> 0 jointly (the Lipschitz constants are 1/eps; HEURISTIC rate eps log(1/eps) from E[eps/(|X| + eps)]).
(b) eps_i -> infinity with lam_i = eta_i/eps_i fixed: eta1 omega_l T(u/eps1) -> lam1 omega_l u, eta2 Psi2_l(d) ->
    lam2 d E[relu(zeta_l) relu(z_l^1)]: the SGD recursion with per-entry rates lam_i/n on the gradient/(chi c/n)
    (LIMIT.md 5.2, "SGD (contrast)").

## 4. Coupling and the network theorem (B = 1)

Lemma C_eps (PROVED). Let Omega_0 be the event on which (i) EX Lemma OP holds for all W1_l, W2_l and all large n, and
(ii) MT's conclusion holds for P_eps and the countable family F of tests: products of two vectors of P_eps; the tents
and ramps of EX Lemma C for z~_l and u~_l; and w -> Q(u, w) for u rational and Q in {q(u w_1/eps1) w_2 on
(v~_l, v~_l^1), q(u w_1/eps2) w_2 on (x~_l, x~_l^1)}. P(Omega_0) = 1. On Omega_0: ||x - x~||_n -> 0 for every vector
of (N0), (N1), (N3e), for m_l, and o1_l ≈ Psi1_l(b~_l), o2_l ≈ Psi2_l(delta~_{l+1}); s_l -> s°_l, a_l -> 0, a_{L+1} -> 0,
S_l^n -> S_l.
Proof. (N0), (N1): EX Lemma C verbatim; it uses (R4) for m_l only (zeta_l is a nondegenerate Gaussian), and (R5) for
b_l = m_l u_l. (N3e), induction on l; assume H_l ≈ H~_l. Then S_l^n -> S_l > 0, v_l^1 ≈ v~_l^1 (R1), w_l ≈ w~_l (R2).
Outer step for W1. Apply Lemma OUT with U = b_l, W = (v_l, v_l^1), Q(u, w) = q(u w_1/eps1) w_2, F = Psi1_l:
(Q1) |Q| <= |w_2|; (Q2) |Q(u,w) - Q(u',w)| <= |u - u'| |w_1 w_2|/eps1; (F) by 3.2; (H1) the norms converge;
(H2) for rational u, (1/n) sum_j Q(u, v~_j, v~^1_j) -> Psi1_l(u) by (ii), and |Q(u, w) - Q(u, w')| <= |w_2 - w_2'| +
|w_2'| |u| |w_1 - w_1'|/eps1 with Cauchy–Schwarz moves the average from (v~, v~^1) to (v, v^1). The scalar:
|q(x/eps^n) - q(x/eps)| <= |x| |1/eps^n - 1/eps| changes o1_l by at most ||b_l||_n A_n |1/eps1^n - 1/eps1| -> 0 in ||.||_n.
So o1_l ≈ Psi1_l(b_l), and ||Psi1_l(b_l) - Psi1_l(b~_l)||_n <= ||b_l - b~_l||_n/eps1 -> 0. Hence z_l^1 ≈ z~_l^1 (R1),
x_l^1 ≈ x~_l^1 (R3), y_l ≈ y~_l (R2). Outer step for W2: the same with U = delta_{l+1}, W = (x_l, x_l^1), F = Psi2_l.
Then g_l^1 ≈ g~_l^1 and H_{l+1} ≈ H~_{l+1} (R1). QED.
No anti-concentration is used in the step: sgn(h_l), sgn(u_l), sgn(delta_{l+1}) do not occur. The only use of "no
atom" is 1{z_l > 0} at time 0.

Theorem T1 (PROVED MODULO MT). Hypotheses of 2.1, including (LH). For the network's vectors X^1..X^k among h_l, v_l, z_l, x_l, g_l,
delta_l, u_l, b_l, beta_l, m_l, r, H_l, v_l^1, w_l, z_l^1, x_l^1, y_l, g_l^1, o1_l, o2_l and every psi with
|psi(x) - psi(y)| <= C |x - y| (1 + |x| + |y|): (1/n) sum_i psi(X_i) -> E psi(Z^X) almost surely (null set depending on
psi; every coupling given EX.2.1b; in probability always), the Z's being those of 3.1. In particular
G^n_{ll'} = <U_l, U_l'>_n -> G_{ll'}, rho_1^(n) -> rho_1, makeup^2 -> sum_{l,l'} G_{ll'}/q0, f_0 -> 0.
Proof. EX Theorem 1's proof with Lemma C_eps; Z^{o1_l} = Psi1_l(Z^{b_l}), Z^{o2_l} = Psi2_l(Z^{delta_{l+1}}). QED.
Scope. L fixed; no rate; Adam's (beta1, beta2) are irrelevant at T = 1; exact ReLU is fine; a norm eps > 0 would be
a harmless change of the scalar maps (not written). Compared with EX Theorem 1 the loss enters through |chi| too
(the damping eps = epshat/|chi|), so (LH) replaces the pure sign symmetry of EX Cor. 2(c).

## 5. Theorem A at eps > 0 (statements about the recursion 3.1; s = +1 without loss, r -> -r)

Constants: e_i := eta_i/sigma_i; M^2 := sigma1^2 (1 + (1 + e1/sqrt(pi))^2); C_d := M^2 (sigma2^2 + (sigma2 + eta2/sqrt2)^2);
e_l := eps2/(sigma1 sqrt(p_{l+1})) (increasing in l), e_max := e_L = E2 sqrt(1 + a), E2 := eps2 sqrt(q0)/(sigma1 sqrt R),
a := c^2 L gamma^2/q0; m(x) := max(-1, min(1, x));
    k0 := E[1{Z > 0} min(Z, 1) min(Z/sqrt2, 1/(2 sqrt(pi)))] = 0.08612,   P1 := P(|Z| <= 1) = erf(1/sqrt2) = 0.68269.

Lemma 1e (signs; PROVED). For every l: omega_l in (0, 1], mu_l <= 0, nu_l <= 0, tau_l >= 0, and d Psi2_l(d) >= 0.
Proof. Induction on l. omega_l: 3.2. Psi2_l(d) = E[1{zeta_l > 0} q(d zeta_l/eps2) relu(z_l^1)] has the sign of d, so
tau_k >= 0; with nu_k <= 0 (k < l) this gives mu_l <= 0. On {zeta_l > 0}, z_l^1 = Zhat1_l + f(uhat_l), f(u) = mu_l u -
eta1 omega_l T(u/eps1): odd, f(u) <= 0 for u > 0; uhat_l is symmetric and independent of (zeta_l, Zhat1_l), so
p_{l+1} nu_l = (1/2) E[1{zeta_l > 0} |uhat_l| (relu(Zhat1_l + f(|uhat_l|)) - relu(Zhat1_l - f(|uhat_l|)))] <= 0. QED.

Lemma 2e (amplitude floor; PROVED). For d != 0:
  |Psi2_l(d)| >= E[1{zeta_l > 0} q(|d| zeta_l/eps2) relu(Zhat1_l)] >= sigma1 k0 q(|d| sigma1/eps2)
              >= sigma1 k0 (1 + e_l)^-1 min(|d|/sqrt(p_{l+1}), 1),
and kappa_l := E[1{zeta_l > 0} relu(z_l^1)] >= sigma1/(2 sqrt(2 pi)) (as ATTN Lemma 2).
Proof. Given (zeta_l, Zhat1_l, |uhat_l|) the sign of uhat_l is a fair coin and z_l^1 = Zhat1_l ± f(|uhat_l|) on
{zeta_l > 0}; relu is convex, so E[relu(z_l^1) | zeta_l, Zhat1_l, |uhat_l|] >= relu(Zhat1_l); the weight
1{zeta > 0} q(|d| zeta/eps2) >= 0 depends on zeta only: first inequality. Given zeta > 0, Zhat1_l ~ N(omega zeta,
sigma1^2 (1 - omega^2)), and E relu(alpha + t N) >= max(alpha, t/sqrt(2 pi)) for alpha >= 0 (Jensen; monotone in alpha).
If omega >= 1/sqrt2 this is >= zeta/sqrt2, else >= sigma1/(2 sqrt(pi)): E[relu(Zhat1_l) | zeta] >= min(zeta/sqrt2,
sigma1/(2 sqrt(pi))) for every omega in [0, 1]. Finally q(t x) >= q(t) min(x, 1) for t, x >= 0 (x >= 1: monotone;
x < 1: t x/(1 + t x) >= t x/(1 + t)), used with x = zeta/sigma1 and then with t = 1/e_l, x = |d|/sqrt(p_{l+1}). QED.

Lemma 3e (a priori bounds; PROVED). |mu_l| sigma2 sqrt(p_{l+1}) <= sqrt2 sigma1; E (z_l^1)^2 <= M^2; sup_d |Psi2_l(d)| <=
M/sqrt2; |nu_l| sqrt(p_{l+1}) <= sigma2 M;  sigma1^2 sigma2^2/(4 pi) <= sigma2^2 E relu(z_l^1)^2 + E D_l^2 <= C_d.
Proof. ATTN Lemma 3 with |omega_l T| <= sqrt(2/pi) in place of theta_l <= sqrt(2/pi): E[Zhat1_l 1{zeta_l > 0} f(uhat_l)]
= 0 (f odd, uhat symmetric, independent), so E (z^1)^2 = sigma1^2 + E[1{zeta > 0} f(uhat)^2] <= sigma1^2 + (sigma1 +
eta1/sqrt(pi))^2. |Psi2_l| <= E[1{zeta > 0} relu(z^1)] <= M/sqrt2. Lower bound: E relu(z^1)^2 >= 2 kappa_l^2. QED.

Lemma 4 (odd functions of a correlated Gaussian pair; PROVED). Let (X, Y) be standard Gaussian with correlation
r in [0, 1) and f, g odd. Then E[f(X) g(Y)] = E[ f(|X|) g(|Y|) tanh(r |X||Y|/(1 - r^2)) ]. Consequently, if f >= f0 >= 0
and g >= g0 >= 0 on (0, infinity) (odd extensions), E[f(X) g(Y)] >= E[f0(X) g0(Y)] >= 0; and E[m(X) m(Y)] >= P1^2 r.
(In Theorem A_eps, r_{ll'} < 1 because c > 0.) Proof. Given (|X|, |Y|) = (x, y) the four sign patterns have weights proportional to exp(± r x y/(1 - r^2)); equal
signs minus opposite signs is tanh. Mehler: E[m(X) m(Y)] = sum_k r^k c_k^2 >= r c_1^2, c_1 = E[m(X) X] = P(|X| <= 1). QED.

Theorem A_eps (PROVED for the recursion; for networks PROVED MODULO MT via T1). T = 1, B = 1, probe = train, L >= 2,
c > 0, eta1 >= 0, eta2 > 0, eps1, eps2 > 0 (eps_i = epshat_i/|chi|).
(a) D_l = -psi_l(delta_{l+1}), psi_l(x) = |nu_l| x + eta2 Psi2_l(x) odd with psi_l >= 0 on (0, infinity) (and
    nondecreasing: q is increasing). For l != l':
      E[D_l D_l'] >= eta2^2 E[Psi2_l(delta_{l+1}) Psi2_l'(delta_{l'+1})]
                 >= eta2^2 sigma1^2 k0^2 P1^2 r_{ll'}/((1 + e_l)(1 + e_l')) > 0.
    Every term of E[D_l D_l'] (dot-dot, dot-own, own-own) is >= 0: no cancellation at any lr or eps.
(b) rho_1(L; c) >= c1_eps := (sqrt2/3) k0^2 P1^2 e2^2 / ( [1 + (1 + e1/sqrt(pi))^2] [1 + (1 + e2/sqrt2)^2] (1 + e_max)^2 )
                         = 1.63e-3 e2^2 / ( [..][..] (1 + E2 sqrt(1 + a))^2 ),      J >= 1 + c1_eps (L - 1).
    The floor does not depend on eps1, q0/R beyond E2, or eta1 beyond the bracket. It is uniform in L and c on
    {a <= a_max}: both engine ends (c = c0 L^-1/2: a = c0^2 gamma^2/q0; c = c0/L: a -> 0). It is NOT uniform in c at
    fixed eps2 as a -> infinity: delta shrinks like (1 + a)^-1/2, so the damping grows. (Exact sign: uniform in c.)
    This is proved of the FLOOR only. That the true rho_1 -> 0 as c -> infinity at fixed eps2 is NUMERICAL (referee's
    `cs.py`, L = 8, e = 1, eta = (.5, .7): rho_1 = .068, .039, .011, .0013, .0001 at c = .5, 2, 8, 32, 128, against
    .183 -> .130 at e = 0); D_eps carries e^{2a} and does not show it.
(c) Makeup: makeup^2 = c^2 L d^2 J/q0 with d^2 in [sigma1^2 sigma2^2/(4 pi), C_d] and J in [1 + c1_eps (L - 1), L].
Proof. (a) Lemma 1e gives the form of psi_l. Apply Lemma 4 to the standardised pair (correlation r_{ll'} in (0, 1)) and
the three products of the nonnegative-on-(0, inf) odd functions |nu| x, eta2 Psi2: each is >= 0; keep own-own, bound
it below by Lemma 2e (f0 = eta2 sigma1 k0 (1 + e_l)^-1 m) and Lemma 4's last claim. (b) (1 + e_l)^-1 >= (1 + e_max)^-1;
sum_{l != l'} r_{ll'} >= 2 sum_{l<l'} sqrt(l/l') >= sqrt2 L (L - 1)/3 (ATTN 1.2(b)); denominator (L - 1) L C_d (Lemma 3e);
C_d = sigma1^2 sigma2^2 [..][..]. (c) Lemma 3e. QED.
Constants are loose (as c1 was): the min-tricks lose a factor 7 against ATTN's c1 as eps -> 0. NUMERICAL
(`verify_bounds.py`, 360 configurations: 3 sigma pairs x 4 eta pairs x c in {.05, .5, 2} x L in {4, 16} x 5 eps pairs):
max(nu_l, mu_l) = 0.0; min rho_1/c1_eps = 745; min E[D_l D_l']/bound = 13.4; min tau_l/bound = 2.9; min C_d/diag = 6.9.
S_eps: min |<r, sum U>|/bound = 4.2 (same scan). D_eps (`verify_upper.py`, 540 configurations): min K_D/||D_l|| = 2.02.

## 6. The rho = 0 end and where eps changes the picture

Proposition S_eps (step-one displacement, lower bound; PROVED, recursion). Any c > 0, L >= 1, eta2 > 0:
  |<r, sum_l U_l>| >= c L eta2 sigma1 sqrt(R) (2 k0 P1/3)/(1 + e_max),  hence
  ||h^(1)_{L+1} - h_1|| >= c L eta2 sigma1 (2 k0 P1/3)/(1 + e_max)       (2 k0 P1/3 = 0.0392).
Proof (HORIZON II.1 with Psi2). <r, U_l>/c = E[Z^r D_l] (ghat1_l is independent of Z^r). (Z^r, delta_{l+1}) is centred
Gaussian with covariance R/s°_{L+1}, so E[Z^r Phi(delta_{l+1})] = (R/s°_{L+1}) E[delta Phi(delta)]/p_{l+1}: E[Z^r D_l] =
(R/s°_{L+1})(nu_l - eta2 tau_l), both terms <= 0 (Lemma 1e). By Lemma 2e, tau_l >= sigma1 k0 (1 + e_l)^-1
E[|X| min(|X|, 1)]/sqrt(p_{l+1}) with X standard, and E[|X| min(|X|, 1)] = E[X^2; |X| <= 1] + E[|X|; |X| > 1] = P1. So
-<r, U_l>/c >= eta2 sigma1 k0 P1 sqrt(R) sqrt(q_{l+1}/q_{L+1})/(1 + e_max) >= (same) sqrt(l/L); sum_l sqrt(l/L) >= 2L/3;
Cauchy–Schwarz for the norm. QED.

Proposition D_eps (damped regime, upper bound; PROVED, recursion). With E1 := eps1 sqrt(q0)/(sigma2 sqrt R),
E2 as above, a = c^2 L gamma^2/q0:
  ||D_l|| <= e^{2a} ( sigma2 eta1/E1 + eta2 M/(sqrt2 E2) ) =: K_D  for all l,   so   ||c sum_l D_l|| <= c L K_D,
  makeup^2 <= [ c^2 L sigma2^2 M^2 + (c L K_D)^2 ]/q0,   J <= 4 pi (sigma2^2 M^2 + L K_D^2)/(sigma1^2 sigma2^2).
Proof. q(x) <= |x| gives |T(t)| <= |t| and |Psi2_l(d)| <= |d| E[relu(zeta) relu(z^1)]/eps2 <= |d| sigma1 M/(sqrt2 eps2),
hence tau_k <= B' := sigma1 M/(sqrt2 eps2). From the proof of Lemma 1e (the symmetrisation over sgn uhat carries a factor 1/2, P(zeta > 0) = 1/2, and
|relu(x + f) - relu(x - f)| <= 2|f|), p |nu_l| <= (1/2) E[|uhat| |f(|uhat|)|]; the factor 1/2 is dropped below (true,
loose): p |nu_l| <= (|mu_l| +
eta1/eps1) sigma2^2 p, i.e. |nu_l| <= sigma2^2 (|mu_l| + eta1/eps1). With S_l s°_l >= q0: |mu_l| <= (c^2 sigma1^2/q0)
sum_{k<l} (|nu_k| + eta2 B'). So y_l := |nu_l| + eta2 B' satisfies y_l <= (sigma2^2 eta1/eps1 + eta2 B') + (2a/L)
sum_{k<l} y_k (c^2 sigma1^2 sigma2^2/q0 = 2a/L), and by the discrete Gronwall inequality y_l <= (sigma2^2 eta1/eps1 +
eta2 B') e^{2a}. Then ||D_l|| <= (|nu_l| + eta2 B') sqrt(p_{l+1}) = y_l sqrt(p_{l+1}) <= sqrt(R/q0)(sigma2^2 eta1/eps1 + eta2 B')
e^{2a} = K_D. The noise parts are mutually orthogonal, orthogonal to the D's, with variance <= sigma2^2 M^2; J = Q/D
with D >= c^2 L sigma1^2 sigma2^2/(4 pi) (Lemma 3e). QED.

Corollary W (where eps changes the picture; PROVED (recursion) from S_eps and D_eps; T >= 2 OPEN). Hypotheses, all
used: T = 1, B = 1, probe = train, frozen embedding and read, width first at fixed L (the recursion 3.1); eta2 > 0
(lower bound; with eta2 = 0, eta1 > 0 there is no lower bound, as in round 1); a <= a_max (both constants); E1 and
E2 of common order E (upper bound; automatic on the engine path, where both groups share one epshat). E is eps
over the gradient's entry scale, E = epshat sqrt(q0)/(|chi| sigma sqrt R) up to the sigma's. Then
    ||c sum_l D_l|| = Theta( c L/(1 + E) ),   and at c = c0 L^-1/2 the step-one displacement is bounded in L iff E >~ sqrt(L),
with constants depending on (eta_i, sigma_i, a_max) only (lower bound: S_eps, needs eta2 > 0 and only E2; upper:
the smaller of D_eps's c L K_D, which needs E1 and E2 large together, and the trivial c L sqrt(C_d) of Lemma 3e).
Let c = c0 L^-alpha (alpha >= 1/2) and eps_A = (const/n) L^-beta, so E = E0 L^(alpha - beta):
- beta = alpha (THE ENGINE, both ends, section 1): E is depth-free. At alpha = 1/2 the displacement is
  Theta(sqrt L) with a constant damped by 1/(1 + E0): the sqrt(L) growth of the rho = 0 end stays for every base eps.
  At alpha = 1 it is Theta(1).
- beta < alpha: E -> infinity, the step is SGD-like (3.3(b)) and the displacement is Theta(L^(1 - 2 alpha + beta)).
  At alpha = 1/2: Theta(L^beta). It is bounded in L iff beta <= 0: the STEP-ONE displacement of the rho = 0 end is
  bounded exactly when eps is depth-free or grows with depth while the gradient shrinks like L^-1/2, i.e. when
  E >~ sqrt(L) (eps at least sqrt(L) times the gradient entry). This is a step-one statement; round 2's open item
  (growth at T = 2, 5, 20) is untouched. Then J = O(1 + L/E^2) = O(1) (D_eps), rho_1 = O(1/L): the writes are no longer
  coherent enough to matter, and the per-entry step is ~ eta |g|/eps = O(L^-1/2), not Theta(1): the cure is a
  smaller step, not a different direction. If only eps2 is raised (E1 = O(1), eta1 > 0) D_eps does not apply. In TP VI's
  bookkeeping this is an effective update exponent gamma_eff = alpha - beta = 1/2 at alpha = 1/2, consistent with
  `docs/papers/tp6.md:147` ("stable during training iff alpha + gamma >= 1") and `:161` (f_1 = Theta(L^(1 - alpha -
  gamma)), linear SGD); an analogy, the two models differ.
- beta > alpha: E -> 0, exact-sign behaviour.
At the engine's defaults E0 ~ 1e-11; a depth-free shipped eps would start to damp only at sqrt(L) ~ 1e11. With a
user base eps of order the gradient (E0 ~ 1) nothing changes in the exponents, only constants (e.g. rho_1 /(1 + E0)^2).
NUMERICAL: section 9 [G].

## 7. B >= 2 (T = 1)

### 7.1 Network
Inputs b = 1..B' (B' >= B): h_1^b with coordinates iid over i and jointly centred Gaussian over b, covariance Sigma^1
(PSD, Sigma^1_bb > 0); the first B are trained on, all B' are probed (so probe != train is included, also for B = 1).
(N0) for b <= B', (N1) for b <= B. Loss (1/B) sum_{b<=B} l_b(f^b), chi_b^n = l_b'(f_0^b). Gradients (checked against autograd):
dLoss/dW2_l = (c/n) G2, G2_ij = (1/B) sum_b chi_b delta^b_{l+1,i} x^b_{l,j}; dLoss/dW1_l = (c/n) G1, G1_ij = (1/B) sum_b
chi_b b^b_{l,i} v^b_{l,j}. Step (shipped Adam, eps_A = epshat c/n): W' = W - (eta/n) [q(G_ij/epshat)]_ij; exact sign:
[sgn G_ij]_ij. Time-1 pass for each probe p: z_l^{1,p} = W1_l v_l^{1,p} - eta1 o1^p, o1^p_i = (1/n) sum_j Qfn(G1_ij)
v^{1,p}_{l,j}; g_l^{1,p} = W2_l x_l^{1,p} - eta2 o2^p, o2^p_i = (1/n) sum_j Qfn(G2_ij) x^{1,p}_{l,j}. Assumed: chi_b^n -> chi_b
(l_b' continuous at 0).
Ideal program P_B: (I0) for b <= B', (I1) for b <= B (all forward lines first), then for each probe the lines (I3e) with
  Psi1^p_l(u) := E[ Qfn( (1/B) sum_b chi_b u_b Z^{v^b_l} ) Z^{v_l^{1,p}} ],   Psi2^p_l(d) := E[ Qfn( (1/B) sum_b chi_b d_b Z^{x^b_l} ) Z^{x_l^{1,p}} ],
  z~_l^{1,p} = w~_l^p - eta1 Psi1^p_l((b~^b_l)_b),  g~_l^{1,p} = y~_l^p - eta2 Psi2^p_l((delta~^b_{l+1})_b),
Qfn = q(./epshat) or sgn. Its Z's (TP III rules, pseudo-inverse form (ZD) of EX.2.1, no rank condition): time 0 as in
EX.3.2(a)-(b) for each b, jointly Gaussian over b with ALL dot terms zero (same two independence arguments:
E[ghat0^{b'}_l Z^{delta^b_{l+1}}] = 0; E[zeta^{b'}_l 1{zeta^b_l > 0} uhat^b_l] = 0), so Z^{delta^b_{l+1}} = Z^r/s°^b_{L+1} +
sum_{k>l} (c/s°^b_k) betahat^b_k; time 1: Z^{w^p_l} = Zhat^{w,p}_l + sum_b mu_l^{p,b} Z^{b^b_l}, Z^{y^p_l} = ghat^{1,p}_l + sum_b
nu_l^{p,b} Z^{delta^b_{l+1}} (coefficients = pseudo-inverse regressions). This is LIMIT.md 5.3 with q in place of sgn.
No closed forms are claimed for B >= 2.

### 7.2 Theorem T2 (eps > 0; PROVED MODULO MT)
For every fixed B' >= B >= 1, epshat_1, epshat_2 > 0, any PSD Sigma^1 with positive diagonal (repeated, dependent,
antipodal inputs allowed), any limit loss derivatives chi_b (zero allowed; if all vanish, |q| <= |chi^n||a_i b_j|/epshat
makes the outer terms vanish in ||.||_n and the limit is the no-step recursion): the conclusion of T1 holds for all
vectors of the B-network, with the Z's of P_B. Via the Lean theorem read "`limLaw` of P_B": EX.2.1b's identification
of `limLaw` with the Z rules used nonzero pivots, and its equality with the pseudo-inverse form (ZD) at zero pivots
(repeated inputs, singular Gram) is NOT written anywhere; via TP III's text no rank assumption is needed
(`docs/papers/tp3.md:136`).
Proof. Lemma C_eps's proof. Time 0: per input, (R4) for m^b_l only (zeta^b_l ~ N(0, sigma1^2)). Outer steps: Lemma OUT
with U = (b^b_{l,i})_b, W = ((v^b_{l,j})_b, v^{1,p}_{l,j}), Q(u, w) = q((1/(B epshat)) sum_b chi_b u_b w_b) w_y: (Q1) |Q| <=
|w_y|, (Q2) Lam = max|chi|/(B epshat); the scalars chi_b^n -> chi_b move the output by O(||U||_n A_n max|chi^n - chi|);
same for W2. The time-1 scalars are the norms S^{p,n}_l -> S^p_l > 0 (S^p_l s°^p_l >= E[Z^{H^p_l} Z^{h^p_l}] >= Sigma^1_pp
> 0: the drift is independent of Z^{h^p_l} and the hat covariances are >= 0, as in 3.2). QED.

### 7.3 Lemma OUT-SGN and Theorem T3 (eps = 0, B >= 2)
Lemma OUT-SGN (PROVED; deterministic given the listed limits). Arrays U_i, U~_i in R^B, W_j, W~_j in R^B, Y_j, Y~_j
in R and indicators D_i, D~_i, E_j, E~_j in {0, 1} with: ||U - U~||_n, ||W - W~||_n, ||Y - Y~||_n -> 0; #{D != D~}/n,
#{E != E~}/n -> 0; U_i . W_j != 0 implies D_i = E_j = 1; the empirical averages of the ideal arrays converge to those
of limit laws (D°, U°), (E°, W°, Y°) with finite second moments for the countably many tests used below (bounded
Borel or of quadratic growth; kap in {1/j}); almost surely U° = 0 on {D° = 0} and W° = 0 on {E° = 0}; and
 (NA) (law(D°, U°) x law(E°, W°)) { D = 1, E = 1, U . W = 0 } = 0.
Then with y_i := (1/n) sum_j sgn(U_i . W_j) Y_j and F_0(u) := E[sgn(u . W°) Y°]:  ||y - F_0(U~)||_n -> 0.
Proof. For kap > 0 let q_kap(t) = t/(|t| + kap), t_kap(t) = kap/(|t| + kap) (1/kap-Lipschitz, in (0, 1]); |sgn t -
q_kap(t)| = t_kap(t) 1{t != 0}. Put y^kap_i = (1/n) sum_j q_kap(U_i . W_j) Y_j and F_kap(u) = E[q_kap(u . W°) Y°].
(1) |y_i - y^kap_i|^2 <= ||Y||_n^2 (1/n) sum_j D_i E_j t_kap(U_i . W_j) (Cauchy–Schwarz, t_kap^2 <= t_kap). Averaging over
i and replacing D, E by D~, E~ (error <= ||Y||_n^2 (#{D != D~} + #{E != E~})/n -> 0): (1/n) sum_i D~_i t_i with t_i :=
(1/n) sum_j E~_j t_kap(U_i . W_j). Lemma OUT (Q(u, (w, e)) = e t_kap(u . w): bounded by 1, Lam = 1/kap; (H2) from the
ideal arrays and ||W - W~||_n -> 0) gives ||t - F'_kap(U)||_n -> 0, F'_kap(u) := E[E° t_kap(u . W°)], which is
Lipschitz, so ||F'_kap(U) - F'_kap(U~)||_n -> 0 and (1/n) sum_i D~_i F'_kap(U~_i) -> varpi(kap) := (law x law)[D E
t_kap(U . W)]. So limsup_n ||y - y^kap||_n^2 <= E (Y°)^2 varpi(kap).
(2) ||y^kap - F_kap(U)||_n -> 0 (Lemma OUT) and ||F_kap(U) - F_kap(U~)||_n -> 0 (Lipschitz).
(3) ||F_kap(U~) - F_0(U~)||_n^2 -> E|F_kap(U°) - F_0(U°)|^2 (a bounded Borel test of the ideal array), and for every u,
|F_kap(u) - F_0(u)|^2 <= E (Y°)^2 E[t_kap(u . W°) 1{u . W° != 0}] <= E (Y°)^2 1{u != 0} E[E° t_kap(u . W°)] (W° = 0 off
{E° = 1}); integrating over U° (U° = 0 off {D° = 1}): E|F_kap(U°) - F_0(U°)|^2 <= E (Y°)^2 varpi(kap).
(4) varpi(kap) -> (law x law){D = E = 1, U . W = 0} = 0 as kap -> 0 (dominated convergence, (NA)). QED.

Theorem T3 (PROVED MODULO MT). B' >= B >= 1, exact sign step, chi_b^n -> chi_b != 0 for all b <= B, and for every l
 (NA1_l) (law((Z^{b^b_l})_b) x law((Z^{v^b_l})_b)) { u != 0, sum_b chi_b u_b w_b = 0 } = 0,
 (NA2_l) (law((Z^{delta^b_{l+1}})_b) x law((Z^{x^b_l})_b)) { w != 0, sum_b chi_b u_b w_b = 0 } = 0.
Then the conclusion of T1 holds with the Z's of P_B (Qfn = sgn). (NA1), (NA2) hold whenever Sigma^1 is positive
definite. For B = 1 this is EX Theorem 1 (with probes added).
Proof. Lemma C's induction with Lemma OUT-SGN at the two outer steps. W1: U_i = (b^b_{l,i})_b, D_i = max_b m^b_{l,i}
(b_i != 0 forces some mask on), W_j = (chi^n_b v^b_{l,j})_b, E = 1, Y = v^{1,p}_l; the masks are 0/1 vectors with
||m^b - m~^b||_n -> 0, so #{D != D~}/n -> 0; in the limit {D° = 1} = {U° != 0} almost surely (uhat^b != 0 a.s.), so (NA) =
(NA1). W2: U_i = (delta^b_{l+1,i})_b, D = 1, W_j = (chi_b^n x^b_{l,j})_b, E_j = max_b m^b_{l,j} (chi_b^n != 0 for large n),
Y = x^{1,p}_l; (NA) = (NA2). The ideal Nonlin lines F_0 are bounded Borel functions: MT's Borel class is now used for
them too. Sufficient condition: Sigma^l := Cov((Z^{h^b_l})_b) = Sigma^1 + c^2 sum_{k<l} Cov((ghat0^b_k)_b) >= Sigma^1 > 0, so
(zeta^b_l)_b and (Z^{v^b_l})_b are nondegenerate Gaussian vectors. (NA1): given u != 0, sum_b chi_b u_b Z^{v^b} is a
nondegenerate Gaussian. (NA2): almost surely every delta^b_{l+1} != 0 (variance p^b_{l+1} > 0); given such u and a
nonempty active set S, sum_{b in S} chi_b u_b zeta^b is a nondegenerate Gaussian, so it vanishes with probability 0;
sum over the finitely many S. QED.
What blocked this in round 2 (EX.8: "entrywise sgn of a sum ... not covered") was the search for a rank-one
structure. None is needed: the row function u -> E[sgn(u . W) Y] is all the limit uses, and the n x n array enters
only through the pair count (1/n^2) #{(i,j): 0 < |U_i . W_j| <= kap}, which Lemma OUT controls. What still fails: an
input pair with Sigma^1 singular and cancelling chi (then G == 0 on a set of entries of positive limit mass while
finite-n fluctuations may set the sign), and chi_b = 0 for a trained input; these are the batch analogues of EX.7.

### 7.4 Theorem A for B >= 2: what survives
(a) PROVED (limit of T2/T3). For a probe p and l != l': G^p_{ll'} = c^2 E[D^p_l D^p_{l'}], D^p_l := sum_b nu_l^{p,b}
    delta^b_{l+1} - eta2 Psi2^p_l((delta^b_{l+1})_b), an odd function of the Gaussian vector (delta^b_{l+1})_b; G^p_ll = c^2 (Var
    ghat^{1,p}_l + E (D^p_l)^2). (ghat^{1,p}_l is centred, in G(W2_l), independent of all D's.)
(b) PROVED. The ReLU-mean amplitude floor survives for every B and every chi: z_l^{1,p} = Zhat^{w,p}_l + P((uhat^b_l)_b),
    P odd under the joint flip (the dot term is linear in the uhat^b, Psi1^p_l is odd), (uhat^b_l)_b is a centred
    Gaussian vector independent of ((zeta^b_l)_b, Zhat^{w,p}_l); so for any weight w >= 0 of the zeta's,
    E[w relu(z_l^{1,p})] >= E[w relu(Zhat^{w,p}_l)]  (Jensen, as Lemma 2e).
(c) PROVED (eps > 0). One-signed loss derivatives (chi_b >= 0 for all b, chi_p > 0, p <= B): the own part of every
    block is coherent with r:  E[Z^r Psi2^p_l(delta_{l+1})] = sum_b (R/s°^b_{L+1}) E[d_b Psi2^p_l] >= (R/s°^p_{L+1}) E[d_p Psi2^p_l] > 0,
    d_b Psi2^p_l(d) = (chi_b/(B epshat2)) E[q'(.) relu(zeta^b_l) relu(z_l^{1,p})] >= 0 (Gaussian integration by parts in the
    vector (delta^b_{l+1})_b, Psi2 Lipschitz; q' > 0). For the top block l = L (all delta^b_{L+1} = Z^r/s°^b_{L+1} collinear)
    this is explicit: Psi2^p_L = sgn(Z^r) K(|Z^r|), K(t) >= E[1{zeta^p > 0} q(t chi_p zeta^p/(B epshat2 s°^p_{L+1}))
    relu(Zhat^{w,p}_L)] >= sigma1 k0 q(t chi_p sigma1/(B epshat2 s°^p_{L+1})) by (b) and Lemma 2e.
    With mixed signs the top-block own part is E'[q(Z^r sbar'/(B epshat2)) x'^{1,p}], sbar := sum_b (chi_b/s°^b_{L+1})
    relu(zeta^b_L): its coherence with r is the sign-mean of sbar weighted by the probe's feature, the batch form of
    round 2's sbar (`attention/ATTN2.md:29-32`), and it can vanish.
(d) COUNTEREXAMPLE (PROVED for eps > 0): no floor rho_1 >= c1(B) > 0 uniform over batches. B = 2, h_1^1 = h_1^2
    (allowed by T2). (i) eps > 0, any losses whose LIMIT derivatives cancel, chi_2 = -chi_1: by T2 the limit is the
    no-step recursion (the limit gradient array vanishes), so rho_1^(n) -> 0. (ii) eps = 0: only for losses that
    cancel exactly at every n (l_2' = -l_1' identically, e.g. the linear losses of `net_eps.py`): then G1 = G2 = 0
    at every n, no step. For MSE with labels +-y, chi_1^n + chi_2^n = 2 f_0 != 0 and the exact-sign step is a full
    rank-one sign step: not a counterexample. NUMERICAL (section 9 [B']): with
    correlation 0.9, 0.99 and chi = (1, -1), rho_1 = 0.00 +- 0.005 at eps-hat = 1 (0.14 for chi = (1, 1) at eps = 0).
(e) GAP: rho_1 >= c1 > 0 (or the step-one sqrt(L) bound) for one-signed batches of DISTINCT inputs. The proved
    cases are only those that reduce to B = 1 (all trained inputs equal: G = mean(chi) a (x) b, Theorem A_eps with
    chi -> mean chi != 0). Missing step, exactly: a batch version of Lemma 1e, i.e. the sign of the dot coefficients
    sum_b nu_l^{p,b}/s°^b_{L+1} (W2(0) re-reading the changed features) and of the mu_l^{p,b}. They are pseudo-inverse
    regressions on B correlated directions; an entrywise sign induction fails because the inverse of a positive
    Gram matrix has mixed signs. Also missing for B >= 2: positivity of the pair kernels E[D^p_l D^p_l'] (Lemma 4 is
    one-dimensional: odd functions of positively correlated Gaussian VECTORS can be negatively correlated).

## 8. Hypothesis table (network statements; "T1/T2/T3" = the theorems above)

| Hypothesis | eps > 0 (T1, T2) | eps = 0 (EX Thm 1, T3) | Theorem A_eps / S_eps |
|---|---|---|---|
| Gaussian h_1 | needed: initial vector of the program (MT's setup). No longer needed for a no-atom of sgn(h_l) | needed for both | same |
| Gaussian r | needed as initial vector only; the no-atom of sgn(delta) is gone | needed for both | Stein/regression in (r, delta) uses it |
| c > 0 | c = 0: no gradient; c < 0 by symmetry (not written) | same | same |
| frozen embedding and read | kept. A trained embedding adds one more outer step of the same kind (U = delta_1, W = input coordinates): GAP, not written | GAP as round 2 | changes Lemma 1e's induction base: not covered |
| probe = train | DROPPED for the network limit (7.1: extra probes) | DROPPED (T3 with B' > B; under (NA)) | needed (omega_l, Lemma 2e use the probe's own masks) |
| B = 1 | DROPPED (T2: any fixed B, no condition) | DROPPED under (NA) (T3); fails/open for singular kernels with cancelling chi | needed; B >= 2: 7.4 |
| Adam eps | any fixed eps > 0 outside the root; limit eps -> 0 of the recursion commutes at T = 1, B = 1 | - | floor /(1 + e_max)^2 |
| loss | T1: (LH), i.e. l' continuous at 0 and l'(0, y) != 0 (|chi| enters the damping). T2: l_b' continuous at 0, chi_b = 0 allowed | l'(0) != 0 (every trained b) | chi != 0 |
| norm eps | RMS norm without eps; a norm eps is a Lipschitz change (not written) | same | not covered |
| L fixed, width first | yes; no uniformity in L, no rate | same | recursion bounds are uniform in L for a <= a_max |
| a = c^2 L gamma^2/q0 bounded | not needed | not needed | NEW: needed for a c-uniform floor at fixed eps (exact sign: not needed) |
Adam details assumed: zero-initialised moments, bias correction on both (so step one is g/(|g| + eps) for every
beta1, beta2 in [0, 1)); eps added to sqrt(v_hat); one eps per parameter group, proportional to c/n; no weight decay;
T = 1 only (at T >= 2 the betas matter, Q_t is still Lipschitz in the gradient history for eps > 0
(`claims/adam_limit.py:28-37`), and the remaining obstacle is the no-atom of the time-t pre-activations: GAP as EX.8).

## 9. Numerical record (not an input to any proof). Scripts: `rec_eps.py` (recursion 3.1 by quadrature), `net_eps.py`
(direct network, actual g/(|g| + eps_A)), `check_b1.py`, `growth.py`, `check_b.py`, `check_b2.py`, `verify_bounds.py`.
e denotes epshat with chi = 1 (eps1 = eps2 = e). float32 weights, 3 seeds, mean +- sd over seeds.

[A] B = 1, L = 4, c = .5, sigma = (1.2, 1.3), eta = (.5, .7), q0 = R = 1 (`check_b1.out`):
| e | recursion rho_1, makeup^2, <r, sum U> | n = 500 | n = 2000 |
|---|---|---|---|
| 0 | .1435, 2.459, -.925 | .157 +- .013, 2.47 +- .15, -.871 +- .058 | .141 +- .007, 2.54 +- .08, -.943 +- .015 |
| .01 | .1406, 2.411, -.910 | .153 +- .014, 2.41 +- .15, -.856 +- .058 | .138 +- .007, 2.48 +- .07, -.928 +- .016 |
| 1 | .0534, 1.576, -.514 | .058 +- .015, 1.53 +- .09, -.466 +- .058 | .050 +- .004, 1.61 +- .03, -.526 +- .017 |
| 10 | .0037, 1.239, -.130 | .003 +- .008, 1.19 +- .04, -.100 +- .053 | .000 +- .003, 1.26 +- .003, -.134 +- .024 |
(The recursion at e = 0 gives .1435; EX.9 quotes .1442 from 2e6 particles.)

[G] rho = 0 end, c = L^-1/2, eta = (.5, .7), sigma = 1 (`growth.out`; recursion; drift^2 = ||c sum D||^2/q0):
| eps law | L = 4 | 16 | 64 | 128 |
|---|---|---|---|---|
| e = 0: makeup^2 | 1.25 | 2.65 | 6.28 | 9.89 |
| e = 1 (engine: ratio depth-free): makeup^2; drift^2 | .69; .17 | 1.13; .61 | 2.36; 1.84 | 3.54; 3.03 |
| e = 10 (engine): drift^2; rho_1 | .009; .0045 | .039; .0049 | .152; .0047 | .287; .0045 |
| e = (L/4)^1/4 (beta = 1/4): drift^2 | .17 | .46 | 1.09 | 1.58 |
| e = (L/4)^1/2 (eps depth-free, beta = 0): makeup^2; drift^2 | .69; .17 | .85; .33 | 1.04; .53 | 1.13; .63 |
| e = L/4 (beta = -1/2): drift^2 | .17 | .15 | .071 | .041 |
Depth-free ratio: drift^2 grows at every e, x1.6-1.9 per doubling over L = 64..128 (L^0.7-0.9; the proved order is
L), rho_1 falls slowly or stays flat.
Depth-free eps: bounded (D_eps); numerically still rising slowly at L = 128 (drift^2 +18% from L = 64). Network, n = 2000: e = 1: makeup^2 = .71 +- .01, 1.17 +- .04, 1.60 +- .06 at L = 4, 16, 32
(recursion .69, 1.13, 1.60); e = sqrt(L/4): .71, .88 +- .03, .95 +- .03 (recursion .69, .85, .94).

[B] Outer LLN at block 2 (W2 step), B = 2 and 4, input correlation .3: relative L2 gap between the network's own
part o2 and F_hat(U_i) computed from the COLUMNS OF AN INDEPENDENT NETWORK (`check_b.out`), n = 500 / 2000 / 4000:
chi = (1, 1): e = 1: .159 / .041 / .031; e = 0: .169 / .037 / .030.   chi = (1, -.6): e = 1: .191 / .042 / .025; e = 0: .214 / .041 / .034.
chi = (1, .8, .6, 1.2): e = 1: .081 / .032 / .026; e = 0: .102 / .029 / .021.
chi = (1, -.8, .6, -1.2), 6 seeds, absolute gap (`check_b2.out`), n = 500 / 1000 / 2000 / 4000: e = 1: .0112 / .0081 /
.0050 / .0033 (||o2||_n = .05); e = 0: .048 / .041 / .023 / .018 (||o2||_n = .26). (The 3-seed relative figure for
this case in `check_b.out` is not monotone, .045 at 2000 and .085 at 4000; the 6-seed run is.)
[B'] rho_1, probe = example 0, n = 2000: chi = (1, 1), corr .3: .033 +- .005 (e = 1), .137 +- .004 (e = 0);
chi = (1, -1), corr .3 / .9 / .99: e = 1: .010 / -.003 / -.007 (+- .005 to .007); e = 0: .071 / .028 / .024;
chi = (1, 1, 1, 1): .021 +- .010 (e = 1), .137 +- .009 (e = 0); chi = (1, -1, 1, -1): -.002 +- .010 (e = 1), .052 +- .006 (e = 0).
No B >= 2 recursion was implemented: [B], [B'] test the lemma and show trends; they do not test 7.1's Z-system. The row chi = (1, -.8, .6, -1.2) still has a ~7% relative gap at n = 4000 at both e:
decreasing, far from converged.

## 10. Open, precisely
- 7.4(e): the batch sign lemma; pair-kernel positivity for B >= 2.
- T >= 2 (no-atom of time-t pre-activations for relu'; Adam memory); trained embedding / read; norm eps; rates;
  uniformity in L; non-Gaussian h_1, r. Joint limits eps_n -> 0.
- Lean: nothing here is formalised. Closest existing pieces: `Outer.outer_lln` (Lemma OUT, in probability),
  `AdamBatch.CloseInd` (the induction's shape), `netsor_measurable_master_rate_identity` (MT). The `limLaw`
  identification for P_eps and P_B is on paper (3.2, 7.1), as in round 2; for P_B at zero pivots it is not written at all (7.2).
- Not checked by me: paper quotes against the TeX (`references/` absent); `Outer.outer_lln`'s proof (statement read only).

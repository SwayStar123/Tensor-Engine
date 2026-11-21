# EXCHANGE.md — the width limit of the one-sign-step network is the recursion (T = 1, B = 1)

Status. Theorem 1 and Corollary 2(a), (c): PROVED MODULO the NETSOR⊤ Master Theorem for Borel polynomially bounded
nonlinearities and tests (TP III `thm:NetsorTMasterTheorem` [N:186-200] with the derivative-free ZDot of
`rem:ExpectationPartialDer` [N:222-231]), for Gaussian h_1, Gaussian r, c > 0; almost surely under every coupling
for which that theorem holds almost surely, in probability under every coupling. Corollary 2(b) (Theorem A for
networks): the same, and modulo ATTN.md 1.2 (rho_1 >= c1 for the recursion). The statement: the exact network (exact
sgn with sgn(0) = 0, exact ReLU with relu'(z) = 1{z > 0}, RMS norm, rank-one sign step, second forward pass, h_1 and
r with iid Gaussian coordinates) converges to the recursion of LIMIT.md 2.1 for every fixed L, c > 0, eta1, eta2 >= 0,
q0, R, sigma1, sigma2 > 0. No smoothing is used; the new piece is a deterministic coupling lemma that removes the
network's data-dependent scalars. The external statement reduces to the repo's Lean theorem
`netsor_measurable_master_rate_identity` plus an identification of its limit (2.1b, the referee's). Open: section 8.

Labels: PROVED (complete proof here) / PROVED MODULO (a cited result, quoted with its source lines, hypotheses
checked) / GAP. Source quotes are from the repo's paper transcriptions (`docs/papers/*.md`, which carry the TeX
anchors `[N:..]`, `[P:..]`); the TeX itself is not in the checkout (`references/` is absent), so no quote was checked
against the TeX by me. Repo head read: a6c71c8.

## 0. Why neither route of the brief is the right one, and what replaces them

- Route (b) (smooth, apply TP IVb, let eps -> 0) needs a smooth Master Theorem AND a uniform stability bound. The
  second half alone already suffices, and a better comparison program exists.
- The discontinuities are not the obstacle. TP III's Master Theorem allows any polynomially bounded Nonlin, sgn and
  the step included (`docs/papers/tp3.md:121`, quoted in 2.1). The obstacle is the scalars: the network computes
  rms(h_l), <v, r>_n, <v_l, W1^T b_l>_n, theta_l^(n), kappa_l^(n) from its own vectors, so it is a NETSOR⊤⁺ program,
  and its nonlinearities are NOT parameter-controlled: phi(x, y; t) = sgn(x - t y) at t° = 0 (this is
  sgn(delta_{L+1}), with t = <v, r>_n / ... -> 0) violates `tp3.md:64` (|phi(.;t) - phi(.;0)| <= f(t) phibar with f
  continuous, f(0) = 0, phibar polynomially bounded): at (x, y) = (|t|/2, sgn t) the left side is 2 for every t != 0
  while phibar is locally bounded. So TP III's parameter-controlled ⁺ theorem does not apply; moreover the repo
  records that theorem as false as stated (`tp3.md` 9a#16, `docs/formalization.md:1047-1050`, G5b).
- Replacement (the architecture used here): the IDEAL PROGRAM = the same computation on the same weights with every
  data-dependent scalar replaced by its deterministic limit, exact sgn and exact step kept. It is a parameterless
  NETSOR⊤ program, covered by TP III with no smoothness. The network is then compared with the ideal program by a
  deterministic stability induction whose only probabilistic inputs are (i) averages of the ideal program (TP III),
  including the counting functional 1{|x| <= eps}, and (ii) ||W||_op <= 6 sigma. The sign steps are stable because
  each pre-sign limit variable has no atom at 0. This is the referee's sandwich with "smoothed" replaced by
  "scalar-frozen"; it is also the pattern the repo already uses in `claims/adam_relu.py:35-37,83-87` (ideal program
  with outer averages replaced by limits + a no-atom condition `KinkFree`).

## 1. The network, exactly

Fix L >= 1, c > 0, eta1, eta2 >= 0, q0, R, sigma1, sigma2 > 0, s in {-1, +1}. Width n. ||x||_n := (sum x_i^2 / n)^1/2,
<x, y>_n := sum x_i y_i / n. sgn(0) = 0. relu(z) = max(z, 0). Random input: h_1 in R^n iid N(0, q0); r in R^n iid
N(0, R); W1_l, W2_l in R^{n x n} (l = 1..L) iid N(0, sigma1^2/n), N(0, sigma2^2/n); all independent.

(N0) time-0 forward, l = 1..L:  s_l = ||h_l||_n, v_l = h_l/s_l, z_l = W1_l v_l, x_l = relu(z_l), g_l = W2_l x_l,
     h_{l+1} = h_l + c g_l.   s_{L+1} = ||h_{L+1}||_n, v_{L+1} = h_{L+1}/s_{L+1}.
(N1) time-0 backward:  a_{L+1} = <v_{L+1}, r>_n,  delta_{L+1} = (r - a_{L+1} v_{L+1})/s_{L+1};  for l = L..1:
     u_l = W2_l^T delta_{l+1}, m_l = 1{z_l > 0}, b_l = m_l u_l, beta_l = W1_l^T b_l, a_l = <v_l, beta_l>_n,
     delta_l = delta_{l+1} + (c/s_l)(beta_l - a_l v_l).
(N2) step:  W1_l' = W1_l - (eta1 s/n) sgn(b_l) sgn(v_l)^T,  W2_l' = W2_l - (eta2 s/n) sgn(delta_{l+1}) sgn(x_l)^T.
     Note sgn(b_l) = m_l sgn(u_l), sgn(x_l) = m_l, sgn(v_l) = sgn(h_l): exact identities at every n.
(N3) time-1 forward, H_1 = h_1, l = 1..L:  S_l^n = ||H_l||_n, v_l^1 = H_l/S_l^n, w_l = W1_l v_l^1,
     theta_l^n = <sgn(h_l), v_l^1>_n,  z_l^1 = W1_l' v_l^1 = w_l - eta1 s theta_l^n m_l sgn(u_l),  x_l^1 = relu(z_l^1),
     y_l = W2_l x_l^1,  kappa_l^n = <m_l, x_l^1>_n,  g_l^1 = W2_l' x_l^1 = y_l - eta2 s kappa_l^n sgn(delta_{l+1}),
     H_{l+1} = H_l + c g_l^1.
(On the null event that some norm vanishes, define the quotient as 0; irrelevant below.)

This is LIMIT.md section 0 verbatim: delta_l = n df/dh_l for f = <r, N(h_{L+1})>_n (the Jacobian of N at h is
(I - v v^T/n)/s), dLoss/dW2_l = (chi c/n) delta_{l+1} x_l^T, dLoss/dW1_l = (chi c/n) b_l v_l^T, and s = sgn(chi).
The discontinuous functions of the two-pass program are exactly: sgn on u_l, h_l, delta_{l+1} and the step m_l on z_l
(4L in total). All four arguments are TIME-0 vectors; the time-1 pass uses only relu, the norm and averages. No sign
argument depends on another sign vector: the "finite induction over sign vectors" has nesting depth 1.

Role of s. At finite n, s = sgn(l'(f_0, y)) with f_0 = a_{L+1} random. Theorem 1 is stated for deterministic s;
Corollary 2(c) handles the random sign.

## 2. External result and two elementary lemmas

### 2.1 PROVED MODULO — TP III, NETSOR⊤ Master Theorem (polynomially bounded nonlinearities)

Source: `docs/papers/tp3.md`.
- Program (`tp3.md:30-32`): "A NETSOR⊤ program is a sequence of R^n vectors inductively generated from an initial set
  V of random R^n vectors and a set W of random n x n matrices by: Nonlin [N:44]: given phi: R^k -> R and x^1..x^k,
  generate phi(x^1..x^k) [coordinatewise]. phi and k are fixed as n -> infinity. MatMul [N:49]: given W and x,
  generate Wx or W^T x."
- Setup (`tp3.md:33`): "1) Each initial W has iid entries N(0, sigma_W^2/n) ..., independent of other W'. 2) For a
  multivariate Gaussian Z^V ..., the initial vectors are sampled as {h_alpha : h in V} ~ Z^V iid for each alpha."
- Z (`tp3.md:41-47`): ZInit; ZNonlin: Z^{phi(x^1..x^k)} := phi(Z^{x^1}..Z^{x^k}); ZMatMul: Z^{Wx} := Zhat^{Wx} +
  Zdot^{Wx}; ZHat: "{Zhat^{Wy} : Wy in V_W} is jointly Gaussian with zero mean and Cov(Zhat^{Wx}, Zhat^{Wy}) :=
  sigma_W^2 E Z^x Z^y ..., and {Zhat^{Wy} : Wy in V_W} is mutually independent of {Zhat^v : v in V ∪ ⋃_{Wbar != W}
  V_{Wbar}}, where Wbar ranges over W ∪ {A^T : A in W}".
- Zdot, derivative-free form (`tp3.md:52-54`, `rem:ExpectationPartialDer` [N:222-231]; equivalently
  `lemma:conjugatePairDtrxh` [P:1638-1671], `tp3.md:192`): "Suppose {W^T y^i}_{i=1..k} are all elements of V_{W^T}
  introduced before x. Let C_ij := E Z^{y^i} Z^{y^j}, b_i := E Zhat^{W^T y^i} Z^x. With a = C^+ b,
  sigma_W^2 E dZ^x/dZhat^{W^T y^i} = a_i. This agrees with the Stein's-lemma value when that is defined, and the
  Master Theorem holds with this definition." So  Zdot^{Wx} = sum_i a_i Z^{y^i},  a = C^+ b.           (ZD)
- Theorem (`tp3.md:121-122`, `thm:NetsorTMasterTheorem` [N:186-200]): "Fix a NETSOR⊤ program. Suppose W, V are
  sampled per setup:netsort. Assume all nonlinearities phi used in Nonlin are polynomially bounded. Then for any
  fixed k and any polynomially bounded psi: R^k -> R, as n -> infinity,
  (1/n) sum_alpha psi(h^1_alpha, .., h^k_alpha) -> E psi(Z^{h^1}, .., Z^{h^k}) almost surely, for any collection of
  vectors h^1..h^k in the program." Polynomially bounded (`tp3.md:61`): |phi(x)| <= C ||x||^p + c. No continuity.
- Relu' at init, as asked: TP II already lists it, `docs/papers/tp2.md:130`: "nonlinearities have polynomially
  bounded weak derivatives [M:653-654] (ReLU and its derivative the step function qualify [E:393])"; TP II needs the
  BP-like condition, TP III does not.
- Coupling of the widths. TP III writes "a.s." for its own sampling of the sequence. The repo's Lean version of this
  theorem is stated for every coupling with a rate (`docs/formalization.md:1039-1041`: "`netsor_measurable_master_rate`
  (P76 Thm A): TP3 [N:186-200]'s hypotheses (Borel polynomially bounded phi, psi, any transposes), C/n^2, a.s. under
  every coupling"; its limit is "the population regression recursion", identified with TP III's Z "on paper" for
  non-pseudo-Lipschitz phi, ibid. :1042-1044). Everything added below is deterministic given the events of 2.1 and
  2.2, so Theorem 1 holds almost surely under any coupling for which 2.1 does, and in probability always.
- What I did not do: check the quotes against the TeX; re-derive TP III's proof; verify that Lean's `limLaw`
  coincides with (ZD) for this program (the description says regression recursion, which is (ZD)).

### 2.1b Reduction to the repo's Lean theorem (the referee's, copied from REFEREE_EXCHANGE.md, M1; not run in Lean)

`netsor_measurable_master_rate_identity` (`formal/TensorEngine/Proofs/Programs/Measurable/Master.lean`,
`Generated/ProgramsMeasurable.lean:10`): Borel phi, psi with |.| <= A(1 + ||u||)^p, any reuse and orientation of the
matrices, P(dev >= eps) <= C/n^2, a.s. under every coupling; limit `limLaw`. With the lemma below, Theorem 1 holds
almost surely under every coupling, modulo the Lean build, and no longer depends on TP III's Z rules.

Lemma (limLaw of P = 3.2; referee). Encode h_1 = A_1 1 and r = A_2 1 with two extra matrices (phi_0 = 1; coordinates
iid N(0, q0), N(0, R), independent), every other non-G vector as a Borel polynomially bounded function of the earlier
G-vars. `limLaw` gives the new G-var as c_*^T Y + d_*^T U + sqrt(q_*) N (same-class regression on retained inputs
applied to their G-vars, opposite-class Stein term on the retained opposite inputs, fresh N). For P, in program order:
- z~_l, g~_l (first use of the matrix): no retained input of either class; N(0, sigma^2 E(input)^2), independent of
  the past. Equals zeta_l, ghat0_l.
- u~_l = W2_l^T delta~_{l+1}: no same-class input; opposite input x~_l (pivot sigma1^2/2 > 0);
  d_* = E[Z^{g~_l} Z^{delta~_{l+1}}]/E x^2 = 0; q_* = sigma2^2 p_{l+1}. Equals uhat_l, independent of the past.
- beta~_l = W1_l^T b~_l: opposite input v~_l; d_* = E[zeta_l 1{zeta_l > 0} uhat_l] = 0; q_* = gamma^2 p_{l+1}.
- w~_l = W1_l v~_l^1: same-class input v~_l, c_* = omega_l, residual R = V_l - omega_l Z^{v~_l},
  q_* = sigma1^2 (1 - omega_l^2); opposite input b~_l, d_* = E[Z^{beta~_l} R]/E b^2 = mu_l (E[betahat_l Z^{v~_l}] = 0).
  So Z^{w~_l} = omega_l zeta_l + sigma1 sqrt(1 - omega_l^2) N + mu_l Z^{b~_l} = Zhat1_l + mu_l Z^{b~_l}.
- y~_l = W2_l x~_l^1: same-class input x~_l, c_* = E[x x^1]/E x^2; opposite input delta~_{l+1},
  d_* = (E[uhat_l relu(Z^{z_l^1})] - c_* E[uhat_l relu(zeta_l)])/p_{l+1} = nu_l. So Z^{y~_l} = ghat1_l + nu_l Z^{delta~_{l+1}}
  with Cov(ghat0_l, ghat1_l) = sigma2^2 E[relu(zeta_l) relu(Z^{z_l^1})].
All pivots are nonzero (1, sigma1^2/2, p_{l+1}, sigma2^2 p_{l+1}/2), so nothing is dropped by `retained`. This is 3.2
case by case. Checked by the referee against the docstring of `limLaw` and `Measurable/Limit.lean:35-77` (`cStar`,
`dStar`, `qStar`, `stepRow`), not by running Lean.

### 2.2 PROVED — operator norm

Lemma OP. If W in R^{n x n} has iid N(0, sigma^2/n) entries then P(||W||_op > 6 sigma) <= 0.275^n. Hence, under any
coupling, almost surely ||W^(n)||_op <= 6 sigma for all large n (Borel–Cantelli).
Proof. Let N be a maximal 1/2-separated subset of the unit sphere. Balls of radius 1/4 around its points are
disjoint and lie in the ball of radius 5/4, so |N| <= 5^n, and N is a 1/2-net. For unit x pick y in N with
|x - y| <= 1/2: |Wx| <= |Wy| + ||W||_op/2, so ||W||_op <= 2 max_{y in N} |Wy|. For fixed unit y, |Wy|^2 =
(sigma^2/n) chi^2_n, and for t > 1, P(chi^2_n >= t n) <= inf_{0<lam<1/2} e^{-lam t n}(1 - 2 lam)^{-n/2} =
(t e^{1-t})^{n/2} (lam = (1 - 1/t)/2). With t = 9: P(|Wy| > 3 sigma) <= (9 e^{-8})^{n/2} <= 0.05495^n, and
5 x 0.05495 < 0.275. QED.

### 2.3 PROVED — the two stability lemmas for discontinuous steps (deterministic)

Lemma SGN. Let a, a~ in R^n, eps > 0, and F in {sgn, 1{. > 0}} applied coordinatewise. Then
  ||F(a) - F(a~)||_n^2 <= 4 [ #{i : |a~_i| <= eps}/n + ||a - a~||_n^2 / eps^2 ].
Proof. If |a~_i| > eps and |a_i - a~_i| < eps then a_i and a~_i are nonzero with the same sign, so F(a_i) = F(a~_i).
Hence F differs only on {|a~_i| <= eps} ∪ {|a_i - a~_i| >= eps}; the second set has at most n ||a - a~||_n^2/eps^2
elements (Markov); |F(a_i) - F(a~_i)| <= 2. QED.

Lemma MASK. Let m, m~ in [-1, 1]^n, u, u~ in R^n, M > 0. Then
  ||m u - m~ u~||_n <= ||u - u~||_n + ( M^2 ||m - m~||_n^2 + (4/n) sum_i u~_i^2 1{|u~_i| > M} )^1/2.
Proof. m u - m~ u~ = m (u - u~) + (m - m~) u~; split the second square sum at |u~_i| <= M, use |m - m~| <= 2. QED.

## 3. The ideal program and its limit (= LIMIT.md 2.1)

### 3.1 Definition (constants are defined recursively together with the Z's of 2.1)

gamma^2 := sigma1^2 sigma2^2 / 2, q_l := q0 + (l-1) c^2 gamma^2, s°_l := sqrt(q_l) (l = 1..L+1), p_l := R/q_l.
Ideal program P (vectors with a tilde; W1_l, W2_l, h_1, r are the network's own):
(I0) v~_l = h~_l/s°_l, z~_l = W1_l v~_l, x~_l = relu(z~_l), g~_l = W2_l x~_l, h~_{l+1} = h~_l + c g~_l (h~_1 = h_1).
(I1) delta~_{L+1} = r/s°_{L+1};  u~_l = W2_l^T delta~_{l+1}, m~_l = 1{z~_l > 0}, b~_l = m~_l u~_l,
     beta~_l = W1_l^T b~_l, delta~_l = delta~_{l+1} + (c/s°_l) beta~_l.   (the two projection coefficients are 0)
(I3) H~_1 = h_1;  v~_l^1 = H~_l/S_l, w~_l = W1_l v~_l^1, z~_l^1 = w~_l - eta1 s theta_l m~_l sgn(u~_l),
     x~_l^1 = relu(z~_l^1), y~_l = W2_l x~_l^1, g~_l^1 = y~_l - eta2 s kappa_l sgn(delta~_{l+1}), H~_{l+1} = H~_l + c g~_l^1,
     with the constants  S_l := (E (Z^{H~_l})^2)^1/2,  theta_l := E[sgn(Z^{h~_l}) Z^{v~_l^1}],
     kappa_l := E[Z^{m~_l} Z^{x~_l^1}]   (each is an expectation over Z's of earlier vectors; S_l > 0 by 3.2(e)).
Auxiliary Nonlin lines of P (they change no Z): m~_l, sgn(u~_l), sgn(h~_l), sgn(delta~_l) (l = 1..L+1), b~_l, x~_l,
x~_l^1, and m~_l sgn(u~_l); Lemma C (ii) and (R6) take products with them.
P is a NETSOR⊤ program in the sense of 2.1: initial vectors h_1, r (independent Gaussian coordinates); matrices W1_l,
W2_l; every other line is MatMul or a Nonlin with an n-independent polynomially bounded function (linear
combinations with fixed real coefficients, relu, sgn, the step, products of a {0,1}-valued factor with a linearly
bounded one). So 2.1 applies to P, with every polynomially bounded test function.

### 3.2 PROVED (from the Z rules quoted in 2.1) — the Z's of P are the recursion LIMIT.md 2.1

Write Z^x for the variable of x~. The ZHat rule gives mutually independent Gaussian groups:
  {Z^{h_1} ~ N(0, q0)}, {Z^r ~ N(0, R)}, G(W1_l) = {Zhat^{z~_l}, Zhat^{w~_l}}, G(W1_l^T) = {Zhat^{beta~_l}},
  G(W2_l) = {Zhat^{g~_l}, Zhat^{y~_l}}, G(W2_l^T) = {Zhat^{u~_l}},   l = 1..L
(each group is independent of the union of the others, hence all are mutually independent).
(a) Time-0 forward. No transposed use precedes z~_l or g~_l, so (ZD) is an empty sum: Z^{z~_l} = zeta_l :=
    Zhat^{z~_l} ~ N(0, sigma1^2 E (Z^{v~_l})^2), Z^{g~_l} = ghat0_l := Zhat^{g~_l} ~ N(0, sigma2^2 E relu(zeta_l)^2).
    Induction on l: Z^{h~_l} = Z^{h_1} + c sum_{k<l} ghat0_k ~ N(0, q_l) (independent Gaussians), so E (Z^{v~_l})^2
    = 1, zeta_l ~ N(0, sigma1^2), Var ghat0_l = sigma1^2 sigma2^2/2 = gamma^2, q_{l+1} = q_l + c^2 gamma^2.
(b) Time-0 backward, downward induction on the claim B(l): Z^{delta~_{l+1}} = Z^r/s°_{L+1} + sum_{k>l} (c/s°_k)
    betahat_k with betahat_k := Zhat^{beta~_k}, and Z^{delta~_{l+1}} ~ N(0, p_{l+1}). B(L) holds (p_{L+1} = R/q_{L+1}).
    Given B(l): the only earlier W2_l-use is g~_l, so by (ZD) Zdot^{u~_l} = a Z^{x~_l} with a = E[ghat0_l
    Z^{delta~_{l+1}}]/E (Z^{x~_l})^2 (E (Z^{x~_l})^2 = sigma1^2/2 > 0); ghat0_l is in G(W2_l), Z^{delta~_{l+1}} is a function
    of Z^r and the groups G(W1_k^T), so the expectation factorises and a = 0. Thus Z^{u~_l} = uhat_l := Zhat^{u~_l} ~
    N(0, sigma2^2 p_{l+1}), Z^{b~_l} = 1{zeta_l > 0} uhat_l with zeta_l, uhat_l independent, E (Z^{b~_l})^2 =
    sigma2^2 p_{l+1}/2. The only earlier W1_l-use is z~_l, so Zdot^{beta~_l} = a' Z^{v~_l}, a' = E[zeta_l 1{zeta_l > 0}
    uhat_l]/1 = E[relu(zeta_l)] E[uhat_l] = 0. Thus Z^{beta~_l} = betahat_l ~ N(0, gamma^2 p_{l+1}), independent of
    Z^{delta~_{l+1}}, and Var Z^{delta~_l} = p_{l+1}(1 + c^2 gamma^2/q_l) = p_{l+1} q_{l+1}/q_l = p_l. This is B(l-1).
    Consequences: E[Z^{v~_{L+1}} Z^r] = 0 and E[Z^{v~_l} Z^{beta~_l}] = 0 (the limits of the dropped coefficients
    a_{L+1}, a_l), because Z^{v~_l} is a function of Z^{h_1} and the groups G(W2_k).
(c) No atoms. The four pre-sign variables are centred Gaussians with variances sigma1^2 (zeta_l), sigma2^2 p_{l+1}
    (uhat_l), q_l (Z^{h~_l}), p_{l+1} (Z^{delta~_{l+1}}), all > 0 because q0, R, sigma1, sigma2 > 0 and
    q_l <= q0 + L c^2 gamma^2 < infinity. Each has a density bounded by (2 pi var)^-1/2; in particular
    P(|Z| <= eps) <= eps sqrt(2/(pi var)) and P(Z = 0) = 0. These variances do not depend on eta1, eta2, s: no
    lr-dependent degeneracy can occur, because every sign argument is a time-0 quantity.
(d) Time 1, induction on l with V_l := Z^{v~_l^1} = Z^{H~_l}/S_l. The only earlier W1_l^T-use is beta~_l, so by (ZD)
      Z^{w~_l} = Zhat1_l + mu_l Z^{b~_l},  Zhat1_l := Zhat^{w~_l},  mu_l := E[betahat_l V_l]/E (Z^{b~_l})^2,
    and by ZHat (zeta_l, Zhat1_l) ~ N(0, sigma1^2 [[1, omega_l], [omega_l, 1]]), omega_l := E[Z^{v~_l} V_l], independent
    of uhat_l. Hence
      Z^{z~_l^1} = Zhat1_l + 1{zeta_l > 0} ( mu_l uhat_l - eta1 s theta_l sgn(uhat_l) ).           [LIMIT 2.1 (i), (ii)]
    The only earlier W2_l^T-use is u~_l, so
      Z^{y~_l} = ghat1_l + nu_l Z^{delta~_{l+1}},  ghat1_l := Zhat^{y~_l},  nu_l := E[uhat_l relu(Z^{z~_l^1})]/p_{l+1},
      Z^{g~_l^1} = ghat1_l + D_l,  D_l := nu_l Z^{delta~_{l+1}} - eta2 s kappa_l sgn(Z^{delta~_{l+1}}),   [LIMIT 2.1 (iii)]
    with (ghat0_l, ghat1_l) centred Gaussian, Var ghat1_l = sigma2^2 E relu(Z^{z~_l^1})^2, Cov = sigma2^2
    E[relu(zeta_l) relu(Z^{z~_l^1})], and Z^{H~_{l+1}} = Z^{H~_l} + c (ghat1_l + D_l).                     [LIMIT 2.1 (iv)]
    The closed forms of LIMIT.md 2.1 follow from the group independence: with Z^{H~_l} = Z^{h_1} + c sum_{k<l}
    (ghat1_k + D_k) and Z^{h~_l} = Z^{h_1} + c sum_{k<l} ghat0_k,
      omega_l S_l s°_l = q0 + c^2 sum_{k<l} Cov(ghat1_k, ghat0_k)      (D_k is a function of Z^r, G(W1_j^T): independent of Z^{h~_l}, which is centred);
      theta_l = sqrt(2/pi) omega_l       (the same independence removes the D_k; the rest is jointly Gaussian with Z^{h~_l}, and E[sgn(X) Y] = sqrt(2/pi) Cov(X,Y)/sd(X));
      mu_l E (Z^{b~_l})^2 = (c/S_l) sum_{k<l} E[betahat_l D_k],  E[betahat_l Z^{delta~_{k+1}}] = (c/s°_l) gamma^2 p_{l+1} (k < l, by B),
      E[betahat_l sgn(Z^{delta~_{k+1}})] = (c/s°_l) gamma^2 p_{l+1} sqrt(2/(pi p_{k+1})),
    i.e. mu_l = (c^2 sigma1^2/(S_l s°_l)) sum_{k<l} [ nu_k - eta2 s kappa_k sqrt(2/(pi p_{k+1})) ], as in LIMIT.md 2.1 (i).
(e) S_l > 0: by Cauchy–Schwarz S_l s°_l >= E[Z^{H~_l} Z^{h~_l}] = q0 + c^2 sigma2^2 sum_{k<l} E[relu(zeta_k)
    relu(Z^{z~_k^1})] >= q0, so S_l >= q0/sqrt(q_l) > 0 (and omega_l > 0). The recursion is therefore well defined.
(f) Gram (LIMIT.md 2.2). For l != l', ghat1_l is centred, in G(W2_l), and independent of (ghat1_l', D_l, D_l'), so
    E[Z^{g~_l^1} Z^{g~_l'^1}] = E[D_l D_l'], and E (Z^{g~_l^1})^2 = sigma2^2 E relu(Z^{z~_l^1})^2 + E D_l^2.
    Diagonal positivity: omega_l > 0 gives P(zeta_l > 0, Zhat1_l > 0) > 0; on that event Z^{z~_l^1} = Zhat1_l + f(uhat_l)
    with f odd and uhat_l symmetric and independent, so P(Z^{z~_l^1} > 0) > 0 and E relu(Z^{z~_l^1})^2 > 0.

## 4. PROVED — the coupling lemma (network vs ideal program on the same weights)

Lemma C. Let Omega_0 be the event on which (i) ||W1_l||_op <= 6 sigma1 and ||W2_l||_op <= 6 sigma2 for all l and all
large n, and (ii) the conclusion of 2.1 holds for P and the countable family F of test functions: products x y of
two vectors of P (including squares); the tents tau_j(x) := min(1, max(0, 2 - j|x|)) >= 1{|x| <= 1/j}, j in N, for x in {z~_l, u~_l, h~_l, delta~_l (l = 1..L+1)};
the ramps u~_l^2 min(1, max(0, 2|u~_l|/M - 1)) >= u~_l^2 1{|u~_l| > M}, M in N (all tests in F are
pseudo-Lipschitz; only the nonlinearities of P need the discontinuous class). P(Omega_0) = 1 (2.1, 2.2). On Omega_0, as n -> infinity:
  ||x - x~||_n -> 0  for every vector x of (N0), (N1), (N3) and for x in {m_l, sgn(u_l), sgn(h_l), sgn(delta_{l+1})},
  and  s_l -> s°_l, a_l -> 0, a_{L+1} -> 0, S_l^n -> S_l, theta_l^n -> theta_l, kappa_l^n -> kappa_l.
Proof. Fix a point of Omega_0. Write x ≈ x~ for ||x - x~||_n -> 0. By (ii), ||x~||_n -> (E (Z^x)^2)^1/2 < infinity
for every ideal vector, so x ≈ x~ implies ||x||_n bounded and | ||x||_n - ||x~||_n | -> 0. Closure rules:
 (R1) if y^j ≈ y~^j and real t_j^n -> t_j, then sum_j t_j^n y^j ≈ sum_j t_j y~^j  (triangle inequality, bounded norms);
 (R2) x ≈ x~ implies W x ≈ W x~ and W^T x ≈ W^T x~ for W in {W1_l, W2_l}  (by (i));
 (R3) x ≈ x~ implies relu(x) ≈ relu(x~)  (1-Lipschitz);
 (R4) x ≈ x~ and P(Z^x = 0) = 0 imply F(x) ≈ F(x~) for F in {sgn, 1{. > 0}}: by Lemma SGN with eps = 1/j and (ii),
      limsup ||F(x) - F(x~)||_n^2 <= 4 E tau_j(Z^x) <= 4 P(|Z^x| <= 2/j) for every j, which tends to 4 P(Z^x = 0) = 0;
 (R5) m, m~ in [-1,1]^n, m ≈ m~, u ≈ u~ imply m u ≈ m~ u~ when u~ = u~_l: by Lemma MASK and (ii),
      limsup ||m u - m~ u~||_n^2 <= 4 E[(Z^u)^2 1{|Z^u| > M/2}] for every M (the ramp vanishes on |u| <= M/2), which tends to 0 (E (Z^u)^2 < infinity);
      for two [-1,1]-valued factors, ||m m' - m~ m~'||_n <= ||m - m~||_n + ||m' - m~'||_n;
 (R6) x ≈ x~, y ≈ y~ imply <x, y>_n -> E[Z^x Z^y]  (Cauchy–Schwarz, bounded norms, and (ii)).
Induction along the order of section 1.
 (N0) h_1 = h~_1. If h_l ≈ h~_l then s_l -> s°_l > 0 (norms), v_l ≈ v~_l (R1, coefficient 1/s_l -> 1/s°_l),
      z_l ≈ z~_l (R2), x_l ≈ x~_l (R3), g_l ≈ g~_l (R2), h_{l+1} ≈ h~_{l+1} (R1). Also s_{L+1} -> s°_{L+1}, v_{L+1} ≈ v~_{L+1}.
 (N1) a_{L+1} -> E[Z^{v~_{L+1}} Z^r] = 0 (R6, 3.2(b)); delta_{L+1} ≈ delta~_{L+1} (R1, coefficients -> 1/s°_{L+1}, 0).
      If delta_{l+1} ≈ delta~_{l+1}: u_l ≈ u~_l (R2); m_l ≈ m~_l (R4, zeta_l has no atom, 3.2(c)); b_l ≈ b~_l (R5);
      beta_l ≈ beta~_l (R2); a_l -> E[Z^{v~_l} Z^{beta~_l}] = 0 (R6, 3.2(b)); delta_l ≈ delta~_l (R1).
 Signs: sgn(u_l) ≈ sgn(u~_l), sgn(h_l) ≈ sgn(h~_l), sgn(delta_{l+1}) ≈ sgn(delta~_{l+1}) (R4, 3.2(c)); hence
      sgn(b_l) = m_l sgn(u_l) ≈ m~_l sgn(u~_l) (R5).
 (N3) H_1 = H~_1. If H_l ≈ H~_l: S_l^n -> S_l > 0 (3.2(e)), v_l^1 ≈ v~_l^1 (R1), w_l ≈ w~_l (R2), theta_l^n -> theta_l
      (R6), z_l^1 ≈ z~_l^1 (R1), x_l^1 ≈ x~_l^1 (R3), y_l ≈ y~_l (R2), kappa_l^n -> kappa_l (R6), g_l^1 ≈ g~_l^1 (R1),
      H_{l+1} ≈ H~_{l+1} (R1).  QED.
Where the lower bound on rms(h_l) comes from: s_l -> sqrt(q_l) >= sqrt(q0) and S_l^n -> S_l >= q0/sqrt(q_l); no
separate argument is needed. Where anti-concentration is used: only in (R4), and only "no atom at 0" is needed (the
density bound of 3.2(c) gives the quantitative form #{|x~_i| <= eps}/n <= eps sqrt(2/(pi var)) + o(1)).

## 5. Main theorem

Theorem 1 (PROVED MODULO 2.1). Fix L >= 1, c > 0, eta1, eta2 >= 0, s in {-1, +1}, and q0, R, sigma1, sigma2 > 0;
h_1 has iid N(0, q0) coordinates and r has iid N(0, R) coordinates (Gaussian: LIMIT.md's "r iid with E r^2 = R" is
not covered for non-Gaussian r; at c = 0 the gradient vanishes and sign descent makes no step).
Let X^1..X^k be any of the network's vectors
  h_l, v_l, z_l, x_l, g_l, delta_l, u_l, b_l, beta_l, m_l, sgn(u_l), sgn(b_l), sgn(h_l), sgn(delta_l), r,
  H_l, v_l^1, w_l, z_l^1, x_l^1, y_l, g_l^1,
and let psi: R^k -> R satisfy |psi(x) - psi(y)| <= C |x - y| (1 + |x| + |y|) (this class contains all linear
functions, all pairwise products, hence every Gram entry, norm and regression coefficient below). Then, for each
such psi, almost surely (the null set depends on psi; for every coupling of the widths for which 2.1 holds almost
surely, every coupling given 2.1b; in probability always),
  (1/n) sum_i psi(X^1_i, .., X^k_i) -> E psi(Z^{X^1}, .., Z^{X^k}),
where the Z's are those of 3.2, i.e. the limit random variables of LIMIT.md 2.1 (i)-(iv). Moreover
  s_l -> sqrt(q_l), S_l^n -> S_l, theta_l^n -> theta_l = sqrt(2/pi) omega_l, kappa_l^n -> kappa_l,
  mu_l^n := <w_l, b_l>_n/<b_l, b_l>_n -> mu_l,  nu_l^n := <y_l, delta_{l+1}>_n/<delta_{l+1}, delta_{l+1}>_n -> nu_l,
  f_0 = a_{L+1} -> 0.
Proof. With X~ the ideal counterparts, |avg psi(X) - avg psi(X~)| <= C (1/n) sum_i |X_i - X~_i| (1 + |X_i| + |X~_i|)
<= C' max_j ||X^j - X~^j||_n (1 + max_j ||X^j||_n + max_j ||X~^j||_n) -> 0 by Lemma C (sgn(delta_1) is covered by the
same (R4): Z^{delta~_1} ~ N(0, p_1)). psi is polynomially bounded, so avg psi(X~) -> E psi(Z) by 2.1 (add psi to
the family F). The scalar limits are Lemma C and (R6); for mu_l: E[Z^{w~_l} Z^{b~_l}] = mu_l E (Z^{b~_l})^2 +
E[Zhat1_l 1{zeta_l > 0}] E[uhat_l] and the last term is 0; for nu_l: E[Z^{y~_l} Z^{delta~_{l+1}}] = nu_l p_{l+1} since
ghat1_l is independent of Z^{delta~_{l+1}}; denominators are positive (3.2(b)). QED.

Corollary 2 (PROVED MODULO 2.1; (b) also modulo ATTN.md 1.2). Let U_l := c g_l^1, c > 0, L >= 2,
G^n_{ll'} := <U_l, U_l'>_n, D^n := sum_l G^n_{ll}, Q^n := sum_{l,l'} G^n_{ll'}, J^(n) := Q^n/D^n,
rho_1^(n) := (J^(n) - 1)/(L - 1).
(a) G^n_{ll'} -> G_{ll'} := c^2 E[D_l D_l'] (l != l'), G^n_{ll} -> c^2 (sigma2^2 E relu(Z^{z_l^1})^2 + E D_l^2) > 0
    almost surely (Theorem 1, 3.2(f)); hence rho_1^(n) -> rho_1, the value of the recursion (LIMIT.md 2.2), and
    makeup^2 = ||sum_l U_l||_n^2/||h_1||_n^2 -> sum_{l,l'} G_{ll'}/q0 almost surely.
(b) Theorem A for networks. If eta2 > 0: lim_n rho_1^(n) = rho_1 >= c1 > 0 almost surely, with c1 the constant of
    ATTN.md 1.2(c), c1 = sqrt2 e2^2 / (12 pi^2 [1 + (1 + e1/sqrt(pi))^2] [1 + (1 + e2/sqrt2)^2]), e_i = eta_i/sigma_i
    (ATTN.md:20), so liminf_n J^(n) >= 1 + c1 (L - 1), and the
    makeup bounds of ATTN.md 1.2(d) hold for the limit of the network's makeup. The inequality rho_1 >= c1 is a
    statement about the recursion; it was accepted by the owner's referee (`owner_referee.md`, "Theorem A (item 1)",
    "Checked: ...") and is not re-proved here.
(c) Random loss sign. The network's update uses s^n = sgn(l'(f_0, y)). (r, s) -> (-r, -s) leaves the trained network
    unchanged at every n (delta, u, b, beta change sign; s sgn(b_l), s sgn(delta_{l+1}) do not) and preserves the law
    of r; correspondingly the limit variables Z^{H_l}, Z^{g_l^1}, Z^{z_l^1}, the Gram, kappa_l, s mu_l, s nu_l, rho_1 do
    not depend on s (in 3.2, replace Z^r by -Z^r). On the intersection of the two events Omega_0(s = +1),
    Omega_0(s = -1), (a) and (b) hold for ANY sequence s^n in {-1, +1}, measurable or not. So no hypothesis on the
    loss is needed beyond l'(f_0, y) != 0 (if l' = 0 there is no step). If l'(., y) is continuous at 0 with
    l'(0, y) != 0, then s^n = sgn l'(0, y) for all large n almost surely (f_0 -> 0) and all of Theorem 1 holds with
    that s.

## 6. The eps-network stays within K sqrt(eps) of the exact network uniformly in n — PROVED (proof compressed)

This is not commutation: lim_n of the eps-network is not shown to exist here (it would follow from Lemma C run on the
eps-ideal program, not written), and this eps-network is not LIMIT.md's PROVED* model. Theorem 1 does not use it.

Let sgn_eps, 1_eps be any functions with values in [-1, 1] that agree with sgn, 1{. > 0} outside [-eps, eps] (e.g.
clip(x/eps, -1, 1), clip(z/eps, 0, 1)), and let the eps-network use sgn_eps(u_l) 1_eps(z_l), sgn_eps(h_l),
sgn_eps(delta_{l+1}), 1_eps(z_l) in the step (N2) and nothing else changed (exact relu' in the backward pass).
Proposition 3. Almost surely, limsup_n ||X - X^eps||_n <= K sqrt(eps) for every vector X of (N3), all eps <= eps_0,
with K, eps_0 depending on the fixed parameters only.
Proof. The pre-sign vectors are time-0 vectors, identical in the two networks. The sign vectors differ only on
{|x_i| <= eps}, and #{|x_i| <= eps}/n <= #{|x~_i| <= 2 eps}/n + ||x - x~||_n^2/eps^2 -> at most P(|Z^x| <= 2 eps) <=
2 eps sqrt(2/(pi var)) (Lemma C, 2.1, 3.2(c)): each sign vector moves by at most K_0 sqrt(eps) in ||.||_n. The (N3)
pass is a composition of 2L blocks, each jointly Lipschitz in (vectors, scalars) near the limit point: (R1)-(R3),
(R6) with o(1) replaced by O(sqrt eps), the norms S_l^n staying above S_l/2 once K sqrt(eps) <= S_l/4. QED.
Which smoothings are legitimate: those that agree with the exact functions off the eps-band, in particular 1_eps(z)
= 0 for z < -eps, so the dead set keeps its exact zero. A softplus-type relu fails this (sgn(softplus(z)) = 1 on the
dead set): its eps-limit is a different recursion, as the referee says. Smoothing relu' inside the backward pass
as well (b^eps = 1_eps(z) u) moves delta by O(sqrt eps) and then needs Lemma SGN with a threshold t >> the move
(t = move^{2/3}); this gives omega(eps) -> 0 with a worse power. NOT written out here (not needed for Theorem 1).

## 7. Counterexample analysis: why the attention Q/K mechanism is absent, and where the exchange would fail

- The known failure (ATTN.md 4.3): the pre-sign vector has limit variable identically 0 while the finite-n vector
  is nonzero; the sign is set by O(n^-1/2) fluctuations. In Lemma C terms: (R4) fails because P(Z^x = 0) = 1.
- Here (3.2(c)) every pre-sign limit variable is a nondegenerate Gaussian, with variance independent of the lr, of
  s and of the loss. The only exact zeros are structural and are the same at finite n: b_l = 0 exactly on
  {z_l <= 0}, and it is handled by the exact factorisation sgn(b_l) = m_l sgn(u_l), never by sgn of a product.
- The proof uses the no-atom condition only in (R4) (sufficiency only; no converse is proved). Boundary cases of the hypotheses (remarks, proofs sketched only):
  R = 0: r = 0, delta = 0 and b = 0 exactly, no update at any n; trivially consistent.
  sigma2 = 0 (zero-initialised last map, BRIEF N3): u_l = u~_l = 0 exactly, sgn(b_l) = 0 exactly, the W1 step
  vanishes at every n; sgn(delta_{l+1}) = sgn(r) exactly up to the a_{L+1} term; Lemma C goes through with (R4) used
  for z, h, delta only (2.1 would be applied to the program without W2_l; I did not check that the quoted setup
  admits sigma_W = 0).
  q0 = 0: h_1 = 0, the norm is undefined: excluded.
- A real failure of the same architecture would need, e.g., a pre-sign vector whose leading term cancels (a
  readout with <v, r>-type projection being the whole signal, or delta read through a map whose limit image is 0).

## 8. What remains open (precisely)

- B >= 2: sgn of a sum of B outer products is not rank one; it is an entrywise discontinuous function of an n x n
  array (TP IVb OuterNonlin with non-pseudo-Lipschitz psi, excluded by `tp4b.md:113` item (4)). Not covered.
- T >= 2. With B = 1 and plain sign descent each later step is still rank one, and the method extends step by step
  PROVIDED each time-t pre-sign limit variable (delta^t_{l+1}, u^t_l, z^t_l, h^t_l) has no atom at 0; these are no
  longer Gaussian and the no-atom statement is not proved here (GAP for T >= 2; for the two-layer Adam/ReLU case the
  repo proves the analogous statements, `adam_relu_null_h1`, `adam_relu_null_h2`). Adam proper at T >= 2
  (momentum / second moment mix the rank-one terms inside an entrywise function) is the B >= 2 problem.
- Adam with eps > 0 at T = 1 on this network: not rank one; smooth Q is TP IVb territory but the ReLU step and the
  norm scalars are not covered by its Assumption 2.3.2 (`tp4b.md:142`). Not addressed.
- Rates. Theorem 1 is qualitative. The coupling gap ||x - x~||_n is NOT O(n^-1/2): a scalar error delta_n ~ n^-1/2
  flips a fraction ~ delta_n of the signs, so sign vectors move by ~ n^-1/4 (seen numerically, section 9). The
  averages themselves presumably converge at n^-1/2; not proved.
- Uniformity in L: none. All constants (number of induction steps, 6^{2L}-type Lipschitz products) grow with L.
- Test functions beyond the degree-1 pseudo-Lipschitz class for the NETWORK's vectors (e.g. indicators, higher
  moments) are not claimed; for the ideal program all polynomially bounded psi hold.
- Trained embedding / trained readout / probe != train: not treated (LIMIT.md 2.6 says the structure is unchanged;
  sgn(delta_1) has no atom, so the embedding step should go through the same way; not written).
- Dependence on external material: 2.1 is a published theorem quoted from the repo's transcription; (b) of
  Corollary 2 rests on ATTN.md 1.2.

## 9. Numerical sanity check (not an input to any proof)

`check.py`, output `check.out` (this folder). L = 4, c = 0.5, sigma = (1.2, 1.3), eta = (0.5, 0.7), q0 = R = 1, s = +1,
float32 weights, ideal constants from 2e6 particles of the recursion (rho_1 = 0.1442).
[A] network vs ideal program, same weights, max over the (N0), (N1), (N3) vectors of ||x - x~||_n, mean of 3 seeds:
    n = 250: 0.219; 500: 0.193; 1000: 0.161; 2000: 0.130; 4000: 0.113   (times n^1/4: 0.87, 0.91, 0.91, 0.87, 0.90:
    the n^-1/4 rate of section 8). rho_1^(n) (3-seed mean): 0.167, 0.147, 0.151, 0.139, 0.142 against 0.1442.
[B] counting lemma on the network's pre-sign vectors (z_l, u_l, h_l, delta_{l+1}; seed 1), largest fraction of
    |x_i| <= eps over the 4L vectors: n = 2000: eps = 0.3: 0.354; 0.1: 0.121; 0.03: 0.043; 0.01: 0.017 (linear in
    eps; the Gaussian limit for the worst vector at eps = 0.01 is 0.011, sampling error at n = 2000 is ~ 0.002-0.005).
[C] exact vs eps-smoothed network (Proposition 3, clip smoothing), same weights, one seed (seed 1), max gap over (N3) vectors:
    n = 500:  eps = 0.3: 0.169; 0.1: 0.096; 0.03: 0.056; 0.01: 0.040; 0.003: 0.026
    n = 2000: eps = 0.3: 0.192; 0.1: 0.109; 0.03: 0.060; 0.01: 0.040; 0.003: 0.023
    gap/sqrt(eps) between 0.30 and 0.47 at both widths: O(sqrt eps), uniform in n. rho moves by < 0.001 for eps <= 0.03.

## 10. What a Lean formalisation would need (not attempted)

1. The network (N0)-(N3) as a definition over `Matrix (Fin n) (Fin n) ℝ` with the exact rank-one step identity
   W' v = W v - (eta/n) sgn(a) <sgn(b), v> (pure algebra; `Proofs/TrainedDeep/Net.lean`, `Model.lean` hold the stack).
2. The ideal program P as a `Programs.GenX` program: needs LinComb and the initial vectors h_1, r "by encoding"
   (`docs/formalization.md:1042-1044`); Borel nonlinearities sgn / step exist (`Generated/NonSmooth.lean`, `NonSmooth.heav`).
3. 2.1 for P: `netsor_measurable_master_rate` (G5a) gives a.s. convergence under every coupling with limit `limLaw`.
4. Identification of `limLaw` with 3.2: "on paper" for non-PL phi in the repo (G5a); here only 1 x 1 regressions
   with explicit Gaussian integrals are needed (E[sgn(X) Y], group independence): a finite computation.
5. Lemma OP exists: `Comp3.gaussian_rect_opNorm` (`Proofs/Composition3/RectOpNorm.lean:167`; iid N(0,1) entries,
   ||W u||^2 <= 64 (m + p) ||u||^2 off an event of measure (9 e^-8)^(m+p); same net + chi-square argument).
6. Lemmas SGN, MASK: elementary finite sums.
7. Lemma C: an induction of the shape of `Proofs/AdamBatch/CloseInd.lean` (`steps_close`, `gvars_close`:
   network-vs-ideal closeness, column by column) with the no-atom side conditions as in `AdamMlp.KinkFree`
   (`Proofs/Programs/Adam/IdealPW.lean`); here the no-atom facts are Gaussian nondegeneracy (`CLT/GaussianVariancePositive.lean`).
8. Corollary 2(a) connects to `Proofs/TrainedDeep/WriteGram.lean` (the Gram algebra Q - D = off-diagonal sum).
9. Corollary 2(b) needs ATTN.md 1.2 formalised (Price/Jensen bound on kappa_l, arcsin kernel bound): separate work.
10. `Proofs/DepthRay/OneStepJoint` exists (imported by `Generated/DepthRay.lean`); I did not read it and do not know
    whether it overlaps 3.2. The largest new items are 2, 4 and 7.

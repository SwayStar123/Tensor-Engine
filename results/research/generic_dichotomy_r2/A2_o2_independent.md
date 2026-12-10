# A2 — Obstruction O2 (product-growth shifts), independent attempt (round 2 revision)

No code run. Round-1 files read (FRAMEWORK, RESULT, W5, W1 head, W6, W7 statement) and, for round 2b, the referee's §0/§2 only. No outside paper fetched;
outside facts are round-1 givens or "from memory". Lemma A outer closure = refereed Theorem A. Notation: S = SiLU/relu, m = M(a) = S', s = S(a),
hidden pair (b,z) iid N(0,1) independent of carriers y; X = A b z + B b^2 (gate shift: A = alpha m, B = beta m s). "Single read" = one gate argument per integral.

## 1. Verdict table

| # | Claim | Verdict |
|---|---|---|
| M | Single-read model: K = E[g(y) P(b,z;c) Phi(w - m b (alpha z + beta s b))] real-analytic where alpha beta != 0, any Borel Phi, g (poly growth), P polynomial in (b,z) (Thm 1) | **PROVED** |
| M0 | beta0 = 0, alpha0 != 0 | PROVED if sup\|s\| < inf (Thm 1'); **REFUTED** for unbounded s with bounded non-primitive Phi = cos (Ex 1); for step/relu/SiLU analyticity is *expected* to fail but only the cos case is rigorous |
| M-a | alpha0 = 0 | **REFUTED** (Ex 2) |
| Q | Hidden quadratic form, scalar Phi, **P ≡ 1**, sector condition (SC) on spec Q (Thm 2) | **PROVED** (weights for q > 2 not proved: SC is not congruence-invariant) |
| Q0 | SGD, any B, **single read**, **no tilt** (Thm 3) | **PROVED for P ≡ 1**. Idealised: tilt gamma = 0 never occurs for the real gate (gamma ≠ 0 generically), so Thm 3 does not apply to the release gate; it is a structural test case |
| Q-tilt | B >= 2 (hidden pairs of several positions) with tilt, single read | OPEN |
| SwiGLU-1 | One non-polynomial gate argument per integral, B = 1, P ≡ 1 (or weights in (b,z) only), SGD, theta_1, SiLU or ReGLU (Cor 4) | **PROVED**. NOT proved: integrals coupling two reads (Gram moments, covariances of the W_d h_u), and P ≥ 2 positions |
| SwiGLU-k | theta_2+, SiLU | OPEN; ReGLU+SGD via D4 (not proved here) |
| Gains | RMSNorm gains under SGD: only moments enter | PROVED, no O2 (as W5; coefficients not re-derived) |
| Slice | Separately real-analytic => f ≡ 0 or Z(f) null (Prop 5) | **PROVED**; Z(f) need not be closed; slicing does not propagate (§3.5) |
| E-hid | Hiddenness necessary for the quadratic argument with a c-free test of the same Gaussian (Ex 3) | model only; growth transferred from W5 E1/E2 |
| **R2b-1** | Two reads of one hidden pair (B = 1), c-dependent ratio rho = kappa_r'/kappa_r, Borel Phi_1, Phi_2 | **REFUTED** (Ex 4) |
| **R2b-2** | Same, Phi_1, Phi_2 only analytic and polynomially bounded on a strip \|Im z\| < w of any fixed width (hence SiLU's class) | **REFUTED** (Ex 4: entire bounded lacunary Phi, strip width arbitrary). Strip-analyticity does not rescue |
| R2b-3 | Same, anchor Phi_1 analytic and poly bounded on a *sector-strip* {\|Im z\| < eta\|Re z\| + w} (SiLU qualifies), Phi_2 Borel with fresh Gaussian noise in its base | **sketch only** (Rule J, §R2b.3): analytic; gaps named. Not claimed PROVED |
| R2b-4 | Pencils (>= 2 hidden pairs, non-proportional Q_r) | OPEN; Borel/strip case REFUTED a fortiori (embeds Ex 4) |

## 2. Statements

**Thm 1.** y has a carrier density satisfying Lemma A (e.g. N(0,Sigma(c))). w, m, s Borel, poly growth; alpha, beta real-analytic near c0, alpha(c0) beta(c0) != 0;
P = sum p_ij(c) b^i z^j, p_ij analytic; Phi, g Borel poly growth. Then F(c,y) := E_{b,z}[P Phi(w - m b(alpha z + beta s b))] is holomorphic on a polydisc independent of y with
|F| <= C(1+|y|)^q', and K = E[g F] is real-analytic. Necessity: alpha0 != 0 (Ex 2); beta0 != 0 for unbounded s (Ex 1); hiddenness (Ex 3). Poly growth for convenience.
**Thm 1'.** sup|s| < inf: beta(c0) = 0 allowed.
**Thm 2.** xi ∈ R^q standard Gaussian, indep. of y; Q(c,y) complex symmetric, holomorphic in c, real for real c, |Q| <= C(1+|y|)^r; (SC): all eigenvalues satisfy |arg lam| <= theta or |arg(-lam)| <= theta
(or are identically 0 on the polydisc). Then F(c,y) = E[Phi(w - xi^T Q xi)] (P ≡ 1) is holomorphic, |F| <= C(1+|y|)^q'.
**Thm 3.** SGD theta_1, one read u, batch B, tilt ≡ 0: shift b^T D~ z, b = Lam_b xi_b, z = L xi_z, D~ = D_M K, D_M = diag M(a_v), K = diag kappa_uv(c) with kappa_uv(c0) != 0, Lam_b, L invertible near c0. Then (SC) holds, so Thm 2 gives analyticity of E Phi(w - shift) (P ≡ 1).
**Prop 5.** f separately real-analytic on a box => f Borel, and f ≡ 0 or Leb(Z(f)) = 0.

## 3. Proofs and counterexamples

### 3.1 Law of the hidden pair
X = (b,z)Q'(b,z)^T, Q' = (A/2)[[2tau,1],[1,0]], tau = B/A = beta s/alpha (m cancels). Eigenvalues e_± = tau ± sqrt(1+tau^2), e_+ e_- = -1, eigenvectors (e_±,1)^T bilinearly orthogonal.
X = lam_+ Y1^2 + lam_- Y2^2, lam_± = (A/2)e_±, (b,z)^T = O Y, O = (v_+ v_-), v_± = (e_±,1)/sqrt(1+e_±^2) (real orthogonal for real c).

### 3.2 Sector lemma L1
alpha, beta ∈ C near real alpha0, beta0 != 0; rho = beta/alpha has |arg rho - {0,pi}| < vartheta < pi/4; s ∈ R arbitrary; tau = rho s = t e^{i psi}, |psi| < vartheta, t ∈ R.
(i) Re(1+tau^2) = 1 + t^2 cos 2psi > 0, sqrt(1+tau^2) principal holomorphic, arg ∈ [0,psi]. (ii) t >= 0: tau and sqrt(1+tau^2) lie in the cone [0,psi], so does e_+; t < 0: 1/e_+ = sqrt(1+tau^2) + |t|e^{i psi} lies in [0,psi]. So |arg e_+| <= vartheta for every s.
(iii) lam_+ = (alpha m/2)e_+, lam_- = -(alpha m/2)/e_+: double-sector bound theta = vartheta + O(|alpha-alpha0|), uniform in s, m. (iv) |1+e^2| >= cos(2 vartheta)(1+|e|^2), so entries of O are bounded by (cos 2 vartheta)^(-1/2), holomorphic in c. (v) |lam_±| <= C|m|(1+|rho||s|).
For bounded s, tau is small and beta0 = 0 is allowed. At beta0 = 0 with unbounded s, tau = rho s takes every phase and 1+tau^2 = 0 is reached: the only place the sector fails.

### 3.3 Gamma bound L2
For real lam_j > 0, Y = sum_{j<=k} lam_j Y_j^2 has density f(y;lam) = y^(k/2-1)(2pi)^(-k/2) prod lam_j^(-1/2) ∫_simplex prod v_j^(-1/2) exp(-(y/2) sum v_j/lam_j) dv, holomorphic for Re(1/lam_j) > 0.
If |arg lam_j| <= theta, then |f(y;lam)| <= (cos theta)^(-k/2) f(y;Lam), Lam_j = |lam_j|/cos theta. (Same on the negative side.) Only densities are complexified; Phi is evaluated at real points.

### 3.4 Proof of Thm 1, Thm 2
Define F by the formula: F(c,y) = sum_{i,j even} p~_ij(c,y) ∫∫ (y_+/lam_+)^(i/2)(y_-/lam_-)^(j/2) Phi(w - y_+ - y_-) f(y_+;lam_+) f(y_-;lam_-) dy, with P(OY) = sum p~_ij Y1^i Y2^j, p~_ij holomorphic and bounded
(odd monomials vanish for real c since Phi(w - lam_+Y1^2 - lam_-Y2^2) is even in each Y_i; O real orthogonal gives the identity with E_{b,z}). By L2 and |Phi| <= C(1+|x|)^q the integrand is dominated by
(cos theta)^(-c0) E[(1+|w|+Lam_+Y1^2+Lam_-Y2^2)^q (Y1^2)^(i/2)(Y2^2)^(j/2)] <= C(1+|w|+Lam_++Lam_-)^q <= C(1+|y|)^q'. Morera + Fubini: holomorphic. For m(y) = 0, F = E[P]Phi(w). Outer step: Lemma A. ∎
Thm 2 (P ≡ 1): same formula with eigenvalues lam_j(c); F is continuous in c (symmetric function of the multiset, dominated convergence), holomorphic where the number of distinct eigenvalues is locally constant (open dense), and Riemann's extension theorem for bounded functions off a proper analytic set gives holomorphy. ∎
**Weights for q > 2: not proved.** The tilt trick E[prod xi^T R_k xi Phi] = d_t[...Q_t...] needs (SC) for Q_t = (I - 2tR)^(-1/2) Q (I - 2tR)^(-1/2); a real near-identity congruence can move small eigenvalues of a complex symmetric Q by O(t||Q||), unrelated to their size, so (SC) is not stable. Thm 1 avoids this by explicit parity for q = 2.

### 3.5 Counterexamples
**Ex 1 (beta0 = 0, ReGLU gate, Phi = cos(tau0 x), g ≡ 1).** For a > 0: E e^{i tau0(a - X)} = e^{i tau0 a}(A0 + 2i beta tau0 a)^(-1/2), A0 = 1 + alpha^2 tau0^2. K(beta) = const + Re J, J = ∫_0^∞ e^{i tau0 a - a^2/2}(A0 + 2i beta tau0 a)^(-1/2) da, holomorphic off the cut i(0,inf). Jump across beta = iy: -2i e^{i tau0 a* - a*^2/2}(2y tau0)^(-1/2) Gamma(1/2)(a* - i tau0)^(-1/2)(1 + O(a*^-2)) != 0, a* = A0/(2 y tau0). Re J(beta) = ½[J(beta) + J~(-beta)] with J~'s cut on the negative imaginary axis, so S has the same nonzero jump across +i(0,y0); a convergent power series would be continuous across it. Contradiction: K is C^∞ (flat jump) and not real-analytic at beta = 0. (Phi bounded smooth, not a primitive.)
*Status of beta0 = 0 for step/relu/SiLU:* Baire/Banach–Steinhaus gives non-analyticity for some poly-growth g if F(·;a) has radius <= alpha/|s(a)| (singularity at tau = ±i; for step an arccot-type log singularity, from memory). This is an **expectation**, not proved; the only rigorous statement is Ex 1.
**Ex 2 (alpha0 = 0).** m ≡ 1, s ≡ 0, g = Phi = relu: K(alpha) = K0 + c2 alpha^2 + (phi(0)/12)E|bz|^3 |alpha|^3 + ..., not C^3.
**Ex 3 (hiddenness).** For the model K(kappa) = E[h(N + kappa Y^2) psi(Y^2)] (a quadratic argument whose Gaussian Y is also tested c-freely; not literally the gate, which has the b z term), h, psi lacunary as in W5 E2: matched terms are singular at kappa0 ± i/(2 s_n); the coefficient growth is transferred from W5 E1/E2, not recomputed. Thus b must not enter any c-free non-polynomial map; in a SwiGLU block it enters only polynomially.
**Prop 5 proof.** Borel: piecewise-linear interpolation in the first variable of f(·,y), jointly continuous, pointwise convergent; induct on n (Lebesgue: separately continuous = Baire class n-1, from memory). n = 1 trivial; if Leb(Z) > 0, Fubini over the last coordinate gives E (positive measure) with f(x,·) ≡ 0 for x ∈ E, then f(·,t) vanishes on E for every t, so ≡ 0 by induction. **Z(f) need not be closed:** f(x,y) = xy/(x^2+y^2) - ½ (f(0,0) := -½) is separately analytic, discontinuous at 0, and Z = {x = y != 0} is not closed. Propagation: stage-j integral G_j(theta(c)) with theta only separately analytic needs G_j jointly analytic in theta; lines in c are curves in theta. So slicing helps only for a last integral with a moving direction, giving "≡ 0 or null", never closedness. (Bochnak–Siciak, from memory, needs C^∞ first.)

## 4. Applications (single read)

**4.1 Cor 4 (theta_1, SGD, B = 1, SiLU or ReGLU).** The shift on a^(1) is lambda(c) delta_a (the Z-dot terms are multiples of delta_a, W5 §5): alpha = lambda p, beta = lambda gamma, tau = (gamma/p)S(a), base a' a Gaussian carrier correlated with a (analytic covariance). Hidden b, z enter only polynomially elsewhere.
**Scope:** every stage integral that has *one* c-dependent non-polynomial gate argument and weights polynomial in (b,z) only (extra hidden coordinates independent of (b,z) factor out) is analytic on {alpha beta != 0, pivots, normalisers != 0} ∪ {gamma ≡ 0 components}. Not covered: integrals coupling two gate arguments (Gram moments E[Phi_1(V_r)Phi_2(V_r')], covariances of the W_d h_u), i.e. any program with P >= 2 positions or B >= 2 sharing hidden pairs; those are Round 2b. So "all limit scalars at theta_1 are analytic" is **not** claimed.
**4.2 Thm 3, sectoriality written out.** For one read, X = xi_b^T N xi_z (no tilt), N = ½ Lam_b^T D~ L, spec(Q) = ± sqrt(spec(N N^T)), N N^T ~ ¼ A Sigma_b, A = D~ Sigma_z D~ = D_M Theta D_M, Theta := K Sigma_z K = (KL)(KL)^T, Sigma_b = Lam_b Lam_b^T.
Theta and Sigma_b depend on c only. For a complex symmetric Theta = Theta_0 + Delta with Theta_0 real SPD (lambda_min >= theta_0 > 0, as K_0 invertible and Sigma_z ≻ 0) and ||Delta|| <= delta: for every complex w, |w*Delta w| <= (delta/theta_0) w*Theta_0 w, so w*Theta w lies in a sector of half-angle O(delta/theta_0). With w = D_M y (D_M real diagonal, Hermitian): y*(D_M Theta D_M)y = w*Theta w, in the same sector, **for every D_M** (the earlier worry about D_M between non-diagonal factors does not arise: D_M multiplies only once). Same for Sigma_b. On the support of D_M compress (nonzero spectrum of PAP^T B); zero rows give exact zero eigenvalues.
**Lemma (product of sectorial matrices).** y*Ay, y*By in {|arg| <= theta} for all y ≠ 0 (Hermitian parts ≻ 0) => every eigenvalue of AB has |arg| <= 2 theta. Proof: B invertible; ABx = lam x, u = Bx gives A u = lam B^(-1)u, lam = (u*Au)/(u*B^(-1)u), and u*B^(-1)u = conj(v*Bv), v = B^(-1)u. ∎ Hence (SC) for Q, Thm 3.
**4.3 theta_2+.** a^(2) contains M(a^(1)) with a^(1) quadratic in hidden: no exact law. ReGLU: D4 (W7; CM11 verified only via summary; Cor D4.1 conditional) covers every theta_k, B, because all random variables are piecewise polynomial in Gaussians with analytic scalar coefficients and SGD has no outer integral. SiLU: missing an integration-stability theorem for Gaussian integrals of R_an,exp-definable functions. AdamW: nested outer integrals.
**4.4 Gains.** As W5 §5(c): the gain-scaled vector feeds only matrices; non-polynomial positions see only moments of polynomials in the hidden coordinates: no O2 (not re-derived here).

## Round 2b — joint reads of one hidden pair

**Setting (smallest case).** One training position (B = 1, one hidden pair), shift X = m b(alpha z + beta s b) with law f_c (Gamma-convolution, §3.3). Two reads r, r' with c-analytic coefficients kappa_r, kappa_r': V_r = a_r - kappa_r X, V_r' = a_r' - kappa_r' X, bases a_r, a_r' Gaussian carriers with fresh independent noise (variances analytic > 0).
J(c) = E[g(a_u)Phi_1(V_r)Phi_2(V_r')]. Rescaling absorbs kappa_r into X: the only new c-dependence is the **ratio** rho = kappa_r'/kappa_r inside a non-polynomial argument: Phi_2(a_r' - rho X'). (Single reads have no ratio: that is why Thm 1 works.)

### R2b.1 Ex 4 (REFUTED for strip-analytic Phi, any width)
Fix rho0 > 0, rho(c) = rho0 + c non-constant analytic, kappa_r ≡ 1. Take s_n = 2^n, lam_m = s_m/rho0, weights c_n = a_n = e^{-w s_n} with w > 0 arbitrary (e.g. w = 2pi), Phi_1(x) = sum c_n cos(s_n x), Phi_2(x) = sum a_m cos(lam_m x). Both are bounded, entire, and |Phi_i(x+iy)| <= sum e^{-w s_n}e^{s_n|y|} < inf for |y| < w: **analytic and bounded on a strip of any prescribed width** (a fortiori polynomially bounded on |Im z| < pi).
Independent bases a_r ~ N(0,sigma_1^2), a_r' ~ N(0,sigma_2^2): averaging gives E e^{i(s_n a_r ∓ lam_m a_r')} = e^{-(s_n^2 sigma_1^2 + lam_m^2 sigma_2^2)/2}, and E e^{-i u X} = f^(-u) = (1 + 2iBu + A^2u^2)^(-1/2) (A, B as in §3.1, conditioning on a_u with m(a_u) != 0). So
J = ½ sum_{n,m} c_n a_m e^{-D_{nm}} E_{a_u} Re f^(-(s_n ∓ rho lam_m)) , D_{nm} = (s_n^2 sigma_1^2 + lam_m^2 sigma_2^2)/2.
f^ is singular at u = i(B ± sqrt(A^2+B^2))/A^2 (purely imaginary). For (n,m) with n != m or the "+" sign, the singularities in rho lie at |Re rho - rho0| >= rho0/2: those terms form a holomorphic function R near rho0 (uniform Gaussian damping and bounds |f^| <= 1/sqrt(...) for the dominated sum). The matched diagonal terms T_n(rho) = ½ c_n a_n e^{-D_nn} E_{a_u} Re f^(-s_n(1 - rho/rho0)) have Taylor coefficients at rho0 for even j: (−1)^(j/2) c_n a_n e^{-D_nn}(s_n/rho0)^j E_{a_u}[A^j|P_j(iB/A)|] (Legendre: P_j(ix) = i^j × positive, so the real part is nonzero and of one sign), all n with the same sign. For each j there is a dyadic s_n with s_n^2 ∈ [j/(8 sigma^2), j/(2 sigma^2)], so |coeff_j| >= (c j)^(j/2) e^{-O(j)}: radius of convergence 0. If J were analytic at rho0, T = J - R would be. **J is C^∞ and not real-analytic at rho0.** (As W5 E2 / E1.)
Realisation in the engine: kappa_r(c)/kappa_r'(c) = ratio of two Gram moments <x_r,x_u>, <x_r',x_u> of the stream, analytic and non-constant in c.
**Conclusion:** analyticity of the joint read cannot follow from analyticity/polynomial bounds of Phi on a strip: bounded entire Phi_1, Phi_2 of any strip width give a non-analytic joint read. Any positive rule must use more (below). The counterexample is non-primitive (lacunary Fourier support); it only refutes the *rule*, not SiLU.

### R2b.2 What distinguishes SiLU from Ex 4 (heuristic)
Ex 4 non-analyticity comes from the matched Fourier supports of Phi_1, Phi_2 at ratio rho0, which are lacunary (discrete). For SiLU the singular positions of a pinch (pole of Phi_1(w_1 - x) against a pole of Phi_2(w_2 - rho x): rho_*(w) = (w_2 + i pi q)/(w_1 - i pi p)) are smeared in Re rho_* by the Gaussian carrier w_2, and a Cauchy integral of an analytic density has no growth in Taylor coefficients (g^(j)/j! of a Gaussian is ~ 1/sqrt(j!)). At *fixed* carriers the radius of K_w(rho) is ~1/w (non-uniform, W6 E1 type), so the conditional Lemma-A route fails; analyticity, if true, lives after integrating the carriers.

### R2b.3 Rule J (sketch, NOT claimed proved)
**Statement.** Suppose (J1) the anchor Phi_1 is analytic with polynomial bound on the sector-strip Omega_eta = {|Im z| < eta|Re z| + w} for some eta, w > 0 up to a discrete set of poles on Re z = 0 whose residue terms are bounded (SiLU: poles at ±i pi(2k+1), all in |Im z| >= pi); (J2) Phi_2 Borel of polynomial growth and the base a_r' of V_r' has fresh Gaussian noise tau(c)^2 > 0 given the c-free tested carriers (a_u). Then J(c) is analytic where alpha beta rho != 0.
**Route.** Fourier in Phi_2: E_N[Phi_2(mu a_u + tau N - rho x)] = ∫ Phi^_2(t) e^{-tau^2 t^2/2 + i t mu a_u} e^{-i rho t x} dt (Gaussian smoothing makes the t-integral absolutely convergent against any poly-bounded Phi^_2 as distribution on S). So J = ∫ dt Phi^_2(t) e^{-tau^2t^2/2 + i t mu a_u} g_1(rho t) with g_1(v) = ∫ Phi_1(a_r - x) f(x) e^{-i v x} dx. For complex rho = |rho|e^{i eta'} rotate x -> x e^{-i eta'}: rho t x becomes real, |e^{-i v x}| = 1, and g_1(rho t) = (rotated integral, bounded by ∫|Phi_1(a_r - s e^{-i eta'})||f(s e^{-i eta'})| ds) + (residues at poles x_k = a_r ∓ i pi(2k+1) crossed, of size |f(x_k)| e^{-|v| pi (2k+1)} <= poly(a_r)); the number of poles crossed is ~ |a_r| tan eta'/(2 pi) (poles are dodged with semicircles on the side that gains the factor e^{-|v|}). Since f_c is real-analytic on x > 0 and x < 0 separately (log singularity at 0 is integrable), the rotation is allowed; the Gaussian damping e^{-tau^2t^2/2} dominates any e^{C|t|}. Result: J holomorphic in |arg rho - 0| < eta0 uniformly in (a_r, a_u), polynomially bounded, so Lemma A finishes.
**Gaps.** (i) bounds of K_0(kappa x) e^{mu x} for complex (alpha, beta, x) in sectors (needed jointly with the sector lemma; from memory); (ii) uniform pole dodging near contour-pole coincidences; (iii) (J2) fails if r = u (the read at the training position: its base a_u is the c-free tested carrier, no fresh noise): then Phi_2-side smoothing is absent and the question is OPEN; (iv) the anchor must be one of the two reads; both Phi's being lacunary (Ex 4) violates (J1) (e^{s_n |Im z|} grows linearly in |Re z| along the rotated contour, exceeding any fixed width w); (v) steps/relu as the anchor are not analytic in Omega_eta: Rule J does not cover them, and for relu/step the matching Fourier support is not lacunary, so no counterexample either: OPEN.
**Verdict for SiLU:** two reads, one hidden pair, anchor SiLU: *plausibly analytic* (Rule J sketch), not proved; strip-analyticity of width pi, as such, is provably insufficient (Ex 4).

### R2b.4 Pencils (P >= 2 positions, B >= 2)
X_r = xi^T Q_r xi with Q_r = sum_u kappa_ru(c) Q_u^(0)(a) non-proportional: the joint law of (X_r, X_r') is a bivariate generalised chi-square, with the characteristic function det(I - 2i t_1 Q_r - 2i t_2 Q_r')^(-1/2). Diagonalising the *pencil* t_1 Q_r + t_2 Q_r' is possible only for simultaneously diagonalisable pairs (proportional or commuting); otherwise Y-coordinates cannot absorb c. Ex 4 embeds (set kappa_ru = 0 for u >= 2), so Borel and strip-analytic Phi are refuted for pencils too. For SiLU: OPEN; Rule J would need a bivariate version of the gamma bound L2 (density of (X_r, X_r') is a function on R^2 with a 2-parameter complexified structure) which I do not have.

## 5. What I could not do; next steps
1. Rule J complete proof (gaps (i)-(iii)), then the bivariate/pencil version: the exact obstruction is the absence of a joint Gamma-convolution density for non-commuting Q_r, Q_r'.
2. (SC) for B >= 2 with tilt (single read); beta0 = 0 for primitives; Thm 2 with weights (needs a congruence-stable form of (SC)).
3. Assessment for the release gate: single reads are settled at theta_1 (B = 1); the release program's joint reads at P >= 2 are **not** proved, and the only rigorous negative result (Ex 4) shows that no hypothesis of the form "Phi analytic and polynomially bounded on a strip" can close it. The honest candidates are (a) sector-analytic anchors with fresh noise (Rule J) for B = 1 and (b) D4 for ReGLU; SiLU+AdamW remains open.

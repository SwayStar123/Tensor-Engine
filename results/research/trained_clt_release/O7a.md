# O7a: small-ball exponent of matrix-vector sums after discontinuous levels (sign / Lion / H_eps / Adam at eps_n/s_n -> 0)

Worker O7a. Sources (all `origin/pro-answers`): `results/audits/P452_referee_T4.md` (R4, wins), `P452/T4b.md` (§4 Thm C, Prop 4.2, §5.1 CE1, §5.3 CE2, §5.4, §6 (X*)), `P452/T4a.md` (§4.4 Cor B.3, §5.1 Ex 5.1, §5.2, §5.3, Conj G), `specs/p450_followups_v2.md` §0, §C O7.
Nothing executed. Every number below is hand-computed in the file. Notation: eps = n^{-1/2}; P_n = (1/n) sum over rows; rms(y) = (P_n y^2)^{1/2};
"exponent" = limit of log(size)/log n. Status labels as in the brief; H# = hypothesis.

## 0. Verdicts

| # | Statement | Status |
|---|---|---|
| 1 | Row output change D_i = F(rho0_i + eps beta_i) - F(rho0_i), F 0-homogeneous bounded, \|grad F\| <= L/\|rho\|: E\|D\|^2 <= K r_a(eps) if the blow-up ratio W = \|beta\|/\|rho0\| has tail P(W > s) <= C s^{-a}. r_a = eps^a (a<2), eps^2 log(1/eps) (a=2), eps^2 (a>2). rms exponent: -a/4 (a<2), -1/2 (a>=2, sqrt(log) at a=2) | Thm 1 PROVED |
| 1' | Sharp: exponent -a/4 for a<2 (jump class exact; smooth-tail class under (L)); the sqrt(log n) at a=2 is exact for d>=2 (explicit integral); a>=2 is necessary and sufficient for exponent -1/2 in the class | Thm 2, CX1-CX3 PROVED |
| 1'' | Perturbation proportional to the limit row (global scalars times coordinates, incl. all live loss factors) costs <= C eps, never a singular term (a = infinity) | Cor 1.3 PROVED |
| 1''' | Row types: tanh a = inf (super-polynomial); SiLU/GELU/RMSNorm/SwiGLU a = B_eff (live coordinates), logs only; a = 1 at B_eff = 1 or zero-limit loss factor (CE1); zero of order m gives a = B_eff/m | Prop 1.5 PROVED given structure H5 |
| 1'''' | History length m >= 2 does NOT raise a (fixed batch): a = dim of the row-innovation space; fresh batches add | Prop 2 PROVED |
| 2 | Adam eps_n/s_n = tau = n^{-gamma}: rms exponent -1/2 + min(gamma,1/2)(2-a)/2 for a<2, -1/2 for a>=2; scalars -1/2 + min(gamma,1/2)(1-a) for a<1, -1/2 (log at a=1) for a>=1. Matches sign at gamma = 1/2 | Thm 3 PROVED upper; lower in CE1 class PROVED |
| 3 | Nested chain (fresh innovation at each discontinuity): E q_j ~ eps^{r_j}, r_j = a_j min(1, r_{j-1}) (shift coupling), r_j = min(r_{j-1}, a_j min(1,r_{j-1})) (row coupling). a_j >= 1 for all j: NO decay with depth, vector exponent -a_j/4 (-1/4 at a=1) at every depth; a<1: exponent -a^j/4 (hand-checked CX4) | Thm N CONDITIONAL on (FI), PROVED in the chain class |
| 3' | Exponent -1/2 after k levels for vectors iff every discontinuity upstream along row-coupled paths and the last one has a >= 2 (needs >= 2 live bounded-density innovation coordinates); a single codim-1 row kink anywhere caps vectors at -1/4 | CONDITIONAL (NP2) |
| 3'' | General networks (pair-level nesting, T4a Conj G / T4b (X*)) | OPEN (what is missing: §7) |

## 1. One discontinuous level: the rate formula

### 1.1 Setting

Rows omega_i iid P. After the column average the pair kernel S(omega_i, omega_j) = Q(<rho_i, sigma_j>) has become a *row map* F(rho_i) = E_sigma[Q(<rho_i, sigma>) v(sigma)] (T4b Prop 3.2, Lemma 3.3; (P3) = F smooth on the sphere). Q = sign, Lion, Adam at history m (eps = 0): Q(lambda g) = Q(g) for lambda>0, so F(lambda rho) = F(rho).
The *limit discriminant* rho0(omega) in R^d is the row argument at the TP limit; the finite-n row argument is rho0 + eps beta(omega) (beta: CLT-scale perturbation: global scalars theta_n - theta0 = O_P(eps) times row functions, and row-level fluctuation of upstream vectors).

- **H1 (row map).** F: R^d \ {0} -> R^p is C^1, \|F\| <= M, \|grad F(rho)\| <= L/\|rho\|. (Gaussian columns: T4b Prop 3.2/(P3); non-Gaussian columns with (Col) up to log factors, §1.5.)
- **H2 (blow-up tail).** W := \|beta\|/\|rho0\| (= +inf where rho0 = 0) satisfies P(W > s) <= C_W s^{-a} for s >= 1, some a > 0. (Sufficient: beta independent of T = \|rho0\| with E\|beta\|^a < inf and P(T <= t) <= C t^a, since P(\|beta\| > sT) = E[P(T < \|beta\|/s | beta)] <= C s^{-a} E\|beta\|^a.)

**Lemma 1.1 (modulus).** Under H1, for \|rho0\| > 0 and eps >= 0: \|D\| <= C_1 min(1, eps W), C_1 = max(2M, 2L).
*Proof.* If eps\|beta\| > \|rho0\|/2 then \|D\| <= 2M <= 2M min(1, 2 eps W). Else every point rho_t = rho0 + t eps beta, t in [0,1], has \|rho_t\| >= \|rho0\|/2, so \|D\| <= sup\|grad F\| eps\|beta\| <= 2L eps W. ∎

### 1.2 Theorem 1 (sufficiency; small-ball -> rate) - PROVED

Under H1, H2 and eps in (0, 1]: E\|D_1\|^2 <= C_1^2 [eps^2 + C_W eps^a J_a], with
J_a = 2/(2-a) (a<2), J_2 = log(1/eps^2), J_a = 2 eps^{2-a}/(a-2) (a>2). Hence E\|D_1\|^2 <= K r_a(eps), and P_n\|D\|^2 = O_P(r_a(eps)) (Markov; rows are iid given the frozen quantities).
In n (eps = n^{-1/2}): **rms(D) = O_P(n^{-a/4}) for a<2; O_P(n^{-1/2} sqrt(log n)) for a=2; O_P(n^{-1/2}) for a>2.**
*Proof.* X = min(1, eps^2 W^2) in [0,1]; E X = int_0^1 P(eps W > sqrt s) ds. For s <= eps^2 use 1. For s > eps^2, P(W > sqrt s/eps) <= C_W (eps/sqrt s)^a (here sqrt s/eps >= 1). So E X <= eps^2 + C_W eps^a int_{eps^2}^1 s^{-a/2} ds. The integral is 2/(2-a) (a<2, drop the -1 term), log(1/eps^2) (a=2), (eps^{2-a} - 1)/(a/2 - 1) <= 2 eps^{2-a}/(a-2) (a>2). Also eps^2 <= eps^a for a<=2. Multiply by C_1^2 (Lemma 1.1). ∎
(L^p version, same proof: E\|D\|^p <= K eps^{min(a,p)}, a log at a = p. So scalars (L^1 bound of a weighted sum) are n^{-1/2} iff a >= 1, n^{-a/2} for a<1; vectors in rms need a >= 2. This is exactly the gap R4 §2 found.)

R4's heuristic P_n\|Dy\|^2 ~ E min(1, 1/(n\|rho0\|^2)) is the case W = 1/T, beta = O(1).

### 1.3 Corollary 1.3 (harmless perturbations) - PROVED

If \|beta(omega)\| <= C_Lambda \|rho0(omega)\| on the support (e.g. beta = Lambda rho0 with Lambda a bounded diagonal matrix of global scalars: perturbed loss factors chi_u = chi0_u + eps zeta_u with every live chi0_u != 0, rho_u = chi_u r_u), then W <= C_Lambda, H2 holds for every a, and \|D\| <= C_1 min(1, eps C_Lambda): **rms(D) <= C eps, exponent -1/2 exactly with no log, whatever the small-ball of rho0.** (Lemma 1.1.) The Hoeffding/DKW column fluctuation adds O(sqrt(log n) n^{-1/2}) per row uniformly (T4b CE1 step 2), also exponent -1/2.
So a singular term needs a perturbation component *not proportional* to rho0: (i) a zero-limit loss factor chi0_u = 0 with chi_u = O(eps) (CE1), or (ii) row-level perturbation of upstream rows (any step k >= 2: Delta h_i = eps d_i with d_i not proportional to the backward row). This answers the question where the engine can read -1/2 for vectors at step 2: the step-1 update with all live chi0_u != 0 (LM cross entropy: chi0 = 1/V - e_label, no zero entry, T4b §4 end) is covered by Cor 1.3, not only by Thm 1.

### 1.4 Theorem 2 (necessity / sharpness) and counterexamples - PROVED

**(L) nondegeneracy.** F continuous on the sphere, 0-homogeneous; there are g, b_0, b_1, c_1, t_0 > 0 with E_t := {\|rho0\| <= t, b_0 <= \|beta\| <= b_1, \|F(+-beta^) - F(rho0^)\| >= g} (hats = unit vectors) satisfying P(E_t) >= c_1 t^a for t <= t_0.
**Theorem 2.** Under (L), for eps small and either sign of the perturbation: E\|D\|^2 >= c eps^a. With the concentration of P_n\|D\|^2 below: **rms(D) >= c n^{-a/4}**. Hence in the class, exponent -1/2 iff a >= 2 (a<2 gives exponent -a/4 > -1/2).
*Proof.* F uniformly continuous on the sphere: there is kappa>0 with \|F(u) - F(beta^)\| <= g/2 whenever the angle between u and beta^ is <= arcsin(kappa)... Take t = kappa b_0 eps. On E_t, rho0 + eps beta = eps\|beta\|(beta^ + rho0/(eps\|beta\|)) with \|rho0\|/(eps\|beta\|) <= kappa, so \|F(rho0 + eps beta) - F(beta^)\| <= g/2 and F(rho0) = F(rho0^) (homogeneity); so \|D\| >= g/2 on E_t, E\|D\|^2 >= (g^2/4) c_1 (kappa b_0)^a eps^a. Concentration: rows iid given the frozen scalars, \|D\| <= 2M, Var(P_n\|D\|^2) <= 4M^2 E\|D\|^2 / n, ratio to mean^2 <= 4M^2/(n E\|D\|^2) <= C n^{a/2-1} -> 0 (a<2). ∎

**CX1 (jump class, every a, exact).** x has density (a/2)\|t\|^{a-1} on [-1,1] (P(\|x\| <= t) = t^a, symmetric), D_i = sign(x_i + theta) - sign(x_i), theta = eps zeta in (0,1). D_i = 2 iff -theta < x_i < 0, probability int_0^theta (a/2) t^{a-1} dt = theta^a/2. So E D^2 = 4 (theta^a/2) = **2 theta^a exactly**; P_n D^2 = 2 theta^a (1 + o_P(1)) for a<2; rms = sqrt2 theta^{a/2} = sqrt2 zeta^{a/2} n^{-a/4}. a=1 with a Gaussian x instead: E D^2 = 4(Phi(theta) - 1/2) = 4 phi(0) theta + O(theta^3) = (4/sqrt(2 pi)) theta (T4a Ex 5.1, rechecked). For a>2 this jump gives eps^a << eps^2: the exponent -1/2 then comes from the smooth fluctuation floor eps^2 (T4a Ex 5.1's D', rms n^{-1/2}); a>=2 suffices and is needed for the jump class only through the floor.

**CX2 (a = 2, smooth tail, the sqrt(log) is exact).** d=2, F(rho) = rho_2/\|rho\| (= sin of the angle; H1 with M=1, L = 1 since grad F = (-rho_1 rho_2, rho_1^2)/\|rho\|^3, norm = \|rho_1\|/\|rho\|^2 <= 1/\|rho\|), rho0 ~ N(0, I_2) (bounded density, a=2), beta = (0,1) fixed (W = 1/T: P(W > s) = P(T < 1/s) = 1 - e^{-1/(2 s^2)} <= 1/(2s^2), a=2). D = F(rho0 + eps e_2) - F(rho0).
Claim: **E D^2 = (3/8) eps^2 log(1/eps) + O(eps^2).** Proof. Region r = \|rho0\| <= 2 eps: \|D\| <= 2, P(r <= 2eps) <= 2 eps^2: contributes O(eps^2). Region r > 2 eps: segment stays at distance >= r/2 from 0; d/d rho_2 F = rho_1^2/\|rho\|^3 = cos^2(phi)/r; second derivatives are homogeneous of degree -2, so D = eps cos^2(phi)/r + R, \|R\| <= C eps^2/r^2. D^2 = eps^2 cos^4(phi)/r^2 + O(eps^3/r^3) + O(eps^4/r^4). In polar coordinates (density e^{-r^2/2} r dr dphi/2 pi), int_{2eps}^inf eps^3 r^{-3} r dr = eps^3/(2 eps) = O(eps^2), likewise the eps^4 term; and E[cos^4(phi)] = 3/8, int_{2eps}^inf e^{-r^2/2} dr/r = log(1/eps) + O(1) (since int_c^1 dr/r = log(1/c), int_c^inf (e^{-r^2/2} - 1_{r<1})/r dr = O(1)). Sum: (3/8) eps^2 log(1/eps) + O(eps^2). ∎ Concentration: Var/mean^2 <= C/(n eps^2 log(1/eps)) = C/log(1/eps) -> 0. So P_n D^2 = (3/16) n^{-1} log n (1 + o_P(1)): rms = sqrt(3/16) n^{-1/2} sqrt(log n), matching R4's "n^{-1} log n for a 2-d bounded density". Exponent -1/2, constant lost.
(For the d = 1 jump class a = 2 has no log (CX1); the log needs a continuous tail, i.e. d >= 2.)

**CX3 (a = 1, rho0 on a line: CE1).** rho0 = (A, 0), beta = (0, B), F = sin of the angle times sqrt(2/pi) (T4b §5.1 step 2: Phi(theta) = sqrt(2/pi) sin theta, 2 phi(0) = sqrt(2/pi)). D = sqrt(2/pi) B / sqrt(A^2 + B^2) (sign(R) factor irrelevant). If A has a density p continuous at 0: E[B^2/(A^2 + B^2)] = int p(A) B^2/(A^2+B^2) dA = \|B\| int p(B s)/(1+s^2) ds -> \|B\| p(0) pi (dominated convergence, p bounded). So **E D^2 = 2 p(0) \|B\| (1 + o(1))**, B = eps b: rms ~ sqrt(2 p(0) \|b\|) n^{-1/4}; with p(0) = p_0/\|chi0_1\|, P(\|psi'(h_1)\| <= t) = 2 p_0 t, p_0 = phi(g*)/\|psi''(g*)\| = 0.809 for SiLU (R4's number), this is R4's "rho(Delta W_1 s_2) ~ \|zeta\|^{1/2} n^{-1/4}". Check: P(W > s), W = \|B\|/\|A\| -> P(\|A\| < \|B\|/s) ~ 2 p(0)\|B\|/s: a = 1. ✓ (R4 CONFIRMED by hand; here from Thm 1/2 with a = 1.)

### 1.5 Prop 1.5: small-ball exponents of release-like rows - PROVED given H5

**H5 (row structure).** After removing common scalar factors (a frozen readout entry R_i, RMSNorm scale: they multiply rho0 and beta alike and drop out by homogeneity, T4b Prop 3.2.4), rho0 = (chi0_u r_u(omega))_{u <= B}, B_eff = #{u : chi0_u != 0} live coordinates; the live coordinates' underlying row variables (h_u) (forward pre-activations, backward Gaussians g_u = (W^T delta_u)_i) are jointly nondegenerate Gaussian (batch Gram nonsingular, distinct inputs; Lemma R) and independent of the beta-innovation. Then:
- **tanh / sigmoid** (psi' >= e^{-2\|x\|}, T4b Prop 4.2): P(\|psi'(h)\| <= t) <= P(\|h\| >= (1/2) log(1/t)) <= 2 exp(-log(1/t)^2/8) = t^{log(1/t)/8}: super-polynomial, **a = inf**. (Consistent with T4b CE1: no zero of psi' gives kappa = 0.)
- **SiLU / GELU / SwiGLU gate derivative**: psi' has simple zeros (SiLU g* = -1.2785, psi'' = 0.2178; GELU: GELU' = Phi + x phi, GELU'' = (2 - x^2) phi != 0 at x* ~ -0.75). P(\|psi'(h)\| <= t) = 2 p_0 t(1 + o(1)) per coordinate with h having a bounded density at g*; the other solutions (x -> -inf) are super-polynomially small. For B_eff coordinates with (h_u) nondegenerate Gaussian (bounded joint density) and the zero set the point (g*, ..., g*): **a = B_eff**.
- **RMSNorm-fed columns** (W_q, W_k, W_v, up, gate): sigma = x/rms(x), rms -> const, Gaussian up to a global scalar: the psi = id case of Lemma 4.3, (Col) holds. Backward through an RMSNorm is a global scalar times (I - x^ x^T/n): coordinates are smooth functions of Gaussians with bounded density at 0: **a = B_eff** again.
- **Products (SwiGLU)** rho_u = g_u SiLU'(h_u) b_u or SiLU(a_u) g_u: product of k independent factors each with bounded density at 0 has P(\|prod\| <= t) ~ c t log^{k-1}(1/t) (for k = 2: P(\|XY\| <= t) = 2 int p_X(x)... ~ 2 p_X(0)p_Y(0) t log(1/t)). Per coordinate **a = 1 with log^{k-1}** => B_eff coordinates: t^{B_eff} log^{B_eff(k-1)}; exponents unchanged (logs only; R4's "(Col) fails by a log" for SiLU(a)b columns costs a factor log(1/.) in the modulus (F is log-Lipschitz), exponents unchanged).
- **Zero of order m of the multiplier** (psi' ~ (x-g)^m): per coordinate a = 1/m, total a = B_eff/m (CE1-power: scalar n^{-1/(2m)}, vector n^{-1/(4m)} at B_eff = 1).
- **Multi-head / multi-position**: heads are blocks of rows with the same law (a unchanged). Positions raise B_eff by one live coordinate each, if their inputs are distinct and chi0_u != 0 (LM cross-entropy: all live). Equal inputs (same token, first layer): the shared psi'(h) factors out of rho0 (common factor, homogeneity) and the remaining (g_u) coordinates are bounded-density: a = number of distinct remaining Gaussians.
- **B_eff = 1 (single live coordinate) or the only live coordinate carrying a row-level kink**: a = 1, exponent -1/4 (CE1, Ex 5.1). Zero-limit loss coordinates do not count in B_eff (they enter beta, not rho0).
- **Attention scores / gates under H_unif, H_sym** (zero-limit gradient): rho0 == 0, a undefined: outside the class (in-law regime, R4 §4 C4).
*Proof of the a = B_eff claim.* rho0 = Psi(h) with Psi: R^B -> R^B C^1 near the finitely many zeros h*, dPsi invertible there (psi'' != 0, chi0_u != 0): \|Psi(h)\| ~ \|h - h*\|, P(\|Psi\| <= t) ~ vol(B_B) p(h*) t^B (bounded density p). ∎ At B_eff >= 2 the premise a >= 2 holds with margin; at B_eff = 2 the log of CX2 appears.

## 2. History length m >= 2 (Prop 2) - PROVED

Adam at eps = 0 with history (g_1, ..., g_m) (bias-corrected, beta_2 > 0): Q_0(g) = sum a_k g_k / sqrt(sum b_k g_k^2) is 0-homogeneous in g in R^m, continuous off g = 0 (codim m in history space). Lion: sign of a fixed linear form (also 0-homogeneous).
**Prop 2.** Let the history entries at the pair (i,j) be g_k = <rho_i^{(k)}, sigma_j^{(k)}> and rho_bar_i = (rho_i^{(1)}, ..., rho_i^{(m)}) in R^{mB}. Then F(lambda rho_bar) = F(rho_bar) for lambda > 0, so H1 holds in the variable rho_bar with singular set {rho_bar = 0} only. If rho_bar0 = Psi(omega) with omega in R^D the row innovations (bounded density) and dPsi injective at every zero (immersion), then P(\|Psi\| <= t) ~ t^D and **a = D, independent of m**; always P >= c t^D when a zero exists (\|Psi(omega)\| <= Lip \|omega - omega*\|).
*Proof.* Homogeneity is immediate: scaling all rho^{(k)} by lambda scales every g_k by lambda. The small-ball statement is as in Prop 1.5 with Psi: R^D -> R^{mB} (injective differential: \|Psi\| ~ \|omega - omega*\|). ∎
**Consequence.** The singular set of Q_0 is codim m in history space, but the m row discriminants are functions of the *same* row variable (fixed batch), so the zero set of rho_bar0 in omega-space has codim D: no gain from m >= 2. CE2 (a mixed history (eps a_i, b_i)) has rho_bar0 = (0, b_i), zero set {b_i = 0}, a = 1: vector rms n^{-1/4} for Adam (beta_1 > 0) **and for RMSProp (beta_1 = 0)**: Delta_i = sign(b)(q(eps a/b) - q(0)) is O(1) on \|b\| <= eps\|a\|, and q(inf) != q(0) (q = 1/sqrt(b_1 s^2 + b_2): q(0) = b_2^{-1/2}, q(inf) = 0), so (Thm 2, jump class). T4b's "RMSProp: D == 0" is the *mean drift* (the log of the scalar), not the vector size. Fresh batches per step bring new independent innovation blocks omega^{(k)} to each rho^{(k)} when each must vanish: a = sum_k D_k (additive; per data draw this is a fixed program, T3 lift) - stated, not proved.

## 3. Adam at eps_n/s_n = tau = n^{-gamma}: Theorem 3

Step kernel Q_tau(g) = g/(\|g\| + tau) (training-scale units; s_n normalises the live gradient, tau = eps_n/s_n). Scaling identity (exact): Q_tau(g) = Q_1(g/tau), so F_tau(rho) := E[Q_tau(<rho,sigma>) v] = F_1(rho/tau), grad F_tau(rho) = grad F_1(rho/tau)/tau.
**H1_tau.** \|F_1\| <= M and \|grad F_1(r)\| <= L/max(\|r\|, 1). (For \|r\| <= 1: grad F_1 = E[Q_1'(<r,sigma>) sigma v], \|Q_1'\| <= 1. For \|r\| >= 1: Q_1'(g) = (1 + \|g\|)^{-2}; with u = <r^, sigma> and (Col) (bounded weighted density D of u near 0), E[(1 + \|r\| \|u\|)^{-2} \|sigma v\|] <= C D int (1 + \|r\| \|u\|)^{-2} du = 2 C D/\|r\|.)
**Theorem 3 - PROVED (upper), CE1 class lower.** Under H1_tau, \|beta\| <= B_0 (or finite moments), P(T <= t) <= C t^a, eps <= tau <= 1 (i.e. gamma <= 1/2): |D| <= C_1 min(1, eps \|beta\|/max(T, tau)), and
E\|D\|^2 <= K eps^2 tau^{a-2} (a<2), K eps^2 (1 + log(1/tau)) (a=2), K eps^2 (a>2). For tau <= eps the sign bounds of Thm 1 hold (Q_tau - sign changes D by <= min(1, tau/\|g\|), T4a Cor B.3, absorbed).
So with tau = n^{-gamma}: **rms exponent e(a, gamma) = -1/2 + min(gamma, 1/2)(2 - min(a,2))/2** (matrix-vector); scalars (L^1): **-1/2 + min(gamma,1/2)(1 - min(a,1))** (log at a = 1 for all gamma). At gamma = 1/2: -a/4 and -a/2, equal to the sign values; at gamma -> 0: -1/2 (T4b Thm B).
*Proof.* Modulus: as Lemma 1.1 with max(T, tau) in place of T (if eps\|beta\| <= max(T,tau)/2 the segment keeps max(\|rho_t\|, tau) >= max(T,tau)/2: if T <= tau trivially; if T > tau because \|rho_t\| >= T - T/2). Then E min(1, eps^2 B_0^2 / max(T,tau)^2) = P(T <= tau) eps^2/tau^2 [<= C tau^a eps^2 tau^{-2}] + eps^2 E[T^{-2}; T > tau]; E[T^{-2}; T > tau] = tau^{-2}F(tau)... by parts <= C tau^{a-2} (1 + 2/(2-a)) (a<2), C(1 + 2 log(1/tau)) (a=2), C' (a>2). Scalars: P(T <= tau) eps/tau + eps E[1/T; T > tau] <= C eps tau^{a-1} (a<1), C eps (1 + log(1/tau)) (a=1), C eps (a>1). ∎
*Lower bound (CE1 structure, hand-checked).* rho0 = (A, 0), beta = (0, b): F_tau(A, B) odd in B, F_tau(A, 0) = E[Q_tau(A s_1) s_2] = 0, d_B F_tau(A, 0) = E[Q_tau'(A s_1)] E[s_2^2] = E[tau/(\|A\| \|s\| + tau)^2] > 0 (Q_tau' = tau/(\|g\|+tau)^2 > 0, no sign cancellation). For \|A\| <= tau: >= (1/tau) 2 int_0^inf phi(s)/(1+s)^2 ds =: c_0/tau, c_0 > 0. Second derivative \|d_B^2 F_tau\| <= C/tau^2 (scaling), so for eps b <= tau: \|D\| >= c_0 eps\|b\|/tau - C eps^2 b^2/tau^2 >= (c_0/2) eps \|b\|/tau once eps\|b\| <= c_0 tau/(2C), i.e. for gamma < 1/2. Hence E D^2 >= (c_0/2)^2 b^2 eps^2 tau^{-2} P(\|A\| <= tau) >= c eps^2 tau^{a-2} with a = 1 (A = chi0 psi'(h_1), P(\|A\| <= tau) ~ 2 p_0 tau/\|chi0\|). ∎ For \|A\| >> tau: d_B F_tau ~ 2 phi(0)/\|A\| (int Q_tau' = 2), the sign value sqrt(2/pi)/\|A\| of CX3: consistent. So the rate -1/2 + gamma/2 is exact at a = 1, gamma in (0, 1/2): e.g. gamma = 1/4: -3/8.
**Regime reading (spec §0).** Regime (b) eps ~ sigma (zero-limit gradient scale n^{-1/2} s) is gamma = 1/2 (crossover eps~ = n^{-1/2}); regime (a) eps << sigma is gamma > 1/2 (sign-like, exponent saturates at -a/4); sigma << eps << s is gamma in (0, 1/2), where the vector exponent interpolates; fixed eps~ is gamma = 0. **Premise a >= 2 gives -1/2 at every gamma in [0, infinity)**: for the release groups with eps_n/s_n -> 0 on a hidden matrix the vector reading -1/2 is licensed whenever every backward row has a >= 2 (>= 2 live loss coordinates with bounded joint density, or tanh-type, §1.5); with a = 1 (B_eff = 1 or a zero-limit loss coordinate, a row-level kink) the rms exponent is -1/2 + min(gamma,1/2)/2 in [-1/2, -1/4].

## 4. Nested discontinuities

### 4.1 Chain class and Theorem N

**(FI) chain structure.** Levels j = 1..k. Row = (x_i^{(1)}, ..., x_i^{(k)}) with x^{(j)} independent across j and iid across i (the *fresh innovation* of the j-th MatMul/discontinuity; T4b Lemma R: a pre-activation is B(omega'; theta) + s z, z fresh). Let G_j = sigma(x^{(<= j)} of all rows). Level-j output and argument:
Y_i^{(j)} = sign(kappa_i^{(j)}), kappa_i^{(j)} = x_i^{(j)} + lambda_j Y_i^{(j-1)} + mu^{(j-1)}, mu^{(j)} = P_n Y^{(j)}, Y^{(0)} = 0, mu^{(0)} = eps zeta (a CLT-scale scalar); lambda_j = 0 is pure *shift coupling* (a pair-averaged scalar read feeds the next kink), lambda_j != 0 adds *row coupling*. Limits Y0^{(j)} = sign(x^{(j)} + lambda_j Y0^{(j-1)} + mu0^{(j-1)}), mu0^{(j)} = P Y0^{(j)}. D_i^{(j)} = Y_i^{(j)} - Y0_i^{(j)}, q_j = P_n 1{D^{(j)} != 0}, P_n\|D^{(j)}\|^2 = 4 q_j.
**(A_a)** Levy concentration of the innovation: Q_j(r) := sup_c P(\|x^{(j)} - c\| <= r) <= C r^{a_j}, r <= 1 (any atomless unimodal symmetric x with P(\|x\| <= t) <= C t^{a_j}; supremum over c is attained at c = 0 by symmetric rearrangement).

**Theorem N (CONDITIONAL on (FI), (A_a); PROVED in the chain class).** Let r_0 = 1, and
 shift coupling: r_j = a_j min(1, r_{j-1});  row coupling: r_j = min(r_{j-1}, a_j min(1, r_{j-1})).
Then q_j = O_P(eps^{r_j}) for fixed j (so rms(D^{(j)}) = O_P(n^{-r_j/4}), and scalars mu^{(j)} - mu0^{(j)} = O_P(eps^{min(1,r_j)})). If a_j >= 1 for all j: r_j = a_j (shift) or min_{i <= j} a_i (row): **no loss with depth.**
*Proof.* Given G_{j-1}, kappa0_i^{(j)} = x_i^{(j)} + (G_{j-1}-measurable), because Y0^{(j-1)} and mu0^{(j-1)} are functions of x^{(<j)}; x_i^{(j)} are iid and independent of G_{j-1}. A flip D_i^{(j)} != 0 forces \|kappa0_i\| <= \|Delta_i\|, Delta_i = lambda_j D_i^{(j-1)} + (mu^{(j-1)} - mu0^{(j-1)}), G_{j-1}-measurable. So conditionally the flip indicators are independent Bernoulli with probability <= Q_j(\|Delta_i\|) <= 1 if i in F_{j-1} := {D^{(j-1)} != 0} (row coupling) and <= C \|Delta mu\|^{a_j} otherwise, with \|Delta mu\| <= 2 q_{j-1} + Z_{j-1}, Z := \|(P_n - P) Y0\|, E Z^2 <= 1/n. Hence E[q_j | G_{j-1}] <= lambda-term q_{j-1} + C(2 q_{j-1} + Z_{j-1})^{a_j}, and q_j concentrates around its conditional mean (Bernstein, as in Thm 2). Induction: q_{j-1} <= B eps^{r_{j-1}} w.h.p., Z = O_P(eps): \|Delta mu\| <= B' eps^{min(1, r_{j-1})}, so E[q_j|G] <= q_{j-1} 1{row} + C B'^{a_j} eps^{a_j min(1,r_{j-1})}. Base: q_1: Delta = eps zeta: E q_1 <= C(eps\|zeta\|)^{a_1}. ∎

### 4.2 Hand-checked chains

**CX4 (a < 1: decay with depth, explicit).** x^{(j)} iid with density (a/2)\|t\|^{a-1} on [-1,1], a in (0,1); lambda_j = 0; mu^{(0)} = eps zeta, zeta > 0. Given G_{j-1} with mu := mu^{(j-1)} in (0,1]: Y_i^{(j)} = sign(x + mu) = +1 unless x < -mu; P(x < -mu) = (1 - mu^a)/2, so P(Y = 1) = (1 + mu^a)/2, E Y = mu^a, rows iid +-1. So mu^{(j)} = mu^a + n^{-1/2} N_j, E N_j^2 <= 1. Claim for fixed j: mu^{(j)} = nu_j (1 + o_P(1)), nu_j := (eps zeta)^{a^j}. Induction: if mu^{(j-1)} = nu_{j-1}(1 + o_P(1)) then mu^a = nu_j (1 + o_P(1))^a and the noise eps O_P(1) is o(nu_j) because a^j < 1 and eps < eps^{a^j}. Flips: D_i^{(j)} != 0 iff x_i in (-mu^{(j-1)}, 0), conditional probability p = (mu^{(j-1)})^a / 2 = nu_j/2 (1 + o_P(1)), and n p >= n eps^{a^j}/3 -> infinity. So **P_n\|D^{(j)}\|^2 = 4 q_j = 2 nu_j (1 + o_P(1)) = 2 zeta^{a^j} n^{-a^j/2} (1 + o_P(1)): rms exponent -a^j/4 exactly** (a = 1/2: -1/8, -1/16, -1/32...). The scalar mu^{(j)} has exponent -a^j/2. This is Thm N's r_j = a^j and is worse than -1/4 from j = 1 (a < 1 is a zero of order > 1; CE1-power). It is the only mechanism found that makes the exponent decay with depth: it is the Holder composition s -> s^a, not nesting itself.
**CX5 (a = 1: no decay, exact).** Same with a = 1 (x uniform on [-1,1]): E Y = mu exactly, mu^{(j)} = mu^{(j-1)} + n^{-1/2} N_j, so mu^{(j)} = eps (zeta + N_1 + ... + N_j) = O_P(sqrt(j) eps), and q_j = P_n 1{x in (-mu,0)} = \|mu^{(j-1)}\|/2 (1 + o_P(1)) when mu^{(j-1)} is not O_P(1/n): P_n\|D^{(j)}\|^2 = 4 q_j = 2\|mu^{(j-1)}\|, so **rms(D^{(j)}) = sqrt(2\|zeta + N_1 + ... + N_{j-1}\|) n^{-1/4} (1 + o_P(1)) at every depth j: exponent -1/4 for all j.** (Row coupling lambda_j = 1: given Y0^{(j-1)} fixed, flipped rows i in F_{j-1} (q_{j-1}) change kappa by 2 and the next flip has probability bounded by Q(2)... = O(1), so q_j <= (1 + c) q_{j-1} + c' eps: C^j eps, constants grow geometrically, exponent fixed, by Thm N.)
Smooth-tail (d >= 2) levels add log factors per level (the scalar shift E min(1, eps W) ~ eps log(1/eps) at a = 1, so q_{j+1} ~ eps log, then eps log^2, ...: log^{j-1}(1/eps), as T4b §5.4 conjectured for products of simple zeros): exponent unchanged for fixed depth, not proved (Thm N is for the jump chain).

### 4.3 Which premise restores -1/2

(NP2) Every discontinuity read at a trained step carries a fresh innovation space of dimension >= 2 in the relevant sense (a_j >= 2: rho0^{(j)} in R^{B_eff}, B_eff >= 2 jointly nondegenerate live coordinates; or a super-polynomial row such as tanh) *and* every row-level (lambda != 0) predecessor also has a >= 2 (otherwise the row-coupled term q_{j-1} >= eps^{1} survives: **one codim-1 row kink upstream caps the vector exponent at -1/4**, because its sparse O(1) errors persist in every later row output). Under (NP2) in the smooth-tail class: E q_j <= C^j eps^2 polylog => rms n^{-1/2} polylog. For scalars the weaker premise a_j >= 1 for all j suffices (E\|D\| <= C^j eps polylog), i.e. T4b's "(X*): at most one codim-1 factor per path" is the scalar version; the vector version needs *no* codim-1 factor on the row-coupled path. SiLU/GELU backward rows at B_eff = 1 are codim-1 row kinks (T4a §5.1); at B_eff >= 2 the step-1 sign update has no codim-1 limit kink (F continuous off rho0 = 0, codim B_eff), so (NP2) is plausible for LM batches.
**Not proved for networks.** (FI) is the chain structure; for networks the argument of a pair-level kink at k >= 3 contains the whole level-1 field, which is why Conj G stays open (§7).

## 5. Engine map (what may be read at which exponent)

Engine reads exponents. For a sum read at step k >= 2 under sign / Lion / H_eps / Adam at eps_n/s_n -> 0 on a hidden matrix (outside D0 (ii); spec §0 D0, Task 7(d)):

| Sum | Reading | Condition | Source |
|---|---|---|---|
| scalar after one disc. level (k=2) | -1/2 (log allowed), `TRAINED_CLT` for sign/Lion/H_eps | a >= 1 at the row level (Thm C's (K-a')); a < 1: -a/2 | T4b Thm C; Thm 1 (L^1) |
| matrix-vector sum, step-1 update, all live chi0_u != 0 | -1/2 exactly, no log | Cor 1.3 (proportional perturbation); LM cross-entropy | Cor 1.3 |
| matrix-vector sum, zero-limit loss coordinate / row-level kink, B_eff >= 2 | -1/2 (sqrt(log) at B_eff = 2) | a = B_eff >= 2, H5 | Thm 1, CX2 |
| same, B_eff = 1 (a = 1) | **-1/4** | sign/Lion/H_eps; Adam at gamma: -1/2 + min(gamma,1/2)/2 | CX3, Thm 3 |
| same, tanh-type rows | -1/2 | a = inf | Prop 1.5 |
| zero of order m of the multiplier | -a/4, a = B_eff/m | | Prop 1.5 |
| Adam gamma in (0,1/2], a<2 | -1/2 + gamma(2-a)/2 | | Thm 3 |
| nested k >= 2, chain (FI) | -r_j/4; a >= 1 everywhere: -a/4 flat in depth; row-coupled kink: cap -1/4 | | Thm N |
| nested networks, pair level, k >= 3 | only "CLT size assumed" (upper bound stated) | | OPEN |

The engine quantity that decides a is B_eff: the number of live loss coordinates u (chi0_u != 0, T1 NA0 / `UNIT_LOSS_GRADIENT` data) with the batch Gram of the column pre-activations nonsingular (spec Task 7(b) already asks for "batch Gram nonsingular, every chi_u nonzero") and the order of the zero of each backward multiplier (`INIT_KINK_DENSITY`/zero-order data of 3b). New reading rule: matrix-vector rms exponent = -1/2 + min(gamma,1/2)(2 - min(a,2))/2, a = B_eff / (order of zero), a = inf if the multiplier has no zero.

## 6. Lean-formalisable statements (pure analysis; each ties to a reading rule above)

L1 (small-ball -> rate; the clean target). For a probability space, W : Omega -> [0, inf], a > 0, C >= 0 with mu{W > s} <= C s^{-a} (s >= 1), eps in (0,1]: integral of min(1, eps^2 W^2) <= eps^2 + C eps^a J_a(eps), J_a as in Thm 1 (Mathlib: `MeasureTheory.lintegral_eq_lintegral_meas_lt` layer cake + `integral_rpow` on (eps^2, 1)). Supports: every row of §5.
L2 (modulus). F : R^d \ {0} -> R^p differentiable, \|F\| <= M, \|grad F(rho)\| <= L/\|rho\|; then \|F(rho + u) - F(rho)\| <= max(2M, 2L) min(1, \|u\|/\|rho\|) (mean value on the segment). Supports Lemma 1.1, Cor 1.3.
L3 (Adam scaling). Q_tau(g) = Q_1(g/tau), hence F_tau(rho) = F_1(rho/tau) and \|grad F_tau(rho)\| <= L/max(\|rho\|, tau) from \|grad F_1(r)\| <= L/max(\|r\|, 1) and Q_1' = (1+\|g\|)^{-2}. Supports Thm 3.
L4 (exact jump rate). x symmetric with P(\|x\| <= t) = t^a on [0,1]; then P(sign(x+theta) != sign(x)) = theta^a/2 and E(D^2) = 2 theta^a (CX1). Tiny, executable.
L5 (concentration of the empirical square). P_n of iid [0,1]-valued Delta_i: P(\|P_n Delta - E Delta\| > t) <= Var/(n t^2) (Chebyshev); Var <= E Delta/n; yields P_n\|D\|^2 = E\|D\|^2 (1 + o_P(1)) when n E\|D\|^2 -> inf (Thm 2).
L6 (chain recursion, pure real sequences). If q_j <= (row ? q_{j-1} : 0) + C (2 q_{j-1} + eps)^{a_j}, q_1 <= C eps^{a_1}, then q_j <= B_j eps^{r_j} with r_j as in Thm N (induction; Jensen for a_j <= 1, (x+y)^a <= 2^{a-1}(x^a + y^a) otherwise). Supports Thm N.
L7 (log integral). int_c^inf e^{-r^2/2} dr/r = log(1/c) + O(1), E cos^4 = 3/8 (CX2).
L8 (engine-side). The reading rule e(a, gamma) = -1/2 + min(gamma,1/2)(2 - min(a,2))/2 as a rational function is monotone in a and gamma, equals -a/4 at gamma >= 1/2 and -1/2 at gamma = 0 or a >= 2 (certified rational arithmetic).
Not formalisable cheaply: Lemma R-based identification of the engine row with H1/H2 (needs T4a/T4b infrastructure); L1-L3, L5 are standalone.

## 7. Open problems (crisp)

1. **Pair-level nesting (T4a Conj G / T4b (X*)).** Prove (FL): for u_n = (P_n - P) g with sup-norm O_P(n^{-1/2}) the flip count n^{-1} sum_j f(omega, omega_j)(1{kappa0 + u_n > 0} - 1{kappa0 > 0}) equals its conditional mean up to o_P(n^{-1/2}), including anti-concentration of kappa0 + u_n^{(-j)} at scale 1/n. Thm N sidesteps this by fresh innovations per level; a network at k >= 3 does not have them.
2. **Smooth-tail nested vectors (d >= 2 at every level)**: prove E q_j <= C^j eps^{min(a,2)} polylog(1/eps) (heavy-tailed D_i ~ min(1, eps/T_i) feeding a row coupling). The log^{j-1} creep is conjectural.
3. **H5 for trained rows**: show at step 2 that the row law of (psi'(h_u(theta_1)))_u (h_u(theta_1) = h_u + y_{u,i}, y_i = F(rho_i), a piecewise-smooth map with a codim-B_eff singular point) has bounded joint density near its zero set, so a = B_eff holds at depth 2 (used in (NP2)).
4. **Fresh batches**: a = sum_k D_k additive across steps (Prop 2 remark) and its T3 lift.
5. **Atoms**: a = 0 case (relu rows: CE1-relu, O(1)); NA0(ii) already excludes it; a statement for atoms at level >= 2 (relu at theta_1 with an atom of the limit row) is not made here.
6. **MoE top-k / indexer selection**: fixed number of discontinuity sites, flip probability ~ eps with O(1) error (not O_P(eps) in L^2): excluded by R4 (C3); a rate theorem for atomless margins is open (O5).
7. **a for non-Gaussian columns** (SiLU hidden-to-hidden, B >= 2): (Col) fails by a log; confirm F_1 is log-Lipschitz so that only logs enter (stated in §1.5, not proved).

# B1 — obstruction O1 with optimizer kernels (Adam on top matrix, vector parameters, input layer, transformer)

Nothing was run. No paper was fetched, so no external result is cited except the refereed givens of FRAMEWORK/RESULT
(Thm A and its Lemma D = W1; T3 Lemma 1.4; Thm B framework). "Chain hypotheses" below means: Theorem B setting of RESULT §2
(carrier chain (C1)(C2), pivots / chi on the good set Omega, property Gamma). All new content is Lemma Q, Rule K0, Prop ROT,
Prop LD, Prop GS and the negative/open analysis.

## 1. Verdict table

Common set-up: kernel Q0(G) = sum_l a_l G_l / sqrt(sum_l b_l G_l^2), b_l > 0 (beta2 > 0), 0/0 := 0; slots l = 0..t.

| # | Claim | Verdict |
|---|---|---|
| Q | Sector lemma: Q0 is holomorphic and uniformly bounded on {z : |z_l - x_l| <= eps |x_l|}, any real x (incl. x = 0 slots) | **PROVED** |
| T1 | Lead's observation: top matrix W_L under Adam (eps = 0), v frozen, **B = 1**, any k, any history, decoupled wd: typed, no moving direction. 0/0 and NA checked. Adds Rule K0, removal functions = chi_l (already in R_M1) | **PROVED** (lead's claim CONFIRMED) |
| T1c | same with relative-eps Adam (eps~ S(c), Re eps~ > 0, S analytic) | **PROVED** |
| a1 | B >= 2, v frozen: PROVED if (PR) chi_u^{(l)} = kappa_l(c) chibar_u^{(l)} (c-free ratios), or (cone) all F_{lu} >= 0 and all chi_u^{(l)} of one sign (relu, sigmoid, softplus; one-sided labels) | **PROVED** (both hypotheses for this proof; (PR) is a sufficient c-free-ratio condition) |
| a2 | B >= 2 in general (cancelling signs, c-dependent ratios), phi non-homogeneous (tanh, SiLU) | **OPEN** (Round 2b: no rank-drop locus exists, the earlier kink computation is RETRACTED; the cell reduces to E[Theta(a.phi(X_0), b(c).phi(X_1))]) |
| hom | **Rule HOM** (Round 2b): phi positively homogeneous (relu, leaky relu, abs), L >= 2 (own fresh column coordinates), Adam eps = 0, v frozen, **any B, any k**, forward AND transposed outputs: carriers Xi = d(c) X absorb every c-dependent token weight | **PROVED** (modulo W1 Lemma D) |
| b1 | top Adam + v by SGD (or SGD + wd), B = 1, **k = 2** (history length 2) | **PROVED** (Prop ROT, contour rotation of the readout fibre) modulo W1 Lemma D |
| b2 | same at k >= 3 | **OPEN** (two relative scalings eta_v chi^{(0)}, eta_v chi^{(1)}(c) inside one v^{(2)}; rotation of the single coordinate v0 removes only one) |
| c | relative-eps Adam, B = 1 | **PROVED** (T1c); with v by SGD k = 2: PROVED by the same rotation |
| d1 | sign descent (beta1 = beta2 = 0), B = 1 | **PROVED**, trivial (sign of a scalar with chi_t != 0 constant near c0) |
| d2 | Lion / any sign(sum_l w_l G_l) with mixed-sign F_l (tanh, smooth phi) at k >= 2 | **OPEN**: cdf of a ratio map at a c-dependent point; PROVED in the cone case; relu networks: PA class T1c Thm 3.3 at k = 2, B = 1 under GNA (quoted, not re-proved) |
| e1 | Adam on readout v (and any vector parameter whose gradient slot is chi_l * c-free function of one carrier), hidden matrices SGD, B = 1, any k | **PROVED** (Lemma Q; a_L = phi(X^f) non-affine is irrelevant because X^f is the carrier) |
| e2 | Adam on v **and** on W_L, k = 2, B = 1 | **PROVED** (v^{(1)} = v0 - eta_v sign(chi_0 a_0): one shift, Prop ROT); k >= 3 **OPEN** (q_1(c) bounded c-dependent inside v^{(2)}) |
| f1 | Adam / sign / Lion / rel-eps on input layer U (and b), **any k**, B = 1, L >= 0 (L = 0: v frozen), phi in {tanh, sigmoid, softplus} (log-derivative of phi' bounded on a strip), independent (eta_U, eta_b) allowed | **PROVED** (Prop LD): closes M4b for B = 1 |
| f2 | f1 with SiLU / GELU | **OPEN** (phi' has real zeros: relative perturbation unbounded) |
| f3 | f1 with relu / B >= 2 | relu input layer: T1c Thm 3.3 (k = 2, B = 1, GNA) quoted, k >= 3 **OPEN** (shifted carrier X_U read inside phi' = step); B >= 2 smooth phi: a2 |
| f4 | weight decay on a phi-fed input layer (M1'a) | **OPEN** (still: one Gaussian carrier read at two c-dependent scales inside phi; no rotation available) |
| f5 | SGD with independent (eta_U, eta_b) (M1'b) | **OPEN** (shift unbounded; unchanged). Under Adam it is PROVED (f1): the shift is bounded |
| g1 | transformer, Adam on everything: block-1 W_Q/W_K/W_V kernels at the second update (embedding source shared by both slots) | Prop GS **PROVED**; the transformer cell **PLAUSIBLE** (PROVED under (H-stack), unverified for causal masks) |
| g2 | LM head under Adam at the second update; embedding kernel with repeated tokens | **OPEN** (V vs B*P and cancellation, = a2) |

**Scope (corrected after R1 referee, X4).** Proved at k = 2 for a **B = 1** MLP with tanh / sigmoid / softplus: Adam (any lr
ratios) on U, b WITHOUT weight decay on U, b; Adam (+ decoupled wd) on hidden matrices incl. W_L; v by SGD(+wd) or Adam
(composition checked in 3.8). Not covered: **AdamW's decay on U** (f4, OPEN), SiLU/GELU (f2, OPEN), k >= 3 (b2, e2).
**Caveat (R1 B1-6): "B = 1" means ONE summed term per slot.** Every transformer matrix slot is a token sum (B_eff = P), so
T1, e1, e2, f1 do not cover transformer matrices by themselves. Token sums are absorbed (i) by row carriers where each (l,u) row has its own fresh
coordinate (M3a; the transformer's non-top matrices, W3 4.4), (ii) by Gaussian columns (Prop GS, g1), (iii) for positively homogeneous phi by
Rule HOM (Round 2b, PROVED). The genuinely open cell is: shared-coordinate rows (MLP top with one v0; LM head) x non-homogeneous column activation x B >= 2 (a2).

## 2. Statements

Notation. Slot space R^{t+1}. Q0 as above; Q0(0) = 0. For complex z with Re sum_l b_l z_l^2 > 0: principal square root.

**Lemma Q (sector).** Let x in R^{t+1}, eps in (0, 1/8]. Let Z(x,eps) := {z in C^{t+1} : |z_l - x_l| <= eps |x_l| for all l}.
Define Q0(z) := sum a_l z_l / sqrt(sum b_l z_l^2) if x != 0 and Q0(z) := 0 if x = 0 (then Z = {0}).
Then (i) Re sum b_l z_l^2 >= (1/2) sum b_l x_l^2 > 0 on Z(x,eps); (ii) |Q0(z)| <= (9/8) sqrt(2) (sum a_l^2/b_l)^{1/2};
(iii) z -> Q0(z) is holomorphic in z; (iv) for real z = x it equals the real kernel.
Hypotheses: b_l > 0 for all l (necessary: with b_l = 0 for the slots that carry the support the denominator can vanish
on Z; sign descent is treated separately, d1); eps <= 1/8 (convenience).

**Rule K0 (typing, new).** Let a kernel argument be G_l(r,s) = v0 * chi_l(c) * F_l(r,s) with v0 a real row-variable
independent of c, F_l c-free Borel function of carriers (CF), chi_l(c) analytic, chi_l(c0) != 0. Then
Q0(G) = sign(v0) Q0((chi_l(c) F_l)_l), and (chi_l(c) F_l)_l lies in Z(x, eps) with x_l = chi_l(c0)F_l, for c in a polydisc
|chi_l(c)/chi_l(c0) - 1| <= eps. Hence Q0(G) is bounded, holomorphic in c for each (r,s), real on the real slice, c-free
sign factor: it is a legal bounded outer-closure kernel (T11 with q_1 = 0). Removal functions: chi_l (R-D), already in R_M1.

**Theorem T1.** Network of M3 with k >= 1, L >= 1, **B = 1**, the top matrix W_L (and any subset of the other hidden
matrices) trained by Q0 (Adam, any history, bias-corrected weights), relative-eps Q (T1c), decoupled wd, v **frozen**
(v^{(l)} = v0), U, b SGD as in M1 or frozen; phi, hypotheses (Gamma), (ND) as in RESULT §6. Then the conclusions of Theorem
B hold on Omega_M1 (same removal list). Hypotheses: B = 1, v frozen, b_l > 0: for this proof (a1, a2, b1 are the relaxations);
chi_l(c0) != 0 necessary (Prop 1.3 of T3).

**Prop a1.** T1 for B >= 2 under (PR) or (cone) below.
(PR) chi_u^{(l)}(c) = kappa_l(c) chibar_u^{(l)}, kappa_l analytic, chibar c-free (c-free ratios chi_u^{(l)}/chi_{u'}^{(l)}).
(cone) phi >= 0 and phi' >= 0 (so F_{lu} = phi'(h_L^{(l)}(u)) a_{L-1}^{(l)}(u) >= 0), and chi_u^{(l)}(c0), all (l,u), of one sign.

**Prop ROT (rotation of the readout fibre).** Setting of T1 with v trained by SGD ± wd (v^{(1)} = (1-lambda_v eta_v) v0 -
eta_v chi_0 a_L^{(0)}), B = 1, k = 2 (kernel history of length <= 2). Then the conclusions of Theorem B hold on Omega_M1.
Hypotheses: chain hypotheses; k = 2 and B = 1 for this proof; eta_v > 0, 1-lambda eta > 0.

**Prop LD (input layer under kernels).** M4 setting with U, b (separately or jointly, independent lrs eta_U, eta_b >= analytic
> 0) trained by Q0 / relative-eps / sign / Lion with a history of any length k, B = 1, L >= 0 (v frozen if L = 0), phi in
{tanh, sigmoid, softplus}. Then conclusions of Theorem B hold on Omega_M1 minus the pivots of the new inputs a_0^{(l)}(x).
Hypotheses: phi' > 0 on R, holomorphic on a strip |Im z| < y_0, and **(LD1)** |phi'(x+iy)/phi'(x) - 1| <= C|y| and **(LD2)**
|phi''(x)/phi'(x)| <= C for all real x, |y| <= y_0 (LD2 because A_l(c) - A_l(c0) has a real part too, the real shift of the
argument must also change phi' only by a relative O(shift)). Both hold for tanh, sigmoid, softplus; for this proof; they fail for
SiLU/GELU (real zeros of phi') and relu. No weight decay on U, b (f4).

**Prop GS (Gaussian-slot rule).** Let a kernel's slot be z_l = kappa_l . (A_l(c)^T s^{(l)}) where the rows kappa_l are
CF row carriers (c-free given the outer chain), A_l(c) analytic real matrices, and the columns s^{(l)} are linear images
s^{(l)} = D_l(c) N + m_l(c) of ONE Gaussian block N ~ N(0, I_T) (several slots read the same block), m_l holomorphic and
bounded. Put A(c) := [A_0 D_0 ... ] the stacked matrix (all slots, columns of the Gaussian map) with **(H-stack): the stack
of the slot maps, [A_0(c0)^T D_0(c0); ...; A_t(c0)^T D_t(c0)], has full row rank sum_l rho_l <= T**. Then for any bounded
Borel Theta, E_N[Theta(z)] and E_N[Theta(z) z'] (z' a c-linear read-out of the block) are holomorphic in c on a polydisc
independent of kappa, with a bound independent of kappa. In particular Theta = Q0 (Adam, any history) on block-1 W_Q / W_K / W_V.

Hypotheses of Prop GS: (H-stack) necessary for this method (if the stack is rank deficient the slot carriers have c-dependent
linear relations: the same obstruction as W3 O1, no counterexample); boundedness of Theta for this proof.
**Complex-mean domination (written out, R1 B1-5).** For Sigma = R + iI, R > 0, -tR <= I <= tR and mean m = m_r + i m_i, R1's re-derivation of
W5 (G1): |N(x; m, Sigma)| <= s^{d/2} N(x; m_r, sR) exp((1/2)(1+2t^2)|R^{-1/2} m_i|^2), s = 1+t^2 (from Re[(a - iw)^T(P - iQ)(a - iw)] >= (1/2) a^T P a - (1+2t^2)|w|^2).
Used with R = Sigma_W(c0)(1-eps)-type, |R^{-1/2} m_i|^2 <= C eps^2 uniformly in kappa (projection inequality above): the envelope integrates to
s^{d/2} e^{C eps^2} independent of kappa; dominated convergence + Morera give holomorphy. **Status of g1: (H-stack) is NOT verified for causal-mask
stacks** (needs the stacked analytic factors A_0, A_1 of the softmax Jacobians dS^{(0)}, dS^{(1)} to have independent ranges, rho_0 + rho_1 <= distinct tokens; the count is
necessary, sufficiency generic but unproved). So Prop GS is PROVED as a lemma, and g1 as a transformer cell is **PLAUSIBLE** (PROVED under (H-stack)).

## 3. Proofs

### 3.1 Lemma Q
Write z_l = x_l(1 + w_l), |w_l| <= eps, for x_l != 0 (z_l = 0 when x_l = 0).
Re z_l^2 = x_l^2 Re(1+w_l)^2 = x_l^2 (1 + 2 Re w_l + Re w_l^2) >= x_l^2 (1 - 2 eps - eps^2) >= x_l^2 (1 - 1/4 - 1/64) > x_l^2/2.
So Re sum b_l z_l^2 >= (1/2) sum b_l x_l^2 > 0 (i). The principal root of a number with positive real part is holomorphic and
|sqrt(S)| = |S|^{1/2} >= (Re S)^{1/2}. Numerator: |sum a_l z_l| <= (1+eps) sum |a_l||x_l| <= (1+eps)(sum a_l^2/b_l)^{1/2}
(sum b_l x_l^2)^{1/2} (Cauchy-Schwarz, b_l > 0). Hence |Q0| <= (1+eps) (sum a^2/b)^{1/2} (sum b x^2)^{1/2} / ((1/2) sum b x^2)^{1/2}
= (1+eps) sqrt(2) (...)^{1/2} <= (9/8) sqrt 2 (...)^{1/2}: (ii). (iii): composition of holomorphic maps; the set Z is
a product of discs, a polydisc, and the formula is the same holomorphic function throughout (slots with x_l = 0 contribute
z_l = 0 to both sums). (iv): at z = x real, sqrt(sum b x^2) > 0 is the usual root. If x = 0 all slots vanish: Q0 = 0 = the
real convention. Slot-by-slot zeros are fine because a zero slot has a = z_l = 0 contribution and is not a singularity of
Q0 (only the all-zero vector is). QED

### 3.2 Rule K0 and Theorem T1
*Row structure.* B = 1. With v frozen, G_l(r,s) = chi_l(c) v0(r) phi'(h_L^{(l)}(r)) a_{L-1}^{(l)}(s) = v0 chi_l(c) F_l(r,s),
F_l := phi'(X^f_{L,l}(r)) phi(X^f_{L-1,l}(s)), where X^f are the pre-activation carriers (absorbed by their fresh forward pivots,
M1 §5.2 (b), M3a (4)). v0 = X_v is the first carrier of the r-copy (real, c-scale analytic; it is a *carrier*, hence CF).
*Homogeneity.* Q0(v0 chi F) = sum a_l v0 chi_l F_l / sqrt(v0^2 sum b chi^2 F^2) = sign(v0) Q0((chi_l F_l)_l) (v0 != 0 a.s.,
real). Thus for real c near c0 the kernel is sign(X_v) Q0(chi(c) F), where F is c-free.
*0/0 and NA.* On the real slice with chi_l(c) != 0 for all l the zero set of G is {X_v = 0} union {F_l = 0 for all l with
chi_l != 0}: a c-free Borel set, so P_c(G = 0) = P_{c0}-null-equivalence (NA-independence, W1/W2) does not depend on c. The
complexified formula returns 0 on it (Lemma Q, x = 0), matching 0/0 := 0. {F = 0 for all l} has positive probability only for
phi' with fat zero sets (relu) or a_{L-1} atoms: there F_l(r,s) vanishes **exactly** at finite n as well (phi'(h_i) = 0 or
a_{L-1,j} = 0 entrywise), so the finite-n entry is also 0: an exact structural zero read identically (NA, FRAMEWORK §1). For
smooth phi the zero set is null. A slot l with chi_l == 0 on the component is dropped (G_l = 0 for all c, contributes 0 to both
sums, still covered by Lemma Q with x_l = 0).
*Holomorphy.* On the polydisc |chi_l(c)/chi_l(c0) - 1| <= 1/8 (chi_l analytic, chi_l(c0) != 0, c in Omega), the vector
(chi_l(c) F_l)_l lies in Z(x, 1/8), x_l = chi_l(c0) F_l; apply Lemma Q for each fixed (r,s) (F_l frozen: the carriers are held
fixed while c is complexified, the standard rule). The sign(X_v) factor is c-free. So H(c;r,s) := sign(X_v) Q0(chi(c)F(r,s)) *
a(s) (the integrand of the outer function, a(s) = Z^x(s) CF, linear growth) is Borel in (r,s), holomorphic in c, bounded by
C(1+|x_s|). Cor A' (q_1 = 0): the outer function F^L(c;r) is holomorphic on a polydisc independent of r, |F^L| <= C', and is
CF-times-bounded in the r-copy variables through (X_v, X^f_{L,l}(r)): it enters the means m_j of later carriers as a bounded
holomorphic term. The step-(k) pre-activation h_L^{(k)} = D N^f + m with m containing F^L and the Z-dot term gamma v0 phi'(...)
(linear in carriers): absorbed by the fresh forward pivot at step k (M3a (4)). The transposed outputs F^{T}(c;s) are treated
identically (integrate over r with weight v0 phi'(h)(r), linear growth, kernel bounded). Induction over steps k gives every
scalar analytic on Omega_M1; Theorem B parts (1)-(4) follow. *Relative eps*: Q_eps~(G) = sum a G / (sqrt(sum b G^2) +
eps~ S(c)) with S analytic positive scalar (sqrt of a moment, S(c0) > 0, removal function S^2). Put G = v0 chi F: = sign(v0)
sum a chi F / (sqrt(sum b chi^2 F^2) + eps~ S(c)/|v0|). For complex c with eps~S Re > 0 the denominator D has Re D >= Re
sqrt(sum b z^2) + Re(eps~ S)/|v0| > 0, and arg(sum b z^2) in (-pi/2, pi/2) with Re >= half of the real value, so Re sqrt >=
cos(pi/4)|sqrt|; hence |Q| <= C |numerator| / |sqrt(sum b z^2)| <= C' uniformly (Lemma Q (ii)); holomorphic. Here 1/|X_v| is a
c-free Borel factor (unbounded near v0 = 0) multiplying the analytic scalar eps~ S(c): it only appears with Re > 0.
Decoupled wd: analytic scalar factors (1 - eta lambda)^{.} on W: polynomial, no change. QED

Remark (what T1 does not use). It uses no property of phi beyond the M3a ones; the readout coordinate v0 never has a
carrier and the c-dependence sits in the chi_l, which Lemma Q treats as relative scalars of each slot. This answers the
referee's criterion differently: "every scaled row has its own fresh coordinate" is replaced by "every scaled row is a
common real factor times c-free carrier functions" (degree-0 homogeneity).

### 3.3 Prop a1
(PR): slot l is sum_u kappa_l chibar_u^{(l)} F_{lu} v0 = kappa_l(c) v0 (sum_u chibar_u F_{lu}) : the same as T1 with
F_l := sum_u chibar_u^{(l)} F_{lu} (c-free) and chi_l := kappa_l. (cone) Let L_l(c) := sum_u chi_{lu}(c) F_{lu} with F_{lu} >= 0.
x_l := sum_u chi_{lu}(c0)F_{lu} has all terms of one sign, so |x_l| = sum_u |chi_{lu}(c0)|F_{lu}. For |chi_{lu}(c)/chi_{lu}(c0) - 1|
<= eps: |L_l(c) - x_l| <= eps sum_u |chi_{lu}(c0)|F_{lu} = eps |x_l|. So (L_l)_l in Z(x,eps) and Lemma Q applies verbatim. QED
(Without one-sidedness |x_l| can be much smaller than sum |chi||F|: the exact failure of a2.)

### 3.4 Prop ROT (k = 2, B = 1, v trained by SGD)
Row variables: X_v = v0 ~ N(0, sigma_v(c)^2) (first carrier), a_0 := phi(X^f_{L,0}(r)) (independent of v0), step 0: chi_0 c-free
(mean-field mu-P readout, f^{(0)} = 0; ell'(0,y) c-free). v^{(1)} = s v0 - eta_v chi_0 a_0, s := 1 - lambda eta_v > 0.
Slots of the W_L kernel at the second update: G_0 = chi_0 F_0 v0, G_1 = chi_1(c) F_1 (s(c) v0 - gamma(c)), with
gamma(c) := eta_v(c) chi_0 a_0 (real; c enters only through eta_v). Write s_0 = s(c0), gamma_0 = gamma(c0), lambda(c) := eta_v(c)/eta_v(c0)
(so gamma(c) = lambda(c) gamma_0). Rotation: v0 := (lambda(c) s_0 / s(c)) u with u real. Then
  s(c) v0 - gamma(c) = lambda(c) (s_0 u - gamma_0),
so slot 1 = lambda(c) * chi_1(c) F_1 (s_0 u - gamma_0), the last factor real and c-free, and
slot 0 = chi_0 F_0 v0 = mu(c) chi_0 F_0 u with mu(c) := lambda(c) s_0 / s(c) analytic, mu(c0) = 1.
The slot vector is (mu(c) chi_0 F_0 u, lambda(c) chi_1(c) F_1 (s_0 u - gamma_0)): per-slot analytic scalars times real c-free
reals, i.e. in Z(x, eps) of Lemma Q (x = value at c0): Q0 bounded holomorphic. The same rotation applies to F^L outputs and to
all later uses of the pair (v0, gamma) in non-polynomial positions (there are none: later reads of v^{(1)} are polynomial).
*The integral.* Any scalar of the program is I(c) = int rho_v(c;v) J(c;v) dv, J(c;v) = int rho(x | v; c) H(c,v,x) dx, the chain
density written v first; the x-blocks after v have means m_j(c, v, x_{<j}) holomorphic in c, linear (uniform linear growth)
in (v, x_{<j}). For real c define v = rho(c) u (rho(c) > 0 real analytic, rho(c0) = 1, a real change of variable): I(c) =
int rho(c) rho_v(c; rho(c) u) J(c; rho(c) u) du. For complex c in a polydisc |rho - 1| <= eps the right side is
(a) holomorphic in c for each u: rho_v is Gaussian (entire), the x-density has complex mean m(c, rho u, .) with
|m(c,rho u,x) - m(c0,u,x)| <= C eps (1+|u|+|x|) ((C2) applied in the coordinates (u,x)); H depends on (c,u,x) through
polynomials, CF Borel functions of carriers, and Q0 evaluated on the rotated vector (Lemma Q: holomorphic, bounded) and the
the slot vector is (per-slot analytic scalar) x (real c-free), so Lemma Q applies per slot (no homogeneity step is used; only a
common factor could be dropped by homogeneity, and slot 0 carries mu(c) != lambda(c) chi_1(c)/chi_1(c0));
(b) dominated: this is exactly W1's Lemma D/Cor A with shift delta_j = m_j(c, rho u, .) - m_j(c0, u, .) of linear growth
and E exp(tau |delta|^2) < infty for eps small. So the Morera-Fubini argument of Thm A applies in the coordinates (u, x):
holomorphic on a polydisc, equal to I(c) on the real slice. The step-2 forward pivots and carriers: h_L^{(2)} = D N^f + m, m
containing the (u-rotated) kernel outputs F^L (bounded, holomorphic by Lemma Q) and the Z-dot terms (linear): absorbed as in T1.
The coordinate u is used only as a real integration variable; "sign(v0)" in Q0 is sign(u) (c-free). QED, modulo W1 Lemma D
(refereed) and the standing chain hypotheses. Not re-checked line by line: the interaction with Adam on lower matrices and U
(their slots read v through polynomial terms only).

*Why only k = 2.* At k = 3: v^{(2)} = s^2 v0 - s eta_v chi_0 a_0 - eta_v chi_1(c) a_1; the shifts are eta_v chi_0 a_0 (scale eta_v) and
eta_v chi_1(c) a_1 (scale eta_v chi_1(c), c-dependent independently), so after the best rotation the slot is
 s_0^2 u - gamma_0' - theta(c) gamma_1', theta(c) = chi_1(c)/chi_1(c0) != 1 complex, gamma' real c-free: a **second complex
scalar inside one slot**: Re sum b z_l^2 can be <= 0 on a set of positive probability (slot 2 dominates slots 0,1 by >= 1/eps and
passes through zero): the integrand's branch points (roots of the quadratic in u, imaginary part = weighted spread of the
points {0, gamma_0', gamma_0' + gamma_1'}) then cross the real axis. Not a counterexample.

### 3.5 e1 (Adam on v) and e2
*e1.* Gradient of v_i, B = 1: slot l = chi_l(c) a_{L,i}^{(l)} = chi_l(c) phi(X^f_{L,l}(r)) (a CF function of the carrier). Lemma Q,
any k. Output Delta v_i = - eta sum_l (history) Q0(chi a): a bounded holomorphic function of (c; r), a member of m (hidden
matrices under SGD read v only polynomially: f = E[v a_L], delta_L = v phi', shifts): M1 typing, uniform linear growth by
boundedness. Rows with several vector parameters: the same.  "Non-affine a_L" and "c-dependent chi ratios" (referee §3 M3a(c)) are
both absorbed: a_L is a c-free Borel function of the carrier and the ratios are relative per-slot scalars.
*e2.* As ROT; the first update of v is Q0(chi_0 a_0) = sign(chi_0 a_0) (c-free). The sign-descent value is the only v-shift in slot 1.

### 3.8 Composition check (U by Adam, W_L by Adam, v by SGD/Adam, B = 1, k = 2) — R1 B1-2
Instructions that read v^{(1)} = s v0 - eta_v b (b = chi_0 a_L^{(0)} for SGD, sign(chi_0 a_L^{(0)}) for Adam): (1) the W_L slot 1 (non-polynomially: rotation, 3.4);
(2) delta_L^{(1)} = v^{(1)} phi'(h_L^{(1)}), a Wᵀ_L input and the row of lower kernels: polynomial / linear in v^{(1)} (carrier mean m, holomorphic in the rotated v0);
(3) g_0^{(1)} = W_1^{(1)T} delta_1^{(1)} (L = 1) inside U's slot 1: W^{(1)} comes from the FIRST update (history length 1: sign, c-free) so the kernel output
is -eta E_r[sign(G_0(r,s)) delta^{(1)}(r)], affine in eta_v(c) with c-free coefficients, holomorphic, linear growth; U's slot-1 argument is
xi~_j chi_1 phi'(A_1(c)) g_0^{(1)} with g_0^{(1)} = carrier Y_1/chi_1 (fresh coordinate), LD1/LD2 as in 3.6: v enters only through the carrier mean. (4) f^{(1)} = E[v^{(1)} a_L^{(1)}]: moment.
Rotation acts on the integration variable v0 of each integral that contains (1); all such integrals contain the SAME pair (s v0, eta_v b) so one factor
rho(c) = lambda s_0/s serves; the U slot and LD shifts (|Im A_1| <= C eps independent of v0) are unaffected by the contour rotation since they involve v0 only inside the carrier means
(|delta m| <= C eps (1+|u|+|x|), Lemma D). No instruction reads v non-polynomially other than (1). Decoupled wd on U: A_1 gets s_U(c) V_0 (f4): excluded. Not machine-checked.

### 3.6 Prop LD
Slot of column j at step l (U, b trained, B = 1, L >= 1): z_l = xi~_j chi_l(c) phi'(A_l(xi)) g_0^{(l)}, g_0^{(l)} = W_1^{(l)T} delta_1^{(l)}
(for L = 0: v0 times the same, handled by K0). Let Y_l := chi_l g_0^{(l)} be the M1(e) carrier X_{l}: scale D = chi_l s_l pi^b != 0
on Omega, so Y_l is CF for every l. For l = 0: A_0 = x~ . X_U (c-free carrier function), slot c-free. For l >= 1:
A_l(x) = V_0(x) - sum_{l' < l} B_{l'}(c;x), V_0 = x~.X_U, B_{l'}(c;x) := sum_j (eta_j(c)) x~_j Q0(slots^{(<=l')}_j) with eta_j in
{eta_U, eta_b} analytic, **bounded** because |Q0| <= C_Q and finitely many columns (this is where independent (eta_U, eta_b) is free
under Adam). By induction (below), B_{l'}(c;x) is holomorphic in c on a polydisc, bounded by C_B, real on the real slice.
So Im A_l(x) = Im( - sum B_{l'}) satisfies |Im A_l| <= C_B eps' with eps' = poly-disc radius: **independent of x**. By (LD):
phi'(A_l(c;x)) = phi'(A_l(c0;x)) (1 + w), |w| <= C_{LD} C_B eps' uniformly in x. Hence slot l is z_l = x_l (1 + w_chi)(1 + w), a
relative perturbation of size <= C eps'' of the real slot x_l = xi~_j chi_l(c0) phi'(A_l(c0)) g_0^{(l)}: z in Z(x, C eps''), and
x_l != 0 a.s. (phi' > 0, g_0 has a fresh coordinate: pivot, xi~_j != 0 else the column is structurally 0). Lemma Q: Q0(z) bounded
holomorphic, so B_l(c;x) is bounded holomorphic: induction closes. The shifted arguments phi(A_l), phi'(A_l) enter later
moments and W_1-inputs as CH_b variables (M4a: tube-holomorphic, strip bounds on |Im A| <= C eps' < y_0), the new pivots of
a_0^{(l)} are removal functions (as M4a). The row carriers X_{lu} contain bounded holomorphic outer shifts in m (M3 (6)). NA: the kernel
zero set is {xi~_j = 0} (structural) union {g_0^{(l)} = 0} (null). Sign / Lion use the c-free sign of a slot value (d1); Lion with
several slots: see d2. QED
(LD) verification: tanh: phi' = sech^2, |cosh x / cosh(x+iy)|^2 = 1/(cos^2 y + tanh^2 x sin^2 y) in [1, 1/cos^2 y]
and the phase of cosh(x+iy)/cosh x = cos y + i tanh x sin y is O(y): ratio 1 + O(|y|). Sigmoid and softplus' = sigmoid:
sigma(x+iy)/sigma(x) = (1+e^{-x})/(1+e^{-x-iy}), uniformly 1 + O(|y|) for |y| <= pi/2. All by hand, not re-derived numerically.
Why SiLU/GELU fail: phi'(x_0) = 0 at real x_0: relative perturbation Im phi'(x+iy) / phi'(x) unbounded near x_0, so the slot can be
dominated by its own perturbation while another slot is also small (needs ||Im z|| <= eps ||Re z|| in vector norm).
Why M4b was reported OPEN: it needed phi'(A_1(c)) c-free; here it only needs relative closeness.

### 3.7 Prop GS (Gaussian-slot rule)
Slots z = K^T (stacked per-slot vectors) : z_l = kappa_l . (A_l^T s^{(l)}), s^{(l)} = D_l N + m_l(c). Then z = K^T Pi N + K^T mu(c) with
Pi := [A_0^T D_0 ; ... ; A_t^T D_t] (sum rho_l x T, rank = sum rho_l by (H-stack) at c0, hence on a nearby polydisc) and K = blockdiag(kappa_l) a
(t+1) x (sum rho_l) real matrix (the carrier rows). Given K, z is Gaussian on the c-free subspace W(K) = range(K^T Pi c0-part): W
moves with c only through Pi(c): but K^T Pi(c) ranges over all of range K^T(columns = c-free subspace) because Pi(c) is surjective
(full row rank) — so W(K) = range(K^T), **c-free**, dim rho(K) <= t+1. The law of z on W: covariance Sigma_W(c) = U^T K^T Pi Pi^T K U with
Pi Pi^T =: Gamma(c) analytic, Gamma(c0) > 0 (full row rank); mean b(c) = U^T K^T Pi m ... (analytic).
*Uniformity in K.* Gamma(c) = Gamma(c0)^{1/2}(I + E(c))Gamma(c0)^{1/2}, ||E|| <= eps on a small polydisc (c-analytic, independent of K).
Sigma_W(c) = R (I+E) R^T with R := U^T K^T Gamma(c0)^{1/2} for a basis U of range K^T: Loewner congruence of (I+E): so
-eps Sigma_W(c0) <= Im Sigma_W <= eps Sigma_W(c0) and Re Sigma_W >= (1-eps) Sigma_W(c0) uniformly in K (T3 Lemma 1.4, t = eps/(1-eps), requires only
this two-sided form: congruence preserves it). Mean: Im b = U^T K^T Pi Im(m); with t := Gamma^{-1/2} Pi Im m...: ||Sigma_0^{-1/2} Im b||^2 <= ||Gamma(c0)^{-1/2} ... Im m||^2 <= C eps^2
by the projection inequality  t^T R^T (R R^T)^{-1} R t <= |t|^2. Hence |N_W(z; b(c), Sigma_W(c))| <= C(rho) exp(C eps^2) N_W(z; Re b, (1+t^2) Re Sigma_W)
integrates to <= C' independent of K (Lemma 1.4 for the covariance; complex mean by completing the square, elementary: I did not write the
full computation, flagged). Hence for bounded Borel Theta: E[Theta(z)] = int_W Theta N_W dz is holomorphic in c (Morera, dominated by C'
||Theta||_inf), bounded uniformly in K. The read-out E[Theta(z) <omega, s>]: s = mean + Gamma-regression on Pi N: = (analytic matrix) *
E[Theta(z)(z - b)] Sigma^{-1}: bounded by sqrt(rho) ||Theta||_inf ||C^{1/2}|| uniformly in K (Sigma^{-1/2}(z-b) has E-norm <= sqrt(rho)).
QED (modulo the complex-mean domination; both are Gaussian facts).
*Application (block-1 attention at the second update, W3 §4.1/4.3 O1).* Columns of block 1 at L2: s^{(0)} = E/rms_0, s^{(1)} = (E - eta t q_E)/rms_1,
E ~ N(0, sigma_E^2 I_{T_dist}) the embedding block, q_E = Q0(first embedding-kernel slot) = sign(...) bounded c-free CF function of the dx carriers, so
D_0 = sigma_E/rms_0, D_1 = sigma_E/rms_1, m_1 = -eta t q_E/rms_1 (bounded holomorphic). The kernel slot of W_Q is G^{(l)} = kappa_l . A_l(c)^T s^{(l)}
(W3 Prop 4.1: dS^{(l)}(c) = A_l B_l^T of constant rank rho_l, rows kappa_l = B_l^T k CF). (H-stack): [A_0^T/rms_0 ; A_1^T/rms_1] (rho_0 + rho_1) x T_dist has full row rank
at c0: needs rho_0 + rho_1 <= T_dist (distinct tokens) and the rank of the 2 x causal-mask stack; (H-tok at L1 is the case t = 0). Then Prop GS gives
holomorphy and bound of the outer function F_Q(c; kappa_0, kappa_1) uniformly in the rows. W_K, W_V analogous (rows dk = dS^T q; dv). QED.
This **does not use** W3's requirement that the full vectors E/rms_0 and (E - eta t q)/rms_1 be separate CF carriers: only the rho_l-dimensional projections
are required, whose stack is independent when (H-stack) holds. The (H-stack) failure case (rho_0 + rho_1 > T_dist) is exactly W3's O1.

## 4. Where the moving directions survive (open cells) and what is proved about them

### 4.1 (a2) B >= 2, arbitrary signs
Slot l = sum_u chi_{lu}(c) F_{lu}(x) v0. Write t := L_1/L_0 type ratios: for two slots (k = 2) with slot 0 c-free, Q0 depends on
x only through the ratio t = (sum_u chi_u^{(1)}(c) F_{1u})/L_0 = sum_u chi_u^{(1)}(c) T_u, T_u := F_{1u}/L_0 (heavy tailed: L_0 can vanish with
positive density). q(t) := Q0(1,t) is holomorphic exactly off the cuts t in +-i[kappa, infinity), kappa = sqrt(b_0/b_1) (zeros of b_0 + b_1 t^2). Complexification
shifts t by i Sum Im chi_u T_u: the integrand is non-holomorphic on {x : |T| >~ kappa/eps}. Vector norm form: the criterion is ||Im l(c,x)||_b <= eps ||Re l||_b (Lemma Q
with z a *vector*), violated where |l(c0,x)| <~ eps sum_{l,u} |chi_{lu}| |F_{lu}|. That set has probability ~ eps^{codim} > 0 for every eps: not an
integrability issue (Thm A) but a non-holomorphy set that shrinks without disappearing. Consequently no Lemma-A style proof can work; what survives is
the T2-style one-fibre contour argument, with the fibre-collision loci {F_{0u}-sum = 0 = F_{1u}-sum} of W4 §4(1).
*RETRACTED (R2b): the earlier "kink at the rank-drop point of M(c)" computation.* It used the same F in both slots, M = [[1,1],[1,c]]. In a program the slot l
uses its own variables F_{lu} (F_{0u} != F_{1u}: the first update is O(1)), so L = blockdiag(chi^{(0)}, chi^{(1)}(c)) F is always rank t+1 off {chi_l = 0}: no
rank-drop locus exists, and the example is not realisable. The only c-dependence is the ratio tau = chi_12/chi_11 and scales (Round 2b).
*Reduction to the canonical model.* For bounded-ratio-free Theta homogeneous of degree 0 the singularity of Q0(M(c)F) is the codim-2 set {M(c)F = 0}; the density
of the pair (l_0, l_1) = M F near 0 is what matters, and E[Theta(M(c)F)] is the pushforward of Theta against the law of M(c)F in R^2 (analytic in M iff the law has analytic density in
M, for non-Gaussian F this is the density of a tame map: W4 G). For tame (engine) primitives no T4-type example exists (finitely many critical values); T4 shows the tameness
hypothesis is necessary for any general claim here. Not proved. Strongest true partial results: a1; the coherent-sign case; B = 1.

### 4.2 (b2), (e2) at k >= 3
Two independently moving shifts in one slot (see end of 3.4). What would be needed: a theorem for E[Q0(alpha u, beta(u - g_0), delta(u - g_0 - theta g_1))] holomorphic in
(alpha, beta, delta, theta) uniformly in the real data (alpha, beta, delta, g_0, g_1) — false as a pointwise statement (branch points reach the real axis at
a positive-probability set), and the 1-D T2 contour argument (moving endpoints) fails to be uniform in the data at the collision locus {g_1 -> 0 or alpha -> 0} (radius ~ spread/|g_1|).
A true general theorem would follow from the o-minimal route (W4 §4) or from a global coordinate change absorbing theta (not found).

### 4.3 (d2) Lion / sign of a combination, smooth phi
Lion: sign(sum_l w_l G_l) = sign(v0) sign(sum_l w_l chi_l(c) F_l), kink at F_0 w_0 chi_0 + w_1 chi_1 F_1 = 0. Psi(tau) = E[1(F_0 + tau F_1 > 0) W], tau = w_1chi_1/(w_0chi_0) = cdf-type
value of the ratio T = F_0/F_1 at -tau: analytic iff the density of T is analytic: the W4 canonical model (g = (F_0, F_1) with step beta). **Cone**: F_l >= 0 and w_l chi_l one sign => sign constant, PROVED trivially.
tanh gives F_l = sech^2(h) tanh(h') of mixed sign, so cone fails; relu networks are PA (F_l >= 0 coincides with cone when labels one-sided; otherwise quote T1c Thm 3.3 at k = 2, B = 1 under GNA).
Sign descent (beta1 = beta2 = 0) reads only the last slot: PROVED (d1).

### 4.4 (f4) weight decay on a phi-fed input layer
A_1(x) = s(c) V_0(x) - eta B_1, s = 1 - lambda eta_U: V_0 = x~.X_U carries a complex multiplicative perturbation (1+w) V_0: |Im phi'| <= |w| |V_0| |phi''|, unbounded in x; (LD)
fails multiplicatively (log phi')'(x) x unbounded for tanh. For d = 1, one batch point and no bias both A_0(x) = x X and A_1(x) = s x X - eta B_1 read one Gaussian coordinate at scales 1 and s(c):
E[phi(Y) phi(sY + b)]-type, not analytic at s -> 0 (T3 Prop 1.3 mechanism) and the rotation Y -> Y/s moves c into the c-free A_0. No result (CE-3a-like, as M1'a).

### 4.5 (g2) LM head, embedding kernel
LM head: slot z_v^{(l)} = sum_u e_{uv}^{(l)}(c) x^_u^{(l)} (T-term sums with different c-dependent weights): the T = BP tokens give a cancelling sum (a2) and the V rows
r_top^{(1)} = sum_v e_{uv}^{(1)} (w_v - eta t Q0_v(z_v(c))) need all V pairs jointly CF: V <= T fails for large V (W3 4.2b), V - 1 >= 2T for the other part. Reduces to analyticity
of E_x[Psi(M(c)x)] with Psi entrywise-Q0 bounded and M(c) a moving V x T map: no result. Embedding kernel with repeated tokens: slot = sum over positions of rows dx: Gaussian-linear in the backward fresh block,
so Prop GS applies on the **row side** if the stacked backward blocks satisfy (H-stack); not checked line by line.

## 5. Round 2b — token sums (B = 2 summed terms per slot, k = 2, Adam eps = 0, v frozen)

**R2b.1 Where token sums are already absorbed.** A slot is L_l = sum_u chi_{lu}(c) F_{lu}, F_{lu} = A_{lu}(r) S_{lu}(s) (row factor A = phi'(h_L(r)), column factor
S = a_{L-1}(s) = phi(X_{lu}(s))). (i) If each (l,u) row has its own fresh coordinate (every non-top matrix, W3 4.4; top rows with H-V_k), the scaled rows
chi_{lu} r_{lu} are carriers (M3a): c sits in D_{lu}(c), the slot is CF. No obstruction at any B. (ii) Gaussian columns: Prop GS. (iii) What remains is the shared-row cell:
MLP top with one v0 (rows chi_{lu} v0 A_{lu}), LM head. The block structure of F matters: slot 0 and slot 1 use disjoint variables (F_{0u} != F_{1u}), so
M(c) = blockdiag(chi^{(0)}, chi^{(1)}(c)) has no rank-drop locus (R2b retraction in 4.1); c enters only through the scale kappa and the ratio tau = chi_12/chi_11 of slot 1,
i.e. through b(c) = (chi_{11} A_{11}, chi_{12} A_{12}) in Y = b . phi(X_1), with slot 0 c-free.

**R2b.2 Rule HOM (PROVED).** Hypotheses: phi(lambda x) = lambda phi(x) for lambda > 0 (relu, leaky relu, abs; then phi' is invariant under positive scaling and takes finitely many values
A in {alpha, 1}; relu: {0,1}); Adam eps = 0 (not relative eps); v frozen; any B, any k; kernel on W_L (or any matrix) whose slot columns X_{lu} := h_{L-1}^{(l)}(xi_u), all (l,u), are
independent fresh forward coordinates with nonzero pivots (L >= 2; for L = 1 they share X_U and the rule fails: OPEN). chi_{lu}(c0) != 0, sign constant near c0.
*Proof.* Let sigma_{lu} = sign chi_{lu}(c0), d_{lu}(c) := |chi_{lu}(c)| (analytic, > 0). Then chi_{lu}(c) phi(X) = sigma_{lu} phi(d_{lu}(c) X) (positive homogeneity).
**Choose the carrier of each column coordinate as Xi_{lu} := d_{lu}(c) X_{lu}** (D_j -> d_{lu} D_j: still analytic, invertible; chain means m_j for later coordinates
become linear in Xi with analytic coefficients 1/d, so (C1)(C2) hold). Every read of X_{lu} in a non-polynomial position is now c-free: (a) kernel slot: G_l = v0 sum_u sigma_{lu} A_{lu}(r) phi(Xi_{lu}) is a
c-free Borel function of (Xi, pattern of A(r), v0) and Q0(G) = sign(v0) Q0(g): bounded, c-free, no Lemma Q needed; (b) phi'(X_{lu}) = phi'(Xi_{lu}) (scale invariant); (c) a_{L-1}^{(l)}(xi_u) = phi(Xi_{lu})/d_{lu}(c):
c-free times analytic scalar (CH_lin, linear growth). In the forward kernel integral F^L(c; r) = E_s[.] the outer variable r enters only through the finite pattern A(r) in {alpha,1}^{(t+1)B}
(and v0): the inner chain rescales by d_{lu}(c) A_{lu} per pattern (patterns are finitely many, bound uniform). In the transposed output F^T(c; s) = E_r[.] the outer s-carriers are the same Xi:
F^T = G~(Xi) with G~ c-free. So all kernel outputs are bounded CH functions of CF carriers, enter means m_j holomorphically with linear growth, and the induction of 3.2 closes. NA: {G = 0} = {v0 = 0} U
{sum_u sigma phi(Xi) = 0 for every slot}; either atoms from exact structural zeros (relu: all phi(Xi_{lu}) = 0, then a_{L-1} = 0 exactly also at finite n), or {phi(Xi_1) = phi(Xi_2) > 0} null because
the covariance of Xi is nonsingular (pivots). QED (modulo W1 Lemma D and the chain hypotheses.) This is exactly the O2 workers' move (c into the covariance of a hidden Gaussian), available because
c-dependence enters as a positive scaling of the column inputs.
*Necessity.* L >= 2 (own coordinates) is needed by this proof: for L = 1 with B >= 2, d = 1, X_{lu} = xi_u X_U + shifts share one coordinate read at several scales (CE-3a-like). Positive homogeneity is
needed: the identity chi phi(X) = sigma phi(|chi| X) is the whole proof.

**R2b.3 Smooth phi (tanh), B = 2, k = 2: OPEN. What is true.** Given the row r, Psi_r(b) = E_X[Theta(a . phi(X_0), b . phi(X_1))], X = (X_0, X_1) the 4 column carriers (Gaussian, analytic covariance C(c),
nonsingular), a c-free (a_u = chi_{0u} A_{0u}), b = b(c) the moving direction of slot 1; then an outer integral over r (A_{lu}(r) = tanh'(.) continuous: b ranges over all directions, so no finite-pattern reduction).
(1) *Sector method (A)* fails on {||(L_0, Y)|| <~ eps (|b_1| + |b_2|)}: probability ~ eps^2 for every eps (needs the whole 2-vector, not a slot).
(2) *Translation method (B)*: Y_tau = P + tau R with P = b_1 phi(X_{11}) + ..., translate onto the density of P: needs the conditional density of P analytic with a strip. For P = A phi(X) with tanh:
the density of tanh X is e^{-atanh(u)^2/2}/(1-u^2) on (-1,1), C^infty and flat (non-analytic) at +-1, derivative growth sup |p^{(k)}| ~ e^{k^2/(4c)} (super-factorial), so (B) fails near the edges.
(3) The two failures overlap only on {W = 0 : the plane a.phi(X_0) = 0 = b.phi(X_1)} intersected with the edges of the cube of phi-values. Away from this intersection use (A) (Theta analytic with strip kappa|W|) or (B)
(density analytic in the interior). Heuristic check at an edge crossing: after the change of variable (u_{11}, u_{12}) -> (u_{11}, m = b.u_1) the parameter b moves only u_{12} (a coordinate with analytic density near the crossing),
and at a corner it enters as a translation of m with an analytic Phi(m) = int Theta(l, m) g(l) dl: both analytic with uniform strips. This suggests analyticity, but it is not a proof: the interface between the (A)- and (B)-regions
needs an analytic partition of unity (none exists) or a contour deformation of the pair (l, m) in C^2 avoiding the moving complex curve {b0 l^2 + b1 m^2 = 0}, whose intersection with R^2 is a point, so it cannot be deformed
off (intersection number +-1); only the translation principle (analytic density near the point) can handle it.
(4) *Strongest true statements.* (i) B = 1, all k: T1. (ii) Cone (a1). (iii) Homogeneous phi: HOM. (iv) any phi, rows with own coordinates, or Gaussian columns: M3a / GS.
(v) For tanh the inner integral Psi_r is C^infty in c at fixed r (derivatives fall on the C^infty density; Theta bounded): not proved uniformly in r (A_{lu}(r) -> 0 gives A^{-k} blow-up), and no analyticity claim.
SiLU / GELU: same, and phi' changes sign (cancellation inside the row factor A_{lu}) and phi is not homogeneous: OPEN, no new tool.

**R2b.4 Consequence for the release models.** The transformer slot = token sum is NOT by itself an O1 obstruction: (i) and (ii) absorb it wherever rows are fresh or columns Gaussian. The engine's SwiGLU / SiLU
MLPs make phi non-homogeneous (HOM unavailable), so what remains open is exactly: shared-coordinate rows (top block with the LM head: H-V_k vs trained head, W3 4.2b) and B_eff >= 2 with SiLU columns.

## 6. What I could not do; most valuable next step

Not done: (1) smooth phi, B >= 2, shared rows (R2b.3): neither a proof nor a counterexample. (2) k >= 3 for v by SGD, and Adam-on-v + Adam-on-W_L (b2, e2). (3) Lion with mixed signs, smooth phi (d2).
(4) SiLU/GELU input layer (f2). (5) Prop GS's (H-stack) for causal masks; relative-eps in HOM; L = 1 in HOM. (6) The composition check 3.8 is by instruction listing, not machine-checked.
Most valuable next step: a contour-deformation theorem for E[Theta(a.phi(X_0), b(c).phi(X_1))] using the translation principle at the origin of the (l, m)-plane and Theta's analyticity elsewhere, with an interface
estimate near the edges of the phi-cube (the flat tanh edges); the B = 2, k = 2 two-slot case is the smallest instance. In parallel: add Rule K0/Q, ROT, LD, GS, HOM to the E1 typing calculus (R1 X5).

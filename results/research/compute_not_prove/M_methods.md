# M: rigorous enclosure methods for E[f(Z)] at early TP steps

Status of claims. PROVED = derived here from standard identities (sketch given, not machine-checked). CONJECTURE = my
estimate, not proved. REPO = what `tensor_engine/softmax_moments.py` itself states (its attribution to Trefethen-Weideman
SIAM Rev. 56 (2014) Thm 5.1 is the repo's, not re-checked by me). No external paper is quoted; no paper rule is
stated from memory. Named tools (Arb, Plackett, Mehler, Smolyak) are named only: their content here is my derivation.

## 0. Setting and notation

Z ~ N(0, C), C d x d. The integrand depends on Z through r distinct linear projections X_i = a_i . Z (r <= d, the number
that matters), so write Z = L xi, xi ~ N(0, I_r), L = (r x r) factor of the projected covariance, and
sigma_f = max_i |row_i(L)| the std of the widest argument. Everything below is in r, sigma_f, target accuracy eps.
Three identities carry most of the weight (all PROVED, standard Gaussian integration by parts):

* Stein: E[g(Z) Z_i] = sum_j C_ij E[d_j g(Z)].
* Price (interpolation): for C_t = (1-t) C_0 + t C_1, d/dt E f(Z_t) = 1/2 sum_ij (C_1 - C_0)_ij E[d_i d_j f(Z_t)].
  Consequence A (path method): E f at C from E of lower-order derivatives of f along a straight, hence PSD, segment.
  Consequence B (perturbation): |E f(N(0,C_1)) - E f(N(0,C_0))| <= 1/2 sum_ij |(C_1-C_0)_ij| sup|E d_i d_j f| along the path.
* Whitening: E f(Z) = E f(L xi) is exact for any factor L with L L^T = C, rank-deficient C included (r = rank).

## 1. Methods per primitive class

### (i) Closed forms (certified, O(1) per entry)

* E[relu X relu Y] (unit variances, correlation rho): Price gives d/drho = E[1_{X>0} 1_{Y>0}] = 1/4 + arcsin(rho)/(2 pi),
  and the value at rho = 0 is (E relu)^2 = 1/(2 pi), so
  E[relu X relu Y] = (sqrt(1-rho^2) + rho (pi - arccos rho)) / (2 pi). PROVED. E[sign X sign Y] = (2/pi) arcsin rho
  likewise (derivative = 4 E[delta delta]). PROVED.
* Orthant probability P(X_1..X_r > 0): r=1: 1/2. r=2: 1/4 + arcsin(rho_12)/(2 pi). r=3: 1/8 + (arcsin rho_12 + arcsin rho_13 +
  arcsin rho_23)/(4 pi) (Price on r=3 reduces to the r=2 formula, integrates exactly). PROVED. r=4 and above: no
  elementary closed form; see (iii).
* Enclosure: arcsin, sqrt, arccos are monotone or monotone-pieced, so an interval C gives an interval value by
  endpoint evaluation (outward-rounded). No quadrature error, no dimension growth. Works also at |rho| = 1.
* Deep relu / sign / step TP recursions are pairwise: each entry of the next kernel depends on a 2 x 2 block (variances and
  one covariance) of the previous one, so a depth-L kernel costs d^2 L closed-form evaluations.
* Step-1 Z-dot coefficients E[relu'(Z)] = P(Z > 0) = 1/2 exactly (needs Var Z > 0 certified; see Q3).

### (ii) Trapezoid on R (analytic integrands: GELU, SiLU, tanh, sigmoid, softplus, softmax, CE, products of them)

Tensor-product trapezoid in xi in R^r, truncated to |xi_i| <= T, step h. REPO error form per coordinate for an integrand
analytic in |Im| < a: 2M / (e^{2 pi a / h} - 1), M the L1 norm of the integrand (including the Gaussian weight, which
costs a factor e^{a^2/2}) on the strip lines. In r dims the same bound holds per coordinate and sums (error <= r times it),
provided the multivariate integrand is analytic on the polystrip |Im xi_i| < a_i, which for f(L xi) means the pole distance
of the activation divided by the |L| row norm: PROVED as an application of the 1-D bound by Fubini coordinate by coordinate
(holds when the 1-D strip bounds are uniform in the other, real, coordinates).

Strip widths (poles of the activation; no inference about the complexified weight beyond this):
tanh poles at i pi/2, so a = pi/(2 sigma_f) in xi units; sigmoid, SiLU poles at i pi, a = pi/sigma_f; GELU, erf, Gaussian
CDF are entire (any a, M grows like e^{a^2 sigma_f^2/2}); softmax and CE: log-sum-exp has complex zeros of the
partition function at distance depending on the other scores (REPO: strip pi/3 outer, 1 inner in score units, i.i.d. keys).
Nodes per dimension: n = 2T/h with h = 2 pi a / ln(2M/eps), so
n ~ T ln(2M/eps) sigma_f / (pi a_act), a_act the activation's pole distance. For tanh (a_act = pi/2):
n ~ 2 T ln(2M/eps) sigma_f / pi^2.

| eps | T (Gaussian tail 1e-eps) | ln(2M/eps) | n per dim, tanh |
|---|---|---|---|
| 1e-6 | 5 | ~15 | ~15 sigma_f |
| 1e-12 | 7 | ~28 | ~40 sigma_f |

Total nodes n^r: sigma_f = 1: eps 1e-6: r=3 3e3, r=4 5e4, r=5 8e5, r=6 1e7. eps 1e-12: r=3 6e4, r=4 3e6, r=5 1e8.
sigma_f = 5 multiplies n by 5 per dim (r=4, eps 1e-6: 3e7). Large pre-activation scale is the second curse, after r:
cost goes as sigma_f^r. Even or odd integrands halve each dimension; block-diagonal C factorises (cost sum, not product).
Gauss-Hermite with n nodes on an integrand analytic in a strip converges geometrically in sqrt(n) (CONJECTURE: standard
but I give no constant); its rigorous bound needs derivative or Cauchy-disc bounds, so the trapezoid form above, which the
engine already has, is the better template.

### (iii) Piecewise-polynomial integrands over cones (relu networks, products of relu / step / sign)

Exact cone integrals exist for r <= 3 (item i) because a Gaussian cone in r = 2, 3 is an angle or a spherical triangle. For
r >= 4 use Consequence A. Orthant, along C(t) = (1-t) diag + t C:
  P_r(C) = prod_i 1/2 + int_0^1 sum_{i<j} C_ij p_ij(t) P_{r-2}(C_{cond, ij}(t)) dt,
p_ij the density of (X_i, X_j) at (0,0), P_{r-2} the orthant probability of the rest conditioned on X_i = X_j = 0
(this is Price's formula applied to an indicator; PROVED). With the substitution rho = sin(theta) the 1-D integrand is analytic
in t while C(t) stays positive definite (it does if C_0 and C do: PD cone convex), but the strip shrinks like the distance to
det C(t) = 0. Cost recurrence c_r ~ n (r^2/2) c_{r-2}, c_2 = c_3 = 1: r=4 ~ 8 n, r=6 ~ 8n * 18 n ~ 1e5 (n ~ 40), r=8 ~ 3e8
(CONJECTURE: counts only; each node needs a certified analytic strip bound for the conditional probabilities).
Products of relu (not just indicators): same path, with the derivative terms being mixed relu / step / delta objects: state
space ~ 3^r types. CONJECTURE: feasible r <= 6 for orthants, r <= 4 or 5 for relu products.

### (iv) Hermite / Mehler expansion

Bivariate: E[f(X) g(Y)] = sum_n c_n(f) c_n(g) rho^n / n!, c_n(f) = E[f He_n] (Mehler). Tail after N terms
<= sum_{n>N} |c_n(f) c_n(g)| |rho|^n / n!, rigorous with computed or bounded coefficients; geometric in |rho| <= rho_max < 1.
Coefficient decay (derived): E[g He_n] = E[g^(n)] (Stein n times), relu'' = delta, so for n >= 2
c_n(relu) = He_{n-2}(0) phi(0), zero for odd n, |c_{2k+2}| = (2k-1)!!/sqrt(2 pi). Hence c_n^2/n! ~ n^{-5/2}, i.e.
|c_n|/sqrt(n!) ~ n^{-5/4} (matches the guess in the brief). PROVED. For sign: c_n = 2 He_{n-1}(0) phi(0), c_n^2/n! ~ n^{-3/2}
(arcsin series). Consequence: at |rho| = 1 the truncation tail is N^{-3/2} (relu) or N^{-1/2} (sign): 1e-6 needs
N ~ 1e4 or 1e12, so Mehler is useless exactly where C is near degenerate, and unnecessary where closed forms exist.
Analytic-strip activations have coefficients decaying like exp(-c sqrt(n)) (CONJECTURE), where 2-D trapezoid already costs ~n^2 ~ 1e3.
Multivariate Hermite: (N+r choose r) terms; no better than (ii). Mehler is a cross-check method, not a primary.

### (v) Taylor models / interval branch-and-bound

Smooth f, order-p Taylor model on cells of side h: cells (1/h)^r, local error h^{p+1}; the exponent r does not go away,
only the constant (Taylor coefficient count (r+p choose p)). Lipschitz-only f: error L h per cell, cost eps^{-r}: eps = 1e-6,
r = 3 is 1e18: infeasible. Discontinuous f: boundary cells carry the error, cost ~ eps^{-(r-1)} (PROVED by counting
boundary cells of a codimension-1 set, with a Lipschitz boundary): r=3, 1e-6: 1e12. Use only as a coarse prefilter
(decide "nonzero" when |value| is large), never for tight enclosures beyond r = 2.

### (vi) Dimension reduction (the strongest lever)

1. Count distinct projections, not coordinates: r = number of distinct linear forms the integrand reads (rank of the
   read matrix, `core.py` read analysis is the existing decision procedure). Exact; no tolerance.
2. Sum of local terms: E sum_a f_a(Z_{S_a}) = sum_a E f_a(marginal on S_a): cost sum_a n^{|S_a|}, not n^d. Marginal of
   a Gaussian is a sub-block of C (exact).
3. Block-diagonal / conditionally independent C: product of independent integrals (factorises exactly).
4. Rank r < d: use the factor L (d x r). Certify nothing about rank on interval C: compute at a PSD midpoint and use
   Consequence B for the interval half-width (rigorous, needs sup|E d_i d_j f| per primitive).
5. Gaussian inner conditional: given outer variables, an inner sum of M bilinear terms with Gaussian x is linear in x
   (dimension drops from M k to k). Fails once x is non-Gaussian (step >= 2, after a nonlinearity).
6. Laplace / Gamma tricks (as in softmax_moments): exponential-family structure turns an r-dim coupled integral into a 1-D
   outer over independent 1-D inner. Needs i.i.d. or exchangeable structure; not general.

Overall feasibility for certified high-accuracy: r <= 4 (r = 5 at sigma_f ~ 1, eps 1e-6), after reduction. Beyond that only
structured (items 2, 3, 6) or closed-form (item i) cases.

## 2. Nested outer integrals (Adam-type maps)

(dW y)_i = E_j[psi(G_{1,ij},...,G_{k,ij}) y_j], with G_{t,ij} = sum_{m<=M} delta^t_{m,i} x^t_{m,j} (M = B P examples).
Outer variable delta_i has dimension D_out = M k (left program variables); inner (x_j, y_j) has D_in = M k + 1 base
Gaussians when everything forward is a function of M k fresh Gaussians (CONJECTURE: counts from the TP structure as read
from the engine's header, one Gaussian per (matrix application, example)). Naive nested quadrature: n^{D_in + D_out}.
M = 1: step 1: D = 1 + 1 (2-D), step 2: 2 + 2 (4-D, 1e6 nodes at n = 30), step 3: 3 + 3 (6-D, 7e8: infeasible by plain tensor
quadrature). M >= 2: infeasible beyond step 1. Reductions that help: (a) the inner depends on x only through the k scalars G_t,
so the inner integral has dimension k when x is Gaussian given delta (linear in x): n^{2k} regardless of M, exact; step 2:
n^4, step 3: n^6 (still the wall). (b) psi's symmetry: psi(-g) = -psi(g) for Adam without bias in sign-symmetric inputs; halves each dim.
(c) Only the outer *sum over m* is dimensional; with M > 1 the structure is a sum of products, so a rank-structure on the
Gram of delta / x can lower D (CONJECTURE: depends on the engine's own `leading_common` structure).

Smoothness of psi. psi(g) = m(g) / (sqrt(v(g)) + eps), m linear, v a positive definite quadratic form in g for all-positive
beta clocks. v is smooth away from g = 0 in G-space; sqrt(v) = norm, so psi is C^1 at 0 (k = 1: g/(|g|+eps) =
g/eps - g|g|/eps^2 + ..., Lipschitz with constant 1/eps, C^1, but the second derivative jumps) and analytic elsewhere, with a
complex strip of width ~eps / |s(u)| along each ray, s the norm of the unit direction. The strip is the problem: no
global analytic strip for trapezoid in x-space; the singular set {G(x) = 0} is codimension k and is crossed by the integration domain.
Certified routes:
* Split at the known breakpoints (k = 1: g = 0) and use a method with endpoint singularities (Gauss-Legendre on each half,
  Euler-Maclaurin with known derivatives, or tanh-sinh with a bound). Piecewise analytic for k = 1 only.
* Polar decomposition G = r u: psi analytic in r in a disc around r = 0 of radius eps / s_max, so a radial rule is certified
  per direction; angular integral over S^{k-1} of analytic data. Needs the law of G (available only when x is Gaussian
  given delta: step 1, or at fixed outer node).
* Lipschitz error propagation: if the inner enclosure at outer node delta is Phi_inner +- e_in(delta), the outer sum adds
  e_in only (outer is an average, |sum w_i e_i| <= max e_i); psi only needs to be evaluated with
  the inner Lipschitz constant 1/eps (matters only if the inner quadrature nodes carry position error, e.g. float roundoff:
  roundoff e_x in G changes psi by at most e_x / eps). So eps enters the roundoff budget, not the truncation.
* The outer integrand Phi(delta) = E_x psi(delta . x) is odd and C^1 at delta = 0 (a_2 delta|delta| term, PROVED from the
  expansion above): split the outer rule at 0 too.
  Eps -> 0 (sign, Lion): psi becomes discontinuous, the smoothing of the inner Gaussian expectation keeps Phi
  continuous but the Lipschitz constant 1/eps diverges: switch to the orthant route (Q3), do not take eps small numerically.

## 3. Discontinuous integrands

For f built from sign / step / argmax / top-k routing, E f(N(0,C)) is continuous in C on the cone where every projection
has Var > 0 and every pair that is compared has Var(X_i - X_j) > 0. PROVED for sign/orthant events (Gaussian vectors with
nondegenerate marginals put zero mass on the hyperplane boundaries; continuity of the probability of a
convex cone as C varies follows from continuity of the Gaussian measure of the cone's boundary-free interior). Modulus:
E sign X sign Y = (2/pi) arcsin(rho) has slope 2 / (pi sqrt(1 - rho^2)), integrable singularity: Holder-1/2 at |rho| = 1.
So an interval on rho near 1 gives a correct but wide enclosure (width ~ sqrt(1 - rho)), unavoidable (the function is not Lipschitz there).

What breaks:
* Var X = 0 (an input or output exactly zero, a constant projection): sign(X) = sign(0) convention, E[sign X sign X] = 1 for
  Var > 0 but 0 at Var = 0: a genuine discontinuity in C, so the enclosure needs Var certified > 0 on the whole interval, else
  the verdict is UNDECIDED (convention-dependent).
* Rank deficiency from repeated tokens: X_i = X_j a.s. The orthant formulas stay correct (continuous extension), but
  a comparison X_i > X_j (argmax, top-k, routing) is a tie with probability 1: the answer depends on the stated tie-break rule. Must be a
  stated assumption, not decided.
* Atoms (relu(X) = 0 w.p. 1/2 feeding a sign, step, or a comparison): the event relu(X) > 0 vs >= 0 differs. Treat the atom
  explicitly: sums over the discrete part (exact rational: probability 1/2) plus continuous part; do not quadrature across the atom.
* Multi-dim orthants above 4 or 5 dims: item iii. Do not use Monte Carlo confidence intervals (not rigorous). Bonferroni /
  Hunter-style bounds give rigorous but loose enclosures (OK for a coarse nonzero decision when a margin is large).
* Interval C with a degenerate corner (det interval contains 0): no continuity-free enclosure of the *conditional* quantities in Plackett recursion; fall back to
  Consequence B at a PD interior point, valid only for the C^1 pieces (relu), not for step / sign (use Holder-1/2).

## 4. The exact-zero problem

An interval [a, b] with a > 0 (or b < 0) decides nonzero. It can never decide zero: for true value 0 the best is [-e, e].
Verdicts need three values: NONZERO (enclosure excludes 0), ZERO (a separate exact certificate), UNDECIDED (enclosure
straddles 0, no zero certificate): the last is not a failure of the premise, but of the method at these constants.

Exact-zero certificates (all discrete, no real arithmetic):
1. Parity / symmetry: if there is a linear T with T C T^T = C and f(T Z) = -f(Z) then E f = 0 (PROVED: E f(Z) = E f(TZ) =
   -E f(Z)). Diagonal sign flips D = diag(+-1) are the case that arises (odd activations tanh, GELU's odd part, sign,
   Adam psi odd, centered inputs); the condition D C D = C needs C_ij = 0 for pairs flipped relative to each other: those zeros
   must be tracked as *structural* zeros (independent families, orthogonal inputs), not as numerical zeros of an interval. The
   engine already tracks this: `Parity`, `par_merge`, `odd_product`, `zdot_parity` in `tp/series.py` and `provenance.py`. The zero
   certificate is exactly that parity ledger, evaluated on the integrand, requiring an exact structural statement about C.
2. Exact algebraic identities: Stein's identity (E[Z g(Z)] = sigma^2 E[g'(Z)]), integration by parts, E[relu'(Z)] = 1/2 by symmetry,
   Isserlis / Wick for polynomials. Use as rewrite rules: a zero produced by cancellation between two *different* quadratures
   (e.g. E[Z g] - sigma^2 E[g'] where each is computed numerically) is undecidable by enclosure (each has a width), so rewrite
   first, then enclose the residual.
3. Exact rational polynomial identities: cases where C and the integrand are polynomial / rational in the user's constants (Wick's
   theorem for polynomial f gives a rational expression in C): exact rational arithmetic (the engine's Lean LP checker already does this) decides zero.
4. Generic nonvanishing is a measure statement, not a decided one: N(c) real analytic in the constants c; either N = 0 identically
   or its zero set has measure zero. One rigorous nonzero evaluation at any c_0 proves N is not identically zero, but certifies
   nothing at the user's c. The user's constants always require their own enclosure.

Near zero (|N| = 1e-12, nonzero): with an analytic integrand, nodes scale like (ln(M/eps_abs))^r per the (ii) formula: eps_abs
1e-6 -> 1e-15 raises n by ~2.5x per dim (15 -> 37 sigma_f): polylog in 1/|N|, not blow up. But float64 sums of magnitude O(1) with a
result 1e-12 have roundoff budget (n+8) u ~ 1e-14 relative to terms of size 1 (REPO form): floor ~1e-13: so |N| below ~1e-12
cannot be certified in float64 at all, whatever the node count. Fix: arbitrary-precision balls with precision p ~ log2(1/|N|) + guard
bits (cost per op ~ p^{1.6}). For non-analytic integrands (orthant r >= 5, branch-and-bound) the cost is *polynomial* in 1/|N| (eps^{-(r-1)}): that
is where near-zero hurts. Cancelling sums (a term of size 1 summing to 1e-12 by symmetry) are a warning that a
parity certificate (item 1) should have fired; near-zero without structural cause is generically accidental.

## 5. Error propagation through depth L

Per layer, the engine's expectations take the *kernel* of that layer as input, so layer l's quadrature error enters the next layer
only through C_{l+1} = F_l(C_l). With total error eps_L <= sum_l (prod_{m>l} Lip_m) e_l (PROVED, telescoping), where Lip_m is a Lipschitz
constant of the map in the metric used for the interval widths, e_l the per-layer quadrature + roundoff bound.

* Pairwise recursions (MLP / conv, GP kernel recursion, relu, sign, tanh, GELU): F_l acts entrywise on 2 x 2 blocks, so in the
  max-norm over entries Lip = sup of E[phi'(X) phi'(Y)] type quantities, independent of d (PROVED from Consequence B for the
  pairwise map: |dF_ij| <= (|dC_ii| + |dC_jj| + 2 |dC_ij|)/2 sup|phi' phi'|). No dimension factor, no wrapping effect (no
  matrix rotation of the error ellipsoid). At criticality Lip ~ 1: eps_L ~ L e: for L = 60, e = 1e-12: ~ 6e-11.
* Residual stacks x_{l+1} = x_l + L^{-alpha} h(x_l): Lip_m = 1 + c L^{-alpha}, product <= exp(c L^{1-alpha}):
  alpha = 1 bounded (e^c), alpha = 1/2: e^{c sqrt(L)}, at L = 60 and c ~ 1: ~ 2e3 (PROVED as a Gronwall bound; actual
  growth is a worst case). eps_L ~ 2e3 * 60 * 1e-12 ~ 1e-7: still decides moderate margins; a margin below 1e-6 needs smaller e_l.
* Non-pairwise couplings (attention over P positions, Z-dot at step 2 needing 3+ variate expectations at once): the max-norm
  Lipschitz constant in the d x d entry norm picks up a d^2 factor per layer (Consequence B sums over entries): (d^2/2)^L:
  unusable at L = 30-60. Remedy: Lipschitz constants must be computed in a structured norm per primitive rule
  (weighted max over blocks), not from the entrywise sum; this is a rule obligation per primitive. CONJECTURE that a per-primitive
  structured bound exists with factor O(P), not O(P^2), for softmax over P positions.
* Wrapping effect: arises when error propagates through a *linear* recursion with a state vector and the interval box is not
  aligned with the dynamics (backward gradient / Jacobian products, W^T chains). Naive interval products inflate by up to a factor per layer
  (CONJECTURE: up to ~2^{layers} worst case for rotations; ~1 per layer for a diagonal-dominant, positive Jacobian). The
  entrywise-positive kernels here are monotone: C_l <= C'_l entrywise implies F(C) <= F(C') for kernels with nonnegative
  Hermite coefficients (relu, sign, arcsin-type, polynomial with positive coefficients), so *monotone* interval propagation
  (endpoint evaluation of the lower and upper sequence, one pass each, no wrapping) is exact-in-structure.
  Sign-indefinite maps (tanh's kernel does have a positive-coefficient arcsin-like series on correlations but its diagonal
  does not): no such shortcut (CONJECTURE).
* Depth enters cost linearly (L per-layer problems, each of dimension r independent of L), not as a dimension: the
  forward and backward kernels are computed once; each layer's expectation needs only its own matrix family.

## 6. Arithmetic: ball / interval vs float64 budget vs exact rationals

| approach | sound? | needs | verified-checkable |
|---|---|---|---|
| float64 + roundoff budget (softmax_moments style: (n+8)u per sum, u|arg| per exp) | only under the stated libm assumption (exp within one ulp; REPO states it) | the assumption itself | No: the assumption is not provable in Lean (libm is not verified); only the basic-op part (+, -, *, /, sqrt correctly rounded) is formalisable (IEEE model, Flocq-style) |
| directed-rounding interval float | basic ops yes | Python cannot set rounding mode portably; transcendental functions again not correctly rounded | basic-op layer yes, transcendental layer needs own proved implementations |
| ball arithmetic (Arb / python-flint; name only, capability to be confirmed on the actual library before reliance) | yes, per library claim | a trusted C library | No (outside Lean); usable as untrusted *oracle* |
| exact dyadic rationals with proved remainder bounds (own exp, log, erf/Phi, arcsin series with explicit tails), compiled Lean | yes | Lean proofs per primitive (series remainders), bignum natively (GMP) | **Yes**: same pipeline as `core.py` (executable Lean, soundness theorem, compiled native) |
| exact rationals only (the LP checker) | yes, no transcendental | rational data only | Yes, for polynomial / rational identities (item 4.3) |

Recommended split (PROPOSAL): oracle / checker. An untrusted float64 or Arb run proposes the certificate data (r, h, T, strip a,
bound M, node set, tails); the verified Lean checker recomputes the sums in dyadic-rational ball arithmetic and checks
(a) the theorem hypotheses (strip analyticity as a per-primitive rule: pole distance and growth bound on strip lines),
(b) trapezoid error <= 2M/(e^{2 pi a/h} - 1) per coordinate plus tail bounds, (c) the sign of the enclosure. The checker still evaluates every
node (no node-count savings), so cost is the (ii) node count times bigint cost; natively ~1e6 node-evaluations per second at
~100 bit, so r = 4 at 3e6 nodes is seconds to a minute, r = 5 at 1e8 is hours (CONJECTURE, estimate from GMP speeds).
Formalisation burden: the trapezoid-on-strip error theorem (REPO attributes it to Trefethen-Weideman; its Lean proof is Poisson
summation or contour shift: heavy) versus a composite Taylor / Newton-Cotes bound with derivative enclosures from
Taylor-model arithmetic (light proof, more cells, ~(1/h)^r with a worse constant). Pick the cheaper proof to formalise
first (Taylor), keep trapezoid as the oracle's fast certificate and formalise it second.

## 7. Summary table

| integrand class | method | certified? | cost vs r (and accuracy) | failure mode |
|---|---|---|---|---|
| relu / step / sign pairwise (kernel entries) | closed form (arcsin, arccos kernel) | yes, interval endpoint eval | O(1) per entry; d^2 L for depth L | Var = 0 (convention); Holder-1/2 width at |rho| = 1 |
| orthants r = 2, 3 | closed form | yes | O(1) | Var / det = 0 boundary |
| orthants r = 4..6 | Plackett / Price path, nested 1-D analytic | yes if strip bound per node proved | ~n^{floor(r/2)-1} (r^2/2)^{floor(r/2)-1}; r=6 ~ 1e5, r=8 ~ 3e8 | strip shrinks near det C = 0; r >= 8 infeasible |
| relu products r >= 3 | Price path with mixed relu / step terms | yes (same argument) | 3^r types times nested 1-D; r <= 4-5 | CONJECTURE: cost estimate only |
| tanh, sigmoid, SiLU, GELU, softplus smooth | tensor trapezoid on strip (REPO form) | yes | (T ln(2M/eps) sigma_f / (pi a))^r: sigma_f = 1: 1e-6 r=4 5e4, 1e-12 r=4 3e6; sigma_f = 5 r=4 3e7 | large sigma_f (strip ~ 1/sigma_f); r >= 5 |
| softmax over P iid positions, CE | Laplace/Gamma + nested 1-D (the repo's route) | yes, already | independent of P | correlated scores: back to n^r |
| softmax over P correlated scores | tensor trapezoid after reduction | yes | n^P | P > 4 |
| SwiGLU / products of Gaussian-fed coords | tensor trapezoid, polynomial times analytic | yes | n^2 per pair; adds polynomial growth to M | fast-growth M, cancellation |
| RMSNorm | deterministic limit (moment ratio): no integral | yes (exact ratio of enclosures) | O(1) | denominator enclosure touches 0 |
| Adam / sign / Lion, k = 1 | split at g = 0, Gauss-Legendre per half, nested 1-D | yes | n^2 (inner x outer) | eps -> 0: Lipschitz constant 1/eps, slope blows; move to sign route |
| Adam k = 2, 3, M = 1 | nested tensor, inner reduced to k dims | yes with polar bound | n^{2k}: 1e6 (k=2), 7e8 (k=3) at n = 30 | k = 3 and M > 1 infeasible |
| Muon, SGD | polynomial in Gram matrices | yes, exact rational (+ the polar factor via ball arithmetic) | poly(d), no quadrature | rank-deficient Gram: polar factor not continuous |
| discontinuous Lipschitz-only (any r) | BnB / Taylor model | yes, coarse | eps^{-(r-1)} | r >= 3 infeasible at 1e-6 |
| argmax / top-k routing | orthant of differences X_i - X_j | yes if ties excluded | as orthants, r = #experts - 1 | tie (repeated token): convention, not decidable |
| exact zero (parity, Stein, rational identity) | parity ledger + rewrite + exact rationals | yes, discrete | O(graph size) | zero from accidental cancellation: not detectable; UNDECIDED |
| near-zero 1e-12 analytic | same quadrature + higher precision | yes with balls | (ln(M/eps_abs))^r, polylog in 1/|N| | float64 floor ~1e-13 relative; non-analytic: polynomial in 1/|N| |
| depth L = 30-60 | per-layer enclosure + Lipschitz product | yes | linear in L | non-pairwise coupling gives d^2 per layer; alpha = 1/2: e^{c sqrt(L)} |

# E2 — what the engine can say at the user's constants c0 (targets 3(b), 3(d) draft)

Read: RESULT.md, dichotomy_referee.md, W8_certificate.md, FRAMEWORK.md, premise texts and uses on origin/master
(assumptions.py, onset.py, step_damping.py, calculus.py, solve.py, claims/positivity.py). Nothing was run. No outside
paper was needed: every analytic fact below is proved here (Schwarz/Blaschke, divided differences, Gaussian conditioning).
Round-1 results are used as givens, named as in RESULT: Thm B (N real-analytic on each component C of Omega; N == 0 on C or
Z(N) closed null), C1 (certified enclosures of limit scalars, halting needs NA), C2 (witness + box version), P448 Thm 3.1
(polynomial class), Prop J (jet certificate at eta = 0). Throughout: C is a component of Omega, c0 in C (c0 in Omega is
hypothesis (R) of the referee's engine form), N a limit scalar, ||.|| the sup norm on R^p.

## 0. Verdicts

| Item | Verdict | One line |
|---|---|---|
| (i) enclosure of N(c0) | PROVED (soundness, dimension reduction); cost rate OPEN beyond affine kinks | Cost is eps^-r, r = rank of the span of the non-polynomial arguments, not the nesting depth; N(c0) = 0 is never certified by enclosures (Pi^0_1) |
| (ii) witness + chain | PROVED (data list); chain length OPEN | Chain encloses stage scalars only, never N; certifies "N != 0 off a null set of C", not N(c0) != 0 |
| (iii) jets on the ray | PROVED for polynomial class; for smooth phi the link to c0 is OPEN | Jets certify the germ's component; c0 in it needs a bridge from an uncomputable t1 (no explicit Peano remainder) |
| (iv) algebraic zero criterion | PROVED rules SP1-SP3, FP; "iff" PROVED for sum-of-squares-times-algebraic form with decidable zero-test of F | Beyond it, D1 stays undecidable in Richardson classes |
| (v) robust statements | PROVED: dense-open; sublevel bound with alpha = 1/m (sharp); zero-free radius R\|N(c0)\|/M | C, m computable only from enclosures of derivatives, i.e. from (R, M); engine has none |
| (vi) impossibility | PROVED (a) finite jets/values away from c0 never certify; (b) with class bound (R, M) a single away value certifies iff \|N(c*)\| > M r / R, sharp | Instantiating (R, M) for composite engine scalars is OPEN |
| (vii) premise classification | READING (engine code + premise text) | All six: a zero breaks attainment / maximality; breaks stability only through falling steps (negative gradient degree) and denominators |
| 3(d) table | DRAFT, §9 | No "discharged" anywhere |

## 1. (i) Direct certified enclosure at c0

**Prop 1.1 (reduction by Gaussian conditioning; PROVED).** X ~ N(0, I_k), L in R^{r x k} of rank r, Q a polynomial on R^k,
F: R^r -> R Borel with polynomial growth. Then E[Q(X) F(LX)] = E[q(Y) F(Y)], Y = LX ~ N(0, LL^T), q(y) := E[Q(X) | LX = y]
a polynomial of degree <= deg Q whose coefficients are polynomials in the entries of Pi := L^T (L L^T)^-1 L and I - Pi, and
the moments of (I - Pi)X. Proof: X = L^T (LL^T)^-1 Y + R, R := (I - Pi)X; Cov(R, Y) = (I - Pi) L^T = 0, jointly Gaussian,
so R is independent of Y; expand Q(L^T (LL^T)^-1 y + R) and integrate R (Gaussian moments, exact rationals). ∎
Consequence: the integration dimension of N is the rank r of the span of the Gaussian linear forms entering
non-polynomial arguments (first forward pass, PA-class kinks affine in the base Gaussians per cell, a layer whose argument
is conditionally affine in its fresh coordinate), not the number k of nested coordinates, and polynomial factors cost
nothing. For arguments that are not linear in the base Gaussians (phi'(A_l) X_{lu} inside the next argument, M1(e)) the
reduction applies per layer to the conditionally Gaussian coordinate, one coordinate peeled per layer, and is not claimed
as a single r. Elementary closed forms available at r <= 2 (not used in any proof): E[relu(a + bZ)] = a Phi(a/|b|) +
|b| phi(a/|b|); E[relu(U) relu(V)] for centred (U, V) of variances s, t, correlation rho = (sqrt(st)/2pi)(sqrt(1-rho^2) +
(pi - arccos rho) rho).

**Prop 1.2 (certificate at c0; PROVED given C1, C2).** Let enclosures I_i ∋ s_i(c0) (stage scalars, in program order) and
J ∋ N(c0) be computed by C1 with 0 not in I_i, 0 not in J. Then c0 in Omega^gen, N(c0) != 0 (the value of the limit
program), and with interval-valued parameter over a rational box B ∋ c0 (C2 box version) N != 0 on all of B, with |N| >= min|J|.
Finite-width reading: if NA at c0 (automatic on Omega for the members, RESULT §2) and P450 T1a Thm C holds, the finite-n
scalar converges in probability to N(c0), so it is >= min|J|/2 in modulus with probability -> 1. No dichotomy is used; the
statement is at c0, on a certified box, strictly stronger than anything in (ii)-(v).

**Cost (what is proved).** C1 gives soundness always and halting under NA, with no a priori rate (W8 §3.1). With the margin
hypothesis (M) (W8 C1'): an affine kink argument has boundary-layer mass <= delta sqrt(2/pi)/a0, so the Darboux gap of the
level-m grid is O(2^-m) and a gap < eps costs (2^m)^r = O(eps^-r) cells (r from Prop 1.1). For polynomial kinks the rate is
eps^-r with 1/d in the exponent of the layer mass (Carbery–Wright, cited from memory in W8, not re-verified). Since eps must
be below |N(c0)|/2, the cost is ~ |N(c0)|^-r: it grows without bound as N(c0) -> 0.
**N(c0) = 0 is never certified by enclosures (PROVED).** "N(c0) != 0" is Sigma^0_1 (an enclosure excluding 0 appears after
finitely many refinements iff true); if N(c0) = 0 every enclosure contains 0 and the procedure never halts. The engine can
only report "|N(c0)| <= eps (certified), undetermined", which does not separate N(c0) = 0 from |N(c0)| = eps/2.
**Structures that make it cheap.** (a) Prop 1.1 (PROVED). (b) Peeling one conditionally affine relu coordinate by
E[relu(a + bZ)] (closed form above) removes an integration dimension and leaves an analytic integrand (smoothing, R2-B (D),
not re-proved). (c) Symbolic jets in eta (Price rule, formal): coefficients are Wick expressions in init-law moments
E[phi^(j)(Z)...] of low dimension (Prop J). (d) The polynomial class: exact rational Wick algebra, no integral at all
(P448 Thm 3.1). (e) Rigorous Gauss–Hermite error bounds for integrands analytic in a strip would give (log 1/eps)^r: from
memory, not proved or used. OPEN: a certified cost bound for nested kink arguments (W8 §4.1: (M) for nested compositions).

## 2. (ii) Witness c* plus a certified box chain to c0

**Prop 2.1 (PROVED given C2, C3(i)).** Data: rational c*, boxes B_1 ∋ c0, ..., B_J ∋ c*, B_i ∩ B_{i+1} != empty. To enclose:
(1) over each B_i, in program order, every stage scalar s_i (forward pivots Delta_j / Delta_{j-1} of every matrix family and
orientation, carrier scales det D_j, normaliser energies if eps_norm = 0, scalars read by sign-type maps, momentum Frobenius
limits, chi_u^(l) where not identically 0, the relative-eps gradient scale), each enclosure excluding 0; the boxes then lie
in Omega^gen and are connected, so c0, c* are in one generic component C; (2) at c* alone: N(c*) excluded from 0. Not enclosed
along the chain: N. Conclusion: N != 0 on C minus a closed null analytic set (Thm B). NOT concluded: N(c0) != 0.
**What the chain costs.** The path needs a tube, not a p-dimensional cover: J ~ (path length) x Lip(s_i) / margin, margin =
min over the path and i of |s_i|; each box costs one C1 enclosure at accuracy ~ margin of the stage scalar, ~ margin^-r_s.
Compare (i): ~ |N(c0)|^-r_N. (ii) beats (i) only when N(c0) is tiny, or when c* is a point where N has a closed form or a
large value; and then it delivers the weaker, a.e. conclusion. No bound on J from the proved material (OPEN, W8 §4.3).
**Non-generic components.** If some s_i == 0 on the component of c0, the program run there replaces s_i by an exact 0; the
chain must be given for that program and needs a D1 certificate for s_i first (W8 §0); Prop 2.1 does not cover it.
**Honest scope sentence.** "For every c in this connected region, N(c) != 0 off a closed null analytic set; c0 is not
excluded from that set." Section 6 shows this gap cannot be closed from information away from c0.

## 3. (iii) Jets at eta = 0 along the ray t c0

Setting of Prop J: c(t) = c_fix + t eta_hat, eta_hat the lr-multiplier part of c0 and c0 = c(t0); smooth phi, SGD ± hb ± wd.
**Prop 3.1 (PROVED).** (a) (Prop J) If every leading Gram determinant Delta_j and every other s_i has a nonzero formal jet
and N has one, there is t1 > 0 with c((0, t1)) in one generic component C_0 and N != 0 along it, so D2 on C_0.
(b) If p = 1 then C_0 is the component of Omega containing c((0, t1)), which is the maximal interval avoiding U \ Omega; so
c0 in C_0 iff (0, t0] ∩ (U \ Omega) = empty. (c) For p >= 2 "(0, t0] ∩ (U \ Omega) = empty" is sufficient (the ray is a
connected subset of Omega containing c0) and not necessary (a detour may connect c0 to C_0).
Proof: (a) is Prop J. (b), (c): a connected subset of Omega lies in one component; for p = 1 a component is an interval, so
a removed point between c((0, t1)) and c0 separates them. For p >= 2 a path in Omega around a removed point can join them. ∎
**What is missing (the verdict).** Prop J certifies membership of the *germ* at t = 0. Checking (0, t0] ∩ (U \ Omega) = empty
needs enclosures of s_i(c(t)) on [t1, t0] with t1 explicit. T3 gives C^infty at eta = 0 with formal jets but no remainder
modulus (Peano o(t^m)), and Prop 1.3 of T3 shows non-analyticity at 0 (so no (R, M)-type bound at t = 0). Hence for smooth
non-polynomial phi, jets cannot be linked to c0 by any proved computation: OPEN. Candidate fix: a Gevrey-type sector bound
from T3 Lemma 1.4 (sector domination) giving |f - sum_{j<J} a_j t^j| <= C A^J J! t^J; not derived.
**Polynomial class (PROVED).** N(c(t)) = sum a_j t^j is an exact polynomial; its roots in (0, t0] are decided exactly (Sturm),
and c0 in C_0 is the same computation for the stage scalars (polynomials too, up to the Cholesky square roots: pivot^2 is a
rational function). So (iii) is complete and decidable there.
**Where the small-t component is the right one.** The walls the engine found are all at finite lr (CE-3a: t > beta0/(k-1)):
for t0 below the first wall on the ray, c0 is in C_0 for p = 1. That is a statement about a list of walls the engine must
compute (the stage scalars' zero sets on the ray: 1-D root isolation of analytic functions), not about the jets.

## 4. (iv) "N(c0) = 0 iff a decidable algebraic condition"

**Rules (all PROVED, two lines each; Lean-formalisable).** Let Z ~ N(m, Sigma) on R^k with Sigma ≻ 0 (positive density
everywhere), F: R^k -> R Borel, E F(Z)^2 < infinity.
- **SP1 (fresh coordinate).** X = p N_t + R with N_t ~ N(0,1) independent of R in L^2: E X^2 = p^2 + E R^2 >= p^2. So every
  Gaussian-family vector with a fresh pivot p(c0) > 0 has positive energy at c0 (no integral).
- **SP2 (exhibited point).** If F is continuous at z0 with F(z0) != 0 then E F(Z)^2 > 0: |F| >= |F(z0)|/2 on a ball B,
  gamma(B) > 0 because the density is positive, and E F^2 >= (F(z0)^2/4) gamma(B). Certificate data: Sigma(c0) ≻ 0 (exact
  Cholesky/determinant), the point z0, one value F(z0).
- **SP3 (nonnegative sum).** N = sum_i A_i P_i with A_i >= 0, P_i >= 0 on C: N(c0) = 0 iff every A_i(c0) P_i(c0) = 0.
- **FP (factor rule).** If N(c) = A(c) E[F(c, Z_c)^2] near c0 (an identity checked by the verified core, as a rewrite
  rule of D1 type (R)), Sigma(c0) ≻ 0, and SP2 applies to F(c0, .), then N(c0) = 0 iff A(c0) = 0, and in a neighbourhood
  Z(N) = Z(A): the exceptional set is the explicit zero set of A, not an abstract null set. If A is a polynomial /
  rational function with real-algebraic coefficients, and c0 is a rational (or real-algebraic) point, "A(c0) = 0" is decided
  exactly.
**Prop 4.1 (iff; PROVED).** Let N = sum_i A_i(c) E[F_i(c, Z)^2] with A_i >= 0 syntactically (squares, positive monomials in
the constants) and F_i(c0, .) continuous. Then N(c0) = 0 iff for every i: A_i(c0) = 0 or F_i(c0, .) is identically 0 as a
function (continuous + full support). The first test is algebraic; the second is a zero test of a *function*, decidable when
F_i is a polynomial (coefficients) or piecewise affine with rational data (finite arrangement: relu networks), undecidable in
general for Richardson-type expression classes (P450 T2 Thm 4.4, as cited by W8). So in the polynomial class (P448: N is a
polynomial in c, evaluate exactly at rational c0) and in this sum-of-squares class with a decidable F-test, N(c0) = 0 is
decided by a finite exact computation. For the engine's other primitives (tanh, SiLU, GELU, softmax, Adam Q0, Lion, Muon) the
F-test is not known to be decidable (OPEN, same obstruction as D1).
**Where the factor form occurs (a pattern, not an engine fact).** Mean-square scalars E[(sum of change terms)^2] =
A(c) E[F^2] when the change term is (constants) x (a fixed program variable): for the first SGD step of a bias-free MLP the
change of a hidden vector is -eta chi ||x||^2 g with g = v ⊙ phi'(h) and E[g^2] = E v^2 E phi'(h)^2, SP2 with phi' continuous
at a point where it is nonzero (hand-checked pattern; I did not derive the engine's own coefficient). Cross terms of a sum
(E[X_i X_j]) are signed and not of this form: they need an enclosure at c0 or a sign rule (Chebyshev association: two
nondecreasing functions of one real random variable are nonnegatively correlated, proof: Cov = (1/2)E[(f(X)-f(X'))(g(X)-g(X'))]
>= 0 for an independent copy X'; applies to one shared Gaussian coordinate only).
**Certificate rule to implement (sound, incomplete).** Accept "N(c0) != 0" by (SP1 | SP2 | SP3 | FP) with algebraic factors
decided exactly; accept "N(c0) = 0" by D1 rules (S, R, I, Z, L of W8 §2.4) or A(c0) = 0 in FP; else undetermined.

## 5. (v) Robust statements

**Prop 5.1 (PROVED, trivial).** If N != 0 somewhere on C then {c in C : N(c) != 0} is open, dense and of full measure in C
(Thm B), so in every neighbourhood V of c0 there are rational points with N != 0 and V \ Z(N) is dense open full-measure in
V. Consequence for a random tuner: if c0 has a law absolutely continuous w.r.t. Lebesgue on C then P(N(c0) = 0) = 0.
Caution (not a theorem, a warning): structured constants are not random. Equal multipliers (eta_1 = eta_2), sigma = 1, a
residual multiplier 1 lie on coordinate hyperplanes / diagonals, which are exactly the algebraic hypersurfaces Z(A) that
FP exhibits; genericity is least reliable where users sit.

**Lemma 5.2 (one-variable sublevel; PROVED).** f in C^m(I), I a compact interval, |f^(m)| >= lambda > 0 on I, m >= 1.
Then |{x in I : |f(x)| <= eps}| <= 2m (eps/lambda)^(1/m). Proof: E := {|f| <= eps} compact, s := |E| > 0 (else done), G(x) :=
|E ∩ (-inf, x]|. Put x_0 := min E and x_i := min{x : G(x) = i s/m} (i = 1..m); x_i in E (else G is constant near x_i,
contradicting minimality). For i < j, x_j - x_i >= |E ∩ (x_i, x_j]| = (j - i)s/m. By the divided-difference identity and
mean value theorem there is xi with f^(m)(xi)/m! = sum_i f(x_i) / prod_{j != i}(x_i - x_j), so lambda/m! <= eps sum_i
(m/s)^m /(i!(m-i)!) = eps (m/s)^m 2^m/m!, i.e. s <= 2m (eps/lambda)^(1/m). ∎ (sharp in the exponent: f = x^m.)

**Prop 5.3 (sublevel bound; PROVED).** Let K be compact in an open V, N real-analytic on V and not identically 0 on any
connected component of V meeting K. Then there are m in N and C > 0 with Leb{c in K : |N(c)| <= eps} <= C eps^(1/m) for all
eps in (0, 1]; the exponent 1/m is optimal (N = c^m on [-1, 1]). Proof: for x in K some partial derivative d^beta N(x) != 0
(identity theorem), |beta| = j; the form e -> D_e^j N(x) = sum_{|beta| = j} (j!/beta!) e^beta d^beta N(x) is a nonzero
homogeneous polynomial, so some unit e_x has D^j_{e_x} N(x) != 0; by continuity |D^j_{e_x} N| >= lambda_x on a closed ball
B_x := B(x, r_x) in V. Cover K by finitely many B_a. A line in direction e_a meets B_a in a segment on which g(t) =
N(y + t e_a) has |g^(j_a)| >= lambda_a; Lemma 5.2 + Fubini give Leb(B_a ∩ {|N| <= eps}) <= omega_{p-1} r_a^{p-1} 2 j_a
(eps/lambda_a)^(1/j_a) (for j_a = 0 the set is empty if eps < lambda_a, and bounded by vol(B_a)(eps/lambda_a)^(1/m) otherwise).
Sum, put m := max j_a, use eps^(1/j_a) <= eps^(1/m). ∎ Reading: a tuner with density <= rho on K lands in {|N| <= eps} with
probability <= rho C eps^(1/m). This is the quantitative form of "N bounded away from zero at the chosen c0 with probability".
**Computability of (C, m).** m = the largest order j_a at which some derivative is first nonzero on K, lambda_a lower bounds of
D_e^j N on balls: enclosures of derivatives of N. The engine has no derivative enclosures (C1 encloses values). With a
quantitative holomorphy radius and bound (R, M), Prop 5.4's Cauchy estimates |d^beta N| <= beta! M / R^|beta| bound derivatives
from above and finite differences of value enclosures plus the Cauchy remainder enclose them: computable in principle from
(R, M) and finitely many point enclosures (sketch, not written out). Without (R, M): not available. In the polynomial class N
is a polynomial of known degree d: Remez-type bounds apply and everything is exact.

**Prop 5.4 (zero-free radius, quantitative robustness; PROVED).** Class M(R, M; c0): N real-analytic near c0, with a
holomorphic extension to the polydisc Delta(c0, R) in C^p, |N| <= M there (Thm A / Cor A give the extension of every scalar of
one integral on a polydisc of explicit radius; for composite scalars see "OPEN" below). Then for u in R^p with ||u|| = 1 and
lambda in [0, R): (a) N(c0) = 0 implies |N(c0 + lambda u)| <= M lambda / R. (b) N(c0 + lambda u) = 0 implies
|N(c0)| <= M lambda / R. Hence N != 0 on {c : ||c - c0|| < R |N(c0)| / M}, and (contrapositive of (a)) N(c0) != 0 whenever
some c* has |N(c*)| > M ||c* - c0|| / R. Proof: f(z) := N(c0 + z u) is holomorphic and bounded by M on |z| < R. Let f(z1) = 0,
|z1| < R, B(z) := R(z - z1)/(R^2 - conj(z1) z): |B| = 1 on |z| = R (R^2 - conj(z1)z = z(conj(z) - conj(z1)) there), pole outside
the closed disc, so f/B is holomorphic; the maximum principle on |z| = rho -> R gives |f| <= M|B| on the disc. At z = 0:
|f(0)| <= M|z1|/R (case (b)); with z1 = 0, B(z) = z/R gives (a). The polydisc contains the line since ||u|| = 1. ∎
Sharpness: for any s with r = ||s - c0|| = |s_i - c0_i| and |a| <= M r / R, N' := a (c_i - c0_i)/(s_i - c0_i) is real, holomorphic,
|N'| < M on the polydisc, N'(s) = a, N'(c0) = 0.
**OPEN (instantiation).** Thm B gives analyticity on Omega without radii. Radii compose per instruction (Thm A: radius
min(R1, R1 sqrt(tau/Lambda)) per integral, with the earlier scalars entering as complex analytic coefficients that must stay
in the domain of the next stage's pivots and carrier scales), but the composition of the bounds M across stages was not
worked out in round 1 (I did not re-derive Thm A's constants; they are W1's). So (R, M) for a composite N is available in
principle, not as a proved engine procedure.

## 6. (vi) No certificate from information away from c0

Precise sense: a *certificate for N(c0) != 0 using information away from c0* is a sound rule Cert(D) whose input D is
determined by (J-jets of N at the points of a finite set S, c0 not in S, J in N) and, optionally, a class bound.
**Thm 6.1 (a) (PROVED).** Let C be connected open, c0 in C, S finite in C \ {c0}, J in N, N real-analytic on C. Define
h(c) := prod_{s in S} ||c - s||_2^(2(J+1)) / prod_{s in S} ||c0 - s||_2^(2(J+1)) (a polynomial) and N' := N - N(c0) h. Then
N' is real-analytic, has the same J-jets as N at every s in S (h vanishes to order 2(J+1) at s), h(c0) = 1 so N'(c0) = 0, and if
N != 0 or h is nonconstant then N' != 0 (so both are D2 on C and Z(N') is closed null: the dichotomy information is the same).
Hence no sound rule that sees only such data can ever certify N(c0) != 0 (take N' = same data, N'(c0) = 0), nor N(c0) = 0
(N'' := N + t h with t != 0 shifts the value at c0 and keeps the data). The statement is about finite data: values on a set with an accumulation
point in C, or the full jet at one point, determine N on C by analyticity, but a certificate would need infinite input.
(For the engine class itself, N' membership in the class is not shown: the statement is for every certificate rule sound on
all real-analytic functions; a class-specific rule can use structure, which is what (b) quantifies.)
**Thm 6.1 (b) (PROVED).** With the class bound (R, M): if the only data is one value a = N(s), r = ||s - c0||, then a
certificate for N(c0) != 0 exists iff |a| > M r / R (sufficiency: Prop 5.4(a); necessity: the sharpness example, N' in the class
with N'(s) = a, N'(c0) = 0). So the only information away from c0 that works is a value times a *local* quantitative
regularity bound at c0 (R, M come from the carrier scales D_j(c0) and the radius condition of Thm A at c0). Multi-point data
is the Nevanlinna–Pick problem (threshold not computed here).
**What this means.** The witness+chain certificate (ii) proves "c0 in the same component" and nothing about the value at c0:
by 6.1(a) this is not a limitation of the proof but of the information. A statement at c0 needs c0-local information: an
enclosure at c0 (i), a closed-form factor (iv), or (R, M) + a nearby value (6.1(b)). In the polynomial class degree d bounds
play the role of (R, M): finitely many values away from c0 (a unisolvent set) determine N(c0).

## 7. (vii) What a zero at c0 breaks, per premise (reading of premise text and engine use)

Engine structure read: a derived exponent is an upper bound (max of terms, triangle / Cauchy–Schwarz) and is maximal iff the
binding terms are attained (`positivity.ATTAINS`, `noncancel_sum`). A premise about nonvanishing is an attainment premise.
Exception that matters: gradient orders feed update scales through `Optimizer.noise_powers`; for a negative gradient degree
the update grows as the gradient shrinks and only the damping caps it (`calculus.assumptions_for`: "an undamped step of
gradient degree < 0 grows without bound as the gradient vanishes", FALLING_STEP), and relative-eps divides by a gradient scale
S(c) (a removal function). There a gradient *below* its derived order is an upper-bound (stability) failure.

| Premise | Zero at c0 breaks | Evidence |
|---|---|---|
| READOUT_COHERENCE_GENERIC | attainment / maximality of W's init only; stability kept | text: "attained, and W's derived init maximal, only while ... bounded away from zero ... where it vanishes a larger init of W is stable" |
| MOMENTUM_NONCANCELLATION | attainment of the filtered numerator's leading order; the order stays an upper bound (triangle inequality over the history). Stability only through falling steps / eps share | `step_damping`: peak gradient smaller than derived makes the deficit larger, the update smaller; `EPS_BELOW_TRAINED_GRADIENT`, FALLING_STEP |
| SUMMED_BACKWARD_NONCANCELLATION | the "neither cancelling" half = attainment. The "nor adding coherently past a constant" half is an upper bound and is not a nonvanishing statement: a zero of a coefficient does not touch it (it concerns uniformity in batch / positions / uses) | text, two halves |
| PRODUCT_CHANGE_MOMENTS | lower half ("makes the largest term attained"): attainment. Upper half ("bounds the derived change"): at fixed c0 in the proved class automatic with a finite constant (see §9), unaffected by a zero | text, two halves |
| NONCANCELLING_CHANGE_TERMS | attainment only ("a tie between anticorrelated terms can cancel below it"); the upper bound E(sum X)^2 <= K sum E X_j^2 is Cauchy–Schwarz | text; `noncancel_sum` |
| TRAINED_ALIGNMENT | attainment / the step it is built by; the aligned recurrence is the Cauchy–Schwarz (largest) reading, the unaligned `Orders.lower` the smaller; stability kept except through the same falling-step / eps channels | text; `onset._orders`; TRANSIENT_PROPAGATION "meant as an upper bound" |

The removal functions (pivots, carrier scales, normaliser energies, relative-eps scale S, momentum Frobenius norms) are not
attainment premises: a zero changes the carrier pattern (a different program) and can change upper bounds too. They must be
certified nonzero at c0 (hypothesis (R)); the premises above are secondary to that.
Statement (conditional on the reading): at a zero at c0 the parametrisation derived by the engine remains stable, though not
maximal, provided every consumer of the premise's quantity is an upper-bound consumer. Exceptions listed above. I audited
`step_damping`, `solve` (eps below the trained gradient), `onset.alignment_params`, `positivity`; not every consumer.

## 8. Strongest honest engine-facing statement; certificate data for the verified core

**Theorem E (at c0; assembled from §1–§6).** In the proved class (RESULT §3, referee §6) at fixed (k, B, P, V, L), with
c0 in Omega, a limit scalar N, and exactly one of the following certificates checked:
- **E1 (value at c0).** Enclosures excluding 0 of all stage scalars and of N at c0 (or over a box B ∋ c0): N(c0) != 0 (N != 0 on B).
  Under NA and P450 T1a: the finite-width scalar is bounded away from 0 with probability -> 1.
- **E2 (algebraic).** An FP / SP1-SP3 / Prop 4.1 certificate: N(c0) != 0 iff the algebraic factor A(c0) != 0, decided exactly;
  and Z(N) near c0 is Z(A).
- **E3 (generic).** Witness c* + chain: N != 0 off a closed null analytic set of C. Plus, if (R, M) is available,
  |N(c*)| > M ||c* - c0|| / R: N(c0) != 0 (6.1(b)), and N != 0 on the ball of radius R|N(c0)|/M (5.4).
- **E4.** Otherwise "undetermined at c0 (|N(c0)| <= eps certified)"; N(c0) = 0 is possible.
Robustness attached to E1 / E3: Prop 5.1 and 5.3 (sublevel exponent 1/m).
**Certificate data the verified core would check.**
1. Admissibility derivation (typing T1–T14 + the G1 rule of the referee) and removal list; syntactic.
2. Per stage scalar: rational box or point, enclosure, "0 not in enclosure" (checks c0 in Omega^gen); for E3 the chain of boxes.
3. For E1: the enclosure computation of N(c0) (C1 trace: grid level m, tail radius R_tail, interval arithmetic), or for E2
   the rewrite identity N = A * E[F^2] (D1 (R) type), Sigma(c0) positive definite (exact Cholesky), the point z0 and F(z0),
   and the exact zero test of A at c0.
4. For 6.1(b)/5.4: R, M with their derivation and the enclosure of N at the witness.
5. The scope sentence the report must carry: width limit, fixed (k, B, P, V, L); a.e. on the component (E3) or at c0 (E1, E2).

## 9. Target 2: premise table (draft). "round-2" columns are placeholders for the lead.

Verbatim texts, origin/master 2026-12-10 (adjacent string literals concatenated, nothing else changed):

1. READOUT_COHERENCE_GENERIC (built in `assumptions.readout_coherence`, `tensor_engine/assumptions.py`): "The derivation reads the init weight
W of {names} acting on its input's change dx with the coherent gain (claims.PROPAGATION_SPLIT); that reading is attained, and W's derived init
maximal, only while the coherence coefficient (1/n) sum_j Z_W,j dx_j stays bounded away from zero (Lean `Soundness.Coherence k`,
claims.SOUNDNESS_STAGE1). No sign argument covers every base constant, so it is assumed for generic base constants only; where it vanishes a
larger init of W is stable (docs/findings_log.md 2026-10-31). Per readout: {name}: {reasons}"
2. MOMENTUM_NONCANCELLATION (`assumptions.py`): "The leading exponent of the filtered gradient numerator is the largest exponent in its history;
leading coefficients of different steps do not cancel."
3. SUMMED_BACKWARD_NONCANCELLATION (`assumptions.py`): "Where a stored parameter gradient upstream of a random init matrix's backward product
W0^T g sums those vectors (batch, positions, a shared or depth-tied weight's uses), their Z-dot parts are read as neither cancelling the summed
CLT parts nor adding coherently past a constant, at init and at training gradient scale: `random backward independence` for the sum, which
claims.TRANSPOSE_EVENT_PROGRAM does not give (it bounds each vector, with probability >= 1 - delta and only at d_w >= 64 ln 9 (1 + rho) cap /
eps^2 or more; task 129, P51 Theorem 1B). That the sum's coherent part keeps one use's is `use-sum noncancellation`."
4. PRODUCT_CHANGE_MOMENTS (`assumptions.py`): "Each term of a product's change (da b, a db, da db) has mean square within constant factors of
the product of its factors' mean squares: no magnitude conspiracy between a change and what it multiplies (training correlates them; this bounds
the derived change) and no change concentrated where the other factor is small, as a gate can do (this makes the largest term attained). In a
summed bilinear op Cauchy-Schwarz bounds each kept index's sum, but the operands typically share kept axes (batch), and the mean over them is
this assumption."
5. NONCANCELLING_CHANGE_TERMS (`assumptions.py`): "the terms a sum's or a product's change rule adds (an input's change beside another's, a
factor's change on the other factor, their second-order product: `add_bound`, `mul_delta`, `gain_delta`) are pairwise nonnegatively correlated,
so each is attained (`noncancel_sum`); a tie between anticorrelated terms can cancel below it"
6. TRAINED_ALIGNMENT (`tensor_engine/onset.py`): "onset reads every step's gradients and changes from step 2 at the training scale
(`Assumptions.gradient_scale`): the alignment training builds (a sum aligned once trained, e.g. a scan's or a depth read's value sums) as built by
the first update. The orders listed (`Orders.trained_alignment`) differ at the recurrence's fixed point from the same recurrence at the init-scale
coherence throughout (`Orders.lower`), so they rest on that alignment, and the step it is built by is not derived: it may grow with the width, so
`Orders.fixed_point` is where the recurrence stabilises and those orders hold from it only if the alignment is built by then. Stated on a
parameter whose update, or whose op's output change, is listed (`alignment_params`)."

Common to every row: width limit at fixed (k, B, P, V, L), same batch every step; fixed number of steps read; a member of the proved
class (RESULT §3; none checked by the shipped engine today: no admissibility checker exists); a certificate E1/E2/E3 of §8 per
(premise, parameter, step); P450 T1a Thm C and NA for the finite-width reading. Axes covered: width only. Not covered: batch, duration
(every k beyond the finitely many read), depth growth, heads / groups / experts, sequence length.

**P1. READOUT_COHERENCE_GENERIC.**
- Asserts: lower bound / attainment; the coherence coefficient (1/n) sum_j Z_W,j dx_j is bounded away from 0 as n -> infinity; at
  *generic* base constants ("generic" is not defined in the text); for the steps read (k = 2, 3 in the tests; first step on one sample is
  covered by the sign argument); uniform in n; dx is the change produced by the updates upstream.
- Round 1 proves: the width limit of the coefficient is a limit scalar (gamma-coefficient times a moment, E[Z_W dx]); on a D2 component it is
  nonzero off a closed null analytic set, for any finite set of steps simultaneously (finite union of null sets); in a D1 component it is
  identically 0 there (the engine then knows W's init is not maximal on that region).
- At c0 or a.e.: a.e. on the component; at c0 only by E1 / E2.
- Axes: width (batch fixed B, P fixed). Stays stated: every step (the text's "stays"), batch, a reused matrix, the members outside the proved
  class (SwiGLU: O2; Adam on everything at k >= 2).
- Proposed rewording: "stays bounded away from zero at each of the finitely many steps read, in the width limit, for Lebesgue-almost every
  base constant on the component of the good set containing the user's constants (the exceptional set is a closed analytic hypersurface
  listed by the engine), and at the user's constants where an enclosure certifies it". Content change: "generic" becomes the defined a.e.
  on a component; "stays" (all steps) becomes finitely many. The engine loses the all-steps claim and gains an explicit wall list and an
  optional per-c0 certificate. No content change at c0 itself (the text already says generic).
- Round-2 O1/O2 results: [lead to fill]

**P2. MOMENTUM_NONCANCELLATION.**
- Asserts: lower bound / attainment of the leading exponent of the filtered numerator; at the user's constants (the text is NOT generic; it
  is a statement about every base constant); the leading coefficients of the history's steps with the largest exponent do not cancel;
  uniform in n; the betas are fixed (not base constants).
- Round 1 proves: the summed leading coefficient is a limit scalar (a polynomial in the beta-weights times limit scalars) on every
  member where the last gradient is admissible; nonzero a.e. on a D2 component; polynomial in momentum beta for SGD ± hb only
  (analytic coefficients), whereas beta inside the non-polynomial kernel of Adam (a_l(beta), b_l(beta) in Q0) is NOT a covered constant
  (c-dependence inside a non-polynomial map).
- At c0 or a.e.: a.e. (round 1); at c0 only E1/E2. Axes: width, fixed k. For Adam on everything: nothing at k >= 2 (no member).
- Stays stated: at c0; Adam / sign / Lion on the top hidden matrix, the readout and the input layer at k >= 2 (O1); the dependence on beta.
- Proposed rewording: "...leading coefficients of different steps do not cancel, for generic base constants (at fixed momentum
  parameters), certified at the user's constants where an enclosure shows the summed coefficient nonzero". Content change: "at every base
  constant" becomes "generic"; the engine loses the guarantee at structured constants (e.g. beta-dependent cancellations of g_1 + beta g_2
  type at specific constants), and gains the certificate route. Because this premise is used for upper-bound statuses (§7) the change
  loses maximality guarantees only (modulo the falling-step channel).
- Round-2 O1/O2 results: [lead to fill]

**P3. SUMMED_BACKWARD_NONCANCELLATION.**
- Asserts: two halves. (lower) the Z-dot parts of a sum over batch / positions / uses do not cancel the summed CLT parts (attainment);
  (upper) they do not add coherently past a constant, with the constant uniform across the summed axes; at init and at training gradient
  scale; at the user's constants; uniform in n (and implicitly in the summed index sets).
- Round 1 proves: at fixed B, P and number of uses m, the summed leading coefficient E[(sum_i X_i)^2] is a limit scalar: nonzero a.e. (lower
  half, a.e.). The upper half at fixed m is Cauchy–Schwarz: E(sum_{i<=m} X_i)^2 <= m sum E X_i^2 (PROVED, trivial; the constant is m, not
  uniform in B, P).
- At c0 or a.e.: lower half a.e.; upper half at c0 with constant m. Axes: width only; B, P, the number of uses are fixed. The premise exists
  precisely for those sums, so the width theorem covers the part that is not in doubt (finite sums) and not the transfer axes.
- Stays stated: uniformity in B, P, uses (batch / sequence / depth transfer), the training-scale reading (trained gradient correlated with
  W0).
- Proposed rewording: "(lower) the Z-dot parts do not cancel the summed CLT parts, for generic base constants and at each fixed batch,
  positions and use count; (upper) they do not add coherently past a constant: at fixed index sets this is Cauchy–Schwarz with that count,
  stated uniform beyond it". Content change: splits the premise into a generic lower half and a count-dependent upper half. The engine
  loses nothing it had proved; it makes the uniformity in B, P, uses explicit as the part that remains stated.
- Round-2 O1/O2 results: [lead to fill]

**P4. PRODUCT_CHANGE_MOMENTS.**
- Asserts: two-sided: E[term^2] ≍ E[factor1^2] E[factor2^2] for da b, a db, da db, constants independent of width, incl. the batch-mean
  reading; upper half bounds the derived change, lower half makes the largest term attained; at the user's constants; stated for gates.
- Round 1 proves: at fixed (k, B, c0) in the proved class: upper half automatic with a finite constant K(c0) =
  (E da^4 E b^4)^(1/2) / (E da^2 E b^2) (finite because the variables are polynomially bounded functions of a Gaussian-chain, all
  moments finite; a constant, not uniform in c0 or explicit across the engine): PROVED, minor. Lower half: the ratio E[(da b)^2] /
  (E da^2 E b^2) is a quotient of limit scalars with denominator > 0: nonzero a.e. on a D2 component (also certifiable at c0 by SP2 /
  E1 / the factor form of §4).
- At c0 or a.e.: upper half at c0 (constant K(c0)); lower half a.e. Axes: width, fixed B (batch-mean reading over B is a fixed finite sum).
  Gates (SwiGLU: O2) and any product of two unbounded vectors are outside the proved class (E2 of RESULT §5). Stays stated: uniformity of
  the constants along B, depth and the transfer axes; every gate.
- Proposed rewording: "... within constant factors (at fixed batch, in the width limit: upper constant finite, lower bound for generic base
  constants); no change is concentrated where the other factor is small (generic constants)". Content change: the lower half "generic",
  both halves "at the axes read"; the engine loses the uniform-in-B constants and the gate case.
- Round-2 O1/O2 results: [lead to fill: O2 (SwiGLU) is the premise's main use]

**P5. NONCANCELLING_CHANGE_TERMS.**
- Asserts: a sign: E[X_i X_j] >= 0 for each pair i != j of change terms, at the user's constants, for K terms (K = depth in residual stacks,
  batch size in sums over copies); consequence: each term attained (`noncancel_sum`, E(sum X)^2 >= sum E X_j^2).
- Round 1 proves: nothing about signs. What the engine needs from it is "the sum attains the binding order", i.e. the leading coefficient
  of the sum is nonzero: for a fixed number of terms at the same leading order this is E[(sum_j Xbar_j)^2] != 0, a limit scalar, so it can
  replace the pairwise sign premise (it is weaker: pairwise nonnegative implies it, not conversely) and holds a.e. on a D2 component (E1 /
  E2 at c0). Not proved: that it holds uniformly in K (the referee: `noncancel_sum` serves K = depth, K = batch, where fixed-K fails).
- At c0 or a.e.: a.e. at fixed K; at c0 by E1 / E2 (SP1 / SP3 when the terms are nonnegative-weighted energies). Axes: width, fixed K.
  Stays stated: any sign statement, K growing with an axis.
- Proposed rewording: "the leading coefficient of a sum of K change terms of one order (K fixed along the width) is nonzero for generic
  base constants (a limit scalar): each term's order is attained; for K growing with an axis the pairwise nonnegative correlation is stated".
  Content change: the premise becomes the weaker "sum nonvanishing" at fixed K, generic; the engine loses the K-uniform attainment (depth
  and batch sums, where `noncancel_sum` is used) and gains a premise that a certificate can check.
- Round-2 O1/O2 results: [lead to fill]

**P6. TRAINED_ALIGNMENT.**
- Asserts: attainment (time): the alignment training builds is built by onset's fixed-point step `Orders.fixed_point` (a finite index of an
  exponent recurrence, independent of n), uniform thereafter; the text says the build step may grow with width. At the user's constants.
- Round 1 proves: at fixed k the alignment scalar (normalised E[Z^a Z^b] of the aligned sum) is a limit scalar; if it is nonzero in the
  limit at step k <= fixed point, then the alignment is built by step k for all large n, which contradicts "may grow with the width" for
  that step (I read this differently from the referee's "nothing (k fixed)": at the finitely many steps up to the fixed point the
  statement IS a fixed-k statement; what is not covered is persistence at every later step, i.e. duration). Nonzero a.e. on a D2 component;
  jets (Prop 3.1) give it at small lr for smooth phi.
- At c0 or a.e.: a.e. at each fixed k up to the fixed point; at c0 by E1 / E2. Axes: width, fixed k. Adam / sign / Lion on everything: only
  through the first update (T-A, L1); at k >= 2 nothing outside M3a.
- Stays stated: persistence after the fixed point; every cell where the member is open (O1, O2); the alignment of members not in the class.
- Proposed rewording: "the alignment training builds is built by the first update at each of the steps up to onset's fixed point, in the
  width limit, for generic base constants; persistence beyond the fixed point is stated". Content change: the width-growth hedge becomes
  a defined, generic, finite-step claim; the engine loses nothing proved and the duration axis is made explicit as the open part.
- Round-2 O1/O2 results: [lead to fill]

Summary of status words: none of the six is "discharged". Each is reduced to a per-(parameter, step) nonvanishing certificate at fixed
(k, B, P, V, L) in the proved class (a.e., or at c0 by E1/E2); P3-upper, P4-upper hold at fixed counts by Cauchy–Schwarz / finite moments;
P5's sign is not proved (a weaker premise replaces its use); P6's persistence is not touched.

## 10. Not done / open

1. Constants and radii (R, M) for composite scalars (§5 OPEN); would enable 6.1(b), 5.4, and (C, m) of 5.3 in the engine.
2. Remainder modulus for Price jets (§3 OPEN); would link jets to c0 and to a certified t1.
3. Cost bounds beyond affine kinks; the chain length J (W8 §4.1, §4.3).
4. Whether the engine class contains the N' of Thm 6.1(a); not needed for (b), which is the class-specific route.
5. Whether D1 is decidable for the engine's non-polynomial primitives (§4 OPEN); decidable F-test only for polynomial / piecewise affine.
6. I did not read W1 (Thm A constants), P450, P452 or T3 directly: their statements are used as RESULT / W8 quote them.

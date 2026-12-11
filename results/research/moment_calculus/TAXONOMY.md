# Census taxonomy (fixed; every claim gets exactly one primary KIND, optionally secondary kinds)

G1 POLY-GAUSS   exact polynomial moment of (jointly) Gaussian variables with explicit covariance (Isserlis/Wick), incl. chi^2 / sums of
               squares of iid Gaussians, E z^2 = v, E z^4 = 3v^2, E|z|^3 closed form counts as G2.
G2 NONLIN-GAUSS closed-form Gaussian expectation of a nonlinearity at one Gaussian (relu/abs/leaky: half-line moments; erf/gelu;
               sign; truncated moments; positively homogeneous f: E f(cz)^2 = c^2 E f(z)^2), possibly with a symbolic constant.
G3 PAIR-GAUSS   expectation of f(X)g(Y) for correlated Gaussians (arc-cosine / arcsine / orthant kernels, Mehler/Hermite, Price).
G4 STEIN        Gaussian integration by parts / Stein / Price identity (E[z f(z)] = v E f'(z), its multivariate forms).
G5 GAUSS-STRUCT Gaussian structural facts: conditioning, rotation invariance, independence of orthogonal projections, law of a
               linear map of a Gaussian, sphere/Iso laws.
N1 NUMERIC      a constant certified by interval arithmetic / quadrature / rational bounds (non-closed form), incl. float bridges of
               a constant.
D1 DIST-FREE    moment inequality or identity valid for ARBITRARY laws under moment/independence hypotheses (Cauchy-Schwarz,
               Jensen, Hölder, Paley-Zygmund, Minkowski, non-cancellation of sums with nonnegative cross terms, variance of
               independent sums, E[XY]=E[X]E[Y] factorisation, symmetric-law statements).
P1 POINTWISE    deterministic pointwise (in)equality of executed ops (homogeneity, |f(z)|<=|z|, Lipschitz constants, derivative
               formulas, algebraic identities over reals / finite vectors / matrices) with no probability.
A1 ASYMPTOTIC   limit statement: Tendsto / CLT / LLN / convergence in distribution / O(.) in a growing axis (width, depth, time);
               uniformity over a growing axis (compute_not_prove's (U)).
R1 RECURSION    optimizer / dynamics / recurrence / SDE step statements (time-calculus territory), incl. Adam/Muon/sign updates.
S1 META         soundness of engine machinery: abstract interpretation, certificate checkers, program semantics, float/rounding
               bridges of ops, solver/LP facts, rule-check claims, witness graphs.
X1 OTHER        none of the above (say what).

For each claim also give MOMENT_DECIDABLE in {YES, PART, NO}: YES = the whole Lean statement is (or is a direct universal
closure of) an equality/inequality between expectations of explicit functions of Gaussians/explicit laws with explicit
parameters that a fixed decision procedure (Wick, half-line moment table, Stein rewriting, pair kernels, certified
quadrature, or sign-pattern for distribution-free algebraic consequences) could decide; PART = a conjunct is; NO otherwise.
And PROCEDURE = the smallest procedure that would decide the decidable part (one of: WICK, HALFLINE, STEIN, PAIRKERNEL,
QUAD, DISTFREE-SOS (a fixed inequality schema over moments), POINTWISE-RCF (pointwise real algebra / intervals), none).

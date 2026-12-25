# F200-G43: referee of "criterion-free coefficients" and the stage-dual sign test (C2)

Master bbf02df. Check: `python fleet/G43/check.py` (pure Python, exact Fractions, Fourier-Motzkin; prints
`all checks passed`). The engine was not run (no highspy on this VM); the LPs are hand models of its stage structure
(`solve._lexicographic_solve`, `desiderata.enforce`), not engine output. The claim is not in the repo, so C2 is my
reading of it, stated in section 2.

## Verdicts

| Claim | Verdict |
|---|---|
| T. Greatest element => every monotone criterion selects it | **True with two corrections** (strict monotonicity; the coordinates must be all those the criterion reads) |
| T'. Greatest element of a *subset* K of the coefficients => K criterion-free | **False** (E1) |
| C2a. All stage lam >= 0 => greatest element (one polyhedron) | **True** (proof below) |
| C2b. Per coefficient, lam^k = 0 => criterion-free | **False** (E1, E4, E4b, E5); it proves only v_k = max over S |
| C2c. lam^k >= 0 => free given upstream-first | **False as a selection claim** (E4b); only an upper bound given the earlier values |
| C2d. Some lam^k_j < 0 => order-dependent | **Not a proof** (E2: the sign depends on which optimal dual the solver returns; E6: a relaxation artefact) |
| Disjunctive desiderata | T survives; C2 on the winning leaf's duals is **unsound** (E3) |
| Depth tying | T survives; C2 per coefficient is **unsound** (E4, E4b) |
| Exchanges through bound variables | False "order-dependent" over the relaxed set (E6, safe side); a "criterion-free" value that is not the shipped one at an exchange midpoint (E7) |

## 1. The theorem (derived independently)

S = feasible set (any set: a polyhedron or the desiderata's union), J = the coordinates the criterion reads, f strictly
monotone on J (x <= x' componentwise on J and x_J != x'_J imply f(x) < f(x')). Every priority order and every
positive weighted sum is strictly monotone.

**T.** If pi_J(S) has a greatest element g, every maximiser of f over S has x_J = g. Proof: a point with x_J = g
exists and strictly beats any x with x_J != g, since x_J <= g. No convexity is used.

Corrections needed:
- *Strict.* A weakly monotone criterion selects other points too: on {a <= 1, b <= 2}, min(a, b) is maximal at (1, 1)
  and (1, 2).
- *All of J.* For K a proper subset of J, a greatest element of pi_K(S) is not enough (E1: a <= 1, b <= 1,
  a + b <= 1; pi_a has greatest element 1, b-first selects a = 0).

**Per-coefficient version (exact).** K is criterion-free iff pi_K(S) has a greatest element g_K and every x in S is
dominated on J \ K by some x' in S with x'_K = g_K. If: move any maximiser to x', which is no worse, and strictly
better unless x_K = g_K. Only if: for a point x that is not so dominated, f = M [z_J >= x_J] + eps sum arctan z_j is
strictly monotone and its maximisers have z_K != g_K. On a polyhedron this is a containment of two projections (LPs,
`check.fibre_free`), not a sign.

## 2. The sign test

Stage k maximises x_k with the earlier objectives fixed at v. Its dual (y >= 0, y.A = e_k off the fixed columns; the
engine's `Certificate.steps`) gives, on all of S, x_k <= y.b + sum_{j<k} lam_j x_j with lam_j = -(y.A)_j. C2 as
refereed: lam^k = 0 criterion-free; lam^k >= 0 free given upstream-first; some lam^k_j < 0 order-dependent.

**C2a, true.** If every stage has lam >= 0, induction on k gives x_k <= y.b + sum lam_j v_j = v_k on all of S, so the
engine's point is the greatest element of pi_J(S) and T applies to every coefficient at once. Per coefficient the
same induction over k's ancestors (the closure of lam's support) gives only v_k = max_S x_k.

**What breaks** (all exact, in `check.py`):
- E1, E4: lam^k = 0 says nothing about later stages that trade against k. E4 is the depth trade
  (m + 1/2 <= 0, m + u + 1 <= 0, u <= 0): m is "criterion-free" at -1/2, u-first gives m = -1 (alpha 1/2 vs 1).
- E4b (tie a = b, b + c <= 2): a "criterion-free", b "free given upstream-first", c "order-dependent"; the order
  (c, a, b), which still has a before b, gives a = b = -3. The tie carries the trade upstream.
- E5 (a <= 1, a <= b, b <= 1, b + c <= 2, c <= 5): the row a <= b is in no stage dual, so a stays clean even if a
  negative lam flags both of its ends and the flags are closed transitively; c-first gives a = -3. E5b drops that row:
  a's duals are identical and a is then truly criterion-free. No test reading only the stage duals separates them.
- E2 (a <= 1, b <= 1, a + b <= 2): stage b has two optimal duals, lam = {} and lam_a = -1; the point is the greatest
  element. A negative sign is evidence only if no optimal dual has lam >= 0, which is an LP
  (max x_k over S with x_j <= v_j equals v_k), not a read of the stored dual.
- E3 (a, b <= 2; a <= 0 or b <= 0): the winning leaf (b <= 0) has all lam = 0, the other leaf holds (0, 2). The duals
  bound the leaf, not the union. Sound only where no split happened (the root is a superset of S), or with the bound
  proved on every leaf (as `uniqueness.Space.prove` does). E3b: a union with a greatest element behaves as T says.
- E6 (a <= t <= 1, a + b - t <= 1, b <= 3; t a bound variable read from below): over the LP set a and b trade
  (unique dual, lam = -1); over the exact set (t = a) the point is the greatest element and the trade's witness is not
  exact. "Order-dependent" here is an artefact of the relaxation; "criterion-free" proved over S does carry over to
  the exact set whenever the engine's point is exact (S contains it).
- E7 (a, b <= 1, a + b <= t <= 0): the walk order's duals call a criterion-free at 1; the orders give (1, -1) and
  (-1, 1), and per the `solve.py` module docstring the engine ships their mean (0, 0), which no order's stage duals
  describe. Not run on the engine.

## 3. What is sound to ship

1. Global: every objective's maximum over S (each leaf) is attained jointly at the engine's point => all coefficients
   criterion-free for strictly monotone criteria. This is `uniqueness`'s "determined" for all objectives at once.
2. Per coefficient: "at its unconditional maximum over S" (no criterion gives more; any criterion ranking it first
   gives it) is what a clean dual proves. "Criterion-free" needs the domination condition of section 1.
3. "Order-dependent" needs a second exact feasible point (a witness), as `uniqueness.Tradeoff` already has.

Side observation (no edit made): `uniqueness.py`'s docstring says of a determined objective that "no priority order
can give it a different value". E5 contradicts that wording: a is at its maximum over S and the order (c, b, a) gives
-3. True is "no order gives it a larger value".

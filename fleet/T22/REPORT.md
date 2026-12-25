F200-T22 | DONE | A sum of backward contributions is provably attained from draw facts when a maximal part passes a once-read fresh Gaussian draw (exact identity, no independence premise); tied or shared draws refuse.

# F200-T22: when gradient independence of summed contributions follows from graph structure

Base: master bbf02df. No engine, test or doc edits. The engine was not run (no verified core on this VM), so the
sites this rule would discharge are not enumerated: see "Not done".

## The premise

`consumer-sum noncancellation` (`assumptions.consumer_sum_noncancellation`, stated by `solve._state_consumer_sums`,
solve.py:4980): a tensor's gradient sums its consumers' contributions and is read at the largest. Goldens
(`tests/golden/derivation`): 175 cases in 32 of 38 files (9 replica files, 9 cases). Its structural witness today
(solve.py:5014 `witness`, "fresh") needs every part but one to be a consumer op carrying its own flip-source weight,
and still charges `random backward independence` (solve.py:5033), because `claims.FRESH_WEIGHT_CONDITIONING_SUM`
takes the incoming gradients g_i as independent of the weights. That independence is false in general (below), so
the witness moves the premise instead of discharging it. Related stated readings on the same sums: `summed backward
noncancellation`, `random backward independence` (205 and 197 cases, 36 files).

## Derivation

Draw W in R^{m x n}, i.i.d. N(0, s^2), read in the pass only as u = W X (X: n x Q, its Q inputs, Q < n, chosen
without W; adaptively chosen columns are allowed). Gaussian conditioning: given (X, u), W = u X^+ + W' P, with
P = I - X X^+ and W' an independent copy. Let F be the sigma-field of every atom but W' P. Every forward value and
every backward vector that does not pass W^T is F-measurable. A contribution through W to a tensor t upstream of X,
B = M W^T g (M: the F-measurable Jacobian from t to X, g = dL/du), splits exactly:

    B = C + N,   C = M X^{+T} u^T g  (coherent, the "Z-dot" part, F-measurable),
                 N = M P W'^T g,     E[N | F] = 0,   E[|N|^2 | F] = s^2 |g|^2 tr(M P M^T).

For parts through distinct such draws the N_i are conditionally independent and centred, so with A the sum of all
other (F-measurable) parts

    E|A + sum_i B_i|^2 = E|A + sum_i C_i|^2 + sum_i s_i^2 E[|g_i|^2 tr(M_i P_i M_i^T)]
                      >= sum_i (1 - Q_i / n_i) * CLT_i          (M_i = I; in general tr(M P M^T) >= |M|_F^2 - Q |M|_op^2).

No independence of g and W is used: g may depend on u arbitrarily. Full independence fails (C is correlated with A:
check, `zdot.skip` z = +178), but it lives in C only, which cannot remove N.

## Decision rule (draw facts of the certificate)

For the parts of a summed gradient, name each part's first drawn weight on its path from t. A part is *innovating* if
1. the draw is an i.i.d. centred Gaussian init (not zero, constant, pretrained): `Gaussian init draws`, `Facts.draws`;
2. one op reads it in the pass, in one orientation (not tied, depth-tied or transposed elsewhere), and no other part
   of the sum passes it (`fresh_use`, `InitStructure.flip_sources`, plus a path-disjointness read of `Facts.atoms`);
3. t is not computed from it (`Facts.independent(t, draw)`), t not grown;
4. Q < fan-in with Q / n bounded away from 1 (`backward_scale.budgets`' query count);
5. the path Jacobian M before the draw keeps tr(M P M^T) at its Frobenius order (identity, a norm's Jacobian; else stated).

The sum is attained iff, on every scaling axis, its read (the largest part) is met by an innovating part. Then
neither `consumer-sum noncancellation` nor the sum's `random backward independence` is needed at init.

It cannot follow where: two parts pass one draw or one use (N_1 + N_2 = (M_1 + M_2) P W'^T g cancels when the forward
Jacobians do: the control); a depth-tied or tied-embedding draw (uses > 1: the innovations of its uses share W');
Q >= n; non-Gaussian draws (only the flip argument, which needs g independent of W); training scale (W is no longer a
draw independent of X); the only maximal part is a skip (C can cancel it only up to the fan ratio, undecided here).

## Check

`python fleet/T22/check_gradient_independence.py` (numpy, 9 s, n = 24, 40,000 draws, band |z| < 5): the identity holds
at Q = 1 and 3 (z = +0.77, -0.38); planted fault, n in place of n - Q, rejected (z = -14.8, -80.1); innovations
orthogonal (|z| < 1.3). Negative control: tied W with opposed readouts, the rule certifies nothing and
E|B_1 + B_2|^2 = 0 against an uncertified bound of 28.6. Output ends `PASS`.

## Claim statement

`fresh_gaussian_innovation_sum`: on (Omega, mu) x prod_i weightLaw(m_i, n_i), with X_i, M_i, A measurable in omega
and g_i measurable in (omega, (W_j X_j)_j), all products in L^2, rank X_i = Q_i < n_i:
E|A + sum_i M_i W_i^T g_i|^2 >= sum_i s_i^2 E[|g_i|^2 tr(M_i P_i M_i^T)]. It replaces
`FRESH_WEIGHT_CONDITIONING_SUM`'s hypothesis "g_i a function of omega only".

## Code location and premise discharged

`solve._state_consumer_sums.witness` (solve.py:5014): the "fresh" branch becomes this rule (first draw on the path, not
the consumer's own parameter; maximal parts innovating, not all but one), decided in the verified core from the
certificate's draw lines; `charge(RANDOM_BACKWARD_INDEPENDENCE, fresh)` (solve.py:5033) goes. Discharged at init:
`consumer-sum noncancellation` at those sums, and the lower half of `random backward independence` for them.

## Not done

- Sites and counts the rule discharges: needs the engine with the core. Pre-norm streams (consumers: add, norm) fail
  today's witness because the norm carries no weight; rule 5 with a norm Jacobian is the case to measure first.
- The claim is on paper and Monte Carlo only: no Lean, no referee.
- The task's "36 release, ~530 zoo" counts were not reproduced; the counts above are from the goldens.

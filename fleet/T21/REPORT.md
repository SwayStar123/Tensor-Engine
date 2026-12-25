# F200-T21: joint maximal init of a crossed fan as a parametric LP

Master `bbf02df`. No engine, test or doc edits. Check: `PYTHONPATH=. python fleet/T21/check_crossed_fan_init.py`
(exact rationals, 12 passed, 0 failed; 10 passed with the engine comparison skipped when `tensor_engine` is not importable).

## Claim

Write every size as a monomial in the axes and take a ray of rates w >= 0 (axis k grows as n^(w_k)). In exponents the
init problem on that ray is

    V(w) = max c.x  s.t.  A x <= B w

with the rates on the right-hand side only. For one init with spectral uses u (fan-in a_u, fan-out b_u, multiplier
f_u, all linear in w) the rows are `sigma <= -a_u/2 - f_u` and `sigma <= b_u/2 - a_u - f_u`, the bound
`solve._crossed_init_held` builds.

1. **Joint optimum.** V(w) = min over dual vertices y (y >= 0, A^T y = c) of y.Bw: concave, positively homogeneous,
   piecewise linear. For one init it is the min of its rows' linear forms.
2. **The product is stable and never larger.** The feasible set in (x, w) is a convex cone, so the per-axis product
   P(w) = sum_k w_k V(e_k) is feasible, and V(w) >= P(w).
3. **Exactness.** V(w) = P(w) iff one dual vertex (one set of binding rows with its weights) is optimal on every axis
   in the support of w. Otherwise the gap is min_y sum_k w_k (y.Be_k - V(e_k)) > 0.
4. **One use.** With g = fan_out / fan_in (exponents), gap(w) = min(sum_k w_k g_k^+, sum_k w_k g_k^-) / 2: positive iff
   g grows on one axis of the ray and shrinks on another. That is exactly `solve._crosses`.
5. **Several uses.** The criterion is on the rows together: two uses, neither crossed alone, cross jointly when a
   different one binds on each axis (also via different multipliers).
6. **Only the whole vector is a product.** A joint init with another rule left at its per-axis product is infeasible
   exactly where the gap is positive; the other rules must be re-solved at the joint init.
7. **Convexity is needed.** Under a row that is a max of pieces on the bounding side, (2) fails: the product can
   exceed the bound.

## What the check shows

| check | result |
|---|---|
| hourglass `merge` (fan-in outer, fan-out inner) | joint `min(inner^1/2 outer^-1, outer^-1/2)`, product `outer^-1`, gap `min(inner, outer)^1/2` |
| width x heads / width x experts shapes | uncrossed gap 0; crossed gap 1/2 on the diagonal; formula (4) on every sampled ray |
| two uses, neither crossed alone | gap 1/2 on the diagonal |
| 600 seeded random coupled LPs (1-3 variables, 2-3 axes) | strong duality, (2) and (3) on every sampled ray; 161 exact, 439 with a gap |
| lr row `mu + sigma <= -fan_in` | (6) on every sampled ray |
| controls | uncrossed fan: no gap; planted "product exact for merge": rejected; non-convex row: product exceeds the bound |
| engine | `_crossed_fans` / `_crosses` flag exactly the hourglass uses with an LP gap; the golden's floated inits for `merge` and `split` equal V |

## Code location (`tensor_engine/solve.py`)

- `_crossed_fans` (6987), `_built_fans`, `_crosses`: the per-use test of (4).
- `_derive_with`: `floating` (6582) picks the inits solved on joint rays; `pins` (6592) holds the rest at products.
- `_crossed_init_held` (5642): the `NotMaximal` "held" row; its "by at most bound - sigma" is the gap of (3), and its
  `NotDerived` branch is (7).
- `_float_held` (7473), `_held_outcome` (5554): the held inits floated over the cone.
- Statements: `assumptions.py` 581-620 (`CROSSED_FAN_INITS`, `PER_AXIS_PRODUCT_KEPT`, `Checked.HELD`).

## Consequences for the engine (not implemented)

- A held crossed init's exact joint value under its own rows is the closed form of (1); the gap of (4) could replace
  "by at most". Other binding rows can still hold it lower, as the message says.
- (3) is a decidable exactness test: a held rule is certified maximal on the cone iff one dual certificate is optimal
  on every axis, which per-axis dual certificates already supply.
- `_crossed_fans` tests each use alone; (5) says a multi-use init can cross with no use flagged. Such inits fall to
  the held-init path (`_float_held`), so this costs maximality reporting, not stability.

## Limits

- No derivation was run here: the verified core is not built in this session, and `derive_for` on the hourglass
  refuses without it. The engine tie is `_crossed_fans`, `_built_fans`, `_crosses` and the checked-in golden.
- The two-use instance of (5) is in exponents only, not a traced graph; whether a real tied weight reaches it is open.
- (2)-(3) are for the first objective. A later lexicographic stage reads V(w), which is not linear in w, so its value
  need not be concave; (6) is the one instance checked.
- Rays are sampled on an integer grid up to 3; the statements are proved by the duality argument above, not in Lean.

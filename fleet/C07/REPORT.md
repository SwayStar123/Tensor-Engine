# F200-C07 — eps-dominated branch of a floored divisor: rows and crossover location

Status: derivation + numpy check (`fleet/C07/check_eps_dominated.py`, passes). No engine edit, no engine run
(bare VM, no torch): statements about the goldens are read from `tests/golden/derivation/*.txt` and the source.

## Prior work found

- The four rows already ship as the floor-bound branch: `defn/normalise.through_floor` adds the divisor's root to
  the forward, change, pull and L2 shift when `primitives.base.floor_bound(op)`; `claims/norm.py` states it as the
  upper bound m/(m+eps) <= m/eps, attainment stated per op (`assumptions.floor_attained`).
- The location ships as `solve._eps_crossovers` / `_meets`: r* = (eps/m0)^(1/order), only where the base moment is
  derived on the conservative side. `cl-ref-crossover-demo{,-2,-3}` are referee reports of finite-width
  (non-eps) crossovers; no `pro_answers` branch exists on the remote. O25's "next" items are open.
- So the gap is not the rows' exponents. It is (a) their attainment (upper bound only), (b) that past a crossover
  the fields are dropped and not re-read on the other branch, (c) base moments not derived (`UNIT`), e.g.
  `attnres.txt`: "ln_attn0 forward: exponent -2 along depth holds below unknown ... base value read at 1".

## Derivation

Floored divisor: y = g x / d(m), m = mean_j x_j^2 (centred norms: x -> Px first, P exact on both branches),
d nondecreasing, floor f = d(0). Write kappa(m) = dlog d / dlog sqrt(m) (the radial elasticity) and
rho = 1 - kappa. On m <= eps let d in [d_lo, d_hi], kappa <= kappa_max.

| floor | d(m) | d_lo, d_hi on m <= eps | kappa_max |
|---|---|---|---|
| added (RMSNorm/LayerNorm) | sqrt(m+eps) | sqrt(eps), sqrt(2 eps) | 1/2 (kappa = m/(m+eps)) |
| clamp | max(sqrt m, sqrt eps) | sqrt(eps), sqrt(eps) | 0 |
| outer | sqrt(m) + sqrt(eps) | sqrt(eps), 2 sqrt(eps) | 1/2 |

1. **Jacobian (exact).** dy/dx = (g/d)(I - kappa x^ x^T): symmetric, eigenvalues g/d (tangential, n-1 times) and
   g rho/d (radial). On m <= eps every singular value lies in g[(1-kappa_max)/d_hi, 1/d_lo]
   (added floor: g/sqrt(eps) * [1/(2 sqrt 2), 1]).
2. **Forward (exact, per row).** rms(y) = g rms(x)/d in g rms(x) [1/d_hi, 1/d_lo]. Exponent gain + x: the shipped
   reading, now two-sided, so the output side of `floor_attained` is derived for rows with m <= eps.
   For every m (exact): rms(y)/g in [1/sqrt 2, 1] * min(1, sqrt(m/eps)) (added floor) — one envelope across the
   crossover, no undetermined side for the norm's own forward row.
3. **Change (exact).** For x, x' with the segment in the ball m <= eps (convex), by the mean-value integral of a
   symmetric positive definite J: |y'-y| in g |x'-x| [(1-kappa_max)/d_hi, 1/d_lo]. Exponent gain + dx, for every
   direction: no saturation and no radial-share premise (`BOUNDED_RADIAL_SHARE` is not needed on this branch).
   Upper bound g|dx|/f holds globally (exact). Lower bound refused once m(x') > eps (stated: the change keeps
   the row below its floor — training-time, as `floor_attained.remainder`).
4. **Backward (exact).** dL/dx = J^T (dL/dy), same bracket: exponent grad_y + gain (eps-free: grad_y + gain - x).
5. **Gain gradient (exact entrywise).** dL/dg_i = (dL/dy_i) x_i / d, |.| in |dL/dy_i||x_i| [1/d_hi, 1/d_lo]:
   exponent grad_y + x per entry; summing over rows keeps the existing alignment assumption (stated, unchanged).
6. **No scale symmetry (exact).** x . dy/dx = rho y with rho >= 1/2: the SCALE invariance is absent, as
   `norm.py:397` already reads.
7. **Row vs mean (model).** 1-6 are per row. The engine compares the mean moment E m to eps (`floor_branch`);
   E m <= eps gives rows only by a row bound (`measurable.Rows` / stated), not by this derivation.

### Locating the crossover along depth (or any axis)

- **Model:** m(r) = m0 r^order from the base build, order = the eps moment's exponent the derivation already
  reads (`eps_moment`), valid where upstream readings hold (`_inside`). **Exact given the model:**
  r* = (eps/m0)^(1/order).
- With only m0 in [lo, hi]: band [(eps/lo)^(1/order), (eps/hi)^(1/order)] (sorted). Base branch certain before
  it, far branch certain after it; inside, by item 2's envelope the two readings differ by at most
  (hi/lo)^(1/2) * sqrt 2 in constant, not in exponent on either side.
- For a stream / depth read: m0 is the read's base moment. A convex mix sum_j a_j v_j (softmax depth read) has
  m <= max_j m_j (exact, convexity) and, for centred pairwise-uncorrelated sources (model at init),
  E m = sum_j a_j^2 m_j >= min_j m_j / k (exact given the model, Cauchy-Schwarz; = mean_j m_j / k at uniform
  weights). That two-sided `Base` is what `attnres`'s `read_*` and the Kimi granularity rows lack.
- **Stated:** base constants at 1 (`UNIT_CROSSOVER_CONSTANT`), unchanged.
- **Not derived here:** attnres's order -2 along depth (the toy mix gives -1); I did not trace why the engine
  reads L^-1 for the read's RMS, nor run the engine. The 37,000-cell figure is the task's; I only counted
  17,920 underived lines in `attnres.txt`, 5,280 per Kimi replica.

## Check (numpy, `python fleet/C07/check_eps_dominated.py`)

- Rows: 40 random rows x 3 floor kinds, m from 1e-6 eps to eps: forward ratio, all Jacobian singular values,
  finite change inside the ball, entrywise gain gradient, rho >= 1/2 — all inside the brackets.
- **Negative control:** m = 1e4 eps: `rows` refuses, and must: min singular value is 2.8e-6 (added), 9e-14
  (clamp), 3.9e-4 (outer) of the bracket's lower end.
- Location: uniform mean of k = 5r independent sources, eps 1e-5: moment slope -0.991 (model -1), crossover
  predicted 60x, measured 59.9x; output/envelope in [0.719, 0.991] over r = 1..2048; far-side output slope
  -0.46 (limit -1/2, still approaching). `locate` refuses order 0 and a one-sided base moment.
- Not checked: centred/L2 norms, non-uniform gains, any engine code path.

## Claim (tensor_engine/claims form, for `claims/norm.py`)

```python
FLOORED_DIVISOR_BELOW_FLOOR = Claim(
    name="floored_divisor_below_floor",
    bounds=Bounds.EXACT,
    used_by="rules.forward / rules.delta / rules.backward / gain gradient (norm: floor-bound branch, through_floor)",
    statement=("RMSNorm as executed (`Ops.rmsnormGain`, x_i / sqrt(ms + eps) * g, uniform gain g, eps > 0) at an "
               "input with ms <= eps: its Jacobian is (g / sqrt(ms + eps)) (I - (ms / (ms + eps)) x^ x^T), "
               "symmetric with every eigenvalue in g / sqrt(eps) * [1 / (2 sqrt 2), 1]. Hence rms(out) and, for "
               "x, x' both with ms <= eps, |out' - out| / |x' - x|, and |J^T v| / |v|, lie in that interval "
               "(forward: [1 / sqrt 2, 1]); d out_i / d g_i = x_i / sqrt(ms + eps). Deterministic. Exponents: "
               "forward gain + x, change gain + dx, backward g + gain, gain gradient g + x; two-sided, so the "
               "floor-bound branch is attained on such rows with no radial-share premise."),
    terms=((("gain", F(1)), ("x", F(1))),),
    lean_identity="""
∀ (n : ℕ) (eps g : ℝ) (x : Fin n → ℝ), 0 < eps → Ops.meanSquare n x ≤ eps →
  g ^ 2 * (Ops.meanSquare n x / (2 * eps)) ≤ Ops.meanSquare n (Ops.rmsnormGain eps (fun _ => g) x) ∧
    Ops.meanSquare n (Ops.rmsnormGain eps (fun _ => g) x) ≤ g ^ 2 * (Ops.meanSquare n x / eps)
""",
)
```

(The Jacobian-eigenvalue part needs its own `lean_identity`; the forward part above follows from the proved
`rms_norm_output` identity in one step.)

## Where it goes, what it replaces

1. `claims/norm.py`: the claim above; `defn/normalise.through_floor` cites it. `floor_premises(op, d, "output")`
   and the gradient side become `Decided(DERIVED)` on rows with m <= eps, replacing the stated
   `floor_attained` init premise there; `BOUNDED_RADIAL_SHARE` dropped from `normalise`'s stated when
   `FLOOR_BOUND`.
2. `solve.py` (O25 "self-consistent piecewise selection"): re-read with `floor_bound` forced per divisor,
   each branch's region (`_validity`) as its condition; `parameterization._past` then emits the far branch's
   `Rule` fields instead of `PastCrossover` "undetermined past crossover ... eps-dominated branch". Replaces
   that refusal where the far solve is consistent; the refusal stays where it is not.
3. `Primitive.base_value` for convex mixes (two-sided `Base` above): replaces "an underived ratio" by a band
   in `_eps_crossovers.record` (today a one-sided or `UNIT` base gives `None`). Inside the band the fields stay
   undetermined.

Items 2-3 are design sketches, not implemented or tested.

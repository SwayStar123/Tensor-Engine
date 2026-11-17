# O17(d)

Changes are uncommitted. No pytest, Lean, builds, benchmarks, or heavy Python ran locally.
Local checks: Python AST parsing and `git diff --check` only.

## Changes and mathematics

- `tensor_engine/calculus.py:_lifted_crossings`: replace the octave grid and frozen R cutoff with certified reciprocal-ratio boxes over the whole ray. For x = 1/ratio, each lifted meeting is `base_R L(x^e_R/base_R) x^max(e_other-e_R,0) - base_other x^max(e_R-e_other,0) = 0`.
  Subdivision discards only certified strict signs or identities; every other box remains unsafe. The first/last certified stretches end on their safe sides, including when several crossings share an unresolved box.
- `tensor_engine/calculus.py:Transform.lag_enclosure, Orthogonal.lag_enclosure, RankReading.bounds`: require a transform-owned certificate, with no numerical-response fallback. Missing certificates produce unknown crossings; a one-tap history has L = 1 exactly.
- `tensor_engine/lag_enclosure.py:spectral_energy`, `tensor_engine/newton_schulz.py:OrthogonaliserRules`: enclose `A(q) = p(sqrt(q))^2/q` by composing the declared quintic, without expanding its degree-3124 polynomial. Quadratic vertices and quintic critical points bound each iterate; Markov's inequality gives `sup |A'| <= 2 degree(A)^2 sup A / q_max` on `[0,q_max]`.
- `tensor_engine/lag_enclosure.py:_filter_data, polynomial_lag_bounds`: geometric tails give the exact rational filter energy H and weights `w_k = h_k^2/H`. The exact stationary numerator is `sum w_k A(q w_k)`; the partial numerator replaces each head weight by `w_k/(1-epsilon_t)`.
  With `M >= sup A`, `D >= sup |A'|`, the omitted histories differ from their limit by at most `epsilon_t (2M + qD)/A(q)`; the stationary omitted mass is at most `epsilon_t M/A(q)`.
  The divided difference of `w A(qw)`, whose derivative is `A(qw)+qw A'(qw)`, also certifies when every remaining history lies on one side of the stationary limit. For decreasing A and a nonincreasing geometric filter, weighted-prefix ordering proves `1 <= L_t <= L_infinity` directly.
- `tensor_engine/lag_enclosure.py:meeting_boxes, power, sqrt, square, divide, float_bound`: outward Decimal arithmetic encloses rational powers and all candidate meetings. Constant lifts use the monomial solution directly; exact square roots stay exact. Binary64 boundaries and lift constants round in their declared conservative directions.
- `tensor_engine/precision/stagnation.py:SchedulePiece.tail, schedule_tail`: replace opaque callbacks and the 100,000-cell scan with continuous linear/half-cosine arcs. Constant schedules, warmups, and WSD are compositions of these arcs; the existing duration shapes are in `experiments/duration_stats.py:schedule`.
  For `z=(level_value-last)/(first-last)`, the remaining arc time is `duration*z` for linear decay and `duration*(2/pi)*atan2(sqrt(z),sqrt(1-z))` for cosine decay. Endpoint monotonicity excludes every hidden excursion; rational level ratios and direct remaining-time evaluation avoid underflow and cancellation.
- `tensor_engine/precision/stagnation.py:_largest_ratio, stall_ratio, stagnation`: binary search the ordered positive binary64 encodings until adjacent, including subnormals and discontinuous CDFs. The constant-step predicate compares exact rational step magnitudes; an unattainable positive threshold yields no scale crossing.
- `tensor_engine/precision/stagnation.py:unchanged_fraction`: sum exact rational grid-cell boundaries, including the truncated top binade, with positive terms and `fsum`. Each cell mass is an erf difference, or an erfc difference in the tail; powers of two average the two directional half-spacings. No ratio/time scan is involved.

## Exactness limits

- Meeting boxes certify coverage, not unique multiplicity. Even arbitrarily close crossings cannot create a falsely accepted stretch: the entire unresolved box is excluded. Exhausting Decimal precision raises rather than returning an uncertified answer.
- Arbitrary callable schedules or lag responses cannot be certified from finitely many point queries: a continuous bump supported between those points agrees at every query while changing the final tail or adding two crossings. Explicit monotone schedule arcs and interval certificates replace those interfaces.
- Exact real roots cannot generally be returned as binary64 values: a monomial meeting can already be sqrt(2), whose irrationality follows by the usual numerator/denominator parity contradiction. The returned rank boundaries therefore use certified conservative rounding; schedule inverses are closed forms evaluated in floating point.
- The exact polar map with a nonzero infinite geometric history has L_t = t, hence no finite stationary upper lift. Its finite stationary certificate is unavailable for that mathematical reason, rather than a convergence timeout. A one-tap polar history is certified exactly.
- `lag_bounds` and `lag_count` remain numerical diagnostics at their documented tolerance; rank certification never calls them. Gaussian erf/erfc evaluations use the standard library; the grid sum and schedule inverses are exact analytic formulas, not claims of correctly rounded transcendental library functions.

## Cloud verification

Run on the pushed branch, in the cloud:

```text
python -m pytest -n 4 --dist loadfile tests/test_o17_soundness.py tests/test_precision_stagnation.py tests/test_rank_reading.py tests/test_lag_count.py tests/test_rank_regime_measured.py
python -m pytest -n 4 --dist loadfile
```

`tests/test_o17_soundness.py` includes exact crossings at 100/81 and 100/79 inside one old grid step, a schedule excursion wholly inside the last old scan cell, exact geometric-moment identities, and 100-digit mpmath references with negative controls.
`tests/test_rank_reading.py` replaces the frozen-lift expectation with an 80-digit stationary-history root; existing tolerances were not loosened.
Cloud execution time of the new certificate path is unverified. Do not regenerate `tests/golden/execution.txt` or edit `docs/formalization_map.md`.

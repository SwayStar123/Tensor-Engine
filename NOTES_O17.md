# O17(e): exact validation nulls

- `tensor_engine/validate.py:collision_p_value`: exact `Fraction` occupancy tail; removed `draws`, `NULL_DRAWS`, `_p_value` and the batched Monte Carlo collision helper.
- `tensor_engine/validate.py:coherence_p_value`: exact integer sign-flip DP and convolution, including ties; no seeded null draws.
- `tensor_engine/validate.py:uniform_ids`: exact occupancy calibration and rational display; the sample-size message counts every axis.
- `tensor_engine/validate.py:use_sum_noncancellation`: resource refusals become unmeasured; updated method documentation and callers.
- `tests/test_uniform_ids.py`, `tests/test_use_sum_noncancellation.py`: exhaustive rational references, exact null calibration, alternatives, tie/rounding negative controls and refusal coverage.

For collisions C = sum_i choose(n_i, 2), let A(z,w) = sum_m z^m w^choose(m,2)/m! and F = A^size.
The identity A F' = size A' F gives integer assignment counts f[n,c] = sum_m (size choose(n-1,m-1) - choose(n-1,m)) f[n-m,c-choose(m,2)].
Truncate at c < C_obs, then p = (size^n - sum_c f[n,c])/size^n; for all-equal ids, p = size^(1-n).

For coherence, s'Gs - tr(G) = sum_{i<j}(G_ij+G_ji)s_i s_j; the trace and normalization are invariant.
Binary floats are exact dyadics: multiply by a common power-of-two denominator, then DP over the energy and signed prefix pairings with remaining units.
Fix the first sign of each example by global sign symmetry, convolve example distributions and count energies >= the observed energy.

Inclusive tails are calibrated: the outcomes whose upper tail is <= alpha form an upper set with total mass <= alpha.
Tests enumerate every uniform-id outcome or every sign assignment, compare against independent exact counts, and reject deliberately wrong strict or halved tails.

No returned p-value is approximate. `SIGN_NULL_STATES = 65536` caps intermediate states and each convolution's term count; exceeding either raises `UnsupportedMeasurementError`, reported as unmeasured by the check.
Larger cases are mathematically exact but can require exponential explicit support: choose distinct off-diagonal weights 4^k and power-of-four diagonals exceeding their absolute row sums, giving a positive-definite Gram matrix.
Signed base-four digits distinguish every pair-sign pattern, and a complete graph's pair signs determine its unit signs up to a global flip: there are 2^(n-1) distinct energies (already 131072 at n=18, with exactly representable finite binary64 entries).
Thus a fixed-size explicit distribution cannot cover every input; refusal is a resource limit, not a claim that an exact finite answer is impossible.

`tensor_engine/validate.py:fit` and `engine_slope` are unchanged: they summarize executed measurements and predicted envelopes over the same measurement range; neither feeds fitted constants into the engine.

Run in the cloud:

```text
python -m pytest tests/test_uniform_ids.py tests/test_use_sum_noncancellation.py
python -m pytest tests/test_assumption_reach.py tests/test_assumptions.py
```

Local verification: syntax parsing and `git diff --check` only; no tests, builds, benchmarks or engine imports. No commit; protected files unchanged.

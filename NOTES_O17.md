# O17(c): scalar constants

Edits are uncommitted. No pytest, Lean, build, benchmark, or numerical engine run was performed locally.
Local checks: AST parsing, static shard-import resolution, `git diff --check`, and a five-point moment counterexample using scalar arithmetic.

## Changes and mathematics

- `activations.py:Activation`, `claims/act_lower.py:ACT_ABS_MEAN`, `constants.py:act_abs`: declare and read the proved divisor for SiLU/GELU.
  Reflection gives |x s(x)| + |-x s(-x)| = |x|, hence E|activation(rZ)| = r/sqrt(2 pi).
  `formal/TensorEngine/Generated/ActLower.lean` only updates the reader annotation; the generated proposition is unchanged.
- `constants.py:_derivative`, `_derivative_moment`, `_derivative_corr`: differentiate the executable torch definition; integrate exact backward factors between declared kinks.
  No finite-difference step or displaced kink boundaries remain; zero-input moments use the executor's declared derivative.
- `activations.py:Activation.linear_halves`, `constants.py:_halves_corr`: exact half-line kernels, including parametrised leaky ReLU.
  Write f(x)=a x+b|x|: E|Z||Y|=2(sqrt(1-rho²)+rho asin(rho))/pi; derivatives use E sign(Z)sign(Y)=2 asin(rho)/pi.
- `activations.py:Activation.exponential_rate`, `constants.py` Gaussian moments and correlations: declare exp(a x) and use E exp(tZ)=exp(t²/2).
  This avoids underflowed Gaussian densities and overflowing intermediate powers; the correlation is exp(a²r²(rho-1)), and the derivative's kurtosis is exp(4a²r²).
- `constants.py:_hermite_corr`: replace both Cartesian quadrature paths with one-dimensional normalised Hermite coefficients c_n.
  Mehler gives C(rho)=sum c_n² rho^n / E f²; Parseval bounds the remainder by |rho|^N times unresolved energy.
- `scalar_integrals.py:laplace_root`, `gaussian_root`, `gaussian_root_variance`: Gaussian quadratic forms, including singular covariances and noncentral shifts.
  E sqrt(X)=pi^(-1/2) integral_0^infinity (1-L(v²))/v² dv; L(t)=det(I+2t Sigma)^(-1/2) exp(-t mᵀ(I+2t Sigma)^(-1)m). Var sqrt(X)=E X-(E sqrt(X))².
  Homogeneous normalisation before moment formation prevents overflow/underflow of third moments at extreme input scales.
- `step_constants.py:Column.root_mean`, `dense_columns`, `block_rank_one_step`, `expected_l1`, `update_norms.py:PostSecondMoment.first_step`: remove Gamma moment matching and validate every norm-mean read.
  One-use absolute moments and fixed one-hot/constant norms remain exact; missing column roots stay `None` until read, preserving energy-only calculations, and unspecified joint entry or mixing-energy laws raise `DerivationError` when needed.
  Kurtosis exactly one also determines every fixed-count norm: Var(z²)=0 implies z²=E z² almost surely.
- `primitives/lerp.py:Lerp.first_step`: Wick moments and folded-normal absolute moments replace the 48-node rule; the remaining root uses the bounded Laplace integral.
  For A=ma+mb, E m=ma+s²A and E m²=ma²+s²(6ma²+2ma mb)+3s⁴A²; complete the square as m=(s sqrt(A) Z-ma/sqrt(A))²+ma mb/A.
  For f~N(u,s²), E f²=u²+s², E f⁴=u⁴+6u²s²+3s⁴, E|f|=s sqrt(2/pi) exp(-u²/(2s²))+u erf(u/(sqrt(2)s)).
- `precision/range.py:block_fractions`: sum closed-form binade probabilities, including blocks of size one.
  With p=F(m), the per-entry upper event on a binade is [(p-F(T))_+ p^(k-1)] at its endpoints; the lower event is [min(p,F(T)) p^(k-1)].
- `newton_schulz.py:newton_schulz_squared_coefficients`, `lag_series.py:polynomial_lag_count`, `calculus.py:lag_count`: finite geometric sums instead of horizon doubling.
  For q(u)=p(sqrt(u))²=sum d_j u^j, h_0=a, h_k=c mu^k, H=sum h_k², the numerator is sum_j d_j (a^(2j)+c^(2j)mu^(2j)/(1-mu^(2j)))/(R H)^j.
- `calculus.py:Momentum.geometric`, `Orthogonal.lag_polynomial`, `newton_schulz.py:OrthogonaliserRules`: declare the filter and squared-map facts at their source.
  Explicit rational momentum and direction counts preserve rational arithmetic; floating arguments evaluate the same finite expression with Decimal guard digits to absorb polynomial cancellation.
- `calculus.py:lag_bounds`, `newton_schulz.py:newton_schulz_squared_lipschitz`: bound every unvisited partial count, rather than treating one near-stationary value as convergence.
  If |q'|<=D on [0,1/R], |L_t-L_infinity|<=2D sum_(k>=t) h_k²/(R H q(1/R)); interval propagation through the declared polynomial bounds D.

## Error bounds

- Laplace quadrature: g(v)=E integral_0^X exp(-v²u) du has |g''''(v)|<=min(13 E X³,696/v⁶).
  Adaptive Simpson bounds each panel by width⁵ sup|g''''|/2880; the exterior integral lies in [1/V-L(V²)/V,1/V]. Returned root error is at most 2e-13 sqrt(E X).
- Gaussian E X³ uses the exact quadratic-form cumulants: kappa2=2 tr(Sigma²)+4 mᵀSigma m and kappa3=8 tr(Sigma³)+24 mᵀSigma²m.
- Mehler truncation is bounded by 2e-14. SciPy coefficient/normalisation error estimates are propagated and rejected above 1e-11, tighter than the former 1e-6 estimate check.
  These are quadrature estimates, not interval certificates. Simpson and analytic tail bounds concern real arithmetic; floating evaluation/eigendecomposition roundoff is separate.
- E8M0 exterior probability is bounded by F(lower)^k+k erfc(upper/(sqrt(2) rms)); refuse if it exceeds 2e-15. No arbitrary amax bulk cutoff remains.
- Lag stationary summability is algebraic: q(0)=0 and |mu|<1 give geometric sums; a declared nonzero indicator with an infinite active tail diverges. Partial envelopes allow relative 1e-9 exterior uncertainty plus floating evaluation roundoff.

## What cannot be recovered from the current declarations

`Stat` carries moments and correlations, not a complete joint law. The `dense_columns` callers in `gain`, `lerp`, `linear`, `norm` and `shortconv`, and optimizer callers of `block_rank_one_step`, do not supply Gaussian covariances; their multi-coordinate norm requests are reported missing. `expected_l1` also lacks the joint scale-mixture law for multiple random-input uses. A Gaussian's fourth moment cannot establish Gaussianity.

This is non-identifiability, not a missing integration trick: take symmetric entries with magnitudes j=0..4. Probabilities p_j=1/5 and p'_j=1/5+(5,-18,24,-14,3)_j/240 have identical normalisation, E|z|, E z² and E z⁴, but different E sqrt(z_1²+z_2²) for independent coordinates. The difference has a nonzero sqrt(2) coefficient, proportional to sum j (p'_j-p_j)²; the other terms have distinct square-free radicals, so it cannot vanish. The test computes both laws independently at high precision.

For an arbitrary executable accepted by `scalar_moments`, a rigorous coefficient-integral certificate also needs analytic regularity bounds or interval evaluation. Finite point evaluations alone cannot provide it: insert a smooth bump between all sampled points, leaving those evaluations identical while changing the integral. The Mehler tail is rigorous; coefficient integration retains explicitly labelled numerical error estimates.

The default five-step squared polynomial has degree 3125. Exact coefficient expansion and rational stationary fractions can be expensive; runtime and cancellation checks belong in the cloud, and no local performance claim is made.

## Cloud checks

Run `python -m pytest tests/test_o17_constants.py tests/test_constants.py tests/test_claims_step_constants.py tests/test_lag_count.py tests/test_rank_reading.py tests/test_precision_range.py`.
Then run `python -m pytest tests/test_step_constants_1.py tests/test_step_constants_2.py tests/test_step_constants_3.py` and the claims/generated-source checks, followed by the full Python suite. Existing first-step cases relying on moment matching should now encounter the documented missing-law errors and require explicit law declarations, rather than widened numerical acceptance bands.
Neither `tests/golden/execution.txt` nor `docs/formalization_map.md` was edited.

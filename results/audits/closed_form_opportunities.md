# Closed-form opportunities: where the engine samples, fits or integrates numerically (origin/master ccc268b, 2026-12-10)

Scope: `tensor_engine/`, `tests/`, `tools/`, `docs/{todo,findings}.md`, `docs/research/`. Read-only audit; nothing was
run, so every error figure below is quoted from the code or docs, and the two marked UNMEASURED are my estimates.
todo O17 ("Exact, not sampled") already lists part of this; the items it misses are marked NEW. Skipped on purpose:
anything that measures the shipped torch path (conformance seeds, `validate.measure`, plants, `Norm.eps_statistic`,
`tangential_fraction`, the demo TOST simulation), which CLAUDE.md requires to be sampled.

## Ranked summary

| # | Site | Now | Exact route | Rank | Size |
|---|------|-----|-------------|------|------|
| 1 | softmax-of-Gaussian moments (`softmax.row_moments`, `mean_sum_p2`, `feature_softmax.member_moments`, `pool`, `cross_entropy_gradient_ms`) | 20 000 fixed-seed draws; E c^4 24 % off | Gamma identity Z^-L = int t^(L-1) e^(-tZ)/Gamma(L): a 2-D certified integral, N only an exponent | 1 (unit constants of attention, router, pool) | lead-days |
| 2 | activation constants (`constants.py`) for relu, leaky_relu, abs, gelu, relu6, hardsigmoid, hardswish, exp, sin, identity | GL quadrature; 2-D GL for correlations; central differences | closed forms (arc-cosine / arcsine kernels, Price's theorem, Phi / Owen's T at breakpoints) | 1 | small to 2 days |
| 3 | same for tanh, sigmoid, silu, gelu_tanh, bounded_decay | uncertified quadrature (`frontend.py:1284`, `min_width.py:510`) | provably no elementary form: certified quadrature (rational monotone-piece brackets or arb) plus a Mehler series for the correlation map | 1 | lead-days |
| 4 | certificate refusals "no closed form" (`coefficient_certificates.py:1195`, `:1013`, `:1823`) | Unavailable, so the coefficient is uncertified | E abs(p - y) is exactly 2(V-1)/V^2 per logit; the CE mean square has a trivial bracket | 1 (R0) | small (NEW) |
| 5 | norm `predict` mean field and `chi2_mean` | mean field sqrt(ms/(ms+eps)) (2 % off at d = 8, eps = 4); nested quad | E[m^j (m+eps)^-s] under chi^2 = Tricomi U (closed form) | 1 / 2 | small (NEW for predict) |
| 6 | `Act.vanishing_order` | sign changes on a 0.01 grid on [-8, 8] | read the declared facts (strictly monotone, f(0) = 0, f'(0) != 0) | 1 | small (NEW) |
| 7 | `DRAWN_STEP` (Muon / polar / Shampoo spectra, Stein ratio, row / column steps) | one seed-0 draw and its SVD; refused past 2^24 entries | deterministic equivalents: Marchenko-Pastur / product-Wishart S-transform, Silverstein (solver already in `gradient_spectrum.py`) | 2 | lead-days to research |
| 8 | `latent` RQMC (mHC gates) | 8 scramblings x 8-64 groups x 8; 3 % SE policy | exact conditional expectation given the common draw (O17 f); sparse Gauss-Hermite in the latent's few dims | 2 | research |
| 9 | `channel_law.scales` | grid convolution of log-Gamma densities, then 32 Gauss nodes | exact moments of a product of Gammas (Gamma ratios; polygamma cumulants) to Golub-Welsch | 1 / 2 | small (NEW) |
| 10 | `depth_read.key_share` | Monte Carlo with a control variate, up to 2^18 draws | 1/N expansion through Dirichlet / Weingarten moments of unit keys | 2 | lead-days (NEW) |
| 11 | `gamma_root` (Gamma match) | moment-matched Gamma, 7 % high on Gaussians | E sqrt(S) = (1/(2 sqrt(pi))) int (1 - phi(t)^k) t^(-3/2) dt, phi a 1-D Laplace transform | 2 | small |
| 12 | `validate` Monte Carlo nulls | 20 000 draws | collisions: exact occupancy DP; sign flips: exact enumeration for small unit counts | 2 | small |
| 13 | claims tests' "Monte Carlo limit row map" | 3000-5000 particles; detector nulls from MC noise | tensor Gauss-Hermite over the few Gaussian sources | 2 / 4 | lead-days (NEW) |
| 14 | top-k `Visibility.mask` | one seed-0 random selection | expected overlaps are hypergeometric | 1 / 2 | small |
| 15 | dead sampled code: `ORTHOGONAL_HIGHER`, `orthogonal_map`, `step_correlation.MeasuredMap`, `probes.linear_effective_positions` | Monte Carlo tables read only by experiments | delete (O17 g) | 4 | small |

## Rank 1: what a user's coefficient depends on

**1. Softmax moments of i.i.d. Gaussian scores (O17 a).**
- Now: `primitives/softmax.py:365-447`: `softmax_draws` uses 20 000 `default_rng(0)` rows per (gaussian keys, constant
  keys, score RMS, sink); `row_moments` reads mixed moments to degree 4 from them. `RowLaw`'s docstring (`:466`) puts
  E c^4 24 % off at score RMS 3 and `ScoreRows.source` 0.5-0.8 % off; `row_law` and `attend_out` round the score RMS to 3
  decimals to make the cache hit. On the unit-gauge path: `attend.predict` -> `attend_out` (`attend.py:439`),
  `feature_softmax.predict` (`:215-220`, `mean_sum_p2`), `pool.predict` (`pool.py:467-474`). Off it: first-step
  `_slot_kurtoses` (`pool.py:628`), the `_shared_input` Gram (`GRAM_SAMPLES` 20 000, 3 % SE gate, `:71`, `:741`),
  `member_moments` / `pair_moments` (`feature_softmax.py:401-465`), `constants.cross_entropy_gradient_ms` (`:357`).
  Cost O(samples x keys) per row composition; a causal mask has one composition per query length.
- Exact route: p_i = e^(s_i)/Z, so prod p_i^(l_i) c^e = e^(sum l_i s_i) Z^-L with
  Z^-L = Gamma(L)^-1 int_0^inf t^(L-1) e^(-tZ) dt. Independence factorises it:
  E = Gamma(L)^-1 int t^(L-1) prod_i phi_(l_i)(t) phi_0(t)^(G-s) e^(-t(C + e^sink)) dt, phi_l(t) = E e^(l s - t e^s), a
  1-D Gaussian integral (the lognormal Laplace transform, which has no closed form). The result is a 2-D integral with a
  smooth positive integrand whose cost does not depend on the key count; substitute t = tau/(G E e^s) for large G.
  Certify with arb's rigorous integration (python-flint) or with tanh-sinh plus an analytic-strip bound. pair_moments
  (correlated logits) is 2 Gamma variables times a 2-D per-key factor, 4-D: tensor Gauss rules, a follow-on.
  Also NEW: a polynomial row energy (`_mean_row_energy`, the softmax backward second moment
  sum p_s^2 (1 - 2 p_s + sum p^2)) expands into the same mixed moments, so the MC averages over draws go too.
- Gains: unit constants of attention, the MoE router and pools come from theory with a bound (CLAUDE.md requires this
  of unit scaling), the 3-decimal rounding and the 24 % rare-moment error go, and the cost stops growing with seq.
  The `SCORE_ENERGY_BUDGET` budget (findings 2026-11-25) becomes derivable.

**2. Activation constants with closed forms.** `constants.py` integrates every Gaussian expectation numerically except
relu's and abs's E phi^2 (`second_moment_claim`, `activations.py:408`, `:473`). Specific defects:
- `act_abs` (`:310-319`) ignores the claim `act_abs_mean` its own docstring cites (silu, gelu: E abs(f) = E abs(x)/2
  exactly; relu likewise); the certificates already cite it (`coefficient_certificates.py:1010`).
- leaky_relu has the claim E phi^2 = (1+s^2) v/2 (`activations.py:343`) but no `second_moment_claim`, so it is
  integrated numerically (`docs/research/library.md:459` notes this). Needs a family-aware claim reading.
- Derivatives come from central differences, h = 1e-5 (`:266-285`, `:322-405`): use the analytic derivatives (relu'
  a step; gelu' = Phi + x phi; silu' = s(1 + x(1 - s)); tanh' = 1 - tanh^2).
- `act_corr` / `act_corr_map` (`:136-305`) use a 2-D tensor GL of 480^2 nodes per (fn, r, rho), or nested `scipy.quad`
  past 20 000 nodes. The panels put the second factor's kinks at fixed z2, but the kink of f(r(rho z1 + c z2)) moves
  with z1, so for relu, relu6, hard* and abs a panel straddles the kink. UNMEASURED: I estimate ~1e-4 relative error for
  a C0 kink and ~1e-3 for relu' (a jump). A ten-line check against the closed forms below settles it.
- Closed forms: relu: the arc-cosine kernel (Cho & Saul 2009),
  E[relu x relu y] = v (sqrt(1-rho^2) + (pi - arccos rho) rho)/(2 pi), derivative map 1/2 + arcsin(rho)/pi; abs:
  (2/pi)(sqrt(1-rho^2) + rho arcsin rho); leaky_relu: a linear combination of the two; erf-GELU: E[x^2 Phi(x)^2] =
  v/4 + (v/(2 pi))(arcsin(v/(1+v)) + 2v/((1+v) sqrt(1+2v))) (check: v/4 as v -> 0, v/2 as v -> inf), the correlation
  kernel in Tsuchida et al. (AAAI 2021, ELU/GELU kernels), and every gelu' moment by Price's theorem / Stein;
  relu6 / hardsigmoid / hardswish: piecewise polynomials, so 1-D moments are polynomials times Phi and phi at the
  breakpoints, and correlations are bivariate-normal rectangle probabilities (Owen's T); exp: lognormal
  (E e^(x+y) = e^(v(1+rho))); sin: e^(-v)(sinh / cosh)(rho v); identity: trivial. Kurtoses, E abs(f') and E f'^4 follow.
- Gain: exact, Lean-checkable (erf / arcsin enclosures) unit constants for relu, gelu, leaky, hard*; the kink error goes.

**3. Non-elementary activations: certify, do not hunt for a closed form.** E tanh(Z)^2 and E sigmoid(Z)^k are
logistic-normal integrals with no elementary antiderivative, so the right end state is certified quadrature.
- Now: `act_rms` has no error bound (`frontend.py:1284` says so); `min_width._moment` (`:166-180`) assumes quadrature
  error <= 1e-15 and widens by `MARGIN` 1e-9, so "certified" min widths rest on an unproved premise (todo line 351).
- Route: (a) rational brackets from monotone pieces: split R at the inflection points, take lower and upper Riemann
  sums of the monotone pieces against Gaussian masses (erf enclosures) in exact rationals. The verified Lean core can
  run this, which fits "verified core, single source". (b) For tooling, arb's `acb.integral` (rigorous, analytic
  integrands). (c) Correlation maps: Mehler, h(rho) = sum_k c_k^2 rho^k / sum_k c_k^2, one 1-D pass for the Hermite
  coefficients, the tail bounded by analyticity (tanh is analytic in abs(Im z) < pi/(2r)). One pass per (fn, r)
  replaces the 2-D grid per rho.

**4. Certificate refusals that are not real (NEW, R0 impact).** `coefficient_certificates.py:1193-1195` refuses the
loss gradient at Theta(1) logits: "E abs(p - y) has no closed form". For exchangeable logits and a target independent
of them, abs(p - e_y)_1 = 2(1 - p_y) and E p_y = 1/V, so the per-logit mean absolute value is exactly 2(V-1)/V^2 at any
logit scale. The mean square (E sum p^2 - 2/V + 1)/V lies in [(V-1)/V^2, 2(V-1)/V^2] because sum p^2 is in [1/V, 1],
which is enough for a certificate (an interval excluding 0, the same exponent). `:1283` (softmax backward at Theta(1)
scores) and `:1823` (shifted gelu / sigmoid chains: Phi-products are Owen's T) need #1 or #2 first. Small; it
certifies readouts in SP- and unit-gauge models.

**5. Norm moments (chi^2 laws).** `norm.predict` (`norm.py:648-665`) uses the mean field sqrt(ms/(ms+eps)); the
2026-11-25 finding measured the exact law 2.0 % below at d = 8, eps = 4. Under Gaussian rows m ~ (ms/dof) chi^2_dof,
E[(m+c)^-s] = c^(k-s) U(k, k+1-s, c) after rescaling (Tricomi U, k = dof/2), so E[m/(m+eps)] and the first-step
`chi2_mean` (`step_constants.py:541-570`; at `norm.py:734` h is a polynomial in m/(m+eps) over (m+eps)) are finite sums
of U values. For integer or half-integer k these reduce to E_1 / erfc. mpmath evaluates U with guaranteed precision.
Small; it matters only at small fixed dims (qk-norm at small d_head, large eps), which is exactly where the mean field
fails.

**6. `Act.vanishing_order` (NEW).** `act.py:259-272` decides "the only zero is a simple one at 0" from sign changes on a
0.01 grid on [-8, 8] (allowlisted as GRID, `code_check_allow.py:645`). A grid misses a touching zero and decides a
structural fact numerically. Read it from the declared `strictly_monotone`, `zero_at_zero`, `derivative_at_zero`
(Taylor coefficients where declared), or a claim per activation. Small.

**9. `channel_law.scales` (NEW).** `channel_law.py:91-110` convolves log-Gamma densities on a 0.01 grid, then takes 32
discrete Gauss nodes. The product of independent chi^2_n/n has exact moments, E S^a = prod Gamma(k_j+a)/(Gamma(k_j) k_j^a),
and log S has polygamma cumulants: build the Gauss rule from exact moments (Golub-Welsch on the modified moments in
log S). `sphere_moment`'s law of sqrt(n0) u_1 is a symmetric Beta, so Gauss-Jacobi nodes are exact for polynomials. It
feeds the delta-rule gate atoms (`delta_rule.py:306-340`). Small.

**14. Top-k mask.** `keymask.py:646-653` picks each query's groups with `default_rng(0)` and the row laws read that
draw. Per-row counts are deterministic; the cross-row overlap of a uniform top-k is hypergeometric
(E abs(S_t cap S_u) = k^2/n over a shared allowed set), and O17 a names it. Small.

## Rank 2: checks and first-step constants in the conformance suite

**7. `DRAWN_STEP` (O17 b).** `step_constants.py:1005-1013`, `gradient_spectrum` (`:1059`), `stein_shared` (`:1120`),
`muon_spectrum_response` (`:1150`), `drawn_step` (`:1233`), `drawn_signs`, `drawn_action`; callers in
`calculus.py:1597`, `:2746`, `:3024` and `update_norms.py`. It takes one `default_rng(0)` draw and an SVD, O(rows cols K)
memory and O(min^2 max) time, and refuses past `DRAWN_ENTRIES` = 2^24 (4096 x 4096: release-width matrices refuse).
- Route: with flat spectra the singular values of G = Delta X^T follow free multiplicative convolutions of
  Marchenko-Pastur laws (Burda et al. 2010; one dominant side is plain MP). With a probe's spectra use the Silverstein
  deterministic equivalent: `gradient_spectrum.py:96-146` already solves it for SOAP, so reuse it. The gain becomes
  sum s p(t) -> m int s p(s/sqrt(int s^2)) dmu, and the Daleckii-Krein sums in `spectral_divergence` become principal-value
  double integrals over mu.
- Caveat: these are large-size limits. At the test fixtures' small shapes (16 x 16) the draw also carries finite-size
  effects the limit drops. The white case has exact finite-n densities (Laguerre kernel; the fixed-trace ensemble for
  G/abs(G)_F), so finite-n exactness is research.
- Row / column normalisation steps concentrate (LLN on chi rows), so their exact limits are 1-D Gaussian moments, one
  small rule per transform. Gain: no seed and no size cap (a refusal becomes a derivation).

**8. `latent` (O17 f).** `latent.py:30-47`, `:338-376`: randomized QMC with an SE estimate and no bound, about 1024
draws per 3 % SE over 52 coordinates (todo line 575). An exact form for general executed compositions is unavailable
(arbitrary ops run on each draw). The tractable part is O17 f's conditional expectation given the common draw:
integrate the per-use part analytically where the per-use statistics are Gaussian functionals, and use sparse-grid
Gauss-Hermite on the common part when its dimension is small. Research.

**10. `depth_read.key_share` (NEW).** `depth_read.py:622-664`: Monte Carlo over unit keys with the exact
E tr M^2 as a control variate, SE <= 0.2 %, up to 2^18 draws, allowlisted DRAWN. E abs(Mh)^2/abs(h)^2 is a ratio, so
no finite closed form is evident. Uniform-sphere inner products have exact moments (Dirichlet / Weingarten), so a 1/N
expansion with a remainder bound to O(N^-3) is plausible. Lead-days.

**11. `gamma_root` (O17 c).** `step_constants.py:533-538`: a Gamma law matched on two moments (7 % high on Gaussians
per O17; docstring: 0.5 % on gelu at k = 8). The exact form is E sqrt(S) = (2 sqrt(pi))^-1 int_0^inf (1 - E e^(-tS)) t^(-3/2) dt
with E e^(-tS) = (E e^(-t f(g)^2))^k, a 2-D integral. Small.

**12. Monte Carlo nulls in `validate` (O17 e).** `validate.py:5791-5821`, `:6065-6074`: `NULL_DRAWS` = 20 000;
(1 + above)/(1 + draws) is already an exactly valid randomization p-value, so this is not a soundness gap.
`collision_p_value`'s null (colliding pairs, sum C(n_i, 2), under uniform or given `law` ids) is computable exactly by a
DP over bins of the pair-count generating function. The sign-flip null of 1'G1 is exact by enumeration up to ~20 units,
and a saddlepoint or Hanson-Wright bound covers the rest. Gain: deterministic, cheaper, and higher resolution at small
p. Small, low priority.

**13. Claims tests' limits by Monte Carlo (NEW).** E.g. `tests/test_claims_adam_batch.py:363-533`: limits of the
NETSOR program from 3000-5000 particles. Detectors there take their null from MC noise ("each pivot must exceed 5 times
the difference" of two seeds). The row map is a deterministic function of a few i.i.d. Gaussian init sources per
particle (DIM input coordinates, v, a W row through Z-hat). For init and one- or two-step programs, tensor
Gauss-Hermite (split at relu kinks) gives the limit to ~1e-10: exact zero pivots become exactly 0, and the MC-noise
nulls and their seeds go. It does not extend to long training (the basis dimension grows with the steps): the TP
calculator's particles stay the right tool there. Lead-days, mostly suite time and detector sharpness.

## Leave as is (sampling or quadrature is the right end state, or it is advisory)
- `sinkhorn.ExecutedLaw` (`sinkhorn.py:94-104`, `:444`): a 20-iteration map of n^2 <= 25 Gaussian logits has no closed
  form, and its dimension rules out tensor quadrature. Sobol with cyclic-shift symmetrisation is a sound choice; the
  missing piece is a stated error bound, not a closed form.
- Advisory only: `effective_positions._successor_closure` (256 multinomial draws, "decides no side");
  `finite_width._moment` (closed form via erfcx / Goodwin-Staton exists, but quad is at 1e-13 and moves no coefficient).
- `lerp.first_step` (`lerp.py:177-182`): 48-node Gauss-Hermite is already exact for the kurtosis (a degree-4
  polynomial); E sqrt(quadratic in a Gaussian) has no elementary form (parabolic-cylinder functions). O17 c's
  "Isserlis" item is half moot.
- TP calculator particles (`tp/`, `tests/test_tp_*`): training limits have no closed form; it is the reference.
- Demo seeds (40 compared, `experiments/demos/seed_design.py`): set by trained-loss noise sigma/(kappa h^2). No closed
  form reduces them (a control variate with an exactly known mean is the only lever, and none is identified).
- `dependence.copies` (a structural gather check, not an estimate) and `tests/bands.py` (exact laws where they exist).

Wording to correct: `coefficient_certificates.py:1195` (false, #4); `claims/elementwise.py:617` "no closed-form
E[act^2]" (false for erf-GELU); `min_width.py:510-515` says it of gelu, relu6, hard*, exp and sin, which all have one.

# Design B: a law-propagation calculus for the coefficient path (read-only, 2026-12-10)
Nothing was run. "(inf)" = inference. Paths relative to the repo; `P/` = `tensor_engine/primitives/`, `T/` = `tensor_engine/`. Read: BRIEF, audit_constants, CLAUDE.md, todo O17 (`docs/todo.md:217-240`), the files named in the task, `AbsInt/Cert.lean`,
`tools/absint_queue.py`, `claims/obligations.py:60-99`. No paper rule is attributed. 
## 0. Thesis
The shipped init law is two numbers per tensor, `Moments = (RMS, rho)` (`P/base.py:89`), plus ad-hoc side channels
(`ctx.notes` for scores, `Stat` / `Along` / `ScoreClasses` in first-step, `ChannelLaw` for gates, `Law` lattice in capture).
Each kind re-derives from those what it needs, so the same row statistic is read several ways. Proposal: **one law object
per tensor, built on exact rotation invariance (ISO)**, with every in-scope numeric hook a *query* on it.
The new fact that makes norm and Gaussian maps propagate **exactly at finite width**: a Gaussian linear map's output rows
are rotation-invariant (given its input, `y ~ N(0, s^2 ||x||^2 I)`), RMSNorm maps any invariant row to the sphere of radius
`sqrt(n)` whatever its radial law, and a Gaussian map of a point-radius row is *independent of its input*. So the law
through `linear -> norm -> linear -> act -> mul` (a pre-norm SwiGLU) is exact, and the only approximation in the whole domain
is one stated, quantified LLN (A1, section 1.3), at coordinatewise images feeding a *nonlinear radial read*.

## 1. The law domain

### 1.1 Objects
For a tensor `T` and a feature axis `a` (size `n`, the axis a consumer contracts or normalises), the **row law** `L(T,a)` is
one of (rows are per position; the cross-row coupling `Gamma` is carried beside it, 1.4):
- `Iso(S)`: the row is `x = sqrt(n S) u`, `u` uniform on `S^(n-1)`, independent of the **radial law** `S >= 0` (energy per
  entry). Coordinates: `x_1 = sqrt(n S) u_1`, `u_1^2 ~ Beta(1/2,(n-1)/2)`, `E u_1^(2k) = Gamma(n/2) Gamma(k+1/2) / (Gamma(1/2)
  Gamma(n/2+k))` (closed). Radial laws `R` are kept as a small closed family: `Point(s)`, `Gamma(k, s)` (`n S ~ s chi^2_k`),
  `g(R)` (a pushforward by a scalar function), each with exact moments of the form below (1.2).
- `Co(F, L')`: coordinatewise image `y_i = F(x_i)` of a row `L'` (ISO or `Co`); entries are *not* ISO. `F` is a symbolic
  scalar (the registry `Activation`, `T/activations.py`), carried with its kinks, Taylor jet and range.
- `Prod(L1, L2)`: product of rows that are conditionally independent given the radial laws (mul, gating).
- `Sum(L1, L2)`: sum of independent rows (residual, add, bias).
- `Atoms(c)`: a row with a.s. entries `+-c` with iid signs (a sign / Adam first step), radial law `Point(c^2)`.
- `Dict(K)`: FRAME (fixed finite dictionary: a lookup / one-hot input), the capture lattice's `FRAME`.
- `Opaque`: no law (TOP). Order: `Iso(Point) <= Iso(R) <= Opaque`, `Co(F, L) <= Opaque`, join = `Opaque` (sound default).
Each element answers four **queries**: `m2(L)` = `E y_1^2` (the RMS^2), `m4(L)` = `E y_1^4` (kurtosis), `E_F(L)` = `E F(y_1)`
for a symbolic `F` (with `|F|`, `F^p`, `F'`), and `energy(L)` = the law of `S` (point value, Gamma, or its Laplace
transform). `Moments.rms = sqrt(m2)`; `kurt`, `abs_mean` of `Stat` are `m4 / m2^2`, `E|y|`.

### 1.2 Transfers (instruction -> law), exact unless marked
| instr | input law | output law | exact? |
|---|---|---|---|
| `Input` dense, stated isotropic Gaussian | `ISOTROPIC_SOURCE` (`T/channel_law.py:20-30`) | `Iso(Gamma(n, ms))` | exact under the stated source (leaf premise) |
| `MM`: `y = W x`, `W` iid `N(0,s^2)` fresh | any row `x` independent of `W` | `Iso(R_y)`, `n_out S_y = s^2 ||x||^2 chi^2_m`, i.e. `S_y = s^2 n_in S_x chi^2_m / m` | **exact** (`y|x ~ N(0, s^2||x||^2 I)`); any left-invariant `W` law (Haar) gives the isometry analogue |
| `MM` with `W` not left-invariant (Rademacher, uniform, pretrained) | | `Opaque` (CLT is an approximation, no longer silent) | refusal |
| `Norm`, RMS, over axis `a`, gain `g` const, eps | `Iso(S)` | `Iso(g^2 t(S))`, `t = S/(S+eps)`; eps=0: `Iso(Point(g^2))` | **exact**, any radial `S` |
| `Norm` layer (centred) | `Iso(S)` | the same on the `(n-1)`-sphere of `1^perp`: dof `n(1-1/n)` (`CENTRED_MEAN_SQUARE`) | exact |
| `Norm` over a row that is not ISO | `Co(F, .)`, `Sum` of non-invariants | `Iso(g^2 t(S'))`-**shaped** only in `S'`; direction not uniform | A1, then `m4` is **not** derived (stays `Opaque` for kurtosis) |
| `Co(F)` | any row | `Co(F, L)` | exact marginals; row energy by A1 |
| `Sum`/`Add`/`Residual` | independent invariant rows | `Iso(S_a + S_b + 2 sqrt(S_a S_b) c)`, `c ~ u_1`-law | exact |
| residual stream `x + f(norm x)`, Gaussian `W`'s | stream `Iso` | `Iso`: the map `(x,W1,W2) -> (Qx, W1 Q^T, Q W2)` preserves the law, so the sum is `Q`-equivariant | exact (symmetry, 1.5); radial law of the sum has the A1 fluctuation of `f` |
| `Prod` (mul) | `a = F(W1 h)`, `b = W2 h`, `h` point-radius | `Prod(Co(F,Iso), Iso)` with `a (+) b (+) h` mutually independent | exact (forgetting, 1.3) |
| `Prod`, `h` radial law `R` | | independent *given* `S_h`: `E (ab)^2 = E_R[A(R) B(R)]`, `k_+ = E R^2 / (E R)^2` | exact |
| `Softmax` over keys, `Atom` scores | Gaussian scores, key-centred Gram | `RowLaw` (`P/softmax.py:441`), exact up to `softmax_moments.TOLERANCE` | exact given the centred law |
| `Sel` top-k with normalised weights | iid scores (router row is ISO) | conditionally iid truncated scores given `tau = s_(k+1)` (Markov property of order statistics) | exact (3.4) |
| `Draw` (dropout) | row `L` | `Prod(L, Atoms-Bernoulli)` | exact |
| `Li(P)` (permute / copy / window) | row | same law on the permuted axis; copies create `Gamma` coupling | exact; reshape that mixes axes: `Opaque` |

### 1.3 The one approximation (A1) and what else is stated
**A1 (energy concentration).** For `y = F(x)` coordinatewise the row energy `S_y = (1/n) sum F(x_i)^2` is read at its mean
`E S_y = E_u F(sqrt(nS) u_1)^2` (exact, one coordinate). Exact fluctuation (Isserlis / pair of sphere coordinates, closed):
relative variance `v = (kappa_F - 1)/n + pair term`, `kappa_F = E F^4 / (E F^2)^2` (the shipped `jensen = (x.kurt - 1)/n`,
`P/norm.py:790` is the same quantity). It matters only to a **nonlinear read of `S_y`**: a linear read `E y^2 = s^2 n E S_y`
is exact without A1; a following `Co(F2)` or a norm with eps needs `E g(S_y)`. For `g` concave the certified Jensen band is
`E sqrt(S) >= sqrt(mu)(1 - v/2)` (since `sqrt x >= 1 + (x-1)/2 - (x-1)^2/2`, x>=0). The derivation records `v` as the
statement's number, replacing "approximate at finite width" (`T/scalar_maps.py:17-20`, `T/channel_law.py:27-30`).
Others: **A2** `Gamma` for the position Gram is at its mean for exchangeability across keys (`step_constants.py:46`
assumption 4); **A3** leaf isotropy (`ISOTROPIC_SOURCE`).

### 1.4 Coupling `Gamma` (cross-position)
Rows `t, t'` of a Gaussian map's output are jointly `N(0, s^2 G (x) I_m)` given the input Gram `G`: the coupling is **the
Gram of the input rows**, exact. Through `Co(F)`: Mehler `rho -> sum_k c_k(F)^2 rho^k` (`c_k` exact Hermite coefficients of `F`
at the row's scale, tail `|rho|^(K+1)(E F^2 - sum_{k<=K} c_k^2)`). `Gram` is random (Wishart chain): its second moments are
`covariance_moments` (`P/gaussian_input.py:53-61`), kept as the carried `(a, b)`. A **per-axis** coupling (separate `rho` for
each position axis) replaces the scalar `rho` of `Moments`: the scalar is axis-agnostic (obstruction, F7). That is `along.Along`
(O17-adjacent todo O20, `docs/todo.md`).

### 1.5 Exact symmetry as a graph analysis (derived, never named)
Axis `a` of tensor `T` is **O(n_a)-invariant** iff `T` is a dense stated-isotropic source, or the output of an op for which
`a` is an equivariant axis and all random sources it touches are invariant. Per-op declaration `equivariant(op) -> {axis
relation}`: `MM` (out axis of `W`, with `W` left-invariant; the contracted axis if the input axis is), `Norm` over `a` with
a constant gain, `Sum` on shared invariant axes, scalar `Li`, `Co` **kills** it (not equivariant), `Softmax` over `a` kills it.
This is structural (like `Role`), compiled in `Core/` (5). Consequence for ISO: the reflection subgroup makes the signs of
`x` iid Rademacher independent of `|x|`, the permutation subgroup makes entries exchangeable.

### 1.6 Certified evaluation
Every query reduces to three evaluators, all instances of `softmax_moments` (`T/softmax_moments.py:1-24`):
1. `E F(sqrt(R) z)^p`, `E|F|`: split at kinks, closed form on polynomial / relu / abs pieces, else trapezoid on the strip
   `|Im z| < d / sqrt(R)` (`d` = distance of `F`'s nearest pole: `pi/2` tanh / sigmoid; none for erf-based gelu) with the
   Trefethen-Weideman `2M/(e^(2 pi a/h) - 1)` bound (same lemma as `_inner`). One routine, used by `Co`, `Prod`, lerp, offset, mix.
2. Sphere coordinate `E F(rho u_1)^p`: Gauss-Jacobi on `(1-t^2)^((n-3)/2)` with a Bernstein-ellipse remainder (analytic `F`);
   n=2 is Gauss-Chebyshev; polynomial `F`: closed Gamma form. (Replaces `sphere_moment` `T/channel_law.py:115-132`, plain GL.)
3. Radial functionals `E g(S)`, `S` a sum of `n` conditionally iid terms: `E e^(-tS) = phi(t)^n` with `phi` = (1) above, and
   `x^-L = Gamma(L)^-1 int t^(L-1) e^(-tx) dt`, `1/(x+eps)` (`int e^(-t eps) ...`), `sqrt x = (2 sqrt pi)^-1 int (1 - e^(-tx)) t^(-3/2)
   dt`: **exactly the Laplace-then-trapezoid of softmax_moments**, kernel changed only. Fixes `chi2_mean` (plain `quad`,
   `T/step_constants.py:541-567`) and `gamma_root` (Gamma-matched, 7% off, F7 of the audit) at once.
Floats: errors are an interval carried to the coefficient (`Moments.bound` style); a result with `bound > TOLERANCE` is refused,
not rounded.

## 2. Each hook as a query
| hook | query on the law | notes |
|---|---|---|
| `predict` (44 defs, 327 lines, `P/*.py`) | `(sqrt m2(L_out), Gamma_out)`, the transfers of 1.2 | the whole hook; 58 of the lines are `delta_rule.py:873` (recurrence, residue) |
| unit gauge `op_scale = 1/y[0]` (`T/torch_model.py:352-359`; kinds with `unit_constant`: act `P/act.py:236`, attend `P/attend.py:60`) | `1 / sqrt(m2(L_out))` certified | the multiplier is the interval's midpoint **with its bound recorded in the derivation**; today `act_rms` (`T/constants.py`) is uncertified GL |
| `base_gain` (`P/linear.py:570-578`, 22 lines), `base_factor` (`P/contract.py:306-309`) | `m2` of the `MM` / contract transfer at `W` of std 1: `1/sqrt(fan_in)` | closed form `n_in^(-1/2)` exact (no CLT: `E y^2 = s^2 n_in E S_x` is linearity) |
| `base_value` (`BaseValue`, 15 defs, 210 lines) | `m2` at the base build, plus `Base.side`: `EXACT` where the law is exact, `AT_MOST` by the Jensen band of A1 | norm with eps: `E t` exact (radial Laplace), no `AT_MOST` guess; lattice sides, premises, bisection (`_largest_bound`) stay |
| `eps_moment` (`P/norm.py:512-530`) | the *exponent* stays; the **ratio** `eps / E[quantity]` = `eps/E m` exact, `AT_LEAST` branch `1 - 1/n` from `CENTRED_MEAN_SQUARE` is the law's dof | the inequality `min_c ...` (39 lines) is not a moment: stays |
| `capture_law`, `capture_write_law` (34+2 defs, 196+7 lines) | `FRAME` = `Dict`; `MEAN` = mean-share `nu = (E y)^2 / E y^2 > 0` Theta(1); `DIFFUSE` = `nu = 0` (ISO is centred, so `DIFFUSE` exactly); join = `nu`-sum with the cancellation caveat -> `UNKNOWN` | `act.capture_law` (`P/act.py:323-`) already says "(E phi)^2 / E phi^2 = 1/pi for relu": that is `nu` of `Co(relu, Iso)`; passes (`return laws[0]`, norm / linear) are structure |
| `capture_write_scale` | exponent arithmetic: stays | |
| `channel_law` (7 defs, 42 lines, + `ChannelLaw` 150 lines) | the radial functional `S_c`: `prod chi^2_{n_j}/n_j` factors are `Gamma` radial laws of `MM`; `sphere` after a norm is `Iso(Point)` | `NORM_LIMIT`'s dropped term is the exact `Gamma` law here |
| `unit_l2_over` (`base.py:707`, 14 lines) | `radial law is Point` over the axis (RMSNorm eps=0) | derived; the probe `soundness.check_unit_l2_over` stays as the plant |
| `value_bounds` (`base.py:682`) | interval arithmetic of `F` over the input's support; `Atoms` give `[-c, c]`; the `magnitude` table of act becomes derived | `delta_rule.py:444-450` reads it |
| `first_step` | same laws: `E|y|`, `kurt`, `uses` are `E_F`, `m4`, Mehler of `Gamma`; backward is `Co(F', .)`, `Prod` with the gradient | diagnostic only (audit finding 1); it is the *test* of the law |
| `constants` (245 lines) | not a law: structural exact-zero onset, executes on label / NaN tensors | residue |

## 3. Worked derivations vs shipped

### 3.1 linear `y = c W x`
Law: `Iso(S_y)`, `S_y = c^2 s^2 n_in S_x chi^2_m / m` (exact). `m2 = c^2 s^2 n_in m2(x)`; shipped: `weight_std * x * sqrt(fan_in) *
ctx.factor` (`P/linear.py:555-558`): **agrees** (it is linearity). `rho`: the coupling is the input Gram, so `corr(y_t, y_t') =
corr(x_t, x_t')` in the population: shipped passes `rho` through (`:558`): **agrees**. Unit gauge: `base_gain = n_in^-1/2` makes
`m2 = m2(x)`; **agrees**. The kurtosis of `y` is `3 E S_y^2 / (E S_y)^2` (Gaussian mixture); shipped assumes 3 (first-step
`GAUSSIAN_ROWS`): the law gives `3 (1 + (kappa_x - 1)/n_in + 2/m)`: an O(1/n) correction, stated.

### 3.2 RMSNorm `y = g x / sqrt(m + eps)`
Input `Iso(S)`, `m = S`. Output `Iso(g^2 t(S))`. Exactly: `m2(y) = g^2 E t`, `m4(y) = g^4 (3n/(n+2)) E t^2`, `E|y_1| = g E[t^(1/2)] sqrt(n) E|u_1|`,
`E|u_1| = Gamma(n/2) / (sqrt(pi) Gamma((n+1)/2))` (so `sqrt(2/pi)(1 - 1/(4n) + ...)`, not `sqrt(2/pi)`). The kurtosis proof is
three lines: the 45-degree plane rotation gives `E x_1^4 h = 3 E x_1^2 x_2^2 h` for any radial `h`; `sum_i x_i^2 = n S` gives
`E x_1^4 h = 3 n E[S^2 h] / (n+2)`. Shipped comparison (the audit's "three readings"):
- `predict` (`P/norm.py:648-667`): `attenuation = sqrt(ms / (ms + eps))` (also `n ms + eps` for l2): reads `S` **at its mean**; `t` is concave, so
  `sqrt(E t) <= sqrt(t(E S))`: the prediction is an upper bound on the RMS; gap = the A1 Jensen term `(kappa - 1)/n`. At eps=0 all
  agree (1). The law makes it exact for Gaussian rows (`E t = 1 - eps E 1/(S + eps)`, one radial Laplace integral).
- `first_step` (`P/norm.py:723-745`): `chi2_mean` over `chi^2_dof` for `GAUSSIAN_ROWS`, `m` itself for fixed rows, else "m at its mean"
  (stated `NORM_STATISTIC_AT_MEAN`, `:42`; refused by `_concentrates` `:772-796`): three readings.
- `base_value` (`P/norm.py:532-555`): `1/(1+ratio)` branch with the "AT_MOST by concavity" premise comment: a fourth, the same Jensen.
**Finding F2:** predict, first-step and base_value read one statistic with different laws (law-inconsistent across hooks of ONE
kind); they coincide only at eps = 0 or when `S` concentrates. With the law the three become `E t`, `E[g(t)/(S+eps)]`, `sup/inf` of
`t` over the radial support: one object. Disagreement size (inf): second order, `O(eps/ms * (kappa-1)/n)`; not zero.

### 3.3 attention: contract -> softmax -> attend
Scores `s_ts = c q_t . k_s`. Given `q_t`, `W_k^T q_t ~ N(0, s^2 ||q_t||^2 I)` so `(s_ts)_s ~ N(0, c^2 s^2 ||q_t||^2 G_x)` with `G_x`
the input Gram over keys: **Gaussian across keys with covariance `G_x`** (exact). Softmax is shift-invariant, so only the part of
`G_x` orthogonal to `1` counts: for an equicorrelated Gram (a common part of share `rho_k`) the row is iid with variance
`sigma^2 (1 - rho_k)` (**key-centred**), the two-class `RowLaw` (`P/softmax.py:441`, `classified` `:653-677`) is that law with
constant keys. For general `G_x` (not equicorrelated) it is stated (A2).
- first_step (`P/attend.py:283-284`, `softmax.py:676-677`): key-centred law, `classes.centred(visible)`. predict: `contract.predict`
  returns `(.., 0.0)` (`P/contract.py:303-304`): it **drops `rho`**; `softmax.predict` stores `(xs[0][0], visibility)` in `ctx.notes`
  (`P/softmax.py:209-213`): uncentred RMS; `attend.predict` reads it (`P/attend.py:266-268`) into `attend_out` (`:439-445`).
- **F1 (coefficient path, engine inconsistency).** The unit constant of attend (`unit_constant = True`, `P/attend.py:60`;
  `torch_model.py:358`) is `1 / attend_out(...)`, built from the **uncentred** score RMS and `rho = 0`. When keys share a common
  part (a relu / mean-bearing stream: `rho_x > 0` and `k = W x` passes it, `linear.py:558`) the true score variance for the softmax
  is `(1 - rho_k) sigma^2`, so predicted weights are too peaked, `E sum p^2` too large, output RMS too large (inf: sign), the
  constant too small by an `O(rho_k)`-dependent factor. First-step carries the right law; the unit gauge does not.
  Cause: scalar `Moments.rho`; the scores have two position axes (queries, keys) with different `rho`s (`rho_q` across `t`, `rho_k` across `s`).
- Law-derived path: `MM` gives `G_x` as coupling; `Softmax` takes the centred class `(sigma_c^2 = sigma^2(1 - rho_k))`; `attend_out` is the *same*
  `RowLaw` expectations as first-step. predict = `sqrt` of `row_law.expect(...)` mean power (one code path for init and step);
  exact to `softmax_moments.TOLERANCE`; refuses `score RMS > 48` (`SCORE_RMS_LIMIT`, O17(a)).
- qk-norm variant: `q, k` on the sphere radius `sqrt(d)` (norm output `Iso(Point)`): scores `c q.k` with `|q.k| <= d` a.s. (Cauchy-Schwarz):
  `|s| <= c d`, a *deterministic* range (no tail): an a.s. bound.
- A1 enters only through `q, k` energies, which are exact `Gamma` or `Point`.

### 3.4 route: top-k, normalised weights
`predict` (`P/route.py:712-720`): normalised weights "uniform ~1/k" (stated), `out = scale * sqrt(k) (1/k) v` (eps: `s/(ks+eps)`).
`first_step` refused (`:411-415`). Law: scores `s_e` iid (router row is ISO over the expert axis; entries iid after a Gaussian map given a
point-radius input; else conditionally iid given `S`). Selected weights `w_e = s_(e) / sum_{j<=k} s_(j)`. **Exact reduction (design,
inf: classical order-statistic fact, to be proved in Lean):** given the threshold `tau = s_(k+1)`, the `k` selected scores are iid from
`F(.|s > tau)`; with `1/(Z + eps)^2 = int t e^(-t(Z+eps)) dt`,
`E sum w_e^2 = E_tau [ k int_0^inf t e^(-t eps) E_tr[s^2 e^(-ts)] phi_tau(t)^(k-1) dt ]`, `phi_tau(t) = E_tr e^(-ts)`.
That is a two-level 1-D integral over a truncated-Gaussian / sigmoid-of-Gaussian density: the softmax_moments technique with a threshold.
`tau` has the closed Beta-type density `N!/(k!(N-k-1)!) F^(N-k-1)(1-F)^k f`.
- Disagreement **F3**: `sum w_e^2 >= 1/k` (Cauchy-Schwarz), equality only for equal selected scores, so predict is a **lower bound** on the
  RMS for every non-degenerate router; the gap is the dispersion of the top-k scores (a Theta(1) relative effect at fixed `k`: for iid
  uniform-ish scores the shortfall is O(1), shrinking only as the selected range narrows (inf)). No law-free test exists, and no first-step either.
  O17(a) lists top-k `Visibility.mask` hypergeometric weights, not this (route's `E sum w^2`): not in the todo.
- `route_conditional` (queue, `needs=correlated`) assumes `s_+/s_- <= R` a.s.: the law gives the *expectation* version (no `R^2` slack).
- Ties at `N^-1/2` and selection at growing `k/N` (the previous round's obstruction 3): the *init* moments above need none of it;
  the selection-dependent exposure (`k/N` positions) is the structural part, not a moment.
- `capture_law = averaged(laws[1])` (`P/route.py:609-612`): stays structure (average over routed members of the values' law).

### 3.5 mul after a pre-norm (SwiGLU) and the AbsInt gap
`mul.predict` (`P/mul.py:167-169`): `(x*y, rho*sigma)`: exact under independence. AbsInt cannot certify it: `Cert.m4e` is `none` after a norm
(`Kinds/Norm.lean:5,248` "No law fact"; `formalization.md:2400`). Law: `h = norm(x)` is `Iso(Point)`; `a = silu(W1 h)`, `b = W2 h`
are `Co(silu, Iso(Point(s^2 n)))` and `Iso(Point(s^2 n))`, **independent of each other and of `h`** (conditional law of `W h`
given `h` does not depend on `h`): `E (ab)^2 = E silu^2 * E b^2` exactly, `m4(ab) = E a^4 E b^4`, `k_+ = k_- = 1` (the queue's `mul_conditional`,
`E ||u||^4/(E ||u||^2)^2`, equals 1 for a point radius). Without a norm: `k = E R^2/(E R)^2` of the radial law, derived, not stated.
act on the gate: `silu` of an *exactly Gaussian iid* row (no width limit); the unit constant is `1/E silu^2` certified (`T/claims/act_lower.py` brackets).

### 3.6 feature_softmax
`predict` (`P/feature_softmax.py:216-222`): logit RMS rounded to 3 decimals; `correlation_map` rho rounded to 3 decimals (`:470-475`); `member_moments`
`E sum sqrt(w)` by 20,000 draws (`:412`): **F6** (audit F4, O17(a)). Law: logits `Iso` row over `n`
experts, iid given the radial; two correlated rows: bivariate, `E sum_e p_e q_e` with `Z_p = sum e^x`, `Z_q = sum e^y`:
`int int E[e^(x+y) e^(-t e^x - u e^y)] phi(t,u)^(n-1) dt du`: **two** Laplace variables and a 2-D Gaussian per-key factor (trapezoid on the
strip of both; bound the same lemma in 2-D). Cost `O(M^2)` outer x 2-D inner, independent of `n`. `E sum sqrt(w)`: `sqrt` kernel, 1 variable.

## 4. Coverage (counts measured by awk over `P/*.py`, `4-space def` to the next def; blank / comments included)
Hook lines (this task's scope; predict and capture are outside the audit's 2,123): `predict` 327, `base_value` 210, `base_gain` 22, `base_factor`
10, `eps_moment` 43, `capture_law` 196, `capture_write_law` 7, `capture_write_scale` 19, `channel_law` 42, `unit_l2_over` 14, `value_bounds`
11 = **901**. Derived by the law: `predict` all but `delta_rule` 58, `keymask` 13, `depth_push` / `depth_read` 22 (structural gather): ~234 of 327;
`base_gain` + `base_factor` 32; `base_value` numeric ~60 of 210; `eps_moment` 8; `capture_law` / `write_law` ~120 of 203 (passes + `nu`);
`channel_law` 42; `unit_l2_over` 14; `value_bounds` 11 = **~520 / 901 (58%)**; residue 380: lattices, premises, bisection, exponent arithmetic,
depth stacks, `delta_rule`, `keymask`.
Against the audit's 2,123 in-scope lines (`audit_constants.md` section 1, 6): numeric core of `first_step` 252 + `base_gain/factor` 32 + `base_value`
numeric 30 + `jet` 26 + `scalar_function` 25 + `value_bounds` 11 + `unit_l2_over` 14 + `capture_write_*` 26 (derivable as above) + `vanishing_order` ~40 of
56 (order of the zero of `F` at the Gaussian input: `P(|F(z)| <= rho) ~ rho^(1/ord)` from the jet, replacing the grid scan F2) +
coupling / `uses` propagation ~120 = **~575 / 2,123 (27%)** against the audit's ~22% (370 + 120): the gain over audit is the structural reads that
become law queries (`unit_l2_over`, `value_bounds`, `vanishing_order`, write laws). **Per-op residue** (inf): index maps (expand, reshape, rope, unfold, keymask, concat), `first_step`'s structural ~890 lines, refusals, `delta_rule`, `sinkhorn`, pool's Wishart factor.
**Shared code deleted** (one evaluator, ~350 lines, replaces): `T/constants.py` 383, `T/scalar_maps.py` 112, `chi2_mean` 28, `gamma_root*` 15, `sphere_moment`
20, `softmax_draws` + sampling blocks (`feature_softmax.py:412,454-466`, `pool.py:710-744`) ~110, the GL tables in `gaussian_quadrature.py` ~25 =
**~690 lines**; plus the per-kind `Moments`-wiring one-liners in 44 `predict` defs.

## 5. Soundness route into executable Lean
Soundness-critical law facts (each a verified decision procedure or a lemma, compiled in `Core/`, no Python twin):
1. **Iso analysis** (1.5): `isoAxes : Graph -> Tensor -> Set Axis`, decided by structure + per-op equivariance table. Soundness: if every source is `Q`-invariant and
   every op commutes with `Q` then outputs are (`IdentDistrib` + `f(Qx) = Q f(x)`): a short composition lemma. Without the core: `Opaque` (conservative), stated.
2. **Sphere kurtosis**: for `x` invariant under the `45` degree plane rotation and permutations, `E x_1^4 h(||x||) = (3n/(n+2)) E[S^2 h]`: needs only those two
   invariances, no sphere measure (derivation 3.2). Gives `Law.m4`.
3. **Gaussian-given-input** (`MM` law): `y|x` isotropic Gaussian; exists as `gaussMix` (`AbsInt/Moments.lean`, `lintegral_four_gaussMix`).
4. **Radial Laplace identity** `x^-L = Gamma(L)^-1 int t^(L-1) e^(-tx)`: Mathlib `Gamma` integral; the trapezoid bound lemma (Trefethen-Weideman) is the long pole,
   shared with `softmax_moments` and every other query: write it once (analytic-strip trapezoid error) and instantiate.
5. **Order-statistic Markov property** (route): not in Mathlib (inf); the one new probability lemma (3.4).
Plug into AbsInt (`formal/TensorEngine/AbsInt/Cert.lean:22-37`): `Law` (`m4`, `gmix`, `rows`) gains **`iso : Option Nat`** (n, the axis size) and **`radius : Option Real`**
(a.s. row energy bound, `S <= radius`); `Cert.m4e` gains `iso.map (3 n/(n+2) hi^2)` (`hi` the ms upper constant). New transfers: `Norm` (`Kinds/Norm.lean`, "No law fact") emits
`iso := n`, `m4 := 3 gHi^2` (`n/(n+2) < 1`), `radius := gHi` (eps=0: a.s.); `MM` (Gaussian fresh `W`) emits `gmix` (already) **and** `iso` for the out axis; residual / add emit `iso`
when both inputs are `iso` and sources are disjoint (`Sources`); `Prod` reads `iso` for independence (`m4e` is `some`). Each is one lemma in the existing `KindSound` shape; no new `Node` fields.
What it unlocks among the 67 queue entries (`tools/absint_queue.py`; `needs` counts by grep: as_bound 16, change_law 12, correlated 9, cross_entry 9, per_entry 6, update_law 5,
blocks 4, stack_state 2, own_draw 1, small_ball 1): inf-level, nothing run.
- `mul_conditional` (`correlated`): the hypotheses' `k_+ = E||u||^4/(E||u||^2)^2` becomes `1` on a point-radius ISO input (SwiGLU after a pre-norm): the one named blocker
  in `formalization.md:2400` ("mul after a pre-norm is UNKNOWN"). Plus `residual_normalized` (nGPT, `needs=correlated`): `E ms(h)^2 <= K_h (E ms h)^2` becomes `K_h = 1`; its eps and
  `E<x,b> = 0` hypotheses are the cross term of `Sum` (exact: `c ~ u_1`).
- `softmax_attention_scores`, `softmax_gaussian_scores`, `feature_softmax_gaussian`, `softmax_step` (`as_bound`): `|q.k| <= c d` a.s. for qk-normed models via `radius` (norm
  output) + Cauchy-Schwarz; **not** for un-normed scores (Gaussian scores have no a.s. range; those stay open). 4 of 16 `as_bound`.
- `norm_step_upper` (`small_ball`): the lower tail of `S` becomes the radial law's: `Gamma(k)` tail (exact) for Gaussian rows; `Iso(Point)` is `delta`. 1.
- `contract_gaussian_moment` / `contract_coherent` / `linear_coherent` (`correlated`): independence of an `MM` output from its point-radius input is the missing joint law of
  overlapping operands for pre-norm branches. Partial (2-3 of 9).
- `route_conditional`: exact expectation (3.4) replaces the `R^2` a.s. slack. 1 (plus `route_step_member_private`, structurally not).
- Does **not** touch: `change_law` (12), `update_law` (5), `blocks` (4), `stack_state`, `own_draw`, `cross_entry` (9): those are step / cross-position facts (1.4, 5 Adam below).
Estimate (inf): **~8-10 of 64** open obligations move to local; the previous round's "most of the 64" was an over-hope for ISO alone.

### Adam / sign: what propagates
First step with entry gradient `g`, `eps` small: `U = -lr * g/(|g| + eps)` is `Co(phi_eps, law_g)` with `phi_eps(g) = g/(|g|+eps)`: for `eps = 0`, `Atoms(lr)`
(a.s. `|U_ij| = lr`, `||U||_F^2 = lr^2 m n`, iid signs by the reflection symmetry). For a one-sample rank-one gradient `U = -lr s_delta s_x^T`:
aligned action `U x = -lr s_delta ||x||_1`, `E||x||_1 / n = E|x_1|` (a law query: `sqrt(2/pi)` Gaussian, the sphere's Gamma form after a norm). **This is a non-cancelling
lower bound** (AbsInt's missing "aligned update lower bound", `formalization.md` Open list) for inputs on the sphere. Independent input `x'`: `U x'` is a
sphere coordinate of fixed `||s||^2 = n`: law `Iso`, exact. A.s. `|U_ij| <= lr` gives an a.s. operator norm `<= lr sqrt(m n)` (loose by `sqrt(min(m,n))`, upper only).
Past step 1 the law does **not** propagate without a stated gradient-sequence law (honest limit).

## 6. Obstructions
1. **A1 is an approximation, not a theorem**, wherever a nonlinear read sees a coordinatewise image (act then norm-with-eps, act then act): the carried number
   `v = (kappa-1)/n` is a quantified statement, not a derivation. Exact `S` law for `Co(F, Gaussian)` rows: the Laplace transform `phi(t)^n` is exact **for rows iid given R**
   (Gaussian-mixture), not for sphere rows (dependent coordinates): a sphere row's image has the pair term; closed but a 2-D integral. `Iso` rows of **small n** (qk-norm head
   dims 64-128) need the pair term, not the Gaussian one: it is derived, but must be implemented.
2. Scalar `Moments.rho` cannot carry per-axis coupling: F1 needs `Along` in predict (O20). A single scalar suffices only for one position axis.
3. Orthogonal / Rademacher / pretrained weights break left-invariance: Haar is `Iso`, the others are `Opaque`. The engine's default CLT reading (unsafe smaller reading, BRIEF)
   must become a refusal there, which will shrink the supported set.
4. `Co` kills ISO; layernorm of a non-invariant row; `Softmax` over keys kills ISO; the stream is ISO only while **every** op touching the stream axis is equivariant
   (no coordinatewise `gain` on the stream, no stream-axis `Co`, no `hyper_residual` mixing rules (inf)): a mixed model degrades to `Opaque` at the first violation (sound).
5. Route ties, selection growth `k/N`, causal `H_T/T^2` (previous round): outside the init-moment calculus (3.4).
6. `sinkhorn` (`n^2`-dim iterate), pool's matrix-variate Gram factor (`pool.py:71`, 20,000 draws; needs a Wishart Laplace transform: open, O17 b), Muon steps: not 1-D Laplace-Gauss.
7. The strip bound needs `F` analytic in a strip (kinks split, essential singularities refused; tanh / sigmoid at large RMS cost ~`sqrt(R)` nodes); the certificate also rests
   on `softmax_moments`' one-ulp libm assumption, and Gauss-Jacobi nodes need a proved bound or interval weights in the core (~100-150 Lean lines, inf).
8. Coverage honesty: the law replaces the numeric ~25-30% of hook code; the other ~70% (index maps, lattices, premises, refusals) has no law behind it. The coefficient-path win is
   correctness: F1, F2, F3, F6 below, and A1 stated with a number.
Findings (candidate tests / fixes, none verified by execution): F1 attend unit gauge (3.3); F2 norm three readings (3.2); F3 route lower bound (3.4); F4 `act_rms` / `act_corr` uncertified
(audit F1) and read at the predicted RMS without the A1 number, though exact after a norm (3.5); F5 `kurt = 3` for linear / norm outputs drops O(1/n) (`3(1+(kappa-1)/n+2/m)`, `3n/(n+2)`);
F6 feature_softmax rounding and sampling (3.6); F7 scalar `rho` axis-agnostic (`P/base.py:89`, `contract.py:303`); F8 mul after a norm unprovable until `Law.iso` (3.5).

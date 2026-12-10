# Audit: numeric-constant hooks vs a Gaussian moment calculus (read-only, 2026-12-10)

Nothing was run. "(inf)" = inference. Paths are relative to the repo; `P/` = `tensor_engine/primitives/`, `T/` = `tensor_engine/`.

**Method.** Line counts: `awk` from `    def NAME(` to the next 4-space `def`/`@`/class/top-level line, over `P/*.py` (blank lines and
comments included; 138 of the 1,109 first_step body lines are comments, 51 are `raise`/refusal lines, grep). Class splits are by
reading each body (estimates, +-20%), not tool output. Consumers: `grep -rn` over `tensor_engine/ tests/ tools/`.

Classes: **(a)** closed-form Gaussian (or other explicit-law) moment; **(b-c)** quadrature with a certified bound
(`softmax_moments`); **(b-p)** plain quadrature, no bound (Gauss-Legendre, `scipy quad`, Gauss-Hermite); **(c)** sampled, fixed-seed,
QMC, finite difference, grid scan (violates O17); **(d)** structural bookkeeping of `Stat` / `Along` / `Uses` / provenance
flags; **(e)** op-specific knowledge that is not a moment of a scalar function of Gaussians (index maps, refusals,
exponent lattice, inequalities, premises).

## 0. Four findings that frame everything

1. **`first_step` is not on the coefficient path (inf from grep).** Its one consumer is `T/step_constants.py:1803-1847` (`_rule`). `step_constants(...)`
   has no caller in `tensor_engine/` outside `step_constants.py` / `latent.py`, is not in `tensor_engine.__all__`, and is called
   by tests (`tests/test_first_step_*.py`, `tests/plants/refusals_*.py`, `tests/step_constants_cases.py`) and by `experiments/`
   scripts (seen in `.claude/worktrees`). A wrong first-step constant changes the `function_space` / `group_constants`
   diagnostics (`step_constants.py:1486-1546`), not an engine lr / init / multiplier. What it violates is O17's principle, not a coefficient.
2. **The coefficient-path numerics are `predict`, `base_gain/base_value`, `eps_moment`, `constants`.** `Primitive.predict` returns the init RMS; unit
   scaling sets `op_scale = 1/y[0]` (`T/torch_model.py:352-359`). So `act_rms`/`act_corr` quadrature (`P/act.py:521-525`) multiplies a unit-gauge coefficient directly, with no certified bound
   (`T/constants.py:114-123`, "no certified error bound").
3. **One technique is already the model for most of this**: `softmax_moments` (Laplace trick `Z^-L = Gamma(L)^-1 int t^(L-1) e^(-tZ) dt`, then 1-D trapezoid
   sums with a Trefethen-Weideman strip bound, `T/softmax_moments.py:1-24`) plus `KeyPoly` / `expect` (a symbolic polynomial in
   the weights averaged exactly, `:254-330`) with the claims' fixed-weight formulas run on it unchanged
   (`T/claims/step_constants.py:248-251`). It is the "conditional identity given weights (Isserlis) then outer expectation by certified quadrature" pattern; attend, softmax, sink_softmax, pool use it
   (`P/softmax.py:420-497`, `P/attend.py:368-451`).
4. **Three further sites reduce to the same Laplace/Gaussian engine but use uncertified code**: norm's `E 1/(m+eps)` over chi^2 (`chi2_mean`, plain `quad`), `gamma_root`
   (moment-matched Gamma, not exact for non-Gaussian entries), and `act_*` (composite Gauss-Legendre, `T/constants.py:20-90`).

## 1. Per-hook table

Lines = measured awk total over all definers (base default included, count in "defs"). Consumer = who reads the value; Effect = what a wrong value changes.

| hook (base.py) | contract | consumers | effect of a wrong value | defs/lines | class split (lines) | law assumed |
|---|---|---|---|---|---|---|
| `first_step` :1412 | `StepRule`: output E\|y\|, kurtosis, use-correlation map, backward map of gradient mean-square, parameter `GradientLaw` | `step_constants._rule` only | `function_space` / `group_constants` diagnostics, tests, experiments | 33 (32 kinds + base 11) / 1,142 | a 96, b-c 43, b-p 46, c 67, d+e 890 (e ~250: expand, reshape, concat, rope, keymask, guards) | Gaussian forward / backward coordinates (`step_constants.py:36-50` assumptions 1-7); per-kind laws in section 2 |
| `_features_first_step` (concat) | size-weighted mixture of parts' moments | via concat.first_step | as above | 1 / 44 | a 6 (mixture mean of E\|y\|, kurt, rms^2), d 38 | mixture over parts |
| `first_step_rows` :1391 | executed window rows (torch, float64) for the first-step alignment check | `validate.py:6176-6177` | a check band (`FIRST_STEP_ALIGNMENT`) | 2 / 21 (base 6, linear 15) | e (conv patches) 21 | none: executed data |
| `first_step_reads_along` :1423 | which (input, dim) pairs a rule reads correlation along | `step_constants.py:1708` | refuses or not | 3 / 14 | e 14 | none |
| `first_step_excluded` :791 | refusal string | `Primitive.first_step` default | refusal | 13 kinds declare one (grep; keymask sets None), ~23 lines | e | none |
| `constants` :1174 | float64 mask: which output entries are exact constants (NaN: varies) | `liveness.py:264`, `soundness.py:933` | structural-zero onset: **changes derived facts / scales** | 36 / 245 | d 245 (executes the op on label / NaN tensors) | no law; exact structural |
| `base_gain` :1382 | CLT multiplier `1/sqrt(base fan-in)`, built as `certified.product` over exact `Fraction` powers | `torch_model.py:187`, `rules_data.py:517-522` | **unit-scaling forward multiplier; init std** | 4 / 22 | a 22 (CLT: `E(sum_i w_i x_i)^2 = n sigma^2 ms`) | i.i.d. zero-mean, independent of input |
| `base_factor` :1387 | derived factor's value from its base | `frontend.py` (`base_factor=`), `coefficient_certificates.py:1055` | unit-gauge factor | 2 / 10 | a 10 (`size^-1/2`) | CLT |
| `base_value` (mixin `BaseValue` :1691) | `Base(value, side in EXACT/AT_MOST/AT_LEAST/PREMISED, premises)`: output RMS at the base build | `declared_base`/`premised_base` -> `solve._eps_crossovers`, certificate premises | **crossover location / premised regime** | 15 / 210 | a ~30 (relu `c=1/2` via claim, pool `tail_mean`, norm `1/sqrt(entries)`, add/centred), c 0, e ~180 (lattice sides, premises, bisection `_largest_bound`, stream) | per-op; Gaussian only in relu/abs claims, pool `tail_mean` |
| `InitRows` mixin :1755 | floor of rows at init (`EVERY`/`SOME`) from Chebyshev / Paley-Zygmund | `measurable.py` | decides a premise | 8 / 63 | e 63 | independent draw, bounded kurtosis (`init_law.ENTRY_KURTOSIS`) |
| `unit_l2_over` :707 | extents over which output has unit L2 norm | `soundness.check_unit_l2_over` (a probe) | a check | 2 / 14 | e 14 | none (identity of the op) |
| `value_bounds` :682 | `(lo, hi)` of every output entry | `delta_rule.py:444-450` (write strength in [0,1]) | a regime read | 2 / 11 | e 11 (act: `magnitude` table, grid-checked in tests `act.py:380-386`) | none |
| `capture_write_scale` :687 / `capture_write_law` :691 | exponent (Mono) / law-lattice join of a stream write | `capture.py:213,232` | **capture exponent / law** | 4+2 / 19+7 | e 26 (exponent arithmetic, lattice) | none |
| `eps_moment` :595 | (exponent of the quantity eps is added to, eps / base value, side) | `solve.py:8538-8572`, `parameterization.py:201` | **eps crossover = Adam eps / regime rule** | 4 / 43 | a ~4 (`1-1/n` centring), e 39 (`min_c (1-c)^2 X + c^2 B >= min(X,B)/2` is an inequality) | chi^2 rows only in comments |
| `eps_statistic` :602 | executed float64 statistic for `validate.norm_eps_dominance` | validate | a check | 4 / 42 | c-measure (executed on recorded data) 42 | none |
| `tangential_fraction` :611 | executed `\|u orth x\|/\|u\|` per entry | validate (`BOUNDED_RADIAL_SHARE`) | a check | 2 / 24 | measurement 24 | none |
| `scalar_function` :1022 | the kinks of a coordinatewise map | `scalar_maps.py:58,89`, `entrywise_cones.py:53`, `measurable.py:224` | where quadrature splits panels; zero-cone analysis | 7 / 25 | e 25 (`act`: `ACTIVATIONS[fn].breakpoints`, hand-entered) | Gaussian z through affine ops |
| `jet` :1016 | exact rational Taylor series of value and pullback | `entrywise_cones.py:111` | zero-onset cones | 7 / 26 | a 26 (exact series; `Activation.taylor` hand-entered `activations.py:403-460`) | none |
| `numeric_scales` :645 | scale of a numeric attribute (sinkhorn eps ~ 1/composition depth) | `rules_data.py`, `rules.py:644` | **an eps scale** | 2 / 30 | e 30 | none |
| `vanishing_order` :900 | k with `P(\|y_S\|<=rho) ~ rho^k` | `norm._tail_guard` (`norm.py:1066`) | normaliser backward refused or analytic: **decides a coefficient derivation** | 8 / 56 | e 56 (act: **grid scan**, see F4) | Gaussian linear images (`linear.py:243`): min(n, order) |
| `limit_fluctuation` :1404 | (exponent, coefficient) of an init fluctuation carried to a zero limit | `tp/program.py:936-942` | TP limit refuses or not | 10 / 55 | e 55 | none |
| `unit_constant` / `predict` (not in scope, but the real coefficient path) | init RMS and correlation | `torch_model.py:352`, `step_constants.py:1809` | **unit gauge** | | act: b-p; attend: b-c; feature_softmax: c; sinkhorn: closed `1/n` | Gaussian |

Total in-scope hook lines: ~2,123 (sum of the lines column). Of them the **numeric** content (classes a, b, c; not d / e) is ~250 in `first_step` + ~32 base_gain/base_factor + ~30 base_value + ~26 jet = **~340 (16%)**.

## 2. first_step: the exact expectation per kind (lines measured; z, w iid Gaussian unless noted)

Format: kind (lines, class) -- `E_law[f]` computed. Conditioning "given X" = the identity is exact given X, then averaged.

- **linear (65; a + d)**: `E_W (kW^T d)_j^2 = k^2 sigma^2 sum_i d_i^2` (`P/linear.py:817-826`, claim LINEAR_BACKWARD_RANDOM), W iid N(0,sigma^2) independent of d (Isserlis, 2nd moment of a linear map); G_ij = k sum_u d_ui x_uj Gaussian given forward; atom mass `p^fan_in` (`:851-855`, independent product). Rest: row/atom/along/profile flags (d).
- **norm (99; b-p + a + d)**: `E_m[(1 - c - rad t(2-t)/n)/(m+eps)]`, `m = ms chi^2_dof/dof`, `t = m/(m+eps)`, dof = n (layer: n(1-1/n)) (`P/norm.py:730-736`, claim rms_norm_backward_lower_init), via `chi2_mean` = scipy `quad`, split at peak/+-1/+-5 widths/eps, `epsrel 1e-11` (`T/step_constants.py:541-567`; no bound). `kurt = 3 dof/(dof+2)` (a: coordinates of a uniform direction). `E 1/m = dof/(dof-2)/E m` (closed, eps = 0). Else `NORM_STATISTIC_AT_MEAN` (state: m at its mean; an approximation).
- **contract (85; a + d)**: `ms(dq) = f^2 ms(k) sum_k E dS_qk^2` (given independent keys), Wishart inverse width `wishart_inv_width` (`step_constants.py:353`), shared-input trace `E tr J_t tr J_u` via `covariance_moments` (`P/gaussian_input.py:53-61`, Wishart chain, exact recursion) (`P/contract.py:318-372`).
- **softmax (9; b-c)**: `E_s[sum_k p_k^2 (1 - 2p_k + sum_j p_j^2)]`, s_i iid N(0,sigma^2), p = softmax(s) (SOFTMAX_BACKWARD_SECOND_MOMENT.formula on `KeyPoly`, `P/softmax.py:246-268`, `softmax_moments.expect`, bound <= 1e-10 rel).
- **attend (56; b-c + d)**: `M_tu = E[p_t . p_u]` (independent rows), `S_t = E sum_k p_tk^2`, sink row mass `E m_t m_u` (`P/attend.py:376-383`); `E[sum_s p_ts v_s . sum_s p_us v_s]`, `E[p_ts p_us']`-type 2nd-degree moments (ATTEND_DEGREE 2, `:392-418`), exact via `RowLaw.expect` (`P/softmax.py:441-467`). Law: iid N(0, score_rms_t^2) + constant keys (score 0). The comment at `P/attend.py:283-284` says first_step uses the key-centred law while `predict` uses the uncentred RMS.
- **sink_softmax (33; b-c + d)**: same `KeyPoly` with the sink identity `E db^2 = sigma^2 p_sink^2 sum_j p_j^2` and `E[p_sink sum p_k^2]` for the population gradient (`P/sink_softmax.py:208-236`).
- **pool (112; b-c 15, c 20, d 77)**: attend-like `RowLaw` moments over block slots; kurtoses `n m4/m2^2` of `p^2 v`, `p_s(v_s - out)` via `expect` (`P/pool.py:565-598`); **logit-map energy factor** `F = E_{C ~ Wishart-chain Gram, z ~ N(0,C)}[ ||L^T P(z) L||_F^2 ]` by 20,000 fixed-seed draws per slot layout (`P/pool.py:71,710-744`, `default_rng(1)`), refused when relative SE > 3% (`:72,676`). Pure sampling (O17 "pool's shared-Gram stream").
- **act (46; b-p 20, a 4, d 22)**: `E[f'(z)^2]`, `E|f'(z)|`, `E f'(z)^4/(E f'^2)^2` for `z ~ N(0,r^2)` with **f' = central difference, h = 1e-5** (`T/constants.py:322-334,351-360,373-380`); Mehler map `rho -> E[f'(x)f'(y)]/E f'^2` and the forward `E[f(x)f(y)]/E f^2`, (x,y) bivariate N(0,r^2) correlation rho, by tiled Gauss-Legendre (<= 20,000 nodes) else nested `quad` (`:178-257`); `E|f(z)|` (`act_abs`, GL, ignoring claim `act_abs_mean`, `:310-319`); zero-piece mass `P(z in [lo,hi]) = erf` (a, `P/act.py:566-569`).
- **lerp (49; b-p 14, a 6, d 29)**: `E_w sqrt((1-sw)^2 ma + (sw)^2 mb)`, `E m(w)^2`, `E|1-sw|`, `E|sw|`, `E (1-sw)^4`, w ~ N(0,1) by **48-node Gauss-Hermite** (`P/lerp.py:177-182,205-211`). Reads a, b as independent Gaussians (kurt of a, b ignored). Kink of `|1-sw|` at `w = 1/s`.
- **mix (45; a 5, d 40)**: `E|a b| = E|a| E|b|` (one term), Gaussian given product (WEIGHTED_SUM_ORTHOGONAL), `kurt = kurt_w kurt_x` (`P/mix.py:545-547`).
- **dropout (30; a 8, d 22)**: Bernoulli mask m/q: `E(mx/q)^2 = ms/q`, `E y^4 = kurt ms^2/q^3`, `E|y| = E|x|`, cross-use covariance unchanged (`P/dropout.py:206-216`). Non-Gaussian law (discrete).
- **sinkhorn (66; c 35, d 31)**: `E_{Z ~ N(0,sigma^2 I_{n^2})}` of `B_a`, `B_a^2`, `B_a^4`, `B_a(Z)B_a(Z')` (rho-correlated), `J^T S J`, `sqrt(v_b)`, `v_b^2`, B = executed 20-iteration Sinkhorn with eps, J its forward-mode Jacobian, 4,096 scrambled-Sobol points seed 0, shift-averaged (`P/sinkhorn.py:94-104,452-492,545`); "its error is not bounded" (`:100`). Dimension n^2 <= 16 (n <= 4 by `QUADRATURE_COST`, `:343`). Not in the O17 list.
- **feature_softmax (20; c 12, a 3)**: `member_moments`: exact `E sum p^2, p^4, row energy, (w^2)` + **`E sum_e sqrt(w_e)` by 20,000 fixed-seed draws** (`P/feature_softmax.py:402-415`); `pair_moments`: `E sum p_e q_e`, `E sum p_e q_e(1-p_e-q_e+<p,q>)` for rho-correlated logit rows by `softmax_draws` + `default_rng(1)` (`:454-466`), rho rounded to 3 decimals in a cache key (`:475`); `predict` rounds logit RMS to 3 decimals (`:221`).
- **shortconv (27; a 10)**: `E|y| = sqrt(2/pi) rms s E||w||`, `||w|| ~ s chi_K` (`chi_mean`, `step_constants.py:119`), `kurt = 3(1+2/K)` (`E||w||^4 = s^4 K(K+2)`), averaged taps `min(t+1, K)` (`P/shortconv.py:215-232`).
- **offset (31; a 8)**: `E|x+c|` = folded normal `sqrt(2 ms/pi) e^{-c^2/(2ms)} + |c| erf(|c|/sqrt(2 ms))`; `E (x+c)^4 = kurt ms^2 + 6 ms c^2 + c^4` (`P/offset.py:195-200`; assumes x symmetric Gaussian even where `x.kurt != 3`).
- **mul (25; a 3)**: `E|ab| = E|a|E|b|`, `kurt_ab = kurt_a kurt_b`, use-correlation = product (`P/mul.py:187-189`). **gain (19; a 2)**, **scale (15; a 2)**: `scaled(g, |w|)`. **add (18; a 2)**, **residual (14; a 2)**, **hyper_residual (33; a 4)**, **bias (27; a 4)**: `sum_kurtosis` of independent summands, `mix_uses` energy-weighted correlation. **concat (33+44; a 6)**: mixtures.
- **expand (70), reshape (55), rope (15), keymask (10), stop_gradient (6), stream (5), stream_map (6), zero (4), feature_reduce (3)**: (d/e) copy / gather / scatter / rotation bookkeeping; the only number is `copies` or a ratio; no law.
- **Not defined (refused)**: route (`P/route.py:411`: top-k gives each expert a data-dependent fraction of positions), delta_rule (`:494`), depth_push/read/stack, grouped, position_reduce, scan, score_bias, spatial_pool/transform, unfold, feature_softmax over positions.

Class totals for `first_step` (1,142): a 96 (8%), b-c 43 (4%), b-p 46 (4%), c 67 (6%), d + e 890 (78%). Proxy measure over body lines (grep): 325 mention uses/along/rho/profile/atom/radial/gated/positions/coherence/share; 119 mention numeric-law keywords (`math.`, `kurt`, `abs_mean`, `chi`, `act_*`, `expect(`).

## 3. Shared machinery (lines by `wc -l`; classes by reading)

| file | lines | what | class |
|---|---|---|---|
| `T/softmax_moments.py` | 338 | exact softmax-weight moments, `KeyPoly`, `expect`; bound per entry (`TOLERANCE 1e-10`, refuses score RMS > 48, sink > 30) | b-c: the model |
| `T/constants.py` | 383 | `gaussian_mean`, `act_*`, Mehler map, derivative by central difference | b-p + c (finite difference `h = 1e-5`) |
| `T/gaussian_quadrature.py` | 41 | Gauss-Hermite nodes, discrete Gauss nodes, scrambled-Sobol normals | b-p tools; Sobol is c |
| `T/step_constants.py` | 2,079 | composition; closed-form helpers `gamma_ratio`/`chi_mean`/`wishart`/`folded_mean`/`expected_l1` ~220 lines (a); `chi2_mean` 28 (b-p); `gamma_root` Gamma-matched (approximation, 15 lines); draw / spectrum / drawn-step block `:1026-1296` ~270 lines, seeds 0 and 1 (c) | mixed |
| `T/latent.py` | 610 | per-use latent: 8 scramblings x 8-64 Sobol groups, SE refused above 3% (`:45-51`) | c |
| `T/channel_law.py` `sphere_moment` | 20 | `E f(s sqrt(n) u_1)^p` on the sphere, Gauss-Legendre in theta (`:115-132`), used by `delta_rule._atoms` | b-p |
| `T/scalar_maps.py` | 112 | `E F(z)^2`, `E F(z)F(z')` for F = composition of executed ops; evaluates the real torch `run`; GL quadrature, stated "6e-9 in RMS, 5e-7 in correlation" for a sharp kink | b-p (the closest existing "moment of an arbitrary executed f") |
| `T/activations.py` | 620 | registry; hand-entered `lipschitz` (1.12900, 1.09984, 0.30197, 0.31909), `taylor`, `breakpoints`, `magnitude` | hand constants, "rounded up", grid-checked in tests |
| `P/gaussian_input.py` | 86 | Wishart-chain covariance moments `(a, b)` recursion | a |
| `T/jets.py` / `T/uniform_value.py` | 68 / 37 | exact rational Taylor; one value in four dtypes | a / e |
| `T/tp/gaussian.py` | 385 | NETSOR particles with standard errors (`RawMomentSEM`, `:36-45`) | c (limit calculator, not the coefficient path, inf) |
| `T/claims/act_lower.py:544-576` | | **certified rational brackets** of `E phi(sqrt q Z)^2`, `E phi'^2` over a variance box (tanh, silu, sigmoid, gelu, relu'), accepted by `ActLower.bracketOk`; loose atoms (`silu_d` in [1/8, 9/4], `gelu_d` in [1/4, 13/16]) | b-c, for LP rows only; `constants.py` is checked to lie inside (tests) |

## 4. Sampled / uncertified inventory vs O17 (`docs/todo.md:217-240`)

| site | draws / rule | in O17? | reaches |
|---|---|---|---|
| `P/feature_softmax.py:412` (`E sum sqrt(w)`), `:454-466` (`pair_moments`) | 20,000 seed-0 + `rng(1)` | yes (a) | `first_step`; `predict`'s correlation (unit gauge) |
| `P/pool.py:724-744` | 20,000 per layout, seed 1, SE gate 3% | yes (a) | `first_step` (logit factor) |
| `P/softmax.py:369-376` `softmax_draws` | helper kept alive only by feature_softmax | (inf) delete with it | |
| `P/sinkhorn.py:452-492` | 4,096 scrambled Sobol, seed 0, unbounded error | **no** | `first_step` |
| `T/latent.py` | RQMC groups, SE gate | partly (f) | `first_step` of gated norms |
| `T/step_constants.py:1067,1132,1207,1214` (+ `use_kernels.draw :253`) | seed 0 / 1 draws, SVD | yes (b) | Muon/polar/Shampoo/SOAP/row-col steps |
| `P/depth_read.py:622-665` `key_share` | seed 0, control variate, SE gate 0.2% | **no** | `final_gain_bend` -> `Deviation.offset` (a band) |
| `P/keymask.py:648` top-k mask | `rng(0).permutation` picks groups | yes (a, hypergeometric) | structural mask in `visible` |
| `T/constants.py:262-273,322-380` | central difference `h = 1e-5` | yes (c) | `first_step` of act |
| `P/act.py:266-272` `vanishing_order` | zero count on a **fixed grid of step 0.01 over [-8, 8]**, slope by 0.02 difference, threshold 1e-3 | **no** | `norm._tail_guard`: a coefficient derivation decision |
| `P/lerp.py:177` | 48-node Gauss-Hermite, kinked integrand | yes (c, "Isserlis") | `first_step` |
| `P/dependence.py:60` | `randperm` seed 0 as a gather-vs-combine probe | no | liveness input check (deterministic decode; low risk, inf) |

## 5. Candidate findings

- **F1 (coefficient path, uncertified).** `act_rms`/`act_corr` are composite Gauss-Legendre with a +-10 truncation and no bound, and feed `predict` -> unit-gauge `op_scale` (`P/act.py:521-525`, `T/torch_model.py:358-359`). `T/claims/act_lower.py` already holds certified rational enclosures of the same quantities. Also read by `delta_rule._atoms` (`P/delta_rule.py:343-368`) whose output decides whether the energy recursion's spectral radius exceeds 1, and by `min_width._moment` (O17 h). A decision made on an unbounded error.
- **F2 (soundness).** `Act.vanishing_order` (`P/act.py:266-272`) counts zeros on a 0.01 grid on [-8, 8]; two sign changes inside one cell, or a zero interval narrower than 0.01, are missed, and a tight sign pair `values[:-1]*values[1:] < 0` can cancel. It controls whether the normaliser's backward is refused or derived. Replace by the jet / breakpoint data (`Activation.breakpoints`, `taylor`).
- **F3 (two sources for one constant).** `act_abs` integrates numerically though `act_abs_mean` proves `E|silu(z)| = E|gelu(z)| = sqrt(v/2pi)` and the coefficient certificate uses it (`T/constants.py:310-319` vs `T/claims/coefficient_certificates.py:994-1011`); same for relu `E phi^2 = 1/2` (read through the claim only for `second_moment_claim` activations).
- **F4 (feature_softmax rounds inputs).** `predict` rounds the logit RMS to 3 decimals (`P/feature_softmax.py:221`) and `correlation_map` rounds rho to 3 decimals as a cache key (`:475`): up to 5e-4 absolute error on a coefficient-path correlation, independent of sampling error; both on top of 20,000-sample noise.
- **F5 (lerp law and kink).** Gauss-Hermite with 48 nodes on `|1 - s w|`, kink at `w = 1/s` inside the node range for s >~ 0.1 (inf): first-order accurate at best, no bound (`P/lerp.py:179-211`). `E|1 - sw|` is closed (folded normal; `step_constants.folded_mean :760` exists). `abs_mean` and `kurt` ignore a.kurt, b.kurt although `Stat` carries them.
- **F6 (offset, lerp: Gaussian assumed where Stat says otherwise).** `offset.first_step` uses the zero-mean Gaussian folded-normal formula and `x.kurt` only in the fourth moment, ignoring `x.abs` and a nonzero `x.along.mean` (`P/offset.py:195-200`) (inf: a relu output through offset gets E|y| of a Gaussian).
- **F7 (approximate, stated nowhere in the signature).** `gamma_root` matches a Gamma to the first two moments of the energy (`T/step_constants.py:533-538`); docstring itself measures 0.5% at k = 8, 7% for the Gaussian reading of a kurtosis-7 entry. The exact `E sqrt(sum f(z_i))` is the same Laplace integral as softmax_moments with `phi(t) = E e^{-t f(z)}`.
- **F8 (inconsistent laws across kinds).** (i) Row statistic: chi^2 for Gaussian rows (norm), "at its mean" otherwise (stated `NORM_STATISTIC_AT_MEAN`), fixed for normalised rows: three readings of one op. (ii) attend / softmax: key-centred law in `first_step`, uncentred score RMS in `predict` (`P/attend.py:283-284`). (iii) pool reads slot logits at an energy-weighted mean law ("high by the Jensen gap", `P/pool.py:55-62`). (iv) sinkhorn logits' RMS = `rms sqrt(1 - mean^2)` with the mean cancelled, a law no other kind shares. (v) lerp and shortconv treat the weight itself as Gaussian-random; linear treats W as fixed given d. (vi) dropout is discrete; the others Gaussian.
- **F9 (hand-entered numerics).** `Activation.lipschitz` (1.12900, 1.09984, 0.30197, 0.31909, `GELU_LIPSCHITZ` closed) are roots of `phi''` rounded up by hand (`T/activations.py:430-460`), "checked on a grid" by tests; `LOGIT_SHARE = KEPT_SHARE = 0.5` (`P/pool.py:85`, `P/stream.py:17`) are chosen premise levels, not derived.
- **F10 (O17 list is incomplete).** Not in O17: sinkhorn QMC, `key_share`, latent RQMC detail, `vanishing_order` grid, `softmax_draws` helper survival, `feature_softmax` rounding.
- **F11 (dead / duplicated, inf).** `softmax.py:369` `softmax_draws` and the `SAMPLES` import exist for feature_softmax alone; `gaussian_quadrature.discrete_nodes` and `normal_stream` serve one caller each (latent, sinkhorn).

## 6. What a moment engine could derive

A single engine evaluating `E_{Z ~ N(0, Sigma)}[ g(sum_i f(z_i)) ]` and `E[f(z) f'(z')]` for a symbolic `f` would be built from three certified pieces
(none new in principle): (1) the Laplace-Gaussian integral of `softmax_moments` for `g` in {1/(x+eps), x^{-L}, sqrt x} (covers norm's `chi2_mean`, `E 1/m`, `gamma_root` for any entry law, softmax-family
moments, `E sqrt(w)`); (2) Hermite / Mehler series for correlation maps with the tail bound `|rho|^{K+1}(E f^2 - sum_{k<=K} c_k^2)` (needs only exact Hermite coefficients `c_k` of `f`;
replaces `_scaled_corr`, `act_corr_map`, the derivative map by symbolic `f'`); (3) 1-D certified Gauss-Hermite or panel rules with kinks as panel edges for `E f(z)^p`, `E|f|` (replaces `gaussian_mean`, lerp, `sphere_moment`,
`scalar_maps`). Isserlis / Price / Stein handle polynomial and product parts. Not reducible to a moment of a scalar function of Gaussians: sinkhorn (n^2-dimensional iterate), pool's Wishart-chain Gram expectation (a matrix-variate
integral; needs free-probability or Laplace over a Wishart), top-k hypergeometric weights, spectral steps (random-matrix limits).

| bucket | lines (in-scope hooks, ~2,123) | share |
|---|---|---|
| derivable from a per-op definition by a moment engine: numeric core of `first_step` (a + b + c = 252), `base_gain`/`base_factor` 32, numeric part of `base_value` ~30, `jet` 26, `scalar_function` kinks 25, relu/abs/act `value_bounds` ~6 | **~370** | **~17%** |
| plus correlation / mean propagation through coordinatewise, product, sum and mixture ops (uses, rho, along; part of the 325 structural-keyword lines, my estimate 100-150) | **~120** | **~6%** |
| stays op-specific: index maps and gather / scatter, provenance flags (profile, atom, radial, gated, coherence), refusals, exponent lattices, premises, executed checks | **~1,630** | **~77%** |

Added value beyond line count (inf): the engine would also delete ~700 lines of shared quadrature / draw code (`constants.py` 383, `chi2_mean`, `gamma_root*`, `sphere_moment`, `scalar_maps` 112, `softmax_draws`)
and remove findings F1-F7 at once, but the **coefficient-path win is smaller than the line count suggests**: `first_step` (the largest numeric hook) is diagnostic; the on-path numerics are `predict` (act_rms, attend, feature_softmax)
and `base_value` / `eps_moment` (which are mostly lattice and inequalities). The honest headline: a moment engine fixes the sampled/uncertified constants and makes O17 mechanical, but replaces roughly a fifth of these hook lines, not most.

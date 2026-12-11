# C3 census: first-step norms, step constants, per-primitive `first_step` hooks

Master c2b094b52a, read-only. Labels: QUOTED (path:line), PROVED (argument given), CONJECTURE (unexecuted).
Paths are under `tensor_engine/` unless stated. Line counts are from `grep`/`ast` spans, not estimates, except where marked ~.

## 0. Headline findings

1. PROVED (by grep, below) `step_constants()` and everything it builds (`StepConstants`, `ParamStep`, `group_constants`,
   `function_space`) have NO caller in `tensor_engine/` or `tools/`. Callers: `tests/*` (21 files) and
   `experiments/step_group_constants.py:92,194`. The precedent's "diagnostic: only `step_constants._rule` reads it" is right
   for `Primitive.first_step` but understated: `Transform.first_step` / `Transform.action_ratio` are read only by
   `_Entry.response` / `_Entry.step` (step_constants.py:1656,1666) and by wrapper transforms delegating to their inner
   (filter_transforms.py:182,221; relative.py:128; update_norms.py:200,278,418,587,799). All of that is the first-step module's
   own tree. Nothing on the coefficient path (`solve`, `parameterization`, `codegen`, `rules_data`, `torch_bridge`, `__init__`)
   imports it.
2. `step_correlation.py` (208 lines) has NO importer inside `tensor_engine/` or `tools/` (grep `step_correlation` with `import`:
   no hit). Only tests and `experiments/sde_post_filter.py` import it. Its claimed consumer
   (`claims/schedules.py:396` used_by "calculus.Optimizer.weight_decay and step_correlation.decay_correlation_factor") does not
   call it: `calculus.py:296` `weight_decay` has no `correl` reference and no call to `decay_correlation_factor` exists. CONJECTURE
   that the `used_by` string is stale; PROVED that the code is test-only.
3. "First step" appears in TWO unrelated systems. (A) numeric first-step constants (this census, off the coefficient path).
   (B) exponent-level first-step reads in `validate.py` (`first_updates` 2208, `first_step_reading` 2220, `first_update` 2872,
   `first_scales` 2918, `_first_gain` 2893, `first_step_eps_crossed` 2229, `first_step_crossings` 3979) and
   `Optimizer.first_step_probe` (calculus.py:3467, 3826). (B) works on `Mono` exponents and `Executed.first_step`; it is the
   validation of derived rules against the executed step 1, plus a rank check at derive time (`Chain._unresolved` ->
   `check_rank_one(..., self.first_step)`, calculus.py ~3447). Neither is the O(1)-constant calculator.
4. The theory value of the numeric system for the time axis: at step 1 the time axes collapse (k = 1, bias corrections
   cancel, state zero), so what remains is a width/uses calculus (law propagation) plus a per-transform response at eps = 0.
   Time enters only through (i) `_executed_first` running the executed transform at t = 1 with eps = 0, (ii) wrappers that read
   betas at t = 1 (AdEMAMix factor), (iii) the K = B*T use count in the gradient law.

## 1. Block table (step_constants.py unless noted; 2079 lines)

| block | path:start-end | lines | cat |
|---|---|---|---|
| module docstring (assumptions 1-7, measured limits) + imports | step_constants.py:1-85 | 85 | f |
| `sign_mean`, `RATIO_SERIES`, `gamma_ratio`, `chi_mean` (closed-form Gaussian constants; claims `step_gaussian_atoms`, `step_norm_mean`) | :86-126 | 41 | a |
| `Coupling`, `PointMass`, `raised`, `_KeyUses` | :127-155 | 29 | f |
| `Stat` (rms, rho, abs, kurt, share, mixed, inv_width, along, atom, ...) + profile helpers | :156-278 | 123 | a |
| Stat transfer helpers: `summand_gradient`, `gaussian`, `scaled`, `sum_kurtosis`, `gaussian_read`, `mixed_gaussian`, `restrict_gradient`, `wishart_inv_width`, `haar_inv_width`, `logit_moment`, `product_stat`, `mapped_uses/signal`, `mix_uses` | :280-450 | 171 | a |
| `gamma_root_var`, `varies`, `sum_flags`, `fixed_draw`, `vanishes`, `summand_scales`, `union_mass`, `gamma_root` | :451-540 | 90 | a |
| `chi2_mean` (adaptive `scipy.integrate.quad` over log-chi2 density; deterministic quadrature, not sampled) | :541-568 | 28 | a |
| `Column`, `dense_columns`, `sum_root`, lookup / binomial / token columns (`_log_binom_pmf`) | :569-643 | 75 | a |
| `GradientLaw` (rows, columns, multiplier, delta, uses, coherence, mean, mean_sd, root, context) | :644-733 | 90 | a |
| `sign_function_space`, `population_gradient`, `folded_mean`, `expected_l1`, `expected_f2`, `_noise_f2`, `shared_factor` | :735-807 | 73 | a |
| `StepResponse`, `INHERITED`, `inherited_atoms`, `StepRule` | :810-857 | 48 | f |
| `StepContext` (batch, seq_len, loss_rows, loss_seed, token_probs, `uses`, `coherence`, `lookup_columns`) | :860-968 | 109 | f |
| `ns_iterate`, `ns_derivative`, `ns_divided_difference` (Muon quintic, claim-sourced coefficients) | :972-992 | 21 | c |
| `_spectrum`, `DRAWN_STEP` Stated | :995-1013 | 19 | c/d |
| `_row_scale`, `_gradient_draw`, `_draw`, `gradient_spectrum` (fixed-seed RMT draw + SVD) | :1016-1071 | 56 | d |
| `spectral_divergence`, `stein_shared` (Daleckii-Krein on the draw; `default_rng(0)` at :1132) | :1074-1147 | 74 | c/d |
| `muon_spectrum_response`, `muon_rank_cap_range`, `spectral_response` | :1150-1190 | 41 | c/d |
| `DRAWN_ENTRIES = 1<<24`, `gradient_matrix` (rng 0 noise, rng 1 population spread), `_executed_first`, `drawn_step`, `drawn_signs`, `drawn_action` | :1193-1291 | 99 | d |
| `block_rank_one_step` (closed form for row/col blocks, one use) | :1244-1266 | 23 | c |
| `ParamStep` (gain, step_fro, incoherent, coupling, shared_factor, cross_factor) | :1296-1416 | 121 | c/diag |
| `StepConstants` (stated, gain, `function_space`, `group_constants`) | :1419-1545 | 127 | diag |
| `step_constants()` driver | :1548-1634 | 87 | f |
| `_Entry`, `_Composition`, `_compose` (forward stats, loss seed, backward sweep, entries) | :1637-1800 | 164 | f/a |
| `_rule`, `_profiled` | :1803-1869 | 67 | f/e |
| `_loss_stat`, `_mse_stat` (objective seed laws) | :1871-1930 | 60 | a |
| `_undeclared`, `_law_entries`, `_correlated`, `_merged_radial`, `_total`, `_merged_along`, `_input_stat`, `_input_positions` | :1931-2079 | 149 | a/e |
| `step_correlation.py`: `filter_gram`, `step_gram`, `decay_correlation_factor` | :29-72 | 44 | c (unused, see 0.2) |
| `step_correlation.py`: `MeasuredMap`, `measured_map`, `shape_map` (torch vmap Monte Carlo of the executed stateless step, SplitMix64 chunk seeds, `MAX_SAMPLES` 50000) | :73-208 | 136 | d |
| `latent.py` (per-use latent, randomized QMC `normal_stream` seeds, `conditioned`) | latent.py:1-610 | 610 | d/a |
| `use_kernels.py` (`Uses`, `Coherence`, `coherence`, `draw`: `rng.standard_normal` colourings) | use_kernels.py:1-270 | 270 | a/d |
| `Primitive` hooks `first_step`, `first_step_rows`, `first_step_reads_along`, `first_step_profile`/`CARRIES,MAPS`, `first_step_excluded`, `first_step_keys` | primitives/base.py:241,793-798,1433-1469,2901-2908 | ~40 | f/e |
| `Transform.first_step`/`action_ratio` bodies: Identity 1125-1135, Elementwise 1625-1650 (+action 1640-1658), Kronecker 2515-2525 (`spectral_response`), SOAP 2793, Shampoo 3087, Chain composition 3313-3318 | calculus.py (the listed ranges) | ~140 | c |
| wrapper `first_step`s: AdEMAMix (factor 1+alpha(1-beta3)), Corrected (c_1=g_1), Relative, UnitRMS, Clipped, Balanced, PostSecondMoment, post-filter | filter_transforms.py:176-223, relative.py:124-130, update_norms.py:195-206,275-281,410-418,582-602,763-808 | ~150 | c/d |
| quintic/polar first_step | newton_schulz.py:224-231 | 8 | c |
| validate (B) exponent-level first step | validate.py:556,2208-2262,2872-2960,3979-3992 | ~190 | f |

Sums: category (a) law propagation ~1000 lines in step_constants.py (86-807 minus a few) plus use_kernels 270; (b) hook bodies ~1085
lines in `primitives/` (section 2); (c) ~700 (spectral/wrapper/transform responses + `ParamStep`); (d) sampled/seeded ~700 counting
`latent.py`, `step_correlation.MeasuredMap`, step_constants 1016-1147,1193-1291; (e) refusals scattered (27 `FirstStepRefused` raises
in step_constants.py, ~85 `FirstStepRefused`/`UnsupportedFirstStepError` raises in `primitives/`); (f) plumbing ~700.

### Sampled / seeded deciders (cat d), each listed

All are deterministic fixed-seed computations; none is time-dependent. "Decides" = value read as an O(1) constant, no threshold.

| decider | path:line | seed / size | what it decides |
|---|---|---|---|
| `gradient_spectrum` SVD of one draw | step_constants.py:1067 | `default_rng(0)`, rows x K / cols x K | singular spectrum for Muon / Shampoo / SOAP gain and size |
| `stein_shared` | :1132 | `default_rng(0)` (same draw) | coherence ratio R of a spectral step |
| `gradient_matrix` noise + population spread | :1207, :1214 | rng 0, rng 1 | `drawn_step`, `drawn_signs`, `drawn_action` (factored, rows, columns, `Sign`-NS, post-second-moment, Balanced) |
| `muon_rank_cap_range` | :1164-1178 | draw; `rank = sum(s > 1e-12 max s)`, `band = sum(d >= delta^2)` | counting decider over sampled singular values (no engine caller, tests only) |
| `softmax_draws` | primitives/softmax.py:365-375 | `default_rng(0)`, `SAMPLES = 20000` | E sqrt-energy and pair moments (`feature_softmax.py:412,459`); `row_moments` for the attend is exact (`softmax_moments`) |
| `pair_moments` | primitives/feature_softmax.py:455-466 | rng 1 for the second row's logits | cross moment of two rows' backward maps |
| `_gram_energy_draws` | primitives/pool.py:722-745 | `default_rng(1)`, `GRAM_SAMPLES = 20000`, se returned (:717) | pool shared Gram energy; standard error is carried |
| keymask top-k mask | primitives/keymask.py:656 | `default_rng(0)` permutation per row | which keys a top-k selector sees |
| `key_share` | primitives/depth_read.py:642 | `default_rng(0)`, stops at `SHARE_TOLERANCE` | depth_read is `first_step_excluded`; used by other rules, not first step |
| latent randomized QMC | latent.py:323-376 | `normal_stream(.., seed)` over `REPLICAS`, `LATENT_QUADRATURE` stated | gradient law over a per-use latent; `quadrature_error` reported |
| `MeasuredMap` | step_correlation.py:84-208 | SplitMix64 chunk seeds, 128-sample pilot | correlation map of stateless orthogonalising steps (test-only) |

CONJECTURE: nothing here is used as a threshold decision on the coefficient path (no caller); within the module the only counting
decider is `muon_rank_cap_range`.

## 2. Per-primitive `first_step` hooks

Lines = `ast` span of `def first_step` (plus a named helper where noted). "Law" = would a Gaussian/Iso law calculus through
Ein / Co / Red derive it mechanically (the body reads only rms, rho, kurt, abs of inputs and the op's declared algebra)?
Judgement per body read; CONJECTURE unless the body was read (read: act, add, scale, linear, mul, gain, norm head, contract head,
pool head, softmax, stop_gradient, stream, feature_reduce, zero).

| primitive | path:start-end | lines | mechanical via law calculus? |
|---|---|---|---|
| act | act.py:540-584 | 45 | yes: Mehler maps of fn, fn' (`constants.act_*`), atoms through f |
| add | add.py:172-188 | 17 | yes (sum of independents; cosines, along) |
| attend | attend.py:271-325 | 55 | partly: softmax rows via `ScoreRows` (sampled / exact moments) |
| bias | bias.py:313-338 | 26 | yes |
| concat | concat.py:343-374 (+`_features_first_step` 376-416) | 32+41 | yes (index map), profile MAPS |
| contract | contract.py:312-395 | 84 | partly: random-map read (`gaussian_read`, `wishart_inv_width`, score classes) |
| dropout | dropout.py:195-223 | 29 | yes |
| expand | expand.py:199-265 | 67 | yes (index map / copies) |
| feature_reduce | feature_reduce.py:265-266 | 2 | refusal only |
| feature_softmax | feature_softmax.py:225-243 (+`pair_moments`) | 19 | no: sampled pair moments |
| gain | gain.py:191-208 | 18 | yes (`GradientLaw` of a scalar-per-entry parameter) |
| hyper_residual | hyper_residual.py:466-496 (+reads_along 463) | 31+2 | yes (linear mix) |
| keymask | keymask.py:357-363 | 7 | refusal-adjacent (`first_step_excluded = None`, sampled mask elsewhere) |
| lerp | lerp.py:162-209 | 48 | yes (population gradient `energy_derivative`) |
| linear | linear.py:793-856 (+`first_step_rows` 543-555) | 64+13 | yes: LINEAR_BACKWARD_RANDOM, `dense_columns`, `GradientLaw` |
| mix | mix.py:509-551 (+reads_along 505) | 43+3 | yes |
| mul | mul.py:172-195 | 24 | yes (independent factors) |
| norm | norm.py:682-779 | 98 | partly: `chi2_mean` quadrature of 1/(m+eps), centred ms claim |
| offset | offset.py:185-212 | 28 | yes |
| pool | pool.py:352-461 (+gram draws 692-745) | 110 | no: Monte Carlo shared Gram |
| reshape | reshape.py:609-662 | 54 | yes (index map, profile MAPS) |
| residual | residual.py:508-520 | 13 | yes |
| rope | rope.py:206-219 | 14 | yes |
| scale | scale.py:221-232 | 12 | yes |
| shortconv | shortconv.py:209-234 | 26 | yes (filter) |
| sink_softmax | sink_softmax.py:208-239 | 32 | partly (softmax rows with a sink) |
| sinkhorn | sinkhorn.py:326-390 | 65 | partly (`sinkhorn_quadrature` test file suggests numeric) |
| softmax | softmax.py:216-221 (+`first_step_rows` 246-254, `first_step_visibility` 680-695) | 6+9+16 | partly (`score_backward`, exact moments + 20000-sample for pair moments) |
| stop_gradient | stop_gradient.py:89-92 | 4 | yes |
| stream | stream.py:208-211 | 4 | yes |
| stream_map | stream_map.py:176-180 | 5 | yes |
| zero | zero.py:88-90 | 3 | yes |
| base default | base.py:1454-1463 (raises `UnsupportedFirstStepError` if excluded) | 10 | n/a |

Total of the 32 hook bodies: 1085 lines (plus ~110 of named helpers: `_features_first_step`, `first_step_rows` x2, `first_step_visibility`,
`reads_along` x2, base defaults). CONJECTURE by reading: ~20 of 32 (about 560 of 1085 lines) are mechanical transfers; act, add, mul,
linear, gain, scale, residual, stream*, stop_gradient, zero, offset, bias, lerp, hyper_residual, mix, rope, shortconv, concat, reshape,
expand, dropout. Not mechanical: softmax, sink_softmax, attend, contract (score classes), feature_softmax (sampled), pool (Monte Carlo
Gram), norm (quadrature), sinkhorn (numeric), keymask.

`first_step_excluded` (refusal, cat e), QUOTED: delta_rule.py:506, depth_push.py:50, depth_read.py:184, depth_stack.py:50,
feature_softmax.py:50 (partial; first_step also refuses a position-axis `over`, :226), grouped.py:59, position_reduce.py:49,
route.py:411, scan.py:49, score_bias.py:35, spatial_pool.py:126, spatial_transform.py:52, unfold.py:32; `keymask.py:117 = None` (has a rule).
Also `first_step_profile = CARRIES` (act, add, bias, dropout, gain, lerp, mul, offset, residual, scale, stream, stream_map) or `MAPS`
(attend, concat, linear, norm, reshape, rope): QUOTED at the `first_step_profile` lines listed in grep (act.py:235, add.py:24, attend.py:56,
bias.py:194, concat.py:92, dropout.py:67, gain.py:42, lerp.py:29, linear.py:592, mul.py:23, norm.py:159, offset.py:27, reshape.py:148,
residual.py:139, rope.py:35, scale.py:58, stream.py:68, stream_map.py:53). Anything else with a profiled gradient refuses (base.py:798).

## 3. What "first-step norm" is mathematically

Setting. `GradientLaw` (step_constants.py:644-675): G_ij = k Sum_u delta_ui x_uj over K uses, K = effective uses of B sequences x T
positions (`StepContext.uses`, `coherence`), entries Gaussian given the forward values with variance k^2 ms_delta X_j. Every response is
`StepResponse(gain = E<G, T(G)>, fro = ||T(G)||_F)` per unit lr (:810-819). The update RMS at step 1 is `fro / sqrt(numel)` and
the first-order loss decrease is lr * gain (`ParamStep.gain`, :1391-1396; on a sphere, gain * radius/fro).

SGD (heavy ball, state zero => m_1 = g). QUOTED calculus.py:1125-1135 (`Identity.first_step`): `gain = law.grad_f2(); return
StepResponse(gain, math.sqrt(gain))`. `expected_f2` (step_constants.py:792-801) = factor * rows * multiplier^2 * delta_ms *
Sum_j count_j energy_j (+ numel (mean^2 + mean_sd^2)), `factor = effective_uses/uses`. So ||T(G)||_F^2 = <G, G> = E||G||_F^2,
update RMS = sqrt(E||G||_F^2 / numel). Time-axis inputs: none (t = 1, betas unused, no eps). B enters only through K (and the
coherent factor `effective_uses/uses`) and the loss's mean seed `rows^2` in `loss_ms` (:1745) which scales delta_ms.

Adam (QUOTED execution, calculus.py:1573-1576 `moments`): m_hat = m/(1-b1), v_hat = v/(1-b2), divisor = sqrt(v_hat) + eps
(power 1) or sqrt(v_hat) with eps on g^2 (power 2). Step 1: m = (1-b1) g, v = (1-b2) g^2 (per entry; per row/col/block for the
other estimators), bias corrections `_bias_correction` (calculus.py:435-450) return 1-b1, 1-b2 at the first call (product = beta,
steps = 1), so u_1 = g/(|g| + eps). PROVED: exactly torch.optim.Adam's `denom = sqrt(v)/sqrt(bias2) + eps`,
`step = lr/bias1 * m/denom`; eps after the corrected root, matching torch. Engine's number (QUOTED calculus.py:1636-1650,
`Elementwise.first_step`): for entrywise (and factored one-use / vector columns) `StepResponse(law.grad_l1(), sqrt(law.nonzero()))`,
i.e. eps = 0: u_1 = sign(g). `expected_l1` (step_constants.py:768-789): one use: rows * k * E|delta| * Sum_j count_j root_j;
K >= 2: rows * cols * |k| * sqrt(2/pi) * rms_delta * rms_x * root, root = Gamma-matched E sqrt(Sum_u w_u)
(`gamma_root_var(effective_uses, kurt_delta kurt_x/3 - 1)`, or the latent's own `GradientLaw.root`). With a population gradient
(`mean`, `mean_sd`, from a skewed `DataLaw`): `entries * folded_mean(mean, noise)`, noise = sqrt(_noise_f2/entries + mean_sd^2)
(:776-779). Update RMS = sqrt(nonzero/numel). Time-axis inputs: k = 1 only; betas do not enter (bias correction cancels them
exactly); eps assumed 0 (assumption 6, :39, not in `StepConstants.stated`); batch B enters as K (noise reads sqrt(K) against a
B-independent population mean; this is the single place B changes the sign-step gain at step 1) and cancels from the loss scale
because a sign step is degree 0. Width-axis inputs: rows, cols, rms, kurtosis, correlation of uses.

Lion / `damped=False`: `filtered` (calculus.py:1594-1607) gives sign(b1 m + (1-b1) g) with m_0 = 0, i.e. sign((1-b1) g) = sign g.
Same response.

Muon (QUOTED calculus.py:2515-2523 and step_constants.py:1150-1161). Executed Newton-Schulz normalises by ||G||_F + eps then applies the
quintic p(t) = a t + b t^3 + c t^5 `steps` = 5 times (`ns_iterate`:972-977). The code reads the singular values s_j of one fixed-seed
draw rescaled to the predicted ||G||_F (`gradient_spectrum`:1059-1071), t_j = s_j/||G||_F, and returns
gain = Sum_j s_j p^5(t_j), fro = sqrt(Sum_j p^5(t_j)^2) (eps dropped; one use: rank one, t = 1, p^5(1) = 0.6964, claim
`step_first_order_gain`). Exact polar: `spectral_response(law, 0.0)` (every nonzero s_j to 1; gain = nuclear norm, fro = sqrt(rank)).
Time-axis inputs: m_1 = g (heavy ball) or (1-b1)(1+b1) g etc. (a positive multiple, removed by the normalisation), hence betas
irrelevant; eps (`NEWTON_SCHULZ_EPS`) assumed 0 in the response but kept in `muon_rank_cap_range` (:1175). Width-axis: rows, cols, K,
the spectrum of the draw (MP-like with flat spectra unless probed).

Shampoo/SOAP: `spectral_response(law, 1 - 2(e_left+e_right))` (calculus.py:3087; SOAP: power 0, nuclear norm). Row/column blocks
one use: closed form (`block_rank_one_step`:1244-1266); otherwise the executed step on the draw (`drawn_step`:1233-1241:
gain = Sum g*u, fro = ||u||_F, executed at t = 1, eps = 0 through `_executed_first`:1218-1230).

## 4. Coefficient path vs diagnostic / validation

QUOTED/PROVED by grep (`step_constants(`, `StepConstants`, `.first_step(`, `.action_ratio(`, `import step_constants`):

| item | consumers | classification |
|---|---|---|
| `step_constants()`, `StepConstants`, `ParamStep`, `group_constants`, `function_space` | `tests/*` (21 files incl. `step_constants_cases.py`, `plants/refusals_{0,4,6,7}.py`), `experiments/step_group_constants.py`; none in `tensor_engine/` or `tools/` | diagnostic / validation (tests, experiments) |
| `Primitive.first_step` bodies (1085 lines) | `_rule` (step_constants.py:1815), `latent.py:155` | only the first-step module |
| `Primitive.first_step_rows` (base.py:1433, linear.py:543) | `validate.py:6184-6185` (`FIRST_STEP_ALIGNMENT` alignment check on executed first steps) | validation |
| `first_step_reads_along` | `_compose` (step_constants.py:1708) | first-step module |
| `first_step_excluded`, `UnsupportedFirstStepError` | `_rule` refusals | first-step module |
| `Transform.first_step`, `action_ratio` | `_Entry.response/step` (step_constants.py:1656,1666); `action_law` also `finite_width.py:254`, `calculus.py:988` | first-step module; `finite_width` is a separate (width-limit) consumer of `action_law`, not of `first_step` |
| `StepResponse`, `drawn_*`, `spectral_response`, `muon_spectrum_response` | imported lazily by `calculus.py`, `update_norms.py`, `filter_transforms.py`, `relative.py`, `newton_schulz.py` (inside `first_step` bodies only) | module-internal use; the lazy imports make the first-step module a dependency of transform classes but not of any derive call |
| `gradient_spectrum`, `stein_shared`, `muon_rank_cap_range` | within step_constants only (and `tests/step_constants_cases.py:1542`) | diagnostic |
| `step_correlation` | tests, `experiments/sde_post_filter.py` | test-only (0.2) |
| claims area StepConstants (Lean) | `claims/step_constants.py` generates `formal/TensorEngine/Generated/StepConstants.lean`; `Rule.verification` credit | formal ties to the first-step module's constants; not to derived coefficients |

Therefore: ON the coefficient path = none of the numeric first-step system. The coefficient path's step-1 content is system (B):
`validate.first_updates/first_update/first_scales` (exponents of the step-1 update, compared to measured rows),
`Optimizer.first_step_probe` / `check_rank_one` / `step_one_rank` (rank of the first update; can refuse or select rank "auto"), and
`onset.gradient_tracked` (read by step_constants, defined in onset). Whether any of (B) sizes eps (`solve.size_eps`, `EPS_DAMPED_ONSET`)
is outside this census; `validate.first_step_eps_crossed` (2229) reads solve's eps and states "which the theory does not locate".
So the numerical O(1) first-step constants never feed a coefficient; they audit rules and report gains (`group_constants` equal-gain
lr multipliers) for experiments. The engine's job "ends at coefficients" (CLAUDE.md): `group_constants` computes an lr ratio from
first-step gains, i.e. a coefficient-like output with no coefficient-path caller (CONJECTURE: candidate for deletion or for a
principled place, not a time-calculus input).

## 5. Suspected engine bugs / inconsistencies (all UNEXECUTED, CONJECTURE)

S1. Adam eps negligibility is a silent premise. `step_constants()` takes no eps (line 1609 comment "eps unused", `DEFAULT_EPS`),
`Elementwise.first_step` and `_executed_first` run at eps = 0, and `StepConstants.stated` (:1449-1477) lists data, rules, ratios,
inputs, probes, init, betas but not the eps premise; only the module docstring states it (:39). The response docstring says "a damping
not small only lowers it" (calculus.py:1626-1635), so the value is an upper bound, but the report does not say so. With the mean loss
(`loss_ms = raw/rows^2`, :1745) |g| shrinks like 1/rows while a user's eps is fixed, so for large B*T eps/|g| grows: the sign
step's `grad_l1` overstates the step exactly where the time axis (B) matters. Not a numeric bug; a missing stated assumption.

S2. Muon response drops the Newton-Schulz eps, rank-cap bracket keeps it. `muon_spectrum_response` uses t_j = s_j/||G||_F (:1156)
while the executed `orthogonalise` divides by ||G||_F + eps; `muon_rank_cap_range` (:1175) uses `(s/(frob+eps))^2`. Inconsistent
within one module; with the same 1/rows loss scaling ||G||_F can approach `NEWTON_SCHULZ_EPS` at large batch. Relative error ~
eps/||G||_F (small), nothing flagged.

S3. `gradient_spectrum` has no size cap but `gradient_matrix` does (DRAWN_ENTRIES at :1204 vs :1059-1071). The SVD of a rows x cols draw
runs unchecked (K << cols builds `(rows x K) @ (K x cols)` dense); at LLM widths this is the heavy-compute hazard the PC rules forbid
running, and drawn steps (NorMuon, Adafactor with K >= 2, Balanced) refuse at > 2^24 entries (e.g. 4096 x 11008), so the first-step
calculator cannot answer for the shapes where the time calculus needs it. Width wall, not a time-axis item.

S4. Shared seed. `gradient_spectrum`, `stein_shared` and `gradient_matrix` all use `default_rng(0)` (:1067,1132,1207): the same realisation
of the gradient is reused for the gain, the Stein ratio and the drawn step, so errors are correlated across what `ParamStep` treats as
independent factors (`ratio_closure`, `coupling`). Combined with `DRAWN_STEP`'s own statement ("within O(1/sqrt(rows cols))", :1005-1013)
this is a small-shape hazard (vectors, heads of width 64). Also `softmax_draws` seed 0 and `pair_moments` seed 1 (feature_softmax.py:461)
are reused across all rows/layers.

S5. Lion's bias-correction call has an ignored result. calculus.py `Elementwise.filtered` (Lion branch, ~1596-1607):
`_bias_correction(state, "m", b2)` is called for its state side effect; the returned correction is dropped and m is never read
corrected. Matches torch Lion (no bias correction), but the call is dead except for the counters; CONJECTURE nit.

S6. Stale / unattached consumer claim. `claims/schedules.py:396` lists `step_correlation.decay_correlation_factor` as a `used_by` of claim
`weight_decay_equilibrium` (d), but no engine code calls it (0.2), so the claim's coupled-decay K_a factor is not applied by
`weight_decay` (calculus.py:296). If coupled weight decay with correlated steps is on the coefficient path, the correlation inflation
is missing there. Needs a check of `weight_decay`'s body (only a grep for `correl` was done).

S7. First-step lr factor ignores schedules / warmup. `ParamStep.lr = group["lr"]/base_lr` (:1797) is per unit base lr; a warmup
factor at k = 1 and any step-1 `beta` clock render (`base_betas=betas`, :1611) are not read: for bias-corrected Adam harmless
(cancels), but AdEMAMix reads `self.mixture(1, betas[0])` (filter_transforms.py:178) from base betas, not the group's rendered betas
(`group["betas"]` is stored in `_Entry.betas` and passed; so it is the rendered ones: PROVED passed at :1797, `self.betas`).
No bug; recorded as the closest item to time-axis input.

S8. Batch B: no incorrect entry found. B enters (i) K via `StepContext.uses/coherence`, (ii) `loss_rows` (loss seed), (iii) the
population-vs-noise ratio in `expected_l1` (:776-779). Possible concern: `GradientLaw.mean` is a B-independent population mean whose
sign is shared by all entries (`population_gradient`, :745-757, "softmax linearised at its uniform point"), so at large B the Adam
step 1 gain tends to `entries * |mean|` (all entries aligned) while measured steps include second-order effects; that is the
`DataLaw` skew assumption, stated through `data.statements()`. No bug.

## 6. Reuse notes for the time calculus (CONJECTURE)

- The step-1 constants collapse every time axis, so they are a poor probe of the time algebra; what they contribute is the B-through-K
  law (K = B*T effective uses, `coherence`) which belongs to the many-tokens / Q = B*T question, and the sign-vs-linear distinction
  (degree-0 vs degree-1 response in the gradient scale) the calculus already carries as `step_degree`.
- A law calculus through Ein / Co / Red would replace the ~560 mechanical hook lines and the Stat-transfer block (a, ~1000 lines), but
  not the spectral / drawn / sampled steps (c, d, ~700 lines), which are RMT numerics with `DRAWN_STEP` stated.
- Since nothing on the coefficient path consumes these, deleting or relocating them changes no derived coefficient; what it would drop is
  test/experiment coverage (`tests/step_constants_cases.py` et al.) and the Lean StepConstants claims' downstream use.

## 7. Ten-line summary

1. `step_constants()` / `StepConstants` / `group_constants` have no caller in `tensor_engine/` or `tools/`: tests and `experiments/step_group_constants.py` only.
2. `Primitive.first_step` (32 hooks, 1085 lines + ~110 helper lines) is read only by `_rule` and `latent.py:155`; `Transform.first_step`/`action_ratio` only by `_Entry`.
3. The precedent's "diagnostic, only `_rule` reads it" is verified, with the addition that transform responses and `StepResponse`/`drawn_*` are lazily imported by `calculus`, `update_norms`, `filter_transforms`, `relative`, `newton_schulz` for their `first_step` bodies only.
4. `step_correlation.py` (208 lines) has no engine importer; `claims/schedules.py:396` names a consumer (`decay_correlation_factor`) that nothing calls.
5. A second "first step" system (validate.py 2208-2262, 2872-2960, 3979; `first_step_probe`) is exponent-level validation plus a rank check; it is the only first-step content near coefficients.
6. Adam step 1: engine computes sign(g) (eps = 0, bias corrections cancel b1, b2), gain `expected_l1`, size sqrt(nonzero); eps placement matches torch (after the corrected root); time inputs: none but K = B*T.
7. SGD: gain = ||G||_F^2 = size^2 (`expected_f2`); Muon: gain Sum s_j p^5(s_j/||G||_F), size sqrt(Sum p^5^2) on a fixed-seed draw, NS eps dropped.
8. Sampled deciders: gradient draw `rng(0)` (spectrum, Stein ratio, drawn steps), `softmax_draws` rng 0 x 20000, pool Gram rng 1 x 20000, keymask top-k rng 0, depth_read `key_share` rng 0, latent randomized QMC; the only counting decider is `muon_rank_cap_range` (no engine caller).
9. About 20 of 32 hook bodies (~560 lines) and the Stat-transfer block are mechanical law propagation; softmax/sink/attend/contract/pool/norm/sinkhorn/feature_softmax are not.
10. Suspected (unexecuted): eps negligibility not in `stated` (S1), NS eps dropped from `muon_spectrum_response` (S2), `gradient_spectrum` uncapped vs `DRAWN_ENTRIES` refusal (S3), one shared seed across gain/Stein/drawn (S4), stale `used_by` for `step_correlation` (S6).

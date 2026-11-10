Audited read-only at `7ca4241e1`. No tests, builds, Lean commands, or repository writes.

The four named candidates are confirmed. Of the **43 registered primitives**, `score_bias` and `scan` lack limit overrides; `unfold` always raises; feature concatenation and buffer-backed RoPE raise conditionally. There are additional gaps below.

Two older notes need correction:

- Dead branches are now pruned: `tests/test_tp_reference.py:573` explicitly verifies this.
- `derive_in_limit_regime` now calls `at_measurement` before deriving (`tp/reference.py:98`). Missing counts remain possible for particular layouts, but “all traced graphs lack base uses” is no longer a justified blanket diagnosis.

Paths below are relative to the repository. In the table, **P** means `tensor_engine/primitives/`, **T** means `tensor_engine/tp/`. “Shared owner” means those changes should be assigned together because they modify the same representation or execution machinery.

| Gap | Difficulty | Principal files | Shares-code-with |
|---|---|---|---|
| G1. Indexed `score_bias` | Medium | P/score_bias.py, T/tape.py | G14 |
| G2. Fixed-axis `scan` | Low–medium | P/scan.py | G13 |
| G3. `unfold` and spatial layouts | Medium | P/unfold.py, spatial_transform.py, spatial_pool.py | G8, G9, G12 |
| G4. Feature concatenation | High | P/concat.py, T/tape.py, program.py | G11–G13 |
| G5. RoPE buffers and fixed scale/offset tables | Medium; conditional on buffer law | P/rope.py, scale.py, offset.py, T/program.py | One owner for all three |
| G6. Grouped position softmax | Low | P/feature_softmax.py | G14 |
| G7. Normalization over executed axes or groups | Medium | P/norm.py, T/tape.py | G8 |
| G8. Binding L2 clamps | Medium | P/norm.py, T/series.py | G7, G9 |
| G9. Tied leading maxima | Medium | P/spatial_pool.py, T/select.py, tape.py | G3, G8 |
| G10. Width-growing graph inputs | Medium; requires input-law contract | T/reference.py, program.py | G11–G13 |
| G11. Positive width powers other than one | High | T/tape.py, program.py, updates.py, spaces.py | G4, G10, G13 |
| G12. Parameter views and ambiguous index-space attributes | High | T/program.py, spaces.py, tape.py, frontend.py | G3, G4, G13 |
| G13. Correlated fluctuations and covariance transport | High; general CLT remains research | T/tape.py, program.py, updates.py | G4, G10–G12 |
| G14. Operations on masked scores | Medium | T/program.py, P/base.py, affected primitives | G1, G6 |
| G15. Lion and nonstandard Adam estimators | Medium–high | calculus.py, T/limits.py, updates.py | G16, G19–G21 |
| G16. Optimizer filters, normalizers and grafts | High | filter_transforms.py, relative.py, update_norms.py, calculus.py, T/limits.py | G15–G24; one optimizer-state owner |
| G17. Shampoo/Kronecker | High | calculus.py, T/limits.py, updates.py | G16, G18 |
| G18. SOAP/Rotated | High; degeneracies need care | calculus.py, T/limits.py, updates.py | G17 |
| G19. Balanced updates | High | update_norms.py, T/updates.py | G15, G16 |
| G20. Newton–Schulz of Sign(M) | High | update_norms.py, T/updates.py | G15, G16, G21 |
| G21. Dual directions | Medium–high | dual.py, unit_ball.py, T/limits.py | G15–G20 |
| G22. Sphere constraints | High | T/program.py, limits.py, updates.py | G16, G23, G24 |
| G23. Stiefel and spectral-ball constraints | Research for general grown matrices | T/program.py, gaussian.py, updates.py | G22 |
| G24. Forward-time embedding norm balls | Medium–high | norm_ball.py, T/program.py | G12, G22 |
| G25. Exact Taylor degree budget | High | T/series.py, tape.py | G8 |
| G26. Width-varying dropout | High; requires richer probability semantics | P/dropout.py, T/series.py, program.py | G13 |
| G27. Saturating maps with growing inputs | Medium for forward limits; research for general gradient moments | T/series.py, P/act.py, softmax.py, activations.py | G9, G13 |
| G28. Routing with a `Mono` top count | Low for fixed top count | P/route.py | G11 |
| G29. Missing objective specifications | Medium; requires explicit semantics | T/reference.py, program.py, finite.py, validate.py | G10 |
| G30. Preflight rejects parameters that never step | Low | T/reference.py | G15–G24 |
| G31. Sweep skips and base-size construction | Medium | experiments/tp_reference.py, experiments/fuzz/run.py | Shared runner owner |

### Common mathematical and testing contract

For fixed batch, positions, depth and training horizon, fixed-size gathers, reductions and nonlinear maps act on the **joint limiting coordinate vector**. They do not require independent positions. NETSOR+ supplies empirical moments; transpose reuse requires the NETSOR⊤ conditioning correction. Adaptive entrywise updates use the nonlinear-outer-product extension. These are the relevant frameworks in [TP I](https://arxiv.org/abs/1910.12478), [TP III](https://arxiv.org/abs/2009.10685), and [TP IVb](https://arxiv.org/abs/2308.01814); repository source anchors are in `docs/papers/tp1.md`, `tp3.md`, and `tp4b.md`.

The formulas below are implementation derivations, not claims that those papers prove every fluctuation extension proposed here.

For every implementation:

- Compare deterministic primitive values and VJPs directly with executed PyTorch operations on the same arrays.
- Compare stochastic limits using closed-form moments or the shipped `GraphModel`/`EngineOptimizer` finite-width computation, including joint covariance where relevant.
- Evaluate retained series at finite widths; do not assert a manually supplied exponent.
- Add reference-plumbing coverage in `tests/test_tp_reference.py`.
- Replace applicable refusal tests and update `NO_LIMIT`/`VALUE_CHECKED` in `tests/test_tp_primitives.py:1118`.
- Restoring one feature removes that blocker only. It must not automatically turn its rows into `agree`.

Only `results/tp_reference/REPORT.md` is present locally; its numerical tables are explicitly historical. Exact changes in row counts require a new cloud sweep.

## G1. Indexed `score_bias`

1. **Now.** `P/score_bias.py:109–110` replaces the inherited bias limit with `Primitive.limit`. `T/reference.py:77` therefore rejects the whole graph before execution. `tests/test_tp_primitives.py:1143` records the exclusion.

2. **Correct limit.** Write the fixed gather as
   \[
   (Ab)_{qkh}=\mathbf1_{\{I_{qk}\ge0\}}b_{I_{qk},h},\qquad y=s+Ab.
   \]
   Its adjoint is
   \[
   \bar b_{rh}=\sum_{b,q,k:I_{qk}=r}\bar y_{bqkh},\qquad \bar s=\bar y.
   \]
   This is exact finite-dimensional linear algebra. Unequal bucket exposures change the scatter-add counts; they do not prevent a limit. Growing broadcast dimensions require the tape’s true-sum scaling.

3. **Changes.** Implement `ScoreBias.limit` using `model.param`, a fixed gather node and `Tape.add`, following `Bias.limit` and `Tape.linear_map`. Preserve source metadata and implement the actual scatter adjoint. Add mask support jointly with G14. An index of `-1` means “no added bias,” not automatically “masked score.”

4. **Tests.** In `test_tp_primitives.py`, compare values, input gradients and table gradients against `torch_ops.indexed_bias` with repeated buckets, unused buckets, `-1`, shared scalar bias and per-head bias. Test that a bias constant across a softmax row has exactly zero loss gradient. Include a finite training comparison.

5. **Rows.** Removes declared `score_bias` exclusions; creates biased-score forward/change/gradient rows and table-update rows, plus downstream attention rows.

6. **Risks.** Dropping repeated-index accumulation, confusing batch/query/key axes, or incorrectly treating the table entries as independently redrawn per pair.

## G2. Fixed-axis prefix sums and products

1. **Now.** `P/scan.py` defines no `limit`; the exclusion is `test_tp_primitives.py:1145`. The graph builder already restricts scans to fixed extents (`scan.py:77–81`).

2. **Correct limit.** A prefix sum is \(y_q=\sum_{j\le q}x_j\), with \(\bar x_j=\sum_{q\ge j}\bar y_q\). A prefix product is
   \[
   y_q=\prod_{j\le q}x_j,\qquad
   \bar x_j=\sum_{q\ge j}\bar y_q\prod_{\substack{k\le q\\k\ne j}}x_k.
   \]
   These are finite linear/polynomial maps of jointly represented variables. Products remain defined at zero factors. Different prefix rows can have different leading orders.

3. **Changes.** Add `Scan.limit`. Use `model.linear_map` for sums. Unroll products with tape slices and bilinear multiplication, following `DeltaRule.limit`; do not use one homogeneity degree for all prefix rows or truncate the polynomial after second order.

4. **Tests.** In `test_tp_primitives.py`, compare `cumsum`/`cumprod` and autograd on position and fixed-feature axes. Include zero factors, negative factors, several retained orders and a vanishing input whose later prefixes first appear above quadratic degree.

5. **Rows.** Removes declared scan exclusions and enables scan-containing graphs under all supported optimizers.

6. **Risks.** Computing derivatives by division by \(x_j\), losing later prefix orders, or extending this rule to a growing scan axis without a separate process limit.

## G3. `unfold` and spatial-layout restrictions

1. **Now.** `P/unfold.py:113–118` always raises. `unfold.py:35–37` additionally rejects missing layouts, including merged-tap spatial unfolds. `spatial_transform.py:129–138` requires particular canonical layouts; `spatial_pool.py:183–189` imposes channel/rank restrictions.

2. **Correct limit.** A fixed-window gather is \(y=Ux\), where \(U\) copies coordinates, possibly repeatedly. Thus
   \[
   K_y=UK_xU^\top,\qquad \bar x=U^\top\bar y.
   \]
   Overlap covariance is retained automatically by gathering the same particle coordinates. Padding/resizing/cropping is an affine map \(Ax+c\): apply \(A\) to every series coefficient and add \(c\) only at order zero.

3. **Changes.** Introduce a shared physical-layout adapter for these three primitives. Implement `Unfold.limit` through the executed gather and exact adjoint. Extend `output_layout`/`axis_links` to represent merged channel/tap storage explicitly. Follow `Reshape.limit`, `LimitModel.map_axes` and `fixed_map`; keep malformed-layout checks.

4. **Tests.** Replace `test_unfold_limit_rejects` in `test_tp_primitives.py`. Compare tensor and spatial unfold, overlapping windows, padding, dilation, stride, split/merged taps and VJPs with `Tensor.unfold`/`F.unfold`. Extend existing spatial-layout tests to verified physical layouts.

5. **Rows.** Enables windowed/spatial graphs currently rejected at execution or index-space construction.

6. **Risks.** Materializing a width-by-width gather matrix, treating overlapping windows as independent, incorrect channel/tap ordering, or adding padding constants to lower-order corrections.

## G4. Feature concatenation

1. **Now.** `P/concat.py:307–308` rejects every feature concat. Position/key concatenation already uses `Tape.concat`.

2. **Correct limit.** The joined coordinate population is a disjoint union. For block sizes \(n_a\),
   \[
   \frac1{\sum_a n_a}\sum_i f(y_i)
   =\sum_a\frac{n_a}{\sum_b n_b}\,\mathbb E_a[f(X_a)].
   \]
   The adjoint restricts the cotangent to each block. Equal growth rates give fixed mixture weights. Unequal rates give width-dependent weights; a vanishing fraction can still carry leading energy if its entries are larger.

3. **Changes.** Implement equal-rate joins with block-aware source remapping and `Tape.concat`. For general joins, add block extents/integration weights to the coordinate representation used by reductions, Gaussian applications and update integrals. Respect `Concat.run`’s actual sum of extents; the output’s leading monomial alone is insufficient.

4. **Tests.** In `test_tp_primitives.py`, compare joins and sliced VJPs exactly. Add finite-width linear readouts after unequal-size, correlated and unequal-growth blocks. Test a smaller block with amplified entries so that discarding it fails the value oracle.

5. **Rows.** Enables feature-join graphs and downstream matrix/normalization rows.

6. **Risks.** Simply concatenating particles while retaining one uniform integration measure, identifying independent block sources, or forcing an actual summed extent into an incompatible monomial size.

## G5. RoPE buffers and fixed tables

1. **Now.** `P/rope.py:200–203` rejects buffer frequencies. `scale.py:160–166` rejects recorded fixed tables; buffer-only scales take the scalar path and omit the table. `offset.py:169–171` sends buffer offsets into `_constant(op)` without context; `_constant` raises at `offset.py:274`. `T/program.py:304` supplies no buffer resolver.

2. **Correct limit.** For known deterministic tables:
   \[
   y_i=a_ix_i+c_i,\quad \bar x_i=a_i\bar y_i.
   \]
   RoPE applies a deterministic \(2\times2\) rotation \(R_p(\omega_i)\), so \(\bar x_i=R_p(\omega_i)^\top\bar y_i\). For growing rotary width, a sufficient contract specifies the limiting joint empirical law of frequencies and coordinate features. Arbitrary width-dependent buffers need not converge.

3. **Changes.** Add one buffer/table provider to `LimitModel` and the reference caller, supporting fixed arrays and declared width families. Wire it into `Context.buffer`. Implement table scale/offset through executed broadcasting and affine tape operations. Reuse RoPE’s existing rotation path. The frontend must preserve a frequency-family descriptor when available, rather than merely a module attribute name.

4. **Tests.** Extend the buffer refusal test in `test_tp_reference.py` and table tests in `test_tp_primitives.py`. Compare fixed frequencies, standard generated frequencies, inverse rotation, position scaling, runtime table selection, division and broadcast VJPs with the real module.

5. **Rows.** Enables buffer-backed rotary/table graphs. Fixing buffer scales may also change previously emitted rows because a multiplier was omitted.

6. **Risks.** Inventing a frequency law from a name, sampling frequency and feature profiles independently when they are coupled, incorrect table selection, or replacing a nonconvergent buffer family by its base buffer.

## G6. Grouped position softmax

1. **Now.** `P/feature_softmax.py:192–193` rejects `groups`; ordinary fixed-feature softmax already runs.

2. **Correct limit.**
   \[
   p_i=\frac{e^{x_i}}{\sum_{j:g_j=g_i}e^{x_j}},\qquad
   \bar x_i=p_i\left(\bar p_i-\sum_{j:g_j=g_i}p_j\bar p_j\right).
   \]
   Each group has fixed extent, so this is a finite nonlinear map of the joint coordinate vector. No independence between positions is needed.

3. **Changes.** Remove the blanket rejection and route the executed grouped function through `model.smooth`, preserving its physical axis. Handle masked entries through G14.

4. **Tests.** In `test_tp_primitives.py`, compare values and VJPs for unequal groups, singleton groups, correlated positions and several series orders against `FeatureSoftmax.run`.

5. **Rows.** Enables grouped-edge/position-softmax graphs and their upstream gradients.

6. **Risks.** Treating groups as one normalization, forgetting singleton derivatives are zero, or mishandling all-masked groups.

## G7. Norms over executed axes or groups

1. **Now.** `P/norm.py:416` calls `_feature_statistics`; `norm.py:474–477` rejects explicit executed axes and `groups != 1`. The refusal is covered by `test_tp_limit.py:979`.

2. **Correct limit.** For a statistic over \(S\), let \(P\) subtract its mean for LayerNorm and be identity for RMSNorm:
   \[
   z=Px,\quad v=|S|^{-1}z^\top z,\quad y=z/\sqrt{v+\epsilon}.
   \]
   Then
   \[
   \bar x=P\left[\frac{g}{\sqrt{v+\epsilon}}
   -\frac{z\,|S|^{-1}\langle z,g\rangle}{(v+\epsilon)^{3/2}}\right].
   \]
   Fixed axes are summed exactly; growing axes use their empirical moments. Separate groups have separate statistics.

3. **Changes.** Resolve `Reduction.executed` and group splits into tape axes. Build statistics with exact reductions and reuse the existing epsilon/radial machinery. Follow `_normalise` and `reduction_count`, rather than assuming a trailing suffix.

4. **Tests.** Replace the executed-axis refusal test in `test_tp_limit.py`; compare BatchNorm-style batch/position statistics, nontrailing L2/RMS/LayerNorm and grouped normalization directly with `torch_ops.norm`, including gain gradients.

5. **Rows.** Enables graphs using these norm variants.

6. **Risks.** Replacing fixed-batch statistics by population expectations, averaging across groups, or using the current trailing-axis radial identity on different axes.

## G8. Binding L2 clamps

1. **Now.** `P/norm.py:423–425` rejects a clamp whenever the norm may stay bounded or vanish. Tests enforce this at `test_tp_limit.py:967`.

2. **Correct limit.** For \(f(x)=x/\max(\|x\|,\epsilon)\), the below-threshold branch is \(x/\epsilon\); the above-threshold branch is \(x/\|x\|\). At a threshold tie, the first nonzero coefficient of \(\|x(r)\|-\epsilon\) selects the asymptotic branch. A persistent exact tie must follow the executed derivative convention.

3. **Changes.** Add a branch-aware norm expansion in `Norm.limit`; use the **true** L2 sum, including growing-axis factors. Preserve lower-order terms that decide the branch. Do not implement this by changing `clamp=True` to zero epsilon.

4. **Tests.** In `test_tp_limit.py` and `test_tp_exact_zeros.py`, compare zero inputs, active clamps, inactive clamps and threshold approaches from both sides with `F.normalize` values/VJPs.

5. **Rows.** Replaces clamp run refusals with norm and upstream training rows.

6. **Risks.** Using one global leading exponent when some slices are zero, confusing L2 sum with particle sum, or choosing a smooth derivative across the threshold.

## G9. Tied leading maxima

1. **Now.** `P/spatial_pool.py:207–219` requires a unique leading winner. `test_tp_primitives.py:1339` already contains a finite-width witness whose next coefficient resolves the tie.

2. **Correct limit.** Compare candidate series lexicographically. Among equal leading coefficients, compare the next retained coefficient, continuing until resolved. Select that candidate’s entire series. The VJP scatters through the selected coordinate; persistent exact ties use the executed pooling convention.

3. **Changes.** Generalize the lexicographic machinery in `T/select.py` to pooling windows. Reuse the executed ordinary/adaptive window geometry. Replace the uniqueness-only path in `SpatialPool.limit`.

4. **Tests.** Convert the existing tied-winner refusal into an exact value/VJP test. Add ties resolved at later orders, overlapping windows, adaptive windows and persistent ties.

5. **Rows.** Enables graphs whose pooling input has copied/constant leading entries.

6. **Risks.** Selecting with an arbitrary large finite width, inconsistent overlapping-window scatter, or assuming top-k and pooling have identical persistent-tie conventions.

## G10. Width-growing graph inputs

1. **Now.** `T/program.py:427–428` rejects any growing input dimension before examining supplied inputs. `reference.py:112` generates dense inputs only at base sizes.

2. **Correct limit.** Input families need a joint empirical-law contract:
   \[
   n^{-1}\sum_i\psi(x_i^1,\ldots,x_i^k)\to\mathbb E\psi(X^1,\ldots,X^k).
   \]
   For fresh Gaussian \(W_{ij}\sim N(0,\sigma^2/n)\),
   \[
   \operatorname{Cov}((Wx^a)_j,(Wx^b)_j)\to
   \sigma^2\mathbb E[X^aX^b].
   \]
   An arbitrary base tensor does not determine this limit.

3. **Changes.** Add explicit input-law/coordinate-family inputs to `LimitModel`, `compare` and `limit_reference`. Generate particles after index-space splitting. Provide a default iid Gaussian law for generated dense growing inputs; require supplied deterministic families to declare their continuation. Register centered input sources.

4. **Tests.** In `test_tp_limit.py` and `test_tp_reference.py`, compare Gaussian, repeated, correlated and deterministic-profile inputs with closed-form Gram matrices and finite-width first-layer computations.

5. **Rows.** Enables dense-width input graphs and their training rows.

6. **Risks.** Tiling a base tensor and calling it iid, losing cross-input covariance, or silently changing the caller’s data law.

## G11. Width powers other than zero or one

1. **Now.** `T/tape.py:106–108` rejects other powers. `grows`, `sum_factor`, `sum_of`, `space` and regroup segmentation encode growth as a Boolean/count.

2. **Correct limit.** If \(n_d=b_dr^{a_d}\), \(a_d>0\), a coherent sum contributes \(r^{a_d}\); an independent centered sum contributes \(r^{a_d/2}\). A fan product has power \(\sum_da_d\). Gaussian transpose corrections use half the difference between output and input fan powers.

3. **Changes.** Introduce rational growth powers throughout `Layout`; retain a separate Boolean “grows.” Replace counts by summed powers in `GrownMatrix`, finite-rank/Adam updates, fluctuations and regrouping. Preserve the existing hat/Z-dot skew separation in `program.py:183–196`.

4. **Tests.** In `test_tp_parity.py` and `test_tp_transpose_reuse.py`, compare exact Gaussian contractions and reused/transposed products for positive fractional and superlinear powers along integer-valued width subsequences.

5. **Rows.** Enables these dimension families. Existing compound linear-growth dimensions must remain unchanged.

6. **Risks.** Updating only the constructor guard, double-counting a flattened fan, or allowing negative powers for a dimension that eventually cannot remain a positive integer.

## G12. Parameter views and index-space ambiguity

1. **Now.** `T/program.py:479–480` rejects parameter maps on grown matrices; `program.py:492–493` rejects merged storage axes. `T/spaces.py:213–214` rejects attributes naming a dimension with two possible index spaces. Raw-layout orthogonal initialization also rejects some views at `P/base.py:183–185`.

2. **Correct limit.** A value-preserving view is an index map \(V\). A use computes \(V(W)x\); gradients return through \(V^*\), and every use updates the **same stored parameter**. For a genuine value-changing map, the adjoint is \(DV(W)^*\). Reshape/permutation maps have exact limits; arbitrary elementwise transforms of a grown Gaussian matrix need a richer operator representation.

3. **Changes.** Represent supported views as declarative index maps, not only opaque `apply` callables. Add a grown-operator view referencing its parent’s Gaussian and update state. Remap attributes by positional slots/`axis_links`; extend `ParameterMap` with reshape/index information sufficient to resolve merged axes.

4. **Tests.** Extend `test_tp_review_regressions.py` and `test_tp_transpose_reuse.py`: tied transpose, merged/split storage, repeated dimension names, sliced views and summed gradients from multiple uses. Compare to one finite stored tensor with PyTorch views.

5. **Rows.** Enables valid mapped/tied-storage graphs currently refused.

6. **Risks.** Giving each view independent weights or optimizer state, updating logical rather than stored coordinates, or accepting arbitrary value-changing matrix maps as Gaussian.

## G13. Correlated fluctuations and covariance transport

1. **Now.** `T/tape.py:270` rejects a fluctuation used with its own summands; `tape.py:172` rejects lost/renamed derived-source axes. `program.py:644` rejects partially coherent fluctuation RMS estimates. RMS-only transport raises in `position_reduce.py:205`, `spatial_pool.py:224`, `spatial_transform.py:154` and `unfold.py:116`.

2. **Correct limit.** These need different levels of machinery:
   - Fixed-map transport requires the joint covariance: \(Z\mapsto AZ\) gives \(K\mapsto AKA^\top\).
   - Reindexing must move the same random variable, not create a new draw.
   - Self-contractions need conditional correlations. For
     \[
     Y_i=n^{-1/2}\sum_jS_{ij}x_j,\quad S_{ij}\stackrel{iid}{\sim}N(0,1),
     \]
     \[
     \frac1{m\sqrt n}\sum_{ij}S_{ij}x_jY_i=\frac1m\sum_iY_i^2\to q,
     \quad q=\lim n^{-1}\sum_jx_j^2.
     \]
     Treating the two appearances of \(S\) as independent incorrectly gives zero.

3. **Changes.** One owner must replace dimension-name-only fluctuation metadata with indexed source/dependency records. Carry joint readout samples or covariance through fixed maps. Add Gaussian-conditioning contractions for the supported reused-source cases. Replace `(exponent, RMS)` transport where covariance is required. Preserve explicit refusals for unsupported general CLTs.

4. **Tests.** Extend `test_tp_parity.py`, `test_tp_transpose_reuse.py`, `test_tp_lora.py` and the fluctuation-refusal tests in `test_tp_primitives.py`. Use the identity above, exact Gaussian covariances and finite contractions, including mapped/reused sources.

5. **Rows.** Enables affected growing-head attention/reuse graphs; recovers LLN-only fluctuation rows through reductions and spatial maps. Some existing orders may change.

6. **Risks/theory boundary.** Parity proves symmetry, not independence or a CLT. The repository explicitly leaves general trained-reader, growing-output and some nonsmooth/singular-kernel fluctuation laws open. Do not remove the guards globally on the strength of one Gaussian witness.

## G14. Masked-score closure

1. **Now.** `T/program.py:580–582` rejects masked inputs unless the primitive sets `limit_masked`. Only selected primitives do.

2. **Correct limit.** Supported operations must act on extended-real scores. Examples: adding a finite bias preserves \(-\infty\); reshaping moves its mask; grouped softmax normalizes visible entries. Multiplication is not universally closed: zero times \(-\infty\) requires an explicit semantic decision.

3. **Changes.** Add mask rules only for verified closed operations: indexed bias, finite offsets, appropriate scales, gathers/views, concatenations and grouped softmax. Carry the transformed mask separately from finite coefficients. Keep the generic rejection for operations without a valid extended-real rule.

4. **Tests.** In `test_tp_primitives.py`, compare masked execution and VJPs with literal `-inf` PyTorch tensors. Include singleton visible sets and the executor’s treatment of empty rows.

5. **Rows.** Enables graphs with valid operations between key masking and softmax.

6. **Risks.** Setting `limit_masked=True` while operating on masked entries as zeros, or accepting an operation that produces NaNs in actual execution.

## G15. Lion and other Adam estimators

1. **Now.** `calculus.py:1277–1279` permits only damped plain Adam. Lion, power-two damping, factored moments, row/column moments and resolved Adam-mini have no limit rule.

2. **Correct limit.** At fixed horizon, these are functions of coordinate histories and moments:
   \[
   m_t=\beta_1m_{t-1}+(1-\beta_1)g_t.
   \]
   Lion uses \(\operatorname{sign}(\beta_1m_{t-1}+(1-\beta_1)g_t)\) before its separate state update. Row/column estimators replace \(g_{ij}^2\) by the corresponding conditional coordinate expectation. Factored estimation uses the actual EMA row/column sums and their total, as `SecondMoment.update` executes.

3. **Changes.** Generalize `AdamRunning`/`AdamPairs` to history transforms with shared row/column statistics. Add proper `limit_rule` dispatch. Match power-two epsilon placement and bias corrections. Convert stored/effective damping using the transform’s damping degree; the existing single multiplier division is Adam-power-one-specific.

4. **Tests.** In `test_tp_limit.py` and `test_tp_reference.py`, compare several steps against `Transform.execute`/`EngineOptimizer` on explicit matrices and factor-generated finite matrices. Include zero entries, rank-one sign identities and unequal row energies.

5. **Rows.** Enables these optimizers when explicitly included in a sweep. The current SGD/Adam/Muon sweep otherwise remains the same.

6. **Risks.** Wrong Lion update order, substituting an expectation of a ratio for a ratio of represented statistics, or incorrect damping units.

## G16. Optimizer wrappers, filters and grafts

1. **Now.** `Wrapper` intentionally inherits the default refusal (`calculus.py:659–662`, `566–568`). Missing rules include `AdEMAMix`, `Corrected`, `Relative`, `UnitRMS`, `Clipped`, `PostSecondMoment` and `Grafted`.

2. **Correct limit.** Compose their executed maps:
   \[
   \begin{aligned}
   \text{Corrected: }&c_t=(1+a)g_t-ag_{t-1}\quad(c_1=g_1),\\
   \text{UnitRMS: }&u'=\gamma u/\operatorname{RMS}(u),\\
   \text{Clipped: }&u'=u/\max(1,\operatorname{RMS}(u)/d),\\
   \text{Grafted: }&u'=\|u_1\|_F\,u_2/\|u_2\|_F.
   \end{aligned}
   \]
   Relative steps use the current weight RMS and recorded initial RMS; post-moments maintain the executed EMA of block-averaged \(u^2\). AdEMAMix adds its uncorrected slow EMA to the inner numerator.

3. **Changes.** Refactor `LimitRule` so an inner rule can expose its direction, state, action and norm before applying lr/multipliers. Add compositional rules in the owning transform modules. Follow `Linear`, `AdamEntrywise` and `FiniteRank`; preserve shared samples and histories.

4. **Tests.** Add composition tests to `test_tp_limit.py` and reference dispatch tests to `test_tp_reference.py`, using the shipped finite optimizer for multiple steps, zero directions, active clipping, weight-relative changes and grafts with different components.

5. **Rows.** Adds reference coverage for wrapper optimizers, including NorMuon once its inner/post-moment rules exist.

6. **Risks.** Normalizing the accumulated update instead of the current direction, applying multipliers twice, using independent draws for graft components, or dropping literal execution floors without documenting the limit convention.

## G17. Shampoo/Kronecker

1. **Now.** `Kronecker` (`calculus.py:2084`) inherits `Transform.limit_rule`’s refusal.

2. **Correct limit.** At fixed horizon, gradients have finite-factor representations. If the accumulated left statistic is \(L=DCD^\top\), choose an orthonormal basis \(U\) of its factor span. Then
   \[
   (L+\epsilon I)^{-p}
   =U(U^\top LU+\epsilon I)^{-p}U^\top
   +\epsilon^{-p}(I-UU^\top).
   \]
   Apply the corresponding left/right operators to momentum. Refresh schedules hold these operators between refreshes. This is exact algebra on finite Gram matrices.

3. **Changes.** Add a Kronecker limit rule in `T/limits.py` and shared factor-span spectral utilities in `updates.py`. Follow `Orthogonal.grown_step` and `muon_core`, retaining every historical factor needed by the statistics and momentum.

4. **Tests.** In `test_tp_limit.py`, compare several finite steps, refresh intervals, asymmetric powers, damping and rank-deficient histories with `Kronecker.execute`. Include momentum outside the current statistic span.

5. **Rows.** Enables Shampoo runs in the fixed-use regime when added to the runner.

6. **Risks.** Treating the whole history as the current gradient’s span, ignoring complement damping, or replacing the actual finite-refresh algorithm by an instantaneous spectral rule.

## G18. SOAP/Rotated

1. **Now.** `Rotated` (`calculus.py:2261`) has no limit rule. Executed behavior is at `calculus.py:2433–2458`.

2. **Correct limit.** Compute the EMA Gram eigenbases \(Q_L,Q_R\), then
   \[
   \tilde g=Q_L^\top gQ_R,\quad
   v_t=\beta_2v_{t-1}+(1-\beta_2)\tilde g_t^2,
   \]
   \[
   u_t=Q_L\frac{Q_L^\top\hat m_tQ_R}{\sqrt{\hat v_t}+\epsilon}Q_R^\top.
   \]
   At fixed horizon, active Gram spans are finite-dimensional. Crucially, the implementation leaves old \(v\) in its array coordinates across refreshes.

3. **Changes.** Reuse G17’s span/eigenbasis machinery. Track eigenvalue ordering, active coordinates and the actual refresh behavior. Do not “repair” the optimizer by rotating its old second moment into the new basis.

4. **Tests.** In `test_tp_limit.py`, compare steps before and after refresh, rank increases and nearly repeated eigenvalues with `Rotated.execute`. Use well-separated spectra for the primary convergence oracle.

5. **Rows.** Enables regular fixed-horizon SOAP cases when included in a sweep.

6. **Risks/theory boundary.** Exact eigenvalue degeneracies can make coordinatewise normalization depend on an eigensolver’s basis choice. A universal basis-independent limit is not supplied by the current graph contract; state that limitation rather than declaring all SOAP limits nonexistent.

## G19. Balanced updates

1. **Now.** `Balanced` (`update_norms.py:274`) inherits the default limit refusal.

2. **Correct limit.** Its filtered gradient is followed by a row-threshold operation and a fixed number of alternating L2 normalizations. In the growing-coordinate limit, each row norm is a conditional expectation over columns; each column norm is a conditional expectation over rows. Finite iteration count makes this a finite composition of moments and nonlinear maps.

3. **Changes.** Implement a kernel/sample-block update representation in `T/updates.py`, retaining both row and column statistics on consistent samples. Match `Balanced.balance` at `update_norms.py:389–395`, including side, threshold and iteration count.

4. **Tests.** In `test_tp_limit.py`, compare explicit and factor-generated finite matrices, both sides, zero rows, threshold-separated rows and multiple momentum steps with the shipped balance operation.

5. **Rows.** Enables Balanced optimizer references when requested.

6. **Risks.** Replacing row/column statistics by one global RMS, treating its nonlinear result as finite rank, or ignoring mass exactly at the threshold.

## G20. Newton–Schulz of Sign(M)

1. **Now.** `update_norms.py:501–502` explicitly raises “not derived.”

2. **Correct limit.** For finite-history factors, the sign matrix is the kernel
   \[
   K(d,x)=\operatorname{sign}\!\left(\sum_\ell c_\ell d_\ell x_\ell\right).
   \]
   It is generally not finite rank. A fixed number of Newton–Schulz iterations acts through kernel products, for example
   \[
   (KK^*K)(d,x)
   =\mathbb E_{D',X'}K(d,X')K(D',X')K(D',x).
   \]
   Normalize using the corresponding Hilbert–Schmidt moment and retain the executed damping.

3. **Changes.** Add a sampled kernel-operator update alongside `FiniteRank` and `AdamPairs`. Implement `SignOrthogonal.limit_rule` using it. Share samples across products, transpose actions and history.

4. **Tests.** In `test_tp_limit.py`, compare the exact rank-one sign outer product and dense multi-factor sign/NS updates, including action, transpose action and RMS.

5. **Rows.** Enables Sign-Muon and, with G16, AdaMuon references.

6. **Risks.** Passing sign factors through the existing finite-rank Muon core, resampling intermediate products independently, or assuming the polar limit for fixed-iteration Newton–Schulz.

## G21. Dual directions

1. **Now.** `dual.py:39` defines no limit rule, so all Dual variants fail preflight.

2. **Correct limit.** `UnitBall.lmo` supplies the exact cases: sign for entry balls, damped line normalization for row/column balls, and a polar/declared orthogonalizer for spectral balls, multiplied by the shape-dependent radius. For line blocks,
   \[
   u_{\text{line}}=r\,g_{\text{line}}/(\|g_{\text{line}}\|+\epsilon).
   \]
   Norms over growing lines become moments.

3. **Changes.** Implement variant-specific rules using G15/G17/G20 and `UnitBall.r`. Preserve `Dual.direction`’s governing-use rescaling. Keep max-norm convex-solve variants separately gated until their limiting optimization problem is represented.

4. **Tests.** In `test_tp_limit.py`, compare line, sign and spectral directions/actions with `Dual.execute`; include rectangular matrices, flipped orientation and zero blocks.

5. **Rows.** Enables supported Scion/Dual variants when swept.

6. **Risks.** Dropping the shape radius, applying one governing norm to incompatible slices, or claiming a generic convex-solve limit from a single norm formula.

## G22. Sphere constraints

1. **Now.** `T/program.py:93–97` rejects every non-`None` manifold.

2. **Correct limit.** For radius \(R\), the executed step is
   \[
   W^+=R\frac{W-\eta U}{\|W-\eta U\|},
   \quad
   \|W-\eta U\|^2=\|W\|^2-2\eta\langle W,U\rangle+\eta^2\|U\|^2.
   \]
   A normalized step first replaces \(U\) by \(RU/\|U\|\). Row spheres apply this separately to each row/column. Euclidean tangent projection is \(G-W\langle W,G\rangle/R^2\).

3. **Changes.** Carry constraint state separately from the inner transform. Implement explicit parameters first; then add full-weight/update inner products and radial rescaling for grown operators. Match `_direction`, `_step_matrix` and `_retract` in `torch_optim.py`.

4. **Tests.** In `test_tp_limit.py`, compare multiple raw/normalized sphere steps with `EngineOptimizer`, including nonzero radial gradients and per-row radii. Test tangent Euclidean steps independently before general norm-constrained tangent solvers.

5. **Rows.** Enables HyperP/nGPT-style sphere references once their inner transforms are supported.

6. **Risks.** Omitting \(\langle W,U\rangle\), using the current norm as a fresh radius, or substituting Euclidean tangent projection for a different norm’s steepest tangent direction.

## G23. Stiefel and spectral-ball constraints

1. **Now.** The same `program.py:95` rejection includes `Stiefel` and `SpectralBall`.

2. **Correct computation.** Explicit matrices have exact projections:
   \[
   \Pi_{\rm Stiefel}(W)=\frac{R}{\sqrt{\min(m,n)}}UV^\top,\qquad
   \Pi_{\rm ball}(W)=U\operatorname{diag}(\min(s_i,R))V^\top.
   \]
   These follow directly from the SVD. General grown matrices additionally require the joint limiting spectral/operator law; a Gaussian initialization plus finitely many updates is not handled by simply projecting a small gradient core.

3. **Changes.** Implement explicit-matrix projections and their initialization semantics first. For grown matrices, introduce an appropriate non-Gaussian operator backend and prove the needed spectral approximation/continuity conditions before enabling the case. Stiefel initialization must not remain `GaussianMatrix`.

4. **Tests.** In `test_tp_limit.py`, compare explicit constraints against `EngineOptimizer`, including initial projection and spectral-ball nonbinding/binding cases. Grown support needs finite-width operator-action and spectral-distribution oracles.

5. **Rows.** Recovers explicit constrained cases; general grown cases remain honestly out of reach until the backend is established.

6. **Theory boundary.** The repository does not establish the general constrained training limit. This is a research prerequisite, not evidence that the field has no such limit. Singular spectra, projection thresholds and general tangent solvers prevent a blanket ready-to-code rule.

## G24. Forward-time embedding norm balls

1. **Now.** `T/program.py:267–269` rejects any parameter carrying `NormBall`.

2. **Correct limit.** A read column is changed in place:
   \[
   w_j^+=w_j\min(1,R/\|w_j\|_p).
   \]
   For finite \(p\), a growing column’s norm is determined by its \(p\)-moment when that moment exists. Untouched columns remain unchanged; every later tied use sees the modified storage. The renormalization is a forward-time mutation, not a differentiated projection.

3. **Changes.** Implement the mutation at `applies_ball` lookup sites in `LimitModel._run`, following `norm_ball.renorm` and `GraphModel` execution order. Resolve stored column axes through G12. Preserve optimizer moments.

4. **Tests.** In `test_tp_limit.py`, compare repeated token reads, untouched columns, tied readout uses, binding/nonbinding radii and later updates with actual embedding max-norm execution.

5. **Rows.** Removes blanket norm-ball refusals for supported moment regimes.

6. **Risks.** Renormalizing all columns, differentiating through the mutation, resetting optimizer state, or using a moment rule for \(p=\infty\), where extreme-value/logarithmic effects matter.

## G25. Taylor degree budget

1. **Now.** `T/series.py:568–573` rejects exact degrees above `DIRECTIONAL_JVP_DEGREE`—currently 12. Tests cover degree-50 refusal.

2. **Correct limit.** For \(x(t)=\sum_kx_kt^k\), the desired coefficients are the finite jet
   \[
   f(x(t))=\sum_{k=0}^{D}y_kt^k+O(t^{D+1}).
   \]
   Analytic maps have those coefficients; repeated nested differentiation is an algorithmic cost choice, not a nonexistence result.

3. **Changes.** Replace the exponential nested-JVP path for supported executed operations with truncated-series AD. Implement exact recurrences for arithmetic, reciprocal, square root, exp and composed normalizers; preserve rational exponent grids and derivative metadata. Keep an explicit unsupported-operation error for opaque maps.

4. **Tests.** Extend `test_tp_exact_zeros.py` and `test_tp_review_regressions.py` with high-degree rational/geometric, exponential and sigmoid identities, plus VJPs. Compare coefficients to closed forms or independently computed exact derivatives.

5. **Rows.** Removes high-degree run refusals, often after lower orders cancel.

6. **Risks.** Raising the budget without fixing exponential cost, losing mixed terms, or pruning the first nonzero coefficient.

## G26. Width-varying dropout

1. **Now.** `P/dropout.py:237–240` rejects coordinate fading dropout and growing noise ratios. `dropout.py:228–231` also rejects fading per-example corrections outside the series window. Evaluation mode already returns identity.

2. **Correct limit.** With inverted mask \(M=B/q\),
   \[
   \mathbb EM=1,\qquad \operatorname{Var}(M)=(1-q)/q.
   \]
   For \(n\) coordinate trials and rare-event probability \(p_n\), the regimes \(np_n\to\infty\), \(np_n\to\lambda\), and \(np_n\to0\) give Gaussian, compound-Poisson and vanishing-event behavior for appropriately normalized sums. Pointwise convergence and RMS can disagree because rare amplitudes destroy uniform integrability.

3. **Changes.** Add probability-law metadata for rare events and distinguish almost-sure/in-probability orders from moment orders. Implement downstream aggregate Gaussian/Poisson rules under stated input-moment assumptions. Replace the per-example window error with explicit truncation semantics that cannot misreport a dropped leading correction as zero.

4. **Tests.** Extend `test_tp_review_regressions.py` and `test_tp_particle_noise.py` using exact Bernoulli/binomial moments, finite event enumeration and compound-Poisson characteristic functions; include gradient/update observables.

5. **Rows.** Primarily adds `noise=True` coverage. Ordinary mean-field reference runs generally remain unaffected.

6. **Risks/theory boundary.** A fixed particle mask cannot represent all these regimes. There is no universal ordinary `Series` limit with interchangeable distributional and RMS interpretations.

## G27. Growing inputs to saturating maps

1. **Now.** `T/series.py:387–389` raises `Saturated` for nonhomogeneous maps with positive input order. `program.py:848–851` stops training. Growing logits separately become a `LIMIT DIVERGES` row at `reference.py:151–154`.

2. **Correct limit.** Several forward limits exist:
   \[
   \tanh(r^az)\to\operatorname{sign}(z),\quad
   \sigma(r^az)\to\mathbf1_{z>0},
   \]
   while GELU/SiLU scaled by \(r^{-a}\) tend to ReLU, and fixed-size softmax tends to its lexicographic maximizer. But gradients require boundary-layer analysis. For continuous density \(f_Z\),
   \[
   \mathbb E[\phi'(r^aZ)^2]\sim
   r^{-a}f_Z(0)\int\phi'(u)^2\,du
   \]
   when the integral and density assumptions hold.

3. **Changes.** Add certified per-activation large-input rules in `activations.py`; dispatch from `Act.limit`/`Softmax.limit` instead of generic smooth expansion. Separate forward support from gradient-moment support. Preserve actual divergent-loss diagnostics.

4. **Tests.** In `test_tp_primitives.py` and `test_tp_limit.py`, compare deterministic separated inputs and Gaussian-integral forward/gradient moments with finite executed maps. Include softmax ties resolved by lower orders.

5. **Rows.** Allows continuation through supported saturation cases instead of truncating every later row. Actual growing-logit loss divergence must remain reported.

6. **Risks.** Setting gradients to zero from pointwise convergence, ignoring rare near-threshold coordinates, or extending the rule to `exp`/oscillatory maps without a valid limit law.

## G28. Routing with a `Mono` top count

1. **Now.** `P/route.py:661–663` rejects `top_dim is None`, although `Route.route` requires an integer `top_base_size` and records its exposure.

2. **Correct limit.** For fixed top count, the recorded reference count determines ordinary finite top-k selection and its existing normalized/unnormalized weighted sum. `reference_top` already reconstructs the count at `route.py:498`.

3. **Changes.** Either canonicalize this form into a count dimension at graph construction or evaluate its recorded base count and scale consistently in `executed_k`. Reuse existing lexicographic selection. Keep growing top counts under the appropriate growing-member theory rather than the fixed-count path.

4. **Tests.** In `test_tp_primitives.py`, compare equivalent `Dim` and fixed-`Mono` routes against exact finite top-k execution, including weight gradients.

5. **Rows.** Enables fixed-count routes represented in derivation-only form.

6. **Risks.** Evaluating the `Mono` without its recorded base count, or allowing \(k>N\) after rebasing.

## G29. Objective shape and position-count restrictions

1. **Now.** `T/program.py:741–742` requires one class axis; `program.py:770–771` rejects differing loss-position counts. The finite oracle has corresponding restrictions at `validate.py:422` and `445`.

2. **Correct limit.** Once specified, a weighted objective
   \[
   L=\sum_a\lambda_a\frac1{BT_a}\sum_{b,t}\ell_a(z^a_{bt},y^a_{bt})
   \]
   has the sum of its exact seeded cotangents. A multi-feature output needs an explicit class-axis/flattening definition. Neither the output shape alone nor “mean loss” uniquely chooses that objective.

3. **Changes.** Add an objective descriptor shared by finite and limit execution: class axes, targets, reduction and per-loss weights. Preserve the current equal-count objective as the default. Expose the already-supported `LimitModel.train(loss_grads=...)` capability through the reference/compare layer for explicit fixed cotangents.

4. **Tests.** In `test_tp_limit.py` and `test_tp_reference.py`, compare differently pooled loss heads and explicit class layouts to a directly written PyTorch objective and autograd.

5. **Rows.** Enables explicitly specified multihead/multiresolution objectives.

6. **Risks.** Silently choosing sum-of-means versus a global mean, or changing only TP so its finite oracle executes a different loss. Without an objective definition, this is missing semantics, not a mathematical nonexistence result.

## G30. Preflight checks transforms for parameters that never step

1. **Now.** `T/reference.py:80–85` checks every `p.trainable`. Actual construction instead skips the transform when the rendered rule has `lr is None` (`program.py:293–299`).

2. **Correct limit.** A parameter explicitly omitted from stepping stays at initialization. Its forward law does not require an update-transform rule. With zero initial optimizer state, an identically unstepped parameter needs no hidden momentum evolution.

3. **Changes.** Make `declared_gaps` consume the derivation/rendered rules and check only parameters whose execution takes a step. Keep the same criterion in preflight and `LimitModel`.

4. **Tests.** In `test_tp_reference.py`, compare a live but unstepped parameter using an unsupported assigned transform against the same frozen finite graph. Include a genuinely stepped parameter to ensure its refusal remains.

5. **Rows.** Removes false whole-run transform exclusions without adding a new optimizer implementation.

6. **Risks.** Equating “zero gradient this step” with “never stepped”; momentum can continue moving a previously active parameter.

## G31. Sweep skips and base-size construction

1. **Now.** `experiments/tp_reference.py:153` records timeouts as skips. Its shared `_time_cap` rejects Windows at `experiments/fuzz/run.py:114–115`, and SIGALRM cannot reliably interrupt native operations. `generic_bases` uses a greedy regroup adjustment and raises at `tp_reference.py:77–86`. Resume filtering at `:196–198` skips every graph already recorded, including failed/skipped ones.

2. **Correct computation.** These are execution/fixture gaps, not missing mathematical limits. Regroup bases must solve
   \[
   \prod_{d\in\text{input}}b_d=\prod_{d\in\text{output}}b_d
   \]
   simultaneously, subject to declared extents. A timeout says nothing about existence of the limit.

3. **Changes.** Use a disposable child process per timed task with a parent-enforced deadline and replacement after termination. Solve regroup-size constraints together rather than mutating them greedily. Key resumability by code/settings/optimizer identity and support retrying unsuccessful records without duplicating successful rows.

4. **Tests.** In `test_tp_reference_runner.py`, test jointly satisfiable overlapping regroup constraints against actual reshape entry counts. Test timeout/retry bookkeeping with tiny synthetic workers; execute those tests only in the cloud.

5. **Rows.** Recovers currently skipped execution coverage and prevents stale unsuccessful records from hiding newly implemented support. This is the route to reassessing the report’s capped/hung cases.

6. **Risks.** Killing unrelated workers, accepting inconsistent bases, changing declared exact extents, or appending duplicate observations that inflate summary counts.

## Refusals that should remain, and items that are not calculator gaps

- **Growing counted rank at fixed batch is a valid refusal.** `T/compare.py:234–244,588` prevents comparing a full-rank derivation with a fixed-\(BP\), fixed-horizon program. `derive_in_limit_regime` changes the derivation being checked. Testing growing batch/positions requires a separate data/process limit and must preserve this distinction.
- **Only width is taken to infinity.** Other axes in `program.py:275` are fixed ratios. A joint depth/sequence/head-axis limit needs its own limit prescription; the report’s \(r^0\)-versus-\(r^0\) observations do not validate those axes.
- **Unsettled derivations and undetermined coefficients are not evidence of calculator nonexistence.** `program.to_scalar`, `parameterize`, and reference exception triage correctly avoid manufacturing coefficients.
- **`SubleadingUndefined` is generally correct.** `T/subleading.py:24–30` refuses to label an absent, algebraic or mixed-origin term as a specific CLT correction.
- **Malformed layouts, inconsistent bases, missing inputs/targets, invalid replica counts and unregistered sources remain errors.** Fix valid represented layouts through G3/G12; do not disable validation.
- **`predict` and `first_step` refusals are separate APIs.** Numerous primitive hits concern moment prediction or step-constant estimation; `limit_reference` does not call those hooks as its primitive execution rule.
- **Coverage assertions currently overstate execution coverage.** `VALUE_CHECKED["unfold"]` points to a refusal test, and the comment above `NO_LIMIT` says the dictionary is empty when it is not. Update these alongside the implementations.
- **F3/F8/F11 are not automatically missing primitive rules.** Their nondegeneracy, onset and transient disagreements must retain their current evidentiary status. Adding calculator coverage cannot legitimately relabel them as agreements.
# Making the slow tests faster without weakening coverage

Reviewed `origin/master` at `bbf02df8f5`, read-only. No tests, derivations, builds or Python were run. Proposed times are engineering estimates on one worker.

**The first three units are the priority.** Together they cost 6,596 seconds. Their common expensive dependency is certified numerical integration for softmax moments. There is a credible route to recovering roughly 6,400 seconds without changing a single statistical acceptance criterion.

An important timing qualification comes from commit `40cc6599b8`. The spread check increased from 23.2 to 4,302.9 seconds, and the attention-moment test from 13.2 to 1,217.9 seconds. Routing, HDiT and fused slices retained earlier timing rows. In particular, two expensive fused-slice tests were subsequently deleted without reducing its recorded seconds.

## 1. `test_spread_attention_check.py` — 4,302 s

**Guarantee.** `validate.spread_attention` controls false refutations under fixed and varying seed scales, detects excessive query initialization, attributes failures to exactly the affected normalizers and their consumers, respects causal masking, and distinguishes unavailable evidence from confirmation. It checks both shipped graphs and actual user modules.

**Cost.** The conspicuous 400-trial simulation is misleading. Its 1,600 calls use `Replayed`, which supplies predictions directly. They perform 8,000 small tensor executions, with no derivation or quadrature inside that loop.

The expensive path is the real-model checks:

- `validate.py:6111–6167` requests the predicted RMS of the **scores**.
- `ShippedModel.predicted_rms` and `UserModule.predicted_rms` invoke `GraphModel.predicted_rms`, which walks the entire graph.
- `defn/laws.py:_average` computes attention output moments through `attend.query_gram`, `softmax.RowLaw.pairs`, `_pattern_coefficients`, `softmax_moments._entry` and `_laplace`.
- `gauss_quad.nested` calls the verified core on a missing `quad_table` entry.

The sink graph is especially suspicious. Its unscaled eight-dimensional contraction gives approximately √8 score RMS, with sink zero and causal lengths 1–16. The checked-in table contains matching-looking sink cells only through length 3. Each new length requires multiple certified integrals. My estimate is that almost all of the additional 4,280 seconds goes here.

**Change.**

1. Extend `tensor_engine/quad_table.json` using the existing `quad_table._shift_replies` generator for the actual missing requests from these builds, including refinement levels. Group requests sharing the translated grid. Preserve the exact request digest and core-source stamp.
2. Add a demand-driven prediction option to `GraphModel.predicted_rms`. Pass the required score names from `spread_attention`. Stop after the last required execution, retaining earlier attention outputs wherever later scores depend on them. In particular, the sink graph needs no weighted-output moment at all.
3. Use one module fixture for the ordinary transformer derivation. Reuse the existing `one_layer` fixture for constant-score tests. In the module test, store the clean `spread_attention(module)` result once instead of calling it twice.

Keep the 400 trials and five seeds initially. The simulated statistic is a log of an average of unequal-degree chi-square variables, compounded by a lognormal seed scale. A Student-t distribution alone is not its exact null. The existing power requirement stays intact.

**Estimated time: 25–75 s.**

**Risk.** Exact table replies preserve numerical semantics. A shortened prediction walk must respect repeated blocks, recorded notes and upstream dependencies. Keep a small differential comparing requested predictions with a full prediction on ordinary, repeated and sink graphs. The table extension alone is the lowest-risk first change.

## 2. `test_attend_init_moments.py` — 1,217 s

**Guarantee.** The init predictor propagates token-collision correlation through RoPE and the query-key contraction. The measured correlations of `q_rope`, `v_rope` and `scores` agree with predictions, and the calibrated bands exclude the former erroneous prediction of zero. `W_q` starts at exactly 1/4 correlation.

**Cost.** `_measure` creates ten models, each calling `_model`, `derive_for` and `parameterize`. The derivation cache may already absorb repeated solves. The decisive cost is the final `model.predicted_rms(T, with_rho=True)`.

The graph uses a fixed unit contraction factor and head dimension 16, producing approximately RMS 4. The prediction continues past `scores` into a causal attention with 32 distinct row lengths. The table contains only a handful of nearby RMS-4 requests for very short rows. The observed 13.2 → 1,217.9 second regression fits this explanation closely.

**Change.** Derive and render once, initialize a fresh model for each original seed, and predict only through `scores`.

```python
d = derive_for(graph, ADAM)
rules = parameterize(d, ADAM)
shape = Shape(base, {"width": 1.0}, {})

for seed in range(10):
    torch.manual_seed(seed)
    model = GraphModel(graph, d, rules, shape).double()
    # Existing ID generation, forward recording and _rho measurements.

predicted = model.predicted_rms(T, with_rho=True, through="scores")
```

`through` is a proposed option. The graph and its derivation remain complete. Stop only the prediction traversal. Alternatively, extend the exact quadrature table as above.

Keep all ten seeds, width 256, batch 256, sequence 32 and `bands.mean(..., tests=3)`. This preserves the original operating point and exclusion of zero.

**Estimated time: 8–25 s.**

**Risk.** No change to the asserted quantities. Downstream weighted-output prediction is separately exercised by `test_attention_block_grid.py::test_an_attention_block_derives_in_every_gauge_and_optimizer` and `test_the_unit_constant_carries_the_ids_gram_across_positions`. Exact table extension also preserves the full original traversal.

## 3. `test_feature_softmax.py` — 1,077 s

**Guarantee.** Feature-axis softmax rules and executed derivatives, frontend and builder refusals, mixed-ray domain restrictions, certificate and export behavior, guard enforcement by loaded rules and code generation, and finite-size forward sharpness corrections.

**Cost.** Most of the 42 tests are small structural examples. The expensive candidates are lines 543–565 and 581–587, which call `sharpness_deviation` seven times across controls and refusals.

`primitives/feature_softmax.py:465–494` derives each graph and constructs a model per ratio. It consumes one scalar RMS, but `FeatureSoftmax.predict` simultaneously computes:

- `sqrt(mean_sum_p2(n, x) / n)`
- `correlation_map(n, x)(rho)`

The latter can construct a `MehlerSeries`, calculate polynomial energies and extend through degrees 4, 8, 12 and 16, with certified nested integrals for distinct weight moments. None of those correlation coefficients enters the requested forward offset.

Some relevant table cells already exist. Exact-RMS misses and refinement requests need confirmation. The historical serial measurement in `docs/todo.md:1479` was 56 s, making this a strong optimization candidate.

**Change.** Extract the existing scalar calculation into one shared `weight_rms(n, x)` function. Make `sharpness_deviation` request the upstream logits' per-layer RMS and apply that same function at the target softmax. Preserve the graph's multiplier, layer pooling, rounding refusal, exponent correction, regression and premise.

```python
logits = model.predicted_rms(seq, batch=batch, through=source)[source]
weights = [weight_rms(n, x) for x in logits]
pooled = math.sqrt(np.mean(np.square(weights)))
```

Keep full prediction for upstream operations that require correlations. Preserve grouped-softmax refusals. Populate missing second-moment table cells using the existing generator.

Retain explicit correlation coverage in `test_softmax_moments.py`, especially `test_the_enclosure_holds_the_two_key_quadrature`, `test_uncorrelated_rows_overlap_by_the_mean_weights_and_equal_ones_by_one` and the Parseval tests.

**Estimated time: 35–100 s.**

**Risk.** The shortcut must preserve all applicable scale factors and documented refusal behavior. Differential-test its RMS against full prediction on supported cases. If the full predictor's unrelated refusal is intentionally part of the API contract, prefer table extension alone.

## 4. `test_behaviour_dump.py::test_derivation_behaviour_matches_golden[replica_kimi_k3_hyperp]` — 1,193 s

**Guarantee.** Byte-identical derivation output for the reduced Kimi K3 replica under HyperP, including coefficients, intermediate exponents, issues, assumptions, crossovers, coherence bands, coupled rules, verification summaries and exposure. All eight gauge/training-scale renderings matter.

**Why one derivation takes twenty minutes.**

`tools/behaviour_dump.py:_replica_dump` traces once and calls `derive_for` once. The replica is already reduced to one KDA and one MLA layer, on four axes. Its golden contains 60 parameters and 142 forward entries.

One public derivation invokes a substantial search:

1. `solve._derive` iterates derived propagation shares. `_derive_with` iterates forward scales and trained stream reads.
2. `_solve_rows` constructs stability and desiderata LPs. `_couplings` discovers coupled components and attempts a certified atlas.
3. The actual golden records exhaustion of the 256-work-unit atlas budget for `(experts, granularity, width)` with inits held.
4. The three-axis fallback uses 19 interior rays, six finite-difference neighbors per ray and 12 additional boundary rays. That is **145 ray solves** for one component, before extra enforcement and certification work.
5. Each ray calls `_solve_axis` and `evaluate_at` on a projected graph. `_resolved` runs forward/change fixed points, backward sweeps, attainment and earliest-layer readings.
6. The golden explicitly records divergence with floated crossed-fan inits. `_derive` retries with them held.
7. Six sampled expert rules trigger `_sampled_readers` at exactly its 64-point limit. Each corner can require another evaluation, other-gradient-scale evaluation and epsilon/onset recurrence.

`docs/todo.md:661–668` records a historical improvement from 1,453 to 478 s for Kimi HyperP, with `_sweep` previously accounting for 49% and HiGHS just 3–7%. The older 401,073-LP profile in `docs/research/engine_speed.md` is for a different Kimi configuration. It should not be attributed directly to this replica.

**Change.** Keep the golden and all its inputs untouched. Optimize the engine.

- `solve._delta_readings` keys symbolic evaluations on op identity and the entire assumptions token. Record the assumptions and graph attributes actually read by `Symbolic.run`, and replay only on exact matching reads. Recompute attainment gaps in their current context.
- Share exact `onset._recurrence.boxed_state` evaluations within the derivation across sampled corners and brackets when their inputs coincide. Include the graph, factors, zero-init growth, scales, forward maps, lower corners, alignment, earliest-layer state and provenance in the key. Replay recorded effects.
- In `earliest_layer`, precompute the held forward state and structural-zero information, then visit only the active block for the forward sweep. Preserve external backward contributions, copy flows and gradient floors.
- Validate against the current golden, actual solve certificates, `claims_read`, regime logs and memo-disabled execution. `tests/test_rule_memo.py` already provides relevant differential patterns.

The solver already memoizes LPs, graph projections, evaluations and portions of the held retry. Adding another generic cache around `derive_for` will not accelerate its first cold call.

**Estimated time: 650–950 s**, with considerable uncertainty. No safe order-of-magnitude test-only reduction is evident.

**Risk.** Incorrect reuse can silently change a certificate, premise or refusal. Cutting rays, lowering the atlas budget, skipping the floated attempt or replacing the live derivation with frozen rules would weaken this test.

## 5. `test_routing.py` — 1,231 s

**Guarantee.** Routed support, exposure, effective counts, router and expert coefficients, normalization and top-one behavior, selection margins and flips, coupled-axis diagnostics, epsilon transfer boundaries, frontend lowering, optimizer execution, balancing state and actual routed gradients.

**Cost.** This is a broad suite with 94 direct `derive_for` call sites, plus helpers and parametrization. Many inputs genuinely differ. `docs/todo.md:1479` records a serial 859 s measurement with no individual 430 s test.

Other significant work includes `_inverse_coherences`, which processes approximately 132 million dense member-position entries across its four designs, twice for the weighting variants, with autograd. The uniform sign-coherence tests separately use 4,000 trials.

**Change.**

- Introduce cached clean fixtures for `topk_moe`, the common effective-batch trace at lines 923, 951 and 1001, and `_trace(router, normalize, k)`. Cache clean derived results by complete configuration and optimizer. Reuse the Adam result already obtained inside the optimizer loops at lines 2794 and 2843.
- Change `_moe_derived` from `@copied` to a read-only `@cache` where callers only inspect results. Copy explicitly for mutations and isolate planted faults. Existing `derive_cache` already shares eligible exact calls, so expect incremental savings.
- In `_inverse_coherences`, retain the executed route and autograd, but accumulate sufficient statistics directly. For each gradient tensor `o`, the signed numerator is exactly `o.sum(1).abs().sum()`. Accumulate this, `o.square().sum()` and `count_nonzero(o)` across chunks. This removes large masked gathers and concatenations while preserving each chunk's estimator and degrees of freedom.
- Keep the nonlinear score/value controls and the selected-count operating points. The exact binomial oracle `_signed_mean` already replaces simulation of the reference law. A proof of that law alone would not check executed gradient routing.
- Preserve the 16 patched/unpatched derivations in `test_routed_sum_coherence_moves_no_coefficient_along_granularity` until structural equivalence of their inputs is established. The optimizer and gradient reading can genuinely affect them.

**Estimated time: 800–1,050 s.**

**Risk.** Read-only fixture sharing requires discipline around mutated graphs and monkeypatches. The sufficient-statistic identity changes floating-point summation order slightly. Compare the existing and optimized measurements on identical draws without changing the band.

## 6. `test_hdit.py` — 1,027 s

**Guarantee.** HDiT width rules, independent stack depths, joint width/depth envelopes, trained versus initial gradient sizing through zero gates, automatic stack discovery, and precise frontend execution diagnostics.

**Cost.** Approximately eight distinct HDiT derivation configurations plus the ordinary-transformer control. The multiple-axis and coupled-envelope solves, repeated earliest-layer sweeps and split-gradient evaluations are the likely dominant work. The image is already only 16×16.

The two hand-built derivations already have module fixtures. `declared_stacks` already caches its two configurations, but deep-copies the large result on every call. The two P155 parameter cells independently repeat `_at_other_scale` for each gate configuration.

**Change.**

- Replace `@copied` on `declared_stacks` with a read-only fixture holding `(trace, d, rules, other_scale)`. Compute the other-scale reading once per gate mode. Preserve both parameter-cell assertions.
- In the stack-discovery test, retain both actual traces and compare their complete derivation inputs with a sound structural comparison. If identical, one derivation establishes equality of every rendered coefficient. Otherwise retain both solves.
- Extend `rule_memo.scope()` across the whole `solve.derive` call, as `derive_for` already does, so the post-solve slice and epsilon evaluations can reuse eligible evaluations.
- Apply the block-local earliest-layer optimization from Kimi. HDiT has three streams, making it a particularly useful beneficiary.

Keep the four-axis test. Separate two-axis derivations cannot establish its trained-stream and mixed-ray guarantees.

**Estimated time: 650–900 s.**

**Risk.** Graph equivalence must include initialization, counts, stated conditions and stack structure. Comparing op names or tensor shapes alone is insufficient. Fixture sharing alone is unlikely to produce a dramatic reduction.

## 7. `test_fused_slices.py` — 1,030 s

**Guarantee.** Fused versus separate maximality, gauge equivalence, row-block update sharing, optimizer-specific epsilon sizing, unsupported splits, detached slices, packed projections and actual optimizer-step slopes.

**Cost.** Two independent sources.

- Each full derivation can perform split-graph construction, `parts.row_block_steps`, `parts.check → below_maximum → solve.maxima_alone`, both gradient scales and split onset recurrences.
- `test_slices_move_at_their_realised_steps` calls `slope_null.slopes` for four conditions, eight independent sets each. That is 32 complete `module_conformance` calls and **448 seeded model-size executions**. Each computes class probes, gradient signals, decay effects and symbolic own-row comparisons. The assertion consumes only one hidden-slice delta row.

The recorded 1,030 s also includes work removed in commit `3eab55d7c9`, which deleted two full slope experiments.

**Change.**

1. Cache clean traces by architecture, slicing, bias, output projection, token shape and dtype. Cache `pooled`, `Packed` and `tied_halves` derivations by complete configuration. Use the existing `_attention_with_output` result in the balanced-slice test. Keep fresh derivations for instrumented or planted cases.
2. Pass one `parts.Slices` instance throughout `solve.labelled_eps_readings`. Currently two calls to `slice_gradients`, one to `slice_steps` and another `slices_of` can reconstruct equivalent split graphs. Their differing identities defeat `_evaluated` reuse.
3. Factor a requested-delta measurement path from `validate._module_measured`. Retain `_initialised`, actual `Traced.param_groups`, `EngineOptimizer.step`, the declared loss, the same before/after recordings, and the existing first-step exponent reading. Skip class-specific perturbations and unrelated symbolic own-row calculations when only `("delta", a)` is requested.
4. Preserve the eight original seed groups, all widths, float64, Adam epsilon 10 and the Muon one-token widths 64–512. Fit each group with the existing `validate.fit` semantics and keep `Mean.within` and `Mean.rejects`, including the 99% power requirement.

For SOAP's rank statistic, the gradient is a sum of at most `batch * tokens` outer products. Consequently the RMS of its retained singular values equals its Frobenius norm divided by `sqrt(batch * tokens)` in exact arithmetic. This removes the full SVD if the rank bound is established for the executed use. The potential saving is small.

**Estimated time: 300–600 s**, including the prior test deletions.

**Risk.** A focused measurement path could miss incidental failures in unrelated class probes. Retain a differential against full module conformance for each distinct measurement regime and existing `test_module_conformance.py` coverage. Preserve separate cache entries for float64 and patched execution.

## Ranked recommendations

The first implementation should extend the verified quadrature table for the exact missing requests and establish demand-driven moment prediction. This addresses the largest regression through a common mechanism, with the strongest equivalence argument. The existing `test_gauss_quad.py` source-digest and sampled-reproduction checks should remain in force.

Estimated aggregate time after all changes is **2,468–3,700 seconds**, versus 11,077 recorded seconds. That projection includes stale historical timing rows and unverified solver improvements. The first three units account for the most credible savings.

| Rank | Unit | Old s | Proposed s | Principal change | Confidence |
|---:|---|---:|---:|---|---|
| 1 | `test_spread_attention_check.py` | 4,302 | 25–75 | Exact quadrature cells and score-only prediction | High |
| 2 | `test_attend_init_moments.py` | 1,217 | 8–25 | Stop prediction at scores, reuse derivation | High |
| 3 | `test_feature_softmax.py` | 1,077 | 35–100 | RMS-only sharpness calculation and exact table coverage | Medium-high |
| 4 | `test_fused_slices.py` | 1,030 | 300–600 | Focused delta measurement and shared split evaluations | Medium |
| 5 | `replica_kimi_k3_hyperp` | 1,193 | 650–950 | Exact symbolic-read and recurrence reuse | Medium-low |
| 6 | `test_hdit.py` | 1,027 | 650–900 | Shared readings and block-local sweeps | Medium-low |
| 7 | `test_routing.py` | 1,231 | 800–1,050 | Clean configuration reuse and sufficient statistics | Medium-low |
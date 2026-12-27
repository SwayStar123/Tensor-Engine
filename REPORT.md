# Tensor Engine test suite review

Across 200 assigned files, the estimated saving is **7196.8 worker-seconds** (17.3%). The largest expected reductions come from lineage probes, witness scheduling, replica reuse and Gaussian quadrature.

**VERIFY** applies to every after time and saving. This is a static review of the changes against `bbf02df8f5`. No tests, Python, Lean, builds or benchmarks ran locally. Use the cloud run to check behavior, time and peak memory before relying on these numbers.

## How to read the estimates

Before times sum the recorded seconds in `tests/file_times.json` by file, including each separately scheduled item. The ten whole-second labels in the brief total 41,650 s. The recorded tenths total 41,655.2 s. Each estimate credits only work expected to disappear, leaving time for the remaining distinct solves, executions and teardown. Unchanged files retain their baseline. Summed worker time does not predict elapsed time on 14 workers.

## What keeps the checks valid

- Share inputs only when the rule reads the same graph, optimizer, settings and assumptions. Give changed claims and solver inputs their own solves. Use fresh model state or constructor-order redraws for sampling. Copy documents and rule mappings before damaging them.
- Exact moments replace draws only where the integrand permits it. Orthogonal sign columns integrate quadratic responses. The paired log-slope error is linear, so a zero-mean grid with identity covariance gives its variance and expected squared standard error. The competing power must produce the exact wrong factor.
- The lineage grid retains the 8× ratio and all 256 paired draws. A half-order error in RMS multiplies squared growth by eight. The adjusted band must separate those alternatives. Keep original sizes where the finite-count correction or a growing intermediate matters.
- In `test_propagation.py` the removed random scalar iteration exercised only its own formula. At fixed total T, solving x = min(A, B + T − x) gives x = min(A, (B + T)/2). Each such function is ½-Lipschitz, so their maximum with constant K is also ½-Lipschitz. The contraction theorem gives a unique fixed point. The shipped solver still runs from multiple independent starts.
- No tolerance was widened. Keep the published timing and memory tables unchanged here. The witness batches use their first case’s existing scheduling ID. Merged replica checks retain the surviving IDs. VERIFY the actual collection, per-unit memory, 1,200 s ceiling and hour projection on the cloud run.

## File review

All times are in seconds. A dash in the edit column means the existing implementation was retained. Two edited files receive no estimated time credit.

### W1

| File | Edit | Before | After · VERIFY | Protected behavior | Cost and coverage rationale |
|---|:---:|---:|---:|---|---|
| `tests/test_rulecheck_differential_corpus.py` | — | 6167.7 | 6167.7 | Lean and Python must agree on rule values, effects, refusals, sweep convergence and bounds. | Keep all 12 disjoint shards. Each already deduplicates queries, uses one Lean batch and supplies shared branch and attribute evidence via disk cache. |

### W2

| File | Edit | Before | After · VERIFY | Protected behavior | Cost and coverage rationale |
|---|:---:|---:|---:|---|---|
| `tests/test_lineage.py` | Yes | 4785.0 | 2900.0 | Correlated-source refusals, stated assumptions, init moments and coherent versus CLT growth. | Reuse models with fresh graph-order draws. Stop predictions at scores. Use two causal rows for structural checks and one key for squared ReLU, retaining 4,096 tokens and excluding independent-product energy. Thirteen pure growth cases quarter the two-axis area, retaining 256 pairs, 8× growth and an explicit half-order separation check. Keep finite-size controls at original endpoints. |

### W3

| File | Edit | Before | After · VERIFY | Protected behavior | Cost and coverage rationale |
|---|:---:|---:|---:|---|---|
| `tests/test_generality_audit_lean.py` | Yes | 2339.6 | 1430.0 | Attainment witnesses, premise coverage and refusal reasons | Batch 209 witness and configuration cases in eights to amortize teardown. Keep all inputs and checks, label batches by the first original ID and attach the failing case. VERIFY memory and worker switching. |
| `tests/test_claims_clt.py` | Yes | 171.6 | 157.0 | Gaussian covariance and limit fluctuations | Share linear setup and redraw in constructor order into float64 storage. Preserve all powers, widths, seeds and controls. |
| `tests/test_interval_upper.py` | Yes | 156.9 | 131.0 | Gradient bounds and cancellation | Share model D, patch after deriving and clear onset state before the plant. Omit updates after the final measured gradients. Same losses, widths, draws and bands. |
| `tests/test_sinkhorn_first_step.py` | Yes | 126.5 | 126.0 | Certified first-step correlations | Construct each map once for both endpoints. Keep every execution, referee and refusal check. |
| `tests/test_first_step_mhc.py` | — | 118.3 | 118.3 | Pinned mHC gains and refusals | Shared case helper already passes a derivation per seed. Preserve both optimizers and all calibrated misses. |
| `tests/test_stream_sweeps.py` | Yes | 109.5 | 104.0 | Stream type reads and scale limits | Gather aliases, match alternatives and candidate reads in one syntax-tree walk. Keep alias closure, plants and both replica caps. |
| `tests/test_precision_stagnation.py` | Yes | 100.2 | 41.0 | Stalled schedule tails | Reuse seed-zero noise across ten schedules per format, with separate weight updates. Cache exact Gaussian cutoffs. Same casts, steps, counts and Bonferroni bands. |
| `tests/test_update_norms.py` | Yes | 92.4 | 91.0 | Newton–Schulz modes and learning rates | Compute both sums from the same million-term spectra. Reuse full-rank rates. Preserve degrees, draws and tolerances. |
| `tests/test_unread_positions.py` | Yes | 80.1 | 79.0 | Read support through concatenation | Deduplicate concrete extent tuples within each symbolic case. The pullback reads only those sizes. Check each distinct preimage. |
| `tests/test_delta_rule_memory_laws.py` | Yes | 67.3 | 62.0 | Rank-one memory energy | Integrate the linear scan’s squared response using orthogonal sign columns with identity second moment. Keep all theta values, 80 steps and the wrong-scale control. |
| `tests/test_closed_forms.py` | Yes | 63.0 | 54.0 | Activation and derivative moments | Locate roots and kinks once per function and variance. Keep independent 30-digit integrals for all powers and absolute moments. |
| `tests/test_effective_positions.py` | Yes | 56.5 | 53.0 | Effective position counts | Memoize independent quadrature by ordered occupancy. Keep every assignment, probability and simulation control. |
| `tests/test_eps_gated.py` | — | 55.2 | 55.2 | Gated epsilon scaling | All seven distinct solves and both gains need the second scale as an independent comparator. |
| `tests/test_capture.py` | Yes | 53.5 | 52.0 | Rank-one capture and persistence | Share clean block solves. Changed claims, key shifts and ledger faults retain their own probes. |
| `tests/test_compounding_bias.py` | Yes | 42.0 | 39.0 | Optimizer bias and rounding onset | Share GPT solves and matched Adam exponents. Keep optimizer-specific laws, invalid inputs and rounding trials. |
| `tests/test_setup_path.py` | Yes | 39.6 | 39.0 | Setup and stock class refusals | Cache clean exports per optimizer and deep-copy before corruption. Reload and re-export independently. |
| `tests/test_conformance_se.py` | Yes | 33.6 | 32.0 | Paired slope uncertainty | Integrate quadratic log-slope variance on 18 symmetric coordinate points in place of 6,000 simulations per power. Check both exact variance and the wrong-power factor. Keep pooled and tail-rate simulations. |
| `tests/test_tangent.py` | Yes | 33.6 | 31.0 | Constrained step optimality | Use the same independent entries LP optimum as both bounds. Share tied setup. Keep gaps, seeds, SLSQP and raw controls. |
| `tests/test_tp_norm_tail.py` | Yes | 30.3 | 27.0 | Norm-tail gradient refusals | Use the same solve for finite and limit paths. Skip gradient tracking for forward samples only. Keep all rows and epsilon cases. |
| `tests/test_claims_attention_limit.py` | Yes | 28.3 | 27.5 | Attention training and feature learning | Share the 40,000-row seed-zero limit. Use fresh programs for seed one and finite runs. |
| `tests/test_claims_elementwise.py` | Yes | 24.7 | 23.0 | Primitive and adjoint moments | Integrate low-degree moments exactly using symmetric pairs, Gaussian nodes and orthogonal signs. Check covariance, fourth moments, execution and autograd. Keep nonlinear samples. |
| `tests/test_finite_width.py` | Yes | 24.1 | 20.0 | Width crossovers and refusals | Reuse the Adam head and collision law. Preserve separate declarations, refusal inputs and other optimizers. |

### W4

| File | Edit | Before | After · VERIFY | Protected behavior | Cost and coverage rationale |
|---|:---:|---:|---:|---|---|
| `tests/test_conformance_coverage_replica.py` | Yes | 2048.5 | 1540.0 | Release coverage and premise refusals | Plant each refutation on a copy of the 8× reading and reuse declared branches. Keep both replicas, all sites, cells and 8×, 16× and 32× checks. Allow for cold work moving from six retired nodes. |
| `tests/test_frontend_cases_undet.py` | Yes | 251.9 | 249.0 | Underdetermination and uniqueness | Share fused-QKV tracing only. Adam and Muon solves, certificates and trade-offs stay distinct. |
| `tests/test_init_law.py` | Yes | 208.2 | 193.0 | Initialization and Haar statistics | Reuse GPT and MLP setups. Copy the rule mapping for the mutant and keep each draw, layout, band and loss. |
| `tests/test_weight_decay.py` | Yes | 157.3 | 140.0 | Decay radius and gauge | Reuse clean transformer and MLP solves per optimizer. Render every radius and gauge. Solve plants independently. |
| `tests/test_depth_coherence.py` | — | 126.7 | 126.7 | Depth factors and rates | Each solve reads a different branch or coherence premise. Fixed-branch graphs are already shared. |
| `tests/test_first_step_shared_scores.py` | Yes | 119.2 | 34.0 | Shared key bias gains | One Adam rendering with identity guards. The validator copies rules for each of 800 hashed first steps. Retain gain and known-miss bands. |
| `tests/test_assumption_reach.py` | Yes | 109.9 | 81.0 | Statement coverage and reporting | Share clean analyses and distinct check readings, projecting each onto every statement. Keep real CLI and planted runs. |
| `tests/test_constants.py` | Yes | 102.5 | 65.0 | Activation enclosures and unit scales | Use exact ReLU moments, symmetry and Gaussian integration by parts for GELU. Pair nodes for remaining 30-digit references. Same powers, scales and preset draws. |
| `tests/test_held_rules.py` | Yes | 89.3 | 88.0 | Held init diagnostics | Render clean two-stage rules once for both reports. Re-solve bound, movement and refusal plants. |
| `tests/test_eps_damped_onset.py` | Yes | 81.2 | 75.0 | Epsilon sizing and onset | Share transformer and attention solves per optimizer. Keep recurrence faults, mismatch and schedule checks. |
| `tests/test_norm_init_certificate.py` | Yes | 73.3 | 64.0 | Stream norm certificates | Share clean stream setup and the fixed-depth GDN trace. Preserve all rows, mixers, seeds and growing-depth refusals. |
| `tests/test_optimizer_references.py` | Yes | 59.7 | 58.0 | NorMuon rates and paper discrepancies | One Adam reference serves both imposed-branch ranks. Check unanimity over hidden members of each optimizer. |
| `tests/test_lint_gauge.py` | Yes | 56.2 | 52.0 | Loss gauges and placements | Share the Adam attention control across three readings. Retain changed placement, SGD and sphere cases. |
| `tests/test_objectives.py` | Yes | 53.8 | 46.0 | Loss reductions and targets | Key setup by builder, objective and optimizer. Keep new finite and limit models for every measured gradient. |
| `tests/test_regimes.py` | Yes | 52.8 | 46.0 | Primitive regime declarations | Use the same seven solves to check both declared sets and ordered runtime reads for every op. |
| `tests/test_frozen.py` | Yes | 42.1 | 35.0 | Frozen parameters and LoRA | Reuse clean rules and pretraining-specific traces. Keep separate model, gradient, initialization and group checks. |
| `tests/test_precision_range.py` | Yes | 38.7 | 30.0 | Storage ranges and cast fractions | Share MLP storage rows and lookup solves per readout and optimizer. All casts, draws and batches remain. |
| `tests/test_rulecheck_differential_deltas.py` | — | 37.8 | 37.8 | Delta queries | Imported tests execute distinct comparisons in the shared differential helper. No local work to remove. |
| `tests/test_lean_differential_order_one.py` | — | 31.9 | 31.9 | Order-one Lean correspondence | One elaboration already handles all cases. Retain the dependency currency check. |
| `tests/test_relative.py` | Yes | 29.3 | 23.0 | Relative update and decay | Render the init-radius rules once per gauge, outside the parameter loop. Keep every wrapper and weight. |
| `tests/test_geometry.py` | Yes | 27.0 | 26.0 | Preset geometry | Share the solve by stream and optimizer. Render each gauge and execute every preset. |
| `tests/test_mlp_width.py` | Yes | 25.6 | 14.0 | MLP width references | Reuse one set of tables for eight independent paper comparisons. Preserve all discrepancies. |
| `tests/test_core.py` | — | 23.8 | 23.8 | Core protocol and fallback | Keep distinct import environments because a combined check can hide missing imports. Retain heap, warning and conservative paths. |

### W5

| File | Edit | Before | After · VERIFY | Protected behavior | Cost and coverage rationale |
|---|:---:|---:|---:|---|---|
| `tests/test_rule_findings_grid.py` | Yes | 898.6 | 886.6 | Gain and lerp dominance | Decode one shared payload per graph instead of five. Check optimizer keys and every verdict. Credit only read savings. |
| `tests/test_tp_primitives.py` | Yes | 490.5 | 470.0 | TP scan, ALiBi and dropout | Share fixed setup and derivations. Preserve separate tapes, gradients, refusal and saturation controls. |
| `tests/test_streammix.py` | Yes | 374.6 | 320.0 | Mixing and depth rules | Share read-only mHC results by tie, epsilon and optimizer. Classify all Sinkhorn reads once. Derive changed assumptions separately. |
| `tests/test_lean_differential_term.py` | Yes | 289.7 | 280.0 | Term values and cotangents | Batch 11 hand cases into eligibility and value queries. Keep per-op autograd, VJP checks and exclusions. |
| `tests/test_frontend_reach.py` | Yes | 250.9 | 231.0 | Feature-map drift and concatenation | Use four deterministic traces in place of 40. Exact RMS ratios are seed-independent. Doubling the input exposes failure to reuse base data. Compare six spellings with one direct reference. |
| `tests/test_muon_rank.py` | Yes | 187.6 | 169.0 | Rank regimes and crossovers | Reuse undeclared rank controls and counted graph geometry. Run invariant fixed-rank and horizon checks once. |
| `tests/test_attention_block_grid.py` | Yes | 167.4 | 73.0 | Shared-token Gram contribution | Reuse unit scales. Redraw constructor-order parameters for all 300 seeds. Keep tokens, band and missing-Gram alternative. |
| `tests/test_provenance.py` | Yes | 147.6 | 129.0 | Lineage and damping | Share read-only solves with distinct damping keys and one graph per repeated source. Every draw and control remains. |
| `tests/test_solve_lp.py` | Yes | 115.8 | 106.0 | Conflict deletion and solver independence | Share the first 20 seeded clean systems with steered tests. Retain both 80-system oracles and all five witness variants. |
| `tests/test_dropout.py` | Yes | 105.9 | 102.0 | Dropout training and probability noise | Reuse the private generator’s training batches across widths and probability samples across slope and level checks. Preserve all masks, seeds and bands. |
| `tests/test_primcheck_coverage_a.py` | — | 98.4 | 98.4 | Primitive coverage witnesses | Nested collection and witness replay live in shared replay and audit helpers. Keep the full check. |
| `tests/test_claims_blocks.py` | Yes | 85.7 | 41.0 | MoE selection and output moments | Sample independent projections conditional on the shared stream RMS and the output conditional on gated hidden RMS. Same joint Gaussian law and sample counts. Training still uses matrices. VERIFY changed seeded draws. |
| `tests/test_shared_mean.py` | Yes | 82.4 | 35.0 | Coherent and centered growth | Reuse a model per ratio, redraw in graph order and widen to float64. Keep all 2,176 paired executions and tests. |
| `tests/test_o17_soundness.py` | Yes | 64.9 | 44.0 | Lift and slope enclosures | Accumulate second, fourth and sixth powers for cubic prefixes. Reuse quintic coefficients and derivative references. Same precision and points. VERIFY summation order. |
| `tests/test_rulecheck_differential_branches.py` | — | 64.4 | 64.4 | Lean flags and branch mutations | Shared helper implements all checks. Preserve distinct branch faults. |
| `tests/test_delta_mixers_gate.py` | — | 59.3 | 59.3 | Gate and damping limits | Baseline and derived rows already cached. Optimizer, clamp, cut and damping inputs differ. |
| `tests/test_tp_reference.py` | Yes | 55.2 | 53.0 | Forward requirements | Share the clean initial forward. Keep a fresh derivation per planted requirement and verify it ran. |
| `tests/test_filter_transforms.py` | Yes | 49.2 | 48.0 | Noise and persistent filter responses | Reuse a noise sequence per width, scaling fresh copies for 300 noise and 600 persistent steps. Keep independent state. |
| `tests/test_gradient_checks.py` | Yes | 46.0 | 40.0 | Gradient support and radial bounds | Share model descriptors and derive before liveness faults. Each clean or edited seed builds an independent executor and tape. |
| `tests/test_hyper_depth_tied.py` | — | 37.8 | 37.8 | Coherent tied depth | Tie, scale, optimizer and epsilon choices exercise different refusals and bounds. |
| `tests/test_readout_coherence.py` | Yes | 34.9 | 14.0 | Coherent readout response | Reuse the backward pass and normalized directions for a fixed initial state. Reevaluate every step constant, sign and witness. |
| `tests/test_claims_vardim_pl.py` | — | 32.7 | 32.7 | Variable-dimension claim limits | Quadrature and execution already cached. Keep all gate, statistic, order and ratio cases. |
| `tests/test_claim_readers.py` | — | 29.3 | 29.3 | Claim attribution | Engine scan already cached. Preserve the isolated import without torch and distinct dataflow paths. |
| `tests/test_lean_differential_sinkhorn.py` | Yes | 28.5 | 28.0 | Sinkhorn and unmasked softmax | One executable request covers all eight queries. Check each operation separately with the same seeds and tolerances. |
| `tests/test_numeric_constants.py` | — | 25.3 | 25.3 | Numeric constant boundaries | Frontend, primitive, export, load and runtime paths are independent. |
| `tests/test_claims_programs_as.py` | Yes | 24.1 | 19.0 | Empirical rates and pivot behavior | Share bootstrap indices and precompute powers. Convergence alone does not guarantee the tested slopes and tail magnitudes. Keep all controls. |

### W6

| File | Edit | Before | After · VERIFY | Protected behavior | Cost and coverage rationale |
|---|:---:|---:|---:|---|---|
| `tests/test_propagation.py` | Yes | 788.2 | 405.0 | Fixed points, budget refusal and replay | Fresh graph, solve and memo per start. Keep unlimited replay and every grid point through peak individual cost, plus peak and predecessor. Each sweep resets its budget so higher values have the same outcome. Reset only aggregate ceilings for a changed budget. See contraction argument below. VERIFY peak and warm replay. |
| `tests/test_frontend_cases.py` | Yes | 502.8 | 482.0 | T5 bias, Mamba and NeoX equivalence | Reuse the noncausal trace and rendered controls. Distinct graphs, slice checks and coefficients remain. |
| `tests/test_first_step_norm_statistic.py` | Yes | 413.5 | 314.0 | Normalizer gains and refusals | Integrate isotropic cotangent and Gaussian radius using a torch Jacobian. Resolve setup before plants and guard rule reuse by identity. Keep 48-seed gain bands. VERIFY mutants. |
| `tests/test_depthmix.py` | Yes | 333.1 | 281.0 | AttnRes rules and gradients | Cache clean traces and references by optimizer, gradient scale and query init. Keep both patched solves. |
| `tests/test_lipschitz.py` | Yes | 257.2 | 194.0 | Max and L1 Jacobian bounds | Replace 14,400 ascent steps with the maximizing radius and direction per sign class. Measure the shipped op by autograd at all sizes and floors. VERIFY the clamp boundary. |
| `tests/test_tp_grouped.py` | Yes | 241.9 | 236.0 | Grouped and routed limits | Derive before Muon spies. Keep every spectrum check, width, optimizer step, draw and fault. |
| `tests/test_compression.py` | Yes | 155.5 | 139.0 | Pooling and compressed attention | Predict init power once per graph and reuse fixed rules. All eight weight draws and bands remain. |
| `tests/test_claims_adam_batch.py` | Yes | 125.9 | 91.0 | Adam trajectories and pivots | Multiply each history block by all available forward columns. Stop prefix checks at the last observed instruction. Preserve seeds, widths and margins. VERIFY rounding and null pivots. |
| `tests/test_first_step_changes.py` | Yes | 112.5 | 103.0 | Update orders and epsilon refusals | Share clean bottleneck, unsized gate and unsettled stack derivations. Keep separate measurements and the planted comparison. |
| `tests/test_frontend_cases_broadcast.py` | Yes | 103.0 | 99.0 | Broadcast equivalence | Reuse clean rendered tables. Retrace both spellings in fault probes. |
| `tests/test_damping.py` | Yes | 95.7 | 87.0 | Step damping and upper bounds | Reuse three-step attention reports, Shampoo solve and geometry. Patch the capped sweep after deriving. Keep each mutant. |
| `tests/test_frontend_gather.py` | Yes | 85.7 | 63.0 | Fixed-map coefficients | Cache by aggregation, layout and optimizer. The fixed-map test covers the same TF Adam and Muon pairs. Keep separate SGD and Lion checks. |
| `tests/test_ray_restriction.py` | — | 79.5 | 79.5 | Ray restrictions | Shared audit already reuses its reference. Diagonals and free multipliers differ. |
| `tests/test_rulecheck_differential_grouped.py` | — | 73.5 | 73.5 | Grouped routing and positions | Imported cases include distinct lookup and sweep faults. Batching would change a shared helper. |
| `tests/test_library_api.py` | — | 59.8 | 59.8 | Lazy imports and public training API | A fresh interpreter checks operation without torch. Keep 16 separate README training runs. |
| `tests/test_read_levels.py` | Yes | 56.0 | 45.0 | Projection levels and index faults | Reuse each grid trace for readings and executions at both lengths. Keep clean and altered dropout checks on the same graph. |
| `tests/test_pretrained_pins.py` | — | 55.1 | 55.1 | Pretraining pins and refusals | Incompatible inits, structures and TP trajectories read different inputs. |
| `tests/test_forward_check.py` | Yes | 49.9 | 46.0 | Setup refusal and invalidation | Reuse denoiser and rounding references. Dataclass replacement resets the verdict state for each test. |
| `tests/test_generality.py` | Yes | 45.0 | 40.0 | User term equivalence | Cache the shipped oracle by builder and layout. Derive, execute and check gradients or refusals for every spelling. |
| `tests/test_frontend_postnorm.py` | Yes | 38.2 | 36.0 | Postnorm branch rules | Share rendering on the same traced graph. Keep independent pre-norm and execution comparisons. |
| `tests/test_batch_duration.py` | Yes | 34.3 | 33.6 | Routed schedule premises | Read parameter and schedule statements from the same derivation for each route. |
| `tests/test_transformer_width.py` | Yes | 33.0 | 30.0 | Width factors and reference rules | Share stock solves by head mode, QK norm and GLU. Keep assumption changes separate. |
| `tests/test_tp_review_regressions.py` | Yes | 30.5 | 30.0 | Dropout and depth ties | Avoid an unused mask gradient tape and reuse the cast input. Keep all 96 trials per width and training comparisons. |
| `tests/test_release_train.py` | — | 27.3 | 27.3 | Release training and transfer | Held betas, malformed groups and cold and warm comparisons need independent state. |
| `tests/test_zero_limit_loss.py` | Yes | 25.9 | 24.0 | Damped onset at a vanishing loss | Reuse the solve. Calibration only reads alpha’s held-out gradient. Every measured width and slope seed still steps the optimizer. |

### W7

| File | Edit | Before | After · VERIFY | Protected behavior | Cost and coverage rationale |
|---|:---:|---:|---:|---|---|
| `tests/test_propagation_prereg.py` | Yes | 784.4 | 630.0 | Propagation convergence and TP verdicts | Give each direct solve the standard empty-init provenance cache. Keep fresh graphs, all three starts, both optimizers and frozen snapshots. |
| `tests/test_rulecheck_differential_attributes_core.py` | — | 524.4 | 524.4 | Attribute ownership and branch witnesses | Shared corpus supplies snapshots and evidence. No separate local implementation. |
| `tests/test_rulecheck_differential_kinds.py` | — | 383.8 | 383.8 | Directional wiring mutations | Shared helper already reuses clean evaluations. Preserve a Lean mismatch per mutation. |
| `tests/test_recurrence.py` | Yes | 359.8 | 311.0 | Scan scaling, gate gaps and use counts | Share unit scan rules. The empty transform checks the direct diagnostic. For 20 direct live-W spellings only the count changes. Preserve numeric examples and both premise assertions, plus all three APIs on layout, divisor and limit controls. |
| `tests/test_primitives.py` | Yes | 251.8 | 230.0 | Premise propagation | Reuse one solve per chain for multiple carrier sets. Check graph-level statements and parameter owners for every cut, kernel, optimizer and changed claim. |
| `tests/test_depth_tied.py` | Yes | 188.2 | 174.0 | Tied updates and buffer slopes | Reuse immutable transformer setup and skip unused gradient tracking. Keep depths, draws, buffers, alignment faults and bands. |
| `tests/test_depth.py` | Yes | 167.0 | 143.0 | Depth scaling and instability | Assert the shipped untied PROP policy is independent at both exponents. Share those controls and derive both aligned counterfactuals separately. |
| `tests/test_rank_reading.py` | Yes | 137.4 | 113.0 | Muon rank crossovers | Cache repeated lag intervals for both enclosure ends in a typed bounded cache. Keep the full grid and imported helpers. |
| `tests/test_own_rows.py` | — | 117.3 | 117.3 | Process isolation and row ordering | Worker death, locking, threaded execution and timeout cases need distinct process states. |
| `tests/test_codegen.py` | Yes | 108.3 | 100.0 | Premises in generated artifacts | Inject the identical group note once. Its owner loop covers every rule, tied use and factor. Individual and held-init injections stay distinct. |
| `tests/test_claims_soundness.py` | Yes | 99.7 | 99.0 | Printed Lean orders | Compute onset once per derivation and compare all gradients and peaks. Keep the full batched program. |
| `tests/test_frontend_cases_split.py` | — | 94.2 | 94.2 | DiT and unpatchify layouts | Reference renderings already cached. Retain distinct trace and refusal paths. |
| `tests/test_tp_clamped_norm.py` | Yes | 76.8 | 76.0 | Clamped norm limits | Supply the common derivation to finite comparisons. Preserve five data seeds, all particle draws and distribution controls. |
| `tests/test_frontend_moe.py` | Yes | 73.9 | 72.5 | MoE dispatch equivalence | Share the explicit route reference. Trace both dispatch forms and compare operations, rules and premises. |
| `tests/test_imposed_scale.py` | Yes | 61.4 | 57.0 | Imposed residual multipliers | Hoist rules and writer lookup out of 48 forward executions per condition. Keep every paired depth and seed. |
| `tests/test_claims_coefficients.py` | Yes | 55.7 | 45.0 | Coefficient certificates and readout changes | Reuse identical Gaussian inputs, moments and initial activations. Copy only the two weights read before the step. Keep all shifts, trials and bounds. VERIFY peak memory. |
| `tests/test_generality_audit_primitives_a.py` | Yes | 53.7 | 53.0 | Routed embedding gradients | Share the unrouted reference. Both normalizations compare the full law and support premises. |
| `tests/test_seeded.py` | Yes | 51.9 | 49.0 | Seeded escape and failure reasons | Derive before the state faults and share with lint. Keep both failures, scale, decay and premise checks. |
| `tests/test_netsor.py` | Yes | 44.3 | 42.0 | NETSOR instructions and execution | Share two-layer setup and tied SGD solve. Keep separate one- and three-layer executions and refusals. |
| `tests/test_claims_trained_substack.py` | Yes | 37.8 | 37.8 | Trained transformer bounds | Compute just the telescope endpoints used in all four bounds and share identical outputs. Preserve channel sums. No timing credit. |
| `tests/test_structural_premise_violations.py` | — | 35.1 | 35.1 | Structural refutations | Layouts, live writes, depths and joint rays select different verdicts, each needs its own evaluation. |
| `tests/test_release_stage1.py` | — | 32.3 | 32.3 | Release criteria | Keep success, failures, invalid setup, indexer and slope paths. Coordination is shared. |
| `tests/test_attnres_residual_reading.py` | Yes | 31.2 | 23.0 | Attention residual readings | Cache by stack or residual twin. Keep distinct builds, queries and tied mutations. |
| `tests/test_generality_audit_frontend.py` | Yes | 26.7 | 25.0 | Runtime broadcast positions | Share the implicit control. Independently trace all three spellings. |
| `tests/test_violations.py` | Yes | 25.8 | 19.0 | Unsound rows and refusals | Share the default outgrown-stream evaluation. Keep init, floored, bounded and alternative violations separate. |

### W8

| File | Edit | Before | After · VERIFY | Protected behavior | Cost and coverage rationale |
|---|:---:|---:|---:|---|---|
| `tests/test_gauss_quad.py` | Yes | 722.7 | 250.0 | Mehler and activation enclosures | Integrate smooth references directly with adaptive Gauss–Legendre and cached node weights. Same 30-digit context, panels and bounds. VERIFY convergence. |
| `tests/test_rules_data.py` | Yes | 537.0 | 425.0 | Rule interchange and typed refusals | Copy clean, premised, envelope and Muon exports before each corruption. All malformed fields and ablation probes remain independent. |
| `tests/test_null_blocks.py` | Yes | 465.9 | 335.0 | Block pooling and cancellation | Share measured-count solves and the traced module before patching. Rerun each execution, including float64 cancellations and missing-gradient faults. |
| `tests/test_piecewise.py` | Yes | 292.4 | 260.0 | Envelope algebra and ray feasibility | Nonnegative weights cannot make a nonpositive row strictly positive. Skip only those LPs and reuse each sum on all rays. |
| `tests/test_code_check.py` | Yes | 285.1 | 190.0 | Ruff and pytest fixture resolution | Collect success cases in separate packages with scoped conftests in one process. Compare each exact diagnostic after stripping its namespace. Keep failed and skipped collections separate. VERIFY isolation. |
| `tests/test_batch_norm_statistics.py` | — | 199.1 | 199.1 | Batch statistics and cancellation | Existing trace cache covers reuse. Distinct extrapolations, eight-seed gates and plants need their own executions. |
| `tests/test_first_step_alignment.py` | Yes | 157.4 | 149.0 | Overlap and own-row verdicts | Observe the same eight-seed sweep conformance judges. Install spies after deriving and keep the init reading. |
| `tests/test_attained_step.py` | Yes | 130.7 | 129.0 | Damping and attainment declarations | Reuse the reference step in each transform comparison. Keep each gradient, scale and mutant. |
| `tests/test_decay_reading.py` | Yes | 123.4 | 107.0 | Horizon and fixed-point rules | Share Adam setup, half-depth rules and exports per run. Preserve both optimizers and every recursion. |
| `tests/test_calculus.py` | Yes | 109.0 | 107.0 | Checkpoint restoration | Reuse HyperP setup. Load real serialized state into a separate model and optimizer. |
| `tests/test_consumers.py` | Yes | 98.5 | 69.0 | Executable field perturbations | Share the first clean output per case. Run the independent repetition and every perturbed consumer. |
| `tests/test_rulecheck_differential_attributes_helpers_d.py` | — | 95.2 | 95.2 | Attribute witness encoding | Corpus reads and Lean protocol checks live in a shared helper. Keep all witnesses. |
| `tests/test_qwen_flash_next.py` | — | 76.3 | 76.3 | Masking, GDN decay and optimizer selection | Replica trace already cached. Retain the separate pinned-model refusal. |
| `tests/test_first_step_population.py` | Yes | 74.7 | 74.7 | Coherent target gains | Measure before mutation, even in isolation. Credit no normal-order saving because the 120 and 960 hashed draws were cached. |
| `tests/test_rulecheck_differential_attributes_mutation.py` | — | 60.3 | 60.3 | Attribute mutation isolation | A fresh shared-helper stream after mutation tests restoration. Reuse would mask the fault. |
| `tests/test_liveness_heldout.py` | Yes | 56.2 | 54.0 | Model liveness against autograd | Reuse the first seeded eval model. Keep both root sets and all later generic draws. |
| `tests/test_frontend_cases_layout.py` | — | 53.7 | 53.7 | Layout equivalence and mask refusals | Positive references already cached. Other traces exercise different layouts or failure paths. |
| `tests/test_first_step_reading.py` | Yes | 53.0 | 43.0 | First-step bounds and refusals | Reuse attention setup, traces and updates. Start each patched read with a fresh derivation memo. |
| `tests/test_bands.py` | Yes | 40.8 | 38.0 | Statistical calibration and power | Broadcast the chi-square grid and use normal CDF symmetry at the null. Same grid, draws and decisions. |
| `tests/test_entailment.py` | Yes | 40.7 | 37.0 | Premise removal | Share the clean Muon MLP before execution spies. Re-derive each changed claim. |
| `tests/test_fixpoint.py` | Yes | 33.8 | 19.0 | Least fixed points and divergence | After ceiling checks, stop at exact equality because further deterministic iterates repeat. Keep all rays and divergence horizons. |
| `tests/test_score_row_law.py` | Yes | 33.4 | 32.0 | Score-row gradients and energy | Reuse identical contractions and means. Keep all 200,000 samples, plants and bands. |
| `tests/test_frontend_cases_stacks.py` | Yes | 30.4 | 29.0 | Stack recognition and masks | Share the common buffer control. Both concrete constant mask spellings still trace. |
| `tests/test_measurable_breakit.py` | — | 27.9 | 27.9 | Routing guards | The two width probes rebase counts in shared code and establish distinct statements. |
| `tests/test_update_reading_bound.py` | Yes | 24.8 | 23.0 | Paired change bounds | Reuse the ten-seed baseline. Keep fresh control seeds and independent conformance. |
| `tests/test_claims_rates.py` | — | 24.2 | 24.2 | Finite-width claim rates | Draws already shared across shapes and activations. Preserve powered slopes and planted alternatives. |

### W9

| File | Edit | Before | After · VERIFY | Protected behavior | Cost and coverage rationale |
|---|:---:|---:|---:|---|---|
| `tests/test_copy_sum.py` | Yes | 688.5 | 560.0 | Copy coherence and gradient and delta slopes | Reuse setup and site runs. Measure every seed and ratio. Compare all selected rows with the same init gradient and family levels. Omit only unasserted own-row fits, the sole rows changed by aligned_rows. |
| `tests/test_setup_oracle.py` | Yes | 592.9 | 510.0 | Four-consumer two-step agreement | Reuse the AdamW baseline across both permitted setup orders, avoiding 22 duplicate legs and three duplicate refusal groups. Preserve exact comparisons and plants. |
| `tests/test_bound_types.py` | Yes | 440.7 | 115.0 | Bounds and upper-only tagging | The positivity suite requires every emitted key in the attainment table. Check every listed source and every unattained default, the only other accepted source. Share structure within each graph. VERIFY the larger source set. |
| `tests/test_rulecheck_differential_model.py` | — | 325.0 | 325.0 | Rule wiring and mutation detection | The implementation lives in shared code. Keep tied, copy, dropout and depth-stack mutants. |
| `tests/test_desiderata_scan.py` | — | 256.7 | 256.7 | Manifest and exact conflict evidence | Three-process scan already shares builders. Every optimizer descriptor affects the solve. |
| `tests/test_param_geometry.py` | Yes | 194.6 | 186.0 | Geometry and assignment equivalence | Compute HDiT geometry once, reuse LoRA and compare both pretraining options directly. Parameterize each. |
| `tests/test_sequence.py` | Yes | 165.4 | 158.0 | Attention covariance and gate refusals | Render once per designed graph and construct each slope’s checks once for all three gates. Keep slopes and exception text. |
| `tests/test_lint_precision.py` | Yes | 127.3 | 117.0 | Precision diagnostics | Pass existing derivations into lint and share the MoE solve. Retain every format, accumulation and memory class. |
| `tests/test_stream_map.py` | Yes | 119.7 | 108.0 | Transport and slope sensitivity | Reuse plain branch coefficients and measured-count solves. Each plant edits freshly rendered rules and reruns. |
| `tests/test_depth_zero_init.py` | Yes | 110.9 | 92.0 | Grown versus random propagation | Reduce 24 SGD setups to two by initialization. Keep all depths, seeds, fresh models and direction checks. |
| `tests/test_stream_map_decay.py` | Yes | 100.6 | 94.0 | Depth slopes under decay | Use one measured-count solve for clean, rate and decay faults. Execute each separately. |
| `tests/test_min_width.py` | Yes | 93.7 | 82.0 | Width certificates and calibration | Share residual predictions, zoo solves and clean tables. Keep fresh seeded models and a separately computed plant. |
| `tests/test_absint_deps.py` | — | 79.2 | 79.2 | Source reachability and lineage | One Lean invocation already covers all exports. Each graph needs its own random-parameter set. |
| `tests/test_references_completep.py` | Yes | 64.7 | 56.0 | CompleteP references and gauges | Use one solve per branch scale across table and unembedding checks. Keep structural comparisons and disagreements. |
| `tests/test_second_moment.py` | Yes | 64.7 | 57.0 | Sign, row and factored gains | Share the same seeded inputs and gradient product across estimators. Preserve fresh state, summation order and all windows. |
| `tests/test_held_init_certificates.py` | Yes | 57.3 | 40.0 | Held-init optimality and gaps | Share clean computed and supplied solves. Disable the checker only for its planted run so independent single-axis controls stay clean. |
| `tests/test_first_step_concat_slice.py` | Yes | 55.2 | 51.0 | Selection premises and scatter | Move the invariant plain-reshape negative control out of six selection cases. Keep all positive and refusal cases. |
| `tests/test_trace_reference.py` | Yes | 53.2 | 48.0 | Reference-relative groups and codegen | Share the one-axis setup and resolve two-axis tracing before patching markers. Fresh target modules remain. |
| `tests/test_frontend_cases_maps.py` | Yes | 42.3 | 39.0 | Map equivalence and clamp boundaries | Cache by FX or export and reuse the log-variance builder. Integer bit patterns enumerate the same zero and 4,096 consecutive subnormals. |
| `tests/test_tp_lora.py` | Yes | 38.8 | 34.0 | LoRA provenance and limits | Share block and per-optimizer stack setup. Keep independent tapes, finite draws, step orders and bounds. |
| `tests/test_spread_attention.py` | Yes | 37.8 | 31.0 | Softmax concentration and growth | Apply the identity-plus-rank-one Gram directly and count tied gaps cumulatively. Keep all dimensions and statistical bands. VERIFY evaluation order. |
| `tests/test_tp_transpose_reuse.py` | Yes | 31.8 | 29.0 | Transpose reuse and layout refusal | One program setup serves eight cases. Preserve finite and limit draws, extrapolation levels, invalid bases and the ratio fault. |
| `tests/test_sign_flip.py` | — | 28.9 | 28.9 | Sign-flip certificates | Experiments already reused by graph. Retain all 200 draws, correlated controls and the whole Bonferroni family. |
| `tests/test_eps_sizes_breakit.py` | Yes | 27.0 | 24.0 | Bottleneck epsilon damping | Read sliced and whole controls on one clean Adam trajectory. Keep the separate sphere solve and refusal fault. |
| `tests/test_claims_limits.py` | — | 26.3 | 26.3 | GP composition and MLP initialization | Depth changes topology and hidden solves. Preserve every depth and the altered claim. |

### W10

| File | Edit | Before | After · VERIFY | Protected behavior | Cost and coverage rationale |
|---|:---:|---:|---:|---|---|
| `tests/test_rule_memo.py` | Yes | 674.9 | 490.0 | Memo transparency and replay | Print each frozen claim once per log while retaining every ordered occurrence. Copy six clean baselines for comparison. Keep fresh patched and uncached runs. VERIFY memory. |
| `tests/test_typed_refusals.py` | Yes | 626.1 | 618.0 | Public typed refusals | Measure before zeroing one RMS. Existing successful derive and parameterize calls cover the exhausted-budget path. Preserve every zoo pair and message. |
| `tests/test_measurable.py` | Yes | 392.2 | 360.0 | Determinism and slot parity | One conformance tape serves both checks. Keep both replay calls, all parity checks, extra grid tapes and case coverage. Copy each allocation source per depth. |
| `tests/test_norm_eps_dominance.py` | Yes | 343.9 | 290.0 | Norm epsilon and VJP slopes | Reuse rendered rules for forward-only measurements. Reuse the first three GDN slope seeds for position zero. Retain all full gradient runs. VERIFY row reshaping. |
| `tests/test_preconditioner_rank.py` | Yes | 273.5 | 271.0 | Rank decisions | Reuse the fixed-rank table per preset. All automatic use counts and crossovers remain. |
| `tests/test_crossovers.py` | Yes | 173.4 | 132.0 | Crossover reach | Make clean mHC copies before hop faults and share immutable head readings. Run patched reach and cap probes separately. |
| `tests/test_claims_linear.py` | — | 169.2 | 169.2 | Linear claims and mutations | Transformer setup already shared. Tied, projected and depth-written executions require distinct solves. |
| `tests/test_grown_map.py` | Yes | 152.7 | 151.0 | Rank and step exponents | Share the ordinary-width control per normalization. Both aliased axes still derive. |
| `tests/test_copies.py` | — | 115.8 | 115.8 | Copy flow and gradients | Training and init, VJPs, guards and patched convergence runs read different inputs. |
| `tests/test_upper_attainment.py` | Yes | 107.5 | 103.0 | Unattained gradient cuts | Reuse the single-reader bound. Both added-reader outcomes still run. |
| `tests/test_dual_max_norm.py` | Yes | 95.9 | 94.0 | Dual norm and aligned logits | Share tied DUAL setup. Retain independent optimizer choices and measured-count conformance. |
| `tests/test_frontend_cases_misc.py` | — | 87.4 | 87.4 | Stochastic traces and refusals | Common VAE, label and spread references already cached. Objectives, routing and SOAP refusals differ. |
| `tests/test_sign_response.py` | Yes | 82.5 | 62.0 | Sign response integrals | Reuse tanh and GELU moments and repeated inverse evaluations at fixed precision. Keep both integrals, error estimates and 29 probes. |
| `tests/test_delta_rule_gate_laws.py` | Yes | 70.1 | 69.0 | Scan gate predictions | Render once and measure before the pooled prediction fault. Keep both predictions, draws, spectra and bands. |
| `tests/test_nondegeneracy.py` | Yes | 62.7 | 61.0 | Local grown-term attribution | Use the existing Adam MLP witnesses. Keep every source, citation and status assertion. |
| `tests/test_softmax_moments.py` | — | 56.0 | 56.0 | Signed bounds and refinement | Sink, Parseval, root and perturbed refinement checks use distinct numerical inputs. |
| `tests/test_unit_traced.py` | Yes | 54.1 | 49.0 | Traced unit execution | Reuse clean trace and rules. The deliberately non-unit control only reads init. Positive cases still compare both AdamW paths before and after the step. |
| `tests/test_frontend_scan.py` | Yes | 50.3 | 44.0 | Scan and lookup rules | Move eager solving out of collection and share unscanned and lookup controls. Keep all roll, support and refusal cases. |
| `tests/test_keymask_diagonal.py` | — | 45.7 | 45.7 | Masked score slopes | Retain distinct visibility, attainment, opposing-exponent plants and Lean comparison. |
| `tests/test_frontend_cases_heads.py` | Yes | 38.1 | 37.0 | Head-coordinate rules | Cache coefficient dictionaries of shared solves. Keep both coordinates, cones, rays and premises. |
| `tests/test_claims_attention.py` | — | 33.9 | 33.9 | Attention identities | Independent and shared projections, RoPE and mutated claims need distinct draws or bindings. |
| `tests/test_position_means.py` | Yes | 33.1 | 31.0 | Position-average growth | Disable gradient tracking only for forward RMS. Keep draws, bands and provenance faults. |
| `tests/test_measurable_controls.py` | Yes | 31.4 | 26.0 | Measurability controls | Share bias and map setup across widths and render once per condition. Keep all clean and planted draws. |
| `tests/test_precision_rounding.py` | — | 27.0 | 27.0 | Rounding variance and diffusion | Each step, filter and law needs separate measurements. |
| `tests/test_scalar_temperature.py` | Yes | 24.8 | 23.0 | Mapped gain and depth | Trace the float64 stack once under its dtype fixture. Derive each optimizer separately. |
| `tests/test_programs_training.py` | Yes | 24.4 | 23.0 | Training recursion | Share symbolic MLP rules by activation and optimizer. Keep each seeded finite execution and step. |

## Shared work left in place

- `tests/rulecheck_differential_shared.py` owns W1 and several other differential suites. A future change could reuse invariant operation and assumption encodings across moved scales and clean queries across related mutations. VERIFY identical query answers, branch arms, witness ownership and payloads. The final evaluation spy must still see the actual solve.
- `tests/derivation_grid.py` could expose a whole-graph batch reader for all grid consumers. The local findings test decodes the existing payload directly. No change to the shared key or builder.
- `tests/first_step_mhc_cases.py` and `tests/tp_primitive_cases.py` could accept clean setup before measurement or alignment patches. Keep patched derivations separate whenever the changed code affects the solve.
- `tests/primcheck_replay.py` and `tests/primcheck_audit.py` own shared nested collection. Reusing it would need to preserve the per-case evidence recorded by the coverage gate.

## Cloud verification priorities

1. Check witness batch coverage, replica premise plants, synthetic fixture package isolation, the repository code audit and the full scheduled collection. Compare memory and timing after module boundaries change.
2. Check lineage score prefixes, causal refusal messages, the squared-ReLU layer bands, the smaller pure-growth grids, the MoE draws and the high-precision enclosures.
3. Compare bare, cold and warm search costs and cap sets. Check rule-memo logs, independent propagation starts, measured copy rows, Adam pivot nulls and clamp derivatives. Run changed fixture consumers independently as well as together to expose order dependence.

## answers/SUMMARY

| Slice | Files | Edited | Listed s | Recorded s | After s · VERIFY | Saved s · VERIFY |
|---|---:|---:|---:|---:|---:|---:|
| W1 | 1 | 0 | 6167 | 6167.7 | 6167.7 | 0.0 |
| W2 | 1 | 1 | 4785 | 4785.0 | 2900.0 | 1885.0 |
| W3 | 22 | 20 | 3846 | 3846.8 | 2792.0 | 1054.8 |
| W4 | 23 | 19 | 3846 | 3846.7 | 3079.2 | 767.5 |
| W5 | 26 | 19 | 3846 | 3846.7 | 3435.8 | 410.9 |
| W6 | 25 | 20 | 3823 | 3823.0 | 3073.8 | 749.2 |
| W7 | 25 | 19 | 3822 | 3822.9 | 3486.4 | 336.5 |
| W8 | 26 | 19 | 3846 | 3846.6 | 2907.4 | 939.2 |
| W9 | 25 | 20 | 3823 | 3823.2 | 3147.1 | 676.1 |
| W10 | 26 | 19 | 3846 | 3846.6 | 3469.0 | 377.6 |
| **Total** | **200** | **156** | **41650** | **41655.2** | **34458.4** | **7196.8** |

Estimated saving across the assigned files is **7196.8 worker-seconds**, about **120 worker-minutes**. No savings are attributed to shared-helper follow-ups, collection on additional workers or work merely moved to other readers.

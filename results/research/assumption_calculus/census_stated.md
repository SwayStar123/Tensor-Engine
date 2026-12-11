# Census: Stated kinds and attachment sites (master c2b094b52a, read-only)

Labels: Q = QUOTED (path:line), P = PROVED (argued), C = CONJECTURE. Classes: D = DERIVED (computed from what was read:
`regimes_read`, `Claim.premises`, rule-call log, differential re-evaluation), H = CONDITIONAL-HAND (a hand-written code
predicate decides whether to state), R = REMOVAL (drops / dedups / filters / discharges), U = USER (supplied input).
Counts come from `grep`/`awk` over the source (Q) and are line-level, not AST-level: a `Stated(` call inside a docstring
or a `replace(...)` is included where noted.

## 1. Stated kinds

### 1a. tensor_engine/assumptions.py (2737 lines)
| item | count | basis |
|---|---|---|
| `Stated(` occurrences in file | 199 | `git grep -c "Stated(" assumptions.py` (Q) |
| module-level `NAME = Stated(...)` constants | 173 | awk over `^[A-Z_0-9]+ *= *Stated(` (Q); first `EXCHANGE_EXECUTION_ARITHMETIC` :370, last `INDEPENDENT_TOKENS` :2362 |
| factory functions returning a `Stated` | 26 | = 199 - 173 (P: every non-constant `Stated(` is inside a factory). Names Q: attained_divisors :435, attained_change_uncancelled :444, consumer_sum_noncancellation :457, one_sided_gradient_coefficients :476, previous_solve_fixed_point :489, joint_rule :557, nested_share :569, traced_power_law :614, structural_depth :626, declared_positions :639, buffer_law :738, per_op :1279, bounded_input_range :1285, positive_input_floor :1300, nonpositive_input :1311, subgaussian_input :1329, bounded_data :1365, floor_attained :1977, lower_premise :1999, sinkhorn_logits_bounded :2017, pool_output_floored :2029, floor_rows_above_eps :2048, floor_branch :2059, nondegenerate_reads :2453, non_lazy_tensors :2462, desideratum_outcomes :2446 (string only), plus `readout_coherence` :584 returning a tuple (so 25 Stated-returning + 1 tuple-returning, within +-1 of the arithmetic) |
| `per_op` families | 4 | `bounded input range`, `positive input floor`, `nonpositive input`, `sub-Gaussian input` (assumptions.py:1285-1329); all four are instantiated only in `primitives/act.py:97-100` (Q). `per_op` itself :1279 builds name `"<family> at <op>"` with `family=` set |
| computed-name `Stated`s in assumptions.py | all 26 factory results, + `desiderata` strings | name is an f-string / argument (Q, e.g. :1279-1282 `f"{family} at {op}"`); the 173 constants have literal names |

### 1b. Outside assumptions.py and primitives/
`git grep -c "Stated(" -- tensor_engine ':!primitives' ':!assumptions.py'` sums to **198** lines in 36 files (Q). Of these:
- module-level constants `^NAME = Stated(`: **126** (Q: `git grep -n "^[A-Z_]* *= *Stated("`), incl. `Monotonicity(True, Stated(` wrappers not counted as constants.
- computed-name / inline constructions: **~72** (198 - 126, includes 3 non-constructions: `claims/rests.py:3` docstring, `rules_data.py:112` JSON rehydration, `calculus.py:1329/1334` wrappers). Largest files: sde.py 33 (time calculus, out of slice), calculus.py 24 (out of slice), solve.py 20, effective_positions.py 17, update_norms.py 11, capture.py 10, provenance.py 9.
- Literal vs computed names, outside-primitives, slice files only: solve.py literal-name constants `EARLIEST_LAYER` :7925 (1) vs computed `Stated(EXCHANGE_MIDPOINT...)` :2470, `ORDER_SELECTION` :2490, `ORDER_UNCHECKED` :2496, `f"{BROADCAST_MEAN_PREFIX}{op.output.name}"` :4714, `HELD_INITS` :5105 (name a constant, text computed), `SYMMETRIC_POINT` :6137, `"per-layer buffers coincide"` :8242 / `"differ"` :8267 / `"writes mean zero over depth"` :8275 / `"depth-tied blocks"` :8284, `f"{COPY_COMMON_PREFIX}{site}"` :8297, `f"identical|common part of|independent depth copies at {c.site}"` :8316-8324, `"streams read at their start's change"` :8449, `"streams not read at ..."` :8456, `"build below certified reads"` :8604, `"grown response unchecked"` :8612 (19 computed vs 1 literal). Other files: `frontend.py:2012` `"probed effective positions"`, :5546 `"first return is the loss"`, :324-338 three literal constants; `parts.py:66,129` `"slice maximality unchecked"`, `"row-block step unchecked"`; `norm_ball.py:82-104` three literal names with computed statements; `init_law.py:146,151`; `step_constants.py:1470-1474`; `effective_positions.py:207,354,438,467,496,499,570,577`; `provenance.py:2255` `f"coherent copies at {c.site}"`; `onset.py:1172` `"unsettled built shares"`.
- Primitives (other swarm): 61 `Stated(` lines, 56 of them constants (Q `git grep -c`).

Totals (Q/P): ~**173 + 126 + 56 = 355 module-level constants**; ~**26 + 72 + 5 = ~103 computed/factory constructions**; 4 `per_op` families. `claims/rests.py` can read statically only the literal-name, literal-consequence ones (`rests.computed` is the gap, rests.py:55 Q).

### 1c. Evidence fields of the 173 module constants in assumptions.py (Q, awk over each constant's block)
| evidence | count | notes |
|---|---|---|
| `references=` | **0** | grep `references=` in tensor_engine finds only `rules_data.py:113` (JSON rehydration). `Rung.REFERENCED` is never instantiated on a shipped Stated (Q). Three claims declare `discharges=` (`claims/decay.py:25`, `claims/update_actions.py:157,216`) but the discharged Stateds (`decay equilibrium on a scale-invariant weight`, `moving-beta step bound`) carry no `references=` (C: the discharge link is one-directional and unchecked from the Stated side, `_validate_evidence` only checks listed references, assumptions.py:276-286) |
| `check=` | **9** | DENSE_GRADIENT_SUPPORT :1229, USE_SUM_NONCANCELLATION :1568, SPREAD_ATTENTION :1829, DIVISOR_ROWS_AT_BUILD :2045, FIRST_STEP_ALIGNMENT :2253, BOUNDED_RADIAL_SHARE :2264, FIXED_ID_LAW :2323, ROW_MEMORY :2332, ROW_STEP_HITS :2340 (+4 factories pass `check=`: lower_premise/sinkhorn :2026, pool :2040, floor_rows :2056, floor_branch :2068). `CHECKS` table :178-190 lists 13 validate functions (Q) |
| irreducible (`supplied`) | **0** on constants, by construction (`__post_init__` :259); the single live site is `DataLaw.stated` -> `supplied(self, stated)` at assumptions.py:2419 for `INDEPENDENT_TOKENS` (`INPUT_TYPES = (DataLaw,)` :2422, `declares = {"data law": (...)}` :2384) (Q). So 1 of ~355 constants has an irreducible rung path |
| plain STATED | **164** | 95% of the 173 constants rest on trust (Q count) |

### 1d. Hand-written relational metadata on Stated (Q)
| field | where used | count |
|---|---|---|
| `consequence=` | 39 of the 173 constants carry it (awk) + 44 mentions in file | feeds `claims/rests.py` -> `Generated/Rests.lean`; the claim -> premise direction is hand-listed here |
| `special_cases=` | 15 constants (grep 16) | |
| `entails=` | **1**: ATTAINED_STEP_MAGNITUDE :1443 -> `(NORMALISATION_FLOOR, "attained_damping_floor")` | the only dedup edge among constants |
| `trained=` | 1 (RANDOM_BACKWARD_INDEPENDENCE :760 -> TRAINED_RANDOM_...) | hand-paired init/training twin |
| `summed=` | 3 (:724, :734, :761) -> SUMMED_BACKWARD_NONCANCELLATION | |
| `remainder=` | 4 constants (:1230 DENSE_GRADIENT_SUPPORT, :1569 USE_SUM, :1830 SPREAD, :2265 BOUNDED_RADIAL) + factory `floor_attained` :1984/:1989 | the check's "beyond the sample" partner, stated by `beside` |
| `rise=` | 2: `capture.py:168` ROW_SPACE_SHARE, `primitives/route.py:302` | closed-form finite-size factor |
| `gradient_rank=` | 20: calculus.py 13 (:1689-2825), update_norms.py 2 (:71, :464), gradient_spectrum.py:65, newton_schulz.py 2 (:181, :202) (+ route/capture none) | read by `solve._descriptor_operators` :4209 |
| `counted_rank=` | 3 (calculus.py:1708, :1713, :1717) | |
| `rank_floor=` | 1 (calculus.py:2257 DAMPING_ABOVE_ROUNDOFF) | read by `solve._rank_floor_crossovers` :4248 |
Total of these relational fields over all Stateds: ~90 hand-written entries (C: sum of the lines above; the awk saw `consequence=` on 39 constants, the other 44 file-level mentions are factory-internal or docs).

## 2. Attachment sites outside primitives/, rulelang/, calculus.py, sde.py

Sinks: `Derivation.stated` (solve.py:429), `Derivation.param_stated` (:432), `Graph.stated` (graph.py:445), `Capture.stated` (capture.py:120), `Crossover.stated/under` (crossover.py:207), `Rule.assumes` (parameterization.py:586), `ReadRegimes` (provenance.py:1415), `RowBlockSteps.stated` (parts.py:229), `Orders.stated` (onset.py:1155). All Q.

### 2a. solve.py (condition column is the code condition, Q)
| # | site | sink | Stated(s) | condition | class |
|---|---|---|---|---|---|
| 1 | 1515-1518 `_state_uncancelled` | stated + param_stated (nearest params) | `attained_change_uncancelled` | `_uncancelled_reads` (uncancelled attained reads), non-lazy tensors, carried reads non-empty | H |
| 2 | 1558-1560 `_decide_desiderata` | stated + param_stated (`d.bound[family]`) | `non_lazy_tensors`, `nondegenerate_reads` | desideratum requested and members or failed non-empty; failed also `Decided(FAILED)` | H |
| 3 | 2339-2349, 6141-6144 `_Choices.state/merge` (2470 EXCHANGE_MIDPOINT, 2490 ORDER_SELECTION, 2496 ORDER_UNCHECKED, 6137 SYMMETRIC_POINT) | stated + param_stated | 4 kinds | exchange / order / symmetric group found by `_order_choices` | H |
| 4 | 2796-2800 `_export_premises` -> `_premises_by_rule` (:2709-2754) | param_stated + stated | all `Primitive.stated` / `measurable.stated` / `InitStructure.charged()` premises, placed on rows by `_op_rows_logging` (rule-call logs) and closed by `rests_on` | placement DERIVED from the logs; premise *content* is hand `Primitive.stated`; unplaced premise on all op rows marked `BROAD_PREMISE_EXPORT` | D (placement) / H (content) |
| 5 | 2798 | param_stated | filter: drops `BROAD_PREMISE_EXPORT` | always | R |
| 6 | 2800, 4151 | stated | filter: drops `HELD_KINDS` (SAMPLED, KEPT, BOUNDED, HELD_INITS names) | name in `HELD_KINDS` (:6738); re-added from `_held_stated` at :4824 | R |
| 7 | 2756-2760 | param_stated | skip `(id(op), premise)` in `decided` | `_concat_consumers` decided the premise at that op | R |
| 8 | 3852-3853 `size_eps` | stated + param_stated | `ReadRegimes` of `eps_readings` | eps sized; regimes logged by `backward_regimes_at` | D |
| 9 | 3859, 5372, 7913 | stated | `crossover.stated(...)` = `Crossover.under` + `UNIT_CROSSOVER_CONSTANT` | `under` from `Claim.identity_under` (crossover.py:610, D); unit constant when `span is None and (constant is None or unit)` (crossover.py:208, H) | D/H |
| 10 | 3886 `_state_eps_damped` | param_stated | `EPS_DAMPED_ONSET` | names `size_eps` returns: eps unsized, or below the damped recurrence's step | H |
| 11 | 3903, 3941 `eps_sized_for` | param_stated | strips `EPS_DAMPED_ONSET` before re-sizing | other optimizer | R |
| 12 | 4011, 4073 | param_stated | `backward_regimes_at(INIT/TRAINING, peaks/peaked)` | gradient-growing steps | D |
| 13 | 4027 `_peak_sized_steps` | param_stated | `SGD_PEAK` | gap vs training gradient, or `name in premised` | H |
| 14 | 4050 | stated | `_grown_starts_off` | `grown_starts` not given and `_grown_starts` non-empty | H |
| 15 | 4083 | param_stated | `INIT_SIZED_STEP` | `not trained.settled`, grown None, grown above r.grad, or premised | H |
| 16 | 4106-4107 | by_param | `optimizer.assumptions_for` (calculus, other swarm); `EXACT_CANCELLATION`; `ZERO_PRODUCTS` | `name in cancels and not gradient_linear`; `updates[name] > 1` | H |
| 17 | 4109-4111, 4594-4600 `_primitive_param_stated` | by_param | `Primitive.param_stated` over the param's repeated block | primitive hook (residual.py:326) | H |
| 18 | 4112 | by_param | `param_geometry.support_premises` | geometry | H |
| 19 | 4116-4118 | by_param | `UNIT_LOSS_GRADIENT` | loss inputs have a growing dim; params upstream; no claim regime carries this premise (grep: only parameterization display) | H |
| 20 | 4120, 4702-4720 `_broadcast_param_stated` | by_param | `f"{BROADCAST_MEAN_PREFIX}{out}"` | user `broadcast_means` entry with statistic, op has copies, not training-only at init | U/H |
| 21 | 4121, 8381 `_tied_sources_stated` | by_param | `depth-tied source of degree at most 0` | training scale, CLT depth sum with tied sources of degree <= 0 (else `NotDerived`) | H |
| 22 | 4122, 8381-8400 `_copy_param_stated` | by_param | `_copy_stated(site)` | `copy_common` site; re-evaluates without it and compares `grad` (differential); all trained params if it does not settle | D (differential) |
| 23 | 4123, 8366-8379 | by_param | `coherent_copies_stated`, `_depth_copy_stated` | bounded copy sum readers / depth sums with bound or common part at training | H |
| 24 | 4124 `kernel_regularity.stated` (:70) | by_param | `RANK_STABLE_LIMIT`, `KINKED_NORM_STEP` | two-sided hidden matrix in non-PL program; sign-type param feeding a norm then a kink | H |
| 25 | 4126-4127 | by_param | folds `d.param_stated` | carry | - |
| 26 | 4128-4129, 4569 | by_param | `optimizer.rank_reading` `.stated` | trainable with a rank reading | H |
| 27 | 4130-4133 | by_param | `measurable.stated(op)` + `support_stated(op)` for each op reading the param | every op with a param | H + R (site 40) |
| 28 | 4135-4137 | by_param | `EPS_BELOW_TRAINED_GRADIENT` | `kernel_regularity.eps_vanishes` | H |
| 29 | 4138-4140 `alignment_params` (onset.py:~836) | by_param | `TRAINED_ALIGNMENT` / `REFUSED_RECURRENCE` | aligned vs unaligned recurrences differ on the param's update, gradient or change (onset.py:1139-1155) | D (differential) |
| 30 | 4142-4144 `gradient_rests` | d.stated only | `TRAINED_ALIGNMENT` | `gradients.params or gradients.tensors` non-empty | D (differential) |
| 31 | 4150 | stated | `Capture.stated` (capture.py:120): obligations' hand tuples (capture.py:277-449) | only outcomes DERIVED/CONDITIONAL; plus `law_stated` | H (+R: REFUSED outcomes' premises omitted) |
| 32 | 4152-4154 | stated | `readout_coherence(coherent_readouts(d, optimizer))` | provenance.py:1584 | H |
| 33 | 4154 | stated | union `d.stated + used + ...` where `used` drops `HELD_KINDS` | final | R (6) |
| 34 | 4164-4175 `_deduplicate` | param_stated, capture | drops child beside parent (`calculus.deduplicated`, `Claim.entails`) | `r.parent in stated` (parent in the param's own set) | R |
| 35 | 4229 `_descriptor_operators` | param_stated | grown-operator `reading` (rank premise `flat_rank_premise`, `transform.assumes` with `gradient_rank`), `RETRACTED_UPDATE_OPERATOR`, `DECAYED_UPDATE_OPERATOR` | grown map, flat structure below Frobenius ceiling unless `operator_bound` certifies; retraction unless nonexpansive & raw; decay unless fixed radius | H (+R: certified -> `decide`) |
| 36 | 4274 `_auxiliary_loss_premises` | stated | `AUXILIARY_SELECTOR_OBJECTIVE` | keys known, count != 1, `all(k <= 1)` else `Decided(FAILED)` | H |
| 37 | 4283-4285 `_tied_updates` | stated + param_stated | removes `COPY_TIE_PAIRING`, replaces with `Decided(BOUNDED)` + `NotMaximal` | rule runs logged `COPY_TIE_PAIRING` in `row_regimes` | R |
| 38 | 4308 `_post_solve_premises` | stated | `Primitive.post_solve_premises` | primitive hook (depth_read, keymask, norm, residual) | H |
| 39 | 4369-4371 `_state_upstream_premises` | stated + param_stated | `Primitive.upstream_stated` (concat, mix, norm, route, stream_map) | `names = upstream_params(premise_reach)` non-empty | H |
| 40 | 4390-4391 `_state_invariance_premises` | stated + param_stated | `Invariances.relies / reliance` (onset) | op output in `loss_ignored` or `null_uses` | H |
| 41 | 4424 `_concat_consumers` | stated | removes `INPUT_PROPORTIONAL_UPDATE` | every concat decided (`built is not None`), none `undecided` | R |
| 42 | 4460-4463 | stated + param_stated | `one_sided_gradient_coefficients` | weak (one-sided) gradient params with `gradient_coefficients` | H |
| 43 | 4510-4512 `_state_consumer_sums.charge` | stated + param_stated | `consumer_sum_noncancellation`, `RANDOM_BACKWARD_INDEPENDENCE` | a tensor with several gradient contributions; witness "dominance", "fresh" (flip sources) or none | H |
| 44 | 4695-4698 `_use_positions_stated` | param_stated | `USE_POSITIONS`, `USE_EFFECTIVE_POSITIONS` | `mean_shares` None, `positions_stated` | H |
| 45 | 4764 `derive` | stated | grown-operator readings | no descriptor reads them (no-optimizer path) | H |
| 46 | 4804 | stated | `parts.check` unchecked + `steps.stated` | row-slice reasons | H |
| 47 | 4810-4816 `_derive_stepped` | param_stated | `backward_regimes(...)` (D), `steps.param_stated`, `_use_sum_stated`, `_use_positions_stated` | init-scale regimes of every param with a flow | D + H |
| 48 | 4817-4827 | stated + param_stated | `_held_stated`: `joint_rule(kind,...)`, `_held_inits` | per-kind notes from `Verdict`s; `held_maximal` names decided DERIVED instead | H (+decide) |
| 49 | 4841 | stated | `UNAVAILABLE` | `not core_available()` | H |
| 50 | 5287 | stated | `exact_copies(graph)` (copies.py:81) | graph has exact copies | H |
| 51 | 5322-5324 `_check_previous_solve` | stated + param_stated | `previous_solve_fixed_point` | `frozen_reads.greatest` does not certify, else `Decided(DERIVED)` | H (+discharge) |
| 52 | 6150-6154 | stated + param_stated | `attained_divisors`, `_buffers_attained`, `structure.charged()` | unattained divisors; buffered updates and a divisor depending on them or a requested desideratum | H |
| 53 | 7037-7039 `_report_balls` | stated | `norm_ball.ball_effects` (3 kinds) | norm / entry scale vs radius | H |
| 54 | 7336-7362 `_nested_stated` | stated + param_stated | `nested_share` | built share below 1; **removes every earlier `NESTED_BUILT_SHARE`** (`other`) | H + R |
| 55 | 7913-7918 seed of `Derivation` | stated | `_stated(...)` (56), `_swept_regimes(swept)` (:7401, D: regimes the swept evaluations logged), `_tied_stated` :8264 (4 kinds), `_copies_stated` :8308, `_grown_starts_stated` :8449, `coherent_copies_stated` over `_stated_copy_sums`, `crossover.stated` | each as in its function | D (regimes) + H |
| 56 | 8532-8563 `_stated` | stated | `graph.stated` (frontend), COPY_DEVIATION/CENTERED_BUILT, `measurable.stated` for **every** op, `correlated_operands`, `entrywise_cones.stated`, COHERENT_AVERAGE, `_diluted_reads`, `read.assumes` from `Primitive.regime_reads` (D), DEPTH_COHERENCE, TRAINED/ASSERTED_DEPTH_COHERENCE, BUILT_READ_COHERENCE, RANDOM_READER_CLT, GROWN_MAP_*, `_grown_response_unchecked`, `_buffers_coincide`, `_built_below_certified`, BLOCKS_FIT | per-line hand conditions (e.g. `growing` stream with `change[...][PROP]`) | H (one D line) |
| 57 | 8876, 8928 | stated | `CROSSOVER_PROBE`, `CYCLE_RATE` | raised sweep over an "above" crossover; hopped cycle | H |
| 58 | 10050-10064 `_state_read_premises`, `_earliest_layer_premises` | stated + param_stated | `state_reads` premise or `UNDERIVED_DEPTH_SUM`; `EARLIEST_LAYER` | read of a stream state; `r.layer_grads` | H |

### 2b. Other files
| # | site | sink | Stated(s) | condition | class |
|---|---|---|---|---|---|
| 59 | provenance.py:1031-1142 `correlated_operands` | `Graph`/`_stated` (via solve 8534) | PRETRAINED_SOURCES, INDEPENDENT_DATA, FINITE_PRODUCT_MOMENTS, `noncancelling`, GAUSSIAN_SOURCE, OWN_ROW, GIVEN_INPUT, UNCORRELATED_COORDINATES, GRAM_ACROSS_POSITIONS | structural predicates on lineages, parity, `measurable.uncorrelated_along` | H (structure-derived conditions) |
| 60 | provenance.py:1420-1433, 1459 `ReadRegimes`, `backward_regimes_at`, `backward_regimes` | all `added_to/merged` callers (solve 3852, 4011, 4073, 4810; onset 1212; parts 317; step_damping 197) | regimes logged by `regimes_read` along gradient flow | the single D source of premises | D |
| 61 | provenance.py:1482-1508 `gradient_premises` | consumer: `premised` set (solve 4037, 4067) | cones of `Primitive.stated`/`rescaling.stated` | fixpoint over ops | H |
| 62 | provenance.py:2251 `coherent_copies_stated` | solve 8310, 8374 | `coherent copies at site` | CopySum with bound | H |
| 63 | onset.py:1139-1155 `_orders` | `Orders.stated` | TRANSIENT_PROPAGATION (unconditional :1189 `Orders([...], (TRANSIENT_PROPAGATION, *shares))`), `TRAINED_ALIGNMENT` (if `out.trained_alignment`) | aligned vs unaligned recurrences differ | D (alignment) + H (transient) |
| 64 | onset.py:1172-1175 `_start` | `Orders.stated` | `unsettled built shares`, BOUNDED `joint_rule`, `NESTED_BUILT_SHARE` | evaluation issues of the shares reading | H |
| 65 | onset.py:1212 | `Orders.stated` | `backward_regimes_at` x3 readings | | D |
| 66 | parts.py:66, 129, 229 `_state`, 317-318 | `RowBlockSteps.stated/param_stated`, solve 4804, 4816 | `slice maximality unchecked`, `row-block step unchecked`, GRADIENT_FREE_SLICE, split regimes | slice `reason` not None; slice without a gradient | H + D (split regimes) |
| 67 | step_damping.py:186, 197, 272-273 | derived copy `d.stated` | MOMENTUM_NONCANCELLATION (unconditional), `regimes.added_to`, BUILT_DERIVATIVE_ORDER, `nested` | any built step | H + D |
| 68 | finite_width.py:361, 374, 473 | `Crossover.under`, `d.stated` | declared P_eff law (`EffectivePositions.stated`: effective_positions.py:207-586), FIRST_STEP_SIGN_LAW, `declared damping`, `undetermined finite-width reads` | user declares P_eff (`declare`), law misses | U (law) + H |
| 69 | crossover.py:207, 582, 610 | solve 9 | `Crossover.under`, UNIT_CROSSOVER_CONSTANT | see 9 | D/H |
| 70 | capture.py:127-449 | `Capture.obligations[*].stated`, `law_stated` | 10 constants (OWN_FRAME_GAP, DICTIONARY_GAP, ROW_SPACE_SHARE, DIFFUSE_LAW, KEY_CONTRAST, MOMENTUM_LEDGER, DEPTH_*...) | per-branch of `_capture` (:277-335, :423-449) | H |
| 71 | measurable.py:295-302 `stated` | sinks 4, 27, 56 | **filters out** premises whose certificate `holds(facts, op)` | hand predicate per primitive certificate | R |
| 72 | measurable.py:305-312 `decided` | `Derivation.decided` | `Decided(DERIVED)` for each discharged premise | same predicates | R (record) |
| 73 | kernel_regularity.py:70 | solve 24 | see 24 | | H |
| 74 | frontend.py:1630-1631 | `Graph.stated` | `traced_power_law` (axes whose traced exponent != declared), `structural_depth` per stack axis | trace facts | H |
| 75 | frontend.py:2017 | `Graph.stated` | `probed effective positions` | `probe_loss` given | U |
| 76 | frontend.py:5546 | `Graph.stated` | `first return is the loss` | `len(values) > 1` | H |
| 77 | frontend.py:5844-5847 | `Graph.stated` | CONSTANT_PARAMETER_MAP or BOUNDED_PARAMETER_MAP + REGULAR_MAP_IN_TRAINING | `uniform` initial entries | H |
| 78 | frontend.py:5862 | `Graph.stated` | `input feature map` | feature map input | H |
| 79 | frontend.py:7696, 7712, 7715 `state` | `Graph.stated` | SPREAD_IDS, WINDOW_IDS | id windows detected | H |
| 80 | frontend.py:8853 | `Graph.stated` | IN_BATCH_SCORES | in-batch score op | H |
| 81 | norm_ball.py:82-104 | solve 53 | 3 kinds | | H |
| 82 | init_law.py:56-100, 146-151 | `SetupPlan.stated` (setup_plan.py:107) | `uniform/orthogonal init law`, `_uncertified` (RANDOM_BACKWARD_INDEPENDENCE + TRAINED_... when `drawn`), `module init kept/redrawn` | init law, draw test | H |
| 83 | parameterization.py:348-366, 486, 554-596 `Rule.assumes` | `Rule.assumes`, `qualified_by` | `unit_stated`/`unit_base` (UNIT_BASE_RATIOS if gauge.unit), `unreached_stated`, `d.param_stated` + `EXCHANGE_EXECUTION_ARITHMETIC` (per certificate), selections' `under`, `OPTIMUM_TRANSFER`, `ONSET_EPS_SCHEDULE`, `DECAY_EQUILIBRIUM*`, `DECAY_STEP_STATIONARITY`; `coefficient_premises` filters `QUALIFYING_KINDS` | per-line conditions; `DECAY_EQUILIBRIUM_TANGENT` -> `Decided` if `tangent and name in invariant and not coherent` | H + R |
| 84 | setup_plan.py:107-120 | `SetupPlan.stated` | union of the above | | carry |
| 85 | validate.py:2195-2203 `held_reading` | derived `d.stated` | removes `dropped = free.stated - held.stated`, adds `held.stated - d.stated` | held top-k selection | R (validate only) |
| 86 | validate.py:2518-2527, 3960, 4094 | `Check.stated` | copies `d.stated` + gradient regimes + premised rows | | carry |
| 87 | step_constants.py:1470-1480, 1633 | `StepConstants.stated` | `dense input law`, `input law override`, `validation-only spectra`, FIRST_STEP_COHERENCE_RATIOS, `first-step betas` | per input / `validation_probe` | H/U |
| 88 | tp/program.py:987, 101 | tp `stated` list | INDEPENDENT_COORDINATES | | H (tp, separate) |
| 89 | lipschitz.py:581 | not a sink | reads `self.premises` (a diagnostic string) | | none |

Not in this slice but feed these sinks: `calculus.py` (24 Stated lines), `sde.py` (33), `precision/*`, `decay_reading.py`, `depth_law.py`, `filter_transforms.py`, `newton_schulz.py`, `update_norms.py`, `relative.py`, 22 primitive hook defs (`Primitive.stated / param_stated / upstream_stated / post_solve_premises / capture_stated / regime_reads`, base.py:532-706, Q).

### 2c. Class tally (rows 1-88; a row with two classes counts in each)
| class | rows | share |
|---|---|---|
| D (derived from logs / claims / differential re-evaluation) | 4(placement), 8, 9, 12, 22, 29, 30, 47(part), 55(part), 60, 63(part), 65, 66(part), 67(part), 69 = **15** | ~17% |
| H (hand predicate) | **~63** | ~72% |
| R (removal / filter / discharge) | 5, 6, 7, 11, 31(part), 33, 34, 35(part), 37, 41, 54(part), 71, 72, 83(part), 85 = **15** | ~17% |
| U (user supplied) | 20, 68, 75, 87 = **4** (+ partial in 20) | ~5% |
(P by row count; classes overlap.) Hybrid rows 4, 9, 47, 55, 56, 63, 66, 67: the *placement* is derived, the *premise content* hand-listed.

## 3. Summary

### 3a. Numbers
- Stated kinds: ~173 constants (assumptions.py) + 126 (elsewhere, non-primitive) + 56 (primitives) = **~355 constants**, + ~103 computed constructions (26 factory functions, 4 `per_op` families, ~72 inline). Evidence: 9 constants CHECKABLE (+4 factories), **0** REFERENCED, 1 IRREDUCIBLE path (`supplied`, DataLaw), 164 STATED (95% of assumptions.py).
- Attachment sites in scope: **~88 rows** (58 in solve.py, 30 elsewhere), plus 22 primitive-hook definitions that feed them (other swarm).
- By class (rows): D ~15, H ~63, R ~15, U ~4.
- Two channels (P, from the code): `Derivation.stated` is seeded by `_stated` (solve.py:8532) with **every op's declared `Primitive.stated` regardless of whether any rule read it** (hand, per op kind); `param_stated` is the per-rule channel, placed by logs (`_premises_by_rule`, `backward_regimes`) plus ~20 hand `by_param` appends (4106-4150). Only the placement is derived; the premise *set* a primitive may state is hand-listed.
- Share of `Derivation.stated` entries arriving through DERIVED paths (C; manual classification of the 140 distinct kind-names across the 27 goldens `tests/golden/derivation/*.txt`, by occurrence-weighted count, 10997 name occurrences; names containing commas were split so figures are approximate): kinds arriving via log-derived regimes or differential comparison: **10 of 140 kinds (7%), 1097 of 10997 occurrences (10%)** (trained/random backward independence, summed backward noncancellation, backward alignment, random/activation forward independence, vanishing Z-dot, attainment step undetermined, value-change coherence, unbuilt change independence); hand solve-level sites in this slice: **53 kinds (38%), 2749 occurrences (25%)**; primitive hooks / calculus / other swarms' sites: **77 kinds (55%), 7151 occurrences (65%)**, of which the repeated `floored divisor ...` names are 2855 occurrences (26%) alone. The per-kind golden `stated=[...]` lists contain duplicate names with different statements (transformer_heads_qk_glu: 68 entries, 44 unique names).

### 3b. Same premise attached at several sites with different conditions (divergence risk)
1. `RANDOM_BACKWARD_INDEPENDENCE` / `TRAINED_RANDOM_BACKWARD_INDEPENDENCE` (Q): (a) `Claim.regime` of the claims at claims/linear.py:249 (regimes_read, D, via `backward_regimes`); (b) `backward_scale.REGIMES` backward_scale.py:15 (decision records); (c) `init_law._uncertified` init_law.py:97, condition `drawn` = any matrix param not zero-init, **independent of whether a claim read it**; (d) solve.py:4517 `charge(RANDOM_BACKWARD_INDEPENDENCE, fresh)` under witness "fresh". Four conditions, one premise; (c) states it graph-wide, (a) per read. C: the sets can differ (over-statement via (c); (d) is the only site where a *hand* witness predicate decides, "fresh" implies reading the claim, which (a) would also log).
2. `NESTED_BUILT_SHARE`: onset.py:1175 copies it from an inner evaluation, solve.py:7357 deletes all prior ones and re-attaches one for `share_owners` only (`_nested_stated`) (Q). C: owner set = params of the listed uses; the inner evaluation's own reads of a share (e.g. `default` at unlisted contractions) are covered only through `contractions(d.graph)`, a second hand enumeration.
3. `INPUT_PROPORTIONAL_UPDATE`: primitive `stated` (concat.py:113), exported by `_premises_by_rule`, skipped via `decided` pairs (solve.py:2756) and deleted from `d.stated` at :4424 only when all concats decided; `_concat_consumers` uses `contracts_joined_axis`, a hand structure predicate, as the decision gate (Q). Two removal gates (pair skip, global delete) with different conditions (`built is None` per op vs `undecided` any).
4. `TRAINED_ALIGNMENT`: D at onset.py:1155 and 4138-4144, plus `REFUSED_RECURRENCE` replacement; three readers state it themselves (onset.py:858 docstring: derive, compounding, precision.range, alignment_params): four copies of "each reader states it" (Q). C: a reader that forgets is under-stating; no uniform rule.
5. `USE_POSITIONS` (solve.py:4695, `mean_shares`) vs `USE_EFFECTIVE_POSITIONS` (`positions_stated`, primitives/base.py:1537) vs `positions_stated` attr set at graph build (base.py:1566): three predicates over related quantities (Q).
6. `EPS_DAMPED_ONSET`: added :3886 per names from `size_eps` (conservative `return names` on refusal :3856/:3859), stripped at :3903 and recomputed in `eps_sized_for`; `eps_mismatch` :3941 compares sets (Q). P: sound by construction on refusal (all names), but the stripped-then-recomputed set could differ from the original if `size_eps` is non-monotone (C).
7. Name-collision: kinds with several `Stated` identities per name (the 8 per-op `floored divisor ...` entries; `norm ball inactive` two statements, norm_ball.py:82,98). `Rests`/`rests_on` key by name, so name-level soundness checks coalesce them (C).

### 3c. REMOVAL sites that might drop a needed premise (all C unless noted)
1. **measurable.py:302 `stated`** (+ `decided` :305): removes a premise whenever the hand-written certificate predicate `holds(facts, op)` is true. The predicate is a separate hand statement of "the claim's hypotheses hold here"; if weaker than the claim's, under-statement, recorded as `Decided(DERIVED)` (:312). Reasoning: no link between a certificate and the claim's `premises`/`regime`. (Primitive-side predicates; flagged because the removal is here.)
2. **solve.py:4283 `_tied_updates`**: strips `COPY_TIE_PAIRING` from both `stated` and `param_stated` although the rule logged it, replacing it with `Decided(BOUNDED)` + `NotMaximal`. P: this is intended and consistent with the certificate checker's "decided by Python" rejection (Cert.lean `unstated`, brief), i.e. the row is *not* certified. Not an under-statement if Cert counts BOUNDED as uncertified (brief says it rejects "decided by Python").
3. **solve.py:7357 `_nested_stated`**: deletes every earlier `NESTED_BUILT_SHARE` including the inner evaluation's own per-owner attachments, then re-derives owners from `shares.shares/default` + `share_owners`. Under-statement if an inner read of a built share exists for a use not in `uses` (e.g. `share is None` entries are excluded: `share is not None and share != ONE`).
4. **solve.py:4165-4175 `_deduplicate`**: drops a child per parameter when its parent is in that parameter's set and `Claim.entails` proves parent => child; the child's consequence claims at *other rows of the same parameter* are covered only if the parent covers the same rows. Conditions are per-parameter, not per-row; the claims' `rests` are per row (Cert.lean checks rows). Only 1 `entails=` on a constant (ATTAINED_STEP_MAGNITUDE), plus `Claim.entails` pairs in claims/ (other swarm), so low blast radius today.
5. **solve.py:2800 / 4151 `HELD_KINDS` filter**: removes `SAMPLED/KEPT/BOUNDED/HELD_INITS` names from `stated` from the premise closure and re-adds them from `_held_stated` (:4824, per-kind aggregated statement). P: re-added from a different derivation (Verdicts), so a closure-reached held premise whose Verdict was never recorded would be dropped; condition is name match only (`s.name in HELD_KINDS`).
6. **solve.py:2798 `BROAD_PREMISE_EXPORT`**: dropped from `param_stated` (kept in `stated` as "premises read broadly"). Intended marker, not a premise.
7. **solve.py:4424 / 2756** concat decided removal: sound iff `_concat_built` fully captures the readers' slices (docstring: returns None otherwise); the gate uses `d.grad` non-None; C: a concat whose gradient is None (`g is None`) is not marked undecided and thus its premise is removed from `d.stated` (:4424 `concats and not undecided` ignores ops with `g is None`), while the op's premise is not placed on any row either (no gradient reads it). Plausibly sound; flagged because the filter is global.
8. **solve.py:3903 `eps_sized_for`**: see divergence 6.
9. **validate.py:2203 `held_reading`**: removes `free.stated - held.stated` from d, while forward/gradient/param rows stay d's (docstring :2182). If a premise logged only by a free-reading change row is also logged by one of the retained forward/gradient rows (both read through the same op), it is dropped from d. Validation-only (the held reading is a measured-step comparison), so does not reach coefficients.
10. **capture.py:122 `Capture.stated`**: includes obligation premises only for DERIVED/CONDITIONAL outcomes. Other outcomes carry no rule (refused), so none needed.

### 3d. Observations for the calculus design
1. P: premise *placement* has one derived mechanism (rule-call logs: `regimes_read`, `row_regimes`, `rests_on`, `backward_regimes`) and everything else is a hand predicate. The 63 hand rows are the shape a uniform "each rule instance carries its theorem's hypotheses" calculus would delete; the strongest candidates are rows 1, 2, 13, 15, 19, 28, 41-44, 51-52, 58 (all re-decide, per parameter, a fact the rule that used the quantity could log).
2. P: `Derivation.stated` is a union of declared-per-op premises, not of premises of rules that fired; only `param_stated` is read-driven. An under-statement cannot occur in `stated` by construction of the union but over-statement is the default there.
3. C: five REMOVAL families exist with five different gates (hand certificate, `Decided` BOUNDED, `entails` dedup, `HELD_KINDS` name, `_nested_stated` re-derivation); a uniform discharge rule (premise removed iff a decided fact of the same name is recorded and the certificate accepts it) would replace all five.

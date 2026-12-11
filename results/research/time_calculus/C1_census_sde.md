# C1 census: SDE / clock / memory-class layer (master c2b094b52a; read-only, nothing executed)

Labels: QUOTED (path:line), PROVED (argument given), CONJECTURE. Paths are under `tensor_engine/`. Spans are first to last
non-blank line (awk), docstrings included. The 117 blank separator lines of sde.py are unattributed. The
category of a block is its dominant one: (a) exponent algebra, (b) case dispatch, (c) stated premise text, (d) numeric
constants and exact numerics, (e) refusal / Undetermined branches, (f) validation / plumbing.

## 1. Table

### sde.py (1465 lines)

| block | span | lines | cat |
|---|---|---|---|
| imports, B, D | 1-34 | 35 | f |
| `Exposure` | 37-48 | 12 | f |
| `parameter_exposures` | 51-77 | 27 | f |
| `BaseHyperparameters` | 80-96 | 17 | f |
| `parameter_schedules` (incl. cap-under-moving-memory refusal 122-125) | 99-133 | 35 | f/e |
| `NO_JOINT_DRIFT_DIFFUSION_SCALING`, `NO_ISO_HORIZON_FAMILY` | 136-143 | 8 | e |
| `ISO_HORIZON` | 145-154 | 10 | c |
| `UNREAD_DURATION_EXPONENT` | 155-158 | 4 | e |
| `_objective_batch` | 161-168 | 8 | f |
| `_summed` (A and noise + B) | 171-174 | 4 | a |
| `asserted_duration_exponent` | 177-186 | 10 | c |
| `eps_premise`, `CO_SCALED_EPS`, `DOMINANT_EPS` | 189-222 | 34 | c |
| `_unasserted_duration`, `matched_horizon` (+ `_MATCHED_HORIZON_IS`) | 225-244 | 20 | e/f |
| 17 module `Stated` (list below) | 247-374 | 128 | c |
| 6 `Choice` enums (`EpsilonResponse` 396-400) | 377-413 | 37 | f |
| `TrainingScale` (`__post_init__` 445-475; `_dominant` 477-499; `moments` 501-527) | 415-527 | 113 | f 81 / d 23 / c 11 (the "two-moment dominance" Stated 517-526) |
| `Undetermined` | 530-535 | 6 | f |
| `row_premises`, `entrywise_batch_law` | 538-561 | 24 | f/e |
| `ScheduleExponents` | 564-589 | 26 | f |
| `_filter_power_sums`, `momentum_filter_tau` (tests only) | 592-604 | 13 | d |
| `_claim_names`, `_has_joint_scaling` | 607-612 | 6 | f/a |
| `_memory_error` | 615-643 | 29 | b/e |
| `_tail_moves` | 646-662 | 17 | b |
| `_power_cells` (cells and walls of positive powers) | 665-677 | 13 | d |
| `_response_stays_stated` | 680-694 | 15 | b/e |
| `_gaussian_response_assumption` | 697-704 | 8 | c |
| `_fixed_offset_assumption` (rho3 tau sqrt(D)/B corner check; 3 `Stated`) | 707-756 | 50 | d 38 / c 12 |
| `_filter_moment_scales` | 759-762 | 4 | b |
| `_averaging` | 765-771 | 7 | a |
| `_base_gaps` | 774-781 | 8 | f |
| `_filter_gain` | 784-813 | 30 | a |
| `_filter_rms` | 816-825 | 10 | a |
| `_clock_powers` | 828-836 | 9 | a |
| `_run_sum` | 839-843 | 5 | a |
| `_tail_decay` | 846-852 | 7 | a/d |
| `_filter_parts`, `_leading` | 855-881 | 27 | d |
| `_squared_weight_ratio` | 884-940 | 57 | a/d |
| `_filter_sum` | 943-945 | 3 | a |
| `_run_clock_carrier` | 948-960 | 13 | b/e |
| `_filtered_state`, `_readout_response` | 963-976 | 12 | a |
| `_readout_certificate` | 979-1008 | 30 | b/e |
| `_mehler_covariance`, `_long_run_covariance` | 1011-1026 | 16 | c |
| `_shared_damping` | 1029-1040 | 12 | a/b (eps) |
| `_trained_scale` | 1043-1054 | 12 | a/e |
| `_rule_data` | 1057-1060 | 4 | f |
| `clock_bound_record`, `equal_betas_record`, `horizon_bound_record` | 1063-1088 | 26 | c |
| `schedule` | 1091-1465 | 375 | see next |

`schedule` by block: signature + docstring 1091-1113 (23, f); validation 1114-1134 (21, f; 6 `raise ValueError`);
exposure, clocks, steps, moments 1135-1147 (13, a); off-family 1148-1152 (5, e); premise list 1153-1164 (12, c);
moving-beta step-bound decision 1165-1189 (25, b); eps response, stays-stated, uncorrected 1190-1204 (15, b/e);
weak force, custom clocks, `_memory_error` 1205-1215 (11, b/e); explicit undetermined and skew 1216-1231 (16, b/e);
damping, output, early return 1232-1251 (20, e); gain, v, filter scales, u, eps 1252-1287 (36, a); fast / gated /
joint 1288-1307 (20, b); response and gated branches 1308-1373 (66, b/e/c); joint, drift-only, duration 1374-1387
(14, a/b/e); lr, decay, coupled L2, update, step diffusion 1388-1437 (50, a); clip, eps premise, extra premises
1438-1454 (17, c/e); return 1455-1465 (11, f).

The 17 module `Stated` in 247-374: DISPLACEMENT_READING, OPTIMUM_TRANSFER, FIXED_MEMORY_RESPONSE, DECLARED_RESPONSE,
COUPLED_L2_BALANCE, SLOW_MEMORY_RESPONSE, CENTRED_RESPONSE_SUSCEPTIBILITY, CENTRED_RESPONSE_LAW, BETA_CLOCK_KEPT,
HYBRID_LIMIT, STEP_DIFFUSION_RESPONSE, FILTERED_RMS, FAST_STATE_DIFFUSION_LIMIT, NONDEGENERATE_INNOVATIONS,
SIGN_SUSCEPTIBILITY, NORM_GRADIENT_SUSCEPTIBILITY, FORGETTING_CONDITION. The 18th module one is ISO_HORIZON (145).

### Other files

| file / block | span | lines | cat |
|---|---|---|---|
| symbolic_betas: exceptions, header, `as_gaps`, `depends_on` | 1-40, 298-308 | ~62 | f |
| symbolic_betas: polynomial dict arithmetic, multivariate gcd | 42-126 | 85 | d |
| symbolic_betas: `Gaps` (exact rational function, numpy guards) | 133-249 | 117 | d |
| symbolic_betas: `Lead`, `_bernstein_sign`, `_poly_lead`, `lead` (order and sign on clocks) | 252-295 | 44 | a |
| step_damping: `_worse`, `_gradient`, `_peak`, `_built_deficit` | 22-42, 90-91 | ~20 | a |
| step_damping: `_gradient_reads`, `_response_degree` | 94-156, 168-176 | 72 | b |
| step_damping: dataclasses, `_update_dependencies`, `_damping` loop (deficit rule 233-235) | 45-87, 159-165, 179-276 | ~184 | f/a |
| damped.py (eps use recording; no exponents) | 1-88 | 88 | f |
| decay_reading: 3 `Stated` | 19-53 | 35 | c |
| decay_reading: `step_shares`, `own_init`, `_share` | 104-158 | 55 | a |
| decay_reading: `readings` | 175-214 | 40 | b |
| decay_reading: `holds_at`, `_crossover` (709 overflow bound at 220) | 161-172, 217-222 | 18 | d |
| decay_reading: `DecayRun`, `Reading`, enum | 56-102 | 37 | f |
| compounding: time-axis parts: `exponents` 312-359, `_update` 263-281, `_flush_and_eps` 284-309 (6 refusals), `onsets` 372-405, `_onset` 458-477 | | ~147 | a/b/d |
| compounding: rest (float-format rounding numerics: `ema_step`, `rise_band`, `ratchet_*`, `rounded_mean`, quantile) | | ~330 | d (not clock logic) |
| calculus: `Optimizer.noise_powers`, `sized_by_peak`, `step_gradient`, `memory_*_for`, `rule_data_for`, `assumptions_for` (FALLING_STEP attach 259-264) | 137-150, 160-165, 215-228, 251-270 | ~53 | a/b |
| calculus: `H`, `MemoryClass`, `GapOrder`, `horizon_power`, `gap_order`, `MemoryClocks`, `_composed_memory_class` | 318, 355-427 | ~63 | a/b/e |
| calculus: `_bias_correction` | 435-450 | 16 | d |
| calculus: `ResponseScope`, `TransformRuleData`, `transform_rule_data` | 462-536 | ~71 | f |
| calculus: `Transform` time attrs (`bias_corrected` 574, `second_moment_bias_corrected` 575, `memory_class` 594, response_* 603-614), `damping` 656-659, `below_damping_degree` 728-730, `uncorrected_damped_moment` 750-753, `lag_response` 770-773, `step_scale_filter` 842-844, `momentum_filter` 846-848 | | ~45 | b/f |
| calculus: `Wrapper` forwarding + `memory_class` | 947-977, 996-1001 | ~20 | f |
| calculus: `SHARED_DAMPING`, `falling_step_cap`, `FALLING_STEP` | 1050-1076 | 27 | c/d |
| calculus: `Identity` time parts | 1091-1105, 1115, 1148 | ~14 | b |
| calculus: `Elementwise` time parts (memory 1355-1374, flags 1362-1464, `ADAM_RESPONSE_SCOPE` 1310-1326, `moments` 1559-1576, `filtered` 1595-1605, `momentum_filter` 1670-1673) | | ~95 | b/c/d |
| calculus: `LAG_LIFT`, `lag_bounds`, `memoryless`, `lag_count` (tolerances 1e-9, 64, 1<<20) | 1760-1766, 2126-2175 | ~60 | c/d |
| calculus: `Momentum.filter` | 2259-2285 | 27 | d |
| calculus: `Orthogonal` time parts (memory 2323, 2340-2344, `_mu` 2496, `lag_response` 2503, `momentum_filter` 2533) | | ~25 | b |
| calculus: `Kronecker` (2614-2622, 2637-2642, 2737, `execute` 2757-2781, 2796) | | ~43 | b/d |
| calculus: `Rotated` (2860-2880, 3036, `execute` 3048-3076, 3090) | | ~45 | b/d |
| calculus: `Grafted` (3109-3118, 3141-3149, 3216-3224, 3277-3285, 3306-3310) | | ~40 | b |
| calculus: `step_degree`, Chain / Constraint / Manifold / Assignment `noise_powers`, `below_damping_degree`, `memory_class_for`, `rule_data_for` | 3356-3359, 3509-3527, 3654-3660, 3724-3733, 3917-3962 | ~45 | a/b |

### 2. Totals

Per file (primary-category lines; sde.py exact by block, calculus.py and compounding.py hand-measured, +-10%):

| file | a | b | c | d | e | f | total lines |
|---|---|---|---|---|---|---|---|
| sde.py | 287 | 257 | 274 | 110 | 60 | 360 | 1465 (117 blank) |
| symbolic_betas.py | 44 | 0 | 0 | 202 | 0 | 62 | 308 |
| step_damping.py | 30 | 72 | 0 | 0 | 0 | 154 | 276 |
| damped.py | 0 | 0 | 0 | 0 | 0 | 88 | 88 |
| decay_reading.py | 55 | 40 | 35 | 18 | 0 | 74 | 222 |
| compounding.py | 67 | 26 | 0 | ~384 | 0 | ~0 | 477 (~330 is rounding numerics) |
| calculus.py (time parts) | ~60 | ~80 | ~38 | ~190 | ~12 | ~300 | ~680 of 4032 |

Totals over the scope: about 540 a, 475 b, 360 c, 900 d (of which ~330 compounding rounding and ~200 exact
rational-function arithmetic), 70 e, 850 f. About 3500 lines read, of which 1320 (a+b+c) carry the clock and memory
logic and 900 are numerics.

`Stated` counts: sde.py has 33 `Stated(` definitions: 18 module-level (17 in the list above + ISO_HORIZON), 1
`asserted_duration_exponent`, 2 in `eps_premise`, 1 in `TrainingScale.moments`, 1 `_gaussian_response_assumption`,
3 in `_fixed_offset_assumption`, 1 `_mehler_covariance`, 1 `_long_run_covariance`, and 5 inline in `schedule` ("optimizer
memory class" 1155, "declared fixed-memory response exponents" 1312, "transform response degree" 1326, "centred
stationary response" 1340, "Gaussian response not derived" 1453). Elsewhere in scope: decay_reading 3 (DECAY_BOX,
DECAY_HORIZON, DECAY_FIXED_POINT), calculus time parts 3 (SHARED_DAMPING 1050, FALLING_STEP 1069, LAG_LIFT 1760) plus the
`ResponseScope` text ADAM_RESPONSE_SCOPE 1310-1326. symbolic_betas, step_damping, damped, compounding define none
(compounding imports GAUSSIAN_* from `assumptions`). sde.py also imports 7 premises from `assumptions`
(MOVING_BETA_STEP_BOUND, RUN_WITHIN_STEPS, REPRESENTABLE_SECOND_MOMENT, ROW_MEMORY, ROW_STEP_HITS,
BATCH_COUPLED_STATISTICS, IN_BATCH_SCORES).

Refusals (hand count): `schedule` authors 14 distinct message texts (11 inline: 1197, 1203, 1210, 1220, 1225, 1237, 1307,
1317, 1369, 1384, 1412; 3 constants used at 1152/1300/1380/1382) plus 6 `ValueError` (1115, 1126, 1128, 1132, 1134,
1223). Helpers add 36 distinct texts (`_memory_error` 4, `_tail_moves` 2, `_tail_decay` 1, `_clock_powers` 1, `_averaging`
1, `_base_gaps` 1, `_leading` 2, `_filter_gain` 1, `_squared_weight_ratio` 3, `_run_clock_carrier` 1,
`_readout_certificate` 4, `_shared_damping` 1, `_trained_scale` 2, `_unasserted_duration` 1, `entrywise_batch_law` 2,
`parameter_schedules` 3, `_objective_batch` 1, `parameter_exposures` 2, and two texts copied three times: "declares no
executed momentum filter" at 632/800/901 and "not evaluated at symbolic betas" at 634/802/903). About 50 refusal texts in all.
The `schedule` early return (1238-1250) and the late `Undetermined` fan-out (1388-1393, 1440-1443) each repeat the same
8-field "all Undetermined" construction.

`memory is MemoryClass.X` branches in sde.py: 21 lines, 19 inside `schedule`. FIXED (incl. "is not FIXED") 15: 122, 762,
1147, 1195, 1217, 1221, 1292, 1294, 1295, 1296, 1319, 1331, 1367, 1371, 1452. SLOW 3: 1250, 1298, 1465. HYBRID 3: 1131,
1264, 1291 (plus 1298's else-branch). Transform dispatch is never by type; `schedule` reads ~17 declared transform
fields: `step_form is ADAM` 1173, `second_moment_sized` 1168, `keeps_second_moment` 1131, `uncorrected_damped_moment`
1201, `executable` 1212, `bias_corrected` 789, `centred_response` 1324, `monotonicity` 992/1352/1364, `response_scope`
1191, `centring_claims` 709, `entrywise` 718, `weight_relative` 1383, `clip_premise` 1438, `cap` 122, `unit_ball()`
994/1000.

### Per memory class: which `schedule` / helper branches are specific

- FIXED (15 mentions, ~82 lines): `require_first=False` 1147; stays-stated fixed argument 1195; stationary_response
  UNDETERMINED 1217-1220; SKEWED with `SkewBatchRegime` (3 values) 1221-1228; `gated`/`joint` 1292-1296 with
  FIXED_MEMORY_RESPONSE; `_readout_response` forced even with v None 1319-1320; centred law, gaussian-derived vs
  transform-declared, CENTRED_RESPONSE_* 1324-1351; offset certificate `_fixed_offset_assumption` 1371-1373; "Gaussian
  response not derived" 1452-1454; `(b, b)` filter scales 762; the cap refusal is for the other two classes (122).
- SLOW: SLOW_MEMORY_RESPONSE 1298; `augmented_state` "integrated Ornstein-Uhlenbeck first moment" 1250, 1465. Its
  other behaviour (v = `_squared_weight_ratio`, `_filter_gain`, EMA clocks) is the shared `weak` path.
- HYBRID: second moment required 1131; `v = Mono()` shortcut for a linear unfiltered-damping readout 1264-1265; excluded
  from `fast` for linear readouts 1291; HYBRID_LIMIT 1298.

Per transform (no branch names one; each is a declared field the rule reads):

| transform | time-axis declarations (calculus.py) |
|---|---|
| Identity (SGD) | memory SLOW default, hybrid ValueError 1104-1105, `below_damping_degree` None 1115, heavy-ball filter 1148 |
| Elementwise (Adam, Lion, Adafactor, Adam-mini) | memory default SLOW if damped else FIXED 1367, hybrid ValueError 1373-1374, `bias_corrected` = damped 1362-1364, `second_moment_bias_corrected` 1437-1439, centring/response claims Adam-only 1445-1470, damping on sqrt(V) or V 1419-1424, EMA vs Lion geometric filter 1670-1673, bias-correction execution 1559-1576 |
| Orthogonal (Muon) | memory FIXED default, momentum 0.95 only on fixed, slow executes beta1 2323, 2342-2344, 2496-2498; hybrid ValueError 2340-2341; not bias corrected; `lag_response` fixed only 2503-2509; `below_damping_degree` by orthogonaliser 2471-2472 |
| Kronecker (Shampoo) | memory SLOW 2614, `bias_corrected`, `second_moment_bias_corrected` 2615-2622, EMA filter 2796-2797, stat correction executed 2769-2781, `every` refresh 2613 |
| Rotated (SOAP) | memory SLOW 2860, same flags 2861-2867, EMA filter 3090, stat correction computed and dropped 3061 |
| Grafted | composed memory 3116-3118, `bias_corrected` and `step_scale_filter` from the norm 3109-3114, `momentum_filter` from the direction 3306-3307, `second_moment_bias_corrected` all parts 3141-3144, `uncorrected_damped_moment` any 3146-3149, min eps and SHARED_DAMPING 3216-3224, 3277-3279 |
| Wrapper | forwards bias flags and filters 947-977; composes memory with `imposed_memory` 996-1001 |
| Assignment / Manifold | non-raw manifold forces FIXED memory 3932-3936 and clears centred/response data 3951-3957; `noise_powers` 3724-3726 |

## 3. Exposure path

QUOTED sde.py:1135-1143:
`batch = B + e; tokens = D + e; horizon = batch - tokens; beta_i = clock_i + e * (clock_i.batch + clock_i.tokens)`, and
the same `value + e * (value.batch + value.tokens)` for `mean_gradient` and `displacement`. Here `e = exposure.scale`
(route.py:830: `k - N`, the top-k count over the expert count) and `Exposure.constant` = k0/N0 at the base build.

Algebra (PROVED from Mono addition): the expression is the substitution B -> B e, D -> D e inside each monomial of
batch and tokens, so a clock monomial B^b D^t becomes B^b D^t e^(b+t). For a horizon-power clock (B/D)^p, b + t = 0, so
`beta_i` is unchanged: an expert seeing B a/N examples per step (e = a - N) keeps 1 - beta1, 1 - beta2 = (B/D)^p, also
`horizon` = B/D and `steps` = D/B (e cancels in 1137 and 1144). Fixed clocks stay Mono(). Only a clock off the horizon
(e.g. B^p, the "memory kept in examples" case that `GapOrder.OFF_HORIZON` names, calculus.py:369) picks up e^p; it is then
refused anyway at `_clock_powers` (833) unless fixed. So for every shipped class the exposure has no effect on the beta
clocks; it enters through `mean_gradient`, `displacement`, `moments(batch=B+e, tokens=D+e)` (noise sigma / sqrt(B e)),
the base ranges of the e axis, and the exact constant `c^(-1/2)` in the offset corner check (sde.py:741).
`Exposure.constant` never enters lr, eps, decay or the clocks.

Derived or hand-coded: one identity written once for the clocks (1139-1140) and once for A and Delta (1141-1143), the
same idiom three times, not factored. It is derived from a modelling premise (tokens and batch are both thinned by the
same share e) that is not a `Stated` of its own; `Exposure` and `TrainingScale.noise_dominated` docstrings (sde.py:39, 436-443) carry it.
Not shifted by e: `token_noise`, `stationary_mean_response`, `integrated_covariance` (declared inputs), `duration_exponent`
(read at own tokens by definition, 1403).

## 4. Eps placement: every site

| site | rule in one line |
|---|---|
| sde.py:396-400 `EpsilonResponse`; 1190 default CO_SCALED | the user declares eps co-scaled with what it is added to, fixed-dominant, or open |
| sde.py:1196-1197 | UNDETERMINED sets `moment_error`: the whole schedule (lr too) is Undetermined, not only eps |
| sde.py:1232-1236 | FIXED_DOMINANT: the step's damped quantities are replaced by a constant (`output.without(damping)`) |
| sde.py:1280-1286 | undamped: eps None; FIXED_DOMINANT: eps = Mono() (a constant eps is a gauge); else `_shared_damping` |
| sde.py:1029-1040 `_shared_damping` | eps tracks the smallest of the damped quantities' scales `grade.first filter_a + grade.second filter_b`; crossing scales: Undetermined; a strict min sets `shared` |
| sde.py:1446-1449 + calculus.py:1050 `SHARED_DAMPING` | adds `eps_premise` (co-scaled or dominant text, 193-222) and SHARED_DAMPING when scales differed |
| sde.py:197-203 | dominant: eps enters the step with the power of the marked node, `Mono.of(eps=power)`; lr then fixes only lr * eps^power |
| sde.py:204-212 | co-scaled: eps carries the gradient degree of the damped quantities; gradient rescale c with eps c^d scales the step by c^(output degree), exactly iff `covariant` |
| sde.py:1201-1204 | an uncorrected running second moment under a clock outlasting the run is set by its zero init: refuse |
| sde.py:1166-1189 | `damped = eps > 0` gates the Adam step-bound records (`clock_bound_record` 1063, `equal_betas_record` 1071, `horizon_bound_record` 1079) and REPRESENTABLE_SECOND_MOMENT |
| calculus.py:1419-1424 `Elementwise.damped_quantities` | eps on sqrt(V) (power 1) or on g^2 inside V (power 2), formed in the state dtype |
| calculus.py:656-659, 728-730, 1547, 2471, 2737, 3036, 3281-3285 | `damping` and `below_damping_degree` per transform (1 / None / probe sum for Grafted) |
| calculus.py:3277-3279, 3216-3224 `Grafted.eps` | one group eps: `mono_min` of the parts' eps exponents, SHARED_DAMPING if the two differ |
| calculus.py:259-264, 1069 `FALLING_STEP`, 1058 `falling_step_cap` | degree < 0 needs damping and the cap constant `(k/-d)^(1/p)((1+k)(-d)/((1-d)k))^((1-d)/p)` |
| calculus.py:750-753 `uncorrected_damped_moment` | keeps V, V uncorrected, damped: the case 1201-1204 refuses |
| calculus.py:3667-3668, 3721-3722, 3742-3743 `Manifold` | tangent step drops the damping; normalised keeps it but `below_damping_degree` None 3731-3733 |
| step_damping.py:233-235 | deficit = max((ref - peak)+ * degree, (eps_gradient - peak)+ * below_damping_degree) per step: eps damps a step below its sized gradient |
| damped.py:53-70 `consumed` | records each eps use's operand size (sum x^2 / sum |x|) under its declared quantity, so a test can see eps bypass its declaration; no exponent |
| compounding.py:219-231, 284-309 | eps's root must sit on each entry's root V (or inside v) to read a flushed entry's step as m/eps |

## 5. Suspected bugs and inconsistencies (all unexecuted)

1. CONJECTURE (medium, ~55%). Declared `stationary_mean_response` / `integrated_covariance` are not re-read at the
   parameter's exposure (sde.py:1309-1311) while A and Delta are (1141-1143); with a declared response on an expert,
   `_has_joint_scaling(m, gamma, horizon)` (1379) compares global-unit exponents to an exposure-invariant horizon. Which
   units the user states them in is documented nowhere (TrainingScale 418-433 comments only A, Delta, `duration_exponent`).
   `token_noise` is likewise not shifted, though a sigma with a D power would be read at the global D.
2. PROVED, quality (high). A memory class is the zero pattern of the clock pair: FIXED (0,0), HYBRID (0,1), SLOW (1,1),
   fixed by sde.py:1127 (a declared clock is zero iff the class default is) and `MemoryClocks.default` (calculus.py:414).
   So all 21 `memory is X` branches re-derive `beta1 == Mono()` / `beta2 == Mono()`; two sources of truth can disagree
   only through the cases 3 and 8 below.
3. PROVED (high), duplication. "cannot use hybrid memory: no running second moment" is raised in 3 constructors
   (calculus.py:1105, 1374, 2341) and again at sde.py:1131-1132; "unknown memory class" try/except ValueError is copied
   5 times (1099-1103, 1366-1371, 2335-2339, 2638-2641, 2877-2880). `horizon_power` (384-387) re-spells `H` instead of
   using it.
4. PROVED (high), dead code. `momentum_filter_tau` (sde.py:599-604) is imported only by tests/test_batch_duration.py:37,
   993. `matched_horizon`'s docstring (240-241) says it is read through `rules_data`; `rules_data.py` has no use (only
   tests/references.py:15, 348 read it). Its value is parsed back out of an `Undetermined` message
   (`lr.reason.rsplit(...)`, 244): any rewording of sde.py:233-236 silently changes a result. QUOTED.
5. PROVED (high), nit. sde.py:1179 `proved and not equal_betas` is redundant: `proved` needs `betas[0] < betas[1]`, which
   excludes `equal_betas` (1167).
6. QUOTED (medium), precedence. sde.py:1197 and 1220 assign `moment_error` outright, overwriting an earlier reason
   (e.g. NO_ISO_HORIZON_FAMILY from 1152) where every neighbour writes `moment_error or ...` (1209, 1215, 1237, 1258,
   1272, 1361, 1380). Only the reported reason changes, not the decision.
7. CONJECTURE (medium-low, 35%). SGD (no second moment) with slow memory reports `one_minus_beta2 = H` and the
   premise "second {orders[1]}" (sde.py:1154-1157, 1244, 1459; default clocks calculus.py:414): a clock and a gap order
   are stated for a moment that does not exist. Harmless unless an export reads `one_minus_beta2` for it
   (torch_bridge.py:127 refuses None only).
8. CONJECTURE (medium-low, 35%). `Assignment.memory_class_for` forces FIXED under a normalised or tangent manifold
   step (calculus.py:3932-3936) but `memory_clocks_for` still returns the optimizer's declared clocks (3938-3940): a
   `Chain(memory_clocks=...)` with a normalised sphere hits sde.py:1127-1129 "contradicts fixed memory" at schedule time
   instead of a refusal naming the manifold. Also the FIXED override means the clocks of Adam under a sphere are held
   O(1) by declaration (POST_FILTER_NORMALISATION_MEMORY), not derived from the filter.
9. CONJECTURE (low, 25%). `Rotated.execute` computes `_bias_correction(state, "stat", b2)` and discards it
   (calculus.py:3061) then adds eps to the uncorrected L, R before `eigh` (3067-3069), while `Kronecker.execute` divides
   by `stat_correction` (2774-2776); `Rotated` still declares `second_moment_bias_corrected = True` (2867). The eps shift
   is larger by 1/(1 - beta2^t) early in the run. `Elementwise.filtered` (1604) likewise calls `_bias_correction` for
   Lion and drops the result (vestigial state keys).
10. CONJECTURE (low, 20%). `eps_premise` unpacks `(power,) = ...powers_of(MARK)` (sde.py:197), a frozenset "one per
    regime" (grades.py:98-103): a damped quantity with two regimes raises an unpacking ValueError instead of a refusal.
11. PROVED (quality). Names reused with different types in `schedule`: `damped` bool (1166) then frozenset of grades
    (1254); `eps` the float parameter then a Mono / Undetermined (1282-1286); `scale` rebound (1141); `name` also a
    comprehension variable (1141). The 375-line function carries ~35 locals and 11 `moment_error or` merges.
12. QUOTED, scope limit (not a bug). sde.py:122-125 refuses any rank-capped transform under moving memory because
    `LAG_LIFT` depends on the clocks along batch and duration; sde.py:1381-1382 refuses the whole schedule when
    `duration_exponent` is asserted but unread. Both are listed refusals the time calculus would have to decide.
13. CONJECTURE (low, 20%). `_squared_weight_ratio` checks that the filter follows its declared first clock
    (sde.py:905) but not the second (index 1); `_memory_error` covers the tails of both, so no wrong value is visible,
    but the filter-to-clock tie is checked in two helpers with different coverage.

## 6. Algebra in disguise vs genuinely different cases

Single algebra (same Mono formula re-derived per branch): the exposure substitution (1139-1143, three copies of
`v + e(v.batch + v.tokens)`); the clock-to-filter valuation (`_clock_powers`, `_tail_decay`, `_run_sum`, `_filter_gain`,
`_squared_weight_ratio`, `_filter_parts` all evaluate the order of a rational function in (1 - beta) on clocks
(B/D)^p, which is `symbolic_betas.lead`, a min-plus valuation, then take min / + / halves of those orders); the
two-moment response (`_filtered_state`, `_readout_response`, `u`, `_shared_damping` and the unfiltered branch 1274-1279
all compute `SDE_TRANSFORM_RESPONSE` of `grade.first * filter_a + grade.second * filter_b`); the joint match
`2m - Gamma = horizon` re-checked at 612, 1150, 1333, 1379; the whole memory-class dispatch (point 2 above);
`_summed`, `_trained_scale`, `_averaging` and `max(1 - beta, 1/steps)` are max-plus on the same exponent vector. The
`SDE_*` claims (schedules.py:21-298; 19 `.exponent` calls in sde.py) already isolate each linear form once; what is
hand-written is the choice of which claim fires, with its premise, per branch.

Genuinely different cases: the dominance test (`_dominant`, corner signs over axis ranges: a decision, not algebra);
the exact sign of a leading part (Bernstein certificate, `lead`); whether a filter tail's gap vanishes on the clocks for
all (p1, p2) cells (`_power_cells`, the one place the walls of a min-plus comparison are enumerated);
the Gaussian-innovations response certificates and monotone-readout susceptibility (`_readout_certificate`, 5 premise
texts); the fixed-memory offset condition (rho3 tau sqrt(D)/B: a genuine inequality over corners); the moving-beta
step-bound decision (1165-1189: three different theorems with guards on betas and eps); the decay reading (`readings`,
q = (1 - lr wd)^steps vs box, with float overflow and edge numerics); rounding onsets (compounding); the falling-step cap
constant; the lag-lift sums. Roughly: 35% of the logic is the same min-plus valuation and exposure substitution
written per case, 35% is premise text and refusal text that a calculus would have to carry as data, and 30% are
genuine inequalities or number-theoretic checks (CONJECTURE: my classification of lines, not measured).

## Summary (10 lines)

1. Scope read: sde.py 1465, symbolic_betas 308, step_damping 276, damped 88, decay_reading 222, compounding 477, calculus time parts ~680 (of 4032); ~3500 lines.
2. sde.py categories: a 287, b 257, c 274, d 110, e 60, f 360 (+117 blank); `schedule` alone is 375 lines in 17 blocks.
3. 33 `Stated(` in sde.py (18 module-level); 3 more in decay_reading, 3 in calculus time parts; ~50 distinct refusal texts.
4. 21 `memory is MemoryClass.X` branches in sde.py (FIXED 15, SLOW 3, HYBRID 3); none dispatches on transform type (17 field reads).
5. A memory class equals the zero pattern of the clock pair (PROVED via 1127 and calculus.py:414), so those 21 branches are redundant with the clocks.
6. Exposure: `clock + e(b+t)` is the substitution B->Be, D->De; for any (B/D)^p clock it vanishes, so an MoE expert keeps 1-beta = (B/D)^p, horizon and steps; e enters only A, Delta, noise (B e) and an offset constant.
7. Eps placement: 20 sites; one derived rule (smallest damped scale, `_shared_damping`) plus two user-declared modes; UNDETERMINED eps kills the whole schedule (1196).
8. Findings: declared response not exposure-shifted (CONJECTURE), dead `momentum_filter_tau`, `matched_horizon` parses its own message, hybrid/memory validation copied 4-5 times, `moment_error` overwrites at 1197/1220.
9. Duplicated numerics: 5 copies of memory validation, 3 copies of the exposure idiom, 2 copies of the "all Undetermined" fan-out, 3 copies of two filter-refusal texts.
10. Most of sde.py's algebra is one min-plus valuation over clocks (B/D)^p plus linear `SDE_*` claim forms; the genuine inequalities (dominance corners, offset, step bounds, decay edge) are about 30%.

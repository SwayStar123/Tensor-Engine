# Census: premises attached by per-op and per-transform rules (master c2b094b52a, read-only)

Labels: Q = QUOTED (path:line), P = PROVED (argued in text), C = CONJECTURE. Paths are under `tensor_engine/`.
Counts are by grep/reading, not by running; "~" marks a count I did not enumerate exhaustively.

## 0. Headline

- Two premise channels exist side by side.
  - **Channel R (rule-logged, derived by evaluation):** a rule reads a claim; `Claim._read_regime` logs `claim.regime`
    (Q claims/core.py:565-572). Or a rule-language `Under` / `OnTestedInput` / `propagation_gain` calls `read_under` (Q
    rulelang/semantics.py:427-433, 441-457; rules.py:448). The premise is logged in the same evaluation as the exponent,
    gated by `growing(over)` (Q claims/core.py:282-289). It lands in `ctx.regimes` -> `Derivation.regimes()`
    (solve.py:7749, 1543) and in `row_regimes` (solve.py:6949).
  - **Channel H (hand hooks):** `Primitive.stated` family, `upstream_stated`, `post_solve_premises`, `capture_stated`,
    `param_stated`, `unit_l2_over`. Each is a function of op/attrs/assumptions with its own hand-written condition.
    `_premises_by_rule` (solve.py:2709-2748) only *places* a hook premise on the rows whose rule logged a regime of that
    name (`_matches`). A hook premise no rule logged goes on every row of the op, marked `BROAD_PREMISE_EXPORT`
    (solve.py:2741-2745).
- Slice totals (section 4): about 190 premise-attaching sites. Channel-R sites (`Under` nodes, activation_gain call
  sites, `OnTestedInput`, claim regimes) are 100% structurally tied. Channel-H sites are ~25% tied (computed from what
  the rule read) and ~75% conditional-by-hand.
- Nothing mechanical checks that H-premises (op-hook set) contain the R-premises (logged set) of the same op/row.
  The only consumers are `_matches` (placement) and the certificate's global `stated` list (section 2). C.

## 1. primitives/*.py

### 1a. Hooks in `primitives/base.py` (contract, path:line)

| Hook | base.py | Contract | Returns |
|---|---|---|---|
| `stated(op, assumptions)` | 552 | op's assumptions reported by `Derivation.stated`: `own_stated` each with its remainder (`beside`) | Stated |
| `own_stated` | 557 | default `self.assumes + coupled_examples(op) + count_rate_stated(op)`; overridden when conditions depend on attrs | Stated |
| `decided(op, assumptions)` | 562 | obligations the op decides in place of stating (REMOVAL) | Decided |
| `certificates(op)` | 567 | reading -> query(facts, op): a `measurable` fact discharges the reading at this use (REMOVAL) | dict |
| `state_projection` | 571 | (inputs whose sources a projection removes, the Stated it rests on) | Stated |
| `param_stated(op)` | 660 | premises used by params of the repeated block containing op | Stated |
| `upstream_stated(op, d, optimizer)` | 664 | premises carried by trainable params upstream, decided obligations, refused coefficients | Stated/Decided/NotDerived |
| `premise_reach(op, graph)` | 672 | which tensors' upstream params carry `upstream_stated` (default: inputs) | Tensor |
| `post_solve_premises(op, d, readers)` | 676 | premises/decisions needing solved scales and consumers | Stated/Decided |
| `capture_stated(op, laws, scales)` | 706 | premises of the capture-law result, beyond inputs' | Stated |
| `unit_l2_over(op)` | 710 | extents of unit L2 and what that rests on | (extents, Stated) |

Free functions that build premises for primitives: `coupled_examples` (1604), `count_rate_stated` (1645),
`forward_accumulation`/`product_sum`/`stream_depth_sums` (`assumes=` param, 1662/1715/2075), `floor_premises` (1978),
`branch_stated` (2013), `floor_read` (2054), `released_zeros_stated` (2429), `loaded_table_stated` (2435). Q for all lines.

### 1b. Per-module table (hooks that return premises; class `assumes` tuples)

Columns: own = `own_stated`/`stated`; up = `upstream_stated`; post = `post_solve_premises`; cap = `capture_stated`;
par = `param_stated`; cls = size of class `assumes`; S = distinct Stateds the hooks can return (incl. cls; attr-carried
or helper-computed ones counted as listed, `+v` = variable); cond = conditions are code branches.

| module | own | up | post | cap | par | other | cls | S | cond |
|---|---|---|---|---|---|---|---|---|---|
| act | 1 | | | | | | 0 | 1 regime (from `_lipschitz_claim(fn).regime`) + range premises (`_range_premises`, +v 1-3) | y |
| attend | 1 | | | | | | 2 | 6 (SPREAD_ATTENTION, PRODUCT_CHANGE_MOMENTS, HEAD_AVERAGED_SCORES, VALUE_CHANGE_COHERENCE, SCORE_REMAINDER, GAUSSIAN_SCORE_MOMENT_REGIME) | y |
| bias | 1 | | | | | | 0 | 1 (SHIFTED_ZEROS via `released_zeros_stated`) | y |
| concat | 1 | 1 | | | | | 1 | 2 (INPUT_PROPORTIONAL_UPDATE, CONTRACTED_CONCAT_AXIS) | y |
| contract | 1 | | | | | cert 1 | 1 | 3 (+CONTRACT_FORWARD_PRODUCT_LAW, _MOMENTS) | y |
| delta_rule | 1 | | | 1 | | | 4 | 11 | y |
| depth_push | 1 | | | | | | 0 | 1 (UNCORRELATED) | y |
| depth_read | 1 | | 1 | | | state_projection 1 | 1 | ~5 + tested-use set (up to 4) + floor set | y |
| feature_reduce | 1 | | | | | | 1 | 2 | y |
| feature_softmax | 1 | | | | | | 1 | 2 | y |
| hyper_residual | 1 | | | | | | 2 | 3 + `mixing_bound` attr (+v) | y (attr) |
| keymask | 1 | | 1 | | | | 2 | 3 + RESELECTION_UPPER_BOUND (Decided) | y |
| linear | 1 | | | | | cert 1 | 0 | ~10 (tested-use set 3-5, row law, COMMON_PART_POSITIONS, SPAN_RANK_POSITIONS, VANISHING_Z_DOT, RANDOM_FORWARD_INDEPENDENCE, UNDRAWN_INIT_READING) | y |
| mix | | 1 | | | | | 2 | 2 + `found.relies` (+v; DERIVED from `onset.invariances`) | y |
| mul | | | | 1 | | | 1 | 2 | y |
| norm | 1 | 1 | 1 | | | unit_l2 1 | 1 | 5 + floor set | y |
| pool | 1 | | | 1 | | | 2 | 4 | y |
| residual | 1 | | 1 | | 1 | | 0 | 1 + floor set | y |
| route | 1 | 1 | | 1 | | decided 1 | 3 | ~20 | y |
| scale | 1 | | | | | decided 1 | 0 | 2 (LOADED_TABLE_ENTRIES, MULTIPLIER_SCALE_BOUNDS) | y |
| scan | 1 | | | | | | 1 | 2 (+ coupled) | y |
| sinkhorn | 1 | | | 1 | | | 1 | 3 + `_copy_defect` (+v) | y |
| stream_map | | 1 | | | | | 0 | 1 (TRANSPORT) | y |
| class `assumes` only (no hook override): dropout (2), gain (2), lerp (1), position_reduce (1), sink_softmax (1), softmax (1), shortconv (via `sum_rule`: TAP_INDEPENDENCE) | | | | | | | 8 | 8 | n (constant) |
| zero/offset/reshape/expand/add/rope/unfold/stop_gradient/stream/spatial_*/score_bias/grouped/gaussian_input/depth_stack/dependence | | | | | | | 0 | 0 | - |

Totals (Q by grep of `def own_stated|stated|upstream_stated|post_solve_premises|capture_stated|param_stated|unit_l2_over`
outside base.py): own_stated 19, `stated` 1 (bias), upstream_stated 5 (concat, mix, norm, route, stream_map),
post_solve_premises 4, capture_stated 5, param_stated 1, unit_l2_over 1, state_projection 1 = **37 premise-adding hook
overrides in 23 modules**; REMOVAL hooks: `decided` 2 (route.py:465, scale.py:94), `certificates` 2 (contract.py:169,
linear.py:296) = 4. Class `assumes` constants: 22 modules, 38 Stated entries (sum of tuple sizes). Every hook override's
condition is a code branch on op attrs/assumptions/graph (cond = y for all 23); only the 8 class-`assumes`-only modules
carry unconditional constants.
Premise-adding rule-side sites outside rulelang: `sum_rule` `assumes=` computations (hyper_residual.py:~283, mix.py:289,
shortconv.py:119, delta_rule.py:596,1022): 5, all conditional-by-hand but co-located with the sum they qualify.

### 1c. Where a rule reads a claim vs where the premise is stated

Mechanism R (tied, same code path): `Claim.exponent` -> `_read_regime` logs `claim.regime` gated on `claim.over`
(Q claims/core.py:565-572). Any `claim(...)` in a rule set carries its regime for free. Mechanism H (hook) is separate.

Examples (H vs R):

1. **linear.py:282-294 vs rulelang OnTestedInput.** `Linear.own_stated` calls `rules.tested_use_stated(rules.param_structure(op, a),
   quantity(POSITIONS), read_fans(op)[0], condition(READS_M))`. The rule side calls the *same function* with arguments
   recomputed from the rule env (semantics.py:453, 457). Shared predicate (`tested_use_stated`, rules.py:395), separate
   argument computation, and the rule side also passes `tied` (copy runs) which the hook never does (linear.py:285-287 has
   no `tied`). Divergence risk: COPY_TIE_PAIRING vs UPDATE_INPUT_ALIGNMENT (rules.py:407). C. Partially tied.
2. **hyper_residual.py:276-277 vs :283-285.** `own_stated` returns `self.assumes + (STREAM_CONSENSUS,) + mixing_bound`
   unconditionally (FIXED_MIXING always stated), while `sum_rule` states FIXED_MIXING only `if not stream_depth_tied`.
   The hook over-states relative to the rule (sound, loose). Under-statement is not possible here but the two conditions
   are independent. Q.
3. **depth_push.py:118-121.** `own_stated` states UNCORRELATED unless `rules.stream_depth_tied(op, a)` (rules.py:296);
   the forward rule reads `claims.RESIDUAL_FORWARD` (depth_push.py:~119 comment). The tied/untied choice appears in the
   hook and again in whichever rule consumes `depth_tied`; same predicate `stream_depth_tied` in both = tied through a
   shared function, not through one read. Q.
4. **attend.py:80-92 vs attend.py:177-182.** `own_stated` has hand conditions `heads = ... _grows_apart(...)`, `overlap`
   (via `assumptions.across_overlaps`), and `value_change_stated` (rules.py:347; computes `value_change_gains != prune(sum_gains)`,
   a recomputation of the gain the rule reads: DERIVED-by-recomputation). Meanwhile the Under nodes
   COEFFICIENT_GRADIENT_INDEPENDENCE / VALUES_GRADIENT_INDEPENDENCE (attend.py:177,182) are logged by the rule, not named
   in the hook. Two channels for one op, no containment check. Q.
5. **act.py:350-361.** `regime = _lipschitz_claim(fn).regime` (reads the claim's regime object: DERIVED from the claim the
   rule cites, `_by_fn`), but the range premises `_range_premises` (act.py:108-120) are recomputed from `input_regime`, and
   a graph rewritten after the build raises (act.py:358). Mixed: half derived, half hand. Q.
6. **contract.py:164-167.** `own_stated` adds CONTRACT_FORWARD_PRODUCT_LAW/MOMENTS iff not `_coherent(op, assumptions)`;
   the rule's own `activation_gain(OVER)` (contract.py:153) reads `activation_alignment` separately. The `certificates`
   hook (contract.py:169) then removes the product law by the `_distinct_sources` fact: a REMOVAL attached to a hook whose
   rule never mentions it. Q.
7. **mul.py:86-88, pool.py:225-227, route.py:623-625.** `capture_stated` re-calls `self.capture_law(op, laws, scales)` and
   compares with `Law.DIFFUSE`/`UNKNOWN`: DERIVED by recomputing the same function the capture pass used (capture.py:219).
   Tied by calling the same function; if `capture_law` changes in one place, both move. Q.

## 2. rulelang

Q: `Under(stated: tuple, e: Expr, over: Expr|None)` (rulelang/__init__.py:273-279): "``e``, a reading that rests on the
``stated`` assumptions (`claims.core.read_under`)... Lean reads ``e``: its model states no assumptions."
- Reader at solve.py:2775-2783 (`_count_gated`): collects Under nodes with `over is not None` from each rule set's
  `roots()` -> names of regimes gated on a growing count; used by `_premises_by_rule` to decide whether a charged
  reading is placed on a row only where the rule logs it (solve.py:2731-2736).
- Evaluator `_eval_Under` (semantics.py:427-433): `read_under(*node.stated, over=count)` then evaluates `e`. So every
  Under *names* its premise (the field is not optional; `_independent` emits a bare `Term` when `stated` is empty,
  rulelang/__init__.py:423). Q.
- **Lean:** `lean.py:141`: "(Under, OnTestedInput): # the Lean model states no assumptions" -> `expr(n.e, names)`. So the
  premise of an Under/OnTestedInput is **not carried into `Rules/Gen.lean`** (Q); grep of Gen.lean for stated/Under finds
  nothing but a doc comment at :381 (my grep, Q). The Lean rule model is premise-free by construction.
- **Certificate:** `certificate.py:198` builds `stated` = `derivation.stated` plus every `param_stated` value, i.e. the
  Python-side logged set (Channel R feeds it via `ctx.regimes`, Channel H via the hooks). The certificate carries a
  premise as a bound line `stated <name>`; Cert.lean's `unstated` check (per the brief, Cert.lean:474-491) compares a
  row's claim's `rests` against that global set. So an Under premise reaches the certificate only globally and only if
  the Under's premise name equals some claim's `Stated.consequence`. Under premises with no claim in their
  `consequence` list are carried but never checked against a row. C (reading of the brief plus certificate.py:198;
  Cert.lean not re-read).

Counts (Q by grep):
- Rule sets: 38 primitive modules define `rulelang.RuleSet(...)` (RuleSet count grep).
- Literal `Under(` in primitives: **20** (attend 2, delta_rule 4, depth_read 2, grouped 1, hyper_residual 2, linear 3, mix 2,
  route 1, shortconv 3). Helper-built Unders: `activation_gains` (rulelang/__init__.py:464, always ACTIVATION_ALIGNMENT,
  `over=size`) called via `activation_gain(s)` at contract.py:153, delta_rule.py:231, hyper_residual.py:58, mix.py:158,
  route.py:363 (5 sites) plus the Prune helper at rulelang/__init__.py:475; `pick`/`broadcast_pick` emit an Under only
  when `stated` is non-empty (:423,:431,:440) and **no caller passes `stated=`** (grep: 0 callers, 8 callers
  of pick/broadcast_pick with default `()`), so those helpers add 0 live premises.
- Distinct premises named by the 20 literal Unders: 12 = COEFFICIENT_GRADIENT_INDEPENDENCE, VALUES_GRADIENT_INDEPENDENCE,
  TRAINED_MEMORY, ACTIVATION_ALIGNMENT, GRADIENT_INDEPENDENCE, ORTHOGONAL_KEYS, UNCORRELATED_COPY_GRADIENTS,
  STREAM_GRADIENT_INDEPENDENCE, POLAR_ROUTER_ROWS, PER_BLOCK_ACTION, BACKWARD_ALIGNMENT, TAP_INDEPENDENCE.
  (+ UNBUILT_CHANGE_INDEPENDENCE via `propagation_gain`, rules.py:448; + tested-use set via `OnTestedInput`, rules.py:395-411.)
- Total Channel-R premise-naming sites: 20 literal + 5 `activation_gain` call sites + OnTestedInput (<=5) + the
  `propagation_gain` read = ~31, plus one implicit site per claim carrying a `regime` (count in the claims census).
- Which rules are in rulelang: the 38 modules above; the 8 without a RuleSet are helpers/non-op files (base, dependence,
  etc.). Does each Under name its premise: yes (field). Is it carried into Gen.lean: **no** (lean.py:141). Into the
  certificate: only as a member of the global `stated` list (certificate.py:198).

## 3. calculus.py, sde.py, measurable.py

### calculus.py (optimizer transforms)

Descriptors: `Transform.assumes: tuple = ()` (calculus.py:569), overridden as `assumes` properties at 1004 (wrapper:
inner + own + `with_rank_premise`), 1477 (Adam: `moment.assumption`), 2413 (Muon-like: rank one / full rank / flat
spectrum / capture), 2667 (Shampoo: rank one, SPECTRUM_SIZED_EPS vs FLAT_GRADIENT_SPECTRUM, FULL_RANK_GRADIENT), 2930
(SOAP: ROTATED_DAMPING, GAUSSIAN_GRADIENT...), 3217 (grafting: `uncertified_capture(norm.assumes)`, `SHARED_DAMPING`,
`with_rank_premise`), 3697 (manifold: TANGENT_STEP) and `stated_for` (3717-3719). Q.
Other premise sites: `with_rank_premise` (885-895), `flat_rank_premise` (1720-1729: cap -> FULL_RANK / CAPPED_RANK / None),
`SecondMoment.assumption` (1238-1242), `Monotonicity.why` (1329, 1334 `SIGN_`/`LINE_MONOTONICITY`), `spectrum_assumption`
(2397), `capture_assumptions` (2402-2410), `RankReading.stated` (1860-1864: INPUT_SET_DRIFT, ROUTED_SELECTION),
`declared_rank`/`full_rank_premise` (2082-2123; discharge: rank read off the graph replaces the premise = REMOVAL),
`clip_premise` (587, 959, 3169). 22 module-level `Stated(...)` definitions (grep `^[A-Z_]+ = Stated(`).

Classification (my count of sites; each is a property/function returning premises):

| class | sites | which |
|---|---|---|
| DERIVED (computed from what was read) | 9 | `flat_rank_premise(cap)` (function of the declared cap), `with_rank_premise` (rank_source already premises rank), `RankReading.stated` (drift/selection read off counts), `SecondMoment.assumption` (enum -> premise), `spectrum_assumption` (from `orthogonaliser.rules.spectrum(branch)`), `capture_assumptions` (`rules.proved_op`), `uncertified_capture`, `eps`-sharing in grafting (`epses` computed from probes), `stated_for` rank part |
| CONDITIONAL-HAND (hand condition picks premise) | 13 | Muon `assumes` (cap==ONE, branch=="linear"), Shampoo (`rank=="one"`, `_powers == 1/2`), SOAP (`_flat`, `decay is None`), Adam `assumes` (moment), manifold (`step=="tangent"`), wrapper own_assumptions, SHARED_DAMPING, TANGENT_STEP, clip, the Stated constants selected by `if` in 2413/2667/2930/3217 |
| REMOVAL | 3 | `full_rank_premise` / `declared_rank` (premise replaced by a read rank, 2082-2123), `with_rank_premise` early return when `fixed_multiple`/`sourced`, `clip_binds` (3400-3411: premise stays stated only if the clip does not bind) |
| Total calculus sites | ~25 |

### sde.py (time calculus: consumer of premises; counted for the total)

`schedule()` assembles `assumptions` by 28 `append`/`extend` sites (sde.py:1154-1453) plus 3 `decided.append` removals
(1180, 1182, 1185; `clock_bound_record`, `horizon_bound_record`, `equal_betas_record` replace MOVING_BETA_STEP_BOUND).
18 module-level `Stated(...)` definitions (ISO_HORIZON ... FORGETTING_CONDITION), 5 inline `Stated(...)` constructions
(1154, 1312, 1326, 1340, 1453).
- DERIVED/data-selected: `eps_premise(data, dominant)` (193; text reads power off `data.output`), `asserted_duration_exponent`
  (1451), `row_premises` (538; lookup-id structure read from the graph), `monotonicity.why` (1366), `clip` cap (1445,
  guarded by `clip_binds`), `_readout_certificate` premises (1359), `_gaussian_response_assumption`, `_fixed_offset_assumption`.
  ~9 sites.
- CONDITIONAL-HAND: the rest, e.g. FORGETTING_CONDITION on `scale.regime_change` (1159), DISPLACEMENT_READING on
  `scale.displacement` (1161), BETA_CLOCK_KEPT (1164), FIXED_/DECLARED_/SLOW_/HYBRID_ memory response by `memory is ...`
  (1296-1298), COUPLED_L2_BALANCE (1417), FILTERED_RMS (1428), STEP_DIFFUSION_RESPONSE (1436), SHARED_DAMPING (1449): ~19
  sites. Each append is co-located with the claim read it qualifies (e.g. STEP_DIFFUSION_RESPONSE at 1436 beside
  `SDE_STEP_DIFFUSION.exponent` at 1438), but the claim read does not log it: `SDE_*` claims there carry no regime, the
  premise is appended by hand. Q.
- REMOVAL: 3 `decided` branches (guarded by `proved`/`run_clock`/`equal_betas and adam_step`, 1167-1189): premise replaced
  by a decided record, with REPRESENTABLE_SECOND_MOMENT stated beside (1188-1189). Total sde sites: 31.

### measurable.py

No `Stated`s defined. REMOVAL machinery: `stated(op, facts, assumptions)` (295-302) filters `Primitive.stated` by
`certificates()` queries (the removal) and adds the trained parameter's own gradient reading (`provenance.own_reading`);
`decided` (305-312) records each discharged reading as `Decided(..., DERIVED, "measurable.<fact>")`. Query functions
(`independent_of_weight` 315, `independent_where_read` 320) are the REMOVAL facts. 2 functions, plus 2 per-primitive
`certificates` hooks (contract, linear) = 4 REMOVAL sites.

## 4. Totals and tie fraction

Counting each premise-attaching site once.

| group | sites | tied by construction (same read/computation) | hand-conditional | removal |
|---|---|---|---|---|
| Channel R: literal Under | 20 | 20 | 0 | 0 |
| Channel R: activation_gain call sites | 5 | 5 | 0 | 0 |
| Channel R: OnTestedInput + propagation_gain read | ~6 | 6 | 0 | 0 |
| Claim.regime logs (claims; count in claims census) | n/c | all | 0 | 0 |
| primitives: premise-adding hook overrides | 37 | ~7 (capture_stated x3 by recomputation, mix upstream `relies`, act regime, attend `value_change_stated`, pool `value_change_stated`) | ~30 | 0 |
| primitives: class `assumes` constants (22 modules) | 22 | 0 | 22 (constant, unconditional but hand-listed per module) | 0 |
| primitives: sum_rule `assumes=` sites | 5 | 0 | 5 | 0 |
| primitives: REMOVAL hooks (`decided` 2, `certificates` 2) + base `floor_*` | 4 | - | - | 4 |
| calculus.py | ~25 | 9 | 13 | 3 |
| sde.py | 31 | 9 | 19 | 3 |
| measurable.py | 4 (2 fns + 2 hooks counted above) | - | - | 2 |
| **Total (excl. claim regimes)** | **~159 attaching sites + 9 removal sites = ~168** | **~63 (38%)** | **~89 (53%)** | **~12 (7%)** |

Fraction already structurally tied to the read that needs it: **~63 of ~159 attaching sites (~40%)**; if only the
R-channel is counted as tied, 31 of ~159 (~20%); with the 7 recomputation-tied hooks and 18 derived calculus/sde sites,
~40%. The rest (~89) depend on a hand condition that is written separately from the rule or exponent it qualifies.

## 5. Observations

1. **Rulelang gives construction-tied premises, but only on the Python side.** `Under`/`OnTestedInput`/claim regimes log
   the premise in the same evaluation, gated by the verified-core `growing` predicate (Q claims/core.py:282). The same
   rule's Lean image drops the premise entirely (Q lean.py:141), so the Lean proof of a rule cannot see what it rests on;
   the certificate's rests-check relies on `Stated.consequence` lists maintained by hand.
2. **Hooks are an independent, hand-conditional second channel with no containment check.** 37 hook overrides + 22 class
   constants (23 modules) decide premises by branches on attrs/assumptions; `_premises_by_rule` merely places them
   (matching by *name* with what the rule logged) or broadcasts them to every row (`BROAD_PREMISE_EXPORT`), so
   over-statement is tolerated and under-statement (rule logs R-premise absent from hooks) is not flagged as a mismatch
   because R-premises reach `Derivation.regimes()` on their own (solve.py:1543, 7749). C that the two sets are never
   compared.
3. **The sde/calculus appends are the largest hand surface after hooks** (31 + 25 sites): the `Stated` is appended next to
   the claim it qualifies, but the `SDE_*`/descriptor claim read logs nothing. Moving these to claim-attached regimes
   (Claim.regime + `over`) is the same shape as channel R and would tie them without new machinery. C.

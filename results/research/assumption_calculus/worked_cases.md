# Worked cases: four premise mis-statements, their mechanism, and three candidate calculi

Read-only study (master c2b094b52a). Labels: QUOTED (commit or path:line, read in this session), PROVED (argued in the
text), CONJECTURE. Hashes are real commits. #670 is NOT on master: it lives on `origin/cl-p448-interval-upper`
(HANDOFF 2026-12-11 17:00 "ready at eda8279"); its fixes are cited by commit on that branch. Paths below are
`<hash>:<path>:<line>` in the named commit's tree.

Calculi under test (the lead's wording):
- (i) DYNAMIC LOG: stated = premises of every claim read in the derivation's dynamic extent (`claims_used`, `regimes_read`).
- (ii) DATA-FLOW PROVENANCE: each exponent value carries the premises of the claim instances it was computed from;
  stated(c) = annotation of c's final value.
- (iii) DUAL SUPPORT: stated(c) = premises of the LP rows in the support of c's exact dual plus attaining witnesses,
  premises read from Lean hypotheses.

Facts about the existing code that the verdicts lean on (QUOTED unless marked):
- F1. The Cert.lean checker already checks, for every REPLAYED row, that the premises its claims rest on (`Generated.rests`,
  per-op `restsAt`) are in the derivation-wide `c.stated`, and treats a premise decided by Python as not stated
  (`formal/TensorEngine/Core/Cert.lean:474-491`). So a certified coefficient cannot under-state a claim-resting premise.
  It does not see premises that no replayed claim rests on (onset recurrence, eps sizing, zero-set reads).
- F2. `restsAt` is per op (`<family> at <op output>`, Cert.lean:474-481); `stated` is per derivation (`c.stated`). Neither
  has per-input-lineage or per-coefficient granularity.
- F3. `solve._premises_by_rule` already is a dynamic-log scheme at row granularity: a premise sits on the rows whose rule
  logs it (`claims.core.regimes_read`), else on all its op's rows with `BROAD_PREMISE_EXPORT`
  (`0f9947053f:docs/todo.md`, O32 text, line ~332-344). Calculus (i) is therefore not hypothetical; its failure modes
  are visible in the (d) case.

---------------------------------------------------------------------------------------------------------------------

## Case (a) #670 (branch cl-p448-interval-upper): two separate premise defects

### (a1) `EPS_DAMPED_ONSET` missing

Before (master and 70e2c84e78^): `_state_eps_damped(d, names)` stated the premise only for the parameters `size_eps`
returned as damped. QUOTED `70e2c84e78` solve.py diff: `-def _state_eps_damped(d, names)` / `-    for name in names:`.
Its premise text read "damps no step; stated where it may still damp one: a reading is refused, not settled or exactly
zero, a falling step ...".

Failure (QUOTED docs/findings_log.md on the branch, 2026-12-10 entry): x -> readout -> scalar gate -> MSE at target 0,
Adam, beta1 = 0, 64 seeds, widths 64..8192: alpha's first update/lr slope -0.404 (band 0.070) against derived 0. The
seed f_0 = n^-1/2 xi makes alpha's gradient n^-1 while eps is sized at its reading n^-1/2. "Master stated neither
`UNIT_LOSS_GRADIENT` nor `EPS_DAMPED_ONSET`; #670's B2 states the first ... but 'damps no step' stood."

Fix chain (each a fresh under- or over-statement, found by a referee, not a test):
1. 70e2c84e78 (B2), `tensor_engine/solve.py:3867` `_state_eps_damped(d, damped, sized)`: also state it for `sized` names in
   `weak = unattained_gradients(d.graph, init, {n for n,p in params if p.zero_init})[0]`. Trigger = "init gradient is only
   an upper bound by structure".
2. ef866f6cdb: the zero set fed to `unattained_gradients` was `{p.zero_init}`, not the derivation's own
   (`provenance.zero_params(graph, zero_set(d))`). Before/after (QUOTED diff):
   `-weak = unattained_gradients(d.graph, init, {n for n, p in d.graph.params.items() if p.zero_init})[0]`
   `+weak = unattained_gradients(d.graph, init, set(zero_params(d.graph, zero_set(d))))[0]`.
   Also adds `objectives.seed_attained(graph, t)` (`graph.objectives[t].law in ("cross_entropy","value")`) so UNIT_LOSS_GRADIENT's
   trigger is a named predicate, not `getattr(..., "law", None) not in (...)`.
3. cbc031c786 `solve.py:3923-3945`: the trigger becomes an allowlist `eps_exact(d, name, weak)` =
   `name not in weak and name not in seed_read_params(d.graph)` (seed side added: Ex Z).
4. 0dcfbac786 `solve.py:3934-3960`: `unattained_readings(d, other)` = init-unattained, plus `e.unattained_grads[0]` for BOTH evaluated
   scales (`d` and `other`), plus `seed_read_params`; one-class cross-entropy's seed is zero (180d495eb7).
5. 0dcfbac786 also: `eps_sized_for` strips `EPS_DAMPED_ONSET` from `param_stated` and the `UNSIZED_FALLING_EPS` reason
   and re-derives (copy-then-restate).

Mechanism class: MISSING-ATTACH (the attach condition was a union of the structural cases someone had thought of: the
seed side and the second gradient scale were absent), with ORDERING/SCOPE sub-defects (a pre-derivation zero set read
instead of the derivation's own; one scale read instead of both). Underneath: the premise is a hypothesis of the consumer
theorem "eps sized at the smallest reading damps no step" (P452 T5 Thm 1) that every reading is ATTAINED (a lower bound
too). The engine computes `mono_min(readings)` over readings that are upper bounds by construction, and the premise
is the obligation "each is attained". PROVED by reading the code: there is no value in the engine that says
"this reading is an upper bound only" except the side sets `unattained_gradients` / `Derivation.unattained_grads`,
which `_state_eps_damped` had to be taught one by one.

Judgement:
- (i) DYNAMIC LOG: NO. The missing item is not a claim read. The gradient readings are logged, but the omission is that a
  reading's KIND (upper bound only) was not tracked into the sizing consumer. The seed is `objectives.seed`, a structural
  function of the loss law, not a `Claim`; its read logs nothing. A log records "which claims were read"; the premise
  needed here is "a read value was only an upper bound". CONJECTURE that no log of claim reads can express it; PROVED
  for this case only in the sense that `objectives.seed` is not a `Claim.exponent` call (checked: `objectives.py` has
  `seed`/`seed_attained`, plain functions).
- (ii) PROVENANCE: PARTLY. If every exponent carries a bound kind in {exact, upper-only, lower-only} (as `Orders.upper`
  already does inside onset) and `min` over readings used as a SIZE requires exact kind, then the obligation arises
  from the consumer's requirement: stated(eps-sized step) contains EPS_DAMPED_ONSET exactly when some reading in the min
  has kind upper-only. That is typed provenance, not set provenance: a premise set alone cannot say "this value is
  untrustworthy as a size". Both missing triggers (seed side, second scale) become automatic because seed and each
  scale's gradient are values that enter the min. The zero-set mismatch (ef866f6cdb) disappears if the kind comes from
  the same value the derivation computes rather than a second recomputation (`unattained_gradients`).
- (iii) DUAL SUPPORT: NO today, PARTLY if eps sizing moves into the certified core. eps sizing (`size_eps`, `eps_exact`)
  is Python, outside the LP; Cert.lean has per-call `attained` bits (`attainedAt`, Cert.lean ~455-458) for replayed rows,
  but the min over readings and the damping decision are not rows (CONJECTURE that they could be: the eps-vs-gradient
  comparison is a single inequality row per step).

Tests (QUOTED, branch tip):
- `tests/test_zero_limit_loss.py::test_the_first_update_is_damped_only_where_the_seed_vanishes` (executed width slope with
  control: this one validates the THEORY (miss at -0.404) and survives any bookkeeping calculus).
- `tests/test_zero_limit_loss.py::test_the_zero_limit_gate_states_its_damped_onset`,
  `tests/test_interval_upper.py::test_eps_states_its_onset_where_the_init_gradient_is_only_an_upper_bound`,
  `::test_eps_readings_not_refined_for_attainment_are_not_certified`,
  `::test_eps_states_its_onset_where_the_gradient_is_an_upper_bound_by_order_alone`,
  `::test_a_regressions_seed_is_stated_where_its_derivative_may_vanish`, and the plant `tests/plants/objectives.py`
  (eps_exact planted faults: Ex Z gate, two-entry LayerNorm).
  Redundant under a typed calculus: the four statement-trigger tests and the planted faults (trigger = type rule), NOT the
  executed slope test.

### (a2) `NORMALISER_ATTAINED` through dropped boxes: three distinct defects

Premise (QUOTED `assumptions.py:915` on the branch): NORMALISER_ATTAINED = a rule falls in an input training has changed
that nothing bounds below (exactly zero at init, a block's earliest-layer own tensor, or a box through which a stream's
fixed point diverges): read at its upper order, "an upper bound on the result only if the change is attained at that order".

Defect alpha, global fallback (BREADTH). aab5cc2889^:`tensor_engine/onset.py:1153` `out = _recurrence(..., interval=False)`
inside `except (InvalidState, NoLimit, ScaleTooComplex)`; `onset.py:1207` `_falls_read(x0, change, interval)` returned
`NORMALISER_ATTAINED` for EVERY falling input in the fallback. Any refusal anywhere dropped the interval read for all inputs and
stated the premise for all. Fix aab5cc2889 `onset.py:1325-1328`: `except BoxDiverges as error: for t in error.tensors:
low.pop(t); dropped[t] = NORMALISER_ATTAINED.refused_by(error)` plus `_falls_reads` choosing per tensor
(`found = [dropped.get(t, NORMALISER_ATTAINED)] if False in boxed else []`, cbd44d929d:onset.py:1294).
Over-statement; also swallowed unrelated refusals (`InvalidState` of any cause).

Defect beta, one of two state calls attached premises (MISSING-ATTACH + ORDERING). dde288a156 introduced `boxed_state` so the
step's CHANGE state retried under the same box drops as its gradient state (V4.1 change solve was refused), mutating the shared
`low` dict. The premise-attach loop `for t, boxed in fell.items(): rests = _falls_reads(...)` sat after the GRADIENT call only
(QUOTED dde288a156 diff: loop remains after `_, tensor_grad, grads, layers = boxed_state(...)`; the change call is
`change = boxed_state(...)[0]` with no attach). So a box dropped (and its falls recorded) in the change state was not stated at that
step; its falls surfaced at the next iteration, read against the next step's `out.delta[-1]`. Fix cbd44d929d
`onset.py:1269-1285` (QUOTED): the loop moves inside `boxed_state` after the retry loop, "Falls and drops of every state call
(the change state's too) become premises".

Defect gamma, stale shared `fell` (STALE-PROPAGATION). `fell` is one dict mutated by every state call and every retried
attempt. 8ceafe4ae7 `onset.py:1336` adds `fell.clear()  # this state's falls only, read against its own step's change` at the top of each
attempt. Before it, falls of a discarded attempt and of an earlier call were read against a later call's change scale (the
premise choice N1/N2/N3 depends on that pair).

Judgement (all three):
- (i) DYNAMIC LOG: PARTLY. beta by construction: a log frame spanning the whole `_recurrence` extent sees every state call;
  there is no per-call attach site to forget. gamma only with a discipline the calculus does not itself provide (a failed
  attempt's frame must be discarded, except its drop effects; a stale-log bug is the same bug moved). alpha NO: the log
  records the drops that happened; over-statement from a global fallback happens in the control flow that triggers the drops,
  and a log would faithfully record "all inputs dropped". The premise choice N1 vs N2 vs N3 depends on a comparison
  (`change.strictly_below(x0)`, `rows`) that a log of claim reads does not capture.
- (ii) PROVENANCE: YES for beta, gamma, and alpha's over-statement; with one caveat. The upper-order read values of a tensor carry
  NORMALISER_ATTAINED (or the N1/N2 row premises) in their annotation; a value computed by a path not touching a dropped box
  does not; no `fell` accumulator exists, the annotation returns with the value from whichever state call produced it. The
  caveat is implicit flow: choosing N1 over N3 reads a comparison of two exponents (`strictly_below`, `forward == attained_forward`),
  so the branch's annotation must include the provenance of both compared values (a program-counter taint). Dropping a box on a
  refusal is a control decision whose annotation must be the refusal's premises. CONJECTURE that this is implementable;
  the engine has no tainted comparison today.
- (iii) DUAL SUPPORT: NO. The interval recurrence (onset) is not an LP row set. Its premises would never appear in an exact
  dual's support. (F1: Cert.lean only checks rows it replays.)

Tests: found by native Opus reviews of #670 (HANDOFF 2026-12-10 16:05 "#670 REQ-CHANGES -> 31ec5169") and referees (P452 T5,
onset referee B), not by a test. Tests added or reshaped in the fixing commits (QUOTED diffs):
`tests/test_interval_upper.py::test_a_box_a_stream_diverges_through_is_dropped_alone_and_states_why`,
`::test_a_refusal_drops_boxes_only_where_every_issue_rests_on_them` (renamed from
`test_a_failed_stream_solve_names_its_own_boxes_then_those_off_every_stream`), `::test_a_refusal_that_is_no_box_divergence_refuses`,
`::test_no_premise_where_no_rule_falls_in_a_changed_input`,
`::test_a_blocks_own_norm_input_at_its_earliest_layer_is_read_at_its_upper_order_and_states_it`. The part of cbd44d929d's
test diff I read adds no test for the change-state attach (beta) or the per-state clear (gamma, 8ceafe4ae7 changed 41 lines of the same file
which I did not read in full). Redundant under (ii): the drop/stated-where tests (the premise is the value's annotation);
not redundant: tests that the drops are SOUND readings (Model B/C executed bounds).

---------------------------------------------------------------------------------------------------------------------

## Case (b) #704: ACT_ZEROS_IN_RANGE text understated "decay toward 0"

Before (`dcb0205c7f:tensor_engine/assumptions.py` ~2056, QUOTED): "A zero beyond 8 (in the activation's input units) would
add the input law's mass near it to the small-ball probability; that mass is assumed negligible, unchecked."
After (`5269b0fd98:tensor_engine/assumptions.py:2088`): "A zero or a decay toward 0 beyond 8 (in the activation's input
units; sigmoid, exp and softplus below -8) would add the input law's mass there to the small-ball probability".
Also `5269b0fd98:primitives/act.py:261-272` docstring and `5cd373e9b4`/`4075080af0` the formalization_map disposition
(`tools/formalization_map.py:531`), which now says "a zero or a decay toward 0 beyond 8 is not checked".

Mechanism: TEXT, rooted in a hypothesis/need gap. The Lean theorems are domain-restricted in their CONCLUSIONS:
`vanish_none`: `∃ c > 0, ∀ z ∈ Icc (-8) 8, c ≤ |denote p k _ z|`; `vanish_simple`: `... c * |z| ≤ |denote ..|`
(`formal/TensorEngine/Proofs/Core/Vanish.lean:178-205`, QUOTED). They have NO hypothesis about the input law or the region
beyond 8. The consumer (a small-ball order, "infinite" / "the input's order") needs the bound on the law's whole support, so
the real premise is the negation of the domain restriction: "the input law's mass where |g| is below c outside [-8, 8]
is negligible". The first text named one failure mode of that (a zero); sigmoid at -infinity has no zero and still violates
`|g| >= c`. The text described the failure by example instead of stating the domain gap.

Judgement:
- (i) DYNAMIC LOG: NO for the bug (wording). The premise is attached by hand: `act.py:270` `if ACT_ZEROS_IN_RANGE not in orders.stated:
  orders.stated.append(ACT_ZEROS_IN_RANGE)`. A log would record that the verdict was read, with the same hand-written
  text. The log helps only the attach site (it was right already).
- (ii) PROVENANCE: PARTLY. If the verdict value is typed "certified on domain D = [-8, 8]" and the small-ball consumer demands the law's
  support, the obligation "law mass outside D negligible" is generated from D alone, and both the zero and the decay modes
  are covered because the text is a function of D, not of the failure examples. CONJECTURE (this is domain-annotated
  provenance, an interval annotation per value). It removes this wording class only for premises whose text is generated;
  it does not police hand-written Stated texts at all.
- (iii) DUAL SUPPORT with premises extracted from Lean hypotheses: NO, and adversarially WORSE than the status quo. The theorem
  has no hypothesis, so extraction yields the EMPTY premise set for these rows: the calculus would delete the premise. Premises of
  this kind are not hypotheses of any theorem; they are the gap between a theorem's conclusion domain and its consumer's need.
  PROVED by reading the two theorem statements above. A fix would restate the consumer theorem with the hypothesis
  "mass(|g|<c outside [-8,8]) <= delta", at which point extraction works, but that is a new theorem, not a calculus choice.

Tests: none for the wording. `tests/test_vanish.py` (line ~79 "stating `ACT_ZEROS_IN_RANGE`"), `tests/test_tp_norm_tail.py:140-143`
and `tests/test_tp_clamped_norm.py:101` check that the premise is attached (names, presence), never its text. A review caught the text
(commits are titled "Review:"). `tests/test_formalization_map` failed (5) in 4075080af0 when the disposition was missing:
that test enforces coverage of dispositions, not truth of them. Redundant under any calculus: the "is attached" tests
(not the wording). Nothing here makes a text test redundant, because no test existed.

---------------------------------------------------------------------------------------------------------------------

## Case (c) #696: the shared-mean Gram assumption stated too broadly

Chain (QUOTED commits):
- v1 3ae0b5c915 (#696, E3): an undecided position mean over averaged terms is recorded coherent (`provenance.py:~1083`
  `record("reads its averaged terms ... as uncorrelated across positions at init, but ...")`). Result: the moment pass
  refused attend on values of ids (two certificate-test reds).
- v2 1de6136435: `torch_model.py:284` `_dependent`: `... or (c.across or c.mean) and dependence.across_moment` excuses the mean record for
  EVERY input encoding.
- v2b 025ce36eb9 `provenance.py:1095`: `gram += [op.output.name] * dependence.across_moment`: GRAM_ACROSS_POSITIONS stated for every
  across_moment op with a mean record.
- v3 025ce36eb9 `torch_model.py` (`carried = dependence.across_moment and all(t.encoding in ENCODINGS and derived_rho ...)`), then
  ea70480f64 (final): `provenance.py:1093-1098`
  `fed = graph_inputs(means); carried = dependence.across_moment and bool(fed) and all(t.encoding in LAW_RHO for t in fed);
  record(..., law_mean=carried); gram += [op.output.name] * carried`, `torch_model.py:284-291` excuses `c.law_mean` only,
  `graph.py:370` `LAW_RHO = frozenset({ONE_HOT, POSITION_INDEX})`.

Why it was wrong (QUOTED findings_log 2026-12-11 on master): ids' rho is their law (1/vocab, measured 0.257 +- 0.019 against 0.25
at vocab 4); "A dense input's rho is assumed 0: a fixed map's mean is dropped (attn predicted 0.64 against 0.86 measured), so it
stays refused." So the excuse and the stated clause, `E|o|^2 = |v|^2((1-rho)E sum p^2 + rho E M^2)`, hold only where rho is
derived from the input's law; for a dense input the same sentence is false.

Mechanism: SCOPE (premise and excuse stated per op, `dependence.across_moment`, where the discriminator is per INPUT LINEAGE:
which graph inputs feed the averaged terms, and whether their encoding gives rho). Second ingredient: DUPLICATED DECISION. Between v3 and the
final fix two predicates decided the same fact, `provenance`'s `gram += across_moment` and `torch_model`'s `carried` (they disagreed for
dense); ea70480f64's title: "One source for a carried position mean". Third: the premise lives on the PREDICTION, not the
derivation: the moment pass (`torch_model.GraphModel.predicted_rms`) reads the record, and `derive_for(...).stated` is computed earlier.

Judgement:
- (i) DYNAMIC LOG: NO as defined (extent = the derivation). The read that matters happens in `GraphModel._dependent`
  / `predicted_rms`, outside `derive`'s extent; the log of the derivation would state the clause at `across_moment` op granularity (v2b)
  or not at all. If the extent is widened to include the moment pass, the log gives single-source stating (the duplication
  disappears: stated iff the moment rule read it), but the granularity is still the op, and the discriminator (rho law versus
  assumed) is data lineage. PROVED (granularity): `Claim.exponent` logs (claim, regime) reads with no input-lineage key.
- (ii) PROVENANCE: PARTLY. The rho value of an averaged term carries its source: law-derived (ids, position indices) or assumed (dense).
  The moment value is annotated accordingly and the clause is stated exactly for law-derived rho: this reproduces the final behaviour
  automatically, and the dense case would carry the premise "dense rho = 0" as stated. But the engine REFUSES the dense case
  because a derived fact (the mean exists, `position_mean`) contradicts the assumption (rho = 0). A contradiction between
  an assumption in an annotation and a derived fact is a check, not a by-construction property of provenance. Provenance
  would state the (false) assumption instead of refusing. CONJECTURE that premise sets should carry assumption TYPES and refusal rules
  between them; without that, (ii) states a wrong premise rather than a too-broad one.
- (iii) DUAL SUPPORT: NO. Per-op `restsAt` (F2) is the granularity that was too coarse; the init moment is not an LP row of the
  coefficient (the moment calculus is out of scope; consumer only), and the premise set is `c.stated`, derivation-wide.
  Derived-from-hypotheses would not help: the discriminating fact is the input's encoding, outside any theorem hypothesis.

Tests: found by two red certificate tests after #696 (QUOTED 1de6136435 message "fixes #696's two certificate-test reds",
`tests/test_coefficient_certificates.py`) and then by measurement (attn 0.64 vs 0.86 measured, findings_log). Regression tests:
`tests/test_coefficient_certificates.py::test_a_shared_position_mean_is_predicted_only_through_an_input_law_rho` (asserts
`carried(graph) == ([True], True)` for ids and `([False], False)` for a dense fixed map, plus a 30-seed rho measurement within 4 SE),
`tests/test_attention_block_grid.py::test_the_shared_input_meeting_is_detected_and_stated` (33994a6f43).
Redundant under (ii)+refusal rules: the two `carried(...)` asserts. Not redundant: the 30-seed rho measurement (validates the theory).

---------------------------------------------------------------------------------------------------------------------

## Case (d) #602 premise-export reds (#694, #712 follow-ups; O32)

Background (QUOTED): #602 exports each op's `measurable.stated` premises onto the parameters whose rows read them
(`solve._export_premises` -> `_premises_by_rule`, line ~2706 in 0f9947053f's parent). Premises no rule logs go on all the op's
rows with `BROAD_PREMISE_EXPORT`. Four mis-statements were found by red tests after #602 landed.

### (d1) REPEATED_SELECTION on its scatter row (SCOPE)
Before (QUOTED 76d1cf64a6^:`tensor_engine/primitives/reshape.py:320`): `def own_stated(self, op, assumptions=None): return
super().own_stated(...) + ((REPEATED_SELECTION,) if repeats_positions(op) else ())`: a premise attached to the op, exported to
all the op's rows. After (76d1cf64a6:`claims/positivity.py:691,716,1468`): `SCATTER_KEY = ('reshape','backward','reshape_backward_scatter',0,'in0: g')`,
`STRUCTURAL[SCATTER_KEY] = {"repeated positions": _repeated_positions}`, `READINGS[SCATTER_KEY] = REPEATED_SELECTION`: the premise
is a reading of the scatter's backward entry, charged only where the table repeats a position, so it reaches only the
input's gradient row. Class: SCOPE (op where row-claim needed); sound over-statement.
- (i) YES, conditionally. The premise exists in the log only through a claim read. The op-level `own_stated` hook is not
  representable (nothing to log); with the hook deleted and READINGS the only attach, the exact row placement follows from
  the `regimes_read` of `reshape_backward_scatter`. Condition: every premise-bearing op moves behind a claim; `own_stated` and
  `Primitive.stated()` hooks are exactly the hand-attach sites. CONJECTURE that none other remains (grep of `own_stated` overrides
  not done).
- (ii) YES. The scatter's gradient value carries the premise; only coefficients computed from it carry it.
- (iii) YES. The scatter row is an LP row with claim `reshape_backward_scatter`; the premise comes from `rests`; only a support
  containing that row states it. Needs the LP row to exist for the input's gradient coefficient: true where the coefficient is certified.
- Test: `tests/test_op_order.py` (expectations by exact readers, 76d1cf64a6), `tests/test_lookup_growth.py` (W_in carries
  REPEATED_SELECTION). Redundant under all three calculi: the expectations that spell out the carrier set.

### (d2) eps sized after export; `_decide_product_scales` reads `d.stated` mid-derivation (ORDERING)
Before (0f9947053f^:`solve.py:4763`): `_size_all_eps(d, optimizer)` ran BEFORE `_export_premises`; after (0f9947053f:`solve.py:4769`) it runs
after, "as `eps_sized_for` sizes a derivation made without it", so both construction orders give the same `Rule.assumes` order. The
review's second round: `_decide_product_scales` keeps a FAILED product-scale outcome "only where its regime is stated"
(`stated = {s.name for s in d.stated}`, 0f9947053f:`solve.py:4181`); a failure whose regime eps sizing states must be decided after eps
sizing, and `eps_sized_for` adds "the failures of the regimes it newly states" (`added`). An ordering that evaluates this filter
before eps sizing silently drops failures (under-statement of a failed decision), an ordering after exports duplicates.
- (i) PARTLY. A log makes stated a monotone final set; the filter `failed only where regime stated` is a read of a partial log mid-run.
  By construction only if the log is sealed (a read before finalise raises). The calculus supplies the sealing only if made part of it.
- (ii) YES. FAILED is a value annotated with its regime; `failed only under regime R` becomes the conditional outcome; no global read
  of the stated set exists, and `Rule.assumes` order is canonical (a set).
- (iii) NO. `backward_scale.decided` is Python-decided (Cert.lean:482-491: a premise decided by Python is not credited).
- Test: `tests/test_op_order.py` `rules(graph, ADAM, texts=False)` comparisons; `tests/test_executor.py` (second-lookup rules).
  Redundant under (ii): the order-equality asserts.

### (d3) #694: a decided premise re-stated by the export (STALE-PROPAGATION)
Before (fbc80f7c2f): `_concat_consumers` decided INPUT_PROPORTIONAL_UPDATE and dropped it from `d.stated` only; `derive` re-added it from
`d.param_stated` (exported earlier by `_export_premises`). Fix 1: also drop from `param_stated`
(`d.param_stated = {name: tuple(s for s in stated if s is not INPUT_PROPORTIONAL_UPDATE) ...}`). Fix 2 (44cca30c5f:`solve.py:4032`,
`:2731`, `:4366`): `decided = _concat_consumers(...)` runs BEFORE `_export_premises(d, d.gradient_sized, decided)`, and `_premises_by_rule` skips
`(id(op), premise) in decided`, so neither the parameter premises nor `BROAD_PREMISE_EXPORT` carry it. Still open (QUOTED
`ee74a1c97b` todo): "`solve.forward_premises` still states the concat premises the derivation decided (#694's `decided`)":
the same premise has two attach sites, `_premises_by_rule` and `forward_premises` (both on `_row_premises`), and only one received `decided`.
Class: STALE-PROPAGATION (a premise copied to several containers, then discharged in one) + ORDERING (discharge before vs after copy).
- (i) PARTLY. One final `stated = log - decided` removes the copies if every container (derivation, params, broad marker, forward
  premises) is computed from it. A log is a flat set per extent: the per-parameter containers need per-parameter sub-logs; if they are
  derived from the one log by the row-reach rule, the discharge applies once. The open `forward_premises` hole is exactly the bug a single computed
  stated set prevents and a hand-copied set preserves: PROVED in the weak sense that the hole exists today (todo line) in a code
  base with two readers and one `decided` parameter.
- (ii) YES if the discharge is a value replacement: `_concat_built` computes the slice as the readers build it, a value; the
  concat's backward reading (carrying the premise) is superseded by it. Provenance of the final coefficient then excludes
  the premise automatically, and there is no container to forget. Precondition: the engine currently models the decision as a side
  deletion (`decided` set), not as a replaced value; the replacement is a refactor of `_concat_consumers`.
- (iii) PARTLY. Cert.lean:482-491 refuses to credit any premise decided by Python (the premise stays stated, `unstated` reports "decided by the
  engine"), so no stale-discharge over-statement can be CERTIFIED away, and under-statement is impossible: this is the conservative direction. The over-statement the
  bug produced would remain (INPUT_PROPORTIONAL_UPDATE stated though decided) until the decision becomes a core fact.
- Test: `tests/test_rule_findings.py` (7 failures bisected to 13fdf4f; fixed test
  `test_concat_training_backward_states_the_input_proportional_update_only_where_undecided`, which checks `d.stated`, `param_stated`
  carriers `{"W_h","W_c","W_out"}` and the broad marker). Redundant under (ii).

### (d4) Exact carriers and broad over-carries (BREADTH; O32)
0f9947053f second commit: batch statistics' exact carriers are the gains and the parameters upstream; downstream readers are
"a recorded broad over-carry"; the position table's `W_h` forward premises reach the embedding ("broad export"); a relu's pairing
is asserted on the parameters its gradient passes, "the rest: eps edge". The ledger is `tests/test_primitives.py` `OVER_CARRIES`
(added keys: `("batch statistics","batch_norm_1d")`, `("position table","embed")`, `("carried relu","u"/"w")`), which "fails when one goes".
`docs/todo.md` O32 lists the known over-carries: eps edge, change-row crossing, routed closure, broad export. Sound, imprecise.
Class: BREADTH (hypothesis carried that the coefficient does not need).
- (i) NO for exactness: this is calculus (i) at row granularity (F3) and it produces exactly these over-carries. The fallback
  `BROAD_PREMISE_EXPORT` appears where no rule logs a premise; change-row crossing appears because a row has one
  premise set for all its terms.
- (ii) PARTLY. Per-coefficient value dependence removes the closure-over-rows over-carries, and the eps edge if a step sized by eps alone is
  a value not depending on its gradient. But that over-carry is deliberate soundness: "a failure can only shrink the change"
  (todo O32): the change value is NOT a function of the gradient's value, only of a one-sided bound of it. A value-only
  provenance would UNDER-state here; it needs order-dependence (the lower side) tracked as a typed dependence. So (ii)
  gives exact carriers only with kinds.
- (iii) PARTLY. Support of an exact dual drops rows with zero weight (eps edge rows, if present, are not in the
  support), the correct minimal set per certificate. Row bundling inside a change row (V reads R's premise, "no per-term logs") persists.
  Non-uniqueness: an LP dual is not unique; two optimal duals have different supports, so stated(c) depends on which dual
  the solver returned unless a canonical choice (lexicographic, or union over all optimal duals, over-stating) is fixed.
  PROVED (standard LP degeneracy: any LP with a dual face of dimension > 0 has several supports).
- Tests: the OVER_CARRIES ledger plus exact-carrier asserts in `test_batch_norm_statistics.py`, `test_lookup_growth.py::sum_change_readings`,
  `test_executor.py`. Under (iii) the ledger becomes a computed output (support rows) rather than a hand list: redundant;
  the hand list of over-carries is exactly the calculus's job.

---------------------------------------------------------------------------------------------------------------------

## Summary table (YES = prevented by construction for the named defect; PARTLY = with a stated extra mechanism)

| Case / defect | Class | (i) log | (ii) provenance | (iii) dual support |
|---|---|---|---|---|
| a1 EPS_DAMPED_ONSET missing triggers (seed, second scale, zero set) | MISSING-ATTACH (+ORDERING/SCOPE) | NO | PARTLY (needs bound kinds) | NO today (eps sizing is Python) |
| a2 NORMALISER_ATTAINED: alpha global fallback | BREADTH | NO | YES | NO |
| a2 beta: change state not attached | MISSING-ATTACH/ORDERING | PARTLY (YES by one extent frame) | YES | NO |
| a2 gamma: shared `fell` | STALE-PROPAGATION | PARTLY (needs frame discipline) | YES | NO |
| b ACT_ZEROS_IN_RANGE wording | TEXT (domain gap) | NO | PARTLY (domain-annotated verdict) | NO, and it would delete the premise |
| c shared-mean Gram | SCOPE + duplicated decision | NO (extent and granularity) | PARTLY (needs refusal rule for contradictions) | NO |
| d1 REPEATED_SELECTION | SCOPE | YES (if hook removed) | YES | YES |
| d2 eps/export/decide order | ORDERING | PARTLY (sealed log) | YES | NO |
| d3 #694 decided concat premise | STALE-PROPAGATION | PARTLY | YES (if decision replaces value) | PARTLY (conservative) |
| d4 broad / exact carriers | BREADTH | NO (is the current scheme) | PARTLY (needs order-dependence) | PARTLY (support non-unique, bundled rows) |

## Cross-case observations

1. What is genuinely common (PROVED by the cases): each defect is a place where a premise was attached or removed by
   hand-written code reading an ad hoc condition: `own_stated` (d1), `_state_eps_damped`'s `weak` set (a1),
   `orders.stated.append` (b), `gram += across_moment` (c), `d.stated` filter (d3), the `_falls_reads` call sites (a2).
   The count of independent attach sites for a premise predicts its bug: #694 left `forward_premises` as a second site
   (open in the todo).
2. Four distinct things no premise-set calculus represents: (a) bound KIND of a value (a1, d4 eps edge), needing typed rather than
   plain provenance; (b) implicit flow through a comparison or an exception that selects the read (a2 N1/N2/N3, a2 alpha);
   (c) a domain-restriction gap with no theorem hypothesis (b); (d) contradiction between a stated assumption and a derived
   fact, which the engine answers by refusing (c).
3. Calculus (iii)'s extraction "from Lean hypotheses" is wrong for (b) and does not apply to (a1, a2, c), which live outside the LP rows.
   It is strongest on d1/d4 (row granularity) and weakest elsewhere; Cert.lean already checks the row-level half (F1).
4. Tests that a calculus makes redundant are the ones that enumerate carriers or trigger conditions by hand (a1 trigger tests and planted faults,
   a2 drop-where tests, c `carried` asserts, d1/d3/d4 expectations, `OVER_CARRIES`). The tests that stay are those that
   validate the theory against execution (a1 executed slope, c rho 30-seed measurement): they caught a hole in the
   derivation, not in the bookkeeping.
5. Which defects were found how (QUOTED from commit titles/HANDOFF): referees and reviews (a1, a2, b), red certificate tests plus
   measurement (c), red unit tests after #602 (d). None was found by a test that checked the premise's text or placement
   independently of an expectation someone wrote by hand.

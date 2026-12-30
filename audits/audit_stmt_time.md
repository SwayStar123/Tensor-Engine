# Statement audit: Time / InitMoment / Gauss / Scalar / Structure / Degree core

origin/master b7a039b1a9. Read-only: nothing built, run or checked out. Time* read by the auditor; Scalar* and
Gauss/InitMoment/Structure/Degree read by two Sonnet sub-auditors, whose headline claims were spot-checked against the
source (marked "spot-checked"). No `sorry`, `axiom`, `native_decide`, `implemented_by` or `unsafe` in the area
(`decreasing_by` in Proofs/Core/TimePoly.lean:41 and Core/SignLog.lean is ordinary termination). `Core/Spectral*` and
`Core/Degrees*` do not exist on master; `Core/Degree.lean` was audited in their place.

No wrong coefficient was found. Defects, most serious first.

## Soundness (a caller relies on more than is proved)

### S1. The final `safe` bit is not proved to mean "every divisor is nonzero", and `fold` drops it (spot-checked)
- `Proofs/Core/ScalarReply.lean:10-17` (`Guards`) is per node: `(transfer env st n).safe → …` for `n` the division
  itself. `Correct` (`:98-111`) has fields `allNodes, guards, output, placed, origins, signals`; none links
  `a.value.safe` (the last node's bit) to any earlier node's.
- `Core/ScalarTerm.lean:152`: `.fold => if i == j then { safe := x.safe } else x` returns arg i's fact and discards
  arg j's `safe`. The other transfers conjoin their operands' bits (`where`, `loop`, `divide`, `product`).
- Counterexample (shape-valid): `[const 1, const 0, co div [0,1], const 1, fold [3,2]]`: node 2 is unsafe, the root
  answers `safe`.
- A second path has no theorem: `analyze` (`Core/ScalarKeys.lean:416-424`) rebuilds `safe` for `ein [softmaxRow, data]`.
- Caller: `defn/scalar.py:368-374` (`_guard` returns `.safe`) → `Primitive.divisor_nonzero`
  (`primitives/base.py:1875`), read by every zero and change rule of a dividing op.
- Reach unverified: no shipped `term.Fold` stream was found that is not also read by the step.
- Fix: `fold` conjoins both bits; prove by induction over `facts` that a safe root implies every reachable `div` /
  `rsqrt` operand is nonzero / positive, and put that in `Correct`.

### S2. `windowGuard_sound` does not cover what `scalar.window` answers for
- `Proofs/Core/ScalarRows.lean:701-707` concludes only that each row has a maximum and a positive `exp` sum. Nothing
  about the data operand `d` or the program's own denominator; `windowSafe` (`Core/ScalarRows.lean:114`) checks
  `(atNode … data).safe` but the theorem discards it, and by S1 that bit carries no node-level meaning.
- Caller: `defn/scalar.py:370-372` returns `window == "1"` as the whole `divisor_nonzero` answer for a root-`sum`.
- Fix: conclude "every division in the program has a nonzero divisor", from `rowAt_sound` plus S1's lemma for `d`.

### S3. `dominated` is proved in the direction the caller does not use
- `Proofs/Core/ScalarSignals.lean:14-33, 167` (`signals_sound`, `Backed`): `dominated = true → ∃` a clamp / rsqrt seed.
- Caller reads `False` as the guarantee: `primitives/base.py:1882-1893` ("a zero input may leave an epsilon-set
  normaliser, unless the core proves none"), then `onset.py:284-292` and `claims/attainment.py:336-337`.
- `transfer` builds fresh facts without the bit for `where`, `patch`, `sel`, `partialSel`, `loop`
  (`Core/ScalarTerm.lean:120-156`), so `where(c, x*rsqrt(sum(x²)+eps), 0)` at `x = 0` answers `dominated = 0`.
- Reach unverified (plain norm definitions are detected).
- Fix: make `dominated` a may-bit propagated by every transfer and both shortcuts; prove
  `dominated = false → no divisor is set by its floor`.

### S4. `rms` has provenance only
- `Backed.rms` + `signals_sound`: a `.normalized` root implies some `mul raw × inverse` node exists; not that the
  output is `c·x/sqrt(m+eps)`, `c ≠ 0`.
- Caller: `renormalises_output` (`primitives/base.py:819-831`) states that formula; `claims/attainment.py:336`,
  `onset.py:1414`, `defn/queries.py:359`, `roles.py:732` rely on it. `docs/todo.md:120` lists the same weakness for
  `floor` only.
- No wrong propagation found by reading; a missing theorem. Fix: a value invariant on `Form` proved over `Executes`.

## Over-strong premise / over-refusal

### O1. Siblings of the known K ≥ 1 cone defect (same fix, not yet listed)
`Exp.le` is componentwise on independent nonnegative batch and tokens rays, which includes D < B; the schedule's
domain is K = D/B ≥ 1 (`AT_LEAST_ONE_STEP`). Besides `trained` / decay (known), the same comparison decides:
- `least` (`Core/TimeProgram.lean:304-307`) and its theorem `eps_least` / `LeastOnRays`
  (`Proofs/Core/TimeProgram.lean:76-101`, `∀ w, (∀ a, 0 ≤ w a)`): the "no damped scale is least" half is false on the
  cone. Example: scales `[batch^-1/2, tokens^-1/2]` refuse with `.damping`, yet `tokens^-1/2` is least for K ≥ 1.
- `clipBinds` (`:359-360`, `rms.le []`) and the `relative` refusal (`:373`, `delta.le []`): `batch·tokens^-1` (= 1/K)
  is ≤ 1 on the cone and fails the test.
All are refusals of valid cases, never a wrong coefficient. Fix with the decay fix: one cone order
(`q_tokens ≤ 0 ∧ q_batch + q_tokens ≤ 0` after exposure) used by all four, and `LeastOnRays` restated on the cone.

### O2. InitMoment levels speak of an abstract limiting real
- `Proofs/Core/InitMoment.lean:9-12`: `Holds .certain p := 1 ≤ p`, `.positive := 0 < p`, with `p` "the limiting
  probability". `projected_sound` (`:84-91`) takes `g → v = 0` (limiting relative variance zero on growing rows).
  Read as limits the algebra is right, but no statement ties `p`, `q`, `v` to a sequence: the limit passage
  (`v_n → 0 ⇒ q_n → 1`; `liminf p_n > 0`) is outside every theorem, and at any finite size the premises are false
  (an m-row Gaussian projection has relative variance ≈ 2/m).
- Callers: `defn/init.py:261-264` (`grows`), `measurable.py:454-476` (`EVERY` = "probability → 1 as it grows",
  `SOME` = bounded below).
- Fix: `Holds` on `p : ℕ → ℝ` (`certain` = `Tendsto p atTop (𝓝 1)`, `positive` = `∃ c > 0, ∀ᶠ n, c ≤ p n`), with
  `projected_sound` taking `v n → 0`.

## Wording

- **W1.** `budget_sound` (`Proofs/Core/InitMoment.lean:329-338`): docstring says the invariant holds "at every step,
  even in a prefix"; the conclusion is the end state after `blocks` full blocks only. `defn/retention.py:145-152`
  uses the prefix form. True (rates in [0,1]) but unproved. Fix: conclude it for every prefix.
- **W2.** `spread_sound`'s `copies` branch assumes its conclusion (`base : copies → P steps.length`); Python always
  sends `copies = 0` (`defn/retention.py:54`). Fix: drop the argument.
- **W3.** `TimeProgramApi.input` / `answer` (`Core/TimeProgramApi.lean:47-111`) has no parse or print theorem; the
  ~45 positional fields were compared by hand against `core.schedule` (`core.py:756-797`) and match. Any reorder on
  either side is invisible to the proofs; the differential tests are its only guard.

## Checked, no defect found

- **TimeProgram:** `rows_iff` / `Meets` (lr is the unique solution of both matching rows at every N > 0, signed rays),
  `applies`, `class_is_pattern`, `schedule_trace`, `schedule_certified`, `schedule_lr`, `schedule_unasserted`,
  `schedule_rows`, `schedule_decay`, `schedule_per_step`, `schedule_coupled`, `schedule_gain`, `schedule_update`,
  `schedule_diffusion`, `schedule_eps`, `schedule_damping`, `schedule_size`, `schedule_readout`, `schedule_regime`,
  `schedule_premises`, `schedule_class`, `schedule_guards`, `schedule_follows`, `schedule_units`, `schedule_weights`,
  `prepare_spec`, `prepare_error`, `dominant_sound` (strict on the whole box; exposure constant known), `offset_pass`
  / `offset_sound` (matches `_offset_text`'s claim; negative or zero eps never passes), `susceptible_sound`,
  `fixed_match`, `fixed_rows`, `schedule_mean_state`, `schedule_bounded`, `certified_clock_bound` (hypotheses are
  `clockBound`'s tests; `adamDirS` identification is todo:1965), `varies_depends`, `follows_live`.
- **TimeFilter / TimeOrder:** `report_total`, `report_ratio`, `report_defined`, `report_nonneg`, `report_negative`,
  `report_moves`, `report_carried`, `ema_ratio`; `Reads` / `Late` are nondegenerate (two-sided for strict signs,
  uniform in B ≥ 1, own-batch domain stated as `OWN_BATCH`); `Clocks.Base` matches `report`'s open-box / base retry.
- **TimeUnits / TimeForms:** `sval_unitShift`, `unitShift_ops`, `unitShift_fixed`, `unitShift_horizon`,
  `unitShift_mono`; clock ↔ `Order` ↔ `ofOrder` conversions agree; monomials are canonical at the parser.
- **Gauss / HermiteGauss:** `expectMany_sound`, `expectRat_sound`, `hermite_orthogonal`, `ou_diag`.
- **InitMoment:** `combine_sound`, `events_sound`, `fresh_sound`, `shift_sound`, `opposite_sound`,
  `uncorrelated_sound`, `apart_sound`, `normRead_sound`, `projection_sound`, `coupling_sound`, `transfer_sound`,
  `leaf_sound`, `conditioned_sound`, `addWrite_sound`, `pass_sound`, `retain_sound`.
- **Degree:** `exact_sound`, `floor_sound`, `ray_sound`, `eval_agrees` (`ray_sound`'s `fixed` hypothesis on real
  broadcasts not verified).
- **Structure:** nothing beyond the known descriptor → kind limit.
- **Scalar:** `facts_sound`, `transfer_sound`, `keeps_sound`, `row_execution_sound`, `softmax_safe`, `rowReply_sound`,
  `direction_sound`, `multiplicities_sound`, `uniform_sound`, `Sample.jet_sound`, `Sample.still_sound`,
  `atInit_passes`, `liveSlots_dead`, `affinity_sound`, `plain_sound`, `keyReply_sound`, `resolve_sound`,
  `unionEmpty_sound`, `known_sound`, `carriesStrict_sound`, `scaled_sound`, `hazards_sound`,
  `ScalarMap.degree_sound`, `scalar_sound`, `multiple_sound`, `Series.compute_sound`.

Skipped as already open in `docs/todo.md` / HANDOFF: decay on the cone, `dominant` without the exposure constant,
`Structure.decide_sound`, key-restriction action bits and `Hidden`, `addition_sound` at n parts, `floor` provenance,
`Hazard.dead .clamp`, the trivial `strict` / `mean` / `shift` queries, parity / `sums` / `carry`, the `adamDirS`
mirror. Not audited: `Core/Rank.lean`, `Core/Time.lean` (`time.round`, `time.class`), `Core/StepBound.lean`.

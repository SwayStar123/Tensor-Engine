# Statement audit: time / schedule trace family (full proofs)

origin/master bbf02df8f5 and origin/cl-sde-fixes 6a614bf. Read-only: nothing built, run or checked out (so the
branch's proofs are read, not compiled, by me). Read in full: `Core/TimeProgram.lean`, `TimeProgramApi`, `TimeUnits`,
`TimeForms`, `TimeOrder`, `TimeFilter`; `Proofs/Core/TimeProgram{,Trace,Read,Premises,Evidence}.lean`, `TimeUnits`,
the statements and key proofs of `TimeProgram{Box,Output}`, `TimeFilter`, `TimeOrder`, `TimePoly`, `TimeGeometric`,
`TimeTails`; the branch diff of all of them; callers `sde.schedule`, `core.schedule`, `torch_bridge.param_groups`.
`TimeStep` / `TimeRound` / `TimeApi` (`time.round`, `time.class`) were read by a Sonnet sub-auditor; items 2, 5, 6 are
its, item 2 re-checked by me against the source. Not re-read line by line: `TimeProgramDepend`, `TimeProgramMean`,
`TimeCodec`, `TimeBernstein` proofs.

No `sorry`, `axiom`, `native_decide`, `implemented_by`, `unsafe` or `partial` on the path (`decide +kernel` in
`ema_ratio` and `Memory.mul` is kernel evaluation; one `@[csimp]` `choose_eq_binom`, proved).

**No wrong coefficient and no false theorem found, on master or on the branch.** Six defects, none hard-soundness;
prior findings (audit_stmt_time S/O/W, audit_sde F1-F3, HANDOFF 2315) are not repeated.

## Defects

### 1. The clock-bound decision is rendered outside its theorem's domain (over-claimed credit)
- `Proofs/Core/TimeProgramEvidence.lean:72-76` `certified_clock_bound`: hypotheses `1 ≤ B`, `∀ n < t, 1 ≤ K n`, clock
  `≤ zero`, so every gap is `a · val ≤ a`, the base gap. It instantiates `abs_adamDirS_box_le`
  (`Proofs/UpdateActions/AdamClock.lean:487`), which needs `h i ≤ h0`.
- In Lean `(B, K)` are absolute; in Python the base betas belong to the base model and the clock is applied to
  **ratios** (`torch_bridge.py:147` `_Step(read("one_minus_beta…"), ratios, 1 - beta)`). So the theorem covers a
  render only where the clock's factor at the ratios is ≤ 1.
- Counterexample: slow Adam, clock `B/D`, base betas (0.9, 0.85) (passes `(1-a)² < 1-b`), deployed at 5× the batch
  and the same tokens: K ratio 1/5, gaps 0.5 and 0.75, i.e. h = 2 − κ, where `clockK` is infinite. Larger batch at
  fixed tokens is the ordinary transfer direction.
- What the caller does: `.clock` replaces the stated `.moving` premise by `Decided(MOVING_BETA_STEP_BOUND, DERIVED)`
  (`sde.py:721-727`). `param_groups` (`torch_bridge.py:136-143`) checks only that base betas and eps match the
  record; nothing checks rendered gap ≤ base gap. The record's prose carries the condition ("while the gaps stay at
  most the base's"), the code does not.
- Mitigation already there: `check_betas` (`calculus.py:3373`) refuses rendered betas the core proves unbounded, so
  each accepted render is still bounded, by a different constant than the cited `√clockK(b/a, a)`. What is lost is
  the uniform bound along the family, which is what "moving-beta step bound" claims.
- Fix: in `param_groups`, for a group carrying the clock record, decide `_Step.exceeds(1 - base beta)`; where it
  does, refuse or fall back to the stated `MOVING_BETA_STEP_BOUND`. Or restate the theorem on the box the render can
  reach.

### 2. H5 is said to be stated by the engine and is not (unstated premise)
- `Proofs/Core/TimeStep.lean:7-8`: "H5 (ε ≤ λ|W| for stepping parameters) … stay stated by the engine".
- `Core/TimeStep.lean:189` `stepKey` returns `⟨some mu, g, false, attained := true⟩` for a stepping parameter with
  no gradient and never reads `desc.eps`.
- The only related premise, `ZERO_PRODUCTS` (`assumptions.py:1318-1328`), says "a full step from step 1 … finite
  only while eps or (λW)² does not vanish in the state dtype": finiteness, not ε ≤ λ|W|.
  `steps_at_zero_gradient` (`calculus.py:193-198`) checks `decay > 0` and a non-linear step only.
- Counterexample: coupled L2 into Adam, ε ≫ λ|W|: the real step is lr·λ|W|/ε ≪ mu, yet the update is recorded as mu
  and attained from `moved = 1`. Caller: `onset.py:1481-1482, 1554`.
- Fix: a `Stated` on stepping parameters (ε ≤ λ|W| at init scale), or decide it from the eps reading, or correct
  the header.

### 3. `window = some true` is sent unchecked when betas are absent (unchecked hypothesis)
- `Law i` (`TimeProgramEvidence.lean:11-13`) includes `i.window = some true`; `SourceOK` gives it for source
  `derived`, and `.gaussian` is `Certified` by it.
- `sde.py:1020`: `window = None if scope is None else betas is None or scope.window_holds(betas)`: with no base
  betas the flag is `true`. The emitted text says "betas not given, so not checked", but `response_source` is still
  `"derived"` and no `BASE_RECORDS` entry binds the window to the betas `param_groups` later renders.
- Fix: send `_` when betas are absent (then `gaussian i` is false and the claims are reported unused), or add a
  base record like `filterBase` that `param_groups` re-checks with `window_holds(own_betas)`.

### 4. `time.clip` has no theorem and no `proved` entry (coverage); on the branch it silently reads K ≥ 1
- `Core/Queries.lean:158-174` lists theorems for `time.dominant`, `time.schedule`, `time.clock`, `time.filter`,
  `time.stepbound`; `time.clip` is dispatched (`:230`) with none. Caller: `calculus.clip_binds` → raises or keeps
  the uncapped rule (`calculus.py:3476-3483, 3632`).
- Master: `rms.le []`, whose meaning is `le_true_iff` + `val_mono` (true, just not stated for the op).
- Branch: `clipBinds []` uses `ownLe [] rms []`, which accepts `batch^1 tokens^-1` (≤ 1 only for K ≥ 1). The
  standalone caller is the static step with no K premise. Reach: only a graph with axes literally named `batch` /
  `tokens` in a static step RMS; unverified that one exists.
- Fix: keep `Exp.le` for standalone `time.clip` (pass no cone), and add a one-line theorem to the `proved` table.

### 5. The attained / upper / inflated marks have no soundness theorem (coverage; adjacent to todo:2070)
- `Core/TimeStep.lean:5-7` says "Soundness: `Proofs/Core/TimeStep.lean`", but `upperRead` (:168), `stepAttained`
  (:161) and `inflatedKeys` have no statement beyond agreeing with themselves inside the staircase class;
  `time.round`'s `proved` entry is compaction, merge, step value and codec.
- Caller: `onset.py:1610-1622` turns them into `Orders.upper`; `Orders.first` (:878-888) claims attainment from it.
- todo:2070 lists extending the *closure* conjunct to the marks, not their meaning. Fix: prove the mark semantics or
  narrow the header.

### 6. Unverified lead: `stepAttained` reads the joined history, not the current gradient
- `Core/TimeStep.lean:193-194` passes `join history g`. Degree −1, matched memory, history at ε's size, current g
  below it, β1 = 0 < β2: the statistic remembers the old gradient, the numerator does not, so the update is far below
  the cap but is marked attained. Only Shampoo `every == 1` has matched memory (`calculus.py:2778`); whether a real
  recurrence produces the falling gradient, and whether β1 = 0 is excluded there, was not confirmed.

## Wording

- **W1.** `schedule_trace` / `Emitted` / `Quoted` (`TimeProgramTrace.lean:47-72, 283-296`) restate `finish`'s
  expressions field by field (`lr`, `decay`, `coupled`, `update`, `diffusion` are the code's own terms; the proof is
  `rfl`). `schedule_coupled`, `schedule_update`, `schedule_diffusion`, `schedule_per_step` therefore certify routing,
  not a property. The semantic content of the family is exactly: `rows_iff` / `UniqueRows`, `eps_least`, `Trained`,
  `dominant_sound`, `offset_sound`, `certified_clock_bound`, `CheckedFilter.weights` (→ `report_total` /
  `report_ratio`), `schedule_certified`. Credit text should not count the others as proofs of the coefficient.
- **W2.** `certified_clock_bound` is what `clock_bound_record` rests on but is not in `time.schedule`'s `proved` list
  (`Queries.lean:159-164`); `rows_iff` and `eps_least` are reached only through `schedule_lr` / `schedule_eps`.
- **W3.** `Certified` is `True` for every premise except `.clock`, `.gaussian`, `.offset`, `.filterBase`, `.dominant`,
  `.hybrid`, `.covarianceBound`, `.noiseResponse` (`TimeProgramEvidence.lean:32-40`). Correct as designed (the rest
  are stated assumptions), but "schedule_certified" reads stronger than "five tags are tied to their tests".

## origin/cl-sde-fixes (6a614bf): no defect found

- `own` / `ownLe` (`Core/TimeUnits.lean`): the change of variables is an identity for any monomial under a free
  exposure, `x = (B·E)^u K^d ∏ o^(x_o − u·E_o)`, u = batch + tokens power; re-derived by hand, matches `val_own`.
  `ownLe` is equality-only when E moves batch or tokens, so it never orders there.
- `ownLe_val`: hypotheses are exactly `OnDomain` (other axes ≥ 1, own batch ≥ 1, K ≥ 1). The premises reach the user:
  K ≥ 1 is `AT_LEAST_ONE_STEP` on every answer, own batch ≥ 1 is `.ownBatch`, now emitted whenever
  `exposure ≠ []` (`clockPremises`, present on refusals too), and `OWN_BATCH`'s text names decay, eps, clip, relative.
- `ownLe_exact`: the three witness rays are in `OnDomain` (checked: for an exposure axis a, w_a = 1,
  w_batch = w_tokens = −E_a gives own batch power 0). Exactness is on `OnDomain`, which admits raw B < 1; the
  docstring says so.
- `eps_least`: success half holds for every E; the "no least scale" half is now only under `Free E` (weaker than
  master's, correctly: under a non-free exposure a refusal is conservative). `schedule_damping` carries the guard.
- `Trained`: now `val t = max 0 (val Δ)` on every domain ray, which is the statement the decay rule needs; it removes
  the over-refusal of audit_sde F1 / audit_stmt_time O1 for `trained`, `least`, `clipBinds`, `relative`.
- `dominant` / `Dominates`: the factor `c^dataPower(mean − n)` was re-derived for free and batch-moving exposures
  (`unitDegree(shifted) = u_raw · (1 + unitDegree E)`); the degenerate `1 + unitDegree E = 0` with c ≠ 1 is refused.
  `0 < d.constant` comes from `signLog_sound`. Not proved: that `dataPower` is the power of c at "own sizes c·B·E"
  (it is a definition; no theorem evaluates a raw monomial at scaled sizes). Low risk, one lemma would close it.
- Wire: `_demand(scale, exposure)` appends constant then exposure mono, matching `demand`'s parser; the exposure and
  constant fields were removed from the matching positions of `time.schedule` on both sides.
- Still open on the branch, known (HANDOFF 2315 F1): `relative` and `trained` compare the declared Δ, not the one an
  asserted γ_D moves.

## Checked, no defect found (master)

- `rows_iff` / `Meets` / `UniqueRows`: both rows at every N > 0 and signed ray; the emitted lr minus its duration
  shift is the unique solution (`schedule_lr`); a shift is nonzero only on the weak branch with an asserted duration,
  and then `.duration matched` is in the premises (`FieldPremises.duration`).
- `eps_least` / `LeastOnRays` (beyond O1), `class_is_pattern`, `applies`, `schedule_class` / `ByMemory`.
- `dominant_sound`: strict on the whole box, `0 < r`; an empty box is excluded by `TrainingScale.__post_init__`
  (`low > 0`, `high ≥ low`).
- `offset_pass` / `offset_sound`: guarded by `0 ≤ eps`; Python validates `eps_bias ≥ 0`, `rho3 ≥ 0`, so the
  `rho == 0` shortcut cannot report a pass against a negative eps.
- `prepare_spec`, `prepare_error`, `schedule_certified` (`.clock` ⇒ `Discharged`, `.offset` ⇒ the computed
  certificate), `schedule_guards`, `schedule_units`, `schedule_weights`, `schedule_follows`, `schedule_readout`,
  `schedule_size`, `schedule_regime`, `schedule_decay` (`l + w = H + Δ − t`).
- `report_total`, `report_ratio`, `report_defined`, `report_nonneg`, `report_negative`, `report_moves`,
  `report_carried`: `Filter.run` is the true weight sum over n lags at the run's constant gaps; `Reads` / `Late` are
  two-sided for strict signs and nonvacuous; `Clocks.Base` matches `report`'s open-box / base retry and
  `param_groups`' "(0, 1) without a base" check. Constants are per base gap, as the Python text says.
- `sval_unitShift`, `unitShift_ops`, `unitShift_fixed`, `unitShift_horizon`, `unitShift_mono`.
- `staircase_collapse`, `staircase_feedback`, `stepOrder_mu`, `stepKey_staircase`, `round_eq`, `sval_stepOrder`,
  `sval_compact`, `sval_merge`, `valid_round`, `round_roundTrip`, `Witness.*`; `time.round` / `time.class` wire
  order and flag polarity match `core.py` (sub-auditor).

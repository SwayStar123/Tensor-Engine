# Linus audit: Tensor Engine at 982e7dd47

Read-only audit (git / grep / sed / wc only; no pytest, lake, lean, torch). Four area auditors, then I opened the cited
lines of every top-20 item and of most of the rest myself. Items marked **[verified]** I read at the cited line;
**[auditor]** rests on the area auditor's reading (evidence in the area file). Area files with full evidence:
`results/linus_audit_tests.md`, `results/linus_audit_core.md`, `results/linus_audit_experiments.md`,
`results/linus_audit_formal.md`.

## Executive rant

This repo does not lie. That is the infuriating part: every hole is confessed, in a docstring, 3000 characters in.
"Not tests of the exponent." "Nothing derives it." "NOT A THEOREM ABOUT REAL TRAINING." Then the table next door says
98% verifies engine and the suite prints green. Honesty in prose, credit in tables.
The pattern everywhere is the same: when reality disagrees with the engine, nobody fixes the engine or fails the gate;
they write down the disagreement as a number (offset, cap, band, allowance, xfail) and gate on *that*. A "theory-only"
engine now ships about 20 measured tolerances inside `tensor_engine/primitives/`.
The solver is a 6039-line file that regex-parses its own English and monkeypatches `builtins.isinstance` for the whole
process. The formal tree is 471k lines of Lean of which, by the project's own map, 9% is read by the engine.
The release gate is registered at a seed count where a *correct* engine fails 61-86% of the time.
Stop adding statistics and Lean volume. Start deleting, and make "undetermined" fail instead of pass.

## Top 20, ranked by damage

**1. Measured numbers are the pass band. Fitted constants in the gates, and in the shipped package. [verified]**
- `tests/slope_null.py:140-158`: a key with a recorded offset is "gated instead two-sided around engine + offset".
  `tests/test_depthmix.py:204-206`: `# recorded offsets (regression tripwires, not tests of the exponent)`, values
  0.10-0.18 on a gap of 0.5, used by a test whose docstring opens "each read's slope is at the exponent the engine
  derives". 66 `Mean(<literal>` in 12 test files (`test_dropout.py:169-176`, `test_lipschitz.py`, `test_gain_lr.py`,
  `test_precision_accumulation.py`, ...).
- `tensor_engine/validate.py:144-146`: "A cap set at a measured size, held-out seeds rounded up, is a regression
  tripwire, not a bound: nothing derives it." `primitives/depth_read.py:443 TRANSIENT_CAP = 1.3`,
  `hyper_residual.py:423 COPY_DEFICIT_CAP = 0.4`, `depth_read.py:415 ATTNRES_SIZES = 0.3`,
  `feature_reduce.py:290 REDUCED_SIZES = 0.3`, `validate.py:117 SMALL_SIZES = 0.25`. 20 `Deviation(` entries in 9
  primitive modules.
- Damage: an exponent off by up to 1.3 passes conformance by construction. CLAUDE.md: "never from a ... fitted
  constant"; "tests ... compare against the derivation's predictions".
- Fix: a row with an offset or cap is `undetermined`, listed once, counted in the pytest summary, and never a pass.
  Derive the subleading term or extend sizes until the band covers the exponent (the depthmix docstring says L = 256
  does). `misses()` must not return "no misses" when the engine missed. Get the numbers out of `primitives/`.

**2. The "trained network" theorems credited 84-98% "verifies engine" are upper bounds under hypotheses training violates. [verified]**
- `formal/TensorEngine/Proofs/RuleCheck/Scale.lean:24`: `Upper q e := ∃ C, ∀ N ≥ 1, q N ≤ C * N^(2 val e)`. An engine
  returning exponents 10 too large satisfies it. The engine sells exact exponents.
- `Generated/RuleCheck.lean:44`: "UNDER GRADIENT INDEPENDENCE ... which does not hold for a network actually trained
  by backpropagation", with the update's actions "assumed". `:53`: the non-vacuity witness is a zero training history.
  `Generated/TrainedDeep.lean:178`, `TrainedStack.lean:367`: "THIS IS NOT A THEOREM ABOUT REAL TRAINING".
  `docs/cloud_tasks.md` "Statement quality bar" demands a witness that is not a zero or constant history.
- Fix: structured claim fields (`bounds = upper|two-sided`, `conditional_on`, `witness_history = zero|gradient`) that
  `tools/formalization_map.py` reads. "Verifies engine" only for two-sided statements whose hypotheses hold at init or
  under a gradient history. Everything else is reported as conditional.

**3. The engine monkeypatches `builtins.isinstance` process-wide during a derive. [verified]**
- `tensor_engine/exponents.py:88-90`: `builtins.isinstance = _type_test` under a lock, entered from `solve.py`
  (`with free(axes.values()) ...`). `_type_test` (`:111-120`) can raise `NotUniform` and calls `sys._getframe(1)`.
  While one thread derives, every `isinstance` in torch, the stdlib and the user's other threads goes through it.
  The guard is admittedly incomplete (`type(x) is`, `match`) and is propped up by a hand-kept allowlist in
  `tests/test_stream_sweeps.py`.
- Fix: run the free pass on a distinct symbolic type whose Mono/Envelope discrimination is a method that raises.
  Touch nothing global.

**4. By the project's own map, 76% of hand-written Lean has no mechanical tie to the engine. [verified]**
- `docs/formalization_map.md:58-59`: single-source 9% (29,541 of 334,065 lines), rule model 14%; cited 14%, extra 30%,
  research 32%. `tensor_engine/claims/lr_transfer.py:112-115`: "No rule computes from it" (18 such across claims);
  `Proofs/LearningRateTransfer/` is ~38k lines about one tanh MLP on input (1, 0).
- CLAUDE.md: "Lean work serves coefficient correctness and must be tied to the shipped engine."
- Fix: this is a rule-versus-reality decision for the owner, not a deletion order: either amend CLAUDE.md to say
  research Lean is in scope, or move it to its own Lake library outside `tensor_engine/claims/` and the default
  target. Either way stop reporting one number for both, and get a default library small enough that a clean build
  finishes (`formalization_map.md:9-11` says it did not).

**5. The release gate is registered at a seed count where a correct engine fails. [verified]**
- `experiments/release/PROTOCOL.md:222-224`: "Registered count: 16 compared seeds ... a drift-0 Engine passes 1.00 on
  the toy at 16, but only 0.14 (cubic), 0.39 (quartic double well) and 0.14 (grid edge)". `:218` says 0.95 needs
  32-64. `:240,257`: gate 2.3 needs a median 59 / 386 / 2080 / 36,980 seeds; "from r ≈ 0.25 the budget is far beyond
  what the ladder carries", and r is unmeasured. No power figure for the SP-falls half.
- Fix: register the count giving 0.95 on the worst registered law, or a cheaper estimand, before any GPU-hour is
  spent. A gate you expect to fail when you are right is not a gate.

**6. The solver regex-parses its own English to decide which parameters an assumption applies to. [verified]**
- `tensor_engine/solve.py:2867-2884`: `re.match(r"every sigma over \((.*?)\): held", note)`,
  `note.startswith("every crossed fan's init: held")`, `"a crossed fan's init, held" in note`,
  `re.match(r"built share of (.*?): ", note)`; the `else:` arm attaches the note to **every** parameter. The notes are
  f-strings from ~10 other sites. Reword one and `Rule.assumes` silently changes.
- Same disease: `sde.py:526-528` builds `status = f"{'passes' ...}"` then computes the enum with
  `status.startswith("passes")`. Tests match issue prose in 54 places, so the prose is frozen API.
- Fix: notes and issues are frozen records (`kind` enum, owner, axes, detail), rendered to text at the edge. Lint:
  no `startswith` / `re.match` / `in` on a string the engine produced.

**7. Every Lean test silently skips without `lake`; nothing can demand it. [verified]**
- `tests/lean_runner.py:36-38`: `requires_lean = pytest.mark.skipif(LAKE is None, ...)`, on 26 files including the
  `sorryAx` scan and all differential tests. No `--require-lean` or env switch exists (grep: none). Cloud VMs start
  bare; merges go on a pasted summary line.
- Fix: `TE_REQUIRE_LEAN=1` (or `--require-lean`) turns the skip into an error; train verification sets it and the
  required log line includes the skip count.

**8. "The rule computes from the claim" is credited for a dict-key check. [verified]**
- `tensor_engine/claim_readers.py:203`: `for claim in set(cls.claims) - read:  # declared, read indirectly` counts a
  listed name as a reader. `claims/sinkhorn_sensitivity.py:50` has `terms=()`; its whole "read" is
  `primitives/sinkhorn.py:42`: `if "column_sum_sensitivity" not in SINKHORN_COLUMN_SENSITIVITY.facts: raise`.
  `docs/formalization_map.md:94`: SinkhornSensitivity 4,963 lines, 94%, bridge "rule". No engine number depends on the
  proposition. About 817 of ~1000 `Claim(` have `terms=()` [auditor count].
- Fix: bridge `rule` only when the reader calls `.exponent / .coef / .value / .evaluate`; a `facts` gate or a bare
  mention is its own, lesser bridge.

**9. Gate 1a.1 was redesigned 22 times against pilots of the quantity it gates, and now fits it. [auditor; constants verified]**
- `experiments/release/coord.py:31-35`: `TOLERANCE = 0.4`; `SLOPE_TOLERANCE = 0.15`, "A stated, hand-set,
  uncalibrated number"; `:54 DECAY = 0.3`. The low side became a fitted law with up to 5 free coefficients on 6
  widths (`coord.py:468-488`); width 4096 was added so the fourth order fits. Cost: 274 seeds x 6 widths x 3 arms for
  Llama, an expected 17,419 seeds for DeepSeek, for a coordinate check. All "before any stage ran", so no
  registration rule is broken; the gate was still tuned until a 0.2-0.3 discrepancy became a parameter.
- Fix: gate the two-sided rows and the one-sided bound the engine derives; report crossover rows as undetermined with
  their slope; delete the mix law, `seeds.py`, `seed_options.py` and the pilot chain until the coefficients are
  derived. A criterion that does not fit in five lines is a design failure.

**10. The goldens: one is red by design where the suite runs, the other is 37k lines regenerated wholesale. [verified]**
- `tests/golden/execution.txt` (9,281 lines) is byte-compared; CLAUDE.md says it only passes on the Windows reference
  machine, and cloud (Linux) leads are told to expect its diff. So the test covering `EngineOptimizer` steps has one
  manual run as its only signal.
- `tests/golden/derivation.txt` is 37,255 lines; `tests/test_behaviour_dump.py:22-24` tells you to run `--update`.
  One commit changed 10,199 lines of it [auditor]. `tools/behaviour_dump.py` has 7 `except Exception` sites that write
  `ERROR ...` into the dump; nothing asserts their absence (0 today).
- Fix: dump structure exactly and floats to a stated tolerance (or exact rationals) so one golden passes everywhere.
  Split per graph. Make `--update` demand a reason per changed block, as `tests/test_propagation_prereg.py` already
  does. `assert "ERROR" not in dump`. Never cite a golden as correctness evidence.

**11. The "fully general" solver names Route and Sinkhorn. [verified]**
- `solve.py:72`: `from .primitives.route import refresh_routed_support, selection_crossovers, support_stated`;
  `:2824` calls `refresh_routed_support(graph)` first thing in every derive, mutating other ops' `attrs` that
  `linear.py`, `param_geometry.py` and `sde.py` read back by string key [auditor for the readers].
  `:3292`: `op.kind == "sinkhorn"`. `assumptions.py:1238-1242`: `sinkhorn_defect_decay`, `held_selection`,
  `route_margin_exponent` on the global `Assumptions`.
- Fix: a generic per-primitive prepare / stated / crossovers pass over the registry; route's facts in a derived
  structure, not written into foreign `attrs`; primitive-owned assumption fields registered by the primitive.

**12. `Primitive` is the "growing set of base-class hooks" CLAUDE.md warns about. [auditor, ast-measured; spot-checked]**
- `tensor_engine/primitives/base.py:375-1082`: 109 methods and 25 flags; 23 hooks have exactly one overrider
  (`mixing_bound` Sinkhorn-only and called only from `hyper_residual.py`; `input_composition_depth` the reverse).
  `base.py:760-764` imports its own subclass and tests `isinstance(self, Gather)` [verified].
  `roles.py:227`: `primitive.capture_write_inputs(op, None, None)`, a hook called with two of three arguments None
  [verified].
- Fix: capability protocols; two-primitive conversations become a shared record. A test fails when a base method has
  exactly one overrider outside an allowlist that may only shrink.

**13. Two statistical regimes: `slope_null` (calibrated, powered) and `abs(slope) < 0.6`. [verified]**
- `tests/test_claims_trained_rules.py:211`: `assert abs(_loglog_slope(widths, vals)) < 0.5` for "width^0"; `:215`
  `< 0.6`; while `> 0.5` two lines up counts as growth. `tests/test_rule_findings.py`: "Band: ±25%, holding the
  measured spread" then `0.75 < excess / predicted < 1.25`; `:390 abs(excess) < 0.17`. 518 lines match loose literal
  tolerances [auditor count].
- Damage: these cannot tell n^0 from n^(1/4). CLAUDE.md: "Every statistic is calibrated against its null."
- Fix: route every slope assert through `slope_null.Mean` (`conforms` / `rejects`); lint literal tolerances on slopes.

**14. `tp/` is called the reference and shares the engine's code; errors become "out of reach". [verified for reference.py; imports auditor]**
- `tensor_engine/tp/reference.py:147-150`: `except (NotImplementedError, ValueError, DerivationError)` returns
  `Reference(out_of_reach=[...])`; the triage constant is literally `UNSUPPORTED_OR_ERROR`. A test asserting
  `.real == []` then passes on a crash.
- `tp/compare.py` and `tp/program.py` import `onset`, `roles`, `provenance`, `parameterization.rule_for`; a TP-smaller
  row is reclassified "onset" when the engine's own `onset.orders` predicts it. A wrong CLT/LLN power is wrong on both
  sides and agrees.
- Fix: a dedicated `LimitRefusal`; `Reference.real` raises when not applicable; say in `tp/__init__` and the README
  that this is a consistency check of two engine paths, and count non-"real" rows separately.

**15. "Band's edge" tests demand that one seed set misses. [verified]**
- `tests/slope_null.py:161-166` `expected_miss`: fails when the slope conforms. `tests/test_dropout.py:173-174`:
  "the held-out seeds put it beyond the band, the gated ones within (gated apart, stale)", test at `:245-250`. Same in
  `test_lipschitz.py` (`GROWING_EDGE`, `NORM_EDGE`), `test_gain_lr.py`, `test_precision_accumulation.py`.
- Damage: pins which side of a 99.7% band a seed set lands on. Zero information about the engine; flips on any BLAS
  change. Cherry-picked seeds with extra steps.
- Fix: marginal means "not established". Add seeds until power resolves it, or delete the rows.

**16. The fuzzer's tolerance band is the engine's own error distribution. [verified]**
- `experiments/fuzz/gate.py:21-25`: the band is "the empirical (1 - alpha) quantile of run excesses" on conformance
  cases, with declared deviations removed; `:353 CALIBRATED = Gate(0.23, ...)`. A slope 0.23 off its exponent
  "agrees", and any systematic engine error in the calibration half hides itself. `docs/todo.md` admits "band 0.23
  not re-measured". `tests/test_fuzz_gate.py:29 HELD_OUT_CEILING = 0.25` bounds the Clopper-Pearson upper limit of a
  rate claimed at alpha = 0.05 (partly a small-sample artefact, but it is the only check).
- Fix: derive the finite-size term or call the band a hand-set allowance; re-measure on every rule change or drop it.

**17. Conformance knows 7 rule mutations by n^(±1/2) it cannot see. [verified]**
- `tests/test_conformance.py:1836-1849` `UNSEEN_MUTATIONS`: e.g. feature_reduce backward "needs of the order of 400
  seeds (10 now)"; score_bias and depth_read delta "the derivation changes but no checked exponent moves";
  depth_stack's backward is a known wrong rule ("L^1/2 too small") absorbed by a declared deviation.
- Credit for recording it (and for the mutation test existing at all). It is still seven rules for which "every
  primitive has a numerical conformance test" is decorative.
- Fix: give each a checked quantity that moves, or sizes with power; track them in `docs/todo.md`, not in a test dict.

**18. `solve.py`: 6039 lines, six concepts, and a result object built by drive-by mutation. [auditor, ast-measured]**
- LP build, LP solve and certificates, orchestration, `_solve`, couplings, exact evaluation in one file. `_solve` is
  305 lines with 15 closures sharing `nonlocal` state; `_couplings` has 16 parameters. `Derivation` has 52 fields and
  `.stated` is appended from 16 sites with inconsistent dedup. The engine's main user-facing promise, "the
  assumptions it rests on", is assembled by whoever remembered to append.
- 26 `ContextVar`s and ~500 function-level intra-package imports [verified counts] hold it together.
- Fix: split along the six seams; `Derivation` frozen, built once from a ledger that owns order and dedup; an
  import-layer test; size budgets (function > 80 lines, module > 1500) with a shrink-only allowlist.

**19. `DerivationError` is the house `except Exception`. [verified]**
- `errors.py`: `CertificateValidationError`, `ScaleTooComplex`, `CaseSplitLimitError`, and in `solve.py`
  `InvalidState`, `Infeasible`, `Unbounded`, `Unsettled` all subclass it. So `solve.py:4610` needs
  `except CertificateValidationError: raise` before its broad catch, and `:4681`
  (`except (NotUniform, DerivationError): return None`) and `:5245, :5257` do not have it: there a failed certificate
  or an `InvalidState` becomes "growth not proved" / "its probe's sweep fails". Not shown that a certificate check
  runs inside those calls; the structure makes it a matter of luck.
- Fix: engine faults leave the `DerivationError` tree; search outcomes are return values
  (`Solved | Infeasible | Unbounded | OutOfBudget`).

**20. The coefficient proofs are rpow algebra against a hand-typed left side; the weight VJP is never checked. [auditor; greps verified]**
- `tensor_engine/claims/core.py:383-398`: `lean_identity` and `lean_scaling` are independent string templates. E.g.
  `Generated/Calculus.lean:249-250`: `(N ^ s) ^ 2 = N ^ (2 * s)`. Changing a coefficient breaks the proof (a real
  negative control), but nothing ties the scaling's left side to the identity. All 187 scaling statements rest on it.
- `Ops.linearWeightVjp` is called "the executed weight VJP" in `Generated/Linear.lean` and used by proofs, but grep
  finds it in no `PrimCheck*` and no test: only the input VJP is diff-tested against torch. Every update claim is
  about the weight gradient.
- Fix: generate the scaling's left side from the identity (or state scaling with the identity as hypothesis). Add a
  `linear_weight_vjp` primcheck arm and a test that every `Ops.*` name in `Generated/` has an arm.

---

## Remaining findings by area

### tests/ (full evidence: `results/linus_audit_tests.md`)

- **Paper-reference compare drops `b_in`. [verified]** `tests/test_mlp_width.py:11` maps `b_in` and `b_h1` both to
  role "bias"; `engine_values` (`:23-31`) writes `values[(role, quantity)]`, so `b_h1` overwrites `b_in`. TP5's
  "all biases" row is checked on one bias. Also a hand-written name-to-role dict where `roles.parameter_roles`
  exists. Fix: key by parameter, assert every parameter of the role.
- **Known disagreements assert only `!=`. [verified line]** `test_mlp_width.py:38-40`: any engine value other than the
  paper's passes. Engine values are pinned only for CompleteP rows [auditor]. Fix: every `KNOWN_DISAGREEMENTS` key
  needs a pinned engine value.
- **A test named "classifies ... fail-closed" asserts nothing. [verified]** `tests/test_claims_positivity.py:628-636`:
  a loop of `derive_for(graph, ADAM)`, no assert, marked slow. Fix: assert the classification or delete.
- **Dead `@pytest.mark.slow` on a helper. [verified]** `tests/test_depthmix.py:170-171` marks `zero_query_reads`,
  not a test; its caller runs in the fast tier. Move the marker.
- **Claims tests restate the claim. [auditor]** 75 `.terms == <literal>` asserts in 38 files, 171 substring asserts on
  Lean text in 45 files, paren-count "checks" in 6, boilerplate tests copied per area (x7 to x11). They fail only
  when someone edits the claim, who then edits the test. Fix: one parametrized structural test; delete the copies.
- **A quarter of the suite tests `experiments/`. [auditor]** 89 test files (45.7k of 174k lines) import `experiments`;
  76 never mention `tensor_engine`. `test_coupled_analysis.py` is the most expensive file (549 s) and is "fast". Fix:
  separate tree and separate headline count.
- **The fast tier is 98 CPU-minutes** (`tests/file_times.json`) **[auditor]**, with two coexisting slow mechanisms.
  Budget by file-seconds.
- **Strict xfails as the bug tracker. [auditor]** 22 sites, 13 from the generality audit labelled must-fix. Strict
  with `raises=` is right; print the count in the summary and put a todo id in each reason.
- **Tests welded to solver privates. [auditor]** `solve._solve_axis` called 72 times; 131
  `monkeypatch.setattr(<engine module>, ...)`. Give the LP a public entry point or test through `derive_for`.
- **Monoliths.** `tests/test_frontend.py` 9,770 lines; `rulecheck_differential_shared.py` 3,795.
- **Unconditional Linux-only data skip**: `test_xarch_smoke.py` skips when CIFAR is absent [auditor].

### Engine core (full evidence: `results/linus_audit_core.md`)

- **`calculus.py` forwards one boolean through 7 layers. [auditor]** `second_moment_normalised` is declared or
  forwarded at 12 sites (`Optimizer`, `Transform`, `Wrapper`, `Elementwise`, `Kronecker`, `Rotated`, `Grafted`,
  `Chain`, `Assignment`); `Wrapper` hand-forwards 16 declarations. Miss one and a wrapped transform silently reports
  the default. Fix: one resolved frozen record per (param, geometry).
- **`calculus.py` holds five concepts** (symbolic rule, torch execution, first-step constants, TP limit, SDE filter),
  glued by lazy imports; `Undetermined` lives in `sde.py` but `calculus` needs it. [auditor]
- **`Elementwise(damped=False)` is Lion in an Adam costume. [verified line 2848]** The flag is branched on 25 times and
  selects a different filter, bias correction and executed step [auditor]. Fix: a `Sign` transform.
- **`sde.schedule` is a 318-line branch maze** threading an error as `str | None` and a six-value magic-string
  `response_source`; the same try/except pasted three times; `except NotImplementedError` as "hook absent". [auditor]
- **Ambient state decides arithmetic.** Flags smuggled as fake axis names (`"?unattained"`, `f":free ..."`,
  `f":step ..."` [verified `solve.py:4676`]) and recovered with `startswith`.
- **`assumptions.py` is a 1,353-line drawer.** 93 of 285 `Stated(...)` literals live there despite the docstring
  "owned by the primitive or transform that makes it"; `MEAN_FIELD_RATCHET` and `MEAN_FIELD_SUM` are referenced by
  docstrings only, so the approximation is never reported [verified by grep].
- **Dead code. [verified by grep]** `solve.py:2739 _sampled_value`, `solve.py:441 Derivation.noise_target`,
  `graph.py:312 BOUNDED_INPUT`, `step_constants.py:959 coherent_amplitude`: zero code references. More test-only
  items in the area file.
- **Silent fallbacks in the coefficient path. [verified line; reporting unverified]** `calculus.py:219`:
  `decay_radius="init"` silently becomes "update" for zero-init weights. `calculus.py:3060`: a manifold that does not
  hold is dropped. Fix: each appends a `Stated` or raises.
- **Stringly-typed enums beside a real `StrEnum`**: `rank: "full"|"auto"|"one"`, `branch: "polar"|"linear"`, LP
  variable kinds, per-axis `mode`, `Rule.memory_class: str`. [auditor]
- **Copy-paste**: `cap` identical in three transforms; `X[name] = X.get(name, ()) + items` 14 times in `solve.py`.
- **Docs narrating history** ("reproduces the old lr * wd invariant"); a 50-line module docstring on `solve.py`.

### Experiments, statistics, tools (full evidence: `results/linus_audit_experiments.md`)

- **A script that cannot import. [verified]** `experiments/attention_desiderata.py:18` imports `float64_inputs`, which
  exists nowhere else in the repo; it is cited as a repro command by `docs/findings_log.md`. Same file `:25-30`: a
  hand-written `PREDICTED` exponent table. Fix: an import smoke test over `experiments/`.
- **Preregistered deliverable not implemented. [verified]** `PROTOCOL.md:86-88` registers a weighted drift slope per
  arm; `experiments/release/analyze.py` contains no "slope" and no `vertex_weight`.
- **`p06_jupiter.py:501` verdict labels. [verified line]** An interval containing 0 is "REFUTED"; one entirely above 0
  is "INCONCLUSIVE". Thresholds `-.1`, `.8..1.2` have no registered source [auditor]. Write the criteria down first.
- **The release gate is built on validate's privates. [verified]** `release/coord.py:21-24` imports
  `frontend._symbolic_trace` and seven `validate._*` names; `coord.measure` (`:207`) is a third copy of the
  record / step / record loop in `validate.measure` (`:577`) and `_module_measure` (`:1019`). Fix: one public
  measure-once that all three call.
- **`validate.py` is five modules in one 1,543-line file**; `POWER_MARGIN = 1.25` is "not derived". [auditor]
- **Ten private lr-optimum fitters with different conventions** (non-convex gives `None` in one, the grid point in
  another); `def slope` in 15 files, `def rms` in 11 (five without `.double()`), the `sys.path.insert` line in 138
  files. [auditor] Fix: `reporting.optimum`, import the rest.
- **hf_pergroup's verdict fired on its own null role** and reuses selection seeds for the test; the experiment said
  so, but the rule is the template for the release's role scans. [auditor]
- **width_butterfly "predictions" are bands up to a full exponent wide** ([-1.25, -0.25] around -1/2). [auditor]
- **Preregistration timestamps are not on master**: the prereg file first appears in the squash commit that also
  carries the results. Put the pre-squash hash in the header and tag it. [auditor]
- **3-seed bootstrap** (`reporting.py:54-59`, 10 distinct resamples) and a `drift` that silently drops flagged
  optima. [auditor]
- **Rot**: 32 of 136 scripts imported by nothing; six named nowhere (`attn_witness_general`, `copy_deviation`,
  `frontier_summary`, `gqa_kv_init`, `precision_range`, `precision_rounding`); `tools/coverage_lines.py` unreferenced.
  [auditor]
- **23 torch experiments never touch `derive` / `trace` / `parameterize`**; some are legitimate lemma checks, none
  asserts its hand scalings equal the engine's. [auditor]

Dropped as overstated: "coord.py uses `torch.optim.AdamW` in place of the shipped path" (it steps the engine's own
param groups; the complaint that stands is the duplicated loop and private imports).

### Formal and claims (full evidence: `results/linus_audit_formal.md`)

Hygiene first: 0 `axiom`, 0 `sorry`, 0 `native_decide`, 0 `implemented_by` in project Lean [grep verified for
axiom / sorry]. The proofs are real. The problem is what they are about and how they are counted.

- **Verification rests on a shared writable cache; a clean build does not finish.** `docs/formalization_map.md:9-11`
  [verified]; `tools/lean_cache.py:18-19` admits whoever can write the bucket can run code at build time [auditor].
  Fix: one `--no-cache` build per train, on a library cut down to what can finish.
- **Engine-read claims about no executable op.** 738 of 1,056 identity statements mention no `Ops.`; dropout is
  stated inline, `torch_ops.dropout` has no Lean twin, while `claims/__init__.py:27-28` says the claims are about
  "the computation torch executes". [auditor]
- **Three sets of headline numbers, none current** (`docs/formalization.md:3-5` says 7% / 27%; the map says 9% / 14%;
  the map's own preamble 23.3%); the "known orphan" allow-list in `tests/test_formalization_map.py:93-94` is `<=`,
  so a dead exception passes. [auditor]
- **The checklist's check-off rule is ignored**: 242 `[x]` against 213 engine-read claims, including items whose
  claim says "No rule computes from it". [auditor]
- **44k lines of Lean-in-Python-strings inside the shipped package**, imported eagerly; ~820 claims no engine code
  reads. [auditor]
- **Admitted copy-paste proofs. [verified header]** `Proofs/TrainedStack/CoreC.lean:1-5`: "verbatim except for the
  type of `H`"; `Programs/General/X/*` "(copy for the abstract input map X)"; `AdamBatch/RowPW.lean` "copy of".
  Fix: generalise the base theorem, delete the copy; grep test on "copy of|verbatim".
- **`linter.unusedVariables false` in 43 files [verified count]**, concentrated in exactly the conditional "trained"
  theorems where an unused hypothesis is the whole question. Forbid it in claim files.
- **Theorem meaning lives in one-line docstrings up to 11,393 characters**; "executed" appears 1,257 times in
  `Generated/`, including for things never executed. [auditor]
- **Lean checks 13 corpus LPs and its own checker; a user's solve is checked by Python `lp.verify`**, a separate
  implementation. Rules-to-rows, LP-point-to-lr and `sde` have no Lean statement. [auditor, likely] Fix: differential
  test `lp.verify` against `Solver.check` on accepted and perturbed certificates.
- **Near-definitional statements counted as claims**: `adam_net_zero_lr_static_identity` (about a net that does not
  train, cited for the maximal-update desideratum); 204 one-line `rfl`/`simp` closers. [auditor]
- **Generators in the wrong place**: `tests/gen_rulecheck_claims.py` generates shipped Lean. [auditor]

Dropped as overstated: "the only lemma about `linearWeightVjp` is its unfolding" (it is used across
`Proofs/Transformer`, `Pairing`, `Capture`); what stands is that it is never compared with torch.

---

## What is actually good (so the above stays calibrated)

- `tests/slope_null.py`: t bands, explicit power, pilot and fresh seeds kept apart. This is how it should be done;
  the complaint is that half the suite does not use it.
- Mutation testing of the conformance gate, and negative tests of the frontend's graph-equals-model check.
- No bare `except` / `except Exception` in the engine core; exact rationals throughout; LP certificates re-verified.
- No axioms, no sorry, no `native_decide`; the rule model in Lean is generated from the same rulelang data Python
  runs; differential tests call `torch_ops` itself, bit-exactly.
- `experiments/verdicts.py`: selection seed excluded from every comparison, Bonferroni over looks, diverged arms fail.
  Undetermined fails in `validate` and `collect`; no passing escape hatch was found there.
- `tests/references.py` and the prereg-with-`CHANGED` golden are the right patterns.
- Almost no `isinstance` ladders on concrete primitives or optimizers; presets really are data.
- The honesty: negative results, power of 0.14 and "nothing derives it" are all written down. That is why this audit
  was possible from grep.

## Systemic patterns: what produces this, and what would stop it

1. **"Record it as a finding" is the escape hatch.** A disagreement becomes an offset, cap, edge row, unseen
   mutation, strict xfail or band, and the suite goes green. Green now means "nothing changed since we last wrote
   down what is wrong". *Rule:* every tolerance carries `# derived: <expr>` or `# hand-set`; hand-set ones may not
   make a row pass, only mark it undetermined; the pytest summary prints the debt (offsets, caps, unseen, xfails) so
   raw logs show it.
2. **The author writes the code and its test in one change, and the cheapest green test restates the code.** Claims
   `.terms ==`, name lists, private-function calls, wholesale `--update`. Diff review does not ask "would this test
   fail if the code were wrong". *Tool:* mutation-score a sample of each PR's new tests in the cloud with the
   existing mutant machinery; a test that kills no mutant is rejected.
3. **Volume is rewarded, linkage is not.** A 5k-line Lean area with a claim module always lands; nothing fails when a
   claim has no reader, a script has no importer, a base hook has one overrider. *Tools:* reader-must-compute test
   for claims; import smoke test and duplicate-`def` check for experiments; one-overrider test for base classes.
4. **Prose as data, prose as logic.** The solver parses its notes; theorem conditionality lives in 3000-character
   docstrings; the release criterion is a 1,300-word table cell in a 17,761-word protocol. *Rule:* structured
   records for notes, claim caveats and gate criteria; text is rendered from them, never parsed.
5. **Every review finding adds machinery; none removes a gate.** 1a.1: from "±0.15" to pilot-normalised statistics in
   12 commits. *Rule:* a criterion whose seed count exceeds the experiment it guards is redesigned or dropped.
6. **Verification that can not-run.** Skips without lake, a map needing a 20-minute Lean run, a clean build that does
   not finish, a golden that is red on the platform that runs the suite. *Rule:* train logs must show zero Lean skips
   and one cache-free build; shrink the default library until that is affordable; no byte-exact float goldens.
7. **No size or layering budget for Python** (there is one for Lean). *Tool:* shrink-only allowlists for function
   length, parameter count, module length, function-level intra-package imports.
8. **Self-referential checks.** Fuzz band from conformance cases, TP verdicts from `onset`, trained theorems witnessed
   by zero histories. *Rule:* each check states which module it does not share with its subject.

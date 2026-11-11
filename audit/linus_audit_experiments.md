# Audit: experiments/, tools/, tensor_engine/validate.py, tensor_engine/tp/

Read-only audit (git, grep, wc, sed, one AST-only import check; nothing run, nothing imported). Line numbers are of
master at 982e7dd47. Confidence: **certain** = I read the quoted lines; **likely** = read the code, the consequence is
inferred; **suspected** = pattern seen, not fully traced.

Size of the area: `experiments/` 44 683 lines of Python in 211 files (136 top-level scripts), `release/` 6 665 lines
plus a 1 086-line / 17 761-word PROTOCOL.md, `tests/test_release_*.py` 8 681 lines, validate.py 1 543, tp/ 4 921.

## 1. Findings, worst first

### F1. The release ladder cannot pass at its own registered numbers (gates 2.1 and 2.3). certain
- `experiments/release/PROTOCOL.md:222-224`: "**Registered count: 16 compared seeds** ... a drift-0 Engine passes 1.00
  on the toy at 16, but only 0.14 (cubic), 0.39 (quartic double well) and 0.14 (grid edge) on the synthetic laws."
  Line 219: under the diverge law "the refusal takes all power" (drift-0 pass 0.00 at every n).
- `PROTOCOL.md:240`: n for gate 2.3, median (quartiles): 59 / 386 / 2080 / 36 980 at r = 0.1 / 0.25 / 0.5 / 1; line
  257: "From r ≈ 0.25 the budget is far beyond what the ladder carries". The Compute table budgets 3 seeds (13 runs).
- `collect.py:361-366` ANDs Engine "fixed" with SP "falls" per architecture and both architectures.
- Damage: a correct engine fails 2.1 with probability 0.61-0.86 per architecture on three of the four non-toy laws;
  the count was "registered" on the one law (the CPU toy) where it passes. 2.3 is only affordable if r ≤ 0.1, which is
  unmeasured. "Stage 3 starts only after every Stage 2 gate passes" therefore rests on luck. The SP half of 2.1 has
  a size column ("falls at 0") and no power figure anywhere in the protocol.
- Fix: decide before Stage 2 either the seed count that gives 0.95 on the worst registered law (32-64) or a cheaper
  estimand; print SP-falls power at a stated SP drift; do not register a count whose own table says 0.14.
- Checked: read PROTOCOL 140-260, 438-452, `collect._arm21/_gate21`, `verdicts.optimum_drift`.

### F2. Gate 1a.1 was redesigned 22 times against CPU pilots of the quantity it gates, and now fits it. certain (facts), likely (consequence)
- Change log: 41 dated entries, 22 about 1a.1, all "before any stage ran" (so no registration rule is broken), but:
  `PROTOCOL.md:734` "the logits' change measured −0.2…−0.3 (1 seed, CPU) against a derived 0. Rule: a row resting on
  crossovers ... passes iff measured ≤ e + 0.15"; then (2026-11-04/06) the low side is a fitted law
  RMS^q = a·n^{qe} + Σ bᵢ·n^{q(e−gᵢ)} with free a, bᵢ per seed; a "path mix" is "fitted ... to the highest order the
  widths identify (fourth at Llama's 6 widths)". `coord.py:468-488` (`law_drops`): terms are added until
  `len(drops) + len(new) + 2 > widths`, i.e. 5 coefficients on 6 widths, one lack-of-fit df, plus a tolerance box
  (`mix_null`). Width 4096 was added on 2026-11-09 so the fourth order fits (`coord.py:42-45`).
- The remaining constants are hand-set and say so: `coord.py:31` `TOLERANCE = 0.4`, `:35` `SLOPE_TOLERANCE = 0.15`
  ("A stated, hand-set, uncalibrated number"), `:54` `DECAY = 0.3`, whose source is `PROTOCOL.md:858` "llama's real
  engine arm with lr ∝ width^−0.3 passed at 10 seeds".
- Cost: Llama 274 seeds × 6 widths × 3 arms; DeepSeek a 2 800-seed pilot and an expected 17 419-seed gate
  (`PROTOCOL.md:1040-1086`), for a coordinate check. 1a.1's criterion is one table cell of 1 301 words (line 425).
- Damage: a 0.2-0.3 exponent discrepancy seen once on CPU was answered by changing the gate until the discrepancy is a
  parameter. The exponents of the terms are derived, the coefficients are not; with 1 df left the only teeth are
  "a > 0" and the n^-0.3 power requirement, which is what costs 274-17 419 seeds. Nobody can review this gate.
- Fix: gate what the engine derives (the two-sided rows and the one-sided bound), report crossover rows as
  undetermined with their measured slope, and delete `seeds.py`, `seed_options.py`, the mix law and the pilot chain
  (≈ 1 600 lines + ≈ 400 lines of change log) until the crossover coefficients are derived.
- Checked: read change-log entries 2026-10-29..11-09, `coord.py:1-75, 338-540`, `git log` of coord.py (12 commits,
  10 between 11-06 and 11-10).

### F3. The fuzzer's tolerance band is the engine's own error distribution, minus its known failures. certain
- `experiments/fuzz/gate.py:353`: `CALIBRATED = Gate(0.23, ...)`; docstring 22-27: "The tolerance band is the empirical
  (1 - alpha) quantile of run excesses ... on the calibration half of the conformance cases ... The null is a
  conformance case passing the repo's tests"; `case_runs` (390-403) removes every `validate.Deviation` "left out whole".
- `tests/test_fuzz_gate.py:29`: `HELD_OUT_CEILING = 0.25`, asserted at :275 for a gate that claims α = 0.05.
- Damage: a slope 0.23 off its exponent "agrees". The null is not "the engine is right", it is "the engine is as wrong
  as it currently is on cases it already passes". Any systematic engine error present in the calibration half widens
  the band and hides itself in fuzzed graphs. The held-out check accepts a false-positive bound five times the level.
- Fix: derive the finite-size term (the fuzzer already forces span ≥ 16) or state the band as a hand-set allowance like
  `SMALL_SIZES`; never call it calibrated. Test the held-out rate against α with the binomial interval, not 0.25.
- Checked: read gate.py 1-60, 290-410, the two slow tests; `git log -G` shows 0.23 unchanged since 2026-11-06 although
  engine rules changed in four later commits (only a slow test would notice).

### F4. tp/ is not an independent reference: it shares the engine's rules, claims and onset model, and reclassifies its own mismatches with them. certain (imports), likely (damage)
- `tensor_engine/tp/compare.py:27-34` imports `onset` (`orders`, `init_forward`, `forward_sweep`, `zero_at_init`,
  `TRAINED_ALIGNMENT`), `copies`, `calculus.counted_rank`, `primitives.of`; `program.py:49-61` imports `roles`,
  `param_geometry`, `parameterization.rule_for`, `primitives.base.weight_std`, `provenance`; `claim_bridge.py:6-20`
  takes the CLT/LLN powers from `..claims` (the same claims the rules compute from); each primitive supplies its own
  `Primitive.limit` next to its scaling rule.
- `compare.py:437-462` (`_first_steps`): a "TP smaller" row becomes kind "onset" (not "real") when the engine's own
  `onset.orders` predicts it, including `elif first is None: ... "as the engine predicts at this step (its order at no
  fixed step)"; r.kind = "onset"`. Six non-"real" kinds exist for a mismatch (onset, noise, unresolved, convention,
  bound, crossover, nondegeneracy).
- `claim_bridge.py:36-56`: 15 `NOT_BRIDGED` limit rules, each "unclaimed; unproved".
- Damage: a wrong CLT/LLN power or a wrong onset order is wrong on both sides and agrees. The reference is a
  consistency check of two engine code paths, which is worth having, but docs call it "the Tensor Programs limit as
  the reference".
- Fix: say so in `tp/__init__` and README; count onset/open rows separately in every consumer; long term, hard-code
  nothing from `claims`/`onset` in tp (take the powers from the TP papers' statements).

### F5. `limit_reference` turns any ValueError into "out of reach", and `.real == []` then passes vacuously. certain (mechanism), suspected (that a test is currently vacuous)
- `tensor_engine/tp/reference.py:147-150`: `except (NotImplementedError, ValueError, DerivationError) as e: ...
  return Reference(out_of_reach=[refusal])`; `Reference.real` (:60-62) is then `[]`.
- `tests/test_tp_reference.py:654`: `assert run(d, {dim: 16 ...}, **{**CHEAP, "steps": 2}).real == []` with no
  `applicable` assertion (same at :531, rescued there by the planted-fault line below it).
- Damage: a numpy/shape `ValueError` from a bug inside `compare` reads as "no real disagreement". The code's own triage
  name admits it: `UNSUPPORTED_OR_ERROR`.
- Fix: catch a dedicated `LimitRefusal`; make `Reference.real` raise when `not applicable`.

### F6. Preregistered deliverable (a) is not implemented; its helper has no release caller. certain
- `PROTOCOL.md:86-88`: "Drift slope per arm: the weighted least-squares slope of the optimum location vs log₂ width
  (or log₂ depth), each fit weighted by `verdicts.vertex_weight`".
- `grep -n slope experiments/release/analyze.py` → nothing; `analyze.py:337` writes `optima.csv` only. `vertex_weight`
  is used by `verdicts.py` and `tests/test_release_paired.py` only; `drift_slope` by `coupled_optimum.py`,
  `hf_transfer.py` and tests; `drift_interval`/`drift_tost` only by the calibration scripts of the test they replaced.
- Damage: stage L (287-2 062 GPU-h) and μP's W runs produce plots and a CSV, no registered number. The protocol
  describes an analysis the pipeline does not run; gate 0.4 ("every plot, table") cannot catch a missing table it
  never lists.
- Fix: compute the slope in `analyze` for every arm and axis, or delete the sentence and the dead verdicts functions.

### F7. `validate.Deviation.cap` and the per-case allowances are tolerances set from the measured error. certain
- `validate.py:144-146`: "A cap set at a measured size, held-out seeds rounded up, is a regression tripwire, not a
  bound: nothing derives it." `primitives/depth_read.py:439-443`: "+0.5 to +1.27 measured ... `TRANSIENT_CAP = 1.3`";
  `hyper_residual.py:423` `COPY_DEFICIT_CAP = 0.4`; `route.py:732` `ROUTED_POSITIONS_CAP`.
- `validate.py:117` `SMALL_SIZES = 0.25` (18 of 21 conformance cases; the others 0.2, 0.3, 0.3), `:363`
  `POWER_MARGIN = 1.25` ("A stated margin ... not derived"; its own comment says the χ² bound would be 2.4×).
- 20 `Deviation(` whitelist entries in `tensor_engine/primitives`.
- Damage: an exponent that is off by up to 1.3 passes conformance on AttnRes depth rows, by construction. ±0.25 plus a
  3-seed t margin cannot tell a ¼-power error from none. CLAUDE.md: "no tolerances loosened to pass".
- Fix: a capped deviation is an open finding: make such rows `undetermined` (which fails loudly in one listed place)
  instead of a silent pass band; derive the allowance from the row's first dropped term where a crossover exists.

### F8. hf_pergroup's verdict rule fired on its own null role and reuses the selection seeds for the test. certain
- `experiments/hf_pergroup_preregistration.md` verdict 2: "|s| ≥ T, and the three s_s are all positive or all
  negative"; change log, same file: "each seed's optimum is fitted on the three j around the seed-averaged best, so
  where the two widths' bests differ by ≥ 2 grid points all three per-seed shifts share a sign by construction ...
  Reported, not changed."
- `docs/findings_log.md:1763`: "other (null) | ... | width exponent off (noise-limited, null fired)"; five of six ViT
  roles got "width exponent off".
- Damage: the detector fires on a 10-entry bias that cannot matter; `THRESHOLD = 0.5` (`hf_pergroup.py:37`) is
  inherited from #53, not calibrated at this operating point. The experiment was honest about it; the rule is still in
  the tree and is the template for the release's exploratory role scans.
- Fix: per-seed optima must be fitted on per-seed argmins or on held-out seeds; calibrate T on the null role first.

### F9. Eight-plus private reimplementations of "the lr optimum", with different conventions. certain
- `reporting.py:17` (3 points, loss, non-convex → None + flag), `release/analyze.py:172` (3 points, non-convex → the
  grid point: `vertex = ... if a > 0 else float(xs[i])`), `lr_transfer.py:116` and `xarch_transfer.py:42` (5 points,
  **log** loss; literal copies: "as experiments/lr_transfer.py"), `fuzz/optimum.py:37` (window, log loss, vertex must
  lie in the window), `hf_transfer.py:127` (closed-form 3 points), `duration_stats.py:84` ("reporting.quadratic_optimum's
  fit, vectorised"), `optimum_power.py:31`, `toy_optimum_drift.py:74`, `fuzz/clocks.py:424`, and gate 2.1's spline.
- Damage: "the optimum drifted 0.2 octaves" means a different estimator in each finding; PROTOCOL 146-175 documents
  that the estimator's bias is the whole problem.
- Fix: one `reporting.optimum(xs, ys, *, window, log)` returning (value, flag); delete the rest.

### F10. One-liners copied instead of imported; the copies differ silently. certain
- `def slope` 15 files, `def rms` 11, `def measure` 22, `def train` 14 (grep of `^def` over experiments/). The shared
  versions exist: `reporting.py:104` `slope`, `:109` `rms` (float64) and are imported by 3 files.
- Variants: `depth_coherence.py:235`, `width_butterfly.py:93`, `merge_split_diagnostic.py:54`, `mhc_depth_checks.py:61`,
  `route_flips.py:140` compute RMS in float32 (no `.double()`); `tp_finite_slopes.py:35` clamps
  `math.log(max(y, 1e-300))` (a zero becomes a slope, not an error); `width_butterfly.py:117-122` drops non-positive
  points silently; `last_block_c_out.py:146` uses `np.std` (ddof 0) and calls it a spread.
- `sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # this checkout, not the editable install`: the
  identical line in 110 of 136 top-level scripts, 16 in subpackages, 12 in tools (138 files).
- Fix: import from `reporting`; put the path line once in `experiments/__init__.py` (every script runs as `-m`).

### F11. Rot: a script that cannot import, scripts nobody references. certain
- `experiments/attention_desiderata.py:18`: `from experiments.unit_scores_widths import float64_inputs`;
  `grep -rn float64_inputs` finds only that file (lines 18 and 80). `unit_scores_widths.py` uses
  `@default_dtype(torch.float64)` now. The script is cited by `docs/findings_log.md:4184` and
  `tests/test_desiderata.py:183` as the reproduction command.
- Same file `:25-30`: `PREDICTED = {"A": {"null": 0.0, "init": -0.5, ...}}`: hand-written exponents, against "never
  hand-written exponents".
- 32 of 136 top-level scripts are imported by no test, tool or other script; 6 are named nowhere in code or docs
  (`attn_witness_general`, `copy_deviation`, `frontier_summary`, `gqa_kv_init`, `precision_range`,
  `precision_rounding`). `tools/coverage_lines.py` (82 lines) is referenced nowhere; `tools/rulecheck_payload_hash.py`
  only by `docs/done.md`.
- Fix: an import-only smoke test over `experiments/*.py` (AST or `importlib` under the cloud suite); delete the six
  and the two tools, or name the finding each one backs.
- Checked: AST pass over all 211 files resolving every `from experiments/tools... import name`; the lazy
  `tensor_engine.__getattr__` names were excluded by hand against `_EXPORTS`.

### F12. Experiments and the release gate are built on validate's private internals. certain
- `experiments/release/coord.py:22-24` imports `_change, _ModuleRecorder, _node_positions, _ratios, _recorded_values,
  _rms, _structural_position` from `tensor_engine.validate` and `_symbolic_trace` from `frontend`; `arms.py:35` imports
  `solve._for`. 16 `from tensor_engine... import _x` lines and 17 `module._x` uses across experiments/tools
  (`validate._checks` ×3, `solve._order_choices` ×3, ...).
- `coord.py:207-234` `measure` is a third copy of the record / step / record loop of `validate.measure` (577-672) and
  `validate._module_measure` (1019-1118), with `torch.optim.AdamW` in place of `EngineOptimizer` and its own held
  selection handling. CLAUDE.md: "validate the shipped code path, not a reimplementation".
- `experiments/verdicts.py:18-19` imports `tensor_engine.lp.rref` and `tensor_engine.validate.t_isf`: the release's
  pure-statistics module imports torch and the engine to get `scipy.stats.t.isf`.
- Fix: `module_conformance` takes `steps`, a loss callable and the positions to record, and coord calls it; move
  `t_isf` to a stats module without torch.

### F13. validate.py is five modules in one file, with two near-duplicate 100-line measurement loops. certain
- 1 543 lines: gate statistics (`Check`, `Deviation`, `gate`, `stale`, 126-380), GraphModel measurement (383-715),
  comparison (718-856), fx-module measurement (859-1196), noise/spectra/first-step probes (1247-1543).
  CLAUDE.md: "One concept per module".
- `measure` (577-672) and `_module_measure` (1019-1118) repeat seed loop, `HeldSelection`, forward/grad/param
  accumulation, step, delta, at nesting depth 6; `_module_measure` saves and restores the frontend's process-global
  `_MULTIPLIERS` in a `finally` (1041, 1114-1116).
- Docstrings of 15-25 lines restating mechanics (`module_conformance` 1127-1143, `low_side` in coord.py 338-362 is 25
  lines for one least-squares fit): "Short docs" is not being followed anywhere in this area.
- Fix: split into `validate/{gate,measure,module,probes}.py`; one `_measure_once(executor)` shared by both loops.

### F14. p06_jupiter's verdict labels are wrong and its thresholds are in no registration. likely
- `experiments/p06_jupiter.py:501`: `result = "PASS" if all(d < 0 for d in ds) and mean <= -.1 else ("REFUTED" if
  ci[0] <= 0 <= ci[1] else "INCONCLUSIVE")`. A 5-seed interval containing 0 (the underpowered case) is "REFUTED"; an
  interval entirely above 0 is "INCONCLUSIVE" (`tests/test_p06_jupiter.py:378` pins "H1 INCONCLUSIVE" at mean=0.193).
- `:641-643`: `delta <= .1`, `.8 <= ns <= 1.2`. `docs/done.md:885-888` says collect "evaluates the pre-registered
  criteria"; no file states them (`git grep REFUTED` hits only this line), and −0.1 sits just inside the already
  observed −0.18..−0.28 (`docs/todo.md:124-125`).
- Fix: write the criteria down with their source before the bundle runs; REFUTED = interval excludes the claimed
  region.

### F15. width_butterfly's "predictions" are bands up to a full exponent wide. certain
- `experiments/width_butterfly_preregistration.md`: "H2 ... slope in [-1.25, -0.25]", "H1 ... [-0.75, -0.15]",
  "H4 ... [-0.75, -0.25]", "H3 ... precision D_f <= 1.2 x null".
- Damage: the theory says −½; a band from −¼ to −5/4 is confirmed by almost any decay. The measured −0.45 / −0.38
  then enters PROTOCOL ("σ²_init ∝ n^-0.76", line ~266) as a "measured exponent" that sizes gate 2.1's noise model.
- Fix: band = −½ ± (t margin at the registered seeds + a derived finite-size term); otherwise call it a measurement.

### F16. Preregistration timestamps are not on master. certain
- `width_butterfly_preregistration.md` says "Written and committed before any run"; on master it first appears in
  769a9c263 (2026-11-02) together with `width_butterfly.py` and the findings that report its results. Same for
  `hf_pergroup_preregistration.md` in 2789472d9. The real commits (4a5ec4231, 2026-10-29; 988601895, 2026-10-31) exist
  only on unmerged branch refs (`git log --all`); the repo has 3 528 branch refs.
- Damage: prune the branches and the only evidence of ordering is gone. "Git, not manifests" needs the history.
- Fix: put the pre-squash commit hash in the prereg file's header, and tag it.

### F17. 3-seed bootstrap intervals and survivor-only drifts in the shared reporting module. certain
- `experiments/reporting.py:54-59`: "68% seed-bootstrap intervals ... With three seeds there are few distinct
  resamples; intervals can be anticonservative" (3 seeds: 10 distinct resamples). `:49-51` `drift` fits only the points
  with `o.fit is not None and not o.flag`, so edge / flat / extrapolated optima vanish from the slope with no count.
  Used by `gpt_long.py:121-124`, `frontier_transfer_report.py:122`, `p06_jupiter.py:534-535`.
- Fix: per-seed slopes with a t interval (as `verdicts.interval`); `drift` returns the number of dropped points and
  refuses below a stated minimum.

### F18. 23 torch experiments never touch the shipped path. certain (count), suspected (per-script damage)
- `grep -L` over scripts importing torch for `derive|trace|parameterize|...`: `attn_step2`, `attn_step2_gap`,
  `attn_unit_scores`, `attn_witness_general`, `attention_coherence`, `soap_spectrum`, `soap_spread_theory`,
  `sign_update_theory`, `update_dilution`, `wd_momentum_equilibrium`, `precision_accumulation`, ... (23). They hand-code
  the network, init (`/ math.sqrt(n)`, e.g. `attn_unit_scores.py:58-64`) and step. 33 of 136 import nothing from
  `tensor_engine`.
- Several are legitimate closed-form checks of a lemma; but findings cite them as evidence for engine rules without a
  line tying the toy's scalings to `parameterize`'s output. `normalized_stream_depth.py:83` hard-codes
  `group["lr"] *= depth ** 0.5` for a counterfactual arm.
- Fix: each such script asserts its hand scalings equal the engine's rules for the same graph (one `derive_for` call),
  or its docstring says "separate model, not the shipped path".

### F19. `tools/behaviour_dump.py` writes crashes into the golden. certain (mechanism)
- Seven `except Exception as e:` sites (80, 87, 259, 406, 450, 483, 551) append `ERROR {type}: {e}` to the dump.
  Today's goldens contain no `ERROR` (grep count 0 in both), but `--update` would enshrine one silently and neither
  `tests/test_behaviour_dump*.py` asserts its absence.
- Fix: one line in the test: `assert "ERROR" not in dump`, or let the exceptions the cases are not designed to raise
  propagate.

## 2. What is actually good
- `verdicts.py`: seed 1 (the selector) is excluded from every paired comparison and from κ; Bonferroni over the
  sequential looks; divergence handled explicitly (a diverged tested arm fails, never dropped); `seed_count` refuses
  bad inputs. The level arguments are stated and tested by Monte Carlo through the shipped functions.
- Undetermined fails. `Check.failure` fails NaN/undetermined rows, `gate` fails underpowered checks, `collect` FAILs
  2.3 without a baseline; I found no "undetermined" escape hatch that passes in validate or collect.
- `validate._checks` refuses unexpected zeros, non-finite RMS, missing quantities and exponents resting on violated
  requirements; `module_conformance` raises on an empty check set and on unobservable quantities unless asked;
  `ConformanceCase.measure` compares measured against expected quantity sets. No vacuous-empty pass found there.
- Experiments overwhelmingly use the shipped path where they train: 54 files call `param_groups`, 49 use
  `EngineOptimizer`; the release Engine arm is `trace → derive_for → parameterize → Traced.init_/param_groups`.
- The post hoc work is labelled post hoc (hf_pergroup header, follow-ups, the "open, needs the user's decision"
  entries); negative results (null fired, 0.14 power, refuted probes) are written down rather than buried.
- `tp/claim_bridge.NOT_BRIDGED` lists its 15 unproved limit rules instead of hiding them.
- No broad `except` in validate.py; tools' `lean_cache.py` catches named exception tuples.

## 3. Systemic patterns
1. **Every review finding becomes more statistics, never less gate.** 1a.1 went from "slope within ±0.15" to Hotelling
   T² with pilot-normalised null boxes in 12 commits. Rule: a gate whose criterion does not fit in five lines, or whose
   seed count exceeds the experiment it guards, is redesigned or dropped, not patched.
2. **Tolerances are measured, then named.** `CALIBRATED = 0.23`, `TRANSIENT_CAP = 1.3`, `DECAY = 0.3`,
   `HELD_OUT_CEILING = 0.25`, `THRESHOLD = 0.5`, `-.1`. Rule: a numeric threshold in experiments/ or a conformance
   case carries a `# derived: <expression>` or `# hand-set` tag, and a lint counts the hand-set ones (today: at least
   12 in my area).
3. **Scripts are write-once.** 130 `main`s, 138 copies of the path line, 15 `slope`s, 10 optimum fitters, one script
   that no longer imports. Tool: an import smoke test plus a duplicate-`def` check over `experiments/`; rule: a script
   whose finding is closed moves to git history.
4. **Private API as the experiment interface.** 33 private imports/uses mean validate cannot be refactored without
   breaking the release gate. Rule: experiments import only `tensor_engine.__all__` and `validate`'s public names.
5. **Prose as code.** PROTOCOL.md (17 761 words), 25-line docstrings and 1 300-word table cells are where the logic
   lives; the "Short docs" rule is ignored in exactly the files where a reviewer most needs to see the rule.
6. **Self-referential checks.** fuzz band from conformance cases, tp verdicts from `onset`, `assert_rows_are_compares`
   comparing `limit_reference` with `compare`. Rule: a check states which module it does not share with its subject.

## T5: the engine rule that emits the sign-read crossover from the declared law

The design is below. I could not write REPORT.md: the harness refuses report files from subagents, so the full spec is in this message. Nothing in the repo was edited and no tests were run.

The numerics behind it are in <scratch>/work/T5/: `mc_meeting.py` (logs `mc_meeting.out`, plus `mc_meeting_first.out` for a first form that failed), `mc_ratio.py` with `mc_ratio.out`, and `demo_shape.py` with `demo_shape.out`. All are seeded numpy and run in seconds.

Every "placeholder" formula below is the first-pass form from the brief or P300. Each sits behind one function, so the exact forms from the other workers plug in as data.

### 0. What the code does today

- **A sign crossover is already emitted, but it is the wrong one.**
  - `crossover._pair` (crossover.py:502-522) reads `sign_update_coherence` (claims/updates.py:66-99, `term_constants=(2/π, 1)` at :99).
  - Its count is the `positions` BaseCount from `Linear.base_counts` (linear.py:529-531): base = `graph.base_uses` (hard uses), `bound=True`. So crossover = (π/2)·P_hard/n_base, `conservative=True`, `stated == ()`. tests/test_crossovers.py:57-83 asserts this.
  - It reads the trace's uses: 8 × 32 at the demo (`arms.TRACE_BATCH = 8`, `TRACE_SEQ = 32`), not 256 × 1024. At the demo that puts it at about 1.6 × the proxy width.
  - P_hard is only an upper bound on P_eff, which is 1 to 3 orders smaller.
  - `crossed_by` (crossover.py:142-144) returns False for every "above" identity. So `crossed_along` (solve.py:502-510) and `validate._checks` (:996) never mark a row crossed by it.
  - Where base uses = 1, `fixed = ... c.base != 1` (crossover.py:511) drops it; test_crossovers.py:126-131 asserts "no crossover".
- **The rule's own P_eff is only an exponent.** It is the graph's `positions` Mono (graph.py:342), passed as `POSITIONS` (linear.py:44-51) to `update_gains` (rules.py:375-387). Its value is never read.
- **The law machinery exists only in `step_constants`, which needs torch.** It composes each read's `Uses` (input Gram S, signal covariance Γ via `loss_kernel`) from `DataLaw.tokens` (`_input_stat` :1938-1957, `indicator_uses`). `derive_for` has no data law.
- **`Coherence.sign_action` is not the meeting's estimand, in three ways.**
  - It is a ratio of traces (use_kernels.py:183), not the expectation of the ratio.
  - It carries the Jacobian mixing M, while P300 (8) is the read's own in-batch output (M = I).
  - `StepContext.coherence` passes `inputs = n`, so `finite_width` adds the sample Gram's 1/n.
  - [numerical] With that 1/n added the law misses its MC by z = −61 at n = 64. With the population Gram it agrees within |z| ≤ 1.3.

### 1. Where the rule lives

**The hook.** Add `Transform.action_meeting(law, betas, eps, step=1) -> Meeting | None` beside `action_ratio` (calculus.py:749).
- The base class returns None.
- `Wrapper` delegates with `action_meeting = _inner_hook("action_meeting")`, next to calculus.py:894.
- Every meeting is one law: the read's in-batch action is A² ∝ n(1 + n/h). Each transform supplies only its h.

| Transform | Meeting |
|---|---|
| `Elementwise` per-entry, where `moment.sign_first_step(law)` holds and the parameter is not a whole vector (Adam, sign descent, Lion, sign-of-EMA) | h = 1/χ − 1, with χ = (2/π)/(P_eff·F_s) |
| `Elementwise` on a whole vector | `Identity`'s meeting |
| Factored or block moments on several uses (Adafactor, Adam-mini, which are drawn) | None |
| `Identity` (SGD) | h = 1 + 1/χ_lin, χ_lin = `Coherence.linear_action` (P300 item 1); None until P300 items 1–2 land |
| Muon, Shampoo, SOAP, any spectral step (a leverage, not a count) | None |
| Composites that do not override the hook | None |

**The record: `crossover.Meeting`** (frozen). Fields:
- `h`, `chi`, `count` (P_eff or K_eff; None where χ is not a count), `estimand`.
- `kind`: "exact", "lower" or "approximate".
- `step`, `filter_factor`, `batch`, `seq`, `flags`.
- Methods:
  - `amplitude_onset(δ) = h/((1+δ)² − 1)`
  - `lr_onset(δ) = h/((1−δ)⁻² − 1)`
  - `slope_onset(τ) = h(1/(2τ) − 1)`
  - `lr_transfer(n0, n1) = √((1+h/n0)/(1+h/n1))`
  - `drift(n0, n1) = log2(lr_transfer)/log2(n1/n0)`

`ParamStep` gains `meeting` and `use` (the op output name). `_Entry.step` (step_constants.py:1589) fills them using the group's executed ε; today `DEFAULT_EPS` is passed there as "unused".

**How the derivation exposes it: `Derivation.met(constants: StepConstants) -> Derivation`** in solve.py, copying the `_use_crossovers` idiom (solve.py:3627-3645).
- `constants` comes from `step_constants(model, opt, betas, batch=B, seq_len=S, data=law, eps=ε)`, with B and S required.
- Per trained use with a meeting, it emits one Crossover at ("delta", use) per axis the fan-in grows along, closed by `rests_on`.
- It removes the `_pair` hard-uses sign crossover for that tensor and adds the Stated texts below.
- It changes no scales, factors or Rules.
- `Crossover` gains one field, `meeting: Meeting | None = None`.

Values of the meeting's Crossover:

| Field | Value |
|---|---|
| claim | `positions_sign_action` (adam_positions.py:80, the exact two-term identity); later P300 L2's `sgd_trace_action` for Identity |
| kind, holds, power | "identity", "above", 2 |
| leading, dropped | a and a/2 (a = fan-in exponent along the axis) |
| crossover | (h_max/n_base)^(1/a) |
| constant | χ/(1−χ) for sign, χ/(1+χ) for linear |
| unit | () |
| regime | "step one", plus a "past step one" record where derived |
| under | `law P_eff`, `meeting scope`, `meeting coordinates`, `conditionally Gaussian update coherence` |

- Stacked ops use h_max over their layers. The per-layer list is kept in `Derivation.meetings`; refusals go to `Derivation.meetings_refused` with their reason.
- A "lower" meeting is reported only and emits no crossover.

**Past step one** reuses `Crossover.regime`.
- Sign of a linear filter (sign descent, Lion): F_s = `Filter.truncated_cross(s−1, 0)/h0²`. P161 gives EMA β₁ = 0.9 at s = 5 → 3.43 and Lion (0.9, 0.99) at s = 5 → 1.031. The "past step one" record uses the stationary factor.
- Adam: `Elementwise.history_factor(betas, s)` is a data hook, None today, so past step one is undetermined.
- Identity: no past-step-one meeting.

**Changes in crossover.py.**
- `crossed_by` gains, before its last line: `if self.meeting is not None: return lowest < (self.crossover if tolerance is None else self.min_ratio(tolerance))`. `min_ratio` already equals slope_onset/n_base at a = 1.
- An above identity without a meeting stays "finite-size bias, never crossed".
- `_pair` is unchanged; it remains the law-free path.
- `__str__` gets a meeting line. `rules_data._crossover` and `_load_crossover` (rules_data.py:318-344) serialise `meeting`.

### 2. Inputs

**Extend `DataLaw`; do not add a new type.**
- `tokens` must be the full unigram table. Add `DataLaw.uniform(V)` so uniform has to be declared; today None silently means uniform.
- Power sums are not sufficient. The estimand integrates over the multinomial token counts (the eigenvalues of the collision Gram).
- [numerical] Zipf exponent 1.1, V = 64, K = 256:
  - Trace form gives P_eff 10.34 and fails its MC, z = −4.6 to −6.7.
  - Expectation of the ratio gives P_eff 11.96 (h 17.79) and agrees, |z| ≤ 0.7.
  - Uniform: P_eff 51.7, h 80.2, |z| ≤ 1.1.
- [numerical] Illustrative Zipf(1) over 50,304 tokens: the ratio part is 0.01151 ± 0.0004 against Σp² = 0.01265.
- New fields `target_collision` (per token u, Σ_v P(v|u)²) and `cross_target_collision`, counted from data like the table. Both default to independent targets. They feed Γ through `_loss_stat`.
- B and S are the run's step shape, not data laws. They are required keywords of the meeting entry point; the defaults 1/1 (step_constants.py:1371-1372, 1483) are refused.

**What is derived and what is declared.**
- Derived from structure:
  - collisions at token inputs (`_input_stat`);
  - the context and shared-direction parts (each primitive's `first_step` composing `Stat.uses`);
  - the read's extent and uses (`StepContext.extent`/`uses`);
  - Γ (`loss_kernel` transport);
  - fan-in n and its axes (the `fan_in` BaseCount);
  - filter taps (`momentum_filter`);
  - zero-gradient rows (`profile`).
- Declared: the table, target collisions, B, S, betas, base ε.
- `mean_shares` is not read, because the sign step is scale-invariant.
- The graph's `positions` exponent stays the rule input, so no coefficient moves.

**The plug-in point: `use_kernels.inverse_positions(gram, gamma) -> (value, kind)`.**
- Collision-only reads: multinomial-count expectation of the ratio (P161 L3 Laplace integral). Exact.
- Block-only reads: P161 item 1's T×T quadrature. Exact.
- Both parts with Γ = I: the trace value, kind "lower". P300 #8 proves trace ≥ expected ratio there, so h ≥ h_trace.
- Both parts with Γ ≠ I: refused.
- Always the population Gram (`inputs=None`).

**Batch and sequence.**
- h depends on (B, S). P_eff grows like B·S until the collision and context parts saturate it.
- [numerical] Uniform ids at the demo shape: B_sat = 1/(S Σp²) = 49 sequences. At B = 256: P_eff 42,205, h 66,295.
- This is not put into the rule language. min(BS, 1/Σp²) as `positions` would move `sde`'s batch exponents and hence coefficients.
- It is emitted in the existing crossover idiom: Crossover(axis="batch", kind="identity", holds="above", leading 0 for the saturated part a, dropped −1 for 1/(BS), crossover B_sat/B, constant 1, under `TWO_TERM_BATCH`). Above it `PER_TOKEN_POSITIONS` holds.
- It is emitted only where the printed two-term deviation is within `SMALL_SIZES`. The same applies to a traced seq axis.

### 3. Stated texts (verbatim)

**`declared_positions`**, narrowed. Same name, so goldens do not change:
"A sign-like update reads P_eff = {positions} effective positions in its weight gradient per step as an exponent only: declared or derived from the declared positions (the graph's or the use's `positions`), not from the data, and fixed along every axis it does not name. No rule reads its value; where a data law, batch and sequence are declared, `law P_eff` gives the value and the crossover it sets (`Derivation.met`), else the crossover is bounded by the hard uses only. For jointly Gaussian positions mu^-2 is pi/2 times the covariance count; for activated coordinates the gain reads mu^-2 for the actual sign response mu = E[x sign G], E x^2 = 1."

**`law_positions(data, batch, seq)`**, name "law P_eff":
"A sign read's P_eff is derived per use at batch {B} x sequence {S} from the declared data law (unigram table, collision probability {Σp²}; {targets}): 1/P_eff = E_d[d^T S^2 d / (K <s> d^T S d)], d ~ N(0, Gamma), the expectation of the ratio (`use_kernels.inverse_positions`), S the use's population input Gram and Gamma its cotangents' covariance over its K uses as the init composition gives them (`step_constants`). It sets the meeting fan h = pi P_eff / 2 - 1 only; the exponent is the graph's `positions` (`declared P_eff`), so no coefficient reads it."

**`MEETING_CONSTANT`**, "meeting constant". This is the discharge of `UNIT_CROSSOVER_CONSTANT`; it becomes referenced once P300 L1/L2 exist:
"A meeting's crossover reads its terms' constants from the law, not at 1: the in-batch action is n D + n (n - 1) C (claim `positions_sign_action`; SGD: n D + n (n + 1) C), chi = C / D from the use's Gram and cotangent covariance (sign: (2/pi) / P_eff; linear: tr(S Gamma S) / (K tr(Gamma S))), so h = (1 - chi) / chi (linear: (1 + chi) / chi) is two-sided at its premises (`law P_eff`, `meeting coordinates`, `meeting scope`). `unit crossover constant` stays for every crossover without a meeting."

**`MEETING_SCOPE`**, "meeting scope":
"step 1, declared input law: a meeting is the first optimizer step from init on one batch drawn from the declared data law at the declared batch and sequence, its gradient Gaussian given the forward values (`step_gain_gaussian`), its Grams the init composition's (`step_constants`), the read's own in-batch output (no Jacobian mixing). It locates where the use's derived change exponent is measurable at that step; it says nothing of a trained Gram, other data, a later step (but `meeting past step one`) or the loss optimum, and it moves no exponent or coefficient."

**`MEETING_COORDINATES`**, "meeting coordinates" (the Gaussian-coordinate premise):
"A meeting reads its gradient entries G_ij = sum_u d_ui x_uj as jointly Gaussian given the use's input Gram, the input coordinates independent across the fan-in (P300 (8); `conditionally Gaussian update coherence`): exact for Gaussian inputs, a CLT reading over the uses otherwise. A use is flagged approximate where its input law has an atom (ties: sign(0) = 0 lowers the n term), a kurtosis further than KURTOSIS_BAND from 3, or a Gram drawn per init (`Stat.random_gram`, `Stat.gated`); refused below MIN_TERMS effective terms per entry (`GradientLaw.effective_uses`). Flagged levels are not bounded: products and mixer outputs read -0.18 to +0.17 in log level against the law at CPU sizes, slopes within 0.03 (release_misses diagnosis section 2)."

**`MEETING_PAST_STEP_ONE`**, "meeting past step one" (what is stated, not derived, past step 1):
"Past step one, a sign of a linear filter (sign descent, Lion) reads P_eff times sum_l h_l^2 / h_0^2 of its executed taps from zero state (`Filter.truncated_cross`; stationary: the past-step-one crossover), for lag batches drawn independently from the declared law with the init Gram and no weight change between them. An Adam step's history factor, SGD's later steps, and every trained Gram (shared feature directions picked up in training, which lower P_eff) are not derived: their past-step-one meeting is undetermined."

**`TWO_TERM_BATCH`**, "two-term batch reading":
"Along batch (and a traced sequence), 1/P_eff is read as a + 1/(B S): a its many-batch limit, the rest the independent uses. Exact for the trace form; for the expectation of the ratio its deviation at the declared B is computed and printed, and the crossover is emitted only where it is within SMALL_SIZES. Above the crossover `per-token positions` holds; below it P_eff and h grow like B."

**`INDEPENDENT_TOKENS`**, narrowed:
"token inputs i.i.d. over positions; targets independent of the inputs or, where `DataLaw.target_collision` is declared, dependent on the current token only (its same-token and cross-token target collisions): the first-step constants' model of the data. Dependence on the context beyond the current token is not modelled, so the law misses the shared target signal a context carries (it lowers P_eff)."

`UNIFORM_IDS` is unchanged. It is the lookup's lr/eps/decay reading; a meeting rests on the declared table instead.

### 4. Refusals (verbatim list)

When a refusal fires, `action_meeting` returns None, no meeting crossover is emitted, and the reason is recorded in `meetings_refused`.
- **R1.** No declared law (no `DataLaw.tokens`, or B or S missing): no meetings. The derivation keeps `declared P_eff` and the hard-uses bound.
- **R2.** No fan-in sum: `law.x is None` (a lookup, constant or bias input).
- **R3.** Transform without a rule: spectral steps, factored or block moments on several uses, composites that do not delegate, Identity before P300 items 1–2. `UNIT_CROSSOVER_CONSTANT` stays wherever a crossover reads a unit.
- **R4.** ε not negligible: δ_ε = 1 − E[|G|/(|G|+ε)] for G ~ N(0, σ_G²), with σ_G² = `expected_f2`/`numel`, must be ≤ `EPS_NEGLIGIBLE` = 1e-2 (1-D quadrature). The finite-ε moments (P300 (10)) are not shipped.
- **R5.** Gram not derivable: `FirstStepRefused` or `UnsupportedFirstStepError` (no loss kernel, several position axes, pairwise loss, depth-tied parameters, a gated statistic). The text is kept via `refused_by`. Internal Grams are never declarable.
- **R6.** Gaussian premise.
  - Refuse if `effective_uses < MIN_TERMS` (2).
  - Refuse if P(G_ij = 0) ≥ 1e-2 (the input atom's mass to the power of the summed uses).
  - Flag approximate, still emitted, if |kurt − 3| > `KURTOSIS_BAND` (0.5), any atom, `random_gram` or `gated`.
  - These thresholds are declared precisions like `SMALL_SIZES`, not fits.
- **R7.** Routed member: emitted only if the route composes the member's selected uses (then `BALANCED_EXPOSURE` and `ROUTED_SIGN_COHERENCE` are added to `under`); else refused.
- **R8.** Zero-gradient rows are excluded from the row mean. If `law.nonzero() == 0`, refuse.
- **R9.** SwiGLU product and mixer output (`w2`, `wo`): approximate and flagged by R6 (product kurtosis 9; a drawn Gram), emitted because the slope tracks. The level is off by −0.18 to +0.17. They count in the demo interval and block "none" only through the same slope-onset test.
- **R10.** Fan-in not on a scaling axis: the Meeting is reported as a constant level; no crossover.
- **R11.** Trained regime: a past-step-one record only for sign-of-filter transforms. Adam and SGD past step one are stated undetermined. No trained Gram is ever read.
- **R12.** step_constants defaults batch = seq_len = 1: refused.
- **R13.** A parameter shared across ops (tied, or depth-shared): the sign is of the summed gradient, so refused.
- **R14.** Manifold steps (sphere, tangent projection): refused.
- **R15.** Mixed Gram with Γ ≠ I: refused. With Γ = I: "lower", reported, no crossover.
- **R16.** Until P300 item 1 lands, there is no own-output, population, expectation-of-ratio field, so the hook refuses rather than read `sign_action`.
- **Not discharged by a meeting:** `SIGN_UPDATE_OPERATOR` and `grown_operator` (P161 #19).

### 4.1 What `predictions.py` must do

- **The law.** `plan` declares `DATA = DataLaw(tokens=<the GPT-2 BPE unigram table counted on FineWeb-Edu, committed, its sha256 registered>, targets=<the next-token marginal>, target_collision=<counted per token>)`, with B 256, S 1024, betas (0.9, 0.95) and ε 1e-8.
- **Per variant**, compute `d.met(step_constants(..., batch=256, seq_len=1024, data=DATA, eps=1e-8))` at the proxy width. The result must not depend on `TRACE_SEQ`; a test pins this so `registered` stays consistent.
- **New JSON fields:**
  - `"law"`: sha256, Σp², B, S, betas, ε, target description.
  - `"meetings"`, per group: use, layers [[layer, P_eff, h, kind, flags]], estimand, fan_in per width, `slope_onset` = h_max(1/(2τ) − 1), `crossed` per width (n < slope_onset), `change_ratio` per width (1/lr_transfer), `drift`, and refusals with reasons.
- **New `meeting_drift(meetings, widths, τ)`** sets the Engine's direction:
  - "none" only if every stepped group has a step-one meeting (a refusal or a "lower" meeting disqualifies) and every read has n₀ ≥ slope_onset(τ) using h_max.
  - Otherwise "undetermined", with `step1_interval` = [min, max] of per-group drift and the list of reads before their onset. It is not "rises", because the step-1 meeting does not transfer to the 512-step optimum.
  - `plan.drift_test` already gives no test and verdict None for an unknown direction (plan.py:252-254).
- [numerical, placeholder] Under an illustrative Zipf(1) table, block 0's reads alone give h ≈ 123–136, slope onset ≈ 620–680 against n₀ = 256, and drift 0.080–0.087 octaves per doubling against τ = 0.083. So "none" fails on block 0 alone. The real table decides.

### 5. Tests (specified, not run)

**New `tests/test_meeting.py`:**
1. Seeded MC of the executed sign step on `gradient_matrix(law)`: in-batch A² against the law at n = 64, 256, 1024, within 3 SE.
   - Cases: Gaussian equal-use; collision Gram uniform V = 64 (h 80.2); Zipf 1.1 V = 64 (h 17.79).
   - Negative controls that must fail: P_eff = K (z = +27 to +126); the trace form on Zipf (z = −4.6 to −6.7); 1/n added to 1/P_eff (z = −61); the ρ = 0 h on a ReLU-mean law.
2. Identity, after P300 items 1–2: K = 256, ρ = 0 gives h = 257 and lr onset (δ = 0.1) 1095.63. ReLU-mean ρ = 1/π gives h ≈ 10.5.
3. P_eff = 170.5 gives h = 266.82 and secants −.7875 / −.8645 / −.9213 / −.9572. `slope_onset` equals `min_ratio(τ)` × n_base.
4. Filter factor: 3.43 and 1.031, plus a sign-of-EMA MC.
5. One case per refusal, R1 to R16.
6. `met`:
   - closes the meeting crossover with `rests_on` and drops the hard-uses crossover;
   - `crossed_along(step=1, tolerance=τ)` flags exactly the reads below their onset; step 2 excludes "step one" records;
   - scales, factors and rules are identical before and after.
7. Batch knee: B_sat = 49 for uniform at V = 50304, S = 1024.
8. Trace-shape invariance: meetings equal when traced at seq 32 and 64.
9. `meeting_drift` logic.

**Changed tests:**
- test_claims_step_constants.py:288 (P300 item 1).
- test_crossovers.py gains meeting cases.
- Phase 2: conformance change rows become crossed or compared against the law secant once `validate._checks` calls `met` with the measurement's own law. This is the intended closing of the diagnosis' misses.

**Goldens: zero rendered coefficient moves.**
- `derive_for` never calls `met`.
- The derivation goldens print only stated names (`declared P_eff` keeps its name) and norm-eps crossovers (derivation_grid.py:119-120).
- `_rank_auto_dump` (behaviour_dump.py:146-147) prints crossovers of Muon and Shampoo graphs only (R3).
- `execution.txt` has no crossovers.
- The rules_data JSON gains `"meeting": null` per crossover; no golden holds crossover JSON.

**Generators:**
- `python -m experiments.demos.predictions --write`.
- `python -m tensor_engine.claims --write` only when P300 L1/L2 claims are added for `MEETING_CONSTANT`'s references.
- The behaviour dump needs no update.

### 6. Every place that encodes P_eff = 1, positions = 1, or uniform ids for a sign read

**Engine:**
- graph.py:342-351. Its docstring says "P_eff / B, fixed" under batch scaling; `PER_TOKEN_POSITIONS` (assumptions.py:1629-1633) says "not grown with B". This is a conflict: each holds on one side of B_sat.
- linear.py:41-51, :275, :281, :313, :529-531.
- base.py:1142-1144, :1318-1330.
- bias.py:114, gain.py:57, lerp.py:44, sink_softmax.py:124, shortconv.py:12 and :103, route.py:943-944 and :978, grouped.py:61, depth_read.py:214, pool.py:25 and :404-411.
- rules.py:366-370, :375-387, :393-406, :411-418.
- assumptions.py:560-572, :1629-1633, :1832-1840, :1842-1845, :1852.
- claims/updates.py:99.
- calculus.py:1047-1056, :1527-1544.
- use_kernels.py:12-14, :124, :137-147, :183.
- step_constants.py:828, :873-882, :1371-1372, :1483, :1528-1530, :1803, :1938-1957.
- crossover.py:21-26, :137-144, :502-522.
- solve.py:496-510, :3666-3672.
- param_geometry.py:55.
- validate.py:126, :996.
- rules_data.py:318-344.
- Measurement probes that must never feed a meeting: probes.py:244, frontend.py:1087 and :1386-1387.

**Experiments:**
- demos/predictions.py:14-16, :52-70, :73-95.
- demos/plan.py:270-272.
- release/arms.py:267.
- sign_update_theory.py:27 (uses n, not n − 1).

**Tests:**
- test_calculus.py:14 and :441.
- test_primitives.py:303, :390, :529, :697.
- test_rulelang.py:168-170.
- test_stated_hypotheses.py:98.
- test_crossovers.py:57-83 and :126-131.
- test_rule_findings.py:823-850.
- test_precision_accumulation.py:1050.
- test_claims_step_constants.py:288.
- test_conformance.py:1146-1156.

### Conflicts and flags

- **P300 item 1 must decide what `sign_action` is.** It must define it as own-output (M = I), population Gram (`inputs=None`) and expectation of the ratio. Otherwise the meeting needs its own `Coherence` field. `coherence` mixes M in today, while `action_ratio`'s docstring describes an own-output quantity.
- **The brief's collision placeholder 1/(1/P + Σp²) is a ratio of expectations.** It is exact only for uniform ids. On Zipf it is 9–14% off in P_eff and fails its MC. The declared input must therefore be the table, not power sums. P161 #6's "indicator negligible" came from a near-uniform vocabulary and does not carry over.
- **"Discharge `UNIT_CROSSOVER_CONSTANT`" is narrower than it reads.** The sign crossover never stated it. The demo's `unit crossover constant` comes from other crossovers, such as `propagation_split`'s unit share, so it stays in `stated` after this rule.
- **CLAUDE.md's "no special cases": no violation.** The hook is per transform; the law is data; the thresholds are declared precisions; the "approximate" flags read structural `Stat` fields, never op kinds or names.
- **The existing hard-uses crossover is why "drift: none" could be registered.** The demo's `stated = [declared P_eff, uniform ids, unit crossover constant]`, and that crossover is never marked crossed. `met` supersedes it.

### Labels

- **[proved]**, by reduction to refereed results:
  - the meeting form and h for sign and linear: P300 #3, #6, #17;
  - the report fields: P300 #18, P161 #7;
  - the filter factor: P161 #4;
  - "lower" as a lower bound on h at Γ = I: P300 #8.
- **[numerical]:**
  - the collision MC: uniform and expectation-of-ratio agree; the trace form on Zipf, P_eff = K and the +1/n form fail;
  - the demo-shape figures, which are placeholders under an illustrative law.
- **[heuristic]:**
  - the two-term batch reading for expectation-of-ratio Grams (hence its printed deviation gate);
  - the approximate level band for flagged reads.
- **Open:**
  - the exact `inverse_positions` for mixed Grams with Γ ≠ I;
  - Adam's `history_factor`;
  - any trained-Gram meeting.
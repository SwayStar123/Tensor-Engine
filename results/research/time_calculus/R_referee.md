# R_referee: cold referee of time_calculus RESULT.md (master c2b094b52a; #670 = origin/cl-p448-interval-upper)

Read: CLAUDE.md, BRIEF.md, RESULT.md, repo code, #670 via git show, transient_irrelevance and compute_not_prove RESULT.
Nothing run. Labels: QUOTED (path:line), PROVED (argument here), CONJECTURE. The draft's facts are mostly right: every
count I checked reproduces (21 class branches 15/3/3 by grep at sde.py 122..1465; 19 `.exponent(` calls; 33 `Stated(` in
sde.py; 32 `first_step` hooks; Schedules Lean 1,374; #670 +798/-160 engine lines by numstat; sde.py 1,465, onset.py 1,277).

## 1. Citations (30 spot-checked)

| # | cite | result |
|---|---|---|
| 1 | Scale.lean:1-6, 41, 44, 152 | OK (header; `max` 41, `add` 44, `le` 152). No `min` in Core/Scale.lean: confirmed |
| 2 | core.py:188-218 | OK (`le`, `witness`, `scale_max`, `scale_add`) |
| 3 | parameterization.py:76-82 `_schedule_factor` | OK (`base + factor`) |
| 4 | sde.py:171-174 `_summed` | OK |
| 5 | sde.py:1141-1143 | OK: only mean_gradient and displacement shifted; clocks at 1139-1140 |
| 6 | sde.py:503-504 | OK (noise = source - axis/2, claims/schedules.py:61-68) |
| 7 | sde.py:1029-1040 `_shared_damping` | OK |
| 8 | sde.py:1002-1007, 1306-1307, 1321-1373 | OK (negative tap, SLOW/non-linear diffusion refusal, gate) |
| 9 | sde.py:522-523 quote | OK |
| 10 | sde.py:239-244, 599-604 (F11) | OK: `matched_horizon` splits `Undetermined.reason` |
| 11 | sde.py:1196-1197, 1219-1220 (F12) | lines OK; NOT a defect: the comment at 1148-1149 says the user's explicit undetermined statements win |
| 12 | calculus.py:3932-3940 (F9) | OK |
| 13 | calculus.py:3061, 3067-3069, 2867 vs 2769-2776 (F10) | OK (2867 is `Rotated`; `_bias_correction(state,"stat")` result discarded, L,R uncorrected in eigh) |
| 14 | calculus.py:1651, 1534-1539; rules.py:368 | OK (1651 is the sign-action formula; 368 opens the "sign" case, formula at 370) |
| 15 | assumptions.py:941-944 | OK |
| 16 | assumptions.py:1615-1620 `ROUTED_SELECTION` | WRONG offset: it is 1618-1623 |
| 17 | onset.py:892-905, 917-935, 1249, 62, 81-125 (master) | OK. 917-935 is 977-994 on #670 (draft mixes the two bases in F5) |
| 18 | onset.py(670) ~1465, ~1322-1325 | OK (1465 is the `after == grown` test; 1323-1327 the aligned-only read); the `~` should be exact |
| 19 | solve.py:3964 (engine's own note) | OK (master 3963, off by one) |
| 20 | solve.py(670):10195-10210 | OK (`_boxed`; one centre probe, docstring says "a probe, not a proof") |
| 21 | tests/golden/derivation/transformer_heads_qk_glu.txt:632-659 | PARTLY WRONG: shows n^-1 (embed, q/k/v/o, gate/up/down, norms), n^0 unembed, q/k-norm n^-1/2; **no L^-1** anywhere (no depth axis). "+L^-1 for block parameters" is not in the cited lines |
| 22 | complete_d_p.md:72, 108; shallow_horizons.md:13, 72 | OK (sqrt(D/B) factor; T = o(sqrt n)) |
| 23 | test_batch_duration.py:1061-1063, ~1708, 1655-1658, 1781-1792 | OK |
| 24 | claims/schedules.py:102-103, 183-188, 261-263 | content OK (law "stated"); 102-103 is the transform-response claim, not the `SDE_FIXED_MEAN_RESPONSE` the text names (name unverified) |
| 25 | claims/update_actions.py:162-166 | OK (`adamDirS` per-step-beta mirror checked only in Python) |
| 26 | Gen.lean:698 "delta reads input0 with both signs" | WRONG as worded: the norm delta line has `input 0` only under `.sub` (negative) and `change 0` positive; "both signs" holds only across forward (+) and delta (-) |
| 27 | symbolic_betas.py:292-293 | OK |
| 28 | step_constants.py:1548, expected_l1 ~768 | OK |
| 29 | torch_optim.py:376 "steps stacked experts every step" | WEAK: 376 is `if p.grad is None: continue`; it says nothing about experts. Cite the rule that stacks experts or drop |
| 30 | transient_irrelevance 37/39, 81/83, 58/60 | OK (RESULT.md:235) |

Label discipline: several "QUOTED" point at the swarm's own files (D_A §2 grep, C4 headline 3, "QUOTED grep", "#670 body via
transient_irrelevance"). QUOTED means path:line of code or a primary doc; these are second-hand and should read CONJECTURE
or carry the real line. The `linearized_logarithmic_onset` "no caller" claim holds (grep: tests, plants, onset.py:100 only).

## 2. Findings re-derived

**F1: CONFIRMED (algebra), root cause UNCLEAR.** PROVED. Let tdeg = (B-exponent)+(D-exponent) and e the exposure.
`schedule` shifts mean A to A + e·tdeg(A) (1141) and reads the family test J = 2·mean - 2·step_noise against
H = (B+e)-(D+e) = B-D (1150, 1379). Mean objective: J = [2A-2σ+B] + e(1+2tdeg(A)); the family at e=0 gives
A = σ - D/2 so tdeg(A) = -1/2 and J = H. Summed (`_summed`: mean A+B, noise σ+B): mean'' = A+B+e(tdeg(A)+1) (the B is
shifted too, as it is in `get("batch")`), noise'' = σ+B-(B+e)/2 (token_noise is never shifted, 1141-1143). J = H +
e(2tdeg(A)+3) = H + 2e ≠ H: refused (1152 or 1380). The unit-change fix shifts token_noise by e·(tdeg(σ)+1), which gives
J = H + e(2tdeg(A)+1) = H. So the mean is exposed as B+e and the noise as B: an internal inconsistency, not a physical
statement. The `_summed` docstring (173) records the artefact as intent; no test covers summed + routed (grep: only
tests/test_objectives.py:155 uses `batch="sum"`). New, CONJECTURE (unexecuted): `precision/range.py:231` and
`compounding.py:338` call `moments(batch=B+exposure...)` on `training[name]` without `_summed` and without the A shift, so the
same group is read three ways (sde, range, compounding). Evidence the "3 exposure copies" are not copies.

**F2: CONFIRMED with two caveats.** `step_constants(` has no caller in `tensor_engine/` (only its own recursion at
step_constants.py:1629); `step_correlation` is imported only by tests and experiments; `Transform.first_step`/`action_ratio`
are called only inside the step_constants subsystem and `latent.py`. Caveat 1: docs/cloud_leads/18.md:19-21 records an owner
decision "`step_constants` ... serves cross-architecture conversion and validation; keep it", and 134.md:12 builds the
cross-arch init κ on `step_constants.group_constants`. The draft's "one question to the owner" is already answered; it must
cite these. Caveat 2: `first_step_probe` / `first_step_reads_counts` (calculus.py:116, validate.py:1117-1122, bounds.py:272)
and `first_step_eps_crossed` are on the coefficient/validation path and share the name; the subsystem count must exclude them.

**F3: PARTLY REFUTED.** The engine has a count premise: `LIMITING_MEMBER_TAIL` (assumptions.py:1626-1634: c = Pk/N ≥
(2/δ²)ln(NT/η), Chernoff over the run's T = D/B steps) and `route.selection_crossovers` (route.py:902-923, a "below"
crossover at c = 1). What is true: `parameter_schedules` (sde.py:99-133) attaches only `row_premises` and never reads them, so
the SDE schedule (lr, clocks) rests on an exposed batch ≥ 1 that `schedule` itself neither checks nor states. Restate F3
as that narrower gap and cite the existing premises.

**F4 CONFIRMED mechanism, effect CONJECTURE**: the convergence test (onset.py(670):1465) ignores `history`, `history_upper`,
`attained`. **F5 CONFIRMED mechanism** (`_damps_nothing`, 977-994 on #670, never reads `Orders.upper`), effect CONJECTURE.
**F6 CONFIRMED** (1323-1327: interval read aligned only; master solve.py:3963 says the unaligned bracket may be larger behind
a normaliser). **F7 CONFIRMED** (one centre probe; the code calls it "a probe, not a proof"). **F8 CONFIRMED**, cost only
(`_corners`, 10166). **F9 CONFIRMED** (normalising manifold gives FIXED at 3934-3935, clocks still declared, 1127-1129 then
raises "contradicts fixed memory"). **F10 CONFIRMED by reading** (declared bias-corrected, L and R uncorrected at 3067-3069).
**F11 CONFIRMED** (and `momentum_filter_tau` is called by tests/references only). **F12 REFUTED** as a defect (1148-1149
documents the overwrite). **F13** is policy, as the draft says. **F14** known (docstring "open, P59 Q5", onset.py:1098-1105).

## 3. PROVED audit (sections 0-2, 8)

| where | label | verdict |
|---|---|---|
| §0.2 21 class branches "re-derive the zero pattern of the clock pair" (PROVED, C1 §5.2) | no argument in the draft | OVERCLAIM: the draft's own §2.1 and F9 say class ≠ pattern (Lion's second beta, manifold override, `keeps_second_moment`). Make it CONJECTURE, or "pattern plus three overrides" |
| §2.1 dominant term of a sum of small gaps is the max | one clause | OK (N^p1 + N^p2 ~ N^max) |
| §2.1 "`le` on all rays reports spurious failures off the run cone" (PROVED) | none, no example | CONJECTURE: no shipped derivation is named that fails only off the cone; "le on more rays is stronger" is trivial, "spurious" is the claim |
| §2.1 σ_E ring homomorphism fixing exactly tdeg-0 (PROVED) | one line, D_A cited | OK on Monos (monomial times E^tdeg). On Scales it is a ray substitution (atOn(σf,w) = atOn(f,σᵀw)), not elementwise; say so |
| §2.2 grown never falls (onset.py:1249) | inspection | OK (`after = max(sizes, moved)`, sizes = grown) |
| §2.2 Bellman-Ford `round_limit` "exact for the max-plus-linear part" (PROVED, C2 §4) | none | CONJECTURE: sufficiency for integer slopes with no positive cycle is standard, exactness (tightness) is not shown, and the loop is not max-plus-linear (min with eps, normalisers) |
| §2.2 max(x, rx+b) converges only geometrically | the example | OK |
| §2.5 shape invariance of every `ScheduleExponents` field at the peak lr (PROVED given ISO_HORIZON) | none | CONJECTURE: `ISO_HORIZON` (sde.py:145-153) is stated for a constant lr; a time-varying s(k/K) is a different premise, so "given ISO_HORIZON" is false as worded |
| §3 row 4 "≈0.17 vs 0.5 at ρ=1/2, PROVED arithmetic" | none | cannot re-derive: the code's sign action is 1+(n-1)(2/π)(ρ²+(1-ρ²)/k) (calculus.py:1651), the draft's c² = ρ+(1-ρ)/M; state which ρ and show the arithmetic |
| §6 F1 "PROVED algebra" | lead re-derived | OK, I reproduce it (§2) |

## 4. Verdict check, completeness, spec, deletes

**"Two small calculi joined by one interface": supported for the negative half, overstated for the positive half.** Code
supports two objects: `sde.schedule` is a valuation/matching layer over (B, D, exposure) and `onset._recurrence` is a fixed
point of the width-rule evaluator; they meet only through the step degree and the additive seam (parameterization.py:76-82).
But layer R, as specced, is not a calculus: it is one theorem (staircase collapse) plus four ops on Scales, and the draft's
own table gives it ≈15% of the onset path; layer S derives ≈45% of ≈1.3k logic lines (≈600 lines) at a cost of ≈1.7k Lean
exec plus ≈4.5k Lean proof. Say "one valuation algebra, one theorem, four ops", not "two calculi". "Worth building" holds for
stage 0 (free, finds F1) and stage 1; stages 3-4 (≈2.4k Lean exec+ ≈2.8k proof, ≈-710 Python) rest on CONJECTURE shares.
§0.4 ("Lean 1.6k + 4k, about the size of AdamSde 4.1k") disagrees with §7 (1.7k + 4.5k = 6.2k, 1.5 times AdamSde) and with
§0.4's own Python "-0.5k to -0.8k" vs §7's net -0.9k.

**Value claim to correct.** "Single source for the time-exponent arithmetic" overstates: the exponent formulas are already
single-source (claims/schedules.py: Lean `scaling` holds for arbitrary exponent inputs; sde.py evaluates them through 19
`.exponent` calls). What is not in the core are the deciders (dominance corners via Python `certified.sign_of_log`,
certified.py:407, which the spec's `signLog` replaces and should delete; valuation; class dispatch; the staircase).

**Missing or thin on the time axis.** (a) `compounding.py` (477), `decay_reading.py` (222), `step_damping.py` (276),
`damped.py` (88) are counted in the S census (≈1.2k of 3.5k) but the draft never says what they derive or which object they
belong to; compounding sums effects over steps, plausibly a third object. (b) Lean census omits `Steps` (316),
`LearningRateTransferOneStep` (371), `LrTransferTwoStepCert` (12), the k = 1, 2 proofs (claims/steps.py is in the brief).
(c) K means onset length in §2.2 and D/B in §2.5. (d) Static onset (`first_steps`, provenance.py:1274, the 625-line analysis)
is the min-plus-flavoured object the brief asked about; the draft rejects D_B's certificate but does not say what the
refutation is, so a reader cannot check it. Covered adequately: k vs steps, B, D, clocks and classes, eps placement,
warmup, SDE factors, k/n and T/n wall, event clocks.

**§5 spec vs "Verified core, single source".** MUST-FIX: §5 opening says without the compiled core "the engine keeps
today's Python path"; §7 says "every stage keeps a refusal where the core is unavailable". These contradict. Keeping the old
Python path is exactly the Python twin CLAUDE.md forbids and makes every "deletes" entry false; the fallback must be the
refusal (`Undetermined`, "core unavailable"), as `core.le` does with `_unknown`. Module 1 (Scale.min/cone) is buildable as
written. Module 2 is not: no `State`, no round function, no encoding of static onset (`on.update/on.moved`), brackets,
copies, the `stepping` branch (onset.py:1243-1245) or `Overstep`; `staircaseClass (epsSized bracketed : Bool)` takes H2
from Python, so the theorem's hypothesis is supplied unverified, and the Lean `stepOrder` models `_step_order` only. State
this honestly: the core certifies the control structure and four ops, not the readings. Modules 3-5 list no types (`Gaps`,
`Wall`, `Flags`), no FFI wire format (cf. core.py `_answer`), and name "Bernstein sign certificates" without a statement.
A cloud worker cannot start them.

**Deletes column.** Stage 1 "-150 Python": in the class the existing loop already stops at K+1 with update = mu (the
theorem's own content), so the theorem justifies skipping Overstep/box machinery that exists only on #670, not master; on
master the in-class deletion is near zero. Credible only with 1b (the owner's decision) or after #670 merges. Stage 4
deleting `test_claims_schedules` (285) removes the check that the rule computes from its claim (CLAUDE.md, tests/test_claims*)
while `schedule` still evaluates those claims; delete only what a new proof covers statement by statement. Stage 3
"un-refuses OFF_HORIZON clocks" is new behaviour needing its own theorem, not a deletion.

**Owner rules.** Never generate tests: respected in the plan (only deletions). Borderline: the stage-1 gate ("one dump of the
release Llama derivation" to compare against goldens) reads as generating a golden; word it as a read-only derivation read.
Never cut Lean: the draft says so, but §0.5/F2 asks whether to delete ≈3.4k Python to which `StepConstants` Lean (1,738) is
"tied only", which orphans that Lean (CLAUDE.md: formal work must tie to the shipped engine); reframe as "owner already
keeps it (18.md:19-21); not a time-calculus target". Theory-only: respected (§8.5 reports a cone, never estimates a constant).
Label discipline: see §1 (second-hand QUOTED) and §3.

## 5. MUST-FIX

1. §5 / §7: replace "keeps today's Python path" with the refusal-only fallback; recompute the deletes column (no twin).
2. F2 / §0.5: cite docs/cloud_leads/18.md:19-21 and 134.md:12; drop the "delete / validation tooling" framing and the
   implied orphaning of `StepConstants` Lean; exclude `first_step_probe` family from the subsystem count.
3. F3: restate to the true gap (schedule attaches no count premise) and cite `LIMITING_MEMBER_TAIL` (assumptions.py:1626-1634)
   and `route.selection_crossovers` (route.py:902-923); the current evidence line is incomplete.
4. F1: keep as CONFIRMED but add the three-reader inconsistency (sde vs range.py:231 vs compounding.py:338, `_summed` only
   in sde) and say the `_summed` docstring (sde.py:173) is the artefact's own rationale, not a theory result; fix = shift
   token_noise by e·(tdeg(σ)+1).
5. Downgrade to CONJECTURE: §0.2 class-branch claim, Bellman-Ford "exact", §2.5 shape invariance, cone "spurious failures";
   fix the F12 entry (documented intent, not a finding).
6. §5.2: define `State`, the round function and how static onset, brackets, copies and the `stepping` branch enter, or
   say the theorem covers `_step_order` plus the loop skeleton only; §5.3-5.5: give types and the FFI format.
7. Fix wrong cites: ROUTED_SELECTION 1618-1623; golden has no L^-1 (find the real source or drop it); Gen.lean:698 wording;
   torch_optim.py:376; make the `~` line cites exact.

## 6. SHOULD-FIX

- State what compounding, decay_reading, step_damping, damped derive and which object they belong to, or mark out of scope.
- Add `Steps`, `LearningRateTransferOneStep`, `LrTransferTwoStepCert` to the Lean census.
- Reconcile §0.4 and §7 totals and the AdamSde size comparison; separate K (onset) from K (D/B).
- Correct the value claim: exponent formulas are already single source; what moves into the core are deciders.
- State that `certified.sign_of_log` is deleted when `signLog` lands (else a twin).
- Explain what refutes D_B's H3 certificate in one paragraph; reword the golden gate; ρ vs ρ² in §3 row 4.
- Replace second-hand QUOTED labels with path:line or CONJECTURE.
- Say Stage 1's value on master is small until #670 merges or 1b is decided.

## 7. Verdict

**ACCEPT WITH FIXES.** The evidence supports the structural claim that the time axis holds a schedule valuation layer and an
onset fixed-point layer joined by the step grade and an additive seam, and it finds a real bug (F1, which I re-derived: the
summed-objective noise is read in the global batch while the mean is exposed) plus a clean set of #670 mechanisms (F4-F8) and
descriptor/execution mismatches (F9, F10). It overreaches in four places: the headline "two calculi" (layer R is one theorem
plus four ops), the build recommendation for stages 3-4 on conjectured shares, a spec whose fallback reintroduces the Python
twin it claims to delete, and F2/F3 evidence that misses the owner's keep decision and the existing count premises. After the
MUST-FIX list the document is a sound basis for stage 0 and stage 1 only; stages 2-4 need a per-module spec a cloud worker
can build and an owner go-ahead.

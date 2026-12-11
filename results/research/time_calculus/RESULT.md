# A calculus for the time axis: what one proved-once calculus can derive (2026-12-11, read-only research)

Inputs here: `BRIEF.md`; censuses `C1_census_sde.md` (SDE / clocks / memory classes), `C2_census_onset.md` (onset
recurrence, eps sizing, #670), `C3_census_first_step.md` (first-step constants and hooks), `C4_census_lean_tests.md`
(Lean, claims, tests); two independent designs, `D_A_algebra.md` (time-scaling algebra) and `D_B_recurrence.md`
(interval-tropical recurrence with a core certificate); hand derivations `W1_adam_eps_llama.md` and
`W2_moe_beta2_first_step.md`; adversaries `X_A_adversary.md` and `X_B_adversary.md` (each breaks one design and
re-checks every engine finding against the code); `R_referee.md` (cold referee of a first draft; section 9). Master
c2b094b52a; "#670" = `origin/cl-p448-interval-upper` (unmerged). Nothing was run. Labels: QUOTED (path:line), PROVED
(argument given or cited, lead-checked), CONJECTURE. Line counts are awk spans (docstrings included). Swarm: 11 Sonnet
subagents, Opus lead adjudicating. Process slip: X_B wrote one scratch copy (`git show` of #670's solve.py) to its own
/tmp, outside the allowed folder; no tracked file was touched.

## 0. Verdict

1. **Worth building, but as one valuation algebra (S) plus one proved theorem with four core ops (R), joined by one
   interface; not one calculus for everything.** The time axis
   holds two different mathematical objects. (S) The schedule layer (`sde.schedule`: lr, eps, wd, beta clocks, step RMS and
   diffusion along B, D and exposure) is a *valuation algebra*: exponents of rational functions of the beta gaps on clock
   rays, plus linear matching rows. (R) The onset layer (`onset._recurrence`, eps sizing, the SGD peak) is a *fixed point
   of the width-exponent rule evaluator F = `solve.state`* over the steps. They meet only through the step's grade vector
   (step degree = recurrence slope; eps coordinate = the damped branch) and through an additive composition, width exponent
   + time exponent (`parameterization._schedule_factor`, parameterization.py:76-82), whose separability is stated only for onset eps (`ONSET_EPS_SCHEDULE`, §2.4).
   No single max-plus or two-timescale object derives both: (S) needs signed valuations with wall exceptions, (R) needs F,
   which is 10k lines of Python the core cannot run (C2 §1, X_B §1).
2. **The owner's suspicion is half right.**
   - (S): most of the 21 `memory is MemoryClass.X` branches in `sde.py` test what the zero pattern of the clock pair already
     says (the class defaults are the patterns FIXED (0,0), HYBRID (0,1), SLOW (1,1): QUOTED calculus.py:410-414,
     sde.py:1127-1129); the pattern is not a full replacement, because the class also reads `keeps_second_moment` and a
     manifold override (§2.1, F9; CONJECTURE how many branches survive). The exposure substitution is written once in
     `schedule` (for clocks and for A, Δ) and read differently by two other callers (F1). ≈35% of `schedule`'s logic is one
     min-plus valuation re-spelt per case (C1 §6, CONJECTURE by line classification). After the adversary's breaks, the algebra *derives* ≈45% of `schedule` and its helpers, *guards* ≈30%
     (the readout-certificate gate, the moving-beta step bound, response laws: these stay deciders or premises), and the
     rest is validation or behaviour the engine refuses for analytic reasons (X_A §8; CONJECTURE by weight of logic).
   - (R): the growth is real (11 special readings on master, 19 on #670; core premises on the recurrence path 4 → 10; #670
     adds +798/−160 engine lines; C2 §2-3), but its cause is not a missing calculus. Every reading #670 adds serves tier 3
     (SGD-like steps, falling steps, unsized eps), and the staircase-collapse theorem (transient_irrelevance Thm A) already
     reduces the release class to ≤ K+1 static rule evaluations. The cheapest sound unification is a **class check plus
     four core ops** (step U, min, max, closed), not a certificate format (X_B §7, adopted over D_B's `timecert`).
3. **What it buys.** The exponent *formulas* are already single-source claims in Lean (`claims/schedules.py`, 19
   `.exponent` calls in sde.py); what moves into the verified core are the *deciders* that choose among them and compose
   them: clock valuations, dominance and offset signs, eps placement, matching rows, the step order U and the staircase
   class (today the core decides nothing on the time axis: C4 §2, confirmed by reading `formal/TensorEngine/Core/`). The
   memory-class dispatch, the valuation helpers and (with the owner's 1b decision) the in-class tier-3 machinery are
   deleted; ≈1-1.5k test lines become redundant (proofs replace tests; C4 §3 discounted by X_B §5 and by keeping
   `test_claims_schedules`); and the unit-change view is a bug finder: it exposed a false refusal for every MoE expert
   under a batch-summed objective (finding F1). It does **not** buy: the rule values F at a state (they stay Python), the analytic
   premises (`ISO_HORIZON`, Gaussian response, moving-beta bound), or anything about k/n and T/n beyond naming the cone
   on which each coefficient is claimed (§8).
4. **Cost** (CONJECTURE, designers' estimates discounted by the adversaries; §7 is the authoritative table): Lean ≈1.7k
   executable + ≈4.6k proof (≈1.5× `AdamSde`'s 4.1k); Python net ≈ −0.8k with stage 1b, ≈ −0.55k without; tests
   ≈1-1.5k lines of 21k in scope. Only stages 0-1 rest on proved or confirmed ground; stages 2-4 rest on the ≈45%
   derived share, itself a CONJECTURE.
5. **First-step constants are out of scope for a coefficient calculus.** `step_constants()`, `group_constants`, the 32
   `Primitive.first_step` hooks and `step_correlation.py` (≈3.4k Python lines) have no caller on the coefficient path
   (C3 §1; re-checked by grep: no call outside their own module, `claims/`, tests and experiments). The owner already
   decided to keep them as cross-architecture conversion and validation tooling (QUOTED docs/cloud_leads/18.md:19-21;
   docs/cloud_leads/134.md:12 builds the cross-arch init κ on `group_constants`). Not in this count: `first_step_probe`
   and `first_step_reads_counts` (calculus.py:116, validate.py:1117-1122, bounds.py:272), which are on the validation
   path and only share the name.

## 1. Census (C1-C4; counts are awk spans, categories by reading)

| layer | code | lines | of which generic algebra / core | per-case residue | premises / refusals |
|---|---|---|---|---|---|
| schedule (S) | `sde.py` 1465; `symbolic_betas` 308; `step_damping` 276; `damped` 88; `decay_reading` 222; `compounding` 477; `calculus.py` time parts ≈680 | ≈3.5k | sde.py: exponent algebra 287, dispatch 257, premise text 274, numerics 110, refusals 60, plumbing 360 | `schedule` alone 375 lines in 17 blocks; 21 class branches (FIXED 15, SLOW 3, HYBRID 3); ≈17 declared transform fields read per transform; validation copied 5×; exposure read in `schedule` and, differently, by `precision/range.py` and `compounding.py` (F1) | 39 `Stated` (33 in sde.py); ≈50 distinct refusal texts |
| onset / eps (R) | `onset.py` 1277 (recurrence path ≈520; static zero analysis ≈625 not counted); `solve.py` 3607-4029 ≈420; `earliest_layer` + `state` ≈130 | ≈1.07k | ≈145 (14%: `_step_order`, `_recurrence`, `state`) | 11 special readings on master, 19 on #670 (C2 §2) | 4 core premises master (7 broader), 10 on #670 (14 broader); `NORMALISER_*` attach to 37/39, 81/83, 58/60 parameters of the release models (QUOTED transient_irrelevance §6) |
| #670 delta | onset +216/−20, solve +413/−88, objectives +18, assumptions +55/−7, calculus +35/−8 | +798/−160 (engine) | none of it generic | +8 readings, +7 premises, 2^#free corner enumeration | |
| first step | `step_constants.py` 2079; 32 hooks 1085 + ≈110 helpers; `step_correlation.py` 208 | ≈3.4k | ≈1000 Stat transfer + ≈560 mechanical hooks (C3 §2) | softmax, attend, contract, pool, norm, sinkhorn, feature_softmax hooks | 7 seeded / sampled deciders (C3 §1.8); no coefficient reads it (grep; C3 §1); kept by owner decision (§0.5) |
| Lean | AdamSde 4,092; AdamSdeLimit 2,181; AdamSdeVariants 549; StepShare 471; StepConstants 1,738; BatchLimit 6,611; UniformInTime 7,736; Recurrence 2,825; TrainedRules 6,085 | 32.3k | exponent formulas the engine evaluates: only `Schedules` (1,374, not in the brief's list) via 19 `.exponent(...)` calls in sde.py | | no `axiom` anywhere; hypotheses in theorem statements (C4 §1) |
| tests | 45 files listed in C4 §3 | 21.0k (+3.0k helper) | | R 451, P 5,613, N 14,922 | plants for `_memory_error`, `_run_clock_carrier`, `eps_mismatch`, `Onset.check` |

Tie status of the Lean (C4 §1, X_A §2.1). Tied by exponent: `Schedules` (the only family `sde.py` evaluates). Tied by
value, off the coefficient path: `StepConstants` (feeds `step_constants`, which no coefficient reads). Cited in a `Stated`
plus one comparison test: `AdamSde*`, `StepShare` (7.3k). Separate models: `BatchLimit` ("batch" = B input vectors of one
MLP at fixed T, not the B axis of `schedule`) and `UniformInTime` (Adam at η ≤ ≈2^−5313). Not time-axis despite the name:
`Recurrence` (gated delta rule over positions), `TrainedRules` (width). Not counted by C4 and time-adjacent: `Steps`,
`LearningRateTransferOneStep`, `LrTransferTwoStepCert` (referee). Nothing in Lean mentions the onset recurrence, eps
sizing, the staircase theorem or memory classes (C4 §3, by grep). Not proposed for deletion (owner's standing rule on
formal work); reported as tie status only.

What the rest of the S census derives (referee SHOULD-FIX): `compounding.py` (rounding onsets: where a flushed entry's
step reads m/eps), `decay_reading.py` (which decay reading, q = (1 − lr·wd)^steps against a box), `step_damping.py`
(per-step eps deficit for reporting), `damped.py` (records each eps use's operand, for a test). None sets a schedule
exponent; together ≈1.1k of the ≈3.5k S lines, and the calculus touches them only through T8 (`signLog`) for the decay
edge (C1 §4).

**How much recurs per case** (CONJECTURE, by reading): a new transform declares ≈17 fields and today usually adds one or
two refusal texts and premises in `schedule`'s branches; a new memory pattern touches the 21 class branches; each new
transient effect on the recurrence has added a reading, a premise and a mask (#670: 8 readings, 7 premises, +800 lines for
one soundness repair whose release effect is "no coefficient changed", as transient_irrelevance RESULT §1 quotes #670's body).

## 2. The calculus definitions

### 2.1 Layer S: the schedule algebra (D_A, with X_A's fixes; all fixes adopted)

- **Carrier.** `Core/Scale.lean`'s max-of-mins over exponent vectors in N-exponents (QUOTED Scale.lean:1-6), extended with
  `min`, negation and rational scaling (today only `max`, `add`, `le`: QUOTED Scale.lean:41, 44, 152; X_A §2.1). Every
  query carries the run cone {w_D ≥ w_B ≥ 0} and, per exposed parameter, {w_B + w_E ≥ 0, w_D + w_E ≥ 0}: `le` decides on
  all rays w ≥ 0 (QUOTED Scale.lean:1-6), so a gap inequality that holds only when steps grow would fail on rays with
  w_B > w_D (CONJECTURE that the shipped valuation queries hit such rays; the ray semantics is QUOTED).
- **Unit grading.** tdeg(x) = x_B + x_D. Exposure is σ_E: B → B+E, D → D+E, a ring homomorphism fixing exactly the
  tdeg-0 elements (PROVED, D_A §1.2): steps D/B, horizon B/D and every (B/D)^p clock are exposure-invariant; A, Δ, the
  token noise and every declared input of nonzero tdeg move. The engine shifts A and Δ only (sde.py:1141-1143).
- **Clocks.** 1 − β_i = c_i N^{p_i(w)}, p_i a linear form; the memory pattern is (p_1 = 0?, p_2 = 0?) **together with**
  `keeps_second_moment` and any manifold override (`Assignment.memory_class_for`, calculus.py:3932-3936). Pattern alone is
  not the class: Lion's second beta is a second tail of one state, not a second moment (X_A §1.3, refutes "class = pattern"
  as a replacement; it stands as a derived default).
- **Valuation.** For f = P/Q ∈ Q(g_1, g_2) on the clocks, `val f` returns (Scale, wall set, sign, flags): the Scale is the
  leading N-exponent off the Newton-fan walls (in N-exponents the dominant term of a sum of small gaps is the **max**; D_A's
  `cap = min` had the orientation wrong, X_A §2.1 PROVED); on a wall the leading coefficient is a polynomial in the user's
  base betas and may vanish (`VanishingLead`, symbolic_betas.py:292-293), so walls are returned, never decided by a
  representative. Flags: all taps ≥ 0, exactness, tail-carries-DC (needed by `_run_clock_carrier` and the Mehler refusal,
  X_A §1.3). `cap(x) = x ∨ H` (truncation at the run), `run(F)`, `sq(F)`, `gain`, `v` are this one operator on a filter
  (`_averaging`, `_run_sum`, `_tail_decay`, `_filter_gain`, `_squared_weight_ratio`; ≈250 lines today).
- **Grades.** A step has grade (a, b, c) in (filtered first moment, root second moment, eps); its scale is ≤ a·F_a + b·F_b +
  c·E, equality being the stated non-cancellation premise (`FILTERED_RMS`). eps placement: E = min_j ⟨g_j, (F_a, F_b)⟩
  over the damped nodes (`_shared_damping`, sde.py:1029-1040), a free generator for a fixed-dominant eps, `Unpinned` when
  open. Grafted needs two filters (scale, readout) and per-node second-moment records (X_A §1.5).
- **Rows.** lr = h − m + Δ, 2m − Γ = h, lr + wd = h + Δ − s, lr_D = γ_D: exact rational rows; inconsistent ⇒ a Farkas
  combination (reuses `Core/Cert.lean`'s exact duals); a free variable ⇒ `Unpinned(γ_D)`.
- **The gate stays a decider.** A table from (readout class, innovations, monotone map, centred response, offset status)
  to {derived, transform-declared, refuse} (sde.py:1321-1373). Without it the algebra over-derives where the engine refuses
  for analytic reasons: SLOW Lion diffusion (sde.py:1306-1307), hybrid NorMuon / AdaMuon (QUOTED tests/test_batch_duration.py:1708-1716), the default quintic Muon (QUOTED test_batch_duration.py:1781-1792; D_A's worked Muon example is a refused case,
  X_A §1.2), negative-tap filters (sde.py:1002-1007).
- **Soundness theorems** (hypotheses in the statements, no axioms): T1 Θ-homomorphism for positive sequences under
  +, ×, q-powers, ∨, ∧ (scope: the pure-algebra claims; the stated transform-response law, filtered noise and step diffusion
  stay stated, QUOTED claims/schedules.py:102-103, 183-188, 261-263); T2 unit change; T3 valuation off walls; T4
  run sums (from `SDE_FILTER_PARTIAL_SUM`, already in Lean); T5 grade pairing as an upper bound; T6 eps trichotomy; T7
  rows + Farkas; T8 exact sign of Π r_i^{q_i} − 1 (the dominance corners, offset condition and decay edge are exact
  arithmetic at the user's constants; they remove no premise, because the premises they guard are power laws between
  corners and, for Lion and Muon, the offset is never checkable: X_A §3).

### 2.2 Layer R: the recurrence (D_B's operator, X_B's packaging)

- **State** per (parameter p, copy c ∈ {representative, earliest, ...}, bracket b ∈ {aligned, unaligned}): the grown order
  x and the history max h. Copies and brackets are indices; "earliest" and "aligned" are not operations (C2 §2 readings 1-2).
- **Step op U** (onset.py:892-905; #670 913-938): u = μ + (max(g, h) − P)·d off damping; with eps and g below it,
  μ + (max(g, ε) − P)·d + min(g − ε, 0)·δ; falling (d < 0): the cap μ + (ε − P)·d, plus (max(g, h) − ε) without matched
  memory. A tropical *rational* function (one min). x' = x ∨ u (grown never falls; PROVED from onset.py:1249).
- **Reductions.** eps_p = min over the reading family R_p (the min of the lower ends where readings are intervals);
  P_p = max(training_p, max over R_p); attained = lo ≡ hi. Falling steps are sized at the training gradient, not at the min
  (X_B T2, QUOTED solve.py(670):3846-3849): a descriptor field `sizedBy`.
- **Staircase class (the decision that matters).** H1 every trained parameter in the cone has degree 0 and damping degree
  ≥ 0 or none (from descriptors); H2 every eps sized and the run bracketed (decided by evaluating the ≤ K+1 staircase
  states); H3 static onset sound (decided by the 625-line static zero analysis in Python, onset.py:126-750, which is **not**
  a shortest-path problem: X_B refutes D_B's H3 certificate); H4 Adam β2 ≥ β1² or β1 = 0 and H5 ε ≤ λ|W| for stepping
  parameters stay premises (QUOTED transient_irrelevance §3). In the class the recurrence **is** the K+1 staircase
  evaluations; every #670 reading except the bracket and copy indices is vacuous there (C2 §6.1).
- **Core ops, not a certificate.** `Scale.min`, `time.step` (U), `time.closed`, `time.eps`, `time.peak` as core calls in the
  Python loop, like `le`, `max`, `add` today (core.py:188-218). This is single source for U (D_B's emitter-plus-finder
  needs U in Python as well: a twin, X_B H-b), and there is no search / check asymmetry to exploit (checking a trajectory
  is iterating it again; X_B H-c). The rule evaluator F stays Python, as does the reading enumeration.
- **Fixed points outside the class.** Integer slopes: for a map max(x, A⊗x ⊕ b) with 0/1 slopes and no positive cycle the
  Kleene iteration closes within N − 1 rounds (standard max-plus, PROVED); that the engine's F is of that form on a given
  graph, so that `round_limit = |tensors| + |trained|` (onset.py:1215) is the exact bound, is CONJECTURE (normalisers give
  negative slopes). Fractional slopes converge only geometrically (PROVED counterexample
  max(x, r x + b)); a Collatz-Wielandt vector certifies the least fixed point when F is globally max-affine on a
  value-monotone cone (D_B T6; proof sound per X_B, hypotheses added). Normalisers break monotonicity; #670's box is the
  mixed-monotone embedding done by probing. Whether slope signs can be read syntactically from the rule language is
  CONJECTURE either way: X_B argues an input can enter one rule with both signs and cancel, so a net-coefficient evaluator
  would be needed; the referee could not confirm X_B's cited instance (Gen.lean:698).

### 2.3 Transients and the two timescales (D_B §5, transient_irrelevance §4)

Decided (L): "alive from step K" (the staircase plus nonzero readings) and "dead at every fixed T" given an invariant box
(D_B T7). Not decided (U): window lengths, logarithmic onset, the step k(n) by which alignment is built
(`TRAINED_ALIGNMENT`, onset.py:62), "windowed vs dead". The numeric log-onset utility (`linearized_logarithmic_onset`,
onset.py:81-125) has no engine caller (QUOTED grep: tests, plants and a `seeded.py` docstring only).

### 2.4 The interface between S and R

The grade vector is shared: step degree a + b is the recurrence slope d, the eps coordinate is the damped branch. The
composition coefficient = width exponent + schedule exponent (parameterization.py:76-82) is exact only if the schedule
factor does not depend on the reading that set the width exponent: min_r(w_r + b) = min_r w_r + b needs b
reading-independent, which the engine states as `ONSET_EPS_SCHEDULE` (QUOTED assumptions.py:941-944; W1 F3). This
separability, plus the cone of §8, is the one premise the time calculus must carry explicitly at the seam.

### 2.5 Warmup and schedules (D_A §2, X_A §3)

The engine has no schedule input in any derivation (D_A §2, by grep; shapes appear only in precision integrals and
AdEMAMix's warmup). CONJECTURE (argument in D_A §2, amended by X_A): with lr_k = η s(k/K), s bounded, N-free, ∫s and ∫s²
positive, every `ScheduleExponents` field at the peak lr is shape-invariant, because the shape reweights drift and
diffusion by bounded factors (a reweighting, not a pure time change). It needs a premise the engine does not state:
`ISO_HORIZON` fixes "relaxation clocks and decay ... in normalised time" for the constant-lr run (QUOTED sde.py:145-154),
and its convergence on the visited states under a schedule s is a new premise, not a consequence. Segment lengths are clocks classified by the existing `GapOrder`;
a warmup of a fixed number of steps is a boundary layer of normalised width → 0 and needs one stated premise (its
transient reaches no coefficient: covered by the staircase theorem only for degree-0 steps with sized eps). Not derivable:
shape optima, whether warmup is needed for stability, γ_D.

## 3. Worked derivations (hand, nothing run; W1, W2, X_A §1)

| case | derived by hand | shipped | in the calculus | verdict |
|---|---|---|---|---|
| Adam eps, Llama, width | eps_p = min over readings of the gradient order: n^−1 for embed, q/k/v/o, gate/up/down and RMSNorm gains; n^0 for the readout; +L^−1 for block parameters (μP gauge) | width rows QUOTED tests/golden/derivation/transformer_heads_qk_glu.txt:632-659 (proxy; the release Llama's derivation is not recorded); the depth factor L^−1 from the depth proxy deep_modern_tied_pos.txt (per W1, not re-checked); path solve.py:3618-3874, calculus.py:1534-1539 | R: K = 1 (no zero-init parameter), two staircase states per bracket; `_damps_nothing` holds by construction (eps is the min of the readings it is compared with); time changes the width exponent only through the min, and for Llama never does | agree; the proxy's shared qk-norm gain (n^−1/2) has no counterpart in the release Llama, whose `F.rms_norm` has no gain (W1 F6, CONJECTURE) |
| Adam eps, Llama, B and D | eps = b = max(A, σ − B/2): B^−1/2 noise-dominated, D^−1/2 mean-dominated; lr = h − A + b = (B/D)^1/2 at γ_D = −1/2; clocks H | sde.py:1029-1040, 1190, 1397 (X_A §1.1 line-by-line) | S: Fa = filt(b, v_1) = −D/2, S = H/2, E = −B/2, m = H/2, Γ = 0, 2m − Γ = H | agree. Complete(d)P's eps ∝ (D/B)^1/2 (QUOTED docs/papers/complete_d_p.md:72, 108, via W1) is eps·η = const; the engine's is eps/√v̂ = const; ratio 1/σ_0 ∝ D^1/2 on the iso-horizon family. A differing assumption, not a bug; the engine emits the paper's eps exactly on the A-fixed, σ ∝ D^1/2 family (W1, PROVED by the formulas) |
| β2 clock under MoE exposure | an expert sees B·a/N examples per step and D·a/N over the run; steps D/B unchanged; a slow β2 window covers the same run fraction in steps and in expert data, so 1 − β2 ∝ B/D, no exposure factor | sde.py:1139-1140: the shift e·(b + t) vanishes on every (B/D)^p clock; `EngineOptimizer.step` skips only parameters whose `grad` is None (QUOTED torch_optim.py:375-377), so a stacked expert tensor with a gradient steps every step (the step clock; that stacked experts always carry a gradient is CONJECTURE) | S: σ_E fixes tdeg-0 elements | agree on the clocks. Caveats: an optimizer that skips steps with no routed token runs an event clock max(B/D, 1/D_exp), outside any unit change (CONJECTURE, the torch skip behaviour is from memory); B·a/N ≥ 1 is never checked (F3); under a batch-summed objective the expert's noise is read in the global batch (F1) |
| first-step norm (hidden W, Adam, step 1) | eps → 0: update = lr·sign(G), betas cancel; ‖ΔW x‖_RMS = lr √n rms(x) √(1 + (2/π)(n − 1)c²), c² = ρ + (1 − ρ)/M for equal backward signals: fresh input CLT (n^1/2), in-batch at M = 1 LLN (n^1, constant √(2/π)); crossover n ≈ (π/2)P_eff | exponent: QUOTED rules.py:368 (max(fi − P_eff/2, fi/2)), calculus.py:1651 (`action_ratio`); constant: step_constants.py `expected_l1` (~768) | R at k = 1 plus the many_tokens_limit sign law; time enters only through eps·√M (the onset; `EPS_DAMPED_ONSET` leaves it open by design) | exponent agrees; the constant agrees only for equal backward signals (random signs give ≈0.17 vs 0.5 at ρ = 1/2, X_A §5 PROVED arithmetic); off the coefficient path (§0.5), so no coefficient is affected |

What the derivations show. All three coefficient chains are compositions of: substitution (σ_E), valuation (clock
orders), min over readings (eps), max of moments (dominance), linear rows (matching), and one additive seam. None needed a
memory-class branch. Each also passed through hand-written cases that the calculus keeps as deciders or premises: W1
lists 13 on the Llama path (the reading-kind enumeration solve.py:3755-3794, `_damps_nothing`, the `EpsilonResponse`
dispatch, the `moment_error` early return, ...).

## 4. Total share

| scope | derived by the calculus | total | share |
|---|---|---|---|
| `schedule` + helpers (logic weight) | ≈45% derived, ≈30% guarded (deciders / premises kept), ≈10% validation, ≈15% would be new behaviour needing proof or a kept refusal | ≈1.3k logic lines | **≈45%** (X_A §8, CONJECTURE) |
| onset / eps machinery, master | in-class recurrence + min / max / closure ≈120-200 lines | ≈1.07k | ≈15% (X_B §5) |
| #670 additions | ≈250-300 of the ≈560 tier-3 lines, *if* the owner drops tier 3 for the class (transient_irrelevance O-g) | +798 | ≈35% |
| first-step constants | 0 (not a coefficient path; kept as tooling by owner decision) | ≈3.4k | out of scope (§0.5) |
| tests | R (test_beta_clocks, test_adam_sde_limit) + recurrence-logic and derivation halves of P; `test_claims_schedules` kept (it checks that the rules compute from their claims) | 21.0k | ≈1-1.5k (5-7%) |

## 5. Prototype spec (for a cloud worker; Lean under `formal/TensorEngine/Core/`, proofs under `Proofs/Core/Time/`)

Build order: R-ops first (small, highest value), then S in three modules. Each module ships with its Python adapter and
deletes what it replaces in the same PR. **No Python twin.** Every new op follows `core.verified(fallback)` (QUOTED
core.py:80-90) with the fallback returning `UNKNOWN` (as `core.le` does, core.py:184-192): without the compiled core the
quantity is refused (`Undetermined("verified core unavailable: <op>")`), never computed by the deleted Python. The
deletions in §7 assume this. Protocol: whitespace tokens through `te_core_call`, op name first, scales in the existing
encoding (QUOTED Core/Api.lean:1-12); new ops listed per module.

1. `Core/Scale.lean` additions. `Scale.min f g := f.flatMap (F ↦ g.map (G ↦ F ++ G))` (the construction
   `exponents.mono_min` performs, per D_B §1.1); `Scale.smul (q : ℚ≥0)`; `Cone := List (Exp × ℚ)` (linear inequalities ⟨c, w⟩ ≥ q on
   axis exponents); `leOn (C : Cone) f g`, `witnessOn`. Theorems: `atOn_min` (= min of `atOn`, on every ray); `leOn_true`
   (true ⇒ f ≤ g on every ray of C), `leOn_false` (false ⇒ the witness ray lies in C and f > g there). Ops: `min f g`,
   `smul q f`, `le-on <cone> f g`, `witness-on <cone> f g`. Python: `core.le`/`witness` gain an optional cone;
   `exponents.mono_min` calls the core. (≈120 exec, ≈300 proof.)
2. `Core/Time/Step.lean`.
   - Types: `StepDesc := {degree : ℚ, damped : Option ℚ, matched : Bool, sizedBy : SizedBy (min | training),
     stepping : Bool}` (from `noise_powers`, `below_damping_degree`, `matched_memory`, onset.py:892-916 and #670);
     `Key := (param : String) × (copy : Nat) × (bracket : Bool)`; `Reading := {key, step : Nat, label : String,
     lo : Option Scale, hi : Option Scale}`; `State := Key → Option Scale` (grown order; `none` = not moved).
   - Functions: `stepOrder (d) (mu P : Scale) (g h eps : Option Scale) : Option Scale` (U of §2.2, every branch incl.
     `stepping` ⇒ mu after its static onset); `round (descs) (mu P eps) (x : State) (g : Key → Option Scale) : State`
     (x' = x ∨ U, onset.py:1249); `epsOf : List Reading → Option Scale` (min of `lo`, `none` if any reading is `none`,
     QUOTED rule solve.py:3800-3830); `peakOf`; `overstep (mu) (x) : List Key` (the `Overstep` test, onset.py:1251-1257);
     `closed (x x' : State) : Bool` over the **full** state (grown, history, attained: fixes F4's omission);
     `staircaseClass (descs) (onsets : Key → Option Nat) (readings : List Reading) (eps : Key → Option Scale) : Bool`,
     which decides H1 from `descs` and **H2 itself** (every eps sized and ≤ every listed staircase reading, by `le`; the run
     bracketed = both brackets' readings present for k ≤ K+1), so H2 is not a Python-supplied Bool.
   - Inputs the core cannot check, listed in the reply's `decided` field like `Cert` (QUOTED Cert.lean:27-31): the static
     onsets (H3, the 625-line zero analysis), the readings' values (F), and completeness of the reading family.
   - Theorems: `stepOrder_mono` (nondecreasing in g and h for every descriptor whose falling branch is capped);
     `staircase_collapse`: for any function F from states to readings (no property of F used), if `staircaseClass` is true
     then the trajectory of `round` from the zero state equals the static staircase σ_0..σ_K, every step's update equals mu
     from its onset on, `overstep` is empty, and the damped and undamped runs coincide (transient_irrelevance Thm A,
     PROVED there by induction on k; H4 and H5 stay premise ids in the reply); `eps_direction` (min over a superset is ≤,
     Cor A1).
   - Ops: `time.step`, `time.round`, `time.eps`, `time.peak`, `time.closed`, `time.class`. Python: `_step_order`,
     `_eps_at`'s comparison, `_damps_nothing` and the convergence test call the core; in the class `_recurrence` stops
     after the K+1 staircase states. (≈300 exec, ≈800 proof.)
3. `Core/Time/Units.lean`: `tdeg : Exp → ℚ`; `unitShift (E : Exp) : Scale → Scale` (each monomial x ↦ x + tdeg(x)·E);
   `signLog : List (ℚ>0 × ℚ) → Sign` (sign of Π r_i^{q_i} − 1 by raising to the common denominator and comparing integers).
   Theorems: T1 scoped to +, ×, q-powers, ∨, ∧ of positive sequences; T2 (`unitShift` commutes with max, add, min, smul;
   fixes exactly tdeg-0 monomials; order-preserving on cones where B + E, D + E ≥ 0); T8 (`signLog` exact). Ops
   `unit-shift`, `sign-log`. Python: every exposure reader (`schedule`, `precision/range.py:231`, `compounding.py:338`)
   calls one helper over the core (this is F1's fix made structural), `_dominant`'s corner loop calls `sign-log`, and
   `certified.sign_of_log` is deleted, not kept beside it. (≈250 exec, ≈700 proof.)
4. `Core/Time/Gaps.lean`: `Gaps := {num den : Poly ℚ [g1, g2]}` (exact); `Clocks := (Exp × ℚ>0) × (Exp × ℚ>0)` (exponent
   form p_i and base gap c_i); `Wall := {ray : Cone, face : Poly ℚ [c1, c2]}` (a ray set where two monomials tie, with the
   leading coefficient as a polynomial in the base gaps); `Flags := {tapsNonneg : Option Bool, exact : Bool,
   tailCarriesDC : Bool}`; `val : Gaps → Clocks → Except Refusal (Scale × List Wall × Sign × Flags)`; `run`, `sq`,
   `gain`, `v` on a `Filter := {taps : List Gaps, tails : List (Gaps × Gaps), corrected : Bool}`. Bernstein certificate:
   `bernsteinSign (p : Poly) (box : Box ℚ) : Option Sign` returns `some s` only if every Bernstein coefficient of p on the
   box has sign s; theorem `bernsteinSign_sound`: `some s` ⇒ p has sign s on the whole box. Theorems T3 (off walls: f(g(t))
   = L t^{ord}(1 + o(1)), sign L from the faces) and T4 (run sums, from `SDE_FILTER_PARTIAL_SUM`). Ops `gap-val`,
   `filter-gain`, `filter-v`. Python: `symbolic_betas.lead` and the helpers become adapters; on a wall the engine reads
   the face at the user's base betas (as `_power_cells` does today) or refuses. (≈600 exec, ≈1.8k proof.)
5. `Core/Time/Program.lean`: grade pairing (T5, an upper bound), eps trichotomy (T6), rows + Farkas (T7, reusing
   `Cert.lean`'s exact duals), and the gate as an executable table (readout class, innovations, monotone map, centred
   response, offset status) → {derived, transform-declared, refuse} whose outcomes carry premise ids. Python: `schedule`
   becomes ≈120 lines of marshalling plus the premise text table. (≈450 exec, ≈1k proof.)

A cloud worker can start modules 1-2 from this text; modules 3-5 need a design pass on the descriptor marshalling (which
`Transform` fields map to `Filter`, `StepDesc`, the gate row) before coding.

Replaces: the 21 class branches, ≈5 validation copies, 3 exposure copies, `_averaging`, `_run_sum`, `_tail_decay`,
`_filter_gain`, `_squared_weight_ratio`, `_leading`, `_tail_moves`, `_power_cells`, `_shared_damping`, `_readout_response`,
the in-class `_recurrence` body and `_damps_nothing`'s second run; tests per §7. Does not replace: F (`solve.state`), the
reading enumeration, the static zero analysis, the premise texts, the response certificates, `Orders` as a report container
(its consumers: `alignment_params`, `gradient_rests`, `compounding`, `validate.first_step*`, `tp/compare`; X_B §5).

## 6. Engine findings (none executed; "confirmed" = re-read in the code by an adversary or the lead)

| # | finding | evidence | effect |
|---|---|---|---|
| F1 | Under a batch-summed objective an MoE expert's token noise is read in the global batch: `_summed` adds global B to `mean_gradient` and `token_noise`, then `schedule` shifts only `mean_gradient` and `displacement` by the exposure, so noise_b = σ + B/2 − e/2 instead of σ + (B+e)/2; 2(A − noise_b) = H + 2e ≠ H, so the iso-horizon family is refused. Shifting `token_noise` by e·tdeg (tdeg = tdeg(σ) + 1 after `_summed`) restores 2(A − noise_b) = H. The `_summed` docstring ("an expert has no iso-horizon family then") states the artefact as its own rationale; no theory result says it. Two further readers of the exposed moments (`precision/range.py:231`, `compounding.py:338`) call `moments(batch=B+e, tokens=D+e)` without `_summed` and without the A shift, so the three readers read one expert's moments three ways | sde.py:171-174, 1141-1143, 503-504; range.py:226-233; compounding.py:333-340 (lead and referee re-derived: PROVED algebra; effects unexecuted) | false refusal (lr, eps, wd Undetermined) for every routed expert under a batch-summed objective (completeness, not soundness); the range rows and rounding onsets may read a different dominance regime than the schedule (CONJECTURE) |
| F2 | First-step constants are off the coefficient path: `step_constants()` (step_constants.py:1548), `StepConstants`, `group_constants`, 32 `first_step` hooks (1,085 lines), `step_correlation.py` (208) have no engine caller; `linearized_logarithmic_onset` (onset.py:81-125) likewise (tests, plants, one docstring) | grep (lead and referee re-checked); C3 §1 | none on coefficients. Kept by owner decision as conversion / validation tooling (docs/cloud_leads/18.md:19-21, 134.md:12); recorded so that a coefficient calculus does not count them. `first_step_probe` / `first_step_reads_counts` are a different, validation-path family |
| F3 | The schedule attaches no premise on the expert's exposed count: `parameter_schedules` reads `Exposure` (B·a/N per step, D·a/N per run) and applies the SDE normal approximation without stating that the count is large. The condition exists elsewhere: `LIMITING_MEMBER_TAIL` (c = P k/N ≥ (2/δ²) ln(N T/η), for eps operands) and `ROUTED_SELECTION`, with `route.selection_crossovers` crossing change rows where c falls | sde.py:99-133, 1135-1146; assumptions.py:1618-1623, 1626-1634; route.py:902-923 | narrow gap: the SDE schedule's own premise list lacks the count condition that the eps and change rows already carry (X_A E2 confirmed; referee narrowed) |
| F4 | #670: the convergence test compares only `grown`/`early`, not `history`, `history_upper`, `attained`; the last `upper` marks may lag one round | onset.py(670):1465 | possible attainment over-claim in `first()` / `EpsReading.upper` (CONJECTURE; X_B: direction conservative for the coefficient) |
| F5 | #670: `_damps_nothing` compares eps with readings that may be upper bounds only; it can certify "nothing damps" where the true gradient sits below eps | onset.py:917-935 (master), 977-994 (#670), which never reads `Orders.upper` | orders reported to `alignment_params`, `gradient_rests`, `compounding` are the undamped ones (CONJECTURE, X_B confirmed mechanism) |
| F6 | #670: the interval (box) read runs in the aligned bracket only; the unaligned bracket, which `peak_gradients` also maxes over, reads falling inputs at their upper order | onset.py(670):1325-1326; the engine's own note solve.py:3964 | a corner over-step visible only unaligned can be missed for the SGD peak (CONJECTURE) |
| F7 | #670: `_boxed` validates the corner lemma by one centre probe; off-centre concave maxima pass (min(2x, 3 − 2x) on [0, 1]) | solve.py(670):10195-10210 | covered by the stated `BOX_CORNER_PEAK`, so the premise is load-bearing; no shipped rule found to hit it (X_B §4) |
| F8 | #670: `_corners` enumerates 2^#free corners where the sign split needs 2^#mixed | solve.py(670) `_corners` | cost only |
| F9 | A normalising manifold forces FIXED memory (`memory_class_for`) while `memory_clocks_for` returns the declared clocks, so a declared clock pair fails at sde.py:1127-1129 with a misleading message | calculus.py:3932-3940 | wrong refusal text; also a counterexample to "class = clock pattern" |
| F10 | `Rotated.execute` computes and discards the second-moment bias correction and adds eps to the uncorrected L, R, while declaring `second_moment_bias_corrected = True`; `Kronecker` divides by it | calculus.py:3061, 3067-3069, 2867 vs 2769-2776 | constant-level (1/(1 − β^t), live across the run at p = 1); descriptor / execution mismatch |
| F11 | `matched_horizon` parses its own `Undetermined` message; `momentum_filter_tau` is test-only | sde.py:239-244, 599-604 | a rewording silently changes a reference value (tests/references.py:15, 343-348) |
| F12 | eps is Undetermined whenever any lr-side or first-moment refusal fires, though eps = b reads only the root second moment | sde.py:1146-1147, 1238-1246 | by design per the eps premise text (sde.py:215-217); a policy question, not a bug |
| F13 | `peak_gradients`: termination within `rounds` and leastness not shown | onset.py:1098-1121 (docstring: "open, P59 Q5") | known; refusal, not unsoundness |
| — | refuted: C1's "`moment_error` overwritten at sde.py:1197, 1220" is the documented precedence (QUOTED sde.py:1148-1149: off the family that reason wins; the user's explicit statements win) | referee | |
| — | refuted: D_A's "HYBRID read as FIXED" (hybrid drift reads a, its RMS the clock; QUOTED test_batch_duration.py:1061-1063); D_A's "decay clock inconsistent" (the two factors compose additively by construction) | X_A §4 | |
| — | weak: C4's "MOVING_BETA_STEP_BOUND recorded DERIVED from a Python-checked mirror": within a run the betas are constant, where `adamDirS` = `adamDir`, tied to `Ops.adamUpdate` by a differential test (QUOTED claims/update_actions.py:162-166) | lead | the per-step-beta generality is unused |

## 7. Staged build plan (each stage deletes in the same change)

| stage | content | Lean exec / proof | Python − / + | deletes (tests) | value |
|---|---|---|---|---|---|
| 0 | F1 (one exposure helper for all three readers, token noise shifted under `_summed`), F3 (attach the count premise to the schedule), F9, F11; dedupe 5 validation copies | 0 / 0 | −120 / +40 | none | one false refusal class removed; one unstated premise attached |
| 1 | §5.1 + §5.2: core `Scale.min` / cones, `time.*` ops, staircase class check with H2 decided in the core, `staircase_collapse` in Lean; F4's closure over the full state | 420 / 1,100 | ≈ −40 / +80 on master (in the class the loop already stops at K+1; the gain is single source and a proof, not lines) | recurrence-logic assertions of test_eps_damped_onset, test_gradient_peak, test_onset_step_breakit (≈300; X_B: most of these test F, which stays) | the release class's onset decided in the core and proved |
| 1b | owner decision (transient_irrelevance O-g), after #670 merges: drop #670's tier-3 machinery inside the class, keep it (or Thm B's box) outside | 0 | −250 to −300 of #670 | test_interval_upper's in-class cases | #670's premises stop attaching to 37/39, 81/83, 58/60 parameters |
| 2 | §5.3 Units (`certified.sign_of_log` deleted in the same change) | 250 / 700 | −100 / +50 | dominance / offset arithmetic in test_batch_duration (≈250) | exposure is one op |
| 3 | §5.4 Gaps | 600 / 1,800 | −310 / +100 | test_beta_clocks (138, R), test_symbolic_betas (≈150), clock / memory parts of test_batch_duration (≈400); plants `_memory_error`, `_run_clock_carrier` go only if their checks become core-proved (fixtures in test_batch_duration stay) | OFF_HORIZON clocks and Newton walls decided with witnesses |
| 4 | §5.5 Program | 450 / 1,000 | −400 / +120 | test_adam_sde_limit (28, R), ≈500 of test_batch_duration, ≈100 test_duration_exponent; `test_claims_schedules` stays (rule-computes-from-claim) | `schedule`'s dispatch gone; premises attached by instruction |
| **total** | | **≈1.7k / ≈4.6k** | **≈ −1.2k / +0.4k with 1b; ≈ −0.95k / +0.4k without** | **≈1-1.5k** | |

Gate: stage 1 on the three release models' derivations ("derived = shipped" on their existing derivation goldens; the
release Llama's derivation is not recorded in the repo, so the gate needs one read-only derivation of it in a cloud
sandbox, transient_irrelevance §7 O-a; no golden is generated) before stages 2-4. Stages 2-4 rest on the CONJECTURED ≈45%
share and should be re-estimated after stage 2. Intentional behaviour changes (reviewed golden updates): F1 un-refuses
summed-objective experts; stage 3 un-refuses OFF_HORIZON clocks; stage 1b removes premises from release-model parameters.
Without the compiled core every new op refuses (§5), never silently computes.

## 8. Obstructions (candid)

1. **F stays Python.** The time calculus proves the arithmetic above the rule evaluator, never the gradient reading at a
   state; X_B: ≥ 75% of the onset path's soundness-critical lines and all of the content producing a reading stay. A
   certificate over Python-decided readings certifies the Python's own numbers against the Python's own recurrence.
2. **Analytic premises are not algebra.** `ISO_HORIZON` (SDE convergence on the visited states), the Gaussian-innovation
   response and susceptibility laws, the moving-beta step bound, centring, the offset condition's sufficiency, and the
   readout certificates stay stated or decided by their own theorems; the algebra only selects and guards them.
3. **Cancellation.** Θ-algebra cannot see differences of equal orders: bias correction is sound at t ≈ K through the cap
   but not uniform over the run (the bias-corrected squared-weight ratio ≈ 1/t; what is needed is integrability in
   normalised time, an `ISO_HORIZON`-side premise; X_A §2.2); exponents can depend on base constants (MARS-Lion's weight
   sign flips between base betas, QUOTED tests/test_batch_duration.py:1655-1658); walls are returned, not decided.
4. **Non-monotone F.** Normalisers break monotonicity; least fixed points outside the class need max-affine F on a
   value-monotone cone; slope signs are not syntactic. The SGD peak's leastness stays open (P59 Q5).
5. **The wall: k/n and T/n.** Every engine coefficient is the iterated limit (n first, then the SDE in t = k/K: QUOTED
   sde.py:522-523, "P_noise / B is fixed along the scaled axes (not derived along width and depth)"). A calculus can carry
   each premise's cone of validity as data, `Stated(text, cone)` with the cone linear inequalities in (w_n, w_K, w_B, w_D, w_T),
   and decide by `leOn` whether a ray lies inside, outside or on the critical boundary, with a witness ray. It cannot
   produce the cone: existence of θ > 0 with validity on {w_K ≤ θ w_n} is a joint-limit theorem per architecture and
   optimizer (Sakai-Imaizumi's T = o(√n) for GD on shallow nets, where T counts GD steps, QUOTED
   docs/papers/shallow_horizons.md:13, 72; the Adam random walk c√(k/n), many_tokens_limit §0.6). The cone must also include
   tokens per step against width (the sign-law crossover n ≈ (π/2)P_eff, W2) and the S/R separability of §2.4. On the user's
   finite grid (n ∈ [256, 2048], k = 512, T = 1024, which straddle k/n = 1 and T/n = 1) the honest output is "critical
   boundary: constants decide", an (L)-not-(U) statement in compute_not_prove's sense. Sequence length T ≳ n (attention over
   T positions) is a separate uncovered axis (many_tokens_limit §3 PB G6), not a time-axis question.
6. **Transient windows.** Window lengths, log onsets and k(n) are (U); only alive / dead at fixed T is (L).
7. **Event clocks.** If an optimizer skips steps with no gradient, an expert's clocks run on events, max(B/D, 1/D_exp):
   outside a unit change.
8. **Faithfulness.** The descriptor-to-executed-step tie (`grades`, filters vs `execute`) stays a differential test; F10
   shows a descriptor that disagrees with its execution.

## 9. Referee verdict

Cold referee (`R_referee.md`; read only CLAUDE.md, BRIEF.md, the draft, the code and the precedents, never the designers'
files): **ACCEPT WITH FIXES.** It reproduced every count it checked (21 class branches 15/3/3, 19 `.exponent` calls,
33 `Stated(` in sde.py, 32 hooks, Schedules 1,374 Lean lines, #670 +798/−160), spot-checked 30 citations (23 OK, 4 wrong,
3 imprecise), re-derived F1 by hand (CONFIRMED, and found the two further exposure readers now in F1), confirmed F2 with
two caveats and F4-F11 by reading, partly refuted F3 and refuted the old F12. Its judgement: the two-layer structure is
supported by the code, but layer R is one theorem plus four ops rather than a calculus, stages 3-4 rest on conjectured
shares, and the draft is a sound basis for stages 0 and 1 only.

All seven MUST-FIX items are applied: (1) the core-unavailable fallback is a refusal, not the deleted Python (§5, §7);
(2) F2 cites the owner's keep decision and excludes the `first_step_probe` family (§0.5, F2); (3) F3 restated as the
narrow gap with the existing premises cited; (4) F1 carries the three-reader inconsistency and treats the `_summed`
docstring as the artefact's rationale; (5) downgraded to CONJECTURE: the class-branch redundancy (§0.2), the Bellman-Ford
exactness for the engine's F (§2.2), schedule-shape invariance (§2.5), the off-cone `le` failures (§2.1); F12 moved to
refuted; (6) §5 now gives the state, round, closure over the full state, H2 decided in the core, the decided-input list,
the `Gaps` / `Wall` / `Flags` types, the Bernstein statement and the protocol ops, and says that modules 3-5 need a
marshalling design pass; (7) the wrong cites are corrected (ROUTED_SELECTION 1618-1623, the depth factor's source,
Gen.lean:698 demoted to CONJECTURE, torch_optim.py:375-377 reworded, exact #670 lines, swarm-file QUOTED labels removed).
SHOULD-FIX items applied: what `compounding` / `decay_reading` / `step_damping` / `damped` derive (§1); the three
uncounted Lean families (§1); one set of totals (§0.4 = §7); "single source" narrowed to the deciders (§0.3);
`certified.sign_of_log` deleted with `signLog` (§5.3, stage 2); stage 1's master deletion near zero (§7);
`test_claims_schedules` kept (§4, §7); the release-Llama gate worded as a read-only derivation, no golden generated (§7).
Not applied: none.

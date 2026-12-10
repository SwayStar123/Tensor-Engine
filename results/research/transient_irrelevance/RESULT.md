# Transient irrelevance: RESULT

Question: is there a higher-level fact that makes most of the onset / transient machinery unnecessary? That machinery is
`onset.py`'s order recurrence, PR #670, P448/P450/P452, spec v3 tasks 3, 5, 6 and 7, and §C O13–O19.

Sources (all in this directory): audits `A1_code_audit.md`, `A2_golden_audit.md`; break-it `B1_break_monotone.md`,
`B2_break_transfer.md`; provers `P1a_box_theorem.md`, `P1b_relevance_theorem.md` (independent),
`P2a_transfer_theorem.md`, `P2b_transfer_independent.md` (independent); adversarial referee `R_adv.md` (wins over the
provers); cold referee `R_cold.md`.

Nothing was run, and every claim is by hand. One process slip: P2a started an empty `python` heredoc with no code and no
output. "Master" means b544cda399; "#670" means `origin/cl-p448-interval-upper`.

## 0. Answer in one paragraph

**Yes, for soundness of coefficients and refusals, on a class we expect (not yet verified) to hold the release models.**
The higher-level fact is the *staircase collapse* (§3), proved by two independent provers and confirmed with corrections
by both referees. It is close to definitional in the engine's own model.

Take a derivation in which:
- every trained parameter has gradient degree 0 (Adam, sign, Lion, Muon),
- every ε is sized, and
- the recurrence is bracketed.

Then every parameter moves at exactly its steady order from its static onset step on. The order recurrence is exactly
≤ K+1 rule evaluations at statically known states. There is no Overstep, ε is the minimum of the readings at those
states, and no other transient fact reaches a coefficient or a refusal.

Outside that class (SGD-like steps of degree d > 0, falling steps, unsized ε), transients do decide coefficients. They do
so only through **extremes**: an SGD peak (a max), an ε (a min) and a falling step's booleans. A sized coefficient can only
be **lowered** relative to steady-only sizing.

On transfer (§4), under strong stability (S_T) and generic constants, the fixed-T width limit depends on transients only
through which directions are alive and through randomness. "Alive" is a Boolean closure: alive from a finite step, or
dead at every fixed T. Deficit sizes and onset windows change only rates, except where a normaliser divisor meets a damped
numerator. No step-independent lr, multiplier or wd exponent revives a dead direction. Init is data, not a repair. ε is
the only exponent freedom, and that ε claim (Prop M) is a CONJECTURE for divisors and falling steps. Existence for the
engine's ε-at-minimum Adam, sign and Lion rests on a SKETCH, because they lie outside the literal Master Theorem.

Hence:
- K_S, onset windows, ν masses and most of the onset open problems are **not needed for a sound coefficient or refusal**.
  At most they tighten ε or an SGD lr upward (Cor. A2). Otherwise they report attainment.
- The exceptions are spec task 3b's soundness repair (it lowers ε where a reading over-reads) and the pieces other kept
  work depends on (§6).
- What stays is a small set (§7).
- Before any deletion, one read-only cloud dump must establish that the release models are in the class (§7 O-a).

## 1. Audit: what reads transients today (A1, A2, R_adv C6)

Only three paths that use the order recurrence (`onset.orders` → `_recurrence`) change a coefficient or a refusal:

| Path | File:function | What it extracts | Class |
|---|---|---|---|
| ε sizing | `solve.labelled_eps_readings` / `eps_readings` / `size_eps` | `mono_min` over steady readings at both gradient scales, layer and slice readings, and **every step of both brackets** | coefficient ε |
| SGD-type lr (and wd through it) | `onset.peak_gradients`, `solve._peak_sized_steps` | the max over steps that over-step; lr = mu − step(P); wd = 2·ratio − lr | coefficient lr, wd |
| refusals | `Overstep`, `_peak_holds_damped`, "recurrence refused", #670's `BoxDiverges` and unmatched falling step | a step's update above mu; a refused state | unsettled / refusal |

Everything else is reporting: `TRAINED_ALIGNMENT`, `REFUSED_RECURRENCE`, `PEAK_STEP_ONSET`, `alignment_params`,
`gradient_rests`, `compounding`, precision range rows, `readings.step_one_orders`, `validate.first_step*`,
`bounds._unbuilt`, `tp/compare` and `ONSET_EPS_SCHEDULE`. The static structural-zero analysis (`onset.onset`,
`zero_at_init`, `invariances`, `gradient_reach`, `DegenerateInit`) needs no width orders. `orders()` calls
`peak_gradients`, so a peak refusal reaches every caller.

Spec v3: by their own text, tasks 3a, 5 (items 1–8), 6a, 6b and 7 are reporting (class S). Corollary A2 adds that K_S
and windows *could* tighten ε or an SGD lr upward, never in the unsound direction. 3b is class C (ε). One premise path
also exists: `alignment_params` covers the coupled-L2 decay case. Every task's "Release models"
line reads "no coefficient moves" or "no exponent moves". #670's body says the same: "no coefficient changed (sigma, mu,
eps, peak and gradient are all identical)".

**Numbers** (A2; zoo = 27 grid graphs × 5 optimizers, 185 sections in `tests/golden/derivation`):

| Mechanism | Zoo rows | Set strictly by a mid-run step (beyond both steady readings) |
|---|---|---|
| ε below the trained gradient (`EPS_BELOW_TRAINED_GRADIENT`) | 88 sections (adam, muon, hyperp, ngpt: 22 each; sgd 0); 63 Adam rows by exponent (muon/hyperp/ngpt per-row counts not made) | **none shown by the text**; 12 attention rows hand-derived as the init-scale steady min; 51 undecided, of which 5 are likely candidates (attnres zero-init `read_*`) |
| `EPS_DAMPED_ONSET` | 8 sections (`readout_stack*`, non-SGD) | 0: the init-scale reading does not settle (`tests/test_first_step_changes.py:116`); not transient |
| SGD peak above the training gradient | 10 lr rows in 2 sections (`readout_stack_final_norm`, `attnres` depth_half) | 1 hand-derived (`mid.up`, whose init gradient is exactly 0 because `mid.down` starts at 0); 4 are init-state peaks; 5 undecided |
| Overstep, recurrence refused, `DegenerateInit` | 0 | 0 |
| Falling steps | 0 (no degree < 0 optimizer in the grid) | 0 |

**Release models** (dense Llama, DeepSeek-V4.1-Flash, Kimi K3; AdamW and Muon, all degree 0): **UNKNOWN by count.** Their
derivations are not recorded in the repo. The `EpsReading` labels (`scale`, `step`, `bracket`, `slice`, `earliest`)
already exist, so one read-only dump of the three derivations would settle it (§7).

By §3 they are in the collapse class only where every ε is sized and the run is bracketed, and that is **not
established**. On the DeepSeek-V4.1 and Kimi K3 depth stacks, #670 falls back to reading falling inputs at their upper order
(`NORMALISER_ATTAINED`; A2 204-209, #670 body). Replacing that by staircase readings could lower ε there: a coefficient
change to diff, not a pure deletion. K3's depth stack is also the spec's candidate for a "dead at fixed T" direction.

## 2. Verdicts

| Candidate | Verdict |
|---|---|
| (1) monotone onset | **True at the parameter level for degree 0** under (H1)–(H5) of §3: update = mu from onset, so no Overstep. Also true for falling steps with matched memory and ε at the sizing gradient, but only as update ≤ mu (partial growth). **False** at the output, forward and gradient levels in general (B1 C2: a mixed corner), **false** for SGD (C2) and for unmatched falling steps (C1). The claim's ε hypothesis has the wrong direction for d < 0 (C3). So transient analysis is only reporting **for degree-0 cones**; for SGD and falling steps it is a coefficient decision. |
| (2) transients irrelevant to transfer | **False as stated, true in a precise form** (§4). Existence at fixed T needs no non-absorbed over-step at any k ≤ T, which §3 guarantees in the degree-0 class. The limit's *identity* depends on transients through the alive set and randomness. Deficit values and windows only change rates. A dead direction is a property of (architecture, init, optimizer class); no admissible coefficient fixes it. |
| (3) a small decidable class | **True.** The transient-relevant class is a derivation containing (a) a d > 0 step, (b) a falling step (any memory; unmatched ones can also over-step), (c) an unsized ε or an unbracketed run, or (d) Adam with β₂ < β₁². (a), (b) and (d) are decided statically from the descriptor, `matched_memory`, betas and graph reachability. (c) needs the K+1 static evaluations. Outside the class only the staircase minimum enters a coefficient. |

## 3. Theorem A (staircase collapse) and corollaries

**Setting.** Engine exponent model, per recurrence (main graph; split graph for slice readings). τ_q = `on.moved[q]` (static
onset; `stepping` q can move before its gradient); K = `last` (max of update, grad, change onsets). Staircase state σ_k
(k = 0..K): q at steady growth if τ_q ≤ k, else init; shares dead for gradient onset > k (`built_by(k)`); coherence
TRAINING for k ≥ 2 in the aligned bracket, INIT in the lower one.

**Hypotheses.** The cone of p is the trained parameters that can change a coordinate p's gradient reads.
- (H1) [N] Every trained q in the cone of p has noise degree 0 with `below_damping_degree` ≥ 0 or None.
  - Witness: B1 C2 (SGD).
  - The `Grafted` sign is unchecked (A1).
  - Falling steps (d < 0) are **not** in the class, even with matched memory (#670 only). With `eps_at ≤ g`, `_step_order`
    gives mu + (g − sized)·d, which is ≤ mu and strictly below it where g exceeds the sizing gradient. So they never
    over-step, but they grow partially, and downstream states leave the staircase.
  - A falling step's ε is read in the undamped run too, so its sizing is a self-consistency check, not a pre-sizing
    (R_cold). Witnesses for falling steps' own hypotheses: C1 (Shampoo with `every = 10`, or β₂ = 0 < β₁) and C3.
- (H2) [N] Every ε of the derivation is sized and the run is bracketed: no reading is refused, exactly zero, or cut. Then
  ε ≤ every reading of the undamped run.
  - Witnesses: A2's 8 `readout_stack*` sections.
  - One failure unsizes every ε that `size_eps` returns, so the hypothesis is per derivation, not per cone.
- (H3) [S] Static onset sound (Z). (H4) [N run-long] Adam β₂ ≥ β₁² or β₁ = 0 (witness C4, (0.9, 0.5): n^{0.70} excess
  over ~ln n steps; a constant at fixed k). (H5) [N] a `stepping` parameter has ε ≤ λ|W| (only `ZERO_PRODUCTS` states it).

**Claim** (P1a Thm 1, P1b Thm 2, R_adv C1).
1. In each bracket the recurrence state after step k is σ_k, and every `Orders` field at step k is a rule evaluation at
   σ_{k−1}.
2. Each q in the cone has update order exactly mu_q from τ_q on: no Overstep, and the run converges at K+1.
3. ε_p is the minimum of p's readings over at most 2(K+1) staircase states plus the steady and layer readings, and it is
   attained.
4. The damped recurrence equals the undamped one (`_damps_nothing`).

At an n^{−½} (CLT-small) first gradient, update = mu still holds in the engine's arithmetic. The randomness that causes
belongs to §4 (class B), not to an order failure.

**Proof idea.** Induction on k. ε is sized from the undamped run (`orders(damping=False)`), where `_eps_at` is None for
every step of degree ≥ 0. So sizing reads no ε, and it is not circular.

If θ_{k−1} = σ_{k−1}, the step-k reading is one ε was sized from, so ε ≤ g. `_step_order` then returns
mu + (g − sized)·0 = mu, the `stepping` branch also sets mu, and θ_k = σ_k. `_damps_nothing` then certifies that the damped
run equals the undamped one. Keep that check even when its second run goes.

This is a theorem about the engine's exponent model. Its soundness for real training also rests on (H4), (H5) and the
`Grafted` sign, which the engine does not check today.

**What it removes.** For such p there is no reachability problem, no corner reading, no `BoxDiverges` and no
`NORMALISER_INPUT` corner premise for sizing. B1's C2 corner is simply σ_1 (U moved, W_r still at init). #670 computes
box corners at every step even here, which is not the staircase (R_adv).

**Corollary A1 (direction; P1b Thm 5, R_adv C3).** A sized ε and an SGD lr are ≤ their (hypothetical) steady-only values;
wd = 2·ratio − lr in both radius modes, so lr·wd is transient-free. The only transient *raise* is the unsized-ε fallback
to the training gradient, and it is group-wide.

**Corollary A2 (planned work; P1b Thm 8, R_adv C4).** K_S and windows only prune staircase states: they can raise ε (at
most to E1, the other-scale steady reading, which stays in the min) or an SGD lr toward steady, never lower anything, so
they are never needed for soundness. Task 3b instead lowers ε where a reading over-reads (falling cap, CLT-cancellation
zero variance, ties): a **soundness repair**, today only stated (`EPS_DAMPED_ONSET`).

**Theorem B (the transient-relevant class; P1a Thm 2, P1b Thms 3, 4, 6, 7).** The class covers degree > 0 steps, falling
steps (with or without matched memory) and unsized ε. Outside (H1) and (H2) the coefficient still
depends on transients only through one extreme per parameter: ε's minimum, the SGD peak's maximum, or a falling step's
two booleans. The box [init, steady] over mixed corners is a **sound, recurrence-free** enclosure, but it is not exact.
- Witness G1: a norm whose numerator and divisor feeders share an onset. The chain min/max is n^{−1}; the box gives
  n^{−3/2} and n^{−½}, so the box is off by n^{½} (P1b).
- An abstract reachability gap of ½ exists, but no real graph is known (P1a).
- The box is exact when the gradient rule has no coordinate of both signs and max τ(rising) < min τ(falling) (P1b Thm 4).
- SGD with only rising coordinates: P = training gradient exactly. Only falling coordinates with f_p = 1: P = max(init
  reading, training).
- Partial upstream SGD growth (f_p > 1) needs the recurrence (tier 3).

## 4. Theorem C (transfer; P2a, P2b, corrected by R_adv C5)

**Hypotheses.**
- (H_MT) The Master Theorem's hypotheses as quoted in P2a/P2b (TP4b.tex:200, 1066, 1380, 1422, 1490–1493): pseudo-Lipschitz
  maps, Gaussian init, fixed T, L and batch.
- (S_T) Strong stability: every n-power at every step ≤ T is ≤ 0, with no normaliser absorbing an over-step.
- (G) Generic base constants.

**Results.**
- **(E) Existence.** Under (S_T) the fixed-T loss has a width limit (each n^{−d} is an initial scalar → 0). Conversely a
  non-absorbed SGD-type over-step at k ≤ T breaks it; the absorbed case (C2's RMSNorm) is a CONJECTURE. **Scope gap:**
  ε-at-minimum Adam (argument unbounded at steady steps), sign, Lion, relu′, top-k are outside the literal Master Theorem:
  a SKETCH (P2a Lemma E, no-atom) or in law only.
- **(N) Identity.**
  - Within (S_T), the limit depends on transient orders only through:
    - the alive closure S (P2b Thm 1, "finite or never"). Every direction is alive from a finite step K ≤ |state|,
      independent of n, or dead at every fixed T. "Alive" is defined on the state's closure, not on the per-step update
      flag (batch cycling), and needs (G).
    - randomness (class B: CLT-decided signs, ties, selection).
  - Deficit values change only rates. One exception: a normaliser divisor combined with a damped numerator, where deficits
    enter the limit (R_adv).
  - A width-growing onset window (ln n, or n^σ ln n: RES Thm O12.2) occurs **exactly** at dead directions. A
    three-valued flag is therefore the whole limit-relevant content of a window: attained at a finite step / dead /
    unknown.
  - `Orders.first` = None is not that flag as coded: it also returns None for a cut, not-converged run.
- **(T2) No repair by coefficients.** Admissible = step-independent exponents keeping the steady update maximal and
  stable. The steady step exponent is unique, so ε is the only freedom; the alive set is monotone in ε (Prop M, CONJECTURE
  for divisors and falling steps), and the engine's both-bracket minimum gives the largest alive set (random limit in law).
  Init is data, not a repair. The SGD peak guard is determined, not a freedom: the greatest stable lr is unique and leaves
  the maximal class when the peak exceeds the steady gradient; smaller lrs give other limits (one-step kick, frozen group).

**Counterexamples** (B2, P2b; with "fixable by an admissible coefficient?").

| Case | Network | Effect on the limit | Fixable? |
|---|---|---|---|
| W-B1 | ReZero scalar gate g₀ = 0 + trainable readout, SGD | gate dead at every fixed T; onset ≈ ½ ln n / ln μ | no (lr_g = n^{½} blows up at step 3) |
| W-B1′ | same, Adam | alive at step 2 with a random sign | ε at min reading: yes (what the engine does) |
| W-B2 | same with lr lowered by a peak guard σ | onset n^{σ/2} ln n | no |
| W-A1 | INIT-sized SGD (`INIT_SIZED_STEP`) | blow-up at T = 3 | only by trading for W-B1 |
| W-A2 | Shampoo, stale root (`every = 10`) | over-step n^{½} at steps 2–10 | matched memory (#670) |
| W-C | top-1 MoE ties, CLT-decided signs | limit in law / branch | no exponent; only symmetry-breaking init |
| W-D | adaLN-zero, LayerScale, LoRA B = 0, zero-init readout | alive at a finite K ≈ 2–4: constants only | n/a (transfers) |

## 5. Counterexamples to the candidates (B1; status after R_adv)

1. **C2 (SGD mixed corner).** Zero-init U behind a small-init W_r into an RMSNorm: at k = 2, grad W_r = d^{½} > both steady
   readings (d^0; 0 at init). Two steady readings do not bound the SGD peak; the state σ_1 does. B1/P1a's "master misses
   it via `plain` (onset.py ~1234), lr −1 vs −1.5" is a **GAP** (R_adv: the lower bracket reads INIT scale): plant in §7.
2. **C1 (falling, unmatched memory).** Kronecker `every = 10` or β₂ = 0 < β₁: true step cap + (G_max − ε), n^{½} over-step
   on attention W_q at INIT scale. Fixed by #670's matched memory; hybrid memory's H^{½} is stated.
3. **C3.** "ε ≤ min reading" is the wrong direction for d < 0; the engine sizes at the sizing gradient or leaves ε unsized.
4. **C4.** Adam β₂ < β₁²: update exceeds mu by n^{θa} for ~ln n steps; no engine hypothesis covers it.
5. **C5.** Critical cancellation at a normaliser input: a null set, stated (`NORMALISER_INPUT`).
6. **Open:** a min-envelope "dip corner"; a genuine damped closed loop beyond W-B1′.

## 6. What can be deleted or reduced, if Theorem A–C hold

**Engine code** (master; line numbers on master; #670 analogous). Every item is conditional on O-a (§7). Where it changes a
value (ε on the V4.1 / K3 depth stacks), it is a coefficient change to diff, not a pure deletion.
- `onset._recurrence` and `_orders`/`_scoped`/`_start` (~1135–1277): for derivations in the collapse class, **replace**
  them by a static evaluation at the ≤ K+1 staircase states (both brackets).
  - The per-step loop, `round_limit`/`converged`, `grown`/`early` bookkeeping, the `plain` shortcut and `Overstep` for
    degree 0 all become unnecessary there. Keep `_damps_nothing`'s certificate.
  - **Keep a recurrence only for tier 3**: partial growth from an SGD or falling step, or an unsized ε, in the derivation.
  - If sound conservatism is accepted, replace that recurrence by Theorem B's box (decision in §7).
- #670's corner/box machinery (`solve._box`, `_largest`, `_falls`, `BoxDiverges`, the corner reads, `init_forward`'s use in
  `_recurrence`, the `NORMALISER_ATTAINED` fallback): **not needed for collapse-class derivations.**
  - Keep it only as the tier-3 enclosure.
  - Its premises `NORMALISER_INPUT` / `NORMALISER_ATTAINED` then attach to fewer parameters. #670's body and A2 count them
    on 37/39 (Llama), 81/83 (V4.1) and 58/60 (K3) parameters.
  - Under Theorem A those premises are not needed for sizing. They remain only as attainment reports.
- `onset.linearized_logarithmic_onset` and `LogarithmicOnset` (81–112), with their tests in `tests/test_provenance.py`
  ~953–974 and their plants in `tests/plants/refusals_3.py` ~506: delete. They are window code for a dead-at-fixed-T
  direction. **Keep** `linearized_log_growth_factor` and `_linearized_log_increment`, because `seeded.py`
  (`escape_steps`, `momentum_log_growth`) and `tests/test_seeded.py` use them.
- `Orders.fixed_point`, `Orders.first`'s per-step use in `_peak_onset` (`PEAK_STEP_ONSET`'s step list): reduce to one
  three-valued flag per parameter, "attained at a finite static step / dead / unknown (cut or refused run)".
- `TRANSIENT_PROPAGATION`'s "upper bound ... not derived as one" caveat becomes unnecessary where Theorem A applies: the
  states are exact staircase states.

**Spec v3** (`origin/pro-answers:results/specs/p450_followups_v3.md`).
- **Task 5 (K_S rule, size XL)**: delete as a coefficient task, except what kept work needs.
  - Deleted: `alignment_steps.py`, `data_events.py`, `unaligned_sums`, the decay gate, `NEVER_ALIGNED` → `decided`, items
    1–8, the ν report, the Lean checkers (a)–(d) and (f)–(i), and the new Stated items `LOGIT_FIRST_ORDER`,
    `PATTERN_NONZERO`, `UNIFORM_MARGIN`, `FROZEN_COLUMNS`, `MEAN_K3_DATA`, `DECAY_TANGENT`, `SECOND_ORDER_JET`,
    `DECAY_FREE`.
  - Why: by Corollary A2 it can only tighten ε (up to E1) or an SGD lr upward, never in the unsound direction, and its own
    release line says "No coefficient moves".
  - **Keep** checker (e), `trainedCltClass` with its (C6) graph test, and the per-cell predicate type: spec §B makes 7(d)
    depend on 5a, and 7(d) is kept.
  - Keep at most a one-line `TRAINED_ALIGNMENT` report.
  - Re-scoping 3b's step ≥ 3 clauses, which use K_S facts, is part of 3b (§7 item 5).
- **Task 6 (onset windows, 6a + 6b)**: delete. A window describes a direction that is dead at every fixed T (Theorem C).
  The coefficient-free Boolean `first` = None carries the limit content. Its release line: "No coefficient changes".
- **Task 3a (alignment premises)**: reduce to stating `TRAINED_ALIGNMENT` / `IN_LAW_ALIGNMENT` (no K_S-dependent wording).
- **Task 7(b)** (`INIT_NONATOMIC` per-k clause): reduce with task 5.
- 7(a), 7(c) and 7(d) are fixed-point (trained-CLT) premises, not transients: out of scope, keep.

**Open problems.**
- **§C:** delete O13 (token-data ν masses), O14 (nonlinear history maps for K_S), O15 (w₂), O16 (a.e. decay numerator),
  O17 (Adam k = 3 witness) and O19 (signed windows, F-dominators, ODE finite K).
- **Prior onset research:** O1, O2, O8, O9, O11 and O12 are archived as attainment theory (no coefficient role). This
  covers `results/research/onset_open_problems/`, P448 T1–T4, the K_S parts of P450 and P452 T1–T3 and T5, and
  `onset_referee_A`.

## 7. What must stay, and open items

**Stays.**
1. The static zero analysis (`onset.onset`, `zero_at_init`, `invariances`, `DegenerateInit`), which defines the staircase.
2. ε = the minimum over staircase readings (both brackets, layers and slices). This is the one transient fact on the
   release class.
3. The SGD peak, as a max over reachable states: the recurrence or Theorem B's box for tier 3. It is a coefficient
   (B2 L2); it cannot be dropped.
4. Falling steps (tier 3: partial growth): #670's matched-memory predicate, Thm O10.1(i) reading, `FALLING_STEP` /
   `HYBRID_FALLING_STEP`, and the refusal (onset_referee_B (a)–(d)).
5. **Task 3b, narrowed to soundness**: an exact lower bound wherever a staircase reading may over-read (CLT-cancellation
   zero variance, ties, matrix sources). That is O18's first half: keep it.
6. New static checks: Adam β₂ ≥ β₁² (C4; spec audit task 1 / #670 `check_betas`), `below_damping_degree` ≥ 0 for
   `Grafted`, and (H5) for `stepping` parameters.
7. The trained-CLT / Q ≫ n / O4–O7 / RE items in §C: fixed-point questions, not transients.
8. Reports: `TRAINED_ALIGNMENT`, `EPS_DAMPED_ONSET`, `EPS_BELOW_TRAINED_GRADIENT`, and a "dead at fixed T" flag.

**Open (must be settled before deleting code).**
- (O-a) One cloud run, read-only, using the existing labels. It dumps `EpsReading` labels and `grad_peak` sources for the
  three release models and the zoo, giving how many ε are set by a step-k staircase state beyond both steady readings.
  It also needs the plant for B1 C2 on master: a zero-init `unembed` in `normalised_projection` under SGD; the competing
  predictions for W_r's lr are −1 and −1.5.
- (O-b) The Master Theorem scope gap for ε-at-min Adam, sign and Lion (P2a Lemma E).
- (O-c) Prop M (alive set monotone in ε) for divisors and falling steps.
- (O-d) The absorbed-over-step converse of (E).
- (O-e) Termination and leastness of `peak_gradients` (P59 Q5), unchanged.
- (O-f) Every primitive rule's sign split (`falls` sets) for Theorem B's exactness test.
- (O-g) Decision for the owner: in tier 3, keep the recurrence (exact) or use the box (sound, up to n^{½} conservative on
  G1-type graphs, no recurrence at all).

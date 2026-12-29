# R0 certified derivations: report (lead r0_certification)

Base: `origin/cl-cert-integration` @ 8b4effd. Its master merge (9e3f6bf, 62a0073) landed mid-run and is merged
into every branch. Strict verdicts on the merged head are identical to 8b4effd's, coefficient for coefficient
(`base2.json` vs `base.json`: 0 of 1063 differ).

**Result: 414 → 886 of 1063 coefficients certified strictly on a scratch merge of all branches, 0 lost, 0 conditional.**
- Exponents: 162 → 353 (of 355; the other 2 are given inputs).
- Step coefficients: 252 → 533.

Environment: this ran in a Claude cloud container (4 cores, 15 GB), not on the owner's PC. There was no Boat box and no
Codex, so the workers were native subagents: Opus authors, plus a separate Sonnet reviewer per branch that never saw the
author's reasoning. Every Lean build, core build, test and dump ran in that container.
`tools/verdict.py` did not exist on the base, so no commit statuses were posted. The verdicts are quoted below.

Measuring: `/home/user/r0/dump.py` records every coefficient's strict verdict and first blocker, keyed by
(model, solve, kind, variable). Each branch's gains and losses come from diffing its all-model dump against base.

## Branches (all pushed; small, one file area each)

| branch | head | alone vs base | jointly | review |
|---|---|---|---|---|
| cl-r0-norm-channel | 3ed6959480 | 0 (prerequisite) | deep_transformer +86 exp, +39 lr, +39 wd (with depth-premises) | failure → fixed → **success** |
| cl-r0-depth-premises | 7d1ae2097e | prenorm_mlp_stack +23 exp, +10 lr, +10 wd | (as above) | failure → fixed → **success** |
| cl-r0-step-reads | b9885d6ece | +18 / −66 (soundness correction); superseded by led-scale | — | success → should-fixes → **success** |
| cl-r0-led-scale (stacked on step-reads) | ca9414f400 | transformer +18 grad, +14 eps; attention_block +11 grad, +7 eps (+50), 0 lost | | **success** (and success on the should-fix delta) |
| cl-r0-led-exponent (stacked on led-scale) | 53c4835070 | 0 (soundness gate, moves nothing) | | **success** |
| cl-r0-llama-update | 88f94e932d | llama-dense +78 exp, +39 lr, +39 wd (+156) | | failure → fixed → **success** |
| cl-r0-lookup-share | b495eaf4e3 | mlp +2, lookup_mlp +1, gpt +4 (+7) | transformer/attention_block embed steps | failure (2 soundness) → fixed → **success** |
| cl-r0-eps-gradient | 293428ede6 | 0 | eps rebuilt at both gradient scales; now stops at its gradient's blocker | failure → fixed → **success** |
| cl-r0-minimum-row | 817daa0b22 | 0 | prenorm_mlp_stack +4 exp, +8 grad, +8 eps, +2 lr, +2 wd (to 75/75) | failure → fixed → **success** |
| cl-r0-attained-divisor | 5d839cffc7 | 0 | 0 | failure (latent soundness); with the fix it certifies nothing. **Abandon; do not land.** |

**Joint per model** (scratch merge of the 9 kept branches, core rebuilt, `/home/user/r0/joint2.json`):

| model | exponents | steps |
|---|---|---|
| llama-dense | 0/78 → 78/78 | 0/156 → 82/156 |
| mlp | 9/9 | 22/24 → 24/24 |
| lookup_mlp | 6/6 | 8/12 → 9/12 |
| prenorm_mlp_stack | 0/27 → 27/27 | 0/48 → 48/48 |
| transformer | 40/40 | 38/76 → 72/76 |
| gpt | 57/57 | 136/140 → 140/140 |
| deep_transformer | 0/87 → 86/87 | 0/156 → 90/156 |
| attention_block | 50/51 | 48/96 → 68/96 |

**Merge conflicts the train must resolve.** In my scratch merge I resolved these by hand or took one side; core sources
merged cleanly; the joint numbers use the compiled core, and the joint Lean proofs were not rebuilt.
- `Proofs/Core/Divisor.lean`: norm-channel × llama-update, one `simp only` line. The union of both lemma lists.
- `Proofs/Core/{Axioms,StepCoef}.lean` and `tests/test_derivation_certificate.py`: eps-gradient × led-exponent.
- `tests/test_derivation_certificate.py`: minimum-row × led-scale. The author's recipe: `_transformer_raw` emits with
  Adam steps and `redual` off, and `_transformer_steps` is `_transformer()`.
- `Proofs/Core/Verdict.lean`: lookup-share × depth-premises, where both extend `restsOn_iff`.

## Per fix

### 1. cl-r0-norm-channel (G6 §1b)
- **Problem.** `Divisor.demands` refused `call 16: rms_norm_output's reading is not shown attained`. That is the norm's
  prop-channel call asked for by an `Ashared` kind. It checked `upperOn` before projecting with `inChannels`, and the
  frozen-gain call emits nothing to `shared`.
- **Fix.** `termReplay` and `unprojected`: a call with no own term or emission in the kind's channels, in either the
  lower or the ordinary replay, imposes no bound. Requires, replay errors, update-path and noncancellation checks are
  all kept.
- **Lean.** `demands_refused`, restated over the terms after review, `[propext, Classical.choice, Quot.sound]`.
  The stale lemmas were deleted.
- **Gains.** Lost 0, new 0 alone. Every one of the 164 deep coefficients then stopped at the depth premises. Jointly
  with depth-premises: +86 exponents, +39 lr, +39 wd.
- **Merged head.** `Build completed successfully (3408 jobs).`, `154 passed in 248.58s (0:04:08)`.

### 2. cl-r0-depth-premises (G6 §1a)
- **Fix.** `Cert.flipShows`: where the core's DepthTie decision holds at the op and `dt` does not tie it, `kept` drops
  three premises:
  - `per-layer buffers differ`;
  - `writes mean zero over depth`;
  - `depth-tied blocks`.

  The drop covers only the 5 explicit (claim, premise) pairs of `residual_forward` and `residual_depth_bound`, in the
  generated `Generated.flipShown` table.
- **Lean (`Proofs/Core/DepthTieClaims.lean`).**
  - `residual_forward_of_flips` and `residual_depth_bound_of_flips`: the generated claims, with their mean-zero and
    uncorrelated hypotheses replaced by `Flips`.
  - `flipShown_bridged`: the table is among the 5 pairs, by `decide`.
  - `flips_rademacher`: witness.
  - `flipShows_iff`.
  - Axioms: `[propext, Classical.choice, Quot.sound]`; `flipShown_bridged` uses `[propext]`.
- **Trusted, now stated in `Core/DepthTie.lean`.** The step from the core's decision to `Flips` is trusted, not proved:
  - the slice kernels;
  - unroll and flip, including joint flips over disjoint draws;
  - the engine-written `stream ... own` lines;
  - fixed, independent buffers.
- **Gains.** prenorm_mlp_stack +23 exponents, +10 lr, +10 wd. Lost 0.
- **Tests.** `443 passed, 1 skipped, 1 warning in 931.03s (0:15:31)`. Positive and negative tests; the positive one
  fails on the base core (re-reviewer confirmed).

### 3. cl-r0-step-reads → cl-r0-led-scale → cl-r0-led-exponent (G6 §3)
- **step-reads.**
  - `readVars` listed every exact minimum `M`, so every step coefficient on a solve with an unsettled `M` refused as
    pinned.
  - Now `stepLines` re-derives on `Cert.offMinima` (x* with the `M` coordinates cleared), and `readVars` drops `M`.
  - Lean: `offMinima_atPoint` `[propext, Quot.sound]`; `stepLines_minima` `[propext, Classical.choice, Quot.sound]`.
- **Soundness finding (pre-existing).** `Cert.ledTied` read `F[x]` at x* without listing it. Listing it (`ledVars`) is
  sound, but costs gpt 33 grad + 33 eps that the base certified while reading an unsettled `F[res_mlp0]`.
  - The feasible-F route fails: a forward term can read a divisor with a negative coefficient, and `ScaleAt` is defined
    through the same replays.
- **led-scale.** Recovers them soundly. `ledFault` re-checks each needed two-sided lead decision against the replayed
  scale `ss[x]`, and `ledVars` drops `F`.
  - Net vs base: +50 (transformer +32, attention_block +18), **0 lost**.
  - Lean: `ledFault_sound` and `gradOf_led`, both definitional. The closure and Gram links are trusted and listed under
    "Not proved".
  - Tests: `156 passed in 234.78s (0:03:54)`.
- **led-exponent.** The same gate in `unmet`, the exponent verdict path. The reviewer's claim that "rows give F ≥
  terms, so it is already safe" fails for the same negative-coefficient reason. It changes no coefficient (464,
  identical).
  - Lean: `unmet_led`; `unmet_none` re-proved.
  - Tests: `350 passed` + `1 passed` (axioms test after building CertAxioms).

### 4. cl-r0-llama-update (G6 §2)
- **Diagnosis (temporary core instrumentation).**
  - Every failing gradient edge fails because `linear_backward_random` rests on `random backward independence`, which
    the engine decided at 15 ops (`backward_scale` swaps it).
  - The ops: `wk` and `wv` in blocks 0–3, `mlp.w2` in blocks 0–3, and block 3's `wo`, `w1` and `w3`.
  - So `call 160` (block 0 `w1`'s delta) has no attained path.
- **Fix (no new assumption).** A lower demand whose update is not shown attained is kept with `Demand.fact = false`:
  - x* must meet it;
  - `matching` never justifies a row by it;
  - `Satisfies` asks competitors to meet fact demands only.

  So x* is the lex maximum whichever way attainment goes. Nothing is labelled attained. `divisorPremises` takes paths
  from fact demands only.
- **Lean.** `certified`, `certified_maximal`, `certified_unique` and `certified_ub` say more: `Satisfies` is weakened as
  a hypothesis on competitors. All `[propext, Classical.choice, Quot.sound]`.
- **Gains.** llama-dense +156. Lost 0.
- **Tests.** `153 passed in 570.01s (0:09:30)`.

### 5. cl-r0-lookup-share (G6 §4)
- **Fix.** The core decides `read_share` from bound counts:
  - `lookup_ids` is the contracted id side or the IdMap count;
  - `lookup_uses` is the per-example uses.

  The law comes from the generated `Generated.lookupLaws`:
  - injective ids give `-uses`, and need uses ≤ ids and uses ≤ positions;
  - shared ids give `max(-ids, -uses)`, with `uniform id growth` premised and reported where the share falls below 0.
- **Lean.** `Lookup.readShare_sound`, `readShare_sound_witness`, `Cert.readShare_spec`, `fieldsOf_readShare` and
  `restsOn_law`. All `[propext, Classical.choice, Quot.sound]`.
- **Review.**
  - The first review found two real false certifications: fixed position ids with growing uses, and the premise not
    reported. Both are fixed, with plants.
  - The injectivity of a declared POSITION_INDEX is trusted graph data, like `selects`.
- **Gains.** +7. Lost 0.
- **Tests.** `1945 passed, 1 skipped, 1 warning in 1820.62s (0:30:20)`, `lean skips: 0`.

### 6. cl-r0-eps-gradient (new family)
- **Engine finding.** The engine sizes these eps at the minimum over readings, which here is the init-scale gradient.
  The engine looks right.
- **Fix.** The core re-derives the eps at min(stored, other-scale gradient). The other-scale gradient is computed on
  `Cert.otherScale` (only `gs` flipped) by the same machinery, needs a proved loss seed at init, and is cached per solve.
  - A stated size above the rebuilt min is refused (`step value`).
  - One below is open: the onset, layer and slice readings are not rebuilt.
  - The unproved "every mean ≤ 1" shortcut was reverted after review.
- **Lean.** `stepRule_reads`, `otherScale_gs`, `otherGrad_seeds` and `epsOf_sized`.
- **Gains.** 0 new, 0 lost. The 22 eps now carry their gradient's blocker, or `broadcast mean` at init (8).
- **Tests.** `350 passed, 1 skipped, 1 warning in 184.84s (0:03:04)`.

### 7. cl-r0-minimum-row (new family)
- **Problem.** prenorm's `ln_f` row `Dprop_grown ≥ M[ln_f:prop_grown]` is refused (it reads an exact minimum). It is
  stronger than the recipe implies at capped divisor scales.
- **Fix.** The core (`cert-relaxed`: `Divisor.relaxedOperands`, `Cert.relaxedRows`) proposes the cap-relaxed recipe
  operands that `matching` accepts. Python appends them as an untrusted search, and the core re-checks everything.
  `_redual` tries the solve's own rows first, so already certified reads do not change (review must-fix).
- **Lean.** `relaxedRows_holds`.
- **Gains.** 0 new alone, 0 lost. Jointly prenorm reaches 75/75 (+24).
- **Tests.** `156 passed in 192.69s (0:03:12)`.

### 8. cl-r0-attained-divisor (G6 §1b "Next barrier"): abandon
- Its peak route let a term count as witnessed through another term's attained row (latent unsoundness).
- With the fix it certifies nothing anywhere.
- Diagnosis kept: deep_transformer attn and llama sdpa are fixed-count averages that the core decides are upper-only
  (`coreUpperOnly`). The engine reads them as attained and states no premise.

## First remaining blockers (joint, 177 uncertified)
- **Unstated premise "divisor rests on attained divisors at attn / sdpa" (122).** deep_transformer 66, llama-dense 32,
  attention_block 24. It needs either:
  - (a) a core lemma that a fixed-count softmax average of residual-stream values does not cancel, extending
    `Overlap.bothSides`; or
  - (b) the engine stating `attained_divisors(op)` from the core's upper-only decision. That changes
    `attained_forward` and goldens, and those coefficients would be conditional.
- **Decided premise "random backward independence" (40) + credit (2), llama-dense.**
  - Tall uses (wk, wv, w2) need a Gaussian spectral-band lemma (Bai–Yin lower edge), which is not in Mathlib, or a
    stated op-scoped band premise.
  - Block 3's wo, w1 and w3 need a decider for the per-token step-0 route's hypotheses.
- **Broadcast mean at init (8).** The eps at the other scale; it needs the "every mean ≤ 1" theorem (`meanFree`).
- **lookup_mlp embed lr / eps / wd: "no step reading" (3).** The `sx` line must carry the read fan-in.
- **Given (2).**

## Todo items for the orchestrator (non-blocking review findings; I did not edit todo.md)
- led-exponent:
  - `CertData.lean:435` comment is stale.
  - Add `"lookup share"` to `refusedFamilies`.
  - `solvePremises` should list the lead sums' scale premises (a reporting gap).
  - Share the recomputed `scales`; factor `lookupReaches`.
- led-scale: the plant makes x* infeasible, so it pins only the rejection family; no feasible plant exists on the zoo.
- depth-premises:
  - Normalise the `flips_rademacher` measure (`(2^L)⁻¹ • count`).
  - Test the `dt` guard directly on solve 1.
  - "is among" wording.
- llama-update: none.
- lookup-share:
  - The fixed case fails both gates at once; test each gate separately, and prefix exclusion.
  - The shared-id arm has no witness.
  - **Engine bug:** `vocabulary.read_share` gives 1/uses for fixed position ids with growing uses (false; now only
    uncertified).
- eps-gradient:
  - `StepCoef.lean:194` comment.
  - The sized-eps test's width solve doesn't separate min from max.
  - Tie `c.rescaled` to the theorems.
- minimum-row:
  - The `_proofs_kept` restore branch is untested.
  - Suite time is up a few seconds.
- norm-channel: `demands_refused` could name its error.
- Pre-existing reds, not in `tests/known_reds.txt`:
  - `test_premise_lint::{test_no_hand_site_attaches_a_derived_premise, test_every_stated_premise_has_a_disposition}`;
  - `test_copy_ties::{test_the_tied_reading_is_a_decided_bound, test_the_checker_refuses_a_tied_call}`;
  - `test_defn_leaves::test_sum_separation_does_not_authorize_the_nonnegative_inner_product_theorem`.

  These were confirmed red on base 62a0073 by reviewers.

Dumps: `/home/user/r0/{base,base2,joint,joint2}.json` (container-local).

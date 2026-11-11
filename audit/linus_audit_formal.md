# Formal-side audit (claims, formal/TensorEngine, map, certificates, tying tests)

Read-only. Nothing built or run except git/grep/wc/awk and one `ast.parse` scan of `tensor_engine/claims/*.py`
(no imports). All paths relative to the repo root. Numbers are grep/wc counts on the working tree at 982e7dd47.

Size: 2604 .lean files, 471,322 lines under `formal/TensorEngine` (Proofs 410,852 in 2117 files; Soundness 13,271;
AbsInt 18,025; Generated 18,553; Axioms 4,213; Rules 4,534; Ops+OpsReal 1,607). `tensor_engine/claims/`: 101 modules,
44,351 lines. 23,704 theorem/lemma declarations, 1056 claims, 1268 `_holds` theorems, 3254 `#print axioms` lines.

Hygiene facts first, because they bound everything below: **0 `axiom` declarations, 0 `sorry`, 0 `native_decide`,
0 `implemented_by`, 0 `unsafe`, 0 `opaque`, 0 `@[extern]`** in project Lean (every grep hit for `sorry` /
`native_decide` is inside a comment). So the problems are not fake proofs. They are what the proofs are about, what
gets counted, and what the tests can silently not run.

## 1. Findings, worst first

### F1. Three quarters of the hand-written Lean is tied to the engine by nothing or by prose (project's own numbers)
- `docs/formalization_map.md:58-59,67-76`: "single-source (claims the engine reads): 9% (29541 of 334065 lines);
  claim-count share: 20% (213 of 1056 claims)"; rule model 13.9%; **cited 14.3% (47,730), extra 30.0% (100,290),
  research 32.0% (106,791)**. That is 76% with no mechanical link. Per area: Programs 48,610 lines "1% verifies
  engine, 0/35 claims read"; LrTransfer 31,655 lines 0%, 0/10; Blocks 25,710 lines 0%, 0/44; DepthRay 11,835, 0/23;
  CLT 8,274, 0/34.
- `tensor_engine/claims/lr_transfer.py:112-115`: "learning-rate-transfer theory for the executed μP tanh MLP only,
  single input (1, 0), target 1 ... No rule computes from it". 18 hits of "no rule computes from" across claims modules.
- Damage: CLAUDE.md says "Lean work serves coefficient correctness and must be tied to the shipped engine" and "The
  engine's job ends at coefficients". 38,675 lines of `Proofs/LearningRateTransfer/` prove an lr-argmin theorem for
  one tanh MLP on input (1,0) with target 1/512. That is a paper, not verification of a coefficient.
- Fix: either change the rule in CLAUDE.md to say research Lean is in scope, or move the research/extra areas out of
  `tensor_engine/claims/` and out of the default `TensorEngine` Lake library into their own library, so "the engine's
  formal verification" is a tree whose every root is engine-read. Do not report one number for both.
- Confidence: certain for the numbers as printed; the map itself is stale (F9), so the true split is unknown.
  Checked: read the map, `claim_category`, and spot-read the claims modules of the top areas.

### F2. The "trained network" theorems credited as verifying the engine are upper bounds, under hypotheses real training violates, with degenerate witnesses
- `formal/TensorEngine/Proofs/RuleCheck/Scale.lean:24`: `def Upper (q : ℝ → ℝ) (e : Exp) : Prop := ∃ C, ∀ N : ℝ, 1 ≤ N → q N ≤ C * N ^ (2 * val A r e)`.
  All four graph-level RuleCheck claims conclude `Upper`/`ChangeR` (`Generated/RuleCheck.lean:13-18, 22-29, 33-41, 82-90`).
  An engine that returned exponents 10 too large satisfies every one of them. The engine sells exact exponents.
- `Generated/RuleCheck.lean:44` (`rule_model_mlp2_real`): "UNDER GRADIENT INDEPENDENCE (Yang's GIA ... which does not
  hold for a network actually trained by backpropagation ...), every per-op claim except the update's and the grown
  part's actions (LinLayer.Claims.actions, assumed)". The maximal-update part, which is the whole point of μP, is a
  hypothesis.
- `Generated/RuleCheck.lean:53` (its non-vacuity witness): "TRAINING HISTORY ZERO: the steps and grown parts of the
  weights and the biases' steps are 0, so every change is identically 0 and the update-action hypotheses hold with
  the zero quantities".
- `Generated/TrainedDeep.lean:178` and `Generated/TrainedStack.lean:367`: "THIS IS NOT A THEOREM ABOUT REAL TRAINING:
  the symmetry holds only for histories that do not depend on the blocks' last init matrices, not for gradient-based ones".
- Meanwhile the map credits TrainedDeep 98%, TrainedRules 91%, RuleCheck 90%, TrainedAttention 84% "verifies engine"
  (`docs/formalization_map.md`, per-area table), and `docs/cloud_tasks.md:48-49` demands a witness that is "not a
  zero or constant history". Zero-history witnesses appear in 5 Generated files (RuleBundles, RuleCheck, TrainedDeep,
  TrainedRules, TrainedStack).
- Damage: the reader of the map sees "98% verifies engine"; the theorem's own docstring, 3000 characters in, says it
  is not about training. The honest caveat is in prose, the credit is in a table.
- Fix: split the `rule model` bridge into "init / forward (hypotheses dischargeable at a Gaussian init, witness
  nondegenerate)" and "trained, conditional on GIA or draw-independent history". Report the second as conditional,
  not as engine-verifying. Require a `Lower`/Θ conclusion (AbsInt already has two-sided certificates) before a
  theorem counts toward "coefficient correctness".
- Confidence: certain (quoted). Checked: read the generated statements and the `Upper`/`LocalSound` definitions.

### F3. "rule: the rule computes from the claim" is credited for a name mention
- `tools/formalization_map.py:747-753`: a claim is `rule` if any reader is outside executor/validation modules.
  `tensor_engine/claim_readers.py:22-25`: a reader is a function whose AST contains the identifier;
  `:203` `for claim in set(cls.claims) - read:          # declared, read indirectly` adds a claim listed as a string
  in a primitive's `claims` tuple. `tools/formalization_map.py:97` then prints "claims -> rule (single-source; the
  rule computes from the claim)".
- Worst case: `tensor_engine/claims/sinkhorn_sensitivity.py:38-53` has `terms=()`, no constants. The whole "read" is
  `tensor_engine/primitives/sinkhorn.py:42`: `if "column_sum_sensitivity" not in SINKHORN_COLUMN_SENSITIVITY.facts:`
  followed by a raise. A dict-key membership test on a string defined three files away. For that, the map credits
  **SinkhornSensitivity 4,963 lines, 94% verifies engine, bridge "rule"**. No number in the engine depends on the
  Lean proposition's content. Same pattern at 7 sites (`calculus.py:2393`, `primitives/base.py:312`,
  `contract.py:153`, `sinkhorn.py:42,174`, `update_norms.py:270,350`).
- Prevalence: of ~1000 `Claim(` constructions, 817 have `terms=()`, 184 have `lean_scaling=`, 31 `constants=`,
  17 `evaluator=`, 8 `facts=`. At most ~230 claims carry anything a rule can compute from.
- Fix: `rule` only when the reader calls `.exponent/.coef/.value/.evaluate`; a `facts` check or a bare mention gets
  its own bridge ("gated"), and its lines are counted as the fact's proof only if the fact's content is used.
- Confidence: certain. Checked: read `claim_readers.readers`, `claim_category`, the sinkhorn claim and primitive.

### F4. The coefficient "proof" is rpow algebra against a hand-typed left side; nothing ties it to the identity
- `tensor_engine/claims/core.py:383-398`: `lean_identity` and `lean_scaling` are two independent string templates.
  Only `{c<i>_<name>}` placeholders are generated.
- `formal/TensorEngine/Generated/Calculus.lean:249-250`: `def gram_eigenvalue_scaling : Prop := ∀ (N s : ℝ), 0 < N → (N ^ s) ^ 2 = N ^ ((2 : ℝ) * s)`.
  `:161-162`: `Real.sqrt (N ^ s) = N ^ (((1 : ℝ) / 2) * s)`.
  `:406-408`: `N ^ Fr * x + N ^ ((1 : ℝ) * Fr) * ε₀ = N ^ Fr * (x + ε₀)`, proved by `rw [one_mul]; ring`
  (`Proofs/Calculus.lean:483-486`). Its identity (`:400-403`) says in its own docstring "About the mathematical
  normalisation, not an executable op".
- What is mechanical: change a coefficient and the right side changes, so the proof breaks (a real negative control).
  What is a human's word: that the left side is the identity's right side under the substitution x = N^ξ, and that
  the rule applies the claim to an op meeting the identity's hypotheses. 187 scaling statements carry every
  coefficient the engine reads; all of them rest on this.
- Fix: generate the scaling's left side from the identity (declare the substitution per argument and have Lean prove
  `identity → (substituted RHS = N^(...))`), or state scaling as a corollary that takes the identity as a hypothesis.
- Confidence: certain for the mechanism; I found no wrong left side in the ~20 I compared. Checked: `ast` scan of
  all 163 literal-terms claims shows every coefficient placeholder is used in its scaling (0 misses), so no
  coefficient is unproved; the gap is only the LHS.

### F5. Every Lean test silently skips when `lake` is absent; nothing can demand it
- `tests/lean_runner.py:36,38`: `LAKE = shutil.which("lake")`, `requires_lean = pytest.mark.skipif(LAKE is None, ...)`.
  26 test files carry it, including every `test_lean_differential*.py` (`pytestmark = requires_lean`) and the axiom
  scan (`tests/test_claims.py:396-397`). `tests/test_claims.py:385-388`: `return None if LAKE is None else lake("build")`.
  No `--require-lean` or env switch exists (grep of conftest, lean_runner, tools, docs: none).
- Damage: CLAUDE.md says `tests/test_claims*.py` "fail on ... any `sorryAx`". On a VM where elan failed to install
  they pass green with skips. Cloud VMs "start bare", and merges go on an agent's pasted summary line.
- Fix: an option/env (`TE_REQUIRE_LEAN=1`) that turns the skip into a failure; train verification sets it and the
  required log line includes the skipped count.
- Confidence: certain.

### F6. A clean build of the tree does not complete; verification rests on a shared artifact cache every agent can write
- `docs/formalization_map.md:9-11`: "Regeneration with the function-only test is pending because the clean three-core
  Lean build did not finish in the available run".
- `tools/lean_cache.py:18-19`: "Residual exposure: whoever can write the bucket can run code at build time (Lake's
  input hash is 64 bits and not cryptographic, artifacts are not otherwise verified)". CLAUDE.md: "Lean builds:
  always `python tools/lean_cache.py build`", and the R2 keys are in every cloud agent's environment.
- Damage: "no sorryAx" is established by replaying cached `.olean`s that some earlier agent uploaded. `--no-cache`
  is reserved for "release verification", which per the quote above has not been finishing.
- Fix: one scheduled `--no-cache` build of `TensorEngine` + `TwoStepCert` per train on a machine that can finish it,
  its raw tail archived; cut the default library to the engine-tied areas (F1) so it can finish.
- Confidence: likely (I did not run a build; both quotes are the project's own).

### F7. The weight gradient op is called "executed" and is never executed or compared
- `formal/TensorEngine/Ops.lean:65-67` `linearWeightVjp`. It appears in 10 places in 4 Generated files
  (`Linear.lean:115` "The executed weight VJP (`Ops.linearWeightVjp`)", `Pairing.lean:13`, `Capture.lean:31-36`,
  `AttnBall.lean`). grep for `linearWeightVjp` in `formal/PrimCheck*`, `formal/*.lean`, `tests/*.py`: zero hits.
  The only lemma about it is the unfolding `OpsReal.lean:52-55`; no adjoint theorem (`linear_backward_adjoint`
  covers `linearT`, the input VJP, only; `tests/test_lean_differential_linear.py` likewise).
- `torch_ops` functions with no Lean op and no differential test: `convolution` (`torch_ops.py:85`), `_Embedding`
  (`:100`, a custom `autograd.Function` whose backward implements `padding_idx` and `scale_grad_by_freq` by hand),
  `renorm_columns_` (`:129`), `grouped` (`:141`), `indexed_bias` (`:204`), `dropout` (`:316`).
- Damage: every update/step/pairing claim is about the weight gradient. Checklist rule 4
  (`docs/formalization.md:48-49`) is not met for it. The formula is two lines and almost certainly right, which is
  exactly why a primcheck arm costs nothing.
- Fix: add `linear_weight_vjp` to `PrimCheck.lean` and compare with `autograd.grad(torch_ops.linear, w)` and with
  `_Embedding.backward`; add a test that every `Ops.*` name in `Generated/` has a primcheck arm or a proved
  definition in terms of ones that do (24 of 119 names currently have neither a direct arm).
- Confidence: certain for the greps; the 24 includes helpers reached through tested ops.

### F8. Engine-read claims that are not about any executable definition
- `tensor_engine/claims/__init__.py:27-28`: "the claims are about the computation torch executes ... not about a
  separate mathematical restatement of it". Count of `Ops.` references in engine-read areas' generated statements:
  Dropout 0, Compression 0, DepthMix 0, UpdateNorms 0, Schedules 0, Lipschitz 0, Precision 0 (38 engine-read claims).
  `Generated/Dropout.lean:12-22` states dropout as the inline expression `m ω * x ω / q`; `torch_ops.dropout` has no
  Lean twin. Overall 318 of 1056 identity statements mention `Ops.`; 738 do not.
- Damage: for these the chain Python function -> claim -> Lean is: executed torch code (untied) / coefficient tuple
  (mechanical) / a restatement typed by an agent (prose).
- Fix: either write the op in `Ops/` and diff-test it, or mark the claim `restatement=True` and have the map put it
  under a separate bridge. Delete the sentence in `claims/__init__.py` until it is true.
- Confidence: certain for the counts; Schedules/Lipschitz/Precision may legitimately involve no op.

### F9. Three sets of headline numbers, none current, no freshness test; stale orphan allow-list
- `docs/formalization.md:3-5`: "single-source 7% ..., rule model 27% ..., engine-related 33%, research 34%" (dated 2026-10-04).
- `docs/formalization_map.md:58-60`: 9%, 14%, 23%; research 32% plus extra 30%.
- `docs/formalization_map.md:9`: "(**23.3%, 30,138 / 129,521 rule-model lines**)", a denominator that matches neither.
- `tools/formalization_map.py` needs a ~20 min Lean run, so `tests/test_formalization_map.py` checks the tool's
  logic, not that the committed tables are current.
- `docs/formalization.md:42` and `docs/formalization_map.md:38-39` call `Proofs/AttentionLimit/NetGenEq.lean` a
  "known orphan"; `Proofs/AttentionLimit.lean:15` imports it. `tests/test_formalization_map.py:93-94` keeps the dead
  exception with `assert set(unattributed) <= known`, which passes whether or not the exception still applies.
- Fix: one place for the numbers (the generated block), a stamp of the commit it was generated at, and a cheap test
  that the stamp's claim list equals the current one. Make the allow-list `==`.
- Confidence: certain.

### F10. The checklist's own check-off rule is ignored
- `docs/formalization.md:44-49`: "An item is checked off only when **all** of the following hold: ... 2. the rule
  that uses it computes from it (no literal of its own)".
- `docs/formalization.md:262,269,281,288`: `- [x] **Proved in Lean (claim tanh_one_step_lr_transfer ...` whose claim
  says "No rule computes from it". The file has 242 `[x]` against 213 engine-read claims out of 1056, in 2,679 lines
  ("Short docs").
- Fix: `[x]` only for engine-read claims; research results go in a separate list without checkboxes.
- Confidence: certain.

### F11. 44k lines of Lean-in-Python-strings shipped inside the library
- `tensor_engine/claims/`: 101 modules, 44,351 lines, imported eagerly (`claims/__init__.py:39-200`, about 100
  `import` + 100 star-imports). ~820 of the claims are Lean propositions held as string literals with `terms=()`
  that no engine code reads. Lean syntax errors in them surface only in a cloud Lean build.
  `Generated/*.lean` is 2.85 MB of which 1.18 MB is Lean and 1.67 MB is docstring.
- Damage: violates "No dead code", "One concept per module"; the engine's import pulls a research library; the
  single-source mechanism is being used as a filing cabinet.
- Fix: keep `claims/` for claims with terms/constants/evaluator/facts the engine reads. Research statements live
  as `.lean` files with a hand-listed axiom-check root (the `EXTRA_THEOREMS` mechanism already does this).
- Confidence: certain for counts (grep-based; a few claims are built by helpers so ±20).

### F12. Admitted copy-paste proof files
- `Proofs/TrainedStack/CoreC.lean:1-5` (504 lines): "The proofs are those of `TrainedDeep/Core.lean` and
  `ThmOne.lean` verbatim except for the type of `H`". 296 of its 331 long lines occur in other files.
- `Proofs/Programs/General/X/{Algebra,Answers,LawG,Umat,MRowBasic}.lean:1`: "(copy for the abstract input map X,
  namespace `GenX`)"; `MRowAlg.lean:4`, `MRowCvp.lean:4`, `MRowLoc.lean:3` likewise (Algebra 217 vs 213 lines, LawG
  479 vs 481). `Proofs/Programs/NonSmooth/RowReg.lean:3`: "(Copy of `General/X/MRowLoc.lean` ... the copy can be removed by".
  `Proofs/AdamBatch/RowPW.lean:3` "copy of `Programs/Adam/RowPW.lean`". `Proofs/Programs/Adam/{Consistent,Pivots,Limit,Exec}.lean`
  share 34-55% of their long lines with `Proofs/NormAdam/` twins; `PreNormLimit/OneStepScaled.lean` 54% with `OneStep.lean`.
- Prevalence: of 198,061 lines of 50+ characters in Proofs/Soundness/AbsInt (Solver certificates excluded), 18,909
  (9.5%) repeat an earlier line. Not catastrophic overall; concentrated in the files above.
- Fix: generalise the base theorem over the abstracted parameter (`H`'s type, the input map) and delete the copy.
- Confidence: certain for the quoted headers; percentages are a crude exact-line match.

### F13. Linters that would show over-assumed statements are switched off where it matters
- 869 `set_option linter.* false` lines in 397 files. `linter.unusedVariables false` in 43 files: RuleBundles 23,
  TrainedStack 8, TrainedRules 7, TrainedDeep 3. Those are the conditional "trained" theorems of F2, where an unused
  hypothesis is the difference between a strong and a weak statement. `linter.deprecated false` 352 times.
  `maxHeartbeats` raised 183 times in 175 files (53 at 8,000,000, one at 16,000,000); `maxRecDepth 1000000` 42 times.
- Fix: forbid `linter.unusedVariables false` in files that state claim theorems; a test greps for it.
- Confidence: certain for counts; I did not find a specific unused hypothesis (cannot elaborate).

### F14. Theorem meaning lives in prose nobody can check
- 1254 generated docstrings, mean 1,018 characters on one line; 151 over 2,000; 33 over 4,000; the longest is 11,393
  (`Generated/RuleCheck.lean:11`). The qualifiers that decide whether a theorem says anything ("NOT A THEOREM ABOUT
  REAL TRAINING", "assumed", "TRAINING HISTORY ZERO") are inside these. The word "executed" appears 1,257 times in
  `Generated/`, including for objects never executed (F7) and for inline restatements (F8).
- Fix: structured claim fields (`conditional_on=`, `witness=`, `witness_history="zero"|"deterministic"|"gradient"`,
  `bounds="upper"|"two-sided"`) that the map reads, plus a 300-character cap on `statement`.
- Confidence: certain.

### F15. Lean checks 13 corpus LPs and its own checker; the user's solve is checked by different code
- `tensor_engine/claims/solver.py:107-110`: 13 hard-coded names. `Proofs/Solver/`: 159 files, 23,383 lines, all but
  `Check.lean` (951) and `Pruning.lean` generated data. The theorem (`solver.py:39-42`) is soundness of Lean's
  `Solver.check`. A user's derivation is checked by Python `lp.verify` (`tensor_engine/solve.py:93`), a separate
  implementation with no proof. The LP rows are taken as data: the claim itself lists "Not covered: the fixed-point
  iteration over `known` forward scales, the coupling detection and envelope fitting of `_couplings` (sampled rays
  only), and `evaluate`" (`solver.py:34-36`). The step from rules to rows (`solve._build`), from the LP point to
  lr/ε/wd (`parameterization`), and `sde` are in no Lean statement I found.
- The map files all three Solver claims as "cited", 0/3 read, and the area as 0% (per-area table).
- Fix: differential test of `lp.verify` against `Solver.check` on accepted and perturbed certificates (the Lean
  `Solver.Controls.*` theorems are the right negative set), or emit the user's certificate for `lake env lean`.
- Confidence: likely (I did not read `lp.py`/`solve.py` in full or `tests/test_claims_solver.py:408-441` beyond names).

### F16. Near-vacuous or definitional statements counted as claims
- `Generated/AdamNet.lean:74-84` `adam_net_zero_lr_static_identity`: hypothesis `net.ZeroLr`; docstring "the
  statement is about the lr-0 net, not a bound at lr > 0"; "Used by: the engine's maximal-update desideratum".
  A theorem about a network that does not train, cited for the rule about how much training moves it.
- `Generated/RuleCheck.lean:13-18` `rule_model_graph_sound`: assumes `LocalSound` for every node (the content) and
  concludes by induction over a list.
- 204 theorems/lemmas close on one line with `rfl`, `simp`, `norm_num`, `decide` or `trivial`; the three scaling
  statements quoted in F4 are counted as claim proofs.
- Fix: the statement-review table of `docs/cloud_tasks.md:44-53` should be a generated artifact per claim, not a PR
  body that vanishes at merge.
- Confidence: certain for the quotes; "near-vacuous" is a judgement (the zero-lr claim's second conjunct, t times
  the step-1 direction, has content).

### F17. Generators and name lists in the wrong place
- `tests/gen_rulecheck_claims.py` generates shipped Lean (`Rules/Claims/*.lean`, 113 files); a generator under `tests/`.
- `tensor_engine/claims/solver.py:107-110` re-types the certified names that `tools/solver_certificates.py`
  `CERTIFIED` owns; `tests/rulecheck_differential_shared.py:1` still describes the model as
  `Rules/Model.lean` (now 29 lines; the model is `Rules/Gen.lean` + `Rules/Lang.lean`).
- Confidence: certain; low severity.

## 2. What is actually good
- No axioms, no `sorry`, no `native_decide`. The axiom whitelist (`tests/test_claims.py:365,377-380`) rejects any
  non-standard axiom on the 3254 printed theorems, so a custom `axiom` under a claim would be caught; the
  `declaration uses sorry` scan covers every built module, and a reachability test keeps files from escaping the build.
  Gap: an `axiom` used only by non-printed helpers is caught by nothing but grep (add a one-line grep test).
- `Ops.lean` is written once, generic over the scalar; Float runs in `primcheck`, ℝ is what the claims are about
  (`Ops.lean:1-27`, `OpsReal.lean:17-24`). The differential tests call `torch_ops` itself and autograd, cross the
  process boundary bit-exactly, hit kinks and overflow cases, and include "the comparison can see the difference" checks.
- The rule model is no longer a hand re-implementation: `Rules/Gen.lean` is generated from the same rulelang data
  the Python interpreter runs, and the differential test compares every rule call exactly and states what it cannot see
  (`tests/rulecheck_differential_shared.py:33-37`).
- Every coefficient placeholder of every claim with terms appears in its scaling statement (163 checked, 0 missing).
- Solver certificates: exact rational certificates checked at runtime for every derivation, kernel-checked for the
  corpus, with negative controls as theorems and a test that no headline quantifies over an empty list.
- 59 witness/non-vacuity claims exist, and the docstrings state their own weaknesses with unusual honesty. The
  formalization map classifies by statement content, not by area name, and prints the unflattering 9%.
- `Soundness/` proves a real two-sided statement for bias-free depth-k MLPs with satisfiable hypotheses (arctan,
  softplus witnesses) and ties `xstarQ`/`gradExpQ` to `derive_for` by a test at k ≤ 8.

## 3. Systemic patterns
1. **Volume is rewarded, linkage is not.** Agents get "prove X" tasks; a new area with 5k lines and a claim module
   always lands. Nothing fails when a claim has no reader. Rule that stops it: a claim enters `tensor_engine/claims/`
   only with a reader that calls `.exponent/.coef/.value/.evaluate`; a test enforces it; everything else goes to a
   research library outside the package and outside the default Lake target.
2. **Honesty in prose, credit in tables.** The caveats are accurate and unreadable; the percentages ignore them.
   Tool that stops it: structured fields for conditionality, bound direction and witness kind, consumed by
   `formalization_map.py`, with "verifies engine" reserved for two-sided, init-dischargeable or gradient-history
   witnesses.
3. **Hand-typed bridges between mechanical islands.** Coefficients are mechanical, identities are proved, rule
   propagation is generated; the joints (scaling LHS, "this op meets the identity's hypotheses", rows from rules,
   LP point to lr/ε) are typed by hand. Each joint needs either generation or a differential test, listed in one
   table of "joints and what checks them".
4. **Verification that can not-run.** Skips without lake, a map that needs 20 minutes of Lean, a clean build that
   does not finish, a cache anyone can write. Rule: train verification must show zero Lean skips and one cache-free
   build; shrink the default library until that is affordable.
5. **Copy instead of generalise, lint off instead of fix.** Both are the cheapest way for an agent to get a green
   build. A grep test on "copy of|verbatim" headers and on `linter.unusedVariables false` in claim files stops both.

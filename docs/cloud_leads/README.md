# Cloud leads

Each `N.md` in this folder is one task for a cloud lead: a Claude Code agent that spawns its own subagents and ends in
one or more PRs against `master`. Start a lead with "do docs/cloud_leads/N.md".

| Task | State / depends on |
|---|---|
| 1 | done (#27) |
| 2, 3, 4, 5, 7, 9 | done (train 2, #33) |
| 6, 10, 11 | done (train 3, #43) |
| 19 | done (#43) |
| 8 | in progress (launched 2026-10-31) |
| 12, 13 | done; landing in 26 |
| 14 | done (#37); landing in train 5 |
| 15–17 | in progress |
| 18 | done (#58) |
| 20 | test suite speed and memory; start now |
| 21 | done; landing in 26 |
| 22 | mask-aware attention first-step statistics (W_q gap); start now, merge master after 19 |
| 23 | JUPITER pipeline submit-ready (dry run, requeue, robustness); start now |
| 24 | done; landing in 26 |
| 25 | PR #48 open: 105 of 121 coefficients certified; W_q / W_k open |
| 26 | integration train 4: #42, #39, #45, #35; start now |
| 27 | frontend reach 2 (torch top-k MoE dispatch, width-dependent tables, T5 bias, Whisper Conv1d); start now |
| 28 | no silent failures on the library path (lineage overlap, layout views, an audit); start now |
| 29 | rule language 2: 4-channel Lean model, then port the remaining kinds; start now, merge train 4 when it lands |
| 30 | superset of Modula: DUAL for tied parameters, manifold steepest descent, certificate exponents; start now |
| 31 | tie the cited trained-network theorems to the rules they justify (P0.8.4 b); start now |
| 32 | TP Master Theorem part 2 (#35's open items); from #35's head, merge master after train 4 |
| 33 | the rectangular-class Z-dot theorem behind the fan_in / fan_out decomposition; start now |
| 34 | done (#49); landing in train 10 (task 67) |
| 35 | CPU transfer evidence on real HF models through the public API; start now |
| 36 | faster derivations and a sharded suite, no behaviour change; start now, lands after #46 and #54 |
| 37 | routed experts' changes add as √k, not aligned (route over-estimate found by #49); start now |
| 38 | DeepSeek passes gate 1a.1 on its merits (every #49 miss fixed at its root); stacks on #49 |
| 39 | Master Theorem with almost-sure convergence (Lean); from #51's head |
| 40 | NETSOR⊤+ moments without rank stability (Lean); from #51's head |
| 41 | Master Theorem beyond Gaussian init: universality, then Haar-orthogonal (Lean); from #51's head |
| 42 | which ViT parameter group's coefficient is off (per-group lr diagnostic); from #53's head |
| 43 | the engine's soundness theorem: derive() returns the maximal-update parametrization (Lean) |
| 44 | a multi-layer transformer trained under Adam, every layer, every step (Lean) |
| 45 | the joint width-depth limit for gradient-trained residual stacks (Lean); launch when limits allow |
| 46 | finite-width error bounds and the engine's minimum width (Lean + engine); launch when limits allow |
| 47 | an SDE theorem for Adam's batch and duration rules (Lean + theory); launch when limits allow |
| 48 | HDiT with independent stage widths and depths: the merge / split defect, multi-axis transfer |
| 49 | speed bundle: #46 + #60 with one full verification (Lean differential included) |
| 50 | integration train 5a, engine core: #37, #44, #48, #50, #55, #56 |
| 51 | integration train 5b, library and optimizers: #52, #53, #57, #59 |
| 52 | test suite and Lean build in minutes, not hours |
| 53 | astra: learning-rate transfer for nonlinear networks |
| 54 | astra: block depth 2, TP6 vs CompleteP |
| 55 | astra: a central limit theorem for Tensor Programs |
| 56 | astra: the Master Theorem with variable dimensions |
| 57 | astra: long training, the width limit uniform in time |
| 58 | adjudicate and fix the Lean statement audit (27 must-fix) |
| 59 | integration train 6, Lean TP: #51, #62–#69 |
| 60 | moonshots lead (local): tasks 53–57 and the gpt-6-pro proofs, formalised with local sol |
| 61 | done (train 7, #106) |
| 62 | done (train 8, #109) |
| 63 | done (train 9, #108) |
| 64 | one `rank="auto"` rule for every rank-reading optimizer (P0.5 (e)); on `cl-gate1a1` |
| 65 | generality audit: the overstated-or-silent batch, plus the hf_transfer version test |
| 66 | test runtime part 2 (P0.12) |
| 67 | done (train 10, #117) |
| 68 | the probe's suspect rules: fused qkv, delta-rule v, tied head, log-temperature, BatchNorm |
| 69 | theory fuzzer: random graphs and optimizer chains vs derived exponents and the TP limit; shrink and classify |
| 70 | done (#112) |
| 71 | done (#116) |
| 72 | PR #118 open: the 35 local AbsInt obligations proved or corrected |
| 73 | done (#119) |
| 74 | done (train 11, #121) |
| 75 | done (#120): the rows are undetermined; the mix fit follows |
| 76 | clean up the tracking docs: todo as a short prioritised list, state as orchestration only |
| 77 | the fuzzer's engine bugs and missing preconditions |
| 78 | gate 1a.1: the mixed-power law for tied rows, and calibrated module conformance |
| 79 | optimizer-calculus upgrade: per-state grades, accumulated covariance, beta clocks, fixed-beta averaging |
| 80 | reach R1: elementwise ops, non-token layouts, fixed-index gather |
| 81 | the Tensor Programs limit as the reference for local exponent rules |
| 82 | verify and land Codex's Sinkhorn lemmas (cross-ratio, ε-step derivative, round oscillation, weighted contraction) |
| 83 | formalise Sinkhorn's column sensitivity (S5b, S3, H_osc) on the executed op |
| 84 | calibrated paired verdicts for the release claims (replace the range rule) |
| 85 | moonshots lead 2 (local, Codex-backed): formalise p18 / p20–p22, find the next theory gaps |
| 86 | routing flips and the router's zero gradient in the MoE rules (p22) |
| 87 | mHC depth behaviour in the engine: leakage, consensus, depth exponents (p21) |
| 88 | generality audit 2: hardcoded, narrow or avoidable-assumption spots, ranked, with xfail evidence |
| 89 | engine speed (P0.12): rule closures, one HiGHS model, fewer re-sweeps, DeepSeek's derivation cost |
| 90 | generality audit group 8: test and experiment calibration |
| 91 | generality audit group 4: the scan's memory regime and silent caps |
| 92 | generality audit group 6: claims, attainment and their readers |
| 93 | explain the duration exponent γ ≈ 0.36 (P1.7): stability cap vs spectrum endpoint (p23) |
| 94 | measure the seed-noise cut from coupled widths (nested init) and common random numbers on the gates |
| 95 | moonshots 3: p24 / p26 / p27, engine triage first, then formalise the core |
| 96 | an exact (distance-to-null) Hotelling lack-of-fit test for gate 1a.1; the toy's engine optimum drift |
| 97 | a tied readout's own fraction as an LP term (Gemma's init logits, r^0 vs r^-1/2) |
| 98 | exact least fixed points of the stream sweep (policy iteration), in place of the unsettled refusal |
| 99 | copy information by position, from the primitives' axis links (#135's opens) |
| 100 | generality audit group 7: frontend reach (F-1, F-3, F-5…F-9, F-11…F-13, UD5) |
| 101 | a residual stream's repeated (block-invariant) writes accumulate coherently, not as a CLT sum |
| 102 | master defects: DeepSeek replica regression from #142, a latent NameError, an 80-min test, a non-settling init |
| 103 | the fast tier back under 20 minutes without dropping coverage (shared derivations, engine hotspots, sizes) |
| 104 | exact gate nulls from P37 and a divergence-valid drift gate from P38 |
| 105 | attention's score scale in its rule (P36, option C) |
| 106 | moonshots 4: p29–p35, engine triage first, then formalise the core |
| 107 | Codex-driven formalisation: the gates' level theorems (p37/p38) and #151 / #154's splits in the Lean rule model |
| 108 | generality audit groups 1, 2, 3, 5, implemented by local Codex (one PR per group) |
| 109 | Lean build time: module-level cache on R2, incremental checks, lean-beam trial |
| 110 | fewer assumptions: derive, check or prove what the engine only states |
| 111 | test-result cache: rerun only the tests whose executed code changed |
| 112 | dominance-aware attainment: drop what a reading only needs for its unused side |
| 113 | measurable dependence and sign-flip symmetry, decided from the graph |
| 114 | act on P39-P47 (a: P39, P44; b: P40, P41; c: P42, P43; d: P45-P47): correct, formalise, discharge |
| 116 | smaller Lean modules: split the largest generated and hand-written proof files |
| 117 | exact certificates for the solver's own output (held inits, previous-solve fixed point, exchange midpoint) |
| 118 | proved entailment between assumptions; optimizer betas in the descriptor for the schedule discharge |
| 119-122 | rest of the Fable analysis: schedule limits, orthogonalised operator bound, backward chronology (P51), training symmetries |
| 123 | formalise P51 Theorem 1A and discharge random backward independence per use |
| 124 | LayerNorm backward attainment: the centring case (dispatched inline) |
| 125 | gate 1a.1 by design: crossovers below the window, direct sequential decay test |
| 126 | crossover law family from graph paths (path composition) |
| 127 | audit fixes 1 (cl-linus-audit): isinstance patch, Lean require switch, honest formalisation credit, goldens, tp refusals |
| 128 | audit fixes 2, after the merge queue: measured pass bands to undetermined, typed notes, generic solver, solve.py split |
| 129 | P51 Theorem 1B / sum lemma in Lean: random backward independence on residual nets |
| 130 | local Codex swarm: write-only audit leftovers and follow-ups, draft PRs for cloud verify |
| 131 | width-transfer demos per architecture (scope 2026-12-01; was ablation transfer): models, pre-registered predictions, vast.ai bundle |
| 132 | MoE granularity: route √k, joint-ray built shares, Llama-MoE conformance; start now |
| 133 | delta-rule mixers: GDN and KDA derived, conformant, P52-P54 acted on; start now |
| 134 | cross-architecture architecture part: first-step κ for seven primitives, shares, role matching, Theorem S export; dropped 2026-12-01 |
| 135 | open-source release readiness: public-tree export, docs/papers licence audit, quickstart as tests, release checklist; start now |
| 136 | the complete Tensor Programs Master Theorems in Lean: gap table against each paper, then close the gaps; start now |

3 and 4 both touch `torch_optim.py` / `calculus.py`. Whichever lands second merges master first.

## Read before any task, in this order
1. `CLAUDE.md`: binding, with the overrides below.
2. This file in full.
3. `docs/cloud_leads/state.md`: branch / train state when the tasks were written. Check it against
   `git log origin/...`; branches move.
4. `README.md` (the project's, at the repo root), then the `docs/todo.md` item your task names, and `docs/findings.md`
   for the current beliefs.
5. The task's own reading list.

## How the user works (from the lead's long-term notes)
- **Candid critique over agreement.** If a premise of the task is wrong, say so in the PR. Don't build on it.
- **Never lower the bar.** Reject shortcuts in your own and your subagents' work:
  - weakened or deleted asserts, unless CLAUDE.md's last-check rule allows it (surviving check named);
  - test inputs changed to hide failures;
  - `eps = 0` hacks, name-based special cases, silent fallbacks;
  - completeness claims without coverage.
  An honest "open, here is why" in `docs/todo.md` beats a fake "done".
- **Fully general.** Knowledge lives only in per-primitive and per-transform rules. Roles are derived from graph
  structure, never from names. A growing set of hooks for one family is the warning sign. Derive what the engine can
  derive: expected values in tests, gates and experiments come from the derivation, never hand-written cases.
- **Engine first.** The engine's job ends at coefficients plus the assumptions they rest on. No tuning helpers, no
  per-group constant estimation, nothing fitted.
- **No backwards compatibility.** There are no users. Update callers in the same change, and never keep shims or
  aliases.
- **Ask only on real tradeoffs.** Strict corrections just go in. If you're blocked on a genuine design tradeoff, write
  it up in the PR, with options and a recommendation, rather than guessing.
- **Claims about papers** must be checked against `docs/papers/`, never stated from memory.

## Rules for cloud leads (override CLAUDE.md "Agents")
- **Native subagents only.** You and your Claude subagents (Agent tool) write the code. Never use the ccpool MCP
  (`pool_*`), even if it is available: only the orchestrator dispatches pool agents.
  - Sonnet for checkable work: implementation against tests, measurement, review.
  - Opus for judgement calls and theory.
  - Name the model on every subagent call.
- **You run in the cloud, not on the user's PC.** The local-machine limits in the lead's notes (no full suite, no
  Lake builds) don't apply to you: run the tests and the Lean builds yourself.
- **You are a lead: delegate, don't do the work yourself.** CLAUDE.md's "at most 3 local workers per lead" protects
  the user's PC and does not apply here.
  - First split the task into independent sub-items. Give each one its own subagent, with a self-contained prompt:
    the goal, the files, the acceptance tests, and the binding rules from this file.
  - Run them in parallel, typically 4–8 at once.
  - As each one returns, give its result to a fresh reviewer subagent, and its must-fix items to a fixer subagent.
  - Your own time goes to the decomposition, judgement calls, integration and the final verification. Writing the
    bulk of the code yourself is the slow path.
  - **On the user's PC (local mode), run nothing heavy.** You and your Codex or subagent workers read, edit, commit
    and push. Never run pytest, `lake`, `lean`, a build or a benchmark there, and say so in every worker prompt. Run
    tests and Lean builds in your Boat sandbox; without one, the CTO runs you in cloud mode instead.
  - **Shared-box limit.** Subagents share your container's memory. Parallelise the coding, the theory and the
    reviews, but run at most one heavy job at a time (the full pytest suite, a full `lake build`). Subagents run only
    their own targeted test files or Lean modules.
- **Review before every PR.** Use a separate subagent that has not seen your reasoning, prompted to be ruthless about:
  - correctness, shortcuts and silent fallbacks;
  - generality;
  - tests that test what they claim;
  - code quality and bloat, including overlong docs.
  Fix every must-fix item, then re-review the fixes once. After that a new finding blocks only if it is a
  soundness bug; everything else goes to `docs/todo.md`. Never a third round. Discard items whose only concern is
  breakage or compatibility.
- **Land in pieces.** Land the smallest piece that is correct on its own as soon as it is verified; never hold
  finished work back for a whole batch or for the next piece.
- **Verify once.** If master moves after your verification, compare master's diff since your verified base with
  yours: no shared file means land on that verification; otherwise rerun only the touched set on the combined tree.
  Never restart a full run because master moved.
- **Assumption-removal bar.** Any change that stops stating an assumption somewhere is a soundness claim, and most first
  drafts of one have been false. Before you open the PR:
  - **List every removal** in the PR body: the family, the guard that decides it, the theorem, derivation, bound or
    check behind it, and how the graph or descriptor decides each of its hypotheses at the use.
  - **Break it first.** A subagent that has not seen your reasoning tries to build a graph that passes the guard but
    violates the assumption: shared or tied parameters, depth stacks, several streams, scans, detach, masks, biases,
    every optimizer transform. It runs each attempt through the shipped ops (torch), never a hand formula. Every
    counterexample it finds becomes a regression test, and the guard is narrowed until none survive.
  - **Executed negative control** per family: a graph just outside the guard where the assumption really fails,
    measured through shipped ops, on which the engine must still state it.
  - **Failures are not removals.** A failed desideratum, an unmeasured or empty check, or an undeclared data fact stays
    counted as unchecked. Report the counts split into derived, bounded, checked (confirmed), declared irreducible, and
    failed.
  - When in doubt, keep the statement. A removal that saves a little is never worth one that is false.
- **Never end a turn waiting for a background job** (a build, a test run, a subagent, a Codex task). Its
  completion notice often doesn't wake a cloud or headless session, and the task sits idle for hours. Run long jobs in
  the foreground with the longest timeout, or wait in a foreground loop (`until <done-check>; do sleep 60; done`),
  repeated as needed.
- **New Lean theorems** also get the adversarial statement review (`docs/cloud_tasks.md`, "Statement quality bar").
- **New or renamed premise (`Stated`):** run `python -m pytest tests/test_premise_lint.py -k disposition` (seconds);
  it names each premise missing its disposition in `tools/formalization_map.py`.
- **Never regenerate `tests/golden/execution.txt`.** It is regenerated on the Windows reference machine. If your change
  alters it, say so in the PR and list which lines change and why.
- **Regenerate the other generated files** when your change needs it, and commit them:
  - `python -m tensor_engine.claims --write`
  - `python -m tensor_engine.claims.tp4_fixture --write`
  - `python -m tensor_engine.claims.coefficient_certificates --write`
  - `python -m tensor_engine.rulelang --write`
  - `python tools/behaviour_dump.py derivation --update [--only SHARD ...]`, only when every diff line is explained.

  `python tools/regen.py` runs all of them in dependency order (`GENERATORS` there). Each currency check but a frozen
  generator's (`regen.FROZEN`) carries `@pytest.mark.generated("<generator>")`: your branch must pass `pytest -m
  generated` alone on master, or the train skips it. An integration train never hand-merges a generated file: it resolves the conflict with either side and
  runs `tools/regen.py --stale` on the combined tree; a golden no check marks (the derivation golden) is the branch's.
- **Setup.** Run `tools/bootstrap.sh` first (`--lean` for Lean); it ends with `BOOTSTRAP OK`.
- **Lean.** You are allowed to install it; don't ask. Install elan (the toolchain is in `formal/lean-toolchain`) and
  build only through `python tools/lean_cache.py build [targets]` (Mathlib cache, the shared module cache on R2, `lake
  build`, upload; a fresh VM restores the full build in ~4 min). Then:
  - build every module you touch, plus all their transitive importers (`tools/lean_import_graph.py --changed <module>`);
  - build `rulecheck` (`python tools/lean_cache.py build rulecheck`);
  - run `python tools/lean_imports.py --write` after moving declarations.
  - `TwoStepCert` (formal/lakefile.toml) is a non-default library: the two-step certificate's checker and data and the
    claim proved from it (≈ 1.1 CPU-h); `lake build TwoStepCert` builds it, the train via that claim's lean test.
  - give a new claims area with no engine bridge its one-line reason in `tools/formalization_map.py`
    (`RESEARCH_AREA_REASONS`), or the train's map step fails. Never edit or regenerate
    `docs/formalization_map.md`: only an integration train does.
  Verification runs set `TE_REQUIRE_LEAN=1` (a missing `lake` aborts instead of skipping) and paste the `lean skips:` line.
  A build of only the touched modules has passed falsely before. If the environment really can't build Lean, say so in
  the PR and never claim verification you didn't run. No `sorry`, and no new axioms unless the task asks for one.
- **Python tests.** One suite, one command (README "Running the tests"): `python -m pytest -n 14 --dist loadfile
  --basetemp=<dir>`. A task PR is verified by the train's full run: run only the tests you touched while developing and
  paste their summary lines into the PR. The release runs the full suite. A change to a frontier replica also runs
  `python -m experiments.release.replica_gate` (README).
  Install the pinned corpus packages first (`pip install -r tests/requirements-corpus.txt`): other versions fail
  `tests/test_community_model_corpus.py` by design.
- **Git.**
  - Work on a branch `cl-<short-name>` from origin/master, or on the branch the task names.
  - Commit in small pieces and push often.
  - Never force-push, reset or rebase pushed history. Merge origin/master in only to resolve a conflict `tools/train.py`
    reports; never rebase.
  - Never push to master directly. Landing is `python tools/train.py start N <branches...>` (a merge train,
    CLAUDE.md), run by the main session's cloud or sandbox lead or the train lead.
- **Docs, each entry as short as its content allows:**
  - `docs/todo.md`: remove or shrink what you finished; record what's open, with the reason.
  - `docs/done.md`: one short entry.
  - `docs/findings.md` plus `docs/findings_log.md` (append-only, newest first): when a result refines or contradicts
    the theory.
- **Theory-only engine.** Rules come from graph structure, primitive rules, optimizer descriptors and stated
  assumptions, never from fits or runs. Experiments validate; they are never an input.
- **No GPU.** The cloud box has none. Validation is CPU-sized. Anything needing GPUs is packaged as a JUPITER Slurm
  bundle (see `experiments/release/`) for the user to submit, and is never run.
- **PR description:**
  - what changed and why it is general;
  - test summary lines;
  - Lean status;
  - review rounds and their outcome;
  - what remains open;
  - expected execution-golden changes, if any.

# State (2026-11-09)

Orchestration only: open PRs, running and queued tasks, pending user decisions. What to build next and why is in
`docs/todo.md`. A snapshot: check it against `gh pr list` and `git log origin/master`.

## Open PRs and running leads
- #159 merged (b18d9486f, Lean build cache on R2: full build 70 -> 4 min); #184 (incremental checker) next. #177 merged
  (f89ee3757). #156 merged (ca9f894e6, fast tier 28-37 % faster). #145 merged (52f068027). #147 (task 95) in a fix round: detached-query delta-rule gradient (review r5); then
  task 105 (p36) and #143 (prompts). #159 (task 109, Lean cache) in its self-check; #155-#158 (tasks 110, 106) to review.
- Task 102 (master defects: DeepSeek replicas, solve NameError, 80-min test_damping_regime, final-norm stack, coord SP
  arm), task 103 (fast tier under 20 min), task 104 (exact gates p37 / p38): cloud, running.
- Task 106 (moonshots 4, p29-p35): cl-moon-4-p29, p30, p32, p34, p35 pushed; on bulbasaur (draining), whose 5h limit
  resets 19:09. Bulbasaur is removed when it closes.
- Tasks 107 (formalisation, cl-formal-splits / -proofs / -gates) and 108 (audit groups; cl-audit-g1, g3; specs on
  cl-audit-specs, never merge): moved to cloud Claude leads after the PC froze from RAM at ~19:45 on 2026-11-09.
  Local agents now write code only; tests and builds run in the cloud, under a shared 24 GB cap (CLAUDE.md "Agents").
- Task 109 (Lean cache on R2, incremental checks, lean-beam trial): cloud, running in the `tensor-engine` environment.
- Fable 5.2 analysis done (cl-assume-ideas ideas/fable_analysis.md): honest drop ~3-5 per model. Tasks 117 (solver
  certificates) and 118 (entailment, descriptor betas) running. Tasks 119-122 (the rest of its mechanisms, 119.md):
  cloud leads running (077cdab5, e712d728, 0c7793ad, e5374754). P51 (depth-uniform sandwich) waits on the user's
  gpt-6-pro run; 121 keeps the depth reading stated until it is refereed.
- #184 (incremental checker) closed by owner decision after seven review rounds; task 116 splits the largest Lean files
  instead. #159 (cache) merged.
- After #174 merges: task 115, exact limits of geometrically converging stream sweeps (fixpoint.py), so
  test_damping_regime's DeepSeek case (9279 s since #174 removed an unsound early stop) settles instead of running 200 sweeps.
- Task 114e (P48 certificates, c0d8f7ce) and 114f (P49, 47dbe8f1): cloud, running. When 114e reports, dispatch a Fable
  codebase analysis of the best ways to reduce assumptions (user request 2026-11-10), with 114e's findings as input.
- Task 114a-d (act on P39-P47, reconciled gpt-6-pro vs Codex on origin/pro-answers): four cloud leads, running.
  Task 106 re-dispatched (932988c4) after its 23 h session died; task 95 stops after #177; task 105 starts fresh.
  TP calculator gaps: seven local Codex writers on cl-tp-g1..g7 (code only), then one cloud lead to test / PR.
- Tasks 112 (dominance-aware attainment) and 113 (dependence / symmetry analysis): cloud, running; analyses on
  cl-assume-ideas (never merge). Task 110's stack #155 -> #167 -> #164 -> #168 -> #169 in its self-check; prompts #166 (P39-P47).
- #147 and #143 merged. Task 106's seven PRs (#157, #158, #160, #162, #163, #165, #173) in their self-check.
- Task 111 (test-result cache, on cl-fast-tier): cloud, running. Task 103's #156 is in its self-check.
- Task 110 (fewer assumptions): cloud, running; hard proofs go to a later local Codex batch or gpt-6-pro.
- Later: audit group 9 and F-1 (cl-audit-frontend-f1, 33 checks to recalibrate); TP reference gaps (score_bias, scan,
  unfold, feature concat, RoPE buffers) as Codex work; one plain GPU budget number for the user after task 104.
- 2026-11-09 18:01: the PC crashed (bugcheck 0x101, CPU watchdog) under two local leads with Codex, tests and Lean. Keep
  local load lower: one Codex run per lead, never pytest and Lean together.
- Accounts: pikachu, chansey, charmander, eevee, psyduck, onix active; bulbasaur draining; swayam retired; snorlax and
  squirtle removed.

## Queued (agreed; they edit frontend / primitives broadly)
In `docs/todo.md`'s "Now" order:
- reach R2, R3, data masks and MoE dispatch (P0.10.3);
- per-position lineage (P0.2, composition theorem);
- engine speed (P0.12);
- the batch / duration critical path;
- gpt-6-pro prompts only from the fuzzer's Q1 / Q2 and task 72's remaining open obligations: one lemma per message,
  partitioned and dependency-ordered, prior results as givens (memory: gpt-pro-no-overlap).

## gpt-6-pro queue
Answered p29–p38 (origin/pro-answers): p37/p38 → task 104 (after #148), p36 → task 105 (after #147), p29–p35 →
task 106 (moonshots 4). Earlier: P29–P36 (task 95, in results/pro_prompts/; "Beyond" lines de-overlapped; P36 = attention's score scale, (C)) with
the user. Answers → a moonshots-4
lead.

## Pending user decisions (don't act on them)
- **License,** before any PyPI release or public push.
- **"Beat Modula" release-protocol arms** (not approved): a Modula arm, a one-tune every-axis grid, AdamW at zero
  overhead, the MoE exposure test, an HF drop-in demo, fine-tuning / LoRA, and a public verification table.
- **JUPITER Stage 1a / 1b:** the user submits them from `experiments/release/`; the HDiT bundle
  (`experiments/hdit_jupiter/`) likewise.

## Merged (history is in `git log`)
Train 1 #27; train 2 #33; train 3 #43; train 4 #54; train 5a #73; speed bundle #72; train 6 #85; train 5b #100;
lr-free removal #58; task 52 #87; train 7 #106; train 9 #108; train 8 #109; #104; #112; #116; train 10 #117;
#118; #119; #120; train 11 #121; #122; #123; #126; #128 (execution golden regenerated on Windows: Orthogonal reprs only); #129; #127 (derivation golden now prints each derivation's stated assumptions); #125; #124; #133; #130; #137; #132; #140; #131; #136; #134; #135; #138; #139; #141; #142; #144; #146; #148; #149; #150; #151; #152; #153; #154. The Windows execution golden was checked before each.

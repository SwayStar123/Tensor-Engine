# State (2026-11-11)

Orchestration only: open PRs, running and queued tasks, pending user decisions. What to build next and why is in
`docs/todo.md`. A snapshot: check it against `gh pr list` and `git log origin/master`.

## Open PRs and running leads
Merged 2026-11-11: #197 (master defects 2), #192 (114f, P49). Merge queue: task 110's stack (#155 -> #167 -> #164 ->
#168 -> #169, lead b796e867, r3 + the `Rung.CHECKED` finding), then #185, #186, #179 (my cloud break-it 2b9be8c7
first), #180's fix branch, #198 (114e, stacked on #180 / #179), #199 (118, on #186), #201 (121, on #179 / #189).
- In a fix round: #174 (102, r3: kept product's qualification, damping status), #182 / #175 (108, r3; #171 / #178
  approved), #176 (104), #189 / #190 (ed418ff0), #170 / #161 (107; #170 decided: protocol count-bound rule).
- In the self-check: TP gaps #187 -> #188 -> #191 -> #193 -> #194 -> #195 -> #196 (73865bc3), #198 (114e),
  #199 (118), #200 (116, Lean split), #201 (121: no removal; is P51 1A the route? then a fresh formalisation lead).
- Running: 105 (attention score scale), 106 (moonshots 4), 111 (test cache), 117 (solver certificates), 119-122
  (Fable mechanisms; 121 reported). After #174: task 115. Task for (iii), the path-composition family: done by cl-revive-209 (refuted).
- P51 answered and refereed (pro-answers: pro_answers/p51.txt, verify/p51.md); gpt-6-pro queue empty.
- Accounts: pikachu, chansey, charmander, eevee, psyduck, onix.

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

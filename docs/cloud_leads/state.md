# State (2026-11-08)

Orchestration only: open PRs, running and queued tasks, pending user decisions. What to build next and why is in
`docs/todo.md`. A snapshot: check it against `gh pr list` and `git log origin/master`.

## Open PRs and running leads
- #134 (task 80c, squirtle): self-check + Lean statement review, then merge.
- #149 (task 98) merged. Open from #135: copy sets keyed by dim
  name (a one-index-constant Sinkhorn consensus missed; onset orders read the first block only): needs per-position
  copy information, the same root as #142's per-primitive axis alignment.
- #141 (task 77b, eevee): review fixes (M9 clock from fitted powers, pruned shares, route selection slope). Audit
  groups 1, 2, 3, 5 wait on it (group 2 also on #150); group 7 is task 100; group 9 after them.
- #151, #154 (task 101) merged. #150 (task 99, copy information by position): approved, merging master;
  the same lead fixes master's failing corpus cases hf_mixtral_batched_mm / hf_qwen3_moe_batched_mm (own PR).
- #153 (task 100, audit group 7) merged; F-1 waits on its 33 recalibrated checks (branch cl-audit-frontend-f1).
- Task 95 (moonshots 3, chansey): #146 merged. #145 (p27 + frozen parameters: keep them in d.params) and #147
  (p26, pool, attention option A: missed dense shrinking-score rays, stale Lean Attn model, θ ≡ 1 aliasing) in
  review fixes; #143 (prompts) to merge after them.
- Task 96 (squirtle): exact Hotelling lack-of-fit for 1a.1, gate 2.1's drift TOST, toy optimum drift; JUPITER seed
  budgets go to the user after its re-derived counts.
- Merged this round: #134, #135, #141, #148, #149, #150, #151, #152, #153, #154, cf3349a5a (scan NO_LIMIT), #138, #139, #142, #144, #146; bd03b7805 (master fix after #135).
- Master defect (from #138's run, plausible per review, not yet confirmed): RuleCheck
  `test_every_branch_of_a_modelled_rule_is_exercised` fails; `rules.py` `gain_helper.wrapped` arm has no recorder.
- Fast tier at #139's head: 39 min on a loaded box (29 earlier); watch it.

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
#118; #119; #120; train 11 #121; #122; #123; #126; #128 (execution golden regenerated on Windows: Orthogonal reprs only); #129; #127 (derivation golden now prints each derivation's stated assumptions); #125; #124; #133; #130; #137; #132; #140; #131; #136. The Windows execution golden was checked before each.

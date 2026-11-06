# State (2026-11-06)

Orchestration only: open PRs, running and queued tasks, pending user decisions. What to build next and why is in
`docs/todo.md`. A snapshot: check it against `gh pr list` and `git log origin/master`.

## Open PRs
None besides task 76's.

## Running
- Task 76 (`cl-docs-cleanup`): todo as a short prioritised list, this file as orchestration only.

## Queued (agreed; dispatch once task 76 lands, since all of them edit todo)
In `docs/todo.md`'s "Now" order; each is one task file:
- the gate 1a.1 items (todo 27): fit the weighted mix of derived path terms for every tied row, widths to 2048
  registered in PROTOCOL first; module conformance in 1a.1 on the calibrated gate with a power-ruled seed count;
- the fuzzer bug fixes (the theory-fuzzer item);
- reach (P0.10.3);
- the optimizer-calculus upgrade from p9 / p15;
- the TP limit as the reference;
- engine speed (P0.12);
- per-position lineage (P0.2, composition theorem);
- the batch / duration critical path.
- gpt-6-pro prompts only from the fuzzer's Q1 / Q2 and task 72's remaining open obligations: one lemma per message,
  partitioned and dependency-ordered, prior results as givens (memory: gpt-pro-no-overlap).

## Pending user decisions (don't act on them)
- **License,** before any PyPI release or public push.
- **"Beat Modula" release-protocol arms** (not approved): a Modula arm, a one-tune every-axis grid, AdamW at zero
  overhead, the MoE exposure test, an HF drop-in demo, fine-tuning / LoRA, and a public verification table.
- **JUPITER Stage 1a / 1b:** the user submits them from `experiments/release/`; the HDiT bundle
  (`experiments/hdit_jupiter/`) likewise.

## Merged (history is in `git log`)
Train 1 #27; train 2 #33; train 3 #43; train 4 #54; train 5a #73; speed bundle #72; train 6 #85; train 5b #100;
lr-free removal #58; task 52 #87; train 7 #106; train 9 #108; train 8 #109; #104; #112; #116; train 10 #117;
#118; #119; #120; train 11 #121. The Windows execution golden was checked before each.

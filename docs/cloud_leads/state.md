# State (2026-11-06)

Orchestration only: open PRs, running and queued tasks, pending user decisions. What to build next and why is in
`docs/todo.md`. A snapshot: check it against `gh pr list` and `git log origin/master`.

## Open PRs
None.

## Running
- Tasks 77–81 (task 76 has landed; they apply their PR-body todo changes after merging master):
  - 77 (`cl-fuzz-fixes`): the fuzzer's engine bugs and missing preconditions;
  - 78 (`cl-gate-mix`): gate 1a.1's mixed-power law for tied rows, and calibrated module conformance (todo 27);
  - 79 (`cl-calculus-grades`): the optimizer-calculus upgrade (per-state grades, accumulated covariance, β clocks,
    fixed-β averaging);
  - 80 (`cl-reach-r1`): reach R1 (elementwise ops, non-token layouts, fixed-index gather);
  - 81 (`cl-tp-reference`): the TP limit as the reference for local exponent rules.
- Codex Cloud, Sinkhorn Lean lemmas from `research/spectral_view.md` §1 (apply into a worktree, push `cl-codex-<name>`,
  review, merge): `sinkhorn_cross_ratio_invariant` (task_e_6aed94e1…), `sinkhorn_round_osc` (task_e_6aed94e7…),
  `sinkhorn_step_weighted_contraction` (task_e_6aed94ee…).
- gpt-6-pro, waiting for the user to paste: P18 (mHC cycle weights w_k, the DeepSeek gate 1a.1 blocker) and P19
  (Sinkhorn column sensitivity, S5b / S3); answers go to `results/pro_answers/p18.txt`, `p19.txt`.

## Queued (agreed; they edit frontend / primitives broadly)
In `docs/todo.md`'s "Now" order:
- reach R2, R3, data masks and MoE dispatch (P0.10.3);
- per-position lineage (P0.2, composition theorem);
- engine speed (P0.12);
- the batch / duration critical path;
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
#118; #119; #120; train 11 #121; #122. The Windows execution golden was checked before each.

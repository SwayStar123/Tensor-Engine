# State (2026-11-06)

Orchestration only: open PRs, running and queued tasks, pending user decisions. What to build next and why is in
`docs/todo.md`. A snapshot: check it against `gh pr list` and `git log origin/master`.

## Open PRs
- In review: #132 (92), #133 (83b, re-check), #136 (89), #130 / #137 and #131 / #138 (85b).
- Self-check: #134 (80b), #139 (90), #140 (93), #141 (77b).
- Merging after a master merge: #124 (78). Waiting on #131: #135 (86).
- JUPITER seed budgets (gate 1a.1, gate 2.1, HDiT, release target) wait for task 94's measured variance cut and
  gpt-6-pro P28 (coupled widths, control variates); then they go to the user.

## Running
- Tasks 77–81 (task 76 has landed; they apply their PR-body todo changes after merging master):
  - 77 (`cl-fuzz-fixes`): the fuzzer's engine bugs and missing preconditions;
  - 78 (`cl-gate-mix`): gate 1a.1's mixed-power law for tied rows, and calibrated module conformance (todo 27);
  - 79 (`cl-calculus-grades`): the optimizer-calculus upgrade (per-state grades, accumulated covariance, β clocks,
    fixed-β averaging);
  - 80 (`cl-reach-r1`): reach R1 (elementwise ops, non-token layouts, fixed-index gather);
  - 81 (`cl-tp-reference`): the TP limit as the reference for local exponent rules.
- 83 (`cl-sinkhorn-sensitivity`, local Codex-backed lead): formalise p19 (S5b, S3, H_osc) on `Ops.sinkhorn`.
- 84 (`cl-paired-verdicts`): paired, calibrated release verdicts in place of `within_seed_noise`'s range rule.
- 85 (local, `cl-moon-*`): moonshots lead 2 on p18 / p20–p22. 86 (`cl-route-flips`): p22 in the MoE rules.
  87 (`cl-mhc-depth`): p21 in the hyper-residual rules.
- 93 (`cl-duration-gamma`): P1.7, p23's cap-vs-spectrum test. p23 (edge of stability) → task 85 when it next
  reports (Theorem 7, the uniform-risk transfer certificate).
- gpt-6-pro p20–p22 answered (`origin/pro-answers`): readouts need a two-level certificate (p20); the
  executed mHC leaks mass, and b = 0 gives one-block consensus (p21); top-k flips scale as √p (p22).
- gpt-6-pro p16–p19 answered (`origin/pro-answers`), all unverified until formalised:
  - p16: the normalised-step lr is Θ(√(h/K)), B-free; sent to task 79;
  - p17: the SCG question was ill-posed (e(a) ≡ 0); sent to task 79;
  - p18: the mHC cycle weights are not init-determined, and RMS² is a Gram polynomial in z of degree ≤ 2L; sent to
    task 78;
  - p19: S5b holds for 0 < ε ≤ ½, n-free; task 83.

- 90–92: generality audit 2 (#126) groups 8, 4 and 6. Groups 1, 2, 3, 5, 7 and 9 wait for tasks 77, 79,
  80, 86, 87 and 89, whose files they share.

## Queued (agreed; they edit frontend / primitives broadly)
In `docs/todo.md`'s "Now" order:
- reach R2, R3, data masks and MoE dispatch (P0.10.3);
- per-position lineage (P0.2, composition theorem);
- engine speed (P0.12);
- the batch / duration critical path;
- gpt-6-pro prompts only from the fuzzer's Q1 / Q2 and task 72's remaining open obligations: one lemma per message,
  partitioned and dependency-ordered, prior results as givens (memory: gpt-pro-no-overlap).

## gpt-6-pro queue
- Out with the user: P24, P26, P27, P28. When p24 arrives, remind the user to paste P25 (it quotes P24's certificate).
- Routing: p24–p27 to the moonshots lead; p28 to task 94.

## Pending user decisions (don't act on them)
- **License,** before any PyPI release or public push.
- **"Beat Modula" release-protocol arms** (not approved): a Modula arm, a one-tune every-axis grid, AdamW at zero
  overhead, the MoE exposure test, an HF drop-in demo, fine-tuning / LoRA, and a public verification table.
- **JUPITER Stage 1a / 1b:** the user submits them from `experiments/release/`; the HDiT bundle
  (`experiments/hdit_jupiter/`) likewise.

## Merged (history is in `git log`)
Train 1 #27; train 2 #33; train 3 #43; train 4 #54; train 5a #73; speed bundle #72; train 6 #85; train 5b #100;
lr-free removal #58; task 52 #87; train 7 #106; train 9 #108; train 8 #109; #104; #112; #116; train 10 #117;
#118; #119; #120; train 11 #121; #122; #123; #126; #128 (execution golden regenerated on Windows: Orthogonal reprs only); #129; #127 (derivation golden now prints each derivation's stated assumptions); #125; #124. The Windows execution golden was checked before each.

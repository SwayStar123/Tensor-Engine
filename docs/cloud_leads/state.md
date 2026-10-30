# State (2026-10-30)

A snapshot, so check it against `gh pr list` and `git log origin/master`.

## Master
At `62dc4c3c` or later. Landed so far:
- **Merge train 1** (#27, tasks 1): 31 branches.
- **Integration train 2** (#33, tasks 2, 3, 4, 5, 7, 9):
  - DUAL;
  - Lipschitz certificates, plus the Stiefel / SpectralBall constraints;
  - orthogonal init;
  - liveness and `lint()`;
  - the Reduction record;
  - the attention source axis;
  - max_norm;
  - canonical LP conflicts.

For both, the execution golden was regenerated on the Windows reference machine, with every changed line matching
the PR's prediction.

## Open PRs
| PR | Task | What | Next step |
|---|---|---|---|
| #43 | 19 | Integration train 3: #16 rule language, #38 depth coherence (decision B, ported into the rule language), #36 frontend reach, #34 paper references | verify, Windows golden, merge first |
| #35 | 12 | TP Master Theorem items (Lean) | after #43; Lean PRs overlapping it need a train |
| #39 | 13 | Adam feature learning, gain lr (Lean) | after #43 |
| #37 | 14 | normalised-stream leftovers | after #43; carries the open desiderata-priority question (below) |
| #40 | 15 | Newton–Schulz linear branch, Muon spectrum | after #43 |
| #41 | 16 | precision theory | after #43 |
| #44 | 17 | pathwise precision effects | after #41 (builds on its format module) |
| #42 | 21 | open rule findings (P2.13–15) | after #43 (rule changes go into the rule language) |

Superseded and closed: #16, #34, #36 and #38 (in #43); #23–#26 and #28–#32 (in #33).

## Not yet landed
- **Running or launchable:** tasks 8, 20, 22, 23, 24, 25.
- **Task 18** (remove the lr-free research) starts after #43 merges.
- **Queued, not yet written:**
  - after #43: frontend reach 2 (top-k MoE dispatch, T5 relative bias, SD3 MMDiT position crop, Whisper Conv1d),
    nondegeneracy beyond task 25, and the 4-channel Lean depth model (P0.8.4 A);
  - after 18: release hygiene (a README focused on transfer, a quickstart, API docs, packaging).

## Pending user decisions (don't act on them)
- **License,** before any PyPI release or public push.
- **"Beat Modula" release-protocol arms** (not approved): a Modula arm, a one-tune every-axis grid, AdamW at zero
  overhead, the MoE exposure test, an HF drop-in demo, fine-tuning/LoRA, and a public verification table.
- **#37's question:** when the desiderata are jointly infeasible, should the engine keep the largest subset? The
  lead's recommendation was no:
  - report every maximal attainable subset by default;
  - optionally take a user priority order, enforced through the exact lexicographic stages;
  - never drop stability.
  Not confirmed by the user.
- **JUPITER Stage 1a / 1b:** the user submits them from `experiments/release/`.

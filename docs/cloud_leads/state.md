# State (2026-10-30)

A snapshot, so check it against `gh pr list` and `git log origin/master`.

## Master
At `956453e0` or later. Landed so far:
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
- **Integration train 3** (#43, tasks 6, 10, 11, 19): the rule language, the depth-coherence split in it (decision
  B), frontend reach, TeX-sourced paper references.

For each, the execution golden was checked on the Windows reference machine (train 3: unchanged).

## Open PRs
| PR | Task | What | Next step |
|---|---|---|---|
| #35 | 12 | TP Master Theorem items (Lean) | train 4 (task 26) |
| #39 | 13 | Adam feature learning, gain lr (Lean) | train 4 |
| #42 | 21 | open rule findings (P2.13–15) | train 4 |
| #45 | 24 | more optimizers in the calculus | train 4 |
| #37 | 14 | normalised-stream leftovers | task done; independent review, then train 5 |
| #40 | 15 | Newton–Schulz linear branch, Muon spectrum | task still running; train 5 |
| #41 | 16 | precision theory | task still running; train 5 |
| #44 | 17 | pathwise precision effects | task still running; after #41 (its format module) |
| #46 | 20 | test suite speed and memory | task still running; train 5 |

Superseded and closed: #16, #34, #36 and #38 (in #43); #23–#26 and #28–#32 (in #33).

## Not yet landed
- **Running:** every task 1–25 has been launched; 12, 13, 19, 21 and 24 are complete. Task 18 (remove the lr-free
  research) is running; whichever of it and a train lands second merges master first.
- **Task 26** (integration train 4: #42, #39, #45, #35): running.
- **Tasks 27–35** (frontend reach 2, library silent failures, rule language 2, Modula superset, cited theorems, TP
  part 2, rectangular Z-dot, release-model conformance, CPU transfer evidence): running.
- **Critical path to the release:** 34 (gate 1a.1 measures both models), 23 (JUPITER submit-ready), then the user
  submits Stage 1a; 35 is the public evidence until JUPITER results exist; release hygiene after 18.
- **Queued, not yet written:**
  - nondegeneracy beyond task 25 (after 25 lands);
  - after 18: release hygiene (a README focused on transfer, a quickstart, API docs, packaging).

## Pending user decisions (don't act on them)
- **License,** before any PyPI release or public push.
- **"Beat Modula" release-protocol arms** (not approved): a Modula arm, a one-tune every-axis grid, AdamW at zero
  overhead, the MoE exposure test, an HF drop-in demo, fine-tuning/LoRA, and a public verification table.
- **JUPITER Stage 1a / 1b:** the user submits them from `experiments/release/`.

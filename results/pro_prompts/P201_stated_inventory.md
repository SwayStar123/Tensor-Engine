# P201 — Stated-assumption inventory for the release models (mechanical extraction)

You have read access to the Tensor Engine repository (current directory, master at 9ca8e43e5). Read CLAUDE.md first; it is binding.

- Do not run tests, builds, Lean, lake, derivations or training. Edit no file; never check out a branch (read branches with
  `git show <rev>:<path>`). Grep and read only.
- Write the complete answer in your reply. Put your exact model name and id on its first line. Never kill or stop a process you did not start.

## Input
`results/sweeps/stated_rank.txt` ranks every Stated name the engine emitted by (release-model coefficient reads, golden grid
sections). Release data: `results/pro_answers/P156-engine-9ca8e43e5.txt` (DeepSeek-V4.1, default optimizer and AdamW),
`results/pro_answers/P157-{llama,gdn,kda}-engine.txt` (AdamW and Muon). Every coefficient is charged with every stated name its
model's derivation lists (`tensor_engine/verification.py` on `origin/cl-verify-status`; P153 / `results/pro_answers/verify/P153.md`
explains why no narrowing is proved), so a name's reach is the set of (model, optimizer) derivations listing it.

## Task
For the first 60 names in that ranking, excluding `random backward independence` and `trained random backward independence`
(the TP Master Theorem, task 136), give one block each:

- name, constant (`tensor_engine/assumptions.py:line`, or where the name string is built if not a constant), the statement (one line).
- readers: every place it is attached to a derivation (file:line, the condition under which it is attached, which rule rows or
  coefficient columns it backs; say whether its use is init-phase, trained-phase, schedule, or diagnostic only).
- check: is there already a check on the user's module or data (`assumptions.CHECKS`, `tensor_engine/validate.py`, liveness /
  structural proofs, `inputs_are_data`)? What does it test, and when does it refute?
- prior work: todo / findings / findings_log entries, `results/pro_answers/verify/*.md` referee reports, `docs/formalization.md`
  items and Lean declarations (`formal/TensorEngine/`) that already address it (grep the name, the constant and its key words).
  Quote the status in one line (e.g. "proved for init only (P39)", "decided: option B (P151)", "PROVED undetermined (P162)").
- route: the most promising way to move it off "stated": (D) derive from graph structure, (P) prove as a theorem under the
  engine's declared laws, (C) a checkable condition on the user's module / data that the engine can test in validate.py,
  (F) forced (no structural answer exists: say why). One or two lines of reasoning; no theory.

Then group the names into at most 10 batches of related names (a shared mechanism a single research prompt could attack),
ordered by release coefficient reads, and for each batch say: names, shared mechanism, what is already known (refereed),
what is open, and the single sharpest target theorem or check a mathematician should be given.

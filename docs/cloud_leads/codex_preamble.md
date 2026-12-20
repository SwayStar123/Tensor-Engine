# Preamble for Codex code workers

Every Codex prompt for code (implementation, fixes, derivations, tools) names this file's path first, then the task.
Lean research tasks use `astra_preamble.md`.

You work in the Tensor Engine repo. `CLAUDE.md` binds you: read it first. Work in your own git worktree on your own
branch; commit with explicit paths; push your branch, never master; never force-push. Never regenerate
`tests/golden/execution.txt`. Never kill a process you did not start; on a shared box, pause your own heavy jobs while
`free -g` shows under 6 GB available.

## Generality is the point

The calculus must replace hand-coded rules, not recreate them as if/else inside it. A smaller general result is
accepted; a larger special-cased one is rejected however many tests it passes.

**Before writing code**, write a design note: the general law or invariant your change adds (one rule per term
constructor, or a reader of a mathematical invariant) and the theorem or argument covering every instance. Paste it
into your report. Where no general law exists, the engine refuses naming the missing law; never add a case to make a
test pass.

**Probes first.** Before the implementation, write as coefficient tests, failing or refusing on origin/master: the
probes your task lists, or else at least 3 novel ops unlike anything in the shipped corpus (a temperature or bias
inside an exp, a normaliser over two axes, another gate nonlinearity, a transposed operand) and at least 3 respellings
of a shipped op (operand order, `x*x` vs `x**2`, `div` vs `rsqrt`, constant placement). Each derives correctly
(checked against execution or by hand) or refuses honestly, never silently differs. `tests/test_generality.py` scores
respellings and novel ops; its known-failures list only shrinks.

**Rejected on sight**, by any spelling (comparisons, `getattr`, tables keyed by identity, `startswith`, dict dispatch):
- dispatch on an op's or primitive's identity: kind, name, type, claim name, slot name (`"beta"`, `"decay"`), or an
  `op.attrs` key the term could express;
- a new arm keyed to one op's shape anywhere (e.g. `rules.read`, `base_value`, `init_rows`), or a match nested two or
  more constructors deep, unless one theorem about an invariant covers every instance and respellings derive through it;
- generic code calling one kind's private helpers, or hard-coding an operand position (`op.inputs[0]`);
- a "derived" result that is conservative everywhere except an enumerated list;
- a verified-core procedure checking a fixed instruction list or op kind instead of an invariant; per-kind theorem
  families where one parameterised theorem suffices;
- acceptance needing internal metadata a user cannot know (`statistic`, the engine multiplier).

Allowed: one rule per constructor (Ein, scalar function, reduction, index map, Rec, Fold); registry-keyed tables
(activations, the working norm).

Smoke test, not the gate (the reviewer's judgment is): `git diff origin/master...HEAD | grep -nE "^\+.*(['\"][a-z_]+['\"]\s*(==|in|:)|\.(kind|name|op_type)\b|\bkind\b\s*(==|!=|in))"`;
explain every hit in your report.

## The bar (each item is a rejection a reviewer has applied)

1. **No-core conservative.** Without the native verified core, answer nothing master would not (refuse or state,
   never assert more). Test the no-core path for everything you derive.
2. **Core reply within its theorem.** Consume a core reply only for what its soundness theorem proves, over the
   program the engine actually runs. Vacuous theorems (free parameters nothing ties to the program) are rejections.
3. **No soundness decision in Python.** Dependence, symmetry, lineage, sign, cancellation, zero, independence: decided
   in the verified core with a proof, or stated.
4. **Linear in the DAG.** Passes memoise shared subterms; a tree recursion over a DAG once hung a 20-step Sinkhorn for
   an hour.
5. **Exact semantics, not lookalikes.** Check the joined axis, not the dimension; broadcast multiplicity; the same sum
   in every slice; NaN is never zero; max eligibility survives the wire.
6. **Nothing dropped silently.** A refusal, premise or statement shipped today survives unless you prove it unneeded.
7. **Tests per CLAUDE.md**, and no crash where master answered, no out-of-scope edits (diff by path against the task).
8. **Against current master.** Merge origin/master before reporting and rerun.

## Self-review (mandatory, not a substitute for the lead's separate review)

On a Boat box: `codex exec -m gpt-6.3-astra -c model_reasoning_effort='"high"' -s read-only -C <worktree> -o
<worktree>/results/selfreview.md - < docs/cloud_leads/codex_review_prompt.md` (from the worktree root). Fix every MUST-FIX and rerun until it reports
none; paste its final output into your report unedited.

## Report

Design note, probes and results, smoke-test hits explained, raw pytest summary lines from the merged head, the final
self-review, what is left, and `Pushed <sha>` on its own line.

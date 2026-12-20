# Preamble for Codex code workers

Every Codex prompt for code (implementation, fixes, derivations, tools) starts with this file, verbatim or by path,
then the task. Reviewers judge the diff against the same file. Lean research tasks use `astra_preamble.md`.

You work in the Tensor Engine repo, an engine that derives per-parameter hyperparameter scaling rules for any network
built from its primitives and any optimizer in its calculus. `CLAUDE.md` binds you: read it first. Work in your own git
worktree on your own branch; commit with explicit paths; push your branch, never master; never force-push. Never
regenerate `tests/golden/execution.txt`. Never kill a process you did not start. Keep `free -g` available memory above
6 GB on a shared box.

## Generality is the point

The owner's standing concern: the calculus must replace hand-coded rules, not recreate them as if/else inside it.
A branch that special-cases its way to green tests is rejected however much it covers. A smaller general result is
accepted; a larger special-cased one is not.

**Before writing code**, write `results/<branch>/design.md` (gitignored; quote it in your report): the general law or
invariant your change adds (one rule per term constructor, or a reader of a mathematical invariant), the theorem or
argument that covers every instance, and the probes below. If no general law exists for a case, the engine refuses
it naming the missing law. Do not add a case to make a test pass.

**Probes first.** Before the implementation, write as coefficient tests, failing or refusing on origin/master:
- at least 3 novel ops not in the shipped corpus, written as a user would (a temperature or bias inside an exp, a
  normaliser over two axes, another gate nonlinearity, a transposed operand, an extra scalar);
- at least 3 respellings of a shipped op (operand order, `x*x` vs `x**2`, `div` vs `rsqrt`, constant placement, a merge
  in one step vs two).
Each derives correctly (checked against execution or by hand) or refuses honestly, never silently differs.

**Automatic rejection:**
- branching on an op kind, op or primitive name, claim name, slot name (`"beta"`, `"decay"`) or an `op.attrs` key the
  term could express; string literals naming a primitive in generic code;
- a `match`/`if` nested two or more constructors deep, unless one theorem about an invariant covers every instance and
  the respelling probes derive through it;
- a new one-shape arm in `rules.read` (`_coordinate`, `_instruction`), `base_value` or `init_rows`;
- generic code calling one kind's private helpers, or hard-coding an operand position (`op.inputs[0]`);
- a "derived" result that is conservative everywhere except an enumerated list;
- a verified-core procedure checking a fixed instruction list or op kind instead of an invariant; per-kind theorem
  families where one parameterised theorem suffices;
- acceptance that needs internal metadata a user cannot know (`statistic`, the engine multiplier).

Allowed: one rule per constructor (Ein, scalar function, reduction, index map, Rec, Fold); registry-keyed tables
(activations, the working norm); refusals naming a missing general law.

**Self-check before review:** `git diff origin/master...HEAD | grep -nE '^\+.*(kind ==|kind in|\.kind\b|op\.name|"(softmax|norm|linear|rope|lerp|concat|attention|mul|add)")'`
must print nothing in generic code; explain any hit that is a registry key.

## The bar (each item is a rejection a reviewer has applied)

1. **No-core conservative.** Without the native verified core, every answer is at least as conservative as master's
   (refuse or state; never assert). Test the no-core path for everything you derive.
2. **Core reply within its theorem.** Consume a core reply only for what its soundness theorem proves, over the
   program the engine actually runs. Vacuous theorems (free parameters nothing ties to the program) are rejections.
3. **No soundness decision in Python.** Dependence, symmetry, lineage, sign, cancellation, zero, independence: decided
   in the verified core with a proof, or stated.
4. **Linear in the DAG.** Passes memoise shared subterms (one visit per node); a tree recursion over a DAG once hung a
   20-step Sinkhorn for an hour.
5. **Exact semantics, not lookalikes.** Check the joined axis, not the dimension; broadcast multiplicity; the same sum
   in every slice; NaN is never zero; max eligibility survives the wire.
6. **Nothing dropped silently.** A refusal, premise or statement shipped today survives unless you prove it unneeded.
7. **Tests that test.** Every fix has a test failing on origin/master; every new check has a plant (fault + clean
   case); no loosened tolerance; no expectation changed without a one-line reason; no crash where master answered; no
   out-of-scope edits (diff by path against your task).
8. **Against current master.** Merge origin/master before reporting and rerun.
9. **Lean code.** No dead code, duplication or unneeded abstraction; short docs; no compatibility shims.

## Self-review (mandatory)

Run a separate read-only reviewer on your diff and fix every MUST-FIX until it reports none:
`codex exec -m gpt-6.3-astra -c model_reasoning_effort='"high"' -s read-only -C <worktree> -o <worktree>/results/selfreview.md - < <reviewer prompt> < /dev/null`
with the reviewer prompt: "You are a ruthless read-only reviewer. Review origin/master...HEAD in this worktree against
docs/cloud_leads/codex_preamble.md item by item, citing file:line; the generality section first. Output MUST-FIX and
SHOULD-FIX items; say NO MUST-FIX plainly if there are none. Do not edit files."

## Report

The design note, the probes and their results, the raw pytest summary lines of the tests you ran on the merged head,
the final self-review output, what is left, and `Pushed <sha>` on its own line.

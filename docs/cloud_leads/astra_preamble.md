# Preamble for astra stretch tasks (Codex Cloud)

You are proving a research result in Lean 4 + Mathlib for the Tensor Engine repo, a μP-family engine that derives
per-parameter hyperparameter scaling rules. `CLAUDE.md` is binding: read its goal, theory-only rule, design principles
and "Formal work verifies the engine". Then read `docs/formalization.md`, `docs/cloud_tasks.md` ("Statement quality bar"),
and the existing proofs your goal builds on (named in the task).

**Setup.** If Lean is missing, install elan with the toolchain in `formal/lean-toolchain`, then run `lake exe cache get`
in `formal/`. Build with `lake build` from `formal/`. Install the Python requirements and pytest if you add or touch
tests.

**Rules.**
- No `sorry`, no new axioms, no `native_decide`. Every headline theorem gets `#print axioms` showing only `propext`,
  `Classical.choice` and `Quot.sound`.
- Statements must be nondegenerate. Give a witness where every hypothesis holds and the conclusion is nontrivial.
  Hypotheses must never restate the conclusion. Prose must never claim more than the Lean statement.
- Tie the result to the shipped engine where the task asks. Add claims through `tensor_engine/claims/` and regenerate
  with `python -m tensor_engine.claims --write` if you add any.
- Reuse the existing machinery; don't duplicate it. Keep the code lean and the docs short.
- Never regenerate `tests/golden/execution.txt`.
- Label everything as proved in Lean, proved on paper only, or numerical evidence.

**What done looks like.**
- Commits on top of the base branch.
- Short entries in `docs/formalization.md` and `docs/todo.md`: each open piece with its first missing lemma.
- A final message giving:
  - what is proved, with the exact Lean names and hypotheses;
  - what is open, with the first missing lemma;
  - the `lake build` result line;
  - the summary lines of any tests you ran.

If the stated goal is false, prove the true version and give the counterexample. That is a result, not a failure.

**Beyond the targets.** Once the goals are done, or provably out of reach, keep going on whatever is most valuable for
the engine: remove hypotheses, make constants explicit, generalise the class (activations, optimizers, architectures),
and tie the result more directly to the rules `derive_for` emits.

The task follows.

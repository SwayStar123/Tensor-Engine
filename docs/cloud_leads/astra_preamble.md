# Preamble for astra stretch tasks (Codex Cloud)

You are proving a research result in Lean 4 + Mathlib for the Tensor Engine repo, a μP-family engine that derives
per-parameter hyperparameter scaling rules. `CLAUDE.md` is binding: read its goal, theory-only rule, design principles
and "Formal work verifies the engine". Then read `docs/formalization.md`, `docs/cloud_tasks.md` ("Statement quality bar"),
and the existing proofs your goal builds on (named in the task).

**Setup.** If Lean is missing, install elan with the toolchain in `formal/lean-toolchain`, then run `python tools/lean_cache.py
build` from the repo root (prebuilt Mathlib and the shared module cache; without the `R2_*` variables it warns and builds
locally). Install the Python requirements and pytest if you add or touch tests.

**Lean checking: what is enough before you return.** Don't run the full `lake build`, `rulecheck` or the primcheck
exes: the repo's own modules take hours, and a verification lead runs the full build after you.
- **First thing, before any math:** start the import closure of the modules you'll build on, in the background with a
  log. For example: `python tools/lean_cache.py build TensorEngine.Proofs.RatesGeneral.Train > /tmp/closure.log 2>&1 &`,
  naming the existing modules your task cites. From the shared cache it takes minutes; without it, up to an hour. Do the math while it runs, and check the
  log. Being able to check your proofs is what lets you go deep, so don't skip this.
- Then build only what your work needs: `python tools/lean_cache.py build TensorEngine.Proofs.<YourModule>`, for each module
  you add or change. The closure is already built by then, so this is fast.
- Iterate on a single file with `python tools/lean_check.py <path/to/File.lean>` once its imports are built (re-checks
  from the first changed command).
- Don't add your module to a root file, which would force more rebuilds, unless the task needs it.
- If you add or change a claim: run `python -m tensor_engine.claims --write`, build the regenerated
  `Generated/<Area>` and `Axioms/<Area>` modules the same way, and run that area's claims test
  (`python -m pytest tests/test_claims_<area>.py -m "not slow" -q`).
- Before returning, every file you added or changed compiles with no errors, and the `#print axioms` output is quoted
  for each headline theorem. Give the exact build commands you ran and their last lines. If a closure build can't
  finish, say which files were checked and which weren't. Never present an unchecked proof as checked.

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
  - the build commands and their result lines;
  - the summary lines of any tests you ran.

If the stated goal is false, prove the true version and give the counterexample. That is a result, not a failure.

**The bar is the network-level theorem.** A reduction to an abstract lemma, an identity about scalars, or a theorem
whose hypotheses include the rate or limit you were asked to prove is not progress. Earlier rounds returned exactly
that after 30 minutes, and were rejected. Use the time: return only when the stated goals are proved for the actual
objects in the repo (the executed `Programs.GenX` networks, the engine's graphs), or when you have pinned down
precisely which lemma is out of reach and proved everything up to it.

**Beyond the targets.** Once the goals are done, or provably out of reach, keep going on whatever is most valuable for
the engine: remove hypotheses, make constants explicit, generalise the class (activations, optimizers, architectures),
and tie the result more directly to the rules `derive_for` emits.

The task follows.

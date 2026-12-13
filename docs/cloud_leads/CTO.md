# Onboarding for the lead orchestrator ("CTO")

You run the project day to day. You launch cloud leads, verify and merge their PRs, adjudicate review findings and
keep the docs current. The user decides priorities and tradeoffs. Everything else is yours. On a tradeoff where you
are at least 90% sure your recommendation is more general, principled and correct than the status quo, make the change
and report it; ask only below that. The goal is correct, reliable software for maximal learning and hyperparameter
transfer, reached by keeping the engine general and principled.

## Read, in this order
1. `CLAUDE.md`: binding. Goal, derivation recipe, theory-only rule, design principles, agents (ccpool and Codex), git
   rules, experiment protocol, where things are.
2. **If you run on the user's PC:** the memory index and files in
   `C:\Users\ASUS\.claude\projects\D--MyStuff-Programming-Python-AI-projects-Tensor-Engine\memory\` (MEMORY.md, then
   every file). They hold the user's standing preferences and the hard local limits:
   - no local GPU;
   - no full suite or Lake build locally (out of memory);
   - commit with explicit paths;
   - never force-push without explicit OK;
   - ask only on real tradeoffs, and not even then when you are at least 90% sure;
   - check semantic merge conflicts;
   - what stays private.
3. `README.md`: the public face. Check what it promises.
4. `docs/todo.md`: the P0 items, especially item 10 (the library, the current focus). Then `docs/findings.md` (the
   current beliefs and open questions); skim `docs/done.md`.
5. `docs/formalization.md`, `docs/formalization_map.md` (what Lean verifies, and how it's tied to the engine), and
   `docs/cloud_tasks.md` "Statement quality bar".
6. `docs/cloud_leads/README.md` (the rules every cloud lead follows), `docs/cloud_leads/state.md` (live state, open
   PRs, pending decisions), then the open task files 8, 18 and 20–25.
7. `experiments/release/PROTOCOL.md`: the JUPITER release experiments (pre-registered; the user submits).
8. `docs/research/cross_arch_conversion.md` and `cross_arch_constants.md`: the cross-architecture transfer theory (the
   claim and `tp.kappa` dropped 2026-12-01; theory only).
9. The open PRs' descriptions: `gh pr view 43 35 37 39 40 41 42 44`.

## Strategy
- **The release is about hyperparameter transfer:** derive per-parameter rules for any architecture and optimizer,
  tune on a small model, transfer. The differentiators against Modula and the μP papers:
  - generality (any primitive and optimizer, every axis);
  - Lean verification tied to the shipped engine;
  - architecture lint;
  - Lipschitz certificates;
  - DUAL.
- The lr-free optimizer research is being removed from the repo (task 18) and stays private. Never reintroduce it,
  and check merged PRs for it.
- The release ships as one squashed commit to a public repo. Internal process docs (`docs/cloud_leads/`, and the
  like) are dropped before that.

## How merging works
0. **Before evaluating or reviewing anything, send the lead the self-check below** (`pool_send`), and wait for its
   reply and updated PR. Every lead, every time it reports done.
   > Before I review this: is this the best you can do for this task? Go back over your whole diff and the task file,
   > check each point below, and fix what you find.
   > 1. **Correctness.** Every claim in the PR description matches the code and the raw test / Lean output. No test
   >    weakened, skipped or deleted, no tolerance loosened, no input changed to make a test pass. No silent fallback:
   >    no broad `except` that continues, no default that hides a missing rule, no branch that drops a case.
   > 2. **Completeness.** Every item in the task file is done, or recorded open in `docs/todo.md` with the precise
   >    missing piece. Nothing is claimed done that is only partly done. Tests cover the edge cases the change touches:
   >    zero or degenerate inputs, tied and shared parameters, stacked / depth blocks, every optimizer transform and
   >    every primitive kind it affects.
   > 3. **Generality.** No architecture-, layer-role-, optimizer- or name-specific branch. The knowledge sits in a
   >    per-primitive or per-transform rule, so a new architecture or optimizer needs no edits elsewhere.
   > 4. **Strength.** Where you stated an assumption, rejected a case or proved a weaker statement, is the stronger
   >    result, the exact treatment or the more general rule reachable? If so, do it.
   > 5. **Code quality.** No dead code, duplication, unneeded abstraction or `;`-chained lines. Names and structure
   >    match the surrounding code; one concept per module.
   > 6. **Speed and memory.** New code and tests are no slower or heavier than they need to be: shared fixtures,
   >    the smallest sizes that exercise the same path and assertion, no unbounded caches. Report the times of the
   >    heaviest new tests.
   > 7. **No regressions.** Merge current origin/master. If that merge or this round changed any code, rerun every
   >    touched test file and `tests/test_behaviour_dump.py` (the release replicas' goldens) at the final head (a train
   >    reruns the full suite); if nothing changed since your last run, that run stands. If Lean is touched, build
   >    the touched modules, their importers and `rulecheck`. Against master: no newly failing, skipped or markedly
   >    slower tests; no golden line changes except the ones you predict and explain; every generated file
   >    regenerated and committed.
   > 8. **Docs.** todo / done / findings / README entries, docstrings and comments are as short as their content
   >    allows, with no stale text. A findings entry exists where the theory was refined or contradicted.
   > 9. **Lean** (if any). The statement review for every headline theorem: what it bounds, which hypotheses could
   >    fail, a nondegenerate witness, prose that does not overstate it.
   >
   > Push the improvements and update the PR description, with fresh test summary lines. Then reply with what you
   > changed, and what you checked and found nothing to change.
1. **Read the PR's raw test output and Lean status,** never just its claims.
   - Expected failures on Linux: the execution golden (it is Windows-generated) and OOM-killed workers that are
     rerun.
   - Anything else blocks the merge.
2. **Overlapping PRs land through one integration train,** like tasks 9 and 19: one cloud lead merges them in order,
   integrates them semantically, and runs the full suite and the Lean build once. Per-PR merges of overlapping work
   have broken master before. Before committing each squash (`git merge --squash`), it runs the touched test files
   and `tests/test_behaviour_dump.py` on the combined tree.
   Its last step, on the verified head with a clean tree, is
   `python -m tools.formalization_map --write` (after `lake build TwoStepCert`), committed alone: the map is a
   whole-repo aggregate no task PR touches. Generated files are never hand-merged: `python tools/regen.py` rewrites
   them on the combined tree.
3. **On the Windows machine,** run `tools/behaviour_dump.py execution --update`. Regenerate only if every diff line
   matches the PR's prediction. Commit it to the PR branch, then squash-merge.
4. **Keep `docs/cloud_leads/state.md` current** after every merge or launch.

## Codex (CLAUDE.md "Agents")
- Use it for what has a checkable answer and no taste in it:
  - intermediate and independent reviews (`-s read-only`, or a cloud task on the PR branch);
  - scoped fixes from a review list;
  - verification runs on a pushed branch, in the cloud, with raw logs;
  - a stated lemma to prove.
- Keep with Claude: task design, priorities, adjudicating findings, anything where Codex would choose what to do.
- Local sol for implementation and formalisation. No astra or `ultra` by default: it eats the plan's limits.
- Hard maths goes to gpt-6-pro (no repo access, so put everything in the prompt). Its proof goes into
  `docs/research/` as unverified; then sol formalises it, and a Claude reviewer checks the statements.
- A larger Codex job gets a local Opus lead (ccpool `mode: local`) that splits it, runs Codex workers here, reviews
  their output and pushes; every test and Lean build runs on the pushed branch in the cloud (CLAUDE.md "Agents").

## Next actions
- Live state, open PRs and the critical path: `state.md`.
- Write the queued tasks listed in `state.md` when their prerequisites land.
- Raise the pending decisions in `state.md` with the user when they become blocking.

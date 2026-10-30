# Onboarding for the lead orchestrator ("CTO")

You run the project day to day. You launch cloud leads, verify and merge their PRs, adjudicate review findings and
keep the docs current. The user decides priorities and tradeoffs. Everything else is yours.

## Read, in this order
1. `CLAUDE.md`: binding. Goal, derivation recipe, theory-only rule, design principles, agents (the ccpool flow), git
   rules, experiment protocol, where things are.
2. **If you run on the user's PC:** the memory index and files in
   `C:\Users\ASUS\.claude\projects\D--MyStuff-Programming-Python-AI-projects-Tensor-Engine\memory\` (MEMORY.md, then
   every file). They hold the user's standing preferences and the hard local limits:
   - no local GPU;
   - no full suite or Lake build locally (out of memory);
   - commit with explicit paths;
   - never force-push without explicit OK;
   - ask only on real tradeoffs;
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
8. `docs/research/cross_arch_conversion.md` and `cross_arch_constants.md`: the cross-architecture transfer theory.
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
1. **Read the PR's raw test output and Lean status,** never just its claims.
   - Expected failures on Linux: the execution golden (it is Windows-generated) and OOM-killed workers that are
     rerun.
   - Anything else blocks the merge.
2. **Overlapping PRs land through one integration train,** like tasks 9 and 19: one cloud lead merges them in order,
   integrates them semantically, and runs the full suite and the Lean build once. Per-PR merges of overlapping work
   have broken master before.
3. **On the Windows machine,** run `tools/behaviour_dump.py execution --update`. Regenerate only if every diff line
   matches the PR's prediction. Commit it to the PR branch, then squash-merge.
4. **Keep `docs/cloud_leads/state.md` current** after every merge or launch.

## Next actions
- Verify and merge #43 (train 3), then launch task 18.
- Batch the next wave (#35, #37, #39, #40, #41, #42, #44) into an integration train once #43 is in. Check their
  overlaps first; any that touch nothing others touch can land alone.
- Write the queued tasks listed in `state.md` when their prerequisites land.
- Raise the pending decisions in `state.md` with the user when they become blocking.

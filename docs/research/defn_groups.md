# Defn kind groups: landing `pc/wave1` in pieces

Source: `pc/wave1` (`af9dcc3717`, on master `a30fbb6c31`), which gives all 44 kinds a Defn term. G0 (foundation: `defn/*`,
`Core/Term*.lean`, `Core/Scalar*.lean`, base.py term-derived defaults; `add` and `reshape`) is on master. Every
`defn/*` module the kinds import is in G0, so each group depends only on G0 plus the kind imports listed below.
All 44 kinds still have hand-written hooks: the allowlist (`tests/primitive_hooks.json`) shrinks as groups land.

| Group | Kinds | Kind imports from other groups |
|---|---|---|
| G1 elementwise | act, bias, dropout, gain, lerp, mul, norm, offset, residual, scale, stop_gradient, stream, stream_map, zero | none |
| G2 matrices | linear, grouped, shortconv, mix, hyper_residual, route | route → act (G1), depth_read (G4); grouped → depth_read (G4) |
| G3 attention | attend, softmax, keymask, feature_softmax, sink_softmax, score_bias, rope, pool, sinkhorn, contract | score_bias → bias (G1); pool → linear (G2); feature_softmax → route (G2), depth_read (G4) |
| G4 depth | depth_push, depth_read, depth_stack, scan, delta_rule | delta_rule → act, norm (G1); depth_read → stream (G1) |
| G5 moves | expand, feature_reduce, position_reduce, spatial_pool, spatial_transform, unfold, concat | position_reduce, spatial_transform → offset (G1); concat → keymask, softmax (G3) |

An import is of the master module, which exists already: a group needs another group landed first only where its
kinds read a hook the other group's port changes (check the imported names against the other group's diff). G1 has
no such import, so it can land first and in parallel with any group. G1 (taken by the operation-calculus lead) makes
`Primitive.elementwise` a derived method and moves `AddedParameter`'s zero/changes/sums rules onto terms: `score_bias`
keeps hand rules of its own until G3 ports it.

**Files every group edits** (conflict on merge; resolve toward master, never union-merge):
`tensor_engine/primitives/base.py`, `tensor_engine/defn/*` (wave1's copies are older than master: port the semantic
delta a kind needs, not the file), `tests/primitive_hooks.json` (delete only your kinds' entries), `tests/defn_corpus.py`,
`tests/test_defn.py` (`KINDS`), `tests/plants/*`.

**Per group**, from master: apply the wave1 diff of its kind files (`git diff a30fbb6c31 af9dcc3717 -- <kind files>`),
port the helpers they need, delete the overrides the term replaces and their allowlist entries, add each kind to the
defn corpus and `test_defn` KINDS. A derived ≠ shipped difference is the fix, explained in the PR, unless it is a
soundness loss. Known cases: todo R10 "cases the derivation must get right"; wave1 failures per kind in
`handoff/primitive-calc.md` (branch `handoff-primitive-calc`).

**Lessons from G0:** a term that disagrees with a hand-written hook it does not replace crashes (`index_map` vs a
derived layout): derive both or neither. The verified-core cross-checks (`reads.covers_members`, …) now run on every
kind with a term; a refusal there that master did not raise is usually a master bug (G0: a row-major regroup into a
route was read dense), not a reason to bypass the core. The linear rule set's parts live once, in `defn.matrix` (read them as `matrix.X`;
`primitives.linear` only binds them for the generated Lean). `RuleSet.source` marks instruction transfers only: setting
it on a hand rule set breaks every op of that kind. Run every generator (`claims`, `rulelang`, `solver_certificates`,
`coefficient_certificates`, `gen_rulecheck_claims`) on the landing head: a changed derivation renumbers certificate
witness rows. What an instruction needs beyond its rules (`stated`, `decided`) goes on its `defn.rules.Transfer`, not on
the kind (G0 moved delta_rule's `decided` there). Run heavy jobs one at a time on a 15 GB box: two pytest runs, or a lake
build beside one, OOM-kill workers.

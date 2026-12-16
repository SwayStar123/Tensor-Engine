# Handoff: Defn terms lead (operation calculus)

## On master
- G0 and G1 (earlier): act, add, mul, scale, offset, bias, gain, lerp, stop_gradient, zero, dropout, reshape, stream,
  stream_map, residual, norm, route, delta_rule, linear, attend.
- Batch 1, 634be7d386: G2 (grouped, shortconv, mix, hyper_residual) and G3a (softmax, keymask, feature_softmax,
  sink_softmax, score_bias), plus the rule-model migration note in docs/research/defn_groups.md. Allowlist 1,352 -> 1,264.

## Batch 2 LANDED as ca88e7f2c2 (allowlist 1,136). Old notes:
## Batch 2: G3b (rope, pool, contract), G4 (depth_push, depth_read, depth_stack, scan), G5 (expand, feature_reduce, position_reduce, spatial_pool, spatial_transform, unfold, concat)
- All three are reviewed and re-reviewed, and APPROVED. Branches: pc/l-g3b 41cd3968aa, pc/l-g4 f669b47831 (which contains
  G5), pc/l-g5 ef1f506f29.
- `pc/batch2` (239a6ad35c) merges all three on top of batch 1's pre-squash branch. Its fixes:
  - the floor proof `simp [top]` in `Proofs/Core/ScalarSignals.lean` (master's H1 `.red` change broke G4's repair);
  - the stale `NONVANISHING["feature_reduce"]` removed (the term multiplies by 1/count);
  - test_core builds its transformers before disabling the core.
- Current landing tree: `pc/batch2-land2` (5d78ed13c3) on master 20eea5ab08 (H1 batch 3 resolved: hand `affine` dropped for 6 kinds whose core-derived affine is True; kept for position_reduce and spatial_transform, derived False on some ops). Allowlist 1,249 -> 1,136. Superseded: `pc/batch2-land` (8378b381e8), origin/master at f8b108119c plus `git diff pc/batch1 pc/batch2`,
  34 files, allowlist 1,264 -> about 1,157. To land:
  1. Wait for its check to pass: core build; lean build of ScalarSignals, ScalarReply and Axioms; the generators;
     test_core, test_soundness, test_primitive_hooks, test_defn, test_scalar_domain. The full batch set ran on pc/batch2
     (`31 failed, 2878 passed`). Every failure was either a known master failure or one of the three fixed above.
  2. Squash it onto master: `git commit-tree <tree> -p origin/master`, then a normal push. If master moved, re-apply
     `git diff pc/batch1 pc/batch2` onto it with `git apply -3`.
     The allowlist (`tests/primitive_hooks.json`) merges as sets: result = ours ∩ theirs ∪ each side's additions.
     Never add entries.
- Sinkhorn has no term. Its unrolled term makes the core's `reads` exponential in iters; it needs memoised reads or a
  bounded scan term (todo R10).

## Master failures from batch 1 (mine; fix first)
- `test_defn_reads::test_term_names_the_sum_rule_sums`, 13 softmax cases. `term.softmax` does not stop its max shift, so
  the term names two backward key sums where the kernel has one. Fix: `Stop(shift)` in `term.softmax`, plus the core's
  key recogniser (`scalar.keys`) reading through `stop`. Without the core change, every transformer refuses to build.
  A worker was on branch `pc/softmax-stop` (may not be pushed yet). Spec: wrap the shift after the sink max; probe that
  the key views, floored and the zero hooks are unchanged.
- `test_core::test_every_core_function_falls_back_conservatively`: without the core, softmax's key view is unknown, so
  attention models refuse to build (naming the core). This is fixed on pc/batch2 (test_core edit).
- Batch 1's file list missed test_defn_reads and test_core. Always include every test_defn_* and test_core.

## Known master failures (not ours)
test_primitives scale/alignment/shortconv×3; test_precision_accumulation forward sums; test_plants laws×5,
scalar `_encode.instruction`, scale/dropout predict, frontend check_multiplier, weight_gradient (spans=WIDE),
torch_optim `_validate`; test_code_check (laws, scalar, step_damping); test_defn_axes other0; test_executor tied_weight
[adam]/[sgd] (sometimes).

## Step 2: the term-to-rule selector (mine, per the owner)
- Design (Opus, read-only). 16 summary-declared kinds: the G1 ten, plus stream, residual, stream_map, norm, route and
  delta_rule. The scalar-program wire selects the rule once three token refinements exist:
  - `fac` versus the `leaf 0 0 0 0 1` buffer;
  - `draw inverted|other`;
  - `bc`/`crop` split from `patch`.
  Lean `Core/Select.lean`: `select : Program -> Except String Summary`, `Shape`, `select_sound`, and
  `Gen.summaryRules`. Call sites: Cert.lean 207/208/214/547, Attained.lean 409/415, CertData.lean 274.
  Generate `Gen.kindSummary` (rfl per kind) so the ~227 RuleCheck/AbsInt `op.kind` hypotheses keep unfolding.
- Order: step 6 (lead a32a0e18) first puts `prog=` (the scalar program) on the op line. Then the switch.
- `pc/select` 65b7eb0ddf (pushed, unreviewed; its locked test job logs to /home/user/sel_tests.log): token refinements, Select.lean, select_sound, and one Python-Lean
  agreement test. No call-site switch until `prog=` is on the op line.
- Step 3 must use the new lead's `Core/TermEval` (`Term.eval`/`Term.vjp`, todo R10). Never write our own denotation.

## Traps
- A 4-core box: every heavy job goes under `flock /home/user/heavy.lock`. Workers must not run their own locked suites.
- Master moves hourly. H1 derives base hooks from terms, which changes newly termed kinds. Merge master and rerun the
  behaviour dump, or apply the batch diff onto master and run a short check.
- When a hand hook's comment says "goes when X has a term", probe the derived version first. score_bias `sum_rule`
  refuses (Pred table), so it was kept; `own_gains` derives equal, so it went.
- Without the core, `defn.keys` gives "unknown" for any key-labelled output, so attention refuses. That is accepted:
  conservative and naming the core.
- todo R10 holds the review follow-ups: the add floor with a raw operand, the provenance-only floor theorem, the
  no-core contract, grouped/score_bias hand rules, keymask/sink_softmax corpus gaps.

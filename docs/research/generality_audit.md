# Generality audit 2 (2026-11-06)

Task 88, ranked: what is hardcoded, narrower than its theory, or resting on an avoidable assumption. Detail per
finding: `generality_audit_detail.md`. `xfail X` = a strict xfail `GA2-<id>` in `tests/test_generality_audit_X.py`.
Effort: S < 1 day, M days, L a week+.

## 1. Wrong result
- **O-1a** range report omits the executed v on spheres and LAMB (`calculus.py:2859`). xfail calculus. S.

## 2. Silent overreach
- **O-1b** Adam on a raw sphere drops MOVING_BETA_STEP_BOUND (`sde.py:511`). xfail calculus. S.
- **O-3** slow Orthogonal's lag lift uses momentum 0.95, not beta1 (`calculus.py:1781`). xfail calculus. S.
- **S-2** sampled multi-axis rules never state it (`solve.py:3496`). xfail solver. S.
- **P-3a** a score scale drops stated `uniform head scores` (`attend.py:49`). xfail primitives_a. S.

## 3. Missed coverage
- Absolute init-gradient averaging over the declared loss-level P_eff is absent from the legacy per-use baseline.
  Pool conformance records its common P_eff^-1/2 gap; adding it globally changes uniform-count graphs, so it needs a
  separate baseline-convention change rather than an exception for pools or a silent uniform-count exemption.
- Growing score-bias tables remain refused: a finite index table supplies no row-exposure law as queries/keys grow
  (an exact offset and a saturated bucket have different powers). Growing spatial windows need their Jacobian rules.
- Exact-zero logits inherit their source's finite scale bound: a second uniform pool after a shrinking average gets
  a false vanishing-logit diagnostic. `test_nested_pool_counts_compose_with_an_equivalent_single_pool` records it;
  missing: regime applicability at an exact zero, distinct from its nonzero terms' asymptotic scale.
- **P-3b** per-head score bias behind a scale read live (`bias.py:118`). xfail primitives_a. S.
- **P-4** routed bias ignores the k/N member share (`bias.py:73`). xfail primitives_a. S-M.
- **O-4** normalise-after-filter forced to fixed memory (`calculus.py:2863`; task 79). xfail calculus. M.
- **O-1c** hybrid Adam on a raw sphere refused (`sde.py:493`). xfail calculus. S.
- **L-9** rule-check links miss the leaky_relu family (`OpInfo` carries no slope) and exp on a sub-Gaussian input.
  Open list `L9_OPEN` in lean tests. M.
- **S-1** stream fixed point iterated under a 200 cap (`solve.py:3795`). M.
- **Q-5** hand MoE and copy-deficit caps (`route.py:631`, `hyper_residual.py:409`; tasks 86, 37). M.
- **Q-10** Sinkhorn eps outside BOUNDED_LOGITS builds (`sinkhorn.py:101`; task 87). S.
- **P-5** softmax average restated as four claim families (`base.py:411`). M-L.
- **A2-2** `Stated.rank_one_lift` is a hand flag (`update_norms.py:401`). M.
- **F-1** module conformance backprops the output sum (`validate.py:824`; UD10). xfail frontend. Resolved in theory
  (findings 2026-11-08 'Conformance's cross-entropy...'): the linear loss −Σ t·y on both paths; landing needs the
  33 cross-entropy calibrations redone (`cl-audit-frontend-f1`). M.
- **F-4** norms matched by one text template (no isolable xfail). M.
- **F-12** elementwise maps by registry name (leaky_relu now a registry family, task 80). Open: classifying unknown
  maps by probe, which would leave them with no proved claim (L-1). M.
- **T-1** attention-mask zero-slot rule has no powered check (`test_attention_mask_signals.py:546`). M.
- **T-2** ~144 slope asserts with hand tolerances (`test_rule_findings.py:104`). L.
- **T-4** paper tables in tests (`test_calculus.py:120`). S-M.
- **T-5** factors pinned by name (`test_hf_transfer.py:337`, `test_frontend.py:3437`). S.
- **T-6** experiment roles from an lr sign (`release/arms.py:409`). S.
- **T-7** uncalibrated release / hf gate constants (`hf_transfer.py:56`; task 84). M.
- **T-8** hand lr / eps tables (`test_optimizer_state.py`). M.

## 4. Smell
- **P-6 / Q-9** unerrored fixed-seed constants (`constants.py:320`, `softmax.py:273`). S.
- **P-8** ~120 `Primitive` members, drifting hook clusters (`base.py`). L.
- **Q-6 / Q-7 / Q-8** route restates mix, shortconv restates grouped conv, nGPT residual is a flag. M.
- **Q-11** kind dispatch (`score_clip.py:99`, `own_rows.py:93`). S.
- **O-5** `StepForm` hand-lists three optimizers (`calculus.py:226`). M.
- **O-6** manifold / ball kinds dispatched by string (`torch_optim.py:41`). M.
- **O-7** dead or duplicate (`update_norms.py:483`, `torch_precond.py:11`). S.
- **S-3** verdicts as strings parsed back (`solve.py:2497`). S.
- **S-6** gauge encoded twice (`torch_model.py:102`). S.
- **A2-4** contradicting `activation_alignment` override unreported. S.
- **A2-5** desiderata stated when applicable, not binding (`solve.py:2728`). S-M.
- **A2-7** row provenance rebuilt by `mock.patch` (`nondegeneracy.py`). M.
- **F-10** growing table accepted added, refused multiplied. xfail frontend. S.
- **F-13** layout capability is one frontend table (`LAYOUT_OPS`), not declared per op: the lowering is an if-chain
  on fx targets with no per-op object to carry it (encoding constants and the `ROPE_BASE` fallbacks done, task 100). M.
- **F-6b** two stacks in one container refused: a concrete model's names map to stacks by container only (task 100). M.
- **F-14** `SMALL_SIZES` / `POWER_MARGIN` without a null (task 84). S.
- **T-3** no negative control per primitive conformance case. M.
- **T-9** `importorskip` silently skips corpus checks (`test_dropout.py:401`). S.
- **T-10** budgets measured on the data they gate (`test_rule_findings.py:468`). S.

## Carried from 2026-11-03 (checked still open)
- Three-build power law stated, not detected (`traced_power_law`).
- Drawn first steps read i.i.d. Gaussian rows (`FACTORED_GAPS`).
- `predicted_rms` omits finite-width terms (`_shared_input_ms`, `_own_row_approx`).
- `validate.bounds` ignores `Derivation.crossover_reach` (`HEAD_CHANGE`).
- Floor gate only synthetic; AttnRes signs and `TRANSIENT_CAP` underived; HDiT 3 seeds unchecked.
- `Transform` hooks per family; hand coverage lists (`VARIANTS`, `WITHOUT_OWN_CASE`); executor defaults restated.
- P0.9: seeded score_clip test (`test_update_norms.py:855`); Lean L4 / L5 / LC2 / LC3; UD3; G6.

## Closed
- Q-1 / Q-2 (task 108, group 1): use/loss position ratios normalize gradients and transport declared P_eff; growing
  means/sums derive. Open remainder: growing score-bias tables need an executed row-exposure law, not total counts.
- A2-3: fixed by the init-coherence change (`provenance.without_fixed`: a fixed-size W is one shared draw in W(Wᵀc)).
- A2-6: a vanishing norm input gets a crossover note (`solve._eps_crossovers`). S-4: not reproduced. L-4: a work item.
- Task 77: O-2 (declared counts read or checked), Q-3 (batch statistics pass no SCALE), Q-4 / P-1
  (`Primitive.derived_invariance` from `rescaling`), L-1 forward, L-2.
- Task 92 (#132): L-1 (every routed activation's executed op), L-1b, L-2 / L-2b (symbolic attribution), L-3, L-5
  to L-8.
- Task 80: F-8 (size-1 feature broadcasts).
- Fixed since 2026-11-03: `test_update_norms` hand slope, `test_routing.py:343`.
- P-2, P-7 (task 91): the delta rule's memory is min(seq, decay and erasure horizons); its init moments are exact
  under a stated law, a growing state refused.
- UD5: a `multiplier` marker is free along the stacks' depth axes too (`test_module_conformance`, `test_streammix`).
- Task 100: F-3 (sub lowered as add of a negation), F-5 (a module is a leaf only with a rule), F-6 (stacks paired by
  structure, anywhere), F-7 (a parameter tensor is one parameter), F-9 and F-8's MQA expand (copy axes from axis
  provenance), F-11.

# Generality audit 2 (2026-11-06)

Task 88, ranked: what is hardcoded, narrower than its theory, or resting on an avoidable assumption. Detail per
finding: `generality_audit_detail.md`. `xfail X` = a strict xfail `GA2-<id>` in `tests/test_generality_audit_X.py`.
Effort: S < 1 day, M days, L a week+.

## 1. Wrong result
- **O-1a** range report omits the executed v on spheres and LAMB (`calculus.py:2859`). xfail calculus. S.

## 2. Silent overreach
- **O-1b** Adam on a raw sphere drops MOVING_BETA_STEP_BOUND (`sde.py:511`). xfail calculus. S.
- **O-3** slow Orthogonal's lag lift uses momentum 0.95, not beta1 (`calculus.py:1781`). xfail calculus. S.

## 3. Missed coverage
- Growing `score_bias` tables stay refused: a literal index table carries no row-exposure law as positions grow
  (detail Q-2). S-M.
- A position-broadcast elementwise operand (`x(B,T,F) + c(B,F)[:, None]`, adaLN / FiLM) refuses: its backward sum
  over the broadcast positions is not carried (detail Q-1; strict xfail in `test_position_counts.py`). M.
- `zero(x)` inherits x's scale bound: zero logits after a shrinking pool get a false vanishing-logit issue
  (`test_exact_zero_logits_after_a_shrinking_pool_raise_no_regime_issue`, strict xfail). S.
- **O-4** normalise-after-filter forced to fixed memory (`calculus.py:2863`; task 79). xfail calculus. M.
- **O-1c** hybrid Adam on a raw sphere refused (`sde.py:493`). xfail calculus. S.
- **L-9** rule-check links miss the leaky_relu family (`OpInfo` carries no slope) and exp on a sub-Gaussian input.
  Open list `L9_OPEN` in lean tests. M.
- **S-1** fixed points iterated under caps where no exact solve covers them. `MAX_STREAM_ITERATIONS` caps the
  rounds and sweeps of `solve._sweep` (the forward / stream sweep: copy-deviation rounds, each round's
  `_sweep_changes`), stream noise (`_propagate_noise`) and gradients (`_backward`); `INTERIOR_SWEEPS` caps the
  interior and growing-piece refusals in `_sweep_changes` once `_least_fixed_point` refuses; `PROBE_SWEEPS` the
  crossover probes. Reported unsettled, never returned as rules. M.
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
- **S-6** gauge encoded twice (`torch_model.py:102`). S.
- **A2-4** contradicting `activation_alignment` override unreported. S.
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

- **Routed lookup** refuses (task 108 g2): its row gradient needs the routing's dependence on the looked-up id (id share times k / N when independent; all or none of the id's positions when the router reads the id's embedding), which structure does not give.

## Closed
- Q-1 / Q-2 (task 108, group 1): per-tensor position counts; each parameter use reads P_use / P_loss and its
  transported P_eff. Growing score-bias tables stay open (above).
- Group 5 (task 108): S-3 (`assumptions.Verdict` built where a multi-axis check is decided, read by kind),
  S-2 (`coupled rules sampled` on each rule reading a sampled rule, and its export), A2-5 (a desideratum stated, on an axis
  or ray whose enforced solution was returned, on the rules dropping it alone moves; `Derivation.enforced` by desideratum), A2-7
  (rows and rule calls logged by the LP context, `solve.row_log` / `solve_log`; no `mock.patch` or row regex).
- P-3a / P-3b (task 108 g2): the score statement and the per-head bias invariance read the contractions behind the scores
  by `base.pairwise_contractions` (through any pair-keeping op); with several, the statement is stated if any meets the head-axis condition.
- P-4 (task 108 g2): `base.weight_gradient` reads the member share k / N (`support_over`), so every parameterised
  primitive behind a route counts it; no derivation-golden line changes.
- Confirmed on master by their tests (task 108 g2): Q-3, Q-4 / P-1, A2-3 (`test_gram_roundtrip_on_a_trained_input_keeps_ws_rule`),
  fuzzer A6.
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

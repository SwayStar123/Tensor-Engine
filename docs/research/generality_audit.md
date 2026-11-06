# Generality audit 2 (2026-11-06)

Task 88, ranked: what is hardcoded, narrower than its theory, or resting on an avoidable assumption. Detail per
finding: `generality_audit_detail.md`. `xfail X` = a strict xfail `GA2-<id>` in `tests/test_generality_audit_X.py`.
Effort: S < 1 day, M days, L a week+.

## 1. Wrong result
- **Q-1** pre-pool gradient at compression^-1 (`pool.py:259`); in todo "Per-position lineage". xfail primitives_b. L.
- **P-2** undecayed delta rule gets fixed memory: W_v loses seq^-1 (`delta_rule.py:312`). xfail primitives_a. S.
- **O-2** `rank="full"` not checked by `read_rank` at base counts (`calculus.py:1565`; task 77). xfail calculus. S-M.
- **Q-3** BatchNorm / GroupNorm declared SCALE invariant: false cancellation (`norm.py:158`). xfail primitives_b. S.
- **O-1a** range report omits the executed v on spheres and LAMB (`calculus.py:2859`). xfail calculus. S.

## 2. Silent overreach
- **O-1b** Adam on a raw sphere drops MOVING_BETA_STEP_BOUND (`sde.py:511`). xfail calculus. S.
- **O-3** slow Orthogonal's lag lift uses momentum 0.95, not beta1 (`calculus.py:1781`). xfail calculus. S.
- **S-2** sampled multi-axis rules never state it (`solve.py:3496`). xfail solver. S.
- **P-3a** a score scale drops stated `uniform head scores` (`attend.py:49`). xfail primitives_a. S.
- **L-1** act claims cited for activations outside their Lean statements (`act.py:43`). xfail lean. M.
- **L-2** attainment borrows other activations' rows (`claims/attainment.py:94`). xfail lean. S.

## 3. Missed coverage
- **Q-4 / P-1** SCALE invariance not derived from `rescaling` (`base.py:784`; A6, task 77). xfail primitives_a, _b. S-M.
- **P-3b** per-head score bias behind a scale read live (`bias.py:118`). xfail primitives_a. S.
- **P-4** routed bias ignores the k/N member share (`bias.py:73`). xfail primitives_a. S-M.
- **Q-2** growing means with upstream parameters refused (`position_reduce.py:84`). xfail primitives_b. M.
- **O-4** normalise-after-filter forced to fixed memory (`calculus.py:2863`; task 79). xfail calculus. M.
- **O-1c** hybrid Adam on a raw sphere refused (`sde.py:493`). xfail calculus. S.
- **L-3** proved AbsInt lower moments unread (`claims/positivity.py:659`; A4). xfail lean. M.
- **S-1** stream fixed point iterated under a 200 cap (`solve.py:3795`). M.
- **Q-5** hand MoE and copy-deficit caps (`route.py:631`, `hyper_residual.py:409`; tasks 86, 37). M.
- **Q-10** Sinkhorn eps outside BOUNDED_LOGITS builds (`sinkhorn.py:101`; task 87). S.
- **P-5** softmax average restated as four claim families (`base.py:411`). M-L.
- **A2-2** `Stated.rank_one_lift` is a hand flag (`update_norms.py:401`). M.
- **F-1** module conformance backprops the output sum (`validate.py:824`; UD10). xfail frontend. M.
- **F-3** float subtraction unsupported. xfail frontend. S.
- **F-4** norms matched by one text template (no isolable xfail). M.
- **F-5** every `torch.nn` module is an fx leaf. xfail frontend. M.
- **F-6** stacks found only via integers in parameter paths. xfail frontend. M.
- **F-7** a reused module shares weights, not bias / norm gain. xfail frontend. S.
- **F-8** size-1 feature axis does not broadcast (task 80). xfail frontend. M.
- **F-9** `repeat_kv` with n_kv == n_rep misread. xfail frontend. S.
- **F-12** elementwise maps by registry name (task 80). xfail frontend. M.
- **UD5** `frontend.multiplier` along depth axes (`frontier_primitives.md`; task 87). M.
- **T-1** attention-mask zero-slot rule has no powered check (`test_attention_mask_signals.py:546`). M.
- **T-2** ~144 slope asserts with hand tolerances (`test_rule_findings.py:104`). L.
- **T-4** paper tables in tests (`test_calculus.py:120`). S-M.
- **T-5** factors pinned by name (`test_hf_transfer.py:337`, `test_frontend.py:3437`). S.
- **T-6** experiment roles from an lr sign (`release/arms.py:409`). S.
- **T-7** uncalibrated release / hf gate constants (`hf_transfer.py:56`; task 84). M.
- **T-8** hand lr / eps tables (`test_optimizer_state.py`). M.

## 4. Smell
- **P-6 / Q-9** unerrored fixed-seed constants (`constants.py:320`, `softmax.py:273`). S.
- **P-7** silent `min(decay, 1.0)` (`delta_rule.py:505`). S.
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
- **L-5** wrong comment on sin's attainment (`positivity.py:662`). S.
- **L-6** stale "20" sweep-cap prose (`ExamplesMore.lean:160`). S.
- **L-7** claim prose drift (`claims/elementwise.py:113`). S.
- **L-8** "Read by" from a hand module list (`claim_readers.py:50`). S.
- **F-10** growing table accepted added, refused multiplied. xfail frontend. S.
- **F-11** raw `AttributeError`s (`frontend.py:3686`). xfail frontend. S.
- **F-13** hand op lists and encoding strings in the frontend (`frontend.py:3068`). S.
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
- A2-3: fixed by the init-coherence change (`provenance.without_fixed`: a fixed-size W is one shared draw in W(Wᵀc)).
- A2-6: a vanishing norm input gets a crossover note (`solve._eps_crossovers`). S-4: not reproduced. L-4: a work item.
- Fixed since 2026-11-03: `test_update_norms` hand slope, `test_routing.py:343`.

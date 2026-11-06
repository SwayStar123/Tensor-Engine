# Generality audit 2 (2026-11-06)

Task 88: what is hardcoded, narrower than its theory, or resting on an avoidable assumption. One line per finding:
pointer, the general replacement, effort (S < 1 day, M days, L a week+). Write-ups: PR #126's comments; task split: its
body. `xfail <area>` = a strict xfail with reason `GA2-<id>` in `tests/test_generality_audit_<area>.py`. IDs: P / Q
primitives, O calculus / SDE, S solver, A2 assumptions, F frontend / validation, T tests, L Lean / claims. The
2026-11-03 audit is merged in.

## 1. Wrong result
- **Q-1** `pool.py:259` hand offsets: an upstream parameter's gradient is read compression^-1 (executed: ^0), so its eps
  / SGD lr follow it; carry a position count per tensor (also fuzzer A2, task 77; Q-2). xfail `primitives_b`. L.
- **A2-3** `linear.py:193`: Wᵀ(W c) on a trained c states `vanishing Z-dot` and reads n^-1/2, so SGD gives W lr n^-1/2,
  wd n^1/2 (control: 1, 1); decide Z-dot from provenance (`transposes`, `zdot`). xfail `primitives_a`. M.
- **P-2** `delta_rule.py:312`: no decay and no erasure still default to fixed memory; W_v loses seq^-1; derive memory
  from decay / erase. xfail `primitives_a`. S.
- **O-2** `calculus.py:1565` `_rank_cap`: `rank="full"` is never checked against `read_rank` at declared base counts
  (Shampoo2 W_h1 lr n^-1/2, should be 1; Muon silent = fuzzer A1, task 77); check, refuse or resolve. xfail `calculus`
  ×2. S-M.
- **Q-3** `norm.py:158`: BatchNorm / GroupNorm declared per-position SCALE invariant: a false EXACT_CANCELLATION in
  `Rule.assumes` (lr / eps unchanged); gate SCALE on `couples_slots`. xfail `primitives_b`. S.
- **O-1a** `calculus.py:2859` `second_moment_normalised` means both "keeps v" and "v sizes the step": the range report
  omits executed v (spheres, LAMB; lr / eps unchanged); split the flag. xfail `calculus`. S.

## 2. Silent overreach
- **O-1b** `sde.py:511`: Adam on a raw sphere drops MOVING_BETA_STEP_BOUND (O-1a's root). xfail `calculus`. S.
- **O-3** `calculus.py:1781`: slow Orthogonal's lag lift uses momentum 0.95, not the executed beta1 (validity range
  only); read the executed filter. xfail `calculus`. S.
- **S-2** `solve.py:3496`: sampled multi-axis rules (the golden's MoE at the default budget) never state it; one
  `Stated` from `Derivation.coupled`. xfail `solver`. S.
- **P-3a** `attend.py:49`: a scale before the softmax drops the stated `uniform head scores`; use the pair walk
  (`pairwise_contractions`). xfail `primitives_a`. S.
- **L-1** `act.py:43`: ACT_BACKWARD cited for 7 activations, ACT_BOUNDED_FORWARD for relu6 / hardswish, outside their
  Lean statements; a claim per activation or a general lemma. xfail `lean` ×2. M.
- **L-2** `claims/attainment.py:94`: with no matching row, every activation's rows are borrowed (relu6 "attained" by
  gelu / silu / tanh); refuse. xfail `lean`. S.

## 3. Missed coverage
- **Q-4 / P-1** `base.py:784`: SCALE invariance declared by hand, not derived from `rescaling` for degree-1
  position-wise ops (linear, relu, gain, mean, expand, scale); zero-gradient params keep an lr (fuzzer A6, task 77).
  xfail `primitives_a`, `primitives_b`. S-M.
- **P-3b** `bias.py:118`: a per-head score bias behind a scale is read live; as P-3a. xfail `primitives_a`. S.
- **P-4** `bias.py:73`: route's k/N member share is read by linear / grouped only; a routed bias counts B (no emitted
  coefficient differs); read `support_over` in `weight_gradient`. xfail `primitives_a`. S-M.
- **Q-2** `position_reduce.py:84`, `score_bias.py:42`: growing means with upstream parameters are refused; from Q-1.
  xfail `primitives_b`. M.
- **O-4** `calculus.py:2863`, `relative.py:67`, `update_norms.py:99`: normalise-after-filter is forced fixed, refusing
  slow LAMB (its B/D is unverified p15; task 79). xfail `calculus`. M.
- **O-1c** `sde.py:493`: hybrid Adam on a raw sphere refused as having "no running second moment" (O-1a). xfail
  `calculus`. S.
- **L-3** `claims/positivity.py:659`: gelu_tanh's proved AbsInt lower moment (`AbsInt/Kinds/ActMore.lean:492`) is not
  read; also relu6 / hardswish (fuzzer A4). xfail `lean`. M.
- **S-1** `solve.py:3795`: the stream fixed point is iterated under a 200 cap (non-convergence reported); solve it by
  policy iteration. M.
- **Q-5** `route.py:631`, `hyper_residual.py:409`: MoE caps `ROUTED_POSITIONS` / `MEMBER_CHANGE` / `ROUTER_RANK` and the
  copy deficit `COPY_DEFICIT_CAP` are hand tripwires (tasks 86, 37). M.
- **Q-10** `sinkhorn.py:101`: eps outside the stated BOUNDED_LOGITS builds; refuse at build (task 87). S.
- **P-5** `base.py:411`: the softmax-weighted average is four claim families; `Averaging` has one implementer. M-L.
- **A2-2** `update_norms.py:401`: `Stated.rank_one_lift` is a hand flag; derive it from the gain at rank one. M.
- **F-1** `validate.py:824`: module conformance backprops the output sum (rank-one head gradient); loss as a primitive
  (UD10). xfail `frontend`. M.
- **F-3** float subtraction unsupported. xfail `frontend`. S.
- **F-4** norms matched by one text template; match by evaluated value (no isolable xfail: F-3 first). M.
- **F-5** every `torch.nn` module is an fx leaf (`nn.Softmax` refused); leaf only with a rule. xfail `frontend`. M.
- **F-6** stacks found only via integers in parameter paths (`_indexed_part`). xfail `frontend`. M.
- **F-7** a module applied twice shares weights, not bias / norm gain. xfail `frontend`. S.
- **F-8** a size-1 feature axis does not broadcast (per-token gate; task 80). xfail `frontend`. M.
- **F-9** `repeat_kv` with n_kv == n_rep misreads expand's copy axis. xfail `frontend`. S.
- **F-12** elementwise maps by registry name; classify by probe with quadrature constants (task 80). xfail `frontend`.
  M.
- **UD5** `frontend.multiplier` along depth axes (`frontier_primitives.md`, mHC; task 87). M.
- **T-1** `test_attention_mask_signals.py:546`: 22 nulls skipped as powerless; the zero-slot rule has no powered check.
  M.
- **T-2** ~144 slope asserts with hand tolerances (`test_rule_findings.py:104-877`, `test_copies.py:94`,
  `coord_check_axes.py:46`); port to `slope_null` / `validate.gate`. L.
- **T-4** paper tables in `test_calculus.py:120`, `test_depth.py:14`, `test_references_completep.py:115`; move to
  `references.py`. S-M.
- **T-5** hand factors pinned by name (`test_hf_transfer.py:337`, `test_frontend.py:3437/3445`); read the `Rule`. S.
- **T-6** `release/arms.py:409` reads the write role from an lr sign; `advance.py:30`, `sweep.py` restate roles. S.
- **T-7** uncalibrated release / hf gate constants (`hf_transfer.py:56`, `analyze.py:163`, `lora_onset.py:91`; task 84).
  M.
- **T-8** hand lr / eps tables (`test_optimizer_state`, `test_calculus`, `test_p06_jupiter`,
  `test_damping_observation`). M.

## 4. Smell
- **P-6 / Q-9** unerrored fixed-seed constants (`constants.py:320`, `softmax.py:273`, `feature_softmax.member_overlap`,
  keymask mask, `newton_schulz.py:47`); quadrature or a stated error. S.
- **P-7** `delta_rule.py:505` `min(decay, 1.0)` caps silently; its "upper" estimate can be a Jensen lower one. S.
- **P-8** ~120 `Primitive` members, ~25 single-use, drifting clusters (incl. the hook review, `base.py:668` Gather,
  `base.py:1210` `read_pairs`); one index-map and one algebraic description per op. L.
- **Q-6** route restates mix; **Q-7** shortconv restates grouped conv; **Q-8** nGPT residual is a 42-use flag, not norm
  ∘ lerp. M each.
- **Q-11** kind dispatch `score_clip.py:99`, `own_rows.py:93`. S.
- **O-5** `StepForm` (`calculus.py:226`) hand-lists SGD / Adam / Muon for claims, `probes.py:92`,
  `coefficient_certificates.py:1479-1600`; per-transform declarations. M.
- **O-6** manifold / ball kinds dispatched by string in six modules (`torch_optim.py:41`, `tangent.py:43`, ...);
  behaviour on `Constraint` / `UnitBall`. M.
- **O-7** dead or duplicate: `SignOrthogonal.execute` (`update_norms.py:483` = `Orthogonal.execute`),
  `torch_precond.py:11` re-exports, test-only `KINDS` / `chain_direction`, `Chain.normalises_gradient`. S.
- **S-3** verdicts as strings regex-parsed back (`solve.py:2433/2497`, `_held_stated`, `sde.py:393`); one record type.
  S.
- **S-5** decided (2026-11-06): in the unit gauge every stored tensor is Θ(1) at all times; a weight with no init scale
  takes its multiplier from its trained scale (n^-1 for a zero-init readout), so the stored weight trains Θ(1)
  (`parameterization.py:49`; group 9). S.
- **S-6** the gauge is encoded twice (`Gauge`, `GraphModel(unit=...)`). S.
- **A2-4** an `activation_alignment` override contradicting the derived coherence is not reported. S.
- **A2-5** desiderata stated when applicable, not when binding (`solve.py:2728`; `enforced` stays empty). S-M.
- **A2-7** `nondegeneracy.py` rebuilds row provenance by `mock.patch`, frame walks and regexes; emit it from the solver.
  M.
- **L-5** sin's `exact` attainment comment is wrong (`positivity.py:662`; the conclusion holds). S.
- **L-6** stale "20" sweep-cap prose (`ExamplesMore.lean:160`, `rulecheck_differential_shared.py:1420`). S.
- **L-7** claim prose drift (ACT_SIGMOID_FORWARD "ENGINE DISCREPANCY", 7 dead `used_by`). S.
- **L-8** "Read by" lines from a hand module list (`claim_readers.py:50`); use the formalization-map scan. S.
- **F-10** a growing table is accepted added, refused multiplied (an assumption call). xfail `frontend`. S.
- **F-11** raw `AttributeError` for tuple outputs (`frontend.py:3686`) and float `arange`. xfail `frontend` ×2. S.
- **F-13** layout check is a hand op list (`frontend.py:3068`); encoding strings in six places; dead `ROPE_BASE`
  fallbacks (`frontend.py:2059/3059`). S.
- **F-14** `SMALL_SIZES` / `POWER_MARGIN` without a null (task 84). S.
- **T-3** no per-primitive conformance case has a negative control (a partial probe found none blind). M.
- **T-9** `importorskip` silently skips corpus checks (`test_dropout.py:401`, `test_frontend.py:4912`). S.
- **T-10** budgets measured on the data they gate (`test_rule_findings.py:468`, `step_constants_cases.py:655`). S.

## Carried from 2026-11-03 (checked still open)
- Three-build power law stated, not detected (`traced_power_law`, `structural_depth`; 40/40 corpus runs).
- Drawn first steps read i.i.d. Gaussian rows (`FACTORED_GAPS`, `step_constants.DRAWN_STEP`).
- `predicted_rms` omits finite-width terms (`_shared_input_ms`, `_own_row_approx` in tests/test_executor.py).
- `validate.bounds` ignores `Derivation.crossover_reach` (`HEAD_CHANGE`; `bounds._merged` refuses two-sided).
- Floor gate exercised only synthetically (also `theory_fuzzer.md`); AttnRes signs (`depth_read.PROFILED`) and
  `TRANSIENT_CAP = 1.3` not derived; HDiT conformance's 3 seeds unchecked.
- Smell: `Transform` hooks grow per family (O-5 is part); hand coverage lists (`test_lipschitz.py` `VARIANTS`,
  `test_conformance.py` `WITHOUT_OWN_CASE`); executor defaults restating their dataclasses.
- P0.9: the seeded score_clip test (`test_update_norms.py:855`); Lean layout L4 / L5 / LC2 / LC3; UD3 clone families; G6
  module split.

## Closed
- **A2-6** `NORM_EPS_DOMINANCE` unconditional: not a gap; a vanishing norm input gets a crossover note
  (`solve._eps_notes`) and exact zeros are structural (`eps_dominated`).
- **S-4** two-sided bound collision: not reproduced (it raises; see the carried `validate.bounds` line).
- **L-4** step-obligation split: a work-queue item, not a defect.
- Fixed since 2026-11-03: `test_update_norms` hand slope, `test_routing.py:343`. Pool offsets became Q-1.

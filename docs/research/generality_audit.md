# Generality audit 2 (2026-11-06)

Task 88. For each rule and assumption, it asks what more general rule would replace it. Ranked: 1 wrong result,
2 silent overreach, 3 missed coverage, 4 smell. Each line gives the finding, its pointer, the general replacement, and
an effort estimate (S < 1 day, M days, L a week or more). The proposed task split is in the PR body; the full write-up
per finding (narrow / replacement / covers / evidence) is in the PR's comments. xfail demonstrations are
`tests/test_generality_audit_<area>.py`, each strict with reason `GA2-<id>`, so a fix flips it.
IDs: P / Q primitives, O calculus and SDE, S solver, A2 assumptions, F frontend and validation, T tests, L Lean and
claims. The 2026-11-03 audit (#103) is merged in: its fixed items are dropped, and its open items are folded into the
findings below or carried at the end.

## 1. Wrong result

- **Q-1** Pool (`primitives/pool.py:259-277`). Parameters upstream of a pool get gradient, eps and SGD lr off by
  compression^1: a mean over T/r pooled positions is read as compression^-1. Replace the hand offsets with a position
  count carried per tensor, which also fixes fuzzer A2 (task 77) and Q-2. xfail `primitives_b`. L.
- **Q-3** Norm (`primitives/norm.py:158`). Norm declares per-position SCALE invariance for BatchNorm / GroupNorm
  too, whose statistics span positions. A parameter with an O(1) gradient is reported `cancelled`: a false
  EXACT_CANCELLATION in `Rule.assumes` (`solve.py:2257`); its lr / eps are unchanged. Gate SCALE on `couples_slots`.
  xfail `primitives_b`. S.
- **P-2** delta_rule (`primitives/delta_rule.py:312`, `:526`). The scan's memory defaults to fixed even with no decay
  and no erasure, where structure makes it the whole sequence. W_v comes out (n^-1/2, n^-1) instead of
  (seq^-1 n^-1/2, seq^-1 n^-1). Derive memory from decay and erase, and refuse when they are absent rather than state
  "effective memory". xfail `primitives_a`. S.
- **O-2** `rank="full"` (`calculus.py:1565` `_rank_cap`, Orthogonal / Kronecker / Rotated, `dual.py:48`,
  `update_norms.py:289`). FULL_RANK_GRADIENT is stated (Muon: silently assumed, fuzzer A1, task 77) where `read_rank`
  refutes it at the graph's declared base counts: uses below the fans, or a fixed input set below the fans. Shampoo2
  W_h gets lr n^-1/2 where it should get 1. Check "full" against `read_rank` wherever base counts exist, and refuse or
  resolve. Merges A2-1. xfail `calculus`. S-M.
- **O-1a** Precision range report (`calculus.py:2859` `second_moment_normalised`, `precision/range.py:170`,
  `compounding.py:248`). One flag answers both "keeps a running v" and "v sets the step". The range report omits the `v`
  the executed optimizer keeps on spheres and LAMB (nGPT, HyperP). No emitted lr / eps is wrong. Split the flag into
  executed state and step-size source. xfail `calculus`. S.

## 2. Silent overreach

- **O-1b** The Adam-on-raw-sphere schedule drops MOVING_BETA_STEP_BOUND (`sde.py:511`). Same root cause as O-1a.
  xfail `calculus`. S.
- **O-3** `Orthogonal.lag_response` uses the fixed momentum 0.95 under slow memory (`calculus.py:1781`), where the
  executed beta1 gives a lift of order D/B. Only the reported validity range (`RankReading.bounds`) is affected. Read
  the executed filter. xfail `calculus`. S.
- **S-2** A multi-axis rule from the sampled fallback when the atlas is not certified (`solve.py:3496-3591`) never
  states that it is sampled. `_held_stated` ignores `Derivation.coupled`. The golden's MoE (granularity, width)
  rules hit this at the default budget. Add one `Stated`. xfail `solver`. S.
- **P-3a** A scale between the score contraction and the softmax drops the stated "uniform head scores" and attend's
  head regime (`primitives/attend.py:49`, `softmax_of`). Use base's pair walk (`pairwise_contractions`). xfail
  `primitives_a`. S.
- **L-1** The act rule cites `ACT_BACKWARD` for 12 activations, but its Lean statement covers 5; it cites
  `ACT_BOUNDED_FORWARD` for relu6 / hardswish, which it does not cover (`primitives/act.py:43-45`, `Link8.lean:184`).
  The formalization map credits the full rule. Give each activation its own claim or a general lemma. xfail `lean`. M.
- **L-2** `attainment.entries` falls back to every activation's rows when none matches (`claims/attainment.py:94`). A
  relu6 MLP's rows are reported attained by gelu / silu / tanh claims. Refuse or report unattained. xfail `lean`. S.

## 3. Missed coverage

- **Q-4 / P-1** SCALE invariance is declared by hand (norm, route) and not derived from `rescaling` for degree-1
  position-wise ops (`primitives/base.py:784`). A zero-gradient gain behind a linear / relu / mean / expand / mul /
  scale before a norm keeps an lr. This is fuzzer A6 generalised: task 77 should fix A6 this way.
  xfail `primitives_a`, `primitives_b`. S-M.
- **P-3b** A per-head score bias behind a scale is read as live (`primitives/bias.py:118`). Same fix as P-3a. xfail
  `primitives_a`. S.
- **Q-2** A mean over a growing seq / resolution with parameters upstream (`position_reduce.py:84`,
  `score_bias.py:42`, `spatial_pool`) is refused. Follows from Q-1's position count. xfail `primitives_b`. M.
- **P-4** Route's member share is read only by linear / grouped. A routed bias, gain or lerp counts B terms, not
  B·k/N (`bias.py:73`, `gain.py:54`, `lerp.py:39`). It feeds the gradient's accumulation count; no emitted
  coefficient differs today. Read `support_over` in `weight_gradient`. xfail `primitives_a`. S-M.
- **O-4** A step normalised after its filter is forced to fixed memory in three places (`calculus.py:2863`,
  `relative.py:67`, `update_norms.py:99`), so slow LAMB is refused. The expected lr B/D is the engine's own for slow
  Lion, but for LAMB it comes from unverified p15. Task 79. xfail `calculus`. M.
- **O-1c** Hybrid Adam on a raw sphere is refused with the false reason "no running second moment" (`sde.py:493`).
  Fixed with O-1a. xfail `calculus`. S.
- **L-3** AbsInt proves the lower moments of gelu_tanh / relu6 / hardswish
  (`formal/TensorEngine/AbsInt/Kinds/ActMore.lean:492/566/577`), but `claims/positivity.py:659` keeps them
  upper-only or rowless. This is the coverage half of fuzzer A4 (task 77). xfail `lean`. M.
- **S-1** The stream fixed point is iterated under `MAX_STREAM_ITERATIONS = 200` (`solve.py:3795`). Non-convergence is
  reported and falls back to the sound bound. Replace with an exact policy-iteration fixed point. M.
- **S-5** The unit gauge gives a zero-init weight multiplier 1 (`parameterization.py:49`), so it trains to n^-1 rather
  than unit scale. Use the weight's largest scale over training. Needs a definition call. S.
- **Q-5** The MoE caps `ROUTED_POSITIONS` / `MEMBER_CHANGE` / `ROUTER_RANK` (`primitives/route.py:631-662`) are
  hand-set tripwires. Carried over from the last audit. Tasks 86 / 37. M.
- **Q-10** Sinkhorn accepts `eps` outside its stated BOUNDED_LOGITS at build (`primitives/sinkhorn.py:101`). Refuse it
  at build. Rank 3: the violated hypothesis is stated. Overlaps task 87. S.
- **P-5** The softmax-weighted average is restated as four claim families. `Averaging` has one implementer
  (`primitives/base.py:411`). M-L.
- **A2-2** `Stated.rank_one_lift` is a hand flag on `SIGN_FULL_RANK` only (`update_norms.py:401`). Derive it as the
  gain at rank one minus the gain at the resolved rank. M.
- **A2-6** `NORM_EPS_DOMINANCE` is unconditional (94/118 runs). A fixed init makes eps dominate past n ~ 1/eps, with no
  crossover reported (`primitives/norm.py:66`). M.
- **F-1** `validate.module_conformance` backpropagates the sum of the outputs, so the head gradient is rank one. The
  GraphModel path uses cross-entropy. Merges UD10 (loss as a primitive). xfail `frontend`. M.
- **F-3** Float subtraction is unsupported, though add and neg are supported. xfail `frontend`. S.
- **F-4** Norms are matched by one text template, so a hand LayerNorm or `std` / `var` spellings fail. Match by
  evaluated value, as `_exact_record` does. Needs design. No isolable xfail (a hand LayerNorm fails on F-3 first). M.
- **F-5** Every `torch.nn` module is an fx leaf, so `nn.Softmax`, `GLU` and `TransformerEncoderLayer` are refused.
  Make a module a leaf only if it has a rule, and trace through the rest. xfail `frontend`. M.
- **F-6** Stacks are found only through an integer in a parameter path (`_indexed_part`). A `ModuleDict` or `layerN`
  attributes are refused. xfail `frontend`. M.
- **F-7** A module applied twice shares its weights but not its bias or norm gain. xfail `frontend`. S.
- **F-8** A size-1 feature axis does not broadcast (per-token gates, float masks, MQA expand). Overlaps task 80. xfail
  `frontend`. M.
- **F-9** Llama's `repeat_kv` with n_kv == n_rep is refused by the graph check (expand's copy axis is misread). xfail
  `frontend`. S.
- **F-12** Elementwise maps are recognised by registry name. Classify by probe (degree, boundedness) with quadrature
  constants. Task 80 instance. xfail `frontend`. M.
- **T-1** `tests/test_attention_mask_signals.py:546-585` skips 22 nulls as powerless (slot 5 of 5, coherence 12,
  kernel 3, rms 2); the zero-slot rule on masked attention has no powered check. A powered statistic, or state those
  cells unverified. M.
- **T-2** About 144 measured-slope asserts in about 45 files use hand-literal tolerances. Port them to `slope_null` /
  `validate.gate` with derived exponents. Worst cases: `test_rule_findings.py:104-877`
  (:227 a hand exponent behind an optimizer-name branch), `test_copies.py:94`, `test_dropout.py:475`,
  `experiments/coord_check_axes.py:46`, `tools/verify_power_lines_decay.py:271`. L.
- **T-4** Paper tables live in tests (`test_calculus.py:120`, `test_depth.py:14`, `test_references_completep.py:115`).
  Move them to `tests/references.py`. S-M.
- **T-5** `tests/test_hf_transfer.py:337` `EXPECTED_ROLES` pins hand factors by HF name. Read the derived `Rule`. S.
- **T-6** `experiments/release/arms.py:409` reads the "write" role from the sign of an lr exponent, and `advance.py:30`
  restates the role tuple. Use structural roles. S.
- **T-7** The release / hf gate constants (`hf_transfer.py:56`, `release/analyze.py:163`, `lora_onset.py:91`) are
  uncalibrated. Task 84. M.
- **T-8** Hand lr / eps tables in `test_optimizer_state`, `test_calculus`, `test_p06_jupiter` and
  `test_damping_observation`. Compare against the derivation instead. M.

## 4. Smell

- **P-6 / Q-9** Fixed-seed Monte Carlo and measured constants carry no error:
  - `constants.py:320`;
  - `primitives/softmax.py:273`;
  - `feature_softmax.member_overlap`;
  - the keymask top-k mask;
  - `newton_schulz.py:47`, whose quintic belongs to the optimizer descriptor (task 79).

  Use quadrature or state the error. S.
- **P-7** `primitives/delta_rule.py:505` `min(decay, 1.0)` silently caps, and the docstring calls a Jensen lower
  reading an upper estimate. S.
- **P-8** `Primitive` has about 120 members, about 25 of them used by one primitive. The index-map and algebra hook
  clusters disagree. depth_push / depth_read check `kind == DepthStack.kind` although `keeps_history` exists. Replace
  them with one index-map description and one algebraic description per op. The previous hook review is merged here,
  along with `isinstance(self, Gather)` (`base.py:668`) and `read_pairs` mutating producer attrs (`base.py:1210`). L.
- **Q-6** Route restates mix's weighted sum, and the two copies already disagree on invariance. Q-7: shortconv restates
  grouped conv. Q-8: nGPT's residual is a `normalized` flag used 42 times instead of norm ∘ lerp. M each.
- **Q-11** Dispatch by kind: `score_clip.py:99` (`kind == "concat"`) and `own_rows.py:93` (`Linear.kind`). S.
- **O-5** `StepForm` (SGD / ADAM / MUON, `calculus.py:226`) is a hand list that claims, `probes.py:92` and
  `coefficient_certificates.py:1479-1600` key on. AdEMAMix, Adam-mini and Adafactor are refused by the noise probe.
  Replace it with per-transform `metric` and first-step declarations. M.
- **O-6** Manifold, constraint and ball kinds are dispatched by string across six modules (`torch_optim.py:41/113/177`,
  `tangent.py:43`, `lipschitz.py:705`, `step_damping.py:142`, `dual.py:30`, `unit_ball.py:9`). Move the behaviour onto
  `Constraint` / `UnitBall`. M.
- **S-3** Verdicts and provenance are carried as strings and regex-parsed back: `solve.py:2433/2497/2506`,
  `_held_stated` (where a non-matching note attaches to every parameter), and `sde.py:393` `startswith("passes")`. Use
  one record type. S.
- **S-6** The gauge is encoded twice: as the `Gauge` object and as `GraphModel(unit=...)` (`torch_model.py:102`,
  `primitives/base.py:1105`). S.
- **A2-3** `VANISHING_Z_DOT` is stated on 118/118 runs. `primitives/linear.py:193` ignores provenance's
  `transposes` / `zdot`, which could decide it. `Stated.special_cases` are never matched against the graph. S.
- **A2-4** An `activation_alignment` override that contradicts the derived change coherence is not reported. The fix
  must exempt `rules.noise_assumptions`. S.
- **A2-5** The desiderata are stated whenever they apply (`solve.py:2728`), not when they bind: "non-lazy" changes the
  rules in 2 of 52 runs. `Derivation.enforced` stays `()`. S-M.
- **A2-7** `nondegeneracy.py` rebuilds row provenance through nine `mock.patch` calls, a `sys._getframe` walk and label
  regexes. Have the solver emit the provenance. M.
- **L-5** The comment justifying sin's `exact` attainment is wrong (`claims/positivity.py:662`). The conclusion holds,
  and E sin²(Z) is closed-form. S.
- **L-6** Stale "20" sweep-cap prose (`Rules/ExamplesMore.lean:160`, `tests/rulecheck_differential_shared.py:1420`). S.
- **L-7** Claim prose has drifted from the code: ACT_SIGMOID_FORWARD's "ENGINE DISCREPANCY", and 7 dead `used_by`
  names. S.
- **L-8** The generated "Read by" lines come from a hand module list (`claim_readers.py:50`) and miss readers. Use
  `tools/formalization_map.py`'s scan instead. S.
- **F-10** A growing fixed buffer is accepted when added but refused when multiplied: an assumption call. F-11: raw
  `AttributeError` for tuple-output modules (`frontend.py:3686`) and for a float `arange` used as data. xfail
  `frontend`. S.
- **F-13** `visit_materialized`'s layout check is a hand op list that misattributes refusals (`frontend.py:3068`). F-14:
  `SMALL_SIZES` / `POWER_MARGIN` have no null (task 84). Encoding strings are still compared in six places
  (`capture.py:203`, `frontend.py:3193/3200/4643/4816/5689`). Unreachable `ROPE_BASE` fallbacks remain
  (`frontend.py:2059/3059`). S.
- **T-3** No per-primitive conformance case has a committed negative control (shift the rule by n^±1/2, require a
  fire); a partial probe found no blind primitive (`tests/test_conformance.py:1063`). M.
- **T-9** `importorskip` silently skips the timm / torchvision / T5 / ViT checks without the corpus requirements
  (`test_dropout.py:401`, `test_frontend.py:4912/5786`, `test_frontend_moe.py:176`). T-10: budgets are measured on the
  data they gate (`test_rule_findings.py:468`, `step_constants_cases.py:655/735`). S.

## Carried from 2026-11-03, not re-examined here

- The three-build power-law check (`traced_power_law`, `structural_depth`) is stated, not detected. It is stated on
  40/40 corpus runs.
- Drawn first steps read i.i.d. Gaussian rows (`FACTORED_GAPS`, `step_constants.DRAWN_STEP`).
- Finite-width terms `predicted_rms` omits (`_shared_input_ms`, `_own_row_approx`, tests/test_executor.py).
- `validate.bounds` does not read `Derivation.crossover_reach` (`HEAD_CHANGE`; `bounds._merged` refuses two-sided).
  Not reproduced here.
- The floor gate is exercised only synthetically. The AttnRes signs (`depth_read.PROFILED`) and its 1.3 cap are not
  derived. The HDiT conformance keeps 3 seeds unchecked.
- Smell:
  - `Transform` hooks grow per family;
  - `claims/coefficient_certificates.py:157-176`, `:1535-1600` restate the step laws;
  - hand coverage lists (`tests/test_lipschitz.py` `VARIANTS`, `tests/test_conformance.py` `WITHOUT_OWN_CASE`);
  - test-only `torch_precond.KINDS` / `chain_direction`, and `Chain.normalises_gradient`;
  - executor defaults restating their dataclasses.
- P0.9 deferred items:
  - the seeded score_clip test;
  - the Lean layout items L4 / L5 / LC2 / LC3;
  - UD3 Lean clone families;
  - G6 (split `frontend` / `solve` / `calculus`; S-1 and S-3 give seams in solve).

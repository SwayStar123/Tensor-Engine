# Generality audit (2026-11-03): open items

The audit PR is #103; probes and discarded candidates are in its PR body. Each group below is a set of
concrete PR scopes. Ranked. Paths under `tensor_engine/` unless given.

## 1. Wrong result

None open: the init-law and rank-reading items are fixed (`docs/done.md` "Generality audit GA-1, GA-2 (2026-11-03)").

## 2. Overstated or silent

- The three-build check reads one power law over (low, high, high²/low) per width axis; a bend outside them, and
  a clamp past the traced depth, are stated (`traced_power_law`, `structural_depth`), not detected.
- Drawn first steps read i.i.d. Gaussian rows and columns: Adafactor batch 8 `W_h1` 1.20 high (pinned,
  `FACTORED_GAPS`, `step_constants.DRAWN_STEP`). Open: the rows' and columns' K-use norm law.
- Finite-width terms `predicted_rms` omits, derived only in tests/test_executor.py: keys and values sharing their
  input (`_shared_input_ms`); a tied head's own logit under the final norm's spread (`_own_row_approx`, approximate:
  its floor is master's 0.95).
- Capped deviations are regression tripwires at held-out measured sizes, not bounds: MoE routed change
  (`route.ROUTED_POSITIONS`: its crossovers raise and lower it, so no side is derived), member change and the
  router's Muon rank (`route.ROUTER_RANK`), the copy deficit. `read_rank` would need two things to derive
  ROUTER_RANK: (i) accept a count that shrinks along an axis, a routed member's k / N share of the uses per step
  (it refuses the block on W_gate: "terms per step experts^-1 ... shrink along an axis"), with its floor at one
  term; (ii) a spectral share: at the router r = min(R, b_in, b_out) = N already, the rank the engine reads, and the
  +0.26 to +0.28 comes from where the gradient's singular values sit when R, d_model and N are comparable (Muon's
  executed share of r, findings 2026-11-04), which no count gives. The AttnRes first-step transient has one coarse cap (1.3) for every changing tensor
  (measured +0.5 to +1.27), so its open side is barely gated. `Stated.rank_one_lift` is declared, not derived.
- `validate.bounds` does not read train 10's derived crossover direction (`Derivation.crossover_reach`;
  tests/test_routing.py attaches it, `_crossover_bounded`). Tried at train 11 and backed out: (i) a crossover
  lowering a row while the rank-one lift raises it (`test_mlp_width` W_out) collides in `bounds._merged`, which
  refuses both sides: opposite finite-size effects need a two-sided reading there; (ii) a crossover's open side is
  unlimited, also far past it (delta_rule W_out at 0.03-0.79x, hyper_residual W_res at 0.1x of the measured 1-16x):
  bound only where some reaching crossover's `min_ratio(allowance)` exceeds the lowest measured ratio. Then
  `HEAD_CHANGE` (transformer, depth_read, grouped) is derived and goes.
- Pool's parameter-gradient offsets (+1, +1/2 along compression) are hand-derived: the engine does not carry the
  per-use gradient's count lineage. W_z (+1.29) passes on the k se margin only.
- No conformance check carries an attained floor today (all cases x Adam / Muon: unattained bounds, none with a
  floor below its exponent); the floor gate is exercised only synthetically.
- The AttnRes profile's per-tensor signs are not derived (`depth_read.PROFILED` lists them; "downstream of the first
  read" is the whole block).
- The HDiT conformance (`experiments/coord_check_axes.py`) keeps 3 seeds unchecked against the power rule (too slow
  to measure on the cloud box).

## 3. Code smell

### Dispatch by string or class
- Manifolds dispatched by `"stiefel"` / `"spectral_ball"` strings (torch_optim.py:114, :172; tangent.py:43;
  lipschitz.py:694); step_damping.py:142 restates `Manifold.noise_powers`. Move retraction, checks and degree onto
  `Constraint` / `Manifold`.
- Ops selected by concrete class outside their rules: own_rows.py:93 (`Linear.kind`), primitives/base.py:635
  (`isinstance(self, Gather)`).
- `Transform` hooks grow per family (calculus.py:345-381: Adam-SDE claims, `null_map_sampler`, `uses`, `cap`,
  `StepForm`). Add to the P3 hook review.
- Verdicts parsed from strings: sde.py:387 `startswith("passes")`, solve.py:1981 `startswith(("sigma[", "mu[", "alpha["))`.

### Cross-primitive reaches and restated laws
- Cross-primitive reaches: a consumer's read updates its contraction's `attrs` (`base.read_pairs`,
  primitives/base.py:1210); score_clip.py:99 (`kind == "concat"`). Add a score-producer description hook.
- claims/coefficient_certificates.py:1535-1600 restates the SGD / Adam / Muon step laws and per-op changes; :157-176
  keys activation sups by name. Move them to transform, primitive and `Activation` metadata.

### Encoding strings and hand lists
- Encoding strings `"one_hot"` / `"position_index"` / `"dense"` compared in six places (roles.py:412,
  capture.py:188, min_width.py:114, :223, claims/coefficient_certificates.py:157, step_constants.py:588). Use
  `is_lookup_input` / `LOOKUP_ENCODINGS`.
- Hand coverage lists (tests/test_lipschitz.py:598 `VARIANTS`, tests/test_conformance.py:496 `WITHOUT_OWN_CASE`)
  should be derived from primitives.

### Tests and experiments pinning hand values
- Measured-slope tests with hand exponents and hand-literal slope tolerances: port to derived exponents and `off`
  (tests/test_propagation_measured.py:94, test_depth_tied.py:283, test_gain_lr.py:298, test_muon_rank,
  test_rule_findings.py:104-877 incl. :227's hand exponent, test_hyper_depth_tied, test_copies, test_copy_sum,
  test_dropout, test_second_moment, test_lipschitz, test_gradient_peak, test_depthmix.py:198, test_routing.py:343,
  test_update_norms.py:512/536, test_conformance.py:86/110/112, test_hdit_transfer.py:865,
  experiments/optimum_power.py:101).
- Paper tables inside tests (tests/test_calculus.py:118 Qiu; tests/test_depth.py:16 CompleteP);
  tests/test_references_completep.py:115 pins disagreements by name. Move them to tests/references.py.
- Tests pin engine factors by HF or traced name (tests/test_hf_transfer.py:335, tests/test_frontend.py:3382,
  :3397). Compare against derived rule values.
- Experiment roles: experiments/release/arms.py:284 takes "write" from an lr exponent's sign, sweep.py / advance.py
  restate the role tuple. Use structural roles.

### Silent constants and caps
- Fixed-seed Monte Carlo or measured theory constants carry no error (constants.py:320, primitives/softmax.py:273,
  newton_schulz.py:47). Quadrature, or state the error.
- primitives/delta_rule.py:476 `min(decay, 1.0)` silently caps a decay RMS above 1; refuse or state it.

### Duplicates and dead code
- Duplicates and dead code: test-only `chain_direction` / `KINDS` / re-exports (torch_precond.py:11-43);
  executor defaults restating their dataclasses (update_norms.py:373, dual.py:178, torch_ops.py:56);
  `SignOrthogonal.execute` (update_norms.py:464); `Chain.normalises_gradient`; unreachable
  `ROPE_BASE` fallbacks (frontend.py:2018, :2956); Lean `MAX_STREAM_ITERATIONS = 20`
  (formal/TensorEngine/Rules/Values.lean:24) named like solve's 200, with stale "20" texts
  (ExamplesMore.lean:160, tests/rulecheck_differential_shared.py:1337).

## P0.9 Maintenance pass: deferred items

The pass itself is done (2026-10-04, `docs/done.md` "P0.9 Maintenance pass"). Each item says why it was not done.
- Seeded test: `test_score_clip_coalesces_shared_component_parameters_and_clips_exactly` is seeded (0); unseeded it
  failed for 9 of 60 seeds (2026-10-30): find why the clip is inexact there.
- Lean layout, now with the rules lead (P0.8 import layout; T13 / T14 are done):
  - L4 / L5: module merges (RuleCheck, TrainedRules, the Witness chains; one Axioms module);
  - LC3: Coefficients' per-file controls.
- Needs a decision or theory:
  - G6: split `frontend` / `solve` / `calculus`;
  - UD3: the Lean clone families (Programs/Adam vs AdamBatch, PreNormLimit vs ResidualLimit, ...); across Adam variants
    NormAdam/Consistent is ~71% like Programs/Adam/Consistent, NormAdam/Congr and AdamBatch/Congr copy
    Programs/Adam/Congr, and CloseBase/CloseInd repeat: one consistency lemma parameterised by the event layout would
    remove them;
  - LC2: the remaining duplicates are small, and sharing them adds imports to widely imported files.
  - (UD5, `frontend.multiplier` along depth axes, stays under "mHC" in `frontier_primitives.md`.)
- Generality (UD10): loss as a registry primitive. `validate` and `torch_model` assume cross-entropy over one class dim.
  Parked 2026-10-11 after ~20 review rounds (branch `w-ud10`, not merged): primitive-owned mean CE/MSE needs executed
  position metadata through every primitive, which kept surfacing new layout bugs. Missing first: one canonical
  executed-length layout (per tensor, through every primitive and the frontend) that construction validates, so
  positional broadcasting, selections and pooling are caught structurally; then target laws for soft-label and
  growing-class CE (log growth), and pooling attainment classes.

## Primitive hook review (at the frontier merge)
`frontier-arch` adds base-class hooks: `copy_axes`, `deferred_inputs`, `visible_keys`, `hidden_after`, `pair_inputs`,
`pair_restriction`, `contracts_pairs`, `keeps_history`, `bilinear_score`, `rescaling` (was `homogeneous`; its degree-0
norm input is the fact `Norm.invariance`'s `SCALE` also encodes), `traced`, `conformance_case`. Each is general in
principle, but the hook count grows with each architecture family. Check whether a smaller set of concepts (e.g. one
description of which axes an op reads, sums and keeps) subsumes them.

Cloud wave 2 added `first_step`, `first_step_excluded` (T11), `equivariant`, `copy_flow` (T12) and `invariance` (the
integration pass's consolidation of T11's `null_shifts` / `null_param` and T12's `scale_invariant` / `free_inputs`;
T9's `sums_copies` became `copy_axes(op, repeated=True)`). Include them in the review; open: declare the sound
invariances not yet declared (`SCALE` through linear / gain / scale), which may add first-block zeros.

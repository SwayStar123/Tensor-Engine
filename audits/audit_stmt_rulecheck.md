# Statement audit: `Proofs/RuleCheck/` and the rule bridge it proves

Read-only, on origin/master b7a039b1a9. Nothing built or run; every claim is from reading the source. Paths are under
`formal/TensorEngine/` unless they start with `tensor_engine/` or `tests/`.

**Counts: soundness 0, over-strong-premise 5, wording/coverage 8.** No false theorem, no `sorry` / `axiom` /
`native_decide` / `implemented_by` / `unsafe` / `opaque` in `Proofs/RuleCheck/` or `Rules/` (grep). No finding changes a
coefficient or a `certified` verdict: see "Who relies on what".

Skipped as listed open or already filed: `Reads.leaf` (P -> P), `Under` premises, the backward pullback missing from
the Lean rule, hand-written `Gains`/`Read` twins (all `audits/audit_rulelang.md`); `GenBwdHyp`, `GenParamHyp`, `Reads`
for the remaining forms, concrete networks as per-case copies (todo O39); backward / param_activation never replayed
(todo "Rulecheck narrowing"); earliest-layer sweeps; ConcreteAttn's `decide` failure.

## Depth of the read

- Myself, statements in full: `Graph`, `Scale` (definitions), `BridgeBasic`, `BridgeRule`, `BridgeHyp`, `BridgeGraph`,
  `Bridge2`, `Bridge3`, `Bridge3Rule`, `LangReads` (`Reads`, `GenFwdHyp`), `LangSound`, `LangAct`, `SweepHyp`,
  `SweepBasic` (`StreamHyp`), `ChannelBridgeRule` (`DeltaHyp`), `Sweep` (headline theorems), `Rules/{Model,Sweep}.lean`,
  `Proofs/RuleCheck.lean`, `Generated/RuleCheck.lean`, `tensor_engine/claims/rulecheck.py` (prose),
  `solve._sweep_changes`, the corpus' `_propagate_calls`, AbsInt's uses.
- Four Sonnet sub-reads (per-op `Forward*/Delta*/Backward*/PerOp*/Param`; `Link*`; `Sweep*/Channel*/Concrete*`;
  `Lower*/Sizes/Witness*/GrownBridge`). I re-read the source for every item below marked "confirmed"; items marked
  "sub-read" I did not re-derive. Three sub-read claims were wrong and are dropped (coherent contraction has
  `genFwdHyp_contract_coherent`; attn / deep bundles have witnesses in `Proofs/RuleBundles`).
- Not read closely by anyone: `ClassifierFixtures`, bodies of `ConcreteAttn` / `ConcreteNgpt` / `ConcreteCatNorm`, most of
  `SweepConv` / `SweepSlow`, Link8's activation VJP table.

## Who relies on what

- **Certificate checker (`Core/Cert.lean`, `Core/CertData.lean`, `Core/Attained.lean`)**: imports `Rules/Model` and
  `Rules/Gen` only, as executable definitions it replays. No theorem of `Proofs/RuleCheck/` is on its proof path.
  `Proofs/Core/*` imports `RuleCheck/Exp` (exponent lemmas) and `GenRules` (definitions `fans`, ...).
- **AbsInt** (`AbsInt/Compose.lean:459`, `Step.lean:235`): uses `graph_soundV` (generic induction, sound as stated) and
  proof-only definitions; its per-kind soundness is its own (`AbsInt/Kinds`), not `FwdHypPrim` / `BwdHyp` / `DeltaHyp`.
- **Rulecheck corpus**: runs the `rulecheck` executable (the `Rules/` definitions). It relies on no theorem.
- **Everything else** (the 7 claim identities, ~430 `EXTRA_THEOREMS`): axiom-checked and credited; `used_by="solve.evaluate"`
  is descriptive. So a defect here is an overclaim in credit / prose, not a wrong coefficient.

## Over-strong premises

### P1. A stream's hypotheses force the stack's start: `StreamHyp` admits only block 1 (confirmed)
`Proofs/RuleCheck/SweepBasic.lean:151-156`, `ChannelBridgeRule.lean:165-167`, `SweepHyp.lean:19-25`. Affects
`evaluate_sound` (claim `rule_model_evaluate_sound`), `deep_adam_bounds`, `ngpt_sphere_bounds`.
- `StreamHyp` asks `qOut.prop N <= K * qv.prop N`, where `qv` satisfies the op's own `DeltaHyp`. For the stream marker
  that is `DeltaHyp.stream`: `chq qv c N <= chq q1 c N`, `q1` the tensor the stream starts from.
- Counterexample: in `Deep` the marker reads the embedding, whose prop value is `none`, so `q1.prop = 0`, hence the
  marker's real prop change is 0. The representative block's branch ops read the marker, so their `DeltaHyp`s are about
  a block whose input carries no accumulated change: block 1. For block l > 1 the input carries the earlier blocks'
  prop change (the computed `S` is nonzero there), so `NodeHyp` is false and the theorem says nothing.
- The conclusion is not wrong (the computed `S` is larger than what the hypotheses allow); the theorem just does not
  reach the tensors it is read as covering. The prose admits the zero-prop limit only for `streamClaims_of_blocks`.
  The witness `deep_witness_bounds` is zero-history, so it cannot see this.
- Fix: let a stream op's real change be bounded by a constant times the sum over the stream's ops of their own channel
  quantities (the fixed point dominates each), so the marker may carry `S`; or say "first block" in the claim.

### P2. No `DeltaHyp` / `BwdHyp` for a zero-initialised linear op (confirmed)
`ChannelBridgeRule.lean:139-163` (`DeltaHyp.linear` concludes at `some ⟨some σ, mu, gr⟩` only),
`Bridge3Rule.lean:20-42` (all three linear `BwdHyp` constructors need `some σ`); the per-op theorems likewise
(`Delta4.lean:27`, `PerOp5.lean:68`, `Backward.lean:22`, `PerOp6.lean:23,62`, sub-read).
- With `p = some ⟨none, μ, some gr⟩` (a zero-init readout or output projection) `NodeHyp` is unsatisfiable, so
  `rule_model_evaluate_sound` and `backward_graph_sound_of_claims` are vacuous on any graph containing one. The rule
  does emit terms there (`linearBackward`, `Rules/Gen.lean:364`, runs the grown branch when `absent sigma`).
- Forward covers it (`FwdHypPrim.linearZero*`) and the prose advertises it; the delta prose lists only "grouped,
  shortconv and sink-softmax remain open".
- Fix: a `linearZero` constructor in both (no init-map terms), or name the exclusion.

### P3. Exact equalities where `<= K * ...` is all the proof uses (confirmed)
`BridgeRule.lean`: `FwdHypPrim.mul` (`qz N = qx N * qy N`), `.residual` (`qz N = qx N + L N * kk N * qy N`), `.scale`,
`.expand`, `.rope`, `.linearInit`, `.contractInit`; `Bridge3Rule.lean:66-73`: `BwdHyp.mul` (`hidx`, `hidy`),
`.residual` (`hids`, `hidb`); `ChannelBridgeRule.lean:101-104`: `DeltaHyp.scale`; `LangSound.lean:60`
(`genFwdHyp_linear_init`).
- Counterexample: `mul(x, x)` with Gaussian x has `E x^4 = 3 (E x^2)^2`, so `FwdHypPrim.mul` cannot be met though the
  rule's `x + y` is right. A residual stack whose blocks' branch moments differ by constants fails `.residual`.
- The sibling constructors (`residualTied`, `contractSelf`, `add`) already take `<= K`. Fix: the same everywhere; no
  proof needs the equality (each concludes an `Upper`).

### P4. `backward_graph_sound_of_claims` silently excludes broadcast operands (confirmed)
`Bridge3.lean:118-128`, `Bridge3Rule.lean` (`add`: `qgb N <= K * qg N`; `mul`: `qgy N = qg N * qx N`; `gain`,
`passthrough` likewise).
- For an operand broadcast over n = N^c copies the real gradient sums the copies (n or n^2 times `qg`), so these
  `BwdHyp`s are unsatisfiable: the theorem holds only for graphs with no broadcast into add / mul / bias / gain. Neither
  the statement, its docstring nor the claim prose says so (the prose has no occurrence of "broadcast"). The engine
  handles the case with a Python pullback outside the rule (`audit_rulelang.md` finding 1, not repeated).
- Smaller, same theorem: `hok` asks every rule to succeed for **every** `g` (`∀ b ∈ ops, ∀ g, ∃ out s', ...`), though
  only `g = G b.output` is used; `BOp.node` discards the run's `Effects`, so a recorded `require_le` is never checked
  (harmless today: `bwdHyp_slots` needs none).
- Fix: state "no input is broadcast" in the docstring and claim, or add the copies gain to the constructors once the
  pullback is in the rule language; restrict `hok` to `G b.output = some g`.

### P5. `grownDelta_norm` asks for the input's attained scale it never uses (confirmed statement; use per sub-read)
`GrownBridge.lean:191-200`: `(hx : Lower A r qx xe) (hgn : Upper A r qgn gout)` with `hid : qg N <= qmu N`. No input
changes in a grown call, so the relative-change term is absent. A pretrained norm then needs a lower bound on its
input before `FwdHyp.grown` applies, which `Lower.lean` gives only through a short list of kinds (W4).
Fix: prove the absent-change case directly; drop `hx`, `hgn`, `qgn`.

## Wording and coverage

### W1. `rule_model_evaluate_sound` describes a loop production no longer runs (confirmed)
`tensor_engine/claims/rulecheck.py:274-330` vs `tensor_engine/solve.py:8438-8530`.
- The claim says `evaluateStreams` is solve's loop, capped at `MAX_STREAM_ITERATIONS`, and "solve reports a
  non-converged stream as an issue". `_sweep_changes` runs `SOLVE_AFTER = 4` sweeps, then `_least_fixed_point` solves
  exactly; `MAX_STREAM_ITERATIONS = 200` now bounds other loops.
- The corpus replaces the production path before comparing (`tests/rulecheck_differential_shared.py:1090`:
  `SOLVE_AFTER` set to the cap, `_least_fixed_point` made to raise), so the solved path is never compared with Lean.
- What still holds: `sweep_fixed_point_sound` (`Sweep.lean:277`) takes any fixed point, and solve checks its solution is
  one (`_check_solved_streams`). Not covered by any theorem: the `above(ceiling)` return (a pre-fixed point,
  `solve.py:8492-8510`) and the `ctx.repeats` early return (`updated != streams`).
- Fix: restate the claim on `sweep_fixed_point_sound`; generalise it to `sweep S = (vals, U)` with `U` below `S` for
  the ceiling path; add one corpus query on the solved streams.

### W2. Rule branches with no theorem that the coverage prose does not list (confirmed for the first three)
- Delta: 27 kinds in `Gen.deltaTable` have no `DeltaHyp` constructor (`delta_rule`, `depth_push/read/stack`, `dropout`,
  `feature_reduce/softmax`, `grouped`, `hyper_residual`, `keymask`, `mix`, `pointwise`, `pool`, `position_reduce`,
  `route`, `scan`, `score_bias`, `shortconv`, `sink_softmax`, `sinkhorn`, `spatial_pool/transform`, `step`,
  `stop_gradient`, `stream_map`, `unfold`, `zero`; sub-read list), plus routed linear uses (`hplain`). The prose names
  three as open.
- Floored norms (`op.floorBound = true`): every norm theorem and constructor assumes `false`; `Rules/Gen.lean:707-710`
  has a separate `normRoot` branch in forward, delta, backward and param_activation. The prose never mentions it.
- Gain-less norm backward: `BwdHyp.normRms/normLayer/normL2` need `some ⟨some σ, ..⟩`; the rule handles `p = none`.
- Routed linear backward at training scale (`hroute : op.routedOutput = none`), sub-read.
- Fix: one generated table "kind x rule x case -> theorem or uncovered" in place of the prose lists.

### W3. The grown-part coverage sentence is false (confirmed)
`rulecheck.py:226-234`, `GrownBridge.lean:1-10`: "`GrownDelta` is DERIVED ... for the kinds that read their weight in
their delta rule ... the kinds that do not contribute no term". `Rules/Gen.lean` delta rules also read `.mu` for `pool`
(729), `score_bias` (785), `sink_softmax` (799), `depth_read`, `grouped`, `shortconv`, and the unnormalised `residual`
under `hasParam`; none has a `grownDelta_*`. For them `FwdHyp.grown`'s `GrownDelta` must be assumed. Fix: list them.

### W4. Lower-bound coverage reads broader than it is (sub-read)
`rulecheck.py:95`: every norm is covered "given a lower bound on its input's exact scale, which Lower.lean provides".
It provides it through linear at init (not coherent), zero-init bias, ReLU, norm, stream, unnormalised residual, gain,
add, concat. Not through reshape, expand, rope, tanh / SiLU / GELU, softmax, attend, contract, mul, lerp, offset, scale,
the normalised residual, a bias with a random part, any pretrained weight. Non-cancellation of sums is an assumed `hid`.

### W5. Dead or vacuous lemmas in the credited list (confirmed)
- `sizeTheta_of_exact` (`Sizes.lean:48`): premise `(n N : ℝ) = c * N ^ val e` for `n : ℝ → ℕ`, which the same file's
  `exact_size_law_unsat` shows unsatisfiable when `val e > 0`. No user.
- `grownDelta_concat` (`GrownBridge.lean:236`): `FwdHyp.grown` requires `op.kind ≠ "concat"`. No user.
- `Lower2.lean:5,105` and `rulecheck.py:115` call real-valued virtual sizes "counts, exact powers of N".
Fix: delete the two; reword the third.

### W6. Pretrained-head prose states facts the identity does not (sub-read)
`rulecheck.py:442`: "the aligned delta claim for the grown part with equality". `FwdHyp` is a `Prop`; its `qb`, `qg` are
existential in `rule_model_pretrained_head_nonvacuous_identity`. The facts are in `qg_eq`, `alignedGrownDelta`
(credited separately). Fix: attribute them to those theorems.

### W7. Second-order change terms rest on an unstated premise (sub-read)
`Delta3.lean:108-110` (`delta_gain_sound`): "the second-order dx dw is covered by the grown term". With `gr = none` or
in the prop channel there is no grown term; `dx * dw` is then absorbed by `qmu * qx` only if the change is no larger
than the activation, which no hypothesis or requirement states. Same in `delta_lerp_sound` and the linear deltas.

### W8. Witness and init caveats worth one line each in the claim
- `rule_model_mlp2_real_nonvacuous`: input is the constant 1, all four change channels, `ΔW`, `G`, the update and
  grown actions are zero, so every change hypothesis holds trivially (disclosed as zero history). `Mlp2Net.Claims` has
  no backward hypothesis.
- Link premises that no Gaussian-init network meets, each disclosed in the prose but not marked as such: norm input's
  mean square bounded below on **every** draw (`Link9.lean:88`, `Link8.lean:106,126`, `LinkNorm.lean:132`); softmax
  scores within 2M on every draw; gain / lerp weights bounded entrywise; exp on a bounded range; ReLU lower bound from
  exact Gaussian marginals (`Link9.lean:59`); gradient independent of the forward values in `bwdHyp_mul_of_claim`,
  `bwdHyp_linearInit_of_claim`. They mark where the links stop, not errors. The norm one matters most: a
  high-probability form (`P(ms X >= eps) >= p0` for the lower bound, a reciprocal-moment bound for backward and change)
  would reach Gaussian init.

## Answers to the brief

- **Directions.** Every negative coefficient I and the sub-reads checked takes a `Lower` or an exact real size: norm
  backward / delta (`hx : Lower`), l2 size, softmax and attend keys, concat total (`hcatq : Lower`), flat rank.
  `ArgScaled` (`LangReads.lean:33`) asks `Upper` for positive and `Lower` for negative coefficients; an absent argument
  has quantity 0 and yields no terms (consistent: `UpperSum q []` is `q <= 0`).
- **Premises each generated rule set needs.** `GenFwdHyp` instances exist for act (all functions, one theorem),
  linear at init, coherent cross contraction, and the four identity kinds; everything else goes through `FwdHypPrim`.
  An act function not in the rule's `case` makes `GenFwdHyp` hold vacuously, and the node then fails: sound.
- **No-broadcast assumption.** P4: real, unstated, and it makes the constructors unsatisfiable (not unsound).
- **`genFwdHyp_*` instances.** Premises are true of each named activation (sub-read; I checked the generic
  `genFwdHyp_act`, `_claim`, `_linear`, `_bound`, `_exp`, `_identity`, `_linear_init`, `_contract_coherent`
  statements). `actForwardCases`' `.nil` fallback is pinned by `act_forward_shape : ... := rfl`.

## Checked and sound as stated

`graph_sound`, `graph_soundV`, `forwardNode_localSound`, `forward_graph_sound_of_claims`, `backward_graph_sound_gen`,
`reads_sound`'s constructors other than `leaf`, `forward_of_noGrown`, `sweep_fixed_point_sound`, `evaluate_sound(_cap)`
(as implications, subject to P1, P2), `exact_size_law_unsat`, `kr_delta`, `delta_emitFree` (no emitting kind treated as
non-emitting), `rule_model_certified_forward_homogeneity` (effects compared, three kinds, `forwardPrim` only),
`param_activation_*_sound` (upper bounds only: they show an lr does not overshoot, not that the update is attained).

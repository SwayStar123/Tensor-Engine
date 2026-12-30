# Statement audit: rule language, generated Lean rules, rulecheck corpus

Read-only, on origin/master b7a039b1a9. Nothing built or run; every claim below is from reading the source.
Skipped as listed open: the LP (`Affine`) pass is not modelled (todo P0.8.1, `_LP`); `backward` / `param_activation`
never replayed by the certificate (todo "Rulecheck narrowing"); `Reads` for the remaining `Expr` forms (O39);
earliest-layer sweeps; `Rules/Step.lean` (filed in `audit_stmt_cert.md`; the file is not on origin/master).

**Counts: soundness 2 (both at the engine/model boundary, no confirmed wrong `certified` verdict),
over-strong-premise 0, wording/coverage 7.**

## Depth of the read

- In full: `tensor_engine/rulelang/{__init__,semantics,lean,vocabulary}.py`, `Rules/{Lang,Exp,Model,Claim,Read,
  Forward,Delta,Backward,ParamActivation}.lean`, `tensor_engine/rulecheck_fields.py`, `tests/gen_rulecheck_claims.py`,
  `claims/rests.py`.
- In part: `Rules/Gains.lean`, `Rules/Gen.lean` (the rule sets named below), `tests/rulecheck_differential_shared.py`
  (lines 1-110, 630-1075, 1598-1830), `tests/test_rulecheck.py` (1-330), `Core/Cert.lean` (1-290),
  `Core/CertData.lean` (610-700), `Proofs/RuleCheck/{LangReads,LangSound}.lean` (statements), `defn/rules.py`
  (640-829), `defn/pointwise.py` (20-200), `primitives/base.py` (1000-1060), `rules.py` helpers.
- Not read: the other ~120 files of `Proofs/RuleCheck/` (1.25 MB), `Rules/{Query,Fields,Protocol,Sweep}.lean` beyond
  greps, `Core/Attained.lean`.
- Trusted-path grep (`sorry`, `axiom`, `native_decide`, `implemented_by`, `unsafe`, `opaque`) over `Rules/` and
  `Proofs/RuleCheck/`: clean. One `partial def` (`RuleCheckExe.lean:7`, the stdin loop), harmless.

## Answers to the four questions

1. **Python vs Lean per construct.** The 36 evaluators and `Lang.eval` agree construct by construct, with the
   exceptions in findings 5 and 6 (all "Lean answers or errors where Python does the other", none where both return
   different terms). The disagreement that matters is outside the language: the engine post-processes a rule set's
   result in Python (findings 1, 2).
2. **Silently dropped or changed.** Yes: `Under` and `OnTestedInput` premises (finding 3), the backward pullback and
   the forward alternative (findings 1, 2), and the smaller items in finding 7.
3. **Corpus vs Lean.** It does run the Lean `rulecheck` executable and compares terms, requirements and emissions
   exactly; a missing `lake` aborts by default. But the Python side of each comparison is a stand-in context, and
   several inputs are Python on both sides (finding 4).
4. **Lean meaning weaker than the engine's.** `Under` / `OnTestedInput` (no meaning), the pullback (missing gain),
   `Regime.desideratum` / `divisor` (exported separately, forward rules only).

## Findings

### 1. The engine's backward is not the generated backward (soundness, boundary)
`primitives/base.py:1023-1029`: `Primitive.backward` runs the rule set, then for an op with more than one input and a
term definition applies `pointwise.pullback` (`defn/pointwise.py:162-181`): input `i` broadcast over non-batch,
non-position axes gets `BROADCAST_BACKWARD_SUM.exponent(copies=length, mean=g, noise=g)` (common term in training,
noise term at init) and states `TRAINED_GAIN_READING` / `UNCORRELATED_COPY_GRADIENTS`.
`Rules/Backward.lean:9-12` is `rs.runBackward` only; nothing in `Rules/` or `rulecheck_fields.py` models the pullback.
- Counterexample shape: `mul(x, y)` or `add(x, y)` (both use `pointwise.inputs`, `primitives/mul.py:32`, `add.py:25`)
  with `x` laid out (batch, position, G, D) and `y` laid out (D,). `summed` gives `{1: {G axis}}`; the engine's gradient
  of `y` carries the copies gain over G, Lean's `Gen.mul.backward` (`Gen.lean:702`) returns `MUL_BACKWARD` alone. Lean
  under-states the gradient.
- Why nothing fails: the corpus would flag it only if such an op were in a corpus graph (I could not run it to check;
  a passing corpus implies none is). The branch gate watches `rules.py` and the primitives' own modules
  (`recorder_scope`, `rulecheck_differential_shared.py:1601-1617`), not `primitives/base.py` or `defn/pointwise.py`, so
  the untaken pullback branch is not reported.
- Callers: `rules.backward` (every gradient, so lr and eps); `Core/Attained.lean:412` reads `Gen.backwardRules` for
  attainment. Impact on a `certified` line not established (backward is not replayed, already listed).
- Fix: express the pullback in the rule language (a `Claim` over a `copies` item per input) so it is generated, or
  refuse in `Primitive.backward` when `summed(defn)` is non-empty until it is; add `base.py` and `defn/pointwise.py`
  to `recorder_scope`.

### 2. The engine can evaluate a forward expression that is not in `Gen.lean` (coverage)
`defn/rules.py:752-768`: for a `ProductRules` / `SumRules` rule set, when the core does not show the moment fact,
`forward` evaluates `joint_value` (`MONOMIAL_EXPONENT(partial, factor)`, or `Under((INIT_SUM_SEPARATION,), Cat(...))`,
`defn/rules.py:705-728`) in place of `declared.forward`. `rulelang/lean.py:298-306` emits `rs.forward` only, and drops
the subclass.
- The alternative is taken only when `hasattr(ctx, "graph")`. The corpus' `_Context`
  (`rulecheck_differential_shared.py:645-679`) has no `graph`, so no expected answer ever evaluates it.
- Today the two readings give the same exponents (a + b; max(a, b)), and the certificate replays the declared claim
  and requires its premise stated or core-shown (`CertData.lean:619-640, 687-700`), so the effect is rejection, not a
  wrong verdict. The gap is that a change to `joint_value` changes coefficients with no generated file, corpus query or
  Lean rule moving.
- Fix: generate the alternative as an `ite` on a flag the protocol carries (the core already decides `moment`), and
  give `_Context` a graph or assert the branch in the corpus.

### 3. `Under` and `OnTestedInput` have no Lean meaning, and six of their premises exist nowhere in Lean (soundness, partly O36)
`rulelang/lean.py:173-174` renders both as their inner expression. The checker takes a row's premises from
`Generated/Rests.lean` (`claims/rests.py`, built from `Claim.rests`), not from the rule. These premises are stated by
shipped rules through `Under` / `OnTestedInput` and appear in no file under `formal/TensorEngine/Generated` or `Core`:
"activation alignment" (`rulelang/__init__.py:469`, every `activation_gain`), "polar router rows"
(`defn/matrix.py:102`), "per-block grown action" (`matrix.py:115`), "tested-use noncancellation" and "routed sign
coherence" (`rules.tested_use_stated`), "init sum separation" (`defn/rules.py:728`).
- Consequence: deleting one of these `Under`s leaves `Gen.lean` byte-identical, the corpus unchanged (it compares no
  stated premise) and `unstated` (`CertData.lean:687`) silent. Only `tests/test_rulelang.py:121-229` (Python-side)
  would see it, for the cases it lists.
- Mitigation I could confirm: "activation alignment" and the update structure are carried as trusted assumption
  fields (`aa`, `ua`, `st`), so a verdict is relative to them. I found no such carrier for "polar router rows",
  "per-block grown action" or "init sum separation".
- O36 (todo) covers deriving premises from claims; it does not list this checker blind spot.
- Fix: emit `(.under [premise names] e)` (evaluating as `e`) and have `claimRests` add those names, or move each
  premise into the `rests` of the claim it guards.

### 4. What the corpus' Python side actually is (coverage)
- Expected answers come from a stand-in context (`_Context`, lines 645-679): `saturate` is `x.min(cap)`, `regime` is
  a no-op, `deviation` ignores its axis argument, `require_le` records unconditionally, no `graph`. The solver's
  contexts (`solve.py:979-1100, 7799-7862`) are reached only through the `sweep` queries, which compare values, not
  requirements.
- `exact` is always `xs[0]` (lines 965-972, 955), so Lean's `Env.atExact` substitution (`Lang.lean:254-257`) is never
  exercised with a different scale. It is live in certificate replays.
- An expected `ERROR` matches any Lean error (`_mismatches`, line 1695; `except Exception`, line 806). For the moved
  and `p=None` variants (`checked=False`) a Python crash in the stand-in and an unrelated Lean throw count as agreement.
- Vocabulary values sent as fields by calling `vocabulary` itself are Python on both sides: `floor_bound`,
  `stack_depth`, `read_share`, `chart_*`, `hidden_diagonal`, `routed_output`, `depth` (`rulecheck_fields.py:150-213`).
  The flags recomputed independently in `op_fields` (`transpose`, `zero_gain`, `selects`, ...) are a real comparison.
- Fix: run the checked recordings through `solve._EvalContext`; compare error classes (at least "refusal" vs "crash");
  add one query with `exact != xs[0]`.

### 5. A parameter regime read with no scales: Python no-op, Lean error (wording)
`semantics.py:381-385`: with `sigma` and `grown` both absent and `mu` absent the read returns `[]`; with `mu` present
and `saturates=False` it only records. `lean.py:157-161` emits `(.orElse (.var .sigma) (.var .grown))` and
`Lang.lean:327-331` takes `oneTerm`, which throws on both. Reached by `pool` ("positional bias", guarded by
`LIVE_BIAS`) and `sink_softmax` ("sink logit", unguarded, `primitives/sink_softmax.py:96`) on a frozen zero
parameter. Safe direction (a replay errors), but the Lean rule has no value where the engine has one.
Fix: `.regime` on an absent operand returns `[]` when `mu` is absent, as Python.

### 6. Lean accepts what Python refuses (wording)
None changes a value the engine returns; each makes "Lean evaluates" weaker than "the engine accepts".
- A claim argument with several terms and a negative coefficient: `TermCount` in Python (`semantics.py:95-97`),
  computed term by term in Lean (`Lang.lean:219-222`).
- `Acting` over a claim that declares `counts`: refused in Python (`semantics.py:117-119`), not in Lean.
- `Scale(term=i)` with `i` out of range: `IndexError` in Python, coefficient 0 in Lean (`Claim.lean:59-64`), so every
  term becomes the unit. Not validated at generation.
- An unknown emit channel, `targets_size` without `attrs[targets]` (`Lang.lean:163`, default 1), coherence
  `"diluted"` (`Gains.lean:38`).
- In backward and `param_activation` Python has `ctx=None`, so `Saturate`, `Require`, `Emit`, `Deviation`, `Regime`,
  `Acting` crash; Lean runs them on a default `Ctx` (`Lang.lean:381-392`).
Fix: reject these in `lean.py` (generation time) or mirror the refusals in `eval`.

### 7. Generator loose ends (wording)
- `OnTestedInput.routed` is dropped by `expr` but is not in `python_only` (`__init__.py:292`), so `arms()` and
  `claims(lean=True)` walk nodes Lean never receives: the branch gate can demand an arm, and `imports()` a claim
  module, that the generated rule does not have.
- `desiderata_lean` walks `rs.forward` only (`lean.py:321-323`); a `Regime(desideratum=True)` in a delta rule is
  dropped by both sides without an error (`_regime_effects` checks forward only).
- `RuleSet.state_direction` (a `Stated` premise), `ranks`, `reads_logits` are not emitted.
- `Rules/Claims/*.lean`, on the certificate checker's import path (`Core/Cert.lean:16` -> `Rules/Model`), are generated
  by a module under `tests/` (`tests/gen_rulecheck_claims.py`), selected by a regex over the Lean source
  (`exported`, line 41-45).

### 8. Hand-written Lean twins on the checker's import path (wording, same class as `Step.lean`)
`Rules/Gains.lean` and `Rules/Read.lean` restate `rules.py` by hand: `prune`, `effectiveCount`, `sumGains`,
`updateGains(Part)`, `propagationGain(Part)`, `actingRoutes`, `depthCoherencePolicy`, `structureOf`, `rankOf`,
`coherentEntry`, `shareOf`, `broadcastMeanOf`, `acrossEffectiveCount`. `Core/Cert.lean` replays through them. Only the
corpus (helper grid and rule calls) ties them to Python. Against "verified core, single source"; not in todo by name.
Fix: write these helpers in the rule language (they are claim reads plus `prune`) or have Python call the compiled
Lean ones.

### 9. `rule_language_sound_identity` is P -> P at `Reads.leaf` (wording)
`Proofs/RuleCheck/LangReads.lean:48-49`: `leaf` takes the theorem's conclusion as its argument, so `reads_sound` /
`rule_language_sound_identity` (`Generated/RuleCheck.lean:77`) and any `GenFwdHyp` hypothesis can be met by assuming
the bound. The content is in the concrete derivations (`genFwdHyp_linear_init`, `genFwdHyp_contract_coherent`,
`genFwdHyp_act`, `genFwdHyp_identity`), which do not use `leaf` for the claim reads I read.
Fix: credit the instances, not the generic theorem; or restrict `leaf` to a closed list of size and gain lemmas.

## Checked and sound as stated

- `Sum` (first operand outermost), `Cat`, `Sub`, `Scale`, `Times`, `MaxOf`, `Prune`, `Else`, `Term`, `If`, `Case`,
  `Need`, `Let` / `Ref` (eager, lexical, effects once), `Require` (bound read only with terms), `Emit`, `Do`,
  `Deviation` / `OnCopies` / `DeviatingAlong` / `FixedSums` (generator refuses any axis but `copy_axis`), `Each`,
  `Item`, `Acting` (parts evaluated before routing), `Claim` (`present` and not), the grown-part forward
  (`Model.lean:13-30` vs `rules.py:594-621`), `runBackward` / `runParamActivation`: same terms, order and effects.
- `UpdateGains`' rank: the generator refuses any rank read but the literal `Var("rank")` (`lean.py:36-43, 73-74`), so
  `Expr.readsRank` cannot split from Python.
- `Saturate`: Lean's ordered choice equals `min` on one axis; on several it is an upper bound of it, and
  `Reads.saturate` asks for the bound from both operands. `Exp.max` is componentwise: exact on a ray, an upper bound
  on several axes (stated in `Exp.lean`). A negative read of such a max would under-state, but `Reads` has no `sub` /
  `scale` constructor and asks `Lower` for negative coefficients, and the certificate is single-axis.
- `instantiate` (`defn/rules.py:771-829`) returns the declared rule set or raises: term-derived rules are the generated
  ones.
- `Regime.desideratum` reaches the core through `Generated/Desiderata` with keys matching `Cert.regimeReads`.

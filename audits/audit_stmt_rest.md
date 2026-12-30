# Statement audit: Rank, time.round / time.class, StepBound, Overlap, Product, Degree, Canonical, Lazy, Queries

origin/master b7a039b1a9. Read-only: nothing built, run or checked out. Prior audits (`origin/cl-audit-reports`,
`audits/audit_stmt_{time,cert,fold,reads}.md`, `audit_core_boundary.md`) and items open in `docs/todo.md` are skipped.

**Counts: soundness 0, over-strong-premise 2, wording / coverage 6.** No wrong coefficient and no vacuous theorem found.

Trusted path: no `sorry`, `axiom`, `native_decide`, `unsafe` or project `implemented_by` in the area. `decide +kernel`
appears only in the `Witness` example and two codec literals (`Proofs/Core/TimeStep.lean:567-576`,
`TimeCodec.lean:99-101`). `Core/Canonical.lean:93,107` runs Lean's own `withPtrEqDecEq` / `ShareCommon.shareCommon'`
(runtime pointer equality, the standard Lean TCB); `equivalent_sound` holds for any hash (`mixHash` is opaque).

## Depth of the read

- In full: `Core/{Rank,StepBound,Step,TimeApi,TimeStep,Product,Dependence,Overlap,Canonical,Degree,Lazy,Queries,Api}.lean`,
  `Proofs/Core/{Rank,Product,Canonical,Step}.lean`, the theorem section of `Proofs/Core/StepBound.lean` (575-764).
- Statements only: `Proofs/Core/{Overlap,TimeStep,TimeRound,Degree,Dependence}.lean`, the Lazy part of
  `Proofs/Core/Cert.lean` (96-126, 357-420, 633-700).
- Callers read: `core.py` (step_bound, update_rank, overlaps, product_laws, time_class, clip_binds, proved),
  `calculus.py::check_betas`, `defn/correspondence.py`, `defn/regions.py::_negates`, `defn/reads.py::_wire`,
  `defn/contract_premises.py`, `overlap.py`, `certificate.py::node_fields / overlap_lines / _rank_source`,
  `onset.py::_staircase`, `tests/test_plants.py::proved`.
- Not re-audited: `TimeFilter`, `TimeProgram*`, `TimeOrder`, `TimeUnits` (`audit_stmt_time.md`); `Lazy`'s proofs beyond
  their statements (`audit_stmt_cert.md` read `Proofs/Core/Cert.lean` in full).

## Over-strong premise (a hypothesis nothing in the core checks)

### O1. `equivalent_sound` identifies a parameter by its node position; only Python makes positions agree
- `Core/Canonical.lean:75-77`: a parameter leaf becomes `.param n ls`, `n` its node index in its own wire.
  `Proofs/Core/Canonical.lean:42`: `denote (.param n ls) = e.leaf n …`. `equivalent_sound` (`:158`) compares both wires
  under one `Env`, so "equal" means equal when node `n` of wire a and node `n` of wire b hold the same parameter.
- Counterexample at the statement: a = `[leaf P; input 0; mul]`, b = `[leaf Q; input 0; mul]`, P and Q different
  parameters with the same labels. `query` answers `1`; the theorem is true and says nothing about P·x = Q·x.
- What makes it safe today, all in Python: `reads._wire` (`defn/reads.py:181-183`) sorts `Param` nodes first when
  `axes` is given, and `correspondence.agrees` (`defn/correspondence.py:127-130, 184-195`) refuses a second `Param`
  on either side, so the one resource is node 0 in both wires. `regions._negates` sends no parameter.
- Callers: `defn/correspondence.py:217` (licenses a lowering), `defn/regions.py:80`.
- Also an over-refusal: any term with two parameters is refused whatever its spelling.
- Fix: put the leaf's identity on the wire (`p <id>`) and in `Form.param`, with `Env.leaf` keyed by it; or have
  `query` answer `_` unless each wire has at most one `.param` leaf, at node 0, and say so in the theorem.

### O2. `stepBound_unsupported_unbounded` needs `0 < b.weight 0`, which an `unsupported` verdict does not give
- `Proofs/Core/StepBound.lean:666-677`: hypothesis `hb0 : 0 < (b.weight 0 : ℝ)`. `verdict` (`Core/StepBound.lean:83-87,
  92-94`) returns `.unsupported k` from `b.positive` (weights ≥ 0) and `a_k ≠ 0 = b_k` alone; `k = 0` itself, or any
  denominator with a zero first tap, gets the verdict with `hb0` false.
- Caller: `calculus.check_betas` (`calculus.py:3391-3405`) raises "step is unbounded over the run (claim step_bound
  (e))" on every `unsupported` verdict.
- Latent: every shipped `second_moment_filter` is `Filter.ema(beta2)` (`calculus.py:1786, 2851, 3134`), whose first
  tap is `1 - beta2 > 0`.
- Fix: return `unsupported` only with a supported lag (`∃ j, 0 < b_j`, used as the witness in place of lag 0), else
  `undecided`; restate the theorem on that lag.

## Wording / coverage

- **W1. AdamW's refusal cites a theorem outside its hypothesis at beta2 = 0.** `stepBound_adam_unbounded`
  (`Proofs/Core/StepBound.lean:691-694`) assumes `0 < β₂`. `check_betas` queries the core for betas in `[0, 1)`
  (`calculus.py:3382`) and appends "proved on its executed step by `Core.Time.stepBound_adam_unbounded`" whenever the
  verdict is `unsupported` or `growing` (`:3403`). `(beta1 > 0, beta2 = 0)` gives `unsupported 1` (the EMA at 0 has one
  tap). The refusal is right (v_t = g_t²), the citation is not. Reach unverified: `Transform.beta_domain` may refuse
  beta2 = 0 first. Fix: prove the `β₂ = 0` case (lag 0 is supported) or drop the citation there.
- **W2. `time.round`'s marks have no statement.** `Queries.lean:167-168` lists `sval_stepOrder`, `sval_compact`,
  `sval_merge`, `round_roundTrip`: the update order's value and the codec. `round` also answers `historyUpper`,
  `bounded`, `attained` and `inflated` (`Core/TimeStep.lean:161-172, 185-194, 224-225`), which the engine reads as its
  `Orders.upper` marks (`onset.py:1612`). `docs/todo.md:2071` lists the marks only inside the staircase class; outside
  it `upperRead` / `stepAttained` / `inflatedKeys` have no specification at all. By reading they fail conservative
  (an undecided `le` counts as upper / inflated). Fix: state "a key marked attained read no upper reading and, for a
  falling step, sat at its cap" as a theorem of `stepKey`.
- **W3. Requests with trailing tokens are accepted by ten ops.** `Queries.lean:196-207, 222, 240-242` run
  `equivalent`, `step.leaf`, `fold`, `fold.history`, `transport.project`, `transport.axes`, `transport.fixes`,
  `separate`, `param.support` through `run'` with no end-of-input check (`Canonical.lean:115-118`, `Step.lean:23-27`,
  `Fold.lean:164-169`, `ParamUse.lean:29-45`, `Projection.lean:58`); every other op throws "trailing input". A field
  added on the Python side only would be dropped silently and the answer would concern the truncated request. Fix:
  one end-of-input check in `query` after every parser.
- **W4. Theorems cited as a decision's soundness that only restate its shape.** Same class as
  `audit_stmt_fold.md` D6; the Lean headers say so, the Python docstrings do not.
  - `Desc.rank_sound` (`Proofs/Core/Rank.lean:23-39`): `RankSpec.spectral` / `.rotated` say "a flat step's rank is its
    declared cap"; only `unread` (`rank_unread`) is a fact about the rule model. Cited by `core.update_rank`
    (`core.py:419-424`) and registered for `rank` (`Queries.lean:150`).
  - `Overlap.decide_sound`, `grams_sound` (`Proofs/Core/Overlap.lean:258, 401`) unfold `decide` / `grams`; the value
    (P^1/2 = max(pi, 1/|over|)^1/2, Theta(1) for a fixed dense input) is unproved. Cited by `core.overlaps`
    (`core.py:437-442`), whose answer is a coefficient input (`overlap.py:123`).
  Fix: say "shape only" in the two docstrings. For the dense branch a real lemma is cheap: unit vectors in a
  d-dimensional space have mean squared Gram ≥ 1/d, whatever the maps are.
- **W5. Two graph decisions do not require well-formed lines on every branch.** `Product.decideAt`
  (`Core/Product.lean:40-47`) reaches `Analysis.valid` only through `sideOk`'s `fresh`, so a graph with no one-sided
  unknown parameter is decided without `wellFormed`; `Overlap.gram`'s dense branch and `pairShared`
  (`Core/Overlap.lean:214-216, 309-319`) never read it. `decide_sound` (`Proofs/Core/Product.lean:114-121`) then speaks
  of `Reaches` / `FromZero` over lines with duplicate outputs or an uncarried stream. No reach: the engine writes the
  lines. Fix: `a.valid &&` at the head of `decideAt`, `gram` and `grams`.
- **W6. `stepBound_bounded` guards nothing shipped.** `check_betas` reads only `unsupported` / `growing`
  (`calculus.py:3391-3399`); `StepBound.constant` (`core.py:670-679`) has no reader. Fix: drop the field, or use the
  constant where the step's stated bound is read.

## Checked, no defect found

- **StepBound:** `stepBound_bounded`, `stepBound_unsupported`, `stepBound_growing`, `stepBound_growing_diverges`,
  `stepBound_growing_unbounded`, `stepBound_adam_unbounded` (for β₂ > 0). Not vacuous (the witness is x = a/b),
  equality r² = ρ is correctly `growing`, `RFilter.weight` matches `core.encode_filter` (tails folded into the heads
  from lag one), AMSGrad's pair is handled in Python (`calculus.py:1776-1781`). The refusal reads a general
  transform's premises as stated (the claim text says so).
- **time.class / time.round:** `staircase_collapse`, `staircase_feedback` (hypotheses are what `TimeApi`'s parsers
  and `staircaseClass` establish; the class is nonempty, `Witness`), `sval_stepOrder` against `stepValue` on every
  nonnegative ray, `round_roundTrip`. `_staircase` reads only `is True`.
- **Product:** `decide_sound`, `isolated_sound`, `producers_iff`. A parameter tied across the two operands, read by a
  common op, or reaching the other operand through a carry is refused by `fresh (reading m y) p`; a non-draw unknown
  parameter has no `draws` entry and is refused. Operands that are one tensor are decided, correctly: the law is then
  trivial and `CONTRACT_FORWARD_MOMENTS` stays stated (`contract_premises.py:75-76`). The gap from per-draw
  invariance to mutual independence is the documented trusted fact.
- **Overlap:** the three maps' draws cannot reach the norm's output (forward closure through the `through` ops), the
  dense branch's Theta(1) holds for any nonzero maps (rank ≤ d), a sum of lookups is bounded both ways by its largest
  collision. P36's diagonal term 1/T is not in `lookupGram`; it is dominated by the claim's `m` at lambda = O(1), which
  the claim states.
- **Rank:** `rank_unread`, `RankSpec.deterministic`, `rankOf_withRanks` (its `d.rank ≠ .exact` is `coreRank`'s test),
  `fieldsOf_rank`.
- **Canonical:** `canonical_ok`, `equivalent_sound` beyond O1: hash collisions only refuse, `scale` / `inverse` /
  `times` rewrites hold with tangents, label numbering is common by construction (`_verified` refuses a label outside
  the unified axes).
- **Degree** (second read after `audit_stmt_time.md`): every `transfer` arm against `step`; `ray_sound`'s `fixed`
  hypothesis, left open there, is dischargeable: `withinRow` (`Core/Degree.lean:164-173`) admits no move, ein or
  selection, so no node resizes a kept label and a faithful `Context.broadcast` is the identity on them.
- **Lazy:** `LazyMember`, `Desired`, `lazyCovers_covered`, `splits_disjOk` statements. In-stream ops are outside
  `Desired` and their rows are refused (`uncovered`), `lazyCheck` takes the first matching op only: refusals, never a
  wrongly justified row. `failedHere` treats a malformed projection as a failure.
- **Queries:** every theorem in `proved` has its `#print axioms` line (`tests/test_core.py`); `time.clip`, `overlap`,
  `passes`, `product` have no entry and their Python wrappers are not plant-exempt (`calculus.clip_binds` has a plant).

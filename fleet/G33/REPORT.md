F200-G33 | DONE | 41/46 rule sets need only a Q-module + term lists; 5 need more (prune on unknowns: attend, pool; effectful min: norm, route; negation of a max: concat); none is uncoverable

All 46 rule sets (one per primitive kind, master bbf02df) are covered by: a Q-module on data, a separate size sort
fixed at Exp, term lists as the free join, and a context monad for `saturate`, requirements, emits and reads. `Under`
and `OnTestedInput` read sizes only and are erased in Lean. No rule uses a strict comparison. Subtraction under a max
occurs once (concat.backward). Affine never meets a join: backward and param_activation run on Mono / Envelope only.

## Method

`census.py` walks every `RuleSet` of `rulelang.lean.rule_sets()` and marks each subexpression *data* (can carry
unknowns: `Input`, `Change`, `Var` sigma / mu / grown / grad / factor, `Item` input / change, `Deviation`) or *size*
(op sizes, attrs, assumption monomials, claim constants). `table.py` prints the table. Run:
`python fleet/G33/census.py census.json && python fleet/G33/table.py` (needs `pip install -e .`). Nothing was run
through pytest or Lean.

## Instances today

| instance | where | has | lacks |
|---|---|---|---|
| Exp (`Rules/Exp.lean`, `Mono`) | Lean `eval`; Python evaluation | add, sub, smul, componentwise max / min, `le` | ray-exact max on several axes (componentwise is an upper bound) |
| Envelope (max of mins) | Python evaluation (forward / trained scales, `fi.min(fo)`) | all of the above, exact on every ray; negation swaps max and min | a cheap normal form (`_summands`, `normal`) |
| Affine (Envelope constant + unknowns) | LP build: forward and delta only | add, sub, smul | max, min, `le` (`_prune` compares terms with equal unknowns only; `saturate` is a context method) |
| symbolic Mono (`attainment.sym`) | attribution of backward / param_activation | as Exp, one fresh axis per input | - |

`rules.backward` and `rules.param_activation` are never called on Affine (their `_max` needs `.max`).

## Table

Per direction: `algebra ops on data` then `reads / effects`.
Algebra: `+` add (data + data or data + size, claim linear forms), `k` positive rational multiple, `-` negation of a
data term, `M` join of data terms (`MaxOf`, or the backward root's max), `P` prune of data terms, `m` `Saturate`.
Reads: `U` Under, `T` OnTestedInput, `D` copy deviation, `Q` Require, `R` Regime, `E` Emit, `A` Acting,
`F` `factor_unknown`, `X` Fail, `s` size-only lattice work (sum / update / propagation gains, effective count, `Le`).
`(none)`: the backward has no expressions.

| rule set | forward | delta | backward | param_activation | tier |
|---|---|---|---|---|---|
| act | `+` `R` | `+` `Q` | `+M` `.` | `.` `.` | T1 additive |
| add | `+` `.` | `+` `.` | `+M` `.` | `.` `.` | T1 additive |
| attend | `+P` `s` | `+` `Us` | `+M` `Us` | `.` `.` | T4 order read on unknowns (prune) |
| bias | `+` `.` | `+` `.` | `+M` `.` | `.` `Us` | T1 additive |
| concat | `+` `.` | `+` `.` | `+-M` `.` | `.` `.` | T3 group (negation) |
| contract | `+` `s` | `+` `Us` | `+M` `s` | `.` `.` | T1 additive |
| delta_rule | `+k` `QRs` | `+k-` `UQs` | `+kM` `Us` | `.` `.` | T3 group (negation) |
| depth_push | `+-` `Qs` | `+-` `Qs` | `M` `.` | `.` `.` | T3 group (negation) |
| depth_read | `+` `Q` | `+` `QAs` | `+M` `.` | `+M` `Us` | T1 additive |
| depth_stack | `.` `.` | `.` `.` | `M` `.` | `.` `.` | T0 list only |
| dropout | `+` `QF` | `+` `.` | `+M` `.` | `.` `.` | T1 additive |
| expand | `+` `.` | `+` `.` | `+M` `U` | `.` `.` | T1 additive |
| feature_reduce | `+` `s` | `+` `s` | `+M` `.` | `.` `.` | T1 additive |
| feature_softmax | `.` `R` | `+` `Q` | `+M` `.` | `.` `.` | T1 additive |
| gain | `+` `.` | `+` `A` | `+M` `.` | `+M` `U` | T1 additive |
| grouped | `+` `UTs` | `+` `UTEAs` | `+M` `UTs` | `+` `Us` | T1 additive |
| hyper_residual | `+-` `QXs` | `+` `UDQAs` | `+M` `Us` | `.` `.` | T3 group (negation) |
| keymask | `+` `.` | `+` `.` | `+M` `.` | `.` `.` | T1 additive |
| lerp | `+` `.` | `+` `A` | `+M` `.` | `+M` `U` | T1 additive |
| linear | `+` `UTs` | `+` `UTEAs` | `+M` `UTs` | `+` `Us` | T1 additive |
| mix | `+` `s` | `+` `UDs` | `+M` `Us` | `.` `.` | T1 additive |
| mul | `+` `.` | `+` `.` | `+M` `.` | `.` `.` | T1 additive |
| norm | `+` `R` | `+-m` `.` | `+-M` `.` | `+M` `U` | T5 meet (saturate) |
| offset | `+` `.` | `+` `.` | `+M` `.` | `.` `.` | T1 additive |
| pointwise | `+k-` `QR` | `+k` `Q` | `+kM` `.` | `.` `.` | T3 group (negation) |
| pool | `+P` `Rs` | `+` `UQs` | `+M` `.` | `+` `.` | T4 order read on unknowns (prune) |
| position_reduce | `+` `s` | `+` `s` | `+M` `.` | `.` `.` | T1 additive |
| reshape | `+` `.` | `+` `.` | `+M` `Xs` | `.` `.` | T1 additive |
| residual | `+-` `Qs` | `+-` `Qs` | `+M` `.` | `+M` `U` | T3 group (negation) |
| rope | `+` `.` | `+` `.` | `M` `.` | `.` `.` | T1 additive |
| route | `+-` `.` | `+k-m` `Us` | `+-M` `Us` | `.` `.` | T5 meet (saturate) |
| scale | `+` `.` | `+` `.` | `+M` `.` | `.` `.` | T1 additive |
| scan | `.` `R` | `.` `Q` | `M` `.` | `.` `.` | T0 list only |
| score_bias | `+` `.` | `+` `.` | `+M` `.` | `.` `Us` | T1 additive |
| shortconv | `+` `T` | `+` `UTA` | `+M` `U` | `.` `.` | T1 additive |
| sink_softmax | `.` `R` | `+` `Q` | `+M` `.` | `.` `Us` | T1 additive |
| sinkhorn | `.` `R` | `+` `Q` | `+M` `.` | `.` `.` | T1 additive |
| softmax | `.` `R` | `+` `Q` | `+M` `.` | `.` `.` | T1 additive |
| spatial_pool | `.` `.` | `.` `.` | `M` `.` | `.` `.` | T0 list only |
| spatial_transform | `.` `.` | `.` `.` | `M` `.` | `.` `.` | T0 list only |
| step | `.` `.` | `.` `.` | `(none)` `.` | `.` `.` | T0 list only |
| stop_gradient | `.` `.` | `.` `.` | `(none)` `.` | `.` `.` | T0 list only |
| stream | `.` `.` | `.` `.` | `M` `.` | `.` `.` | T0 list only |
| stream_map | `.` `Q` | `+` `s` | `M` `.` | `.` `.` | T1 additive |
| unfold | `.` `.` | `.` `.` | `M` `.` | `.` `.` | T0 list only |
| zero | `.` `.` | `.` `.` | `(none)` `.` | `.` `.` | T0 list only |

concat's tier is one higher than the script prints: its backward negates a join (below), so it needs a lattice-ordered
group.

## Grouping by smallest generalisation

| tier | signature on data | rule sets | count |
|---|---|---|---|
| T0 | none: term lists only (cat, each, if / case, absent); root max in backward | depth_stack, scan, spatial_pool, spatial_transform, step, stop_gradient, stream, unfold, zero | 9 |
| T1 | + `add`, `const : Exp -> a` (a commutative monoid acted on by sizes) | act, add, bias, contract, depth_read, dropout, expand, feature_reduce, feature_softmax, gain, grouped, keymask, lerp, linear, mix, mul, offset, position_reduce, reshape, rope, scale, score_bias, shortconv, sink_softmax, sinkhorn, softmax, stream_map | 27 |
| T2 / T3 | + `smul : Q -> a -> a` (Q-module; negation only of single terms) | delta_rule, depth_push, hyper_residual, pointwise, residual | 5 |
| T4 | + dominance between data terms (`Prune`) | attend.forward, pool.forward | 2 |
| T5 | + `saturate : a -> a -> M a` (a meet, effectful) | norm.delta, route.delta | 2 |
| T6 | + negation of a join (lattice-ordered group) | concat.backward | 1 |

T0 to T3 (41 rule sets) are homomorphic for every instance. dropout is T1 but tests the instance (`factor_unknown`).

## Operations that are not homomorphic

| operation | why | rules |
|---|---|---|
| join (`MaxOf` of data, backward root max) | Exp's max is componentwise: equal to Envelope's on one axis, an upper bound on several. Affine has none | root: all 43 backwards with expressions; `MaxOf(data)`: concat, hyper_residual, lerp (backward); depth_read, gain, lerp, norm, residual (param_activation). Never forward or delta |
| negation of a join | -max is a min: componentwise it turns an upper bound into a lower one | concat.backward only: `Sub(Sum(SLICE, Item("input")), MaxOf(FORWARD))` (`primitives/concat.py:135`) |
| negation of a single term | linear, so homomorphic as arithmetic, but not monotone: the LP replaces the negatively read scale (`_LPContext.sound`: exact / held / previous solve), Lean reads `ctx.exact` | `Sub`: concat, delta_rule, depth_push, norm, pointwise, residual, route. Negative claim coefficient: hyper_residual, depth_push, residual (stream), norm.backward (x), route (normalizer) |
| `Prune` of data terms | reads `le` through differences; on Affine only between terms with the same unknowns, so the list's shape differs by instance (its max does not) | attend.forward, pool.forward (both built on Affine) |
| `Saturate` | Exp: ordered choice with the operand at `ctx.exact`; Envelope: exact min; Affine: a proof of x <= cap, else a new unknown, two rows and a disjunction | norm.delta (`defn/normalise.py:105`), route.delta (`defn/selection.py:104`) |
| `le` on sizes (`Le`, `EffectiveCount`'s K_eff >= 1, `_prune` inside the gain helpers, `fi.min(fo)`) | `le` on every ray is not `le` on one ray: branch and list shape can differ between several axes and a ray | `Le`: grouped.forward, linear.forward, hyper_residual.forward, reshape.backward. Effective count: attend, contract, pool, hyper_residual, mix. Gain helpers: 15 rule sets (`s` above) |
| `factor_unknown` | asks whether the factor is a monomial: a test of the instance, false in Lean by fiat | dropout.forward (`defn/mask.py:84`) |
| envelope of a product (Envelope + Envelope) | exact on every ray; only the representation (`normal`, `kind`, `terms`) is not preserved, and no rule reads it | not an obstacle: `add(data, data)` in 16 rule sets |
| strictness | no rule uses a strict comparison (`strictly_below` is called only from solve, onset, calculus, capture). The nearest reads are `growing` (count != 1) under `Under` and `Absent` | none |

The language already blocks negation under an implicit max: `Sub`'s subtrahend, a negative `Scale` and a negatively
read claim argument each demand one term (`TermCount`). Only an explicit `MaxOf` gets past it, and only concat does that.

## Reads

| read | operands | algebra need | rules |
|---|---|---|---|
| `Under` | `over` is a size in all 66 uses, 9 uses have none; 4 are `init_only` | none: logs stated premises where the size != 1. Lean emits `e` only | attend, bias, contract, delta_rule, depth_read, expand, gain, grouped, hyper_residual, lerp, linear, mix, norm, pool, residual, route, score_bias, shortconv, sink_softmax |
| `OnTestedInput` | `fan_in`, `positions` are sizes; reads `ctx.channel`, `ctx.tied`, the parameter's structure | none: logs premises. Lean emits `e` only | grouped, linear, shortconv |
| `shifted` (`claims.core.shifted`) | every `Claim.exponent` reading (34 rule sets read a claim on data) | a hook on the claim table, evaluation only; it compares the terms' rates on a ray, so it is not homomorphic | any claim-reading rule under `_EvalContext.rule` |
| copy deviation (`Deviation`, `OnCopies`, `DeviatingAlong`, `FixedSums`) | context | context read returning data terms | hyper_residual.delta, mix.delta |
| `Require` / saturating `Regime` | data <= size (24) or data <= data (5: depth_push, residual, hyper_residual delta; stream_map forward) | an effect `requireLe : a -> a -> M Unit` (LP: a row; evaluation: `le`) | 21 rule sets (`Q`, `R`) |
| `Emit`, `Acting` | data terms to channels | effect only | grouped, linear (emit); depth_read, gain, grouped, hyper_residual, lerp, linear, shortconv (acting) |

Reciprocal reads are the negations above. `Regime.divisor` and `.desideratum` are Python-only marks.

## Minimal signature covering 100%

```
-- sizes: one fixed sort, never an unknown. All `s` work (gains, effective count, Le, prune, min(fi, fo)) stays here.
Size := Exp                                        -- Envelope where Python keeps min(fi, fo) exact
class ScaleAlg (a) where
  const : Size -> a                                -- additive hom
  add   : a -> a -> a
  smul  : Rat -> a -> a                            -- sub a b := add a (smul (-1) b); b is one term
class ScaleCtx (M) (a) extends Monad M where
  join      : a -> a -> M a                        -- MaxOf on data and the backward / param_activation root
  dominated : a -> a -> M Bool                     -- Prune on data
  saturate  : a -> a -> M a
  requireLe : a -> a -> M Unit
  emit      : Channel -> a -> M Unit
  deviation : Nat -> M (Option (List a))
  read      : Stated -> Option Size -> M Unit      -- Under / OnTestedInput: a writer; erased at Exp
  factorUnknown : M Bool
```

- `eval : Expr -> M (List a)` with lists as the free join: `Sum`, `Cat`, `Term`, `Else`, `Absent`, `Need`, `Let`,
  `If`, `Case` need nothing of `a`.
- At Exp: `join` = `Exp.max`, `dominated` by `Exp.le`, `saturate` = the ordered choice at `ctx.exact`, `read` = unit,
  `factorUnknown` = false. This is `Rules/Lang.lean`'s `eval` with `Exp` abstracted, so equality at Exp is by `rfl` /
  structural induction.
- Homomorphism theorem scope: for a module hom `h` commuting with `const`, list-equality holds for the 41 T0-T3 rule
  sets' forward and delta (and backward up to the root join). For `join` state it per ray (one axis); for `Prune`
  state max-equality, not list-equality; for `saturate` and `requireLe` state it as refinement of the context, not
  as an algebra law; concat.backward needs `h` to preserve min as well (true per ray, false for componentwise Exp
  against Envelope).

## Cannot be proved equal to the shipped Python from Lean as it stands

Not a coverage gap of the signature, but outside what `Rules/Gen.lean` carries: `Under.over`,
`OnTestedInput.fan_in / positions` (`python_only`), `Regime.divisor / desideratum`, `Fail`'s formatted arguments, the
held-reading logs (`_used`, `Let` / `Ref`), `shifted`, and `Var("rank")` outside `UpdateGains`.

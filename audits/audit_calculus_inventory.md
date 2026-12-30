# Calculus inventory: hand-written per-op rule code left (origin/master b7a039b1a9, 2026-12-30)

Static read of `origin/master` (`git show` / `git archive` into a scratch dir, stdlib `ast` line counts). Nothing was
run, built or measured. Line counts are code lines (no blanks, comments or docstrings).

## The three numbers

| Number | Value on origin/master | Source |
| --- | --- | --- |
| Hand-written per-op rule lines | **6,056** code lines in `primitives/` (46 kinds); **577** allowlisted hook overrides over 37 hooks; **19** kinds with a hand `predict`; **27** kinds whose exponent `rule_set` is not read from their term | this audit; `tests/primitive_hooks.json` |
| Generality probes deriving | **35 / 52** (17 refused) | `tests/generality_known_failures.txt`, `tests/generality_probes.py` |
| Certified fraction | **15 / 355** strict, as `docs/todo.md` R0 states it; not re-measured (read-only). `cl-cert-integration` (162/355 per the 12-26 note) is still unmerged | `docs/todo.md` line 247 |

The 12-25 figure "567" was the allowlist's override count, not lines; it is 577 now (up 10).

### What the 6,056 lines are

| Part | Lines |
| --- | --- |
| Hook override bodies (the 577 overrides) | 3,216 |
| Module helpers reached only from those hooks | 2,132 |
| Rule-language constants reached from hand rule sets / hooks | 361 |
| Other per-kind methods (private helpers, new public names) | 183 |
| Hand `rulelang.RuleSet(...)` literals | 164 |

Excluded as declarations a calculus consumes: builders (788), `defn` terms and their helpers (682 + ~1,280),
`claims` / `assumes` / `sums` / `surface` declarations, conformance cases (187), helpers other modules import (690).

`primitives/base.py` (3,012 code lines) is not in the total: `Primitive` has 186 hooks in 1,399 lines; 149 are never
overridden (119 read the Defn term, the rest are generic defaults); 37 are overridden somewhere. Four have no default
at all and raise: `carried`, `dependence`, `init_parity`, `limit` (46 / 46 / 46 / 44 overrides). All 46 kinds have a
Defn now, so base.py's 51 `defn is None` branches are dead transitional code.

`defn/` (about 12,400 code lines) names no kind (the dispatch allowlist has no `defn/` entry). It does hold family
shape modules matched structurally and used by one family each: `alternating` (228, sinkhorn), `scan` + `rec` (353,
delta_rule), `selection` + `selected_updates` (406, route), `normalise` (341, norm), `fold` (287, residual family),
`matrix` (161), `key_sum` (89, attend), `mask` (70, dropout), `contract_premises` (205), `retention` (148): about
2,290 lines. They are per-transform rules, not per-kind hooks, and are not in the total. `fold._stated` and
`normalise._stated` still key on attr names (todo R10); `defn/` reads `op.attrs` by name in 27 files (about 80
sites, `base_factor`, `over`, `uses`, `eps` most often).

## By hook family (shared missing piece)

Lines = override bodies + helpers only they reach. "Calculus today" is what `Primitive`'s default already reads from
the term.

| Hook family | Lines | Overrides | Calculus today | Why kinds still override |
| --- | --- | --- | --- | --- |
| `first_step` (+ `first_step_excluded`, `first_step_profile`) | 1,321 | 16 + 13 + 6 | `defn/linear_step.step_rule`: sums of linear forms, product of two forms, mask draw, scalar function | no Param adjoint law (linear, norm, lerp, shortconv), no bilinear Gram law (contract, attend, mix, pool, hyper_residual), no normalised-row law (softmax family, sinkhorn), no position statistics (13 exclusions) |
| `limit` (+ `limit_fluctuation`, `limit_masked`) | 1,111 | 44 + 12 + 12 | none: the base raises | no term-to-tape compiler in Python (`Core/NetsorTermCompile.compile` is the Lean one) |
| `index_map` (+ `local_along`, `axis_links`) | 448 | 24 + 6 + 4 | `defn/reads` via the core's `Core/Term.lean` | hand maps are sharper: `origins`, window covers, `prefix`, `block`, `detached`, mask support, rotate / prefix feature maps |
| `trace` / `traced` | 386 | 11 + 11 | `defn/surface.Surface` (5 kinds use it) | Surface has no axis-role preconditions, parameter arguments, second traced function |
| `init_parity` | 261 | 46 | slot parity facts exist (`slot_algebra.facts`: odd / even / joint, used by `flip_parity`) | no default; a sum over a growing label re-implements `provenance.product_coherence` per kind (contract, mix, linear, delta_rule, feature_reduce) |
| `lipschitz` (+ `lipschitz_layouts`) | 273 | 29 + 8 | `defn/lipschitz._Walk`: Input, Param, Fac, Const, Buf, Draw, Stop, broadcast, crop, Co | no `Ein`, `Red`, non-broadcast `Move`, `Sel`, `Rec` node rule |
| `sum_rule` | 216 | 12 | `accumulate.sites` + `product_gain` | exponential-row denominators, Fold depth sums, lookup row gradient; norm and route copy the base loop after one pre-check |
| `invariance` (+ `rescaling`) | 264 | 27 + 35 | `core.degrees` (step 4), used only by `normalise.rescaling`; `regions.action` (pointwise); `scalar.affine`; `queries.passes_shift` | `rescaling` default pins every slot; ties (joint rays) are not a core query; shift invariances are per kind |
| `predict` | 154 | 19 | `defn/laws.predict` | notes the evaluator does not carry (visibility, stack counts), zero-filled `Aff` windows, position covariance, shared leaves, `Pred` tables (todo R10 lists each) |
| `capture_law` / `capture_inputs` | 132 | 34 + 14 | none: default `UNKNOWN` | no fold of the capture law over the term |
| `carried`, `dependence` | 192 | 46 + 46 | none: the base raises | never derived; both are read off the term's labels and products |
| `own_stated` | 106 | 22 | `assumes` + claim `rests` | attr-dependent variants |
| `entry_tail` | 97 | 15 | `keeps_entries` case | sums, products, reductions, regroups |
| Small structural flags: `own_gains`, `gradient_order`, `equivariant`, `forward_zero`, `backward_zero`, `changes`, `affine`, `keeps_entries`, `constants`, `copy_backward`, `vanishing_order`, `radial_inputs`, `forward_value` | 210 | 14 + 9 + 19 + 5 + 2 + 4 + 2 + 1 + 2 + 2 + 3 + 1 + 1 | each has a term default | `diff.tangent` gives no order through Fold / Rec / Sel; `structure.own_gains` covers no mixing; concat and grouped-conv terms refuse `constants` |
| Hand rule sets + their constants | 525 | 27 kinds | `defn/rules.read` compiles a term to transfers (19 kinds use it) | no two-operand Gram transfer, no general quotient, `Cat` / windowed `Aff` moves, `Rec` beyond rank one, alternating rows |

## Per kind

Rule lines, largest hooks, and what is left once the general rules above exist.

| Kind | Lines | Largest hooks | Replaced by | Genuinely primitive remainder |
| --- | --- | --- | --- | --- |
| norm | 621 | first_step 122, limit 53 (+180 helpers), invariance 32, sum_rule 26 | Param-adjoint law; term limit; degrees | eps / floor regimes of the limit (degenerate rows, held eps, tail guard) |
| softmax | 500 | row-law helpers 403 (shared with attend, pool, sink), index_map 17 | normalised-row law as a moment-calculus leaf | the row moments themselves (Mehler series, quadrature) |
| reshape | 442 | invariance 36, axis_links 32, index_map 32, limit 28, local_along 21 | `entry_map` (executed index map) for every read fact; term limit | none |
| pool | 370 | first_step 96 (+78), trace 41, sum_rule 14 | Gram law + row law; Surface | none beyond softmax's |
| mix | 280 | first_step 38 (+64), init_parity 36, trace 32, copy_backward 22 | Gram transfer; parity walk; Surface | `copy_backward` (stream mixing on copies) until `structure.centered` covers an `Ein` |
| feature_softmax | 257 | root enclosure helpers 115, predict 12, first_step 15 | row law leaf | `_root` Bernstein enclosure (a certified moment op) |
| linear | 254 | first_step 82, init_parity 48, sum_rule 24, constants 15 | Param-adjoint law; parity walk; `matrix` site in `accumulate` | Z-dot history of a reused weight (a Param-leaf rule, once) |
| keymask | 241 | Visibility class 40, limit 26, trace 25 | key projection carried in `Law` (`defn.keys.propagate`); Surface | top-k `Sel` (ties, selector covariance) |
| route | 225 | own_stated helpers, trace 41, limit 24, sum_rule 20 | `selection` module already; sum_rule pre-check; Surface | routed selection (data-dependent support) |
| delta_rule | 211 | limit 42, sum_rule 38, lipschitz 21, init_parity 19 | parity walk | matrix-state recurrence (`Rec`): limit, Lipschitz series, sums |
| concat | 208 | first_step 66, lipschitz 20, index_map 13 | `Cat` move in `entry_map` / `step_transport` / `_Walk` | none |
| depth_read | 184 | sum_rule 19, limit 15, trace 15 | row law + Gram transfer over the ENTRIES label | none beyond softmax's |
| contract | 176 | first_step 70, init_parity 27 | Gram transfer + bilinear first-step law | none |
| hyper_residual | 161 | first_step 24, copy_backward 18, lipschitz 10 | two Gram transfers under an add; Fold depth sums | `copy_backward` as mix |
| sink_softmax | 147 | first_step 26 (+39), trace 22 | row law with an extra operand; Surface | sink-row moments |
| spatial_pool | 141 | limit 22 (+70), lipschitz 11 | windowed `Aff` + `Red` in `_Walk` and the term limit | max-pool winners in the limit |
| attend | 137 | first_step 46 (+42), lipschitz 7 | Gram law over keys (`key_sum` exists for exponents) | none |
| sinkhorn | 133 | first_step 26 (+43), own_stated 6 | `alternating` module already | alternating-normalisation moments |
| rope | 97 | trace 23, limit 12, predict 11 | Surface; term limit | rotation's cross-position correlation (mean cosine) |
| feature_reduce | 91 | init_parity 17, limit 12, entry_tail 10 | parity walk on `Red`; term limit | none |
| spatial_transform | 89 | index_map 16, limit 14, lipschitz 13 | `entry_map`; `_Walk` moves | none |
| shortconv | 86 | first_step 18, sum_rule 9 | Param-adjoint law over an `Aff` window | none |
| dropout | 75 | limit 27, trace 20 | Surface | fresh-`Draw` limit |
| lerp | 73 | first_step 30 (+25) | weighted-sum law over the parameter's draw (todo R10) | none |
| residual | 68 | sum_rule 25, limit 15 | Fold depth sums from the term; term limit | none |
| offset | 67 | limit 16 (+ table helpers) | term limit with `Buf` leaves | none |
| depth_push, depth_stack | 110 | predict 12, trace 12, limit 7 | ENTRIES count carried in `Law`; Surface | none |
| grouped | 64 | trace 28, index_map 7 | Surface; core reads | none |
| act, pointwise | 105 | capture_law 11, forward_value 13 | capture fold; chart profile | none |
| scan | 56 | limit 12 | additive `Rec` transition | none |
| position_reduce, unfold, expand, scale, score_bias | 229 | lipschitz, limit, index_map | `_Walk` `Red` / `Move`; term limit; core reads | none |
| mul, gain, add, bias, stream, stream_map, zero, stop_gradient, step | 157 | two-line declarations | structural declarations, degrees, parity walk, capture fold | none |

Genuinely primitive (stays, as a calculus leaf rather than a hook): softmax / sink / feature-softmax row moments,
sinkhorn's alternating moments, the delta rule's recurrence, routed and top-k selection, a fresh draw's limit, norm's
eps regimes in the limit, rope's rotation correlation. About 1,300 of the 6,056 lines.

## Refused generality probes against the general rules

| Root cause (refusal) | Probes | Rule that fixes it |
| --- | --- | --- |
| `Co(div)` / `Co(mul)` / `Co(sub)`: "a coordinatewise value, finite-change and adjoint claim on this range" (`defn/rules._coordinate`) | 11: softmax_noshift, softmax_mean_shift, softmax_live_max, softmax_temp_hand, softmax_two_axes, temp_extra_exp, temp_inner_simplex, temp_reordered, softsign, mean_abs_norm, powermean4 | task 10: the general quotient by a certified positive, homogeneous denominator, plus reciprocal / pow / log / `Stop` in `Core/Canonical` so respelled softmaxes reach `softmax_parts` |
| `Ein`: "a Gram law for this contraction and its two adjoint sums" (`defn/rules._contraction`) | 3: scores_ein, scores_reduce, sigmoid_attention | task 9: the two-operand Gram transfer |
| "a value and derivative in the verified scalar chart calculus" (`defn/regions`) | 2: abs_max (`Co(max)` of two charts), rms_pool (`sqrt` of a position mean of squares) | abs_max: a binary max in the chart calculus (not in the top 10). rms_pool: task 10's denominator statistic read on its own |
| `Rec`: "a differentiated transition bound" | 1: cumsum_mixer | an additive `Rec` transition (next tier) |

Tasks 1 to 8 fix no probe: they delete hooks for shipped kinds. Tasks 9 and 10 cover 14 or 15 of the 17.

## Top 10 consolidation tasks

Ranked by lines removable per unit of work (a unit is roughly one lead task). Estimates are from reading, not from a
build. Each is derive-must-match: the hand hooks on the rulecheck corpus and the release models are the oracle; the
hook, its allowlist entry and its redundant tests are deleted in the same change.

| # | Task | Lines | Overrides | Units | Lines / unit | Probes |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | Structural declarations from the term | 396 | 164 | 1.5 | 264 | 0 |
| 2 | Degrees and invariances from the core | 230 | 62 | 1 | 230 | 0 |
| 3 | `trace` from `Surface` | 330 | 22 | 1.5 | 220 | 0 |
| 4 | Capture law as a fold over the term | 132 | 48 | 0.75 | 176 | 0 |
| 5 | `init_parity` as one term walk | 261 | 46 | 1.5 | 174 | 0 |
| 6 | Lipschitz node rules for `Ein`, `Red`, `Move`, rows | 240 | 37 | 1.5 | 160 | 0 |
| 7 | `limit` compiled from the term | 480 | ~55 | 4 | 120 | 0 |
| 8 | `sum_rule` sites completed | 170 | ~9 | 1.5 | 113 | 0 |
| 9 | Two-operand Gram transfer and bilinear first-step law | 420 | 4 kinds' rule sets + 4 `first_step` | 4 | 105 | 3 |
| 10 | General quotient rule and canonical respellings | 107 now (about 400 more once the row law is a leaf) | 3 kinds' rule sets | 3 | 36 | 11 to 12 |
| | **Total** | **2,766** | **about 450 of 577** | 20.25 | | 14 to 15 |

### 1. Structural declarations from the term (396 lines, 164 overrides)

Goal: delete every override of `carried`, `dependence`, `own_gains`, `gradient_order`, `equivariant`,
`first_step_profile`, `forward_zero`, `backward_zero`, `changes`, `affine`, `keeps_entries`, `local_along`,
`axis_links`; `carried` and `dependence` get a default in `Primitive` in place of the raise.
- `carried`: the inputs whose FEATURE labels reach the output at the same slot (`defn/reads.feature_labels`,
  `defn/images`). The 46 hand values are the oracle (e.g. attend `inputs[1:]`, linear `()`, pool by `overlap`).
- `dependence`: `pairs` from distinct `Input` subterms under one `Ein` / `Co(mul)`; `sum=True` under `Co(add)`;
  `along` from the summed labels of a `Red` / `Ein`; `averaged`, `given_input`, `across`, `logits`, `means` from the
  label's `count` and the row structure (`defn/key_sum`, `defn/rows`, `defn/selection`).
- `gradient_order`: nine kinds set `first_order` because `diff.tangent(values=True)` returns nothing through Fold,
  Rec, Sel or a key sum; extend `tangent`, then delete.
- `own_gains`: extend `defn/structure.own_gains` to moves (`own_first` / `own_sum`) and to an `Ein` with a weight.
- `local_along`, `axis_links` (reshape 53 lines): read from `defn/entry_map` (the executed index map).
Missing piece: a default for the two raising hooks, and `tangent` through folds. Files: `primitives/base.py`,
`defn/structure.py`, `defn/diff.py`, `defn/reads.py`, every `primitives/*.py`, `tests/primitive_hooks.json`.
Risk: the attention-family `Dependence` fields; if one does not derive, leave that override and say which.

### 2. Degrees and invariances from the core (230 lines, 62 overrides)

Goal: `Primitive.rescaling` returns `core.degrees(op, defn)` for every kind (today only `normalise.rescaling` calls
it; the default pins every slot); `invariance` follows from degrees, `scalar.affine` and `queries.passes_shift`.
- Delete all 35 `rescaling` overrides (79 lines). Their degree tables are the oracle.
- Ties (add, bias, concat, lerp `equal(...)`; delta_rule's k^2 beta; hyper_residual's four-slot ray) are joint rays:
  add a joint-slot query to the core degree decider (slots scaled together, as it already does for a parameter's
  occurrences), with its soundness lemma.
- `stated` (a floor's premise) comes from `FloorDegree`; pointwise's `missing_law` stays the refusal.
- `invariance` (27 overrides, about 150 of 185 lines): SHIFTS / FEATURES pass through an affine term; SCALE through
  a degree-one slot (`derived_invariance` already does this half). norm's 32 and reshape's 36 lines are the hard
  cases; keep what does not derive.
Missing piece: joint degrees in the core. Files: `core.py`, `formal/TensorEngine/Core/` (the degree decider),
`primitives/base.py`, `defn/normalise.py`, `radial.py`.
Also the base for task 10 (a degree-zero quotient).

### 3. `trace` from `Surface` (330 lines, 22 overrides)

Goal: the 11 kinds with a hand `trace` / `traced` (pool 41, route 41, mix 32, grouped 28, keymask 25, rope 23,
sink_softmax 22, dropout 20, depth_read 15, depth_stack 8, depth_push 4) declare a `Surface` as delta_rule,
hyper_residual, shortconv, sinkhorn and stop_gradient do.
Missing in `defn/surface.py`: axis-role preconditions read from the builder's term labels (each hand trace checks
"(batch, positions, *features)" by hand), an argument that must be a directly used parameter (depth_read, grouped),
optional arguments, a kind with two traced functions (keymask's `objective`), an external function table (dropout's
drop paths). Not coefficient rules, but 22 allowlist entries and the frontend's last per-kind code.
Files: `defn/surface.py`, the 11 kind modules, `frontend.py`.

### 4. Capture law as a fold over the term (132 lines, 48 overrides)

Goal: `capture_law` and `capture_inputs` computed by one walk in `defn/` (beside `defn/premises.capture_stated`):
`Co(add)` -> `join_scaled` over the operands' scales (energy share by size for a `Cat`); added constant or parameter
-> `shifted`; an `Ein` or `Red` over an averaging label (keys, block, selected members, taps) -> `averaged`, `UNKNOWN`
under `JointLaw.UNKNOWN`; a move -> its input's law, `UNKNOWN` when it indexes positions; a product -> mul's power
rule (`defn.scalar.powers`); a scalar function -> act's rule from its chart profile (odd, homogeneous, Gaussian mean).
The 34 hand rules are the oracle; mul's and act's 11 lines each are the only non-trivial ones.
Files: new `defn/capture.py`, `primitives/base.py`, `capture.py`.

### 5. `init_parity` as one term walk (261 lines, 46 overrides)

Goal: a default `init_parity` reading the term: `Co(add)` / `Cat` -> `par_merge`; `Co(mul)` / `Ein` -> `par_mul`;
an odd scalar function -> its input's parity, any other -> `par_generic` (`slot_algebra.facts(...).odd`, which
`flip_parity` already reads); `Stop`, moves, folds -> pass.
One rule for a sum over a growing label (`Ein` or `Red`): map labels to operand axes, call
`provenance.product_coherence` / `summed_parity` / `repeated_axes`, append the `Contraction` or `record_sum`. That
replaces contract (27), mix (36), delta_rule (19), feature_reduce (15), depth_read (9).
One Param-leaf rule: linear's reused-weight history (`sweep.fed`, `sweep.hist`, the Z-dot merge; 28 + 20 lines) keyed
on `defn/matrix`'s transpose; bias's draw cases (12) keyed on `defn/stochastic.stored_axes`.
Oracle: `provenance.init_provenance` output (parities, `contractions`, sums) on the corpus must be identical.
Files: new `defn/parity.py`, `provenance.py`, `primitives/base.py`.

### 6. Lipschitz node rules (240 lines, 37 overrides)

Goal: `defn/lipschitz._Walk.rule` gains the nodes it refuses today, so the 29 `lipschitz` and 8
`lipschitz_layouts` overrides go (the latter is true exactly when `lipschitz` is not overridden).
- `Ein`: Cauchy-Schwarz bilinear bound with the head-spread premise (contract, mix, attend, hyper_residual, linear
  with a Param operand).
- `Red` sum / mean / max: c sqrt(m) over the reduced labels (feature_reduce, position_reduce, spatial_pool).
- `Move` beyond broadcast: gather, regroup, `Cat`, pad, window; multiplicity from `defn/entry_map` (expand, reshape,
  concat, unfold, spatial_transform, depth_push / stack).
- Exponential rows: the l1 bound 1/2 (softmax, sink_softmax, feature_softmax, pool, depth_read).
- `Sel` on a tie: `no_rule` (keymask top-k, route).
Stays: delta_rule's series (21), sinkhorn (5) until a divisor without a fixed floor is bounded (todo R10).
Files: `defn/lipschitz.py`, `lipschitz.py`; todo O38's open Lipschitz items apply.

### 7. `limit` compiled from the term (480 of 1,111 lines, about 55 overrides)

Goal: `Primitive.limit` default = a term-to-tape compiler in `tp/`, the Python counterpart of
`Core/NetsorTermCompile.compile`: `Input` / Param leaf; `Co(add)` -> `tape.add`; scalar `Co` -> `model.smooth`;
`Ein` -> `tape.bilinear` with `moment` = its growing summed labels and `record_fluctuation`; `Red` -> `tape.reduce`;
`Fac` -> `tape.scale`; a move -> `fixed_map` / `linear_map` carrying the mask; a `Buf` / `Const` leaf -> `Node.leaf`.
`limit_fluctuation` (an op linear in input 0 with a deterministic coefficient) and `limit_masked` follow from the term.
Stays hand-written for now: norm (233 lines of eps regimes), delta_rule (63), spatial max pool (92), dropout (27),
keymask top-k (26).
Largest block of lines, but it serves the TP validation tool, not coefficients: schedule after 1 to 6.
Files: `tp/program.py`, new `tp/compile.py`, `primitives/base.py`, 44 kind modules.

### 8. `sum_rule` sites completed (170 of 216 lines)

Goal: the base `sum_rule` (`defn/accumulate.sites`) covers what 12 kinds override.
- norm and route repeat the base loop after one pre-check (`BOUNDED_CENTRED_SHARE`, a `Red` special case): make the
  pre-check a site premise and delete the copies (46 lines at once).
- An exponential row's denominator and weighted sum as sites (pool, sink_softmax, depth_read).
- Fold depth sums from the term's writes in place of `stream_depth_sums` (residual, hyper_residual).
- A lookup's row gradient and a tap window as `defn/matrix` sites (linear, shortconv, score_bias).
Stays: delta_rule (38). Files: `defn/accumulate.py`, `primitives/base.py`.

### 9. Two-operand Gram transfer and bilinear first-step law (420 lines, 3 probes)

Goal: `defn/rules._contraction` ends in a general transfer for `Ein(a, b)` where it now raises "a Gram law for this
contraction and its two adjoint sums": forward CLT or coherent per summed label by the parity verdict (task 5's
`Contraction` record), and one adjoint sum per operand with its own count (`defn/key_sum` already does this for the
keys case). Registered for Lean replay like the other transfers.
- Deletes the hand rule sets and constants of contract, mix, attend, hyper_residual (125 lines); the compiler then
  builds them from their terms.
- Fixes scores_ein, scores_reduce, sigmoid_attention.
- Second half: the same law in `defn/linear_step` (a product of two forms summed over a label, both adjoints),
  replacing `first_step` of contract (70), mix (38 + 64), attend (46 + 42), hyper_residual (24).
The exponent half is about 1.5 units and lands alone. The first-step half needs the measured attention misses in
todo R10 (W_k / W_q over-prediction growing with head width) resolved in theory first: do not port those numbers.
Files: `defn/rules.py`, `defn/program.py`, `defn/key_sum.py`, `defn/linear_step.py`, `rulelang/`.

### 10. General quotient rule and canonical respellings (107 lines now, 11 to 12 probes)

Goal: a `Co(div)` whose denominator is certified positive and homogeneous derives in `defn/rules._coordinate`,
where it now needs "a certified nonzero denominator and inverse moments at both endpoints".
- Value, change and adjoint of x / N(x) from the degrees (task 2: degree zero overall), the divisor certificate
  (`defn/scalar.divisor`, the constants' POSITIVE kind) and the row certificate (`defn/rows.certified`, core
  `rowAt`). Covers softsign, mean_abs_norm, powermean4, softmax_two_axes; rms_pool if N alone is readable.
- `Core/Canonical`: reciprocal, pow, log and a `Stop` shift, so `e * pow(sum e, -1)`, `exp(z - log sum e)` and the
  mean- or live-max-shifted forms reach `softmax_parts` (todo R10 names exactly this gap). Covers softmax_noshift,
  softmax_mean_shift, softmax_live_max, softmax_temp_hand and the three temperature variants.
- Deletes the hand rule sets and constants of softmax, sink_softmax, feature_softmax (79 lines) and softmax's
  `_pattern_coefficients` / `_rational` / `_union` (27).
Lowest lines per unit, highest probe value: 11 to 12 of the 17. The row moments (about 400 lines in softmax,
feature_softmax, sink_softmax) stay until they are moment-calculus leaf ops.
Files: `defn/rules.py`, `defn/canonical.py`, `defn/correspondence.py`, `formal/TensorEngine/Core/Canonical*`.

## Next tier (not in the top 10)

- Core read sharpness for `index_map` (about 300 lines, 24 overrides, 4 units, Lean): `origins`, window covers,
  `prefix`, `block`, `detached`, mask support in `Core/Term.lean` `transfer`; mul's zero gate moves to `defn/reads`.
- First-step Param adjoints (about 230 lines, 3 units): linear, norm, lerp, shortconv (todo R10 "Next").
- `predict` gaps (154 lines, 3 units): visibility and stack counts carried in `Law`, zero-filled windows, position
  Grams; unlocks the 13 `first_step_excluded` kinds.
- Additive `Rec` transition (about 80 lines, 2 units): scan's rule set, cumsum_mixer.
- Binary max in the chart calculus: abs_max.
- Delete base.py's 51 `defn is None` branches (every kind has a term): under one unit, no behaviour change.
- `entry_tail` (97 lines) and `own_stated` (106 lines): small walks over the term, after task 1.

## Method and limits

- Hooks are the public names of `Primitive` and of kind classes, as `tests/test_primitive_hooks.py` defines them;
  builders, `defn`, `claims`, `surface`, `conformance_case` and annotation-only declarations are excluded.
- A module helper counts as rule code if a hook or a hand rule set reaches it; as declarative if only builders,
  `defn` or the conformance case do; helpers imported by other modules are listed apart (690 lines, e.g. route 203,
  delta_rule 105): some are rule code used elsewhere, so 6,056 is a lower bound by up to that much.
- "Removable" and "units" are reading estimates. Each task's oracle is the existing hand rule on the corpus; any
  override that does not derive stays and is named.
- Not checked: the Lean side (`Rules/Gen.lean`, `Rules/Model.lean`) and `rulelang/` (1,845 lines); the certified
  fraction; whether the probes' count moved on unmerged branches.

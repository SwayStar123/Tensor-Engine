# Derivation certificates

Python emits one certificate per final LP solve (`tensor_engine/certificate.py`); the verified core checks it
(`Core/Cert.lean`, `cert` request) and reports each solved exponent `certified <x*> fragment|syntactic <claims>
<premises>` or `uncertified: <first rejected row and reason>`, each pinned one uncertified, and each rejected row's
reason, and each uncertified one's blocker family (`Rejection.family`). Without the core every exponent is
`uncertified (core unavailable)`. `check(..., accept=families)` (`cert-whatif`) accepts those blocker families.
This is a what-if, not a verdict; its report names them (`Report.accepted`) and
`check` refuses a report of another mode. Report and coverage: `tools/derivation_certificate.py`; each coefficient's
blocker stack and the smallest family sets that certify given counts: `tools/cert_whatif.py`.

## Trusted boundary

Trusted: the bound lines, the generated rule sets (`Rules/Gen.lean`) and the claim → premise table
(`Generated/Rests.lean`, from every `Stated`). The bound lines: the graph IR (`op`/`var`: each op's inputs, their
declared encodings, output, stream, factor, own-change budget and fields, each variable's kind and owner), which
`frontend.trace` builds and checks equal to the module in Python (differential tests, not Lean), and the derivation's
axis (a ray's rates included), assumptions (enabled desiderata included), each parameter's transform descriptor (`xf`,
`Transform.descriptor`), lex order, pins, stated premises and decided list. Their SHA-256
(computed in Lean) is echoed; `check` refuses any other, a verdict set other than the solve's solved and pinned
exponents, and a certified value other than the engine's.

Checked: each row is rebuilt from the graph and a replay of the Lean rule model (`Rules/Model.lean`) or rejected; call
fields come from the graph's op; a call's parameter scales and input changes are fixed by its op, direction and channel,
and a rule or require call leaves out no input change its channel has; what the engine decides (an exact point, a copy
axis or deviations, an update the core does not show attained, `Linear.decided` reads) is rejected in the strict
check, naming the decider; facts the core decides itself are not: init coherence (`Core/Coherence.lean`), an attained
update (`Core/Gradient.lean`), a non-contraction's share (`Env.shareFree`), a lower-bound row's share (read at none),
lookup input from the bound graph (`Core/Lookup.lean`,
the op line's `selects` ignored), update structure and rank from the `xf` lines (`Core/Structure.lean`,
`Core/Rank.lean`, the engine's own source; `st` and `ur` ignored there, but an exact rank's value, which only `ur`
carries), a whole propagation gain's share at its bound 1 in an upper-bound position (below) and desideratum coverage
(below); pins are uncertified (no chained certificate); `x*` satisfies
every row; the steps follow the bound order.

Completeness: the core rebuilds the rows the recipe imposes from the bound graph (`required`): each capped variable's
bound; per owning op, the terms (own and emitted) and requires of its recipe calls in every channel the variable's rows
are built from; each mapped parameter's step bound. Every coefficient is uncertified on a missing recipe call, a
replay error, a missing divisor scale, a unit tensor, split forward reads, a variable kind
outside the recipe, and in the strict check a copy axis; and on `x*` violating a rebuilt row
(plants `missing`, `Dlocal[W_out]`). Trusted: the rebuild is the checker's own replay, not proved equal to the
engine's LP; the op lines' `reads` (operands past the inputs, `rules.operands`), `budget`, `unit`, `mapped`,
`split`, `zero` (exactly zero at init, `onset.zero_at_init`), `draw`, `psum`, `loss`, `sends`, `csum`, `osum` and
`live` are Python analyses.

Desideratum coverage (`Cert.uncovered`, `Desired`): an op is covered when outside a stream, with own change
terms, every recipe call replays and is attained (no claim it reads, logged as the engine logs them, is an unattained
reading: `Generated/Readings.lean`), and every update its own change reads is shown attained. Each
covered op's rows are imposed; on an uncovered op a row `x*` misses is a rejection, one it meets is imposed. Refused:
inherited-only and carried terms, so on the zoo the core covers a subset of the engine's (`covered`, tested). The
nondegenerate desideratum is refused at every logged call taking a `regime` branch or not replaying (its rows come only
from those reads). Trusted: the readings' `attained` bits (`positivity`), and own terms taken raw where the engine
lowers them (a weaker disjunction, met by `x*` or refused).

## Rows

**Replay** binds calls to ops and checks the unknown slots, channels, symbolic branches and decided reads. It
collects claims, including those read through gain helpers. Only comparisons of unknowns trigger the symbolic
branch refusal, not model errors while choosing a branch. For a saturation at the result, through `cat`, `let` bodies
and taken `ite` branches, `projectMin` runs both operands in model order. `pairedTerms` fuses the left and right
projections, preserving effects. Ordinary terms give equal operands. A norm thus contributes `min(g + dx - x, g)`
even in a lower replay.

**Justification** checks a listed rule or require against a recipe call and checks that its claims' premises are
stated, not engine-decided. Negative forward coefficients (except the variable bounded) read the cap 0: a forward
variable can exceed the exact scale. Only the relaxation of an operand below both at all capped points justifies a
row (`belowOther`). Rejections carry their family separately from the text; names cannot change what a what-if accepts.

**Feasibility** instead checks the smaller operand at `x*` after substituting exact divisors in both. `scales` takes
each output's greatest forward term, recursively reading inputs at their scales. Missing or over-stated readings and
unstated or decided claim premises fail where needed. Direct returns without a claim need an attained `passthrough`
row for the op, forward variant and role taken (`Core/Attained.lean`); a crop or unfold need not attain its input's
scale. An unrecognized claim-free term, a call not shown attained, an exactly zero output or a parameter without
a `sigma` variable needs `attained divisors at <output>`. Divisor premises, including the selected attainment
witnesses' premises, are reported for every certified coefficient in the solve.
For a non-lazy lower bound (`Core/Lazy.lean`) one own term must suffice: both
arms of its minimum must meet the bound and both rows enter the rebuild. Unresolved divisor inputs are refused.

| `why` | checked |
|---|---|
| `rule var calls` | a relaxed term in the owned variable's channels minus `var` |
| `rule A<c> calls` | as above, inputs at attained parts, share none, live update shown attained |
| `require calls` | a relaxed require at the call's own replay |
| `bound var` | `var`'s kind is one the recipe caps; the row is `var ≤ 0` |
| `desideratum non_lazy` | enabled and stated, a covered op's `f - budget - o ≤ 0` with a single own term |
| `none tag reason` | masked |

## Proved (`Proofs/Core`)

`Replay.lean`: `projectMin_eval` recovers the model's symbolic `Exp.le` choice. With comparison at a real point
instead, `pairedTerms_min` proves that both projections align and give the pointwise minimum. Substitution **after**
a symbolic comparison need not give that minimum: a negative unknown can reverse the order (`eval_min_iff`).

In the strict check, `certified_maximal` shows `x*` meets the recipe (`Holds`) at its own capped divisor scales
(`scales_capped`). Unavailable scales default to 0; `entry_scales` shows those read are available. No point
meeting it at **any** capped divisor scales improves the target while agreeing on earlier closure targets.
`justified_holds` shows why no additional listed rows are needed. Relative to replayed terms, `Divisor.lean` proves
the cap relaxation (`relax_implied`), recursive maximum (`scales_sound`) and minimum test (`entry_spec`).

`certified`: a coefficient the report certifies is `LexMax` over the listed rows plus the rows `required` rebuilds
(holding every `Imposed` row, `Rebuilt` holding) in its closure order without pins, and over its masked LP, every row
of which is `0 ≤ 0` or a listed row whose justification checked. `eval_subst`: replay commutes with substituting a point
of the LP's unknowns, on `Expr.substFrag`; the link from a checked replay to it is not proved, and the report says per
coefficient whether its rows' replays stay in the fragment.

Outside the substitution lemma: `maxOf`, `prune`, `effectiveCount`, `saturate`, `updateGains`, `sumGains`,
`propagationGain` and condition `le` (admitted by `Expr.linear` when untainted): `syntactic` in the report.
`Proofs/Core/Lookup.lean`:
every replayed call reads `selects` as `Lookup.selects` decides it (`fieldsOf_selects`), which holds exactly for a graph
input of a lookup encoding (`selects_iff`); the declared encoding is trusted. `Proofs/Core/Structure.lean`: the
structure decision is the table `Spec` (`decide_sound`, `Spec.deterministic`), three readings fact-premised, the other
flat and sign ones resting on stated premises; a replay reads it wherever an `xf` line is (`structureOf_withStructures`,
`fieldsOf_xf`); the descriptor is trusted. `Proofs/Core/Rank.lean`: the rank decision is the table `RankSpec`
(`rank_sound`, `RankSpec.deterministic`): none off a flat update, which the rule model's gain does not read
(`rank_unread`), the balanced rank-one step's one fact-premised, the other flat caps resting on stated rank premises; a
replay reads it on the axis line's ray wherever an `xf` rank is not exact (`rankOf_withRanks`, `fieldsOf_rank`).
`Proofs/Core/Share.lean`: a replay reads the stated shares and `prd` (`shareOf_replay`). The one share read not decided
is a whole gain's at share 1 where its terms reach the rule summed or unchanged (`decided_whole_share`): the gain
is at least at any share at most 1 or none (`propagationGain_le_whole`), so such a replay is marked bound
(`Expr.overstated`, `whole_share_bound`) and bounds no lower-bound row (`boundRead`): a `lower` replay drops an
over-stated `cat` part (`Expr.dropOver`, trusted to keep a sublist of terms); attainment reads every branch
of a covered read (`attainedRun`).
A floored divisor is at least √m and √eps, so each branch over-states its reading and the smaller is its limit
(trusted, `primitives.norm.through_floor`). A branch termwise below the other by a constant is that limit
(`floorExact_below`). Otherwise the read is covered in monotone positions and marked bound like a share
(`floor_read_decided`, `floor_read_overstated`), or allowed anywhere on its per-op premise
(`floored divisor <eps-free|floor-bound> branch at <op>`, `floorPremised_stated`). The premise text matching
the op's `floor_bound` is trusted. A gain with fan-in at most fan-out and share at most 1 is free: the CLT half
at any such share (`propagationGainPart_share_free`). Lower-bound rows replay at share none (`lower_share_le`),
read attained as `linear_init_forward` (trusted: the true gain reaches the CLT half at any share).
`Proofs/Core/Coherence.lean`: an op the core reads CLT sums only over parameter-paired coordinates
of a sign-symmetric draw no read tensor depends on (`decide_sound`); `draw` and `psum` are trusted.
`Proofs/Core/Gradient.lean`: a parameter shown attained has a use attaining it, reached from a loss input along edges
each attained (`updateAttained_sound`); an edge or use is attained where its backward or `param_activation` rule
replays at unit scales on attained readings (`Attained.gradNode`, every branch's claims where a decided fact picks the
branch); the readings, `sends`, `csum`, `osum`, `live` and `loss` are trusted. Other decided facts have no core
checker yet (a contraction's share in an upper-bound row, `measurable.independent_where_read`);
`parameterize` is not certified; credit does not follow certification yet.

Duals: each step's are re-solved over the rows the strict check accepts, with only earlier steps so certified fixed
(`certificate._accepted_duals`), where they attain its optimum; untrusted, checked like any.

Coverage: findings 2026-12-09 "Duals over the rows the strict check accepts check 18 LPs; the recipe gate keeps 0
of 355"; plan: todo R0.

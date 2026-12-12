# Derivation certificates

Python emits one certificate per final LP solve (`tensor_engine/certificate.py`); the verified core checks it
(`Core/Cert.lean`, `cert` request) and reports each solved exponent `certified <x*> fragment|syntactic <claims>
<premises>` or `uncertified: <first rejected row and reason>`, each pinned one uncertified, and each rejected row's
reason, and each uncertified one's blocker family (`familyOf`). Without the core every exponent is `uncertified (core
unavailable)`. `check(..., accept=families)` (`cert-whatif`) accepts those blocker families (`all`: every one but the
verdict families and unstated premises): a what-if, never a verdict; its report names them (`Report.accepted`) and
`check` refuses a report of another mode. Report and coverage: `tools/derivation_certificate.py`; each coefficient's
blocker stack and the smallest family sets that certify given counts: `tools/cert_whatif.py`.

## Trusted boundary

Trusted: the bound lines, the generated rule sets (`Rules/Gen.lean`) and the claim → premise table
(`Generated/Rests.lean`, from every `Stated`). The bound lines: the graph IR (`op`: inputs, encodings, output, stream,
factor, own-change budget and fields; `stream`: block start, output, local parameters and ops by output, from
`roles.blocks` and `provenance.local_sources`; `var`: kind and owner), which
`frontend.trace` builds and checks equal to the module in Python (differential tests, not Lean), and the derivation's
axis (a ray's rates included), assumptions (enabled desiderata included), each parameter's transform descriptor (`xf`,
`Transform.descriptor`), lex order, pins, stated premises and decided list. Their SHA-256
(computed in Lean) is echoed; `check` refuses any other, a verdict set other than the solve's solved and pinned
exponents, and a certified value other than the engine's.

Checked: each row is rebuilt from the graph and a replay of the Lean rule model (`Rules/Model.lean`) or rejected; call
fields come from the graph's op; a call's parameter scales and input changes are fixed by its op, direction and channel,
and a rule or require call leaves out no input change its channel has; what the engine decides (an exact point, a copy
axis or deviations, an update the core does not show attained, `Linear.decided` reads) is rejected in the strict
check, naming the decider; facts the core decides itself are not: init coherence and forward independence (below),
an attained update (`Core/Gradient.lean`), a non-contraction's share (`Env.shareFree`), a lower-bound row's share
(read at none), lookup input from the bound graph (`Core/Lookup.lean`,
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
`split`, `absorbed` (any absorption mark per input), `trainable` (a trainable parameter),
`zero` (exactly zero at init, `onset.zero_at_init`),
`draw`, `psum`, `loss`, `sends`, `csum`, `osum` and
`live` are Python analyses.

Desideratum coverage (`Cert.uncovered`, `Desired`): an op is covered when outside a stream, with own change
terms, every recipe call replays and is attained (no claim it reads, logged as the engine logs them, is an unattained
reading: `Generated/Readings.lean`), and its own change reads no update unless the attained update is accepted. Each
covered op's rows are imposed; on an uncovered op a row `x*` misses is a rejection, one it meets is imposed.
Without own terms, `changesAt` can witness the row with an inherited change. Positive changes use a recursively
attained lower bound (`changesAt_sound`), each forward read an unassisted scale. A stream needs `grown-map attainment`
and at most one update or moving start; a witness cannot read its own stream even transitively. A carried
change alone is not rebuilt. These checks do not justify listed rows or extend `covered`.

The nondegenerate check (`nondegenerate_met`) visits every regime read of each recipe forward call, saturating
or not. Other logged evaluations impose no new reads. The gain plus the operand's attained exponent must be
nonnegative: unit graph input, parameter sigma, or a recursively computed scale without `attained divisors`.
Alternatively an attained update or non-absorbed own change may meet the threshold. A change witness
(`Core/Change.lean`) takes the minimum of a lower replay's pair, checking delta roles in the readings table,
using only attained updates and unassisted scales. It needs `attained change not cancelled` unless the only
term across all channels. Witnesses need their claims' premises; solve-wide premises (a superset, including
eligible readings outside the dual) are reported with every certified step.
Trusted: the readings' `attained` bits (`positivity`), and own terms taken raw where the engine
lowers them (a weaker disjunction, met by `x*` or refused).

## Rows

A replayed term is a minimum of two affine forms, equal for an ordinary term (`Core/Divisor.lean`). At the result,
through `cat` and `let` bodies, replay projects `saturate` each way and pairs the terms. Thus a norm can contribute
`min(g + dx - x, g)` even in a lower replay. A non-lazy row never takes one arm as a lower bound: it drops the whole
minimum from the own change and refuses coverage. Its other negative forward reads remain refused.

For a listed rule or require, only a recipe call counts. `relax` reads negative forward coefficients (except the
variable bounded) at the cap 0: a forward variable can exceed the exact scale. Only the relaxation of an operand
below both at all capped points justifies a row (`belowOther`). At `x*` the recipe instead substitutes exact divisors
in both and checks the smaller. `scales` takes each output's greatest forward term, recursively reading inputs at
their scales; missing or over-stated readings fail where needed. A call not shown attained, an exactly zero output
or a parameter without a `sigma` variable needs `attained divisors`, reported for every coefficient when stated.

| `why` | checked |
|---|---|
| `rule var calls` | a relaxed term in the owned variable's channels minus `var` |
| `rule A<c> calls` | as above, inputs at attained parts, share none, live update shown attained |
| `require calls` | a relaxed recipe require, not one rerun at substituted input scales |
| `bound var` | `var`'s kind is one the recipe caps; the row is `var ≤ 0` |
| `desideratum non_lazy` | enabled and stated, a covered op's `f - budget - o ≤ 0` with a single own term |
| `none reason` | masked |

A replay rejects: a call key the op fixes, `$` outside unknown slots, unknowns not of the op's own tensors, noise
channels, a read the engine decided, an `orElse` whose first operand compares an unknown, and any claim (untaken `ite`
conditions and an empty `orElse` first operand included) whose premise is unstated or decided.

## Proved (`Proofs/Core`)

`certified_maximal`: `x*` meets the recipe (`Holds`) at its own capped divisor scales (`scales_capped`). No point
meeting it at **any** capped divisor scales improves the target while agreeing on earlier closure targets.
`justified_holds` shows why no additional listed rows are needed. Relative to replayed terms, `Divisor.lean` proves
the cap relaxation (`relax_implied`), recursive maximum (`scales_sound`) and minimum test (`entry_spec`).

`certified`: a coefficient the report certifies is `LexMax` over the listed rows plus the rows `required` rebuilds
(holding every `Imposed` row, `Rebuilt` holding) in its closure order without pins, and over its masked LP, every row
of which is `0 ≤ 0` or a listed row whose justification checked. `eval_subst`: replay commutes with substituting a point
of the LP's unknowns, on `Expr.substFrag`; the link from a checked replay to it is not proved, and the report says per
coefficient whether its rows' replays stay in the fragment.

Pruning (`Proofs/Core/Prune.lean`): `prune_exact` proves equal maxima at every point if each dropped term
is below a kept one by constants. In result, sum, union, sequence and let-body positions, a symbolic `maxOf`
is read as the list's maximum, not a componentwise maximum of coefficients. Inexact pruning there is removed
before analysis and execution. `unpruned_max`: all retained terms are present with unchanged effects and the
same maximum wherever the local pruning orders hold. Elsewhere inexact symbolic pruning is refused.

Unproved: full substitution through `maxOf`, `prune`, `effectiveCount`, `saturate`, `updateGains`, `sumGains`,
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
is a whole gain's at share 1 where its terms reach the rule's summed or unchanged (`decided_whole_share`): the gain there
is at least at any share at most 1 or none (`propagationGain_le_whole`), so such a replay is marked bound
(`Expr.overstated`, `whole_share_bound`) and bounds no lower-bound row (`boundRead`): a `lower` replay drops an over-stated `cat` part
(`Expr.dropOver`, trusted to keep a sublist of terms); attainment reads every branch of a covered read (`attainedRun`).
A floored divisor's branch (`Core/Linear.lean`, `floorExact`; `Proofs/Core/Floor.lean`): the divisor is at least √m and √eps, so each branch over-states the divisor's reading and the smaller is its limit (trusted, `primitives.norm.through_floor`). A branch termwise below the other by a constant is that limit, not read (`floorExact_below`); another is covered in a monotone position and marked bound like the share (`floor_read_decided`, `floor_read_overstated`), and is read anywhere on its stated per-op premise (`floored divisor <eps-free|floor-bound> branch at <op>`, keyed by the reading `floor_bound=<0|1>` in `Generated.readingsAt`; `floorPremised_stated`); the premise text matching the op line's `floor_bound` is trusted. A gain whose fan-in is at most its fan-out with share at most 1 is free (`propagationGainPart_share_free`: its value is
the CLT half, whatever the share). A lower-bound row replays at share none, a lower bound on the gain at any share
(`lower_share_le`), read attained as `linear_init_forward` (trusted: the true gain reaches the CLT half at any share).

Forward independence (`Proofs/Core/Dependence.lean`): varying a shared draw leaves the inputs unchanged over any
trace (`independent_shared`); varying a block-local copy does so before its layer's carry (`independent_own`).
Independence and init coherence both check block ownership and follow feedback except across a change of copy.
An op read CLT sums only over parameter-paired coordinates of a fresh draw (`Proofs/Core/Coherence.lean`,
`decide_sound`). `Report.indep` lists uses with a fresh draw where every use of the weight has `draw`, none is
zero and no zero reaches the inputs, even through carries (`independent_draw`). These calls discharge only
`random forward independence` and `vanishing Z-dot`. A zero is an exactly zero output (`zero`, `onset.zero_at_init`)
or a parameter without a sigma variable. Trusted: the lines, including `draw`, `psum` and `zero`, and independence
of distinct copies, noise and data.

`Proofs/Core/Gradient.lean`: a parameter shown attained has a use attaining it, reached from a loss input along edges
each attained (`updateAttained_sound`); an edge or use is attained where its backward or `param_activation` rule
replays at unit scales on attained readings (`Attained.gradNode`, every branch's claims where a decided fact picks the
branch); the readings, `sends`, `csum`, `osum`, `live` and `loss` are trusted. Other decided facts have no core
checker yet (a contraction's share in an upper-bound row);
`parameterize` is not certified; credit does not follow certification yet.

Duals: each step's are re-solved over the rows the strict check accepts, with only earlier steps so certified fixed
(`certificate._accepted_duals`), where they attain its optimum; untrusted, checked like any.

Coverage: findings 2026-12-09 "Duals over the rows the strict check accepts check 18 LPs; the recipe gate keeps 0
of 355"; plan: todo R0.

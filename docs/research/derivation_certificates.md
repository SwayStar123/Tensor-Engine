# Derivation certificates

Python emits one chain per derivation (`tensor_engine/certificate.py`): one `cert` request, solves and reports
separated by `solve` lines (`Core/Chain.lean`). The core reports each step `certified <x*> fragment|syntactic <claims>
<premises> <pins>` or `uncertified: <first rejection>`, each pin certified (`given` or `product`) or uncertified, each
row rejection and each blocker family (`Rejection.family`). Free text is percent-encoded,
decoded only after splitting the reply into records.
Without the core every exponent is `uncertified (core unavailable)`. `check(..., accept=families)` (`cert-whatif`)
accepts those blocker families: a what-if, never a verdict. Its report names them (`Report.accepted`) and
`check` refuses a report of another mode. Report and coverage: `tools/derivation_certificate.py`; each coefficient's
blocker stack and the smallest family sets that certify given counts: `tools/cert_whatif.py` (`--strict`: only the
strict count and first blockers; inputs counted separately as `given`).

## Trusted boundary

Trusted: each request holds solves of one derivation (each digest binds only its own solve), the generated rule sets
(`Rules/Gen.lean`) and the claim → premise table (`Generated/Rests.lean`, from every `Stated`). What the checker reads
from Python is one table, `Core/Trust.lean`: each `op` and `assume` key and line kind with its source (decided or checked
by the core, traced graph data, a user declaration, a fact a witness check binds, or a Python analysis). A key not
listed is refused. The strict check reads each analysis at its safe value (the one under which the checker asserts
less), and a coefficient certified only with the sent value is uncertified `trusted <key>`; an analysis without a safe
value, sent off its absent spelling, leaves every coefficient of its solve uncertified; each declared value is a stated
premise `declared <key>=<value> [at <op>]`. Witness checks bind `vt`/`prog` to each op's executed kernel (`wit`, the
first solve's: `Core/TermBind.lean`) and `xf`/`sx` to the executed `EngineOptimizer` (`xw`: `Core/OptimBind.lean`). The bound lines' SHA-256 (computed in Lean) is echoed; `check` refuses any other and a verdict set other than the solve's solved and pinned
exponents. The lex order is the core's (`Cert.objective`: op rank, each parameter's init then update scale at first
use, then a free multiplier; unjustified pins stay objectives), and a `var` line naming no exponent of the graph is
refused (`Cert.varFault`), as is a graph exponent with no `var` line (`Cert.unnumbered`, `Divisor.absent`: an absent
variable is never read as "no term"). `point` is bound too, and `check` refuses a certified or given value
(`Report.values`) other than the engine's; a given exponent reads `given`, echoed with its value by each step holding
it. Whether an op's terms may cancel is the core's reading of its program (`Core/Sums.lean`).

Checked: each row is rebuilt from the graph and a replay of the Lean rule model (`Rules/Model.lean`) or rejected; call
fields come from the graph's op; a call's parameter scales and input changes are fixed by its op, direction and channel,
and a rule or require call leaves out no input change its channel has; what the engine decides (an exact point, a copy
axis or deviations, an update the core does not show attained, `Linear.decided` reads) is rejected in the strict
check, naming the decider; facts the core decides itself are not: init coherence and forward independence (below),
an attained update (`Core/Gradient.lean`), a non-contraction's share (`Env.shareFree`), a lower-bound row's share
(read at none), lookup input from the bound graph (`Core/Lookup.lean`), update structure and rank from the `xf` lines (`Core/Structure.lean`,
`Core/Rank.lean`, the engine's own source; `st` and `ur` ignored there, but an exact rank's value, which only `ur`
carries), a whole propagation gain's share at its bound 1 in an upper-bound position (below) and desideratum coverage
(below); `x*` satisfies every row; the steps up to a certified one are the start of the core's lex order and each certifies (`verdict_prefix`), so its value is the only lex maximum (`certified_unique`).

Completeness: the core rebuilds the rows the recipe imposes from the bound graph (`required`): each capped variable's
bound; per owning op, the terms (own and emitted) and requires of its recipe calls in every channel the variable's rows
are built from; each mapped parameter's step bound. Every coefficient is uncertified on a missing recipe call, a
replay error, a missing divisor scale, a unit tensor, split forward reads, a variable kind
outside the recipe, and in the strict check a copy axis; and on `x*` violating a rebuilt row
(plants `missing`, `Dlocal[W_out]`). Trusted: the rebuild is the checker's own replay, not proved equal to the
engine's LP.

## Attainment's gradient

An attained update reads its gradient at its derived scale: the backward and `param_activation` rules' attained lower
bounds, chained from the loss seed (`unit loss gradient per entry`) along edges that are themselves attained. What
those rules do not exclude is a gradient identically zero by structure they do not see (the loss invariant to a tensor,
paths that cancel, a flat slot). The core reads an edge or use as carrying a gradient (`attSends`, `attLive`: read by
`Attained.gradNode` and `Witness.live`; AdamCompile has its own participation check) only where `decideAttained` shows
it nonzero on the stated premise: a trained parameter's `dense gradient support` and its remainder beyond the sample,
stated for each of its live uses (a whole-derivation statement names no parameter). Proved (`decideAttained_sends`,
`decideAttained_live`, `livePath_reaches`): no may-live path from those uses reaches a loss input around such an edge,
and no other live use of such a use's parameter reaches one. Argued, not formalised: the chain-rule step from there to
the edge's or use's gradient being nonzero, and that an attained edge is its tensor's only may-live reader, so no sum
along an attained chain cancels and the rules' lower bounds are the whole gradient's (Θ). Assumed: the ops' inputs and
`sends` carry every gradient route (reads carry none) and output names are unique (a second op of one output is
refused). A tied parameter with two reaching uses attains neither. Python states the premise for trained parameters
only (a gradient-free one is frozen, `unstepped_graph`); for one whose gradient the graph zeroes at init (behind a
zero-init read) the seed check leaves it unmeasured, and it is read at the grown build, as the batch law and range rows
read it. Not decided: an edge every covered parameter can bypass (a residual skip). A premise-free route evaluates the
bound terms' network gradient at a point.

## Credit

A justified row counts only if every claim it reads is Lean-credited for it (`Core/Credit.lean`; `masked_credited`).
The credit table (`Generated/Credit.lean`, from `claims/lean_credit.py`) lists each claim whose conclusion has a side,
the conditions it carries itself (`conditional_on`, a degenerate witness history, `regime`, and `identity_under` for an
exact claim: a one-sided claim's Lean statement proves its side without it) and its `_holds` theorems. The package
root's build (`#check_credits`) fails unless each theorem exists, states exactly its generated statement and uses only
the standard axioms. A claim the table lacks is undeclared. A one-sided claim backs rows of its side only (`rowSide`:
an attained change's and a desideratum's rows bound below, the rest above). Each own condition must be, by its exact
name, a premise of the row, stated and undecided; a per-op condition (`<c> at <op>`) is not matched, since a row's
premises span ops. A rule reading no claim carries rests on its stated premise (`restsOn`, `floorPremised`). The
family is `credit <claim>`: `cert-whatif` accepts it per claim, and `tools/cert_whatif.py` ranks the claims by the
coefficients their credit unblocks.

Trusted, not checked by Lean: each claim's side (`Claim.bounds`, or the totality verdicts `credit.TOTAL`) and own
conditions, `rowSide`, and that a row's claims list holds every claim its check relies on. Claims read outside the
LP's rows (divisor scales, attainment witnesses, regime reads) are not gated.

## Desiderata

The engine states each open member separately. A failure is a `FAILED` decision, not a premise.
For non-laziness, unqualified `failed` means structural failure (an absorbed change) on every solve.
Otherwise the same `decided` line in every solve binds `failed:` followed by the failing projections'
individually percent-encoded rate vectors separated by `|` (`lazy_along`; `-` for no failing projection in the chain).
A matching vector or malformed scope is refused. These lines are trusted. The checker
reports the member premises a solve uses with every certified step (`named_reported`), not all those stated.

* Non-lazy (`Desired`): each op outside a stream needs a complete change alternative for each forward term.
  A covered op's rows are imposed, even when missed. Coverage requires own change and attained calls and
  updates (`uncovered`, `Generated/Readings.lean`). At other ops, met rows are imposed; a miss or a row not
  rebuilt (including inherited-only and carried changes) needs `non-lazy tensor at <output>`. Listed LP rows
  need coverage and a single alternative, no member premise (a covered op's rows are imposed without one), and are credited
  against the claims their replays read (`Replayed.used`, `usedExpr`), not the call's whole rule body; that this list
  holds every claim a row rests on is stated, not mechanised. An empty set of alternatives
  is allowed only with no change terms and no failure on this solve (`LazyMember`).
* Nondegenerate (`nondegenerate_met`): every op has a recipe forward call. `regimeReads` takes the saturating
  reads and `Generated.desideratumReads` from the specialized rules, resolving named slots before substitution.
  For a forward read with an exact attained operand, impose `operand + gain ≥ 0` even when missed. Otherwise
  (including delta reads), the attained scale at `x*` must meet that threshold or the read must have its own
  premise, `nondegenerate read at <operand> (<slot>, <role>) at <output>`. The operand and role are escaped;
  the slot is `input i` or `parameter`. No assumed change counts as a forward witness.

Both desiderata substitute an exact scale only for a single forward term at exact inputs. The rerun must be
attained, including its direct routes, with every claim and witness premise checked and reported transitively.
The point check uses `scales` on attained calls only. Neither route may rely on a divisor attainment premise.
Trusted: the rule's regime reads are alike on reruns, the readings' attainment bits, and the engine's lowering
of own terms (raw terms give a weaker disjunction).

## Pins

Emission keeps the last solve per axis and ray matching the returned init, step and multiplier rules there. A missing
match on an axis is an error; a ray without one is omitted. A certificate covers **that ray**, not an envelope over the
cone. Coupled rules are not per-axis products.

`chain_sound` (`Proofs/Core/Chain.lean`): each settled exponent is given, a product or a certified step. A `given i q`
line binds an input init or multiplier, including fixed inits, init independence and off-axis zeros, never a value
inferred from a solve's pins. Pretraining and lowered stream changes are not inputs. A product on a ray requires
exactly one earlier solve per axis, identical stream lines, the same ops and assumptions apart from projected
exponents, and the same variable settled in each.
Its value must be their weighted sum; a refusal carries the upstream blocker.
A step is maximal with just the pins its closure reads held fixed (`Report.pins`), not jointly with them. Each must be
given or a product (`Report.justified`).

An `ub <form> <proof>` line states a linear form of the variables is at most its value at x* over the whole feasible set
(the rows and the desiderata's alternatives, no earlier target fixed), with the pins its proof reads held fixed. The core
reports `ub <j> certified <value> <fragment> <claims> <premises> <pins>` or `uncertified: <first rejection>` per line
(`ubVerdict`, `certified_ub`; `Report.bounds`), as a step does: its claims and premises are those of the rows its
multipliers weigh. `_upper_bounds` emits one for each tensor the loss reads whose init forward scale is one linear form
(`_init_scale`: its one term row, through the ops that pass their input at init, exact at x*): the sum of the draws'
exponents along its chain.

The backward master-theorem route is decided after the solve (`Netsor.bwdLift`, `Solved.lift`), so it never changes
which rows hold: the `ub` line on the logits' gain form (`bwdRoute`) and the ops it marks (none, `bwdRefusal`). A
premise carries the update-path edge and claim that read it (`Source`). In the strict check, where the bound is
certified with its pins among a read's and every source of `random backward independence` is at a marked edge, the
report replaces it by `Gaussian init draws` and the bound's claims and premises (`Solved.relabelled`). Unproved until the
point-to-network and row ties land (`docs/todo.md`, O34).

## Rows

**Replay** binds calls to ops and checks the unknown slots, channels, symbolic branches and decided reads. It
collects claims, including those read through gain helpers. Explicit comparison and prune guards trigger the
symbolic-branch refusal, not model errors during specialization. For a saturation at the result,
through `cat`, `let` bodies
and taken `ite` branches, `projectMin` runs both operands in model order. `pairedTerms` fuses the left and right
projections, preserving effects. Ordinary terms give equal operands. A norm thus contributes `min(g + dx - x, g)`
even in a lower replay.

**Justification** checks a listed rule or require against a recipe call and checks that its claims' premises are
stated, not engine-decided. Negative forward coefficients (except the variable bounded) read the cap 0: a forward
variable can exceed the exact scale. Only the relaxation of an operand below both at all capped points justifies a
row (`belowOther`). Rejections carry their family separately from the text; names cannot change what a what-if accepts.

**Feasibility** instead checks the smaller operand at `x*` after substituting exact divisors in both. `scales` takes
each output's greatest forward term, recursively reading inputs at their scales. Missing or over-stated readings and
unstated or decided claim premises fail where needed. Even an exact claim needs a witness for every applicable
role in `Generated.readings`; an unchecked structural condition cannot witness a role. Direct returns need an attained
`passthrough` row for the op, forward variant and role taken (`Core/Attained.lean`); a crop or unfold need not attain
its input's scale. An unrecognized claim-free term, a call not shown attained, an exactly zero output or
a parameter without a `sigma` variable (unless it is added at zero init: `GOp.passes`) needs `attained divisors at <output>`. Divisor premises, including the selected
attainment witnesses' premises, are reported for every certified coefficient in the solve.
For a non-lazy lower bound (`Core/Lazy.lean`) one own term must suffice: both
arms of its minimum must meet the bound and both rows enter the rebuild. Unresolved divisor inputs are refused.

| `why` | checked |
|---|---|
| `rule var calls` | a relaxed term in the owned variable's channels minus `var` |
| `rule A<c> calls` | as above, inputs at attained parts, share none, live update shown attained; a call with no term in `c` (own or emitted) bounds nothing |
| `require calls` | a relaxed require at the call's own replay |
| `bound var` | `var`'s kind is one the recipe caps; the row is `var ≤ 0` |
| `desideratum non_lazy` | enabled and stated, a covered op's `f - budget - o ≤ 0` with a single own term |
| `none tag reason` | masked |

The rule model's `prune` compares as `rules._prune` does (`pruneBelow`: below on every axis by a difference reading no
unknown), and a `prune` over unknowns replays as the terms it keeps (`pruneKept_terms`); that `pruneBelow` is
`rules._prune`'s comparison is trusted (the rule differential tests).

## Step coefficients

`certificate.emit(run, optimizer)` also states, per parameter, its gradient, lr, eps and weight-decay exponents along
the solve's axis (`coef <kind> <param> <q>`, the rendered rules' in the multiplier-free gauge, `-` where the engine
states no one scale; unbound), and binds its step reading (`sx`: entry claim, damped claim and power,
weight-relative, sized at the peak gradient, eps sized at another gradient; `Transform.step_reading`) and its rendered
rule's premises (`sstated`, read by its step coefficients only: the exponents' verdicts do not depend on the
optimizer passed). `Core/StepCoef.lean` re-derives each and reports `coef ... certified <value> <claims> <premises>
<vars>` or `coef ... uncertified: <first rejection>` with its `cblocker` family:

- **grad**: every op's generated backward rule replayed at the forward scales and `x*`, its output gradient a stand-in
  axis, gives max-plus rows; the tensors' gradients are their least solution from the loss seeds (`MaxPlus.solve`), a
  stream's ops sharing one; the parameter's is its uses' `param_activation` rows' largest. Each row needs its premises
  stated, its readings attained (`witnesses`) and, in the strict check, no engine-decided read.
- **lr**: the stored update less the entry claim at the gradient (`Rules/Step.lean`); a scale-invariant entry reads no
  backward row.
- **eps**: the damped claim at the gradient, to the reading's power. No eps row sits in the LP: it is sized at its
  division from the certified gradient. One the engine sizes at its run's smallest reading (`size_eps`) is read at
  the smaller of its gradients at both gradient scales, the other replayed with `gs` flipped (the other lines, the
  trained evaluation's, trusted there; at init every loss law proved to keep its seed). A size below that minimum
  reads a reading not rebuilt (open), one above it is a `step value` refusal; a certified one trusts the engine that
  no onset-step, layer or slice reading lies lower.
- **wd**: `weight_decay_equilibrium` at ratio 1 and the lr.

With a trainer, each digest-bound parameter op also records the rendered `adPowers=lr:eps:wd` for
this solve. Adam compilation requires all three powers, matching both the gauge and the proposed
`coef` lines, irrespective of individual verdicts. A linked scalar factor of zero may close as a
real-valued program, but the trained product order exception then supplies no row credit.

Certified: the re-derived value is the stated one, every listed LP variable is settled by a prefix-closed step
verdict or justified pin, and step claims are credited exact and backward-row claims from above (their lower side is the attained
readings'; a reading-carried or what-if-accepted claim is exempt, as for rows). Families: `step value`
(another value than stated) and `step reading` (an `sx` entry claim reading the gradient at another power than the
`xf` descriptor's) are refusals; `optimizer witness` (descriptor or step reading not bound to the executed optimizer)
and `not implemented` (a refinement the rows do not rebuild: a repeated read's depth sum,
a bounded copy sum, a manifold, count-reading, weight-relative or non-entrywise step, a step sized at the peak
gradient, an eps sized at an onset step's reading) and `unstated coefficient` are open: a limitation, never a refutation or a
value. Trusted beside the boundary above: the `sx` line's damped claim and flags (its entry claim is checked against
`xf`, its damping bound by the witness), the op lines' `seed` (the objective's), and that the generated rules are the engine's rows. Debt:
`Rules/Step.lean` is hand-written over the generated claims, a second source of `calculus.Optimizer`'s lr, eps and
weight decay; it omits `step_gradient`'s peak and `eps_gradient` (hence the two flags; the core rebuilds the latter's two
gradient scales, not its onset steps).

The variable list (`Derived.vars`) is conservative support, not an exact read trace. Shared lead roots can add an
ancestor's update variable even if its forward forms do not use it. `readVars` excludes exact minima; the checker
clears them from `x*` before re-deriving the lines (`stepLines_minima`). The report includes shared solve premises
and the coefficient's own stated claim rests (`Generated/Rests.lean`), plus the scale premises of active
leads for a rebuilt gradient at either scale. Not certified: the 1 - beta clocks (the SDE schedules are
outside the solves' LPs).

At backward edges, `Spectral.checkedReading` checks the individual matrix extents before combining them:
a shrinking factor can clamp to one even when the product's nominal power grows. Trusted graph data:
the stored sides' dimensions (base sizes and full powers), orientation, group count (`groups`), norm ball
(`ball`) and parameter view (`pview`). The core decides the optimizer weight read (`Optim.readsWeight`: a frozen
parameter, or a bound descriptor without decay added to the gradient), orients the sides and matches their projected
powers to the rule's fans. The budget's `spectral` query uses
the same family check on stacked sides. A global budget must also grow fan-in on **every** graph and LP
axis; this covers their nonzero nonnegative combinations (`Spectral.Family.covers_sound`). Otherwise a
partial band keeps independence stated for the whole use, including on the rendered rule. Substituting
`tall_backward_scale` in the checker still requires a growing fan-in on this ray and a strict limiting aspect
gap on every growing fan-in ray. The base can be square or wide if the ratio
vanishes. Only unmapped, ungrouped Gaussian draws without patch scatter, ball or extra weight read qualify.

`Spectral.reading_sound` uses `matrix fan leading sizes`: each actual extent divided by its declared ray
monomial tends to its base size. Bounded rounding of growing extents is fine, but a rounded reference alone
does not ensure this law. The reading also reports `Gaussian init draws` and `product scale coefficient`;
the band is exponent-exact, not a coefficient or delocalisation result. Original role and term-moment checks
stay. Without substitution, training requires `trained random backward independence` **in addition** to the
init premise needed for credit (`Spectral.training_guard`), in both update attainment and step replay.
Backward claims check credit at their reading op, not every op in the sweep.

For the step-zero alternative, the estimate applies to a whole Gaussian map used once. Check that the
input is independent of its draw, all loss laws are per-entry, and the explicit suffix preserves batch and
position and has no other non-feature labels. This sufficient condition can refuse unrelated interleaved
operations. `Token.signal_local`
proves the derivative at a token depends on the draw only through that product row, given the other
data. `Spectral.tokenReading` swaps only the initial random-product reading. Training still needs its
own stated, undecided law. Only the solve's `assume` may set `gs`; the parser rejects it on an op,
and the training guard reads the solve scale directly. An init-only certificate is not a training
decision. The scope includes graph and solve axes. Both fans must grow on each, and their ratio cannot
grow. A missing size or token count cannot certify a band.

`Spectral.Site.band` charges a fixed base batch and bounds the three deviations at all builds whose
actual counts do not exceed the declared token monomial and whose fans are no smaller than their
monomials. A rounded build need not satisfy those inequalities. Even within this envelope the finite
upper factor uses the actual build's fan ratio, not the reference ratio. Separately, `Site.limit` uses only the
leading fan sizes and polynomial token count on a covered ray. Trusted as graph data: execution order,
terms, roles, loss declarations, base step uses and powers. Correspondence with the real term evaluator,
the measurable loss pullback and independence from all exogenous data (targets included) are charged as
`step-zero token pullback` where a backward read consumes the band. The vector band proves neither
coordinate delocalisation nor the displayed floating-point constants.

The public budget tests the quantitative family before asking about downstream locality. A single
`separable.all` request per budget propagates mixing reads back to their sources, including across
stream feedback. `Separable.batch_agrees` proves that every granted start is token-local under the
declared index maps. Strict replay still checks its own valued-term condition.

A broadcast sum's mean is no decided read where both unshifted operands are pure substitution-fragment expressions
with no mean read or let reference, giving the same canonical singleton, and the mean is absent or at most 1
(`meanFree`). A reference can hide a binding's claims. An empty prune that would discard a body with references
is refused for the same reason.

## Proved (`Proofs/Core`)

`Replay.lean`: `projectMin_eval` recovers the model's symbolic `Exp.le` choice. With comparison at a real point
instead, `pairedTerms_min` proves that both projections align and give the pointwise minimum. Substitution **after**
a symbolic comparison need not give that minimum: a negative unknown can reverse the order (`eval_min_iff`).

In the strict check, `certified_maximal` shows `x*` meets the recipe (`Holds`) at its own capped divisor scales
(`scales_capped`). Unavailable scales default to 0; `entry_scales` shows those read are available. No point
meeting it at **any** capped divisor scales improves the target while agreeing on earlier targets and pins read.
`justified_holds` shows why no additional listed rows are needed. Relative to replayed terms, `Divisor.lean` proves
the cap relaxation (`relax_implied`), recursive maximum (`scales_sound`) and minimum test (`entry_spec`).

`certified`: a certified step is `LexMax` in closure order with those pins fixed, over the listed rows plus the rows
`required` rebuilds (holding every `Imposed` row, `Rebuilt` holding), and over its masked LP, every row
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
Forward independence (`Proofs/Core/Dependence.lean`): varying a shared draw leaves the inputs unchanged over any
trace (`independent_shared`); varying a block-local copy does so before its layer's carry (`independent_own`).
Independence and init coherence follow feedback except across a change of copy. Ill-formed streams (including
overlapping blocks) disable both decisions for the entire graph.
An op read CLT sums only over parameter-paired coordinates of a fresh draw, or over coordinates an input is sliced
along by a draw its other inputs do not read (`Proofs/Core/Coherence.lean`, `decide_sound`; `Proofs/Core/Slices.lean`:
a slice fact is a parameter use's own axis or an odd input slot's carried one, `facts_sound`, `slicedSum_sound`; the second-moment step is `Proofs/Core/Orthogonal.lean`; the odd
slots, carries and summed coordinates are trusted). A fact flips a class of coordinates of fixed size: rope's pairs
(2) flip together, so the scores are a sum of orthogonal pairs, each at most twice its terms' second moments; such a
sum is read CLT from above only (`slicedSum true` reads both sides: a pair may cancel inside, so no lower witness rests on it,
`Cert.coreUpperOnly`). Independently, the **forward** dot product has both sides where the core decides
the product law and the reading keeps `contraction forward moments` for the transformed rows. Given the
common input, the first second-moment matrix is a scalar times the identity; its trace pairing with the
second gives the product of the two squared row scales times the joined volume. `blocksWitness_sound`
checks that very exponent, not a change term. `pair_rms` uses the uniform bounds in the stated premise,
not inferred from class flips or marginal scales. A head split (a regroup: a row-major split of one axis) carries one-coordinate slices only,
and two nontrivial class partitions never compose, so a class never outgrows the largest op's. A sum of pairwise uncorrelated addends (all
but one flip alone: `Slices.uncorrelated`; `Primitive.sums_operands` or `adds_param` declare it) has exact scale its
largest term (`Cert.exactOf`; an added zero-init parameter, decided by `GOp.passes` from its kind's forward rule and `law=zero`, leaves its input's; an average decided from both sides, its values' operand's): a nondegenerate read takes the form largest at x*, a non-lazy row is imposed at every
choice of the inputs' forms (`choices`). A sum whose addends may cancel (x - x) has none. A decided choice between branches that evaluate to the same terms, with no
effects, is no read; the untaken branch's claims and reads other than mean-free shifts stay
(`branchesAgree_eval`: transformer's attend, a count the axis does not grow). An averaged count the engine reads coherent rests on `coherent averages` stated
(`Cert.averagePremised`, `averagePremised_stated`). `Report.indep` lists uses with a fresh draw where every use of the weight is a draw (its stored law, `store`), none is
zero and no zero reaches the inputs, even through carries (`independent_draw`). These calls discharge only
`random forward independence` and `vanishing Z-dot` (`restsOn_iff`), and `contraction forward product law` at a
contraction the core decides (`Product.decide_sound`: no grown operand, each side's own draws fresh and apart from
the other operand), and `position-reduction initialization independence...` at an average the core decides whose
three counts (keys per query, queries per key, value coordinates) are all width-free.

A softmax row over m = Θ(1) keys per query (count exponent zero, `Overlap.averages_sound`) gives the upper bound
by convexity. `bothSides` checks the **shape** for a lower read: a value map with a fresh draw that neither the
weights nor the map input read. The input must not cancel (`Overlap.bothSides_sound` checks structure only).
For pure lookups the normalized leading Gram is a convex combination of id-equality
indicators. Its quadratic form is ≥ 1/m (`convex_gram_lower`); an entrywise error ε costs up to ε. For an
unnormalized lookup input absorb its RMS into the value scale.

For a normed sum with fresh maps, `ledTied` compares a lookup power with the LP coordinate `F` at `x*` only to
select a candidate. `unmet` and the gradient sweep require a lookup reaching the replayed scale of every
active lead, even outside the retained gradient edges (`ledFault`, `coreAverage_closed`, `stepLines_grad`).
Under the local forward `RowLaws`, including that the value input's exponent is at most that of the
non-split, nonzero average when `divisorAverage` gives a lower candidate,
replay gives the sum's row exponent T, even through negative reads of known divisors (`ScaleAt.realizes`,
`led_scale`; `rowLaws_witness` exhibits a scale strictly below its LP coordinate).

At width n ≥ 1 assume the table and multiplier realize their separate powers with positive lower constants a and f,
and each leading RMS denominator is at most b n^T with b > 0. For a passing active lead the lookup variance share is
in [s, 1], s = (af/b)² (`led_gram_scale`), hence Θ(1) for width-independent constants. Given entrywise error ε
in the normalized lookup-plus-residual Gram model, `led_gaussian_lower` proves
E|out|² ≥ σ²(s/m − ε) for `Ops.attend` with a fresh `Ops.linear` row scaled by σ/√n and fixed inputs and weights.
This finite bound is positive only if σ ≠ 0 and ε < s/m. Trusted: the declared roles and axes, zero-mean maps,
distinct draw independence, the row and power laws, and the empirical Gram approximation after normalization
(including the O(n⁻¹ᐟ²) error).

For an additive carry the forward term returns only the previous state. Even a
fully pinned gradient must therefore also pass an independent upper sweep (`depthBounds`): no lower-side
substitutions, every used forward requirement rechecked, and each write's upper exponent plus its multiplier
and half the declared depth within the incoming bound (`gradOf_stream_bound`, relative to local upper laws).
A branch may read the table **as input** to a different fresh local map: flipping that map's draw fixes both
the input and the table. Writing the table itself or reusing an earlier write draw does not qualify.

For fixed counts, `Cert.divisorAverage` can additionally use a lookup-led sum followed by a matching
norm, a fully fresh projection and feature-only views. The lead must still pass `ledFault`; the peak
must equal the projected values' replayed scale. `ValueRows.view_sound` checks a single source feature
for every key, not independence of replicated features. `column_sound` proves one-hot selection in storage
order. A pure axis permutation of storage (`StorageOrder`, not a callable's nominal axis lineage)
preserves distinct table cells (`viewed_order`, `order_injective`). Trusted: executed term, concrete
reshape volumes, encoding, draw and storage metadata (no ball, grouping, other map, reuse or
execution transpose), as well as the declared sum, norm and map carries.
`value_lower` gives a finite lower bound conditional on the projected row moments, lookup Gram and
mixed-entry estimates. This route supplies neither a change witness nor a score-value overlap.

Growing keys instead require fixed id support (trusted single input size `insizes=1`, not collision probability).
The valued terms must preserve the same position slot on the lookup, optional norm and map, and the average
must contract that slot as its shared key (`keepsPosition_sound`, `keySlot_sound`, `fixedSupport_sound`).
This does not waive the growing count's coherence premise. The network Gram law is trusted for both paths:
the conditional expectation over the value matrix, the equality kernel, and the prefix normalization and
cross-term estimates. The grouped-id bound is not a finite-width lower bound on the realized Gaussian Gram,
including on a sequence-only ray. The engine's init-coherence read there is the core's only where its flag reads incoherent. A zero is an exactly zero output
(`zero`, `onset.zero_at_init`) or a parameter without a sigma variable. Trusted: the lines (`Core/Trust.lean`), and
independence of distinct copies, noise and data. CLT requires symmetry under individual slice flips.

`Proofs/Core/Gradient.lean`: a parameter shown attained has a use attaining it, reached from a loss input along edges
each attained (`updateAttained_sound`). Each attained-change or covered non-lazy row using the update
reports the selected path's premises; recipe dependencies are reported solve-wide. An edge or use is
attained where its backward or `param_activation` rule has stated premises for both its claims and their
attainment witnesses, and replays at unit scales on attained readings (`Attained.gradNode`). As in forward replay,
a direct return needs a passthrough witness for that direction, variant and result slot: padding need not pass
its output gradient back to the input. A decided choice needs all possible branches. The readings,
`sends`, `live` and `loss` are trusted; the copy sums' cuts are decided by the core (trusted walk, `Core/Copies.lean`).
A sum's premise (`Under.over`, `Generated.gradientCounts`) is unnecessary only where its count evaluates to
exponent zero on this projection. Other decided facts have no core checker yet
(a contraction's share in an upper-bound row);
of `parameterize`, the lr, eps and weight decay are checked ("Step coefficients"): a certified one matches its
re-derivation, with every listed variable settled and claims credited (`coefVerdict_sound`, `Derived.uncredited_sound`), and the
gradients are the least meeting the rows that rebuilt (`sweep_least` over `MaxPlus.solve_holds` / `solve_least`). The
mean-free rewrite preserves evaluation at every resolved mean at most 1 or absent at fixed `gs`
(`meanFree_every`, `meanFree_pick` for the whole choice). The other gradient scale rechecks the guard.
`agreeingReads_sound` characterizes the shape of the omitted read; `agreeingReads_subst` proves value preservation
even after substitution under `Env.Fixed` as in `eval_subst`. That the omission loses no other read or claim is
by inspection of `Expr.specialize`, not a theorem about claim accounting.
Not proved: that a `none` from `MaxPlus.solve` means no solution, that `Derived.vars` lists every variable other
than a minimum read (it lists the table scales a lookup-led average's lookups are read at, `Cert.ledVars`; the normed
sum's `F` at `x*` only picks the active leads, each re-checked against the sum's replayed scale:
`ledFault`, `gradOf_led`), or that all replayed forward terms and exact forms use only in-range non-minimum
coordinates (`StepClean`; under it at both gradient scales, `stepLines_uncleared` proves equality at `x*`).
The multipliers, init and 1 - beta clocks are not checked.

Duals: `certificate.redual` re-solves over accepted rows with justified pins and earlier optima fixed, repeating as
new pins are justified. The duals are untrusted, checked like any.

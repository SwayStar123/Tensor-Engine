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

Trusted: each request holds solves of one derivation (each digest binds only its own solve), the bound lines,
the generated rule sets (`Rules/Gen.lean`) and the claim → premise table
(`Generated/Rests.lean`, from every `Stated`). The bound lines: the graph IR (`op`: inputs, encodings, output, stream,
factor, own-change budget and fields; `stream`: block start, output, local parameters and ops by output, from
`roles.blocks` and `provenance.local_sources`; `var`: kind and owner), which
`frontend.trace` builds and checks equal to the module in Python (differential tests, not Lean), and the derivation's
axis (a ray's rates included), assumptions (enabled desiderata included), each parameter's transform descriptor (`xf`,
`Transform.descriptor`), pins, given exponents, stated premises and decided list. Their SHA-256
(computed in Lean) is echoed; `check` refuses any other and a verdict set other than the solve's solved and pinned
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
(read at none), lookup input from the bound graph (`Core/Lookup.lean`,
the op line's `selects` ignored), update structure and rank from the `xf` lines (`Core/Structure.lean`,
`Core/Rank.lean`, the engine's own source; `st` and `ur` ignored there, but an exact rank's value, which only `ur`
carries), a whole propagation gain's share at its bound 1 in an upper-bound position (below) and desideratum coverage
(below); `x*` satisfies every row; the steps up to a certified one are the start of the core's lex order and each certifies (`verdict_prefix`), so its value is the only lex maximum (`certified_unique`).

Completeness: the core rebuilds the rows the recipe imposes from the bound graph (`required`): each capped variable's
bound; per owning op, the terms (own and emitted) and requires of its recipe calls in every channel the variable's rows
are built from; each mapped parameter's step bound. Every coefficient is uncertified on a missing recipe call, a
replay error, a missing divisor scale, a unit tensor, split forward reads, a variable kind
outside the recipe, and in the strict check a copy axis; and on `x*` violating a rebuilt row
(plants `missing`, `Dlocal[W_out]`). Trusted: the rebuild is the checker's own replay, not proved equal to the
engine's LP; the op lines' `reads` (operands past the inputs, `rules.operands`), `budget`, `unit`, `mapped`,
`split`, `zero` (exactly zero at init, `onset.zero_at_init`), `draw`, `unk` (its parameter's value is unknown at init,
`unknown_value`), `psum`, `loss`, `sends`, `csum`, `osum` and
`live` are Python analyses.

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

One record per member, shared by every solve (`checkedChain_records`). `stated n` permits fallback only
without a decision. A site disclosure `stated n out` never permits it, even on a sampled face. The alternative
`stated n on w|…` permits only those directions (`-`: none), and requires one `decided n how` whose decoded
`how` is `failed:w|…`. A scoped failure can also stand alone or accompany a site disclosure. Unqualified
`failed` is structural; `failed:-` is invalid. The checker validates all scoped keys, including unused ones,
against enabled non-stream members or declared regime reads. It rejects mixed statement modes and duplicate or
overlapping directions. A failure on this ray blocks even independent coverage.

Each `w` is one percent-encoded canonical nonempty monomial of positive rational rates. Positive multiples
match, without rescaling the LP. Axis atoms in scopes and `axis` lines exclude C0 controls, space, DEL,
line separators (NEL, LS, PS) and `$,:`; axis lines use single spaces and no padding. These records are trusted inputs, not
attainment evidence. Certified steps and bounds carry the member premises actually used
(`named_reported`, `named_reported_ub`).

* Non-lazy (`Desired`): each op outside a stream needs a complete change alternative for each forward term.
  A covered op's rows are imposed, even when missed. Coverage requires own change and attained calls and
  updates (`uncovered`, `Generated/Readings.lean`). At other ops, met rows are imposed; a miss or a row not
  rebuilt (including inherited-only and carried changes) needs `non-lazy tensor at <output>`. Listed LP rows
  need coverage and a single alternative, no member premise (a covered op's rows are imposed without one), and are credited
  against the claims their replays read (`Replayed.used`, `usedExpr`), not the call's whole rule body; that this list
  holds every claim a row rests on is stated, not mechanised. An empty set of alternatives
  needs the premise unless the own change is empty, nothing was dropped and `noChange` rules out inherited
  and carried changes (`LazyMember`).
* Nondegenerate (`nondegenerate_met`): every op has a recipe forward call. `regimeReads` takes the saturating
  reads and `Generated.desideratumReads` from the specialized rules, resolving named slots before substitution.
  Impose `operand + gain ≥ 0` for an exact forward read. If the init misses and only the update path is
  missing, the read's own licensed premise may accompany a met trained arm instead: every rebuilt arm must
  match the certificate disjunction (`conditionalRow_sound`). This checks a choice in the certificate, not
  provenance from the Python search: `disj` is not digest-bound and this match never licenses a dual split.
  Without exact forms (including delta reads), the attained scale at `x*` must meet the threshold or the read needs its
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
| `rule A<c> calls` | as above, inputs at attained parts, share none, live update shown attained |
| `require calls` | a relaxed require at the call's own replay |
| `bound var` | `var`'s kind is one the recipe caps; the row is `var ≤ 0` |
| `desideratum non_lazy` | enabled and stated, a covered op's `f - budget - o ≤ 0` with a single own term |
| `none tag reason` | masked |

The rule model's `prune` compares as `rules._prune` does (`pruneBelow`: below on every axis by a difference reading no
unknown), and a `prune` over unknowns replays as the terms it keeps (`pruneKept_terms`); that `pruneBelow` is
`rules._prune`'s comparison is trusted (the rule differential tests).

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
`Cert.coreUpperOnly`). A head split (a regroup: a row-major split of one axis) carries one-coordinate slices only,
and two nontrivial class partitions never compose, so a class never outgrows the largest op's. A sum of pairwise uncorrelated addends (all
but one flip alone: `Slices.uncorrelated`; `Primitive.sums_operands` or `adds_param` declare it) has exact scale its
largest term (`Cert.exactOf`; an added zero-init parameter, decided by `GOp.passes` from its kind's forward rule and `law=zero`, leaves its input's; an average decided from both sides, its values' operand's): a nondegenerate read takes the form largest at x*, a non-lazy row is imposed at every
choice of the inputs' forms (`choices`). A sum whose addends may cancel (x - x) has none. A decided choice between branches that evaluate to the same terms, with no
effects, is no read; the untaken branch's reads and claims stay (`branchesAgree_eval`: transformer's attend, a count
the axis does not grow). An averaged count the engine reads coherent rests on `coherent averages` stated
(`Cert.averagePremised`, `averagePremised_stated`). `Report.indep` lists uses with a fresh draw where every use of the weight has `draw`, none is
zero and no zero reaches the inputs, even through carries (`independent_draw`). These calls discharge only
`random forward independence` and `vanishing Z-dot` (`restsOn_iff`), and `contraction forward product law` at a
contraction the core decides (`Product.decide_sound`: no grown operand, each side's own draws fresh and apart from the other operand), and `position-reduction initialization independence...` at an average the core decides whose three counts (keys per query, queries per key, value coordinates) are all width-free. That average (`Overlap.averages_sound`: softmax rows, keys per query of size one, values a map of a fresh draw neither the weights nor the map's input read) has its values' scale from above by convexity, and from below (its call's witnesses stay; otherwise `coreUpperOnly`) where the map's input is a lookup or a (normed) sum of lookups: E|out|^2 = sigma^2 p^T G p >= sigma^2/m (`convex_gram_lower`; the Gram law is trusted). The engine's init-coherence read there is the core's only where its flag reads incoherent. A zero is an exactly zero output
(`zero`, `onset.zero_at_init`) or a parameter without a sigma variable. Trusted: the lines, including `draw`, `psum`
and `zero`, and independence of distinct copies, noise and data. CLT requires symmetry under individual slice flips.

`Proofs/Core/Gradient.lean`: a parameter shown attained has a use attaining it, reached from a loss input along edges
each attained (`updateAttained_sound`). Each attained-change or covered non-lazy row using the update
reports the selected path's premises; recipe dependencies are reported solve-wide. An edge or use is
attained where its backward or `param_activation` rule has stated premises for both its claims and their
attainment witnesses, and replays at unit scales on attained readings (`Attained.gradNode`). As in forward replay,
a direct return needs a passthrough witness for that direction, variant and result slot: padding need not pass
its output gradient back to the input. A decided choice needs all possible branches. The readings,
`sends`, `csum`, `osum`, `live` and `loss` are trusted.
A sum's premise (`Under.over`, `Generated.gradientCounts`) is unnecessary only where its count evaluates to
exponent zero on this projection. Other decided facts have no core checker yet
(a contraction's share in an upper-bound row);
`parameterize` is not certified.

Duals: `certificate.redual` re-solves over accepted rows with justified pins and earlier optima fixed, repeating as
new pins are justified. The duals are untrusted, checked like any.

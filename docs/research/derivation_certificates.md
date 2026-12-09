# Derivation certificates

Python emits one certificate per final LP solve (`tensor_engine/certificate.py`); the verified core checks it
(`Core/Cert.lean`, `cert` request) and reports each solved exponent `certified <x*> fragment|syntactic <claims>
<premises>` or `uncertified: <first rejected row and reason>`, each pinned one uncertified, and each rejected row's
reason. Without the core every exponent is `uncertified (core unavailable)`. `check(..., what_if=True)`
(`cert-whatif`) accepts the reads the engine decided: a what-if, never a verdict; its report is marked
(`Report.what_if`) and `check` refuses a report of the other mode. Report and coverage:
`tools/derivation_certificate.py`.

## Trusted boundary

Trusted: the bound lines, the generated rule sets (`Rules/Gen.lean`) and the claim → premise table
(`Generated/Rests.lean`, from every `Stated`). The bound lines: the graph IR (`op`/`var`: each op's inputs, their
declared encodings, output, stream, factor, own-change budget and fields, each variable's kind and owner), which `frontend.trace` builds and checks
equal to the module in Python (differential tests, not Lean), and the derivation's axis, assumptions (enabled
desiderata included), lex order, pins, stated premises and decided list. Their SHA-256 (computed in Lean) is echoed;
`check` refuses any other, a verdict set other than the solve's solved and pinned exponents, and a certified value
other than the engine's.

Checked: each row is rebuilt from the graph and a replay of the Lean rule model (`Rules/Model.lean`) or rejected; call
fields come from the graph's op; a call's parameter scales and input changes are fixed by its op, direction and
channel, and a rule or require call leaves out no input change its channel has; what the engine decides (an exact
point, a copy axis or deviations, an attained update, a desideratum's coverage, `Linear.decided` reads) is rejected in
the strict check, naming the decider; facts the core decides itself are not: lookup input from the bound graph
(`Core/Lookup.lean`, the op line's `selects` ignored), init coherence where the op has no `ic` entry (the recipe's
default, `Core/Coherence.lean`); pins are uncertified (no chained certificate); `x*` satisfies every row; the steps
follow the bound order.

Not checked: that the rows are all the derivation's (a deleted row loosens the LP: `MISSING` in
`tests/test_derivation_certificate.py`, a strict failing test), and which calls the derivation makes beyond each row's
own (the order and the call shapes are bound or checked as above, the set is the emitter's).

## Rows

| `why` | checked |
|---|---|
| `rule var calls` | `var` is owned by the calls' op (its stream for stream kinds); the row is a replayed term in `var`'s channel minus `var`; a `D` row's calls are complete and read no attained change |
| `rule A<c> calls` | as above, from calls reading each input at its attained part (`solve._attained_change`); a live update is a decided read (`solve.unattained_gradients`) |
| `require calls` | the row is a replayed require of complete calls |
| `bound var` | `var`'s kind is one the recipe caps; the row is `var ≤ 0` |
| `desideratum non_lazy` | enabled (`assume ds`), on `non-lazy tensors` stated; its coverage is decided (strict: rejected); rebuilt as `1 + f - budget - o` from the op's forward term and single own-change term (complete shared and local calls), outside a stream |
| `none reason` | masked |

A replay rejects: a call key the op fixes, `$` outside unknown slots, unknowns not of the op's own tensors, noise
channels, a read the engine decided, an `orElse` whose first operand compares an unknown, and any claim (untaken `ite`
conditions and an empty `orElse` first operand included) whose premise is unstated or decided.

## Proved (`Proofs/Core/Cert.lean`, `Proofs/Core/Replay.lean`)

`certified`: a coefficient the strict report certifies is `LexMax` over the listed rows in its closure order without
pins, and over its masked LP, every row of which is `0 ≤ 0` or a listed row whose justification checked. `eval_subst`:
replay commutes with substituting a point of the LP's unknowns, on `Expr.substFrag`; the link from a checked replay to
it is not proved, and the report says per coefficient whether its rows' replays stay in the fragment.

Unproved: replays through `maxOf`, `prune`, `effectiveCount`, `saturate`, `updateGains`, `sumGains`,
`propagationGain` and condition `le` (admitted by `Expr.linear` when untainted): `syntactic` in the report.
`Proofs/Core/Lookup.lean`: every replayed call reads `selects` as `Lookup.selects` decides it (`fieldsOf_selects`),
which holds exactly for a graph input of a lookup encoding (`selects_iff`). `Proofs/Core/Coherence.lean`: an op
without an `ic` entry reads init coherence as the default does. Other decided facts have no core checker yet (floor
bound, update structure, update attained, `measurable.independent_where_read`); `parameterize` is not certified; credit does not follow certification yet.

Duals: each step's are re-solved over the rows the strict check accepts, with only earlier steps so certified fixed
(`certificate._accepted_duals`), where they attain its optimum; untrusted, checked like any.

Coverage: findings 2026-12-09 "Duals over the rows the strict check accepts certify 18 of 355 coefficients"; plan:
todo R0.

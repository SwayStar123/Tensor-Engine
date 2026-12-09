# Derivation certificates

Python emits one certificate per final LP solve (`tensor_engine/certificate.py`); the verified core checks it
(`Core/Cert.lean`, `cert` request) and reports each solved exponent `certified <claims> <premises>` (what it read) or
`uncertified: <first rejected row and reason>`. Without the core every exponent is `uncertified (core unavailable)`.
`check(..., what_if=True)` (`cert-whatif`) accepts the reads the engine decided: a what-if, never a verdict. Report and
coverage: `tools/derivation_certificate.py`.

## Trusted boundary

Trusted: the bound lines. The graph IR (`op`/`var` lines: each op's inputs, output, stream, factor and fields, each
variable's kind and owner), which `frontend.trace` builds and checks equal to the module in Python (differential tests,
not Lean), and the derivation's axis, assumptions, stated premises and decided list. Their SHA-256 (computed in Lean)
is echoed and `check` refuses any other, a step of a variable the solve did not solve, and a certified value other than
the engine's. The stated premises are echoed in the report. Everything else is the emitter's word and is checked: each
row is rebuilt from the graph and a replay of the Lean rule model (`Rules/Model.lean`) or rejected; call fields come from
the graph's op, a call's parameter scales and input changes are fixed by its op, direction and channel; `rests` (claim →
premise) is generated into the core (`Generated/Rests.lean`); reads and premises the engine decided in Python are
rejected where read, naming the decider; pins are refused (no chained certificate); `x*` must satisfy every row.

## Rows

| `why` | checked |
|---|---|
| `rule var calls` | `var` is owned by the calls' op (its stream for stream kinds); the row is a replayed term in `var`'s channel minus `var`; a `D` row's calls read no attained change |
| `rule A<c> calls` | as above, from calls reading each input at its attained part (`solve._attained_change`); a live update is a decided read (`solve.unattained_gradients`) |
| `require calls` | the row is a replayed require |
| `bound var` | `var`'s kind is one the recipe caps; the row is `var ≤ 0` |
| `desideratum non_lazy` | rebuilt as forward term minus the op's single own-change term (its complete shared and local calls), outside a stream |
| `none reason` | masked |

A replay rejects: a call key the op fixes, `$` outside unknown slots, unknowns not of the op's own tensors, noise
channels, a read the engine decided (`Var/Flag/StrVar/Attr.decided`), an `orElse` whose first operand compares an
unknown, and any claim whose premise is unstated or decided.

## Proved (`Proofs/Core/Cert.lean`, `Proofs/Core/Replay.lean`)

`certified`: a certified coefficient is `LexMax` over the whole certificate LP (every row, masked ones included) in its
closure order without pins, and over its masked LP, every row of which is `0 ≤ 0` or a certificate row whose
justification checked. `eval_subst`: replay commutes with substituting a point of the LP's unknowns, on
`Expr.substFrag`.

Not covered: the set of calls is the emitter's (a complete call's `deviations` and the absence of other calls are not
checked beyond the desideratum's complete calls). Unproved: replays through `maxOf`, `prune`, `effectiveCount`, `saturate`, `updateGains`, `sumGains`,
`propagationGain` and condition `le` (admitted by `Expr.linear` when untainted). Rows through them are certified as
they replay syntactically. Python decided facts have no core checker yet; `parameterize` is not certified; credit does
not follow certification yet.

Coverage: findings 2026-12-09 "Strict derivation certificates certify 2 of 326 coefficients; decided reads block most"; plan: todo R0.

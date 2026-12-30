# Statement audit: certificate checker row replay and facts

Read-only, on origin/master (b7a039b1) and origin/cl-r0c-integrated (180fbc2). Nothing built or run.
Skipped as told: zero fused use gating only `coefVerdict`; `base_factor` in coefficient certificates; `lossDim` vs
`seed_attained`; items open in `docs/todo.md` (O33/O34: `Replayed.used`, `branchClaims` helper reads, exact-minimum
`var` kinds, `Replayed.upperOn`, attained re-run).

**Counts: soundness 0, over-strong-premise 1, wording/coverage 6.** No confirmed counterexample to a "certified"
verdict. The real exposure is coverage: three trusted deciders on the certified path have no soundness theorem at all.

## Depth of the read

- Read in full: `Core/{Cert,CertData,Verdict,Pins,Chain,Credit,StepCoef,AdamCredit}.lean`,
  `Proofs/Core/{Cert,Chain,Credit,AdamCredit}.lean`, `Proofs/Coefficients/Check.lean`, `certificate.py`.
- Statements only: `Proofs/Core/{Verdict,Pins,StepCoef,Divisor}.lean`, `Core/{Divisor,Lazy,Attained}.lean` (part).
- Top-level statements only, internals **not** audited: `AdamCompile*`, `AdamSupport*`, `AdamLink*`, `AdamOrder`,
  `NetsorTerm{Compile,Sound,Fwd,Bwd,Passes}`. `compile_sound`, `checkSupport_sound`, `checked_joint`,
  `CompileSound` have hypotheses that are decider outputs (`= .ok`, `checkSupport`), nothing unchecked seen at that
  level.
- Trusted path grep (`sorry`, `axiom`, `native_decide`, `implemented_by`, `unsafe`, `partial`, `opaque`) over
  integrated `Core/*.lean` and `Proofs/Core/*.lean`: clean.

## Checked and sound as stated

- `verdict_none_lexMax`, `ubVerdict_none_bound`, `certified`, `certified_maximal`, `certified_unique`, `certified_ub`
  (`Proofs/Core/{Verdict,Cert}.lean`): not vacuous (`certified_maximal` concludes `Holds` at x*), directions right.
- `chain_sound`, `settle_point`, `justify_ok`, `pinWhy_none`: hypotheses are what `settle` / `justify` return.
- `uncredited_sound`, `rowError_credited`, `masked_credited` (`Proofs/Core/Credit.lean`).
- `coefficient_certificate_identity` and the atom lemmas: `check` rejects an empty box, `atomOk` sqrt / arctan
  conditions are correct (π/2 < 15708/10000), each generated file has three negative controls.
- `certificate.py` `_report`: binds the digest, the mode, exactly the solved targets, value == engine's, coef value ==
  engine's step. `rowSide .require → upper` is right (`require_le`'s bound is always a `Mono`).

## Findings

### 1. Step coefficients: "certified" has no semantic theorem (wording/coverage, highest value)
`Core/StepCoef.lean:494-530` (`Derived.uncredited`, `coefVerdict`), `Proofs/Core/StepCoef.lean:68`
(`coefVerdict_sound`). The theorem proves the gate only: stated == re-derived value, vars ⊆ settled, claims credited,
`pointFault = none`. Nothing proves that the re-derived value is the gradient / lr / eps / wd exponent:
- `rowRun`, `backRow`, `useRow` and the max-plus fan-in (`sweep`, no cancellation between paths) are unproved;
- backward rows are credited `.upper` only, yet `stepRule` reads the gradient value as exact (SGD lr, Adam eps). A
  path whose upper claim is not attained gives a gradient strictly below the sweep's value and a certified eps or lr
  that is off, with every gate passing. The lower side rests on "every reading is attained" checks with no theorem.
- `Rules/Step.lean` is a hand-written second source of the optimizer step rules (the header says so): a Lean twin of
  `calculus.py`, against "verified core, single source".

Caller: `certificate.py` `_report` prints `coef ... certified`; `tools/derivation_certificate.py`.
Fix: state and prove `coef certified → Imposed rows ⇒ value is the least max-plus solution of rows each implied by a
credited claim`, credit the backward rows exact (or lower too) where the step rule's probe power is nonzero, and
generate `Rules/Step.lean` from the transform descriptors. Until then report these lines as `replayed`, not
`certified`.

### 2. `Core/Attained.lean` has no proofs file (wording/coverage)
No `Proofs/Core/Attained*.lean` on either branch. `readingAttained`, `attainment`, `directRoutes`, `claimSlots`,
`oneHotUpdate`, `usedExpr` decide every attained (lower) reading and what a row counts as read, by string roles
(`splitOn "+"`, `"emit ch: "` prefixes). `CLAUDE.md` requires a soundness proof per core decider. The todo lists
`Replayed.used` only; the role-string matching (`roleWithin`, `joinRoles`, `readingRows`) is unlisted.
Fix: one statement per decider, at least `directRoutes` covers every claim-free term of the evaluated rule
(`usedExpr_covers`'s sibling), or mark attained readings as stated in the report.

### 3. `certified_*` are relative to the checker's own rebuild (wording)
`Proofs/Core/Cert.lean` (`Imposed`, `Rebuilt`, `certified_maximal`) and `Proofs/Core/Divisor.lean:86`
(`Satisfies`). `Satisfies.calls` assumes every rule-instance demand holds at the true point: that is the unproved
replay ↔ substitution link the `Cert.lean` header admits, and `dropOver` / `dropRoles` are trusted. The theorem is
"x* is lex-max among points meeting the rebuilt rows", not a statement about the engine's LP or the network. Several
`*_spec` lemmas there are definitional unfoldings and carry no content.
Fix: docstrings and `docs/formalization_map.md` credit should say "relative to the rebuilt rows"; delete the
unfolding-only `_spec` lemmas nothing uses.

### 4. `conditionStated` with no ops (over-strong-premise direction is fine; latent hole)
`Core/Credit.lean:31`: with `ops = []` a credit condition needs only `premises.contains cond` and "decided nowhere",
no `premised` check at any op. Reachable shapes: a `.rule` / `.require` why whose call indices are all out of range
(`rowOps` filters silently, `Credit.lean:27`), and `Derived.uncredited` with `d.ops = []`
(`StepCoef.lean:498`). I found no reachable instance (`matching` needs a matched call; `stepRule` adds the uses), so
this is latent. Fix: `rowOps` returns `Checked` and rejects an out-of-range call; `conditionStated` false on empty ops
for `.rule` / `.require`.

### 5. `Sound` carries padding conjuncts (wording)
`Proofs/Core/AdamCredit.lean:622`: the last conjunct `Exp.val … (edgePower c.axis) = -1 + 0` is `edge_val`, true for
every certificate; `Proven`'s compile equalities restate the `Approval`'s own fields. The content is `Both` (two-sided
`OrderAt` of the product pullback at dy = -1, xs = [1,1]) plus `Replayed` and `Pinned`. Also note the route proves a
two-sided order but `Derived.uncredited` uses it only to waive an `.upper` credit: it could credit `.exact`.
Fix: drop the padding; state the theorem as the credit it grants.

### 6. `verdict_sound` / `derive_sound` need `c.whatIf = []`, the report does not carry it (wording)
`Proofs/Core/StepCoef.lean:508,523`. `coefVerdict` returns `none` under `c.accepts "credit <name>"` as well. The
theorems are right, but a what-if certificate's `coef ... certified` line is outside them. `_report` binds the mode,
so a strict run is covered. Fix: say so in `stepLines`' docstring, or print what-if coefficients as `given`.

### 7. Nondegeneracy certificates certify the expression, not its origin (wording)
`Generated/Coefficients.lean` `coefficient_certificate_identity`: sound for the expression tree in the file. That
the tree is the limiting coefficient of the witness path is `coefficient_certificates.py`'s construction, and the
assumptions are comments in the generated file. The claim text says "not routed into a rule", which is accurate; any
later rule that reads it inherits an untied model. No change needed now.

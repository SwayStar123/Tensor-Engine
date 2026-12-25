# Making the core's row emission complete, and the Proposal schema

Design note. Read from master bbf02df (`Core/{Cert,CertData,Divisor,Lazy,Linear,Verdict,Lp}.lean`, `certificate.py`),
the fleet reports G02, G03, C12, the referee (`cert_blockers`) and the statement, interface and deletion reviews of
the first draft. Nothing was built or run. The Lean is `formal/TensorEngine/Core/Proposal.lean` (definitions) and
`formal/TensorEngine/Proofs/Core/Proposal.lean` (statements, each proof `sorry`): their headers hold the scope, the
trusted base, the open items and the measured Python cost, which this note does not repeat. Both build on design
A's files (`cl-design-scalealg`: `Core/Affine.lean`, `Core/AffineGuard.lean`, `Proofs/Core/AffineEval.lean`, the
generic evaluator in `Rules/Generic/`), read as merged, not compiled.

The trust holes (lex order, `initCoherent` unset, proposer-authored bound lines, `given` pins, G02's lex prefix) are
`cl-cert-trust-boundary`'s. This is the step after: `Cert.required` as an emitter.

## 1. Why `required` completes on 3 of 9 solves

`required c rs = (entries c rs).mapM id` (`Cert.lean:615`):

- **It aborts.** One refused entry and no row is returned; `unmet` then marks every coefficient of the solve.
- **It is not an emitter.** Its rows are read off the certificate's calls (`recipeCalls` searches `c.calls`; `replay`
  runs each with the engine's context snapshot), so the core meets every engine decision again, as a refusal.

The six failing solves, by C12's blocker stacks (families, not texts; each accepted in turn):

| solves | stack | class |
|---|---|---|
| gpt, 1 | desideratum coverage > decided premise > completes | C, then B |
| deep_transformer, 2 | depth tying > depth > update attained > other (refused) | A, A, D, D |
| deep_transformer, 1 | depth > update attained > other (refused) | A, D, D |
| attention_block, 2 | unstated premise (refused) | B |

- **A. An engine decision carried in the call.** `depth tying`: the residual rules read `Flag.depthTied`, labelled
  decided whenever read (`Linear.lean:268,279`). `depth`: `Attr.decided .depth` (`Linear.lean:258`) fires on every
  read because the attribute depends on `Assumptions.earliest`, an evaluation point, not a fact about the graph.
- **B. Premise scope.** `decided` is one list by premise name for the derivation; the core's discharge is per op
  (`Cert.discharged`). gpt: `orthogonal addends` where `Cert.orthogonal` fails. attention_block: a premise only the
  core's own emission reads (no listed row has the blocker), most likely `forwardRests`' divisor premise.
- **C. Desideratum coverage** (gpt): a non-lazy member the core neither covers nor finds stated.
- **D. Attainment** (deep_transformer): `demands` finds no `updatePath`, then a lower replay whose `upperOn` fails.
  190 of the 284 uncertified coefficients sit behind `update attained` (referee F10); no design exists.

Outside every stack: the exact minimum `M` is `free` (`Divisor.lean:150`), so `required` leaves the engine's `M`
rows out. 150 of C12's 322 rejected rows read `M`.

## 2. Design

**2.1 Emission is total and local.** `emit P` holds one item per key: its rows or a named `Gap`. It never aborts and
does not read the point. Call keys are enumerated from the Problem (`callKeys`) and each one's statement is the
site's run (`stated`), so the rule model's recipe (`Recipe`) is defined without `emit`. The enumeration is trusted:
`callKeys` is the definition of the recipe and `desiderata` (to write) of the desideratum members, and `certified`
is relative to both. That they are `Cert.required`'s rows is checked only by the dump comparison (section 4, step
1), by no theorem. A gap's reason is checked where it can be (`emit_gap_reason`); no statement says a key that
states its rows gets an entry, since where a decider or attainment fails is not characterised.

**2.2 Four verdict kinds** (referee F4, F8; `checkStep`). `certified`: x* is a recipe point and the lexicographic
maximum so far. `sufficient`: x* is a recipe point but a bound weighs an entry stricter than the recipe (a row kept
as bound only), so maximality is open. `bounded`: a gap exists, so x* is not shown feasible; the bound holds over
every recipe point. `rejected`. Neither partial kind earns a credit kind or counts in a certified share.
Correction to the first draft: feasibility of x* is a property of the whole emission, so one gap leaves no step
certified. `bounded` is then step 0 only and later steps are rejected for their uncertified prefix. A solve with a
gap gains its complete gap list in one call, not upper bounds on its coefficients.

**2.3 The core builds the call** (class A). `instantiate P site` builds a site's runs from the Problem; no call is
sent, so `tie`, `exact`, `deviations` and "no call reads its inputs as the rows do" cannot occur.
- A site is always at the representative layer: `solve.earliest_layer` is a reading taken after the solve. The read
  of `depth` is then not a decision. To confirm before building (referee F9): no LP row is built with `earliest` set.
- The first draft's `depthTied` port of `roles.depth_tied_streams` is withdrawn: LB2's depth verdicts need no engine
  bit (referee F4). Until they land a residual read is a gap.

**2.4 Premises are the core's output, per op** (class B; referee F2a, F3). No `decided` list. Each entry lists the
premises its site's claims rest on that no core decider discharges at that op (`emit_premises_complete`); one not
stated for the op is `Gap.unstated`. The engine states exactly the core's undischarged set, checked per op on the
Python side (one conformance check with a plant), asking the core's deciders, never a twin.

**2.5 Coverage and attainment stay gaps** (classes C, D), each a rule-model item.

**2.6 The exact minimum is a variable** (design A's shape; the first draft's alternatives per choice are dropped).
A run that cannot decide `min(x, cap)` reads a kind-`M` variable; its three statements are the keys
`minimum site n {belowLeft, belowRight, attained}`, the last with two alternatives. A bound splits on a key's
alternatives; x* is checked to meet one.

## 3. The seam with design A

A is the term emitter (one rule expression in one environment), this is the entry emitter (keys over a problem).
`run P site` is the only call across: `Rules.runAff b (Rules.Generic.evalG env e)` per run `(env, e)` of
`instantiate P site : Checked (List (EnvG Aff × RExpr))`, `b` the site's `bind` with a later run's minimums numbered
after the earlier ones. The A-side names are declared in A's files only; the signatures relied on are the `SEAM`
block of `Core/Proposal.lean`, to diff against the one of `Core/Affine.lean`. `Aff` is `Core.Affine`: a term's row
is `Aff.row axis (Core.Affine.sub t (Aff.var v))`, a require's `Aff.row axis (Core.Affine.sub e bound)`, the forms
A's statements read. A row that does not exist (off the axis, a constant that is not one monomial, a `coeffs` key
that is no unknown) is `Gap.unsupported`, as is a run `runAff` refuses.

The two designs compose through two statements about this side (`Proofs/Core/Proposal.lean`, each `sorry`):
- `instantiate_sound`: every run meets A's checked premises (`Rules.Sound`'s fields but the point's `capped`: the
  axis no `$` name, `EnvG.along` with every size `Var` and `Attr` of the op projected on the axis, `gainsKnown`,
  `flagFree`) and `Expr.pruneTail`. So
  `instantiate` refuses what A leaves out (a rule branching on `factor_unknown` at an unknown factor, a gain reading
  an unknown count): those sites are gaps.
- `bind_minVar`: a run's `minVar` is injective, uncapped and fresh (named by no scale of the site's runs).

They are the hypotheses of A's `evalG_subst_tail`, `rows_eval` and `eval_rows`, per run and at rational points.
A's theorems speak at one point; a row is read at two (divisors at `s`, the rest at `y`): `readAt_mixed` is the
bridge. Open (the Proofs header, item 3): the real-valued link, the join of a site's runs as `Rules.forward` /
`Rules.delta`, and the runs' changes, parameter scales and context.

## 4. Cost and order

Measured on master (del_b): about line-neutral in production Python, and shipped `derive` is untouched (it never
asks the `cert` op). The 3-5k "emitter" estimate needs a different design: the engine solving over core-emitted rows.

1. The `Entry` dump of `Cert.entries` on the 8 models and llama-dense, as a scratch run: settles B's two readings,
   D's tail, C's site and `required` against `solve._build_rows`.
2. Per-op premises (2.4): attention_block, then gpt.
3. The verdict kinds (2.2), then `emit` and core-built calls (2.1, 2.3), after `cl-cert-trust-boundary` and design
   A's `Core/Affine.lean`.
4. `update attained`, depth and `exactOf_sound`: research.

## 5. Not covered

- The binder (trace to `Problem`) stays Python plus differential tests; `Problem.ops` still carries the binder's
  `draw`, `psum`, `ignored`, `cut`, `prog`.
- Joint-ray pins (`Pins.justify`), the backward route and the master-theorem masks.
- Cost: `emit` runs every site (C12: llama-dense did not finish in 14 min under `required`); runs must be memoised
  per site.

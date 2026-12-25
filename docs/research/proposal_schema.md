# Making the core's row emission complete, and the Proposal schema

Design note, from reading master bbf02df (`Core/{Cert,CertData,Divisor,Lazy,Linear,Gradient,Verdict,Lp}.lean`,
`certificate.py`) and the fleet reports G02 (schema), G03 (trust gaps) and C12 (coverage). Nothing was built or run.
The Lean is `docs/research/proposal_schema.lean`: unchecked, every proof `sorry`; it moves to
`formal/TensorEngine/Core/Proposal.lean` and `Proofs/Core/Proposal.lean` when implemented (it sits here because the
suite scans every file under `formal/TensorEngine` for imports and `sorry`).

The trust holes (lex order, `initCoherent` unset, proposer-authored bound lines, `given` pins, G02's lex prefix) are
`cl-cert-trust-boundary`'s. This note is the step after: `Cert.required` as an emitter.

## 1. Why `required` completes on 3 of 9 solves

`required c rs = (entries c rs).mapM id` (`Cert.lean:615`). Two properties make it fail, before any single blocker:

- **It aborts.** One refused entry anywhere and no row is returned; `unmet` then marks every coefficient of the
  solve. C12 could only see the first refusal per what-if round.
- **It is not an emitter.** Its rows are read off the certificate's calls (`recipeCalls` searches `c.calls`;
  `replay` runs each call with the engine's context snapshot). Whatever the engine decided while building the LP is
  in those calls, so the core meets every engine decision again, as a refusal.

The six failing solves, by C12's blocker stacks (`coverage.txt`; each family was accepted in turn until the rebuild
completed or hit a refused family). The site is where that family can arise on `entries`' path, from the source. C12
recorded families, not texts, and did not say which solve index is which.

| solves | stack | class |
|---|---|---|
| gpt, 1 | desideratum coverage > decided premise > completes | C, then B |
| deep_transformer, 2 | depth tying > depth > update attained > other (refused) | A, A, D, D |
| deep_transformer, 1 | depth > update attained > other (refused) | A, D, D |
| attention_block, 2 | unstated premise (refused) | B |

**A. An engine decision carried in the call (3 solves; by construction once the core builds the call).**

- `depth tying`: the residual rules read `Flag.depthTied` / `StrVar.depthHow`, which `Linear.lean:268,279` label
  decided whenever read. The value is `Assumptions.depth_tied` (`roles.depth_tied_residuals`): structural, a function
  of the blocks' parameters, with no core decider.
- `depth`: `Attr.decided .depth` (`Linear.lean:258`) fires on every read of the `depth` attribute, because its value
  depends on `Assumptions.earliest` (`rulelang/vocabulary.py:103`). `earliest` is not a fact about the graph: it is
  an evaluation point (`solve.earliest_layer` sets it for one block at a time). It is "decided" only because the
  snapshot is engine-authored.

**B. Premise scope (3 solves).**

- gpt, `decided premise`: `add_forward rests on orthogonal addends, decided by the engine (Cert.moment)` (38 rows).
  `decided` is a list by premise name for the whole derivation (`certificate._decisions`); the core's discharge is
  per op (`Cert.discharged`, `Cert.moment op`). Where `Cert.orthogonal g` is false at an op, the premise is neither
  shown nor stated there, and `unstated` (`CertData.lean:682`) refuses it. On `entries`' path this is reached through
  `forwardTerms` (`Divisor.lean:174`): a divisor's forward scale that an `entry` substitutes.
- attention_block, `unstated premise`: the first and only blocker, and refused by every what-if. **No listed row has
  this blocker** (C12: 0 rows), so it is a premise only the core's own emission reads. The one site on `entries`'
  path is again `forwardTerms`: the exact divisor substitution (`entry`, `scales`) reads the divisor's forward call,
  and where that replay is unattained `forwardRests` adds `divisor` ("attained divisors", `Generated/Rests.lean:259`)
  on top of its claims' premises. Either the core's emission over-reads (it substitutes a divisor the engine's rows
  read through an exact minimum) or the engine under-states. Unresolved without the text; if the second, it is an
  engine finding.

**C. Desideratum coverage (gpt, first blocker).** A non-lazy member the core neither covers nor finds stated
(`lazyAssessment` > `fallback`). Three sites give this family: `changeTerms` ("without exact divisor inputs",
`Cert.lean:387`), `noChange` ("inherited change only", `:438`), `uncovered`'s gaps with x* missing the row
(`Lazy.lean:61`, `lazyChoice`). gpt's two listed non-lazy rows are justified, so it is a member the engine did not
write a row for. A rule-model gap, not a trust one.

**D. Attainment (deep_transformer, all 3).**

- `update attained`: `demands` for an `A<c>` variable finds no `updatePath` (`Divisor.lean:60`): `Gradient.attained`
  shows no chain of attained edges from a loss to the parameter. Why it finds none on a stream is not known from
  the source.
- `other (refused)`, terminal: at least `demands`' "call k: passthrough mu's reading is not shown attained"
  (`Divisor.lean:73`: a lower replay whose `upperOn` fails). C12's 9 rows with that text come from the same
  `demands` calls `varEntries` makes, so `required` meets it. Whether another `other` precedes it, and what lies
  behind it, is unmeasured.

**Not in any stack, and the larger gap: the exact minimum `M`.** `M` is `free` (`Divisor.lean:150`), so `required`
does not refuse it: it leaves the engine's `M ≤ pieces` rows out ("a tightening the recipe at arbitrary divisor
scales does not imply"). 150 of C12's 322 rejected rows read `M`. Even with `required` complete, a coefficient whose
dual weighs an `M` row stays uncertified, and the engine's x* need not be the optimum of the relaxation without them.

## 2. Design

One change of shape, then one item per class.

**2.1 Emission is total and local (`emit`).** `emit P : List (Key × Except Gap Entry)`: one item per key of the
recipe, each a row set or a named gap. No abort. The verdict gets a middle value:

- `certified`: as today (the bound, x* meets every key, no gap in the emission), plus G02's prefix closure.
- `bounded`: the step's bound checks over emitted keys only and its prefix is at least bounded. Sound as an upper
  bound whatever was not emitted (fewer rows only enlarge the feasible set); attainment is open, and the verdict
  lists the open keys. No premise is invented: this reports what is proved.
- `rejected`.

This alone does not raise 3/9, but it turns six blanket refusals into upper bounds on up to 177 coefficients with
exact lists of what is missing. **Step 0** is the same thing as a measurement on today's core: an op printing every
`Entry` of `Cert.entries` (ok or rejection, with text). It settles B's two readings, D's tail and C's site, and gives
C12's unmeasured row-set comparison `required` vs `solve._build_rows`.

**2.2 The core builds the call (class A; G02's `instantiate`).** A `Site` names where a rule runs; the core fills
inputs, changes and parameter scales from the variables, and the context from the Problem alone. Then:

- `earliest` is a coordinate of the site (`Layer`), not a read fact: `Attr.decided .depth` has nothing to refuse.
  To check first: whether any LP row is built at an earliest-layer call (if none, `Layer` has one value in `keys`).
- `depthTied` needs one new core decider over `Problem.streams` and the op lines (every parameter of the block
  shared across depth, and there is one: `roles.depth_tied_streams`). `identical_writes` is a second, larger
  analysis (`roles._identical`, it reads buffers): until ported, its residuals are a gap, never a default.
- `tie`, `exact`, `deviations`, `deviation_axis` (`decidedFields`) have no field. `exact` becomes `Site.exact`, an
  index into the core's own `choices`.
- "no call of op j in channel c reads its inputs as variable i's rows do" (`slotEntries`) cannot occur.

**2.3 Premises are the core's output, per op (class B).** The Problem has no `decided` list. For each emitted entry
the core computes `rests` at its op; each premise is discharged by a core decider at that op, or is in
`Problem.stated` for that op, or the entry is a gap. The engine's `stated` must then equal the core's undischarged
set: one engine-side conformance check (engine stated ⊇ core reads, per op) replaces `decided premise` and
`unstated premise`. For gpt this means the engine states "orthogonal addends" at exactly the ops where `Cert.moment`
fails, by calling the core's decider per op (no Python twin). For attention_block, step 0 decides which side moves.

**2.4 Coverage and attainment stay gaps (classes C, D).** Neither is closed by a schema. They become `Gap`s with
their text, the coefficients are `bounded`, and each is a rule-model item: an attained-edge rule for the stream ops
on deep_transformer's update paths, and the three coverage sites.

**2.5 The minimum as a disjunction (`M`).** Every entry is a list of alternatives: a recipe point meets one of
them. A plain row is a singleton; a demand's pair (`min(l, r) ≤ 0`) is two; a non-lazy row is one per `choices`.
`M` fits the same shape: `Key.minimum` at a site rerun at each choice of its inputs' exact forms, one alternative
per choice. It is sound only where `exactOf` shows the exact scale from both sides, which is trusted today
(`Cert.lean:328`); elsewhere it is a gap. This is the open mathematical item of the design: the statement
`minimum_sound` below is a conjecture until `exactOf`'s trust is discharged.

Alternatives also remove the point from emission. Today `entry` picks the smaller residual at x* and
`regimeAssessment` the largest form at x*; with alternatives, `emit P` does not read x*, x* is checked to meet one
alternative of each key, and a bound splits on them (`Solver.Proof`, as `splitsOf` does). Left point-dependent and
so gaps: a rule branch comparing an unknown (`symbolic branch`) and the `untied` guard.

## 3. The schema

`Problem` is the statement, built by the binder from the trace, never from the proposer. `Proposal` holds the point,
one bound per lex step and the upper bounds: exact rationals and keys. It has no rows, no calls, no facts, no
premises, no order, no kinds (G02's `ProposedRow` hints are dropped: the core enumerates every key for feasibility
anyway, so a hint saves nothing and is one more field to get wrong).

| G03 gap | closed by |
|---|---|
| lex order trusted (10), G02 prefix hole | `order P` derived; `check` is prefix-closed (`check_prefix`) |
| `initCoherent` unset reads CLT (16) | no default: a sum's coherence is `Coherence.decide`'s or `Gap.undecided` |
| proposer-authored bound lines (19) | `vars P` derived; the Proposal type has no such field |
| `given` pins (8) | `given` is in the Problem; a verdict lists the givens it reads (`Verdict.givens`) |

Soundness, as four statements (`proposal_schema.lean`):

- `emit_sound`: a recipe point meets one alternative of every emitted entry, under the entry's premises.
- `emit_complete`: with no gap, a point meeting one alternative of every entry is a recipe point.
- `bounded_sound`: a `bounded` or `certified` step bounds its target over every recipe point agreeing with x* on
  the pins and the prefix.
- `certified_lexMax`, `certified_unique`: a `certified` step's value is the lexicographic maximum, and two accepted
  proposals of one problem agree on it.

`Recipe P s y` is the specification they are stated against: the rule model's own meaning of "y meets the recipe at
divisor scales s". Today's `Holds` is defined through the checker's replays of the certificate's calls
(`Proofs/Core/Cert.lean:570`), so `certified_maximal` is relative to them; `Recipe` must be stated from
`Rules.Model` so that `emit_complete` says something.

## 4. Order of work

1. Step 0, the `Entry` dump (small, on today's core): turns section 1's "unknown" cells into facts.
2. attention_block: one blocker, two solves, 34 coefficients (2.3).
3. gpt: two blockers, one solve, 57 coefficients (2.3, then one coverage site).
4. `emit` with `bounded`, and core-built calls with the `depthTied` decider (2.1, 2.2).
5. deep_transformer's attainment tail and `M` (2.4, 2.5): research items.

## 5. Not covered

- The binder (trace to `Problem`) stays Python plus differential tests.
- `order P`: how the recipe's order is derived from the Problem (`solve._order_choices`' abc trades) is the trust
  lead's; here it is a function to fill.
- Joint-ray pins (`Pins.justify`), the backward route and the master-theorem masks are unchanged.
- llama-dense was not measured by C12 (no finish in 14 min); `emit` enumerating every key makes its cost a design
  constraint (memoise replays per site, as `replays c` does per call).

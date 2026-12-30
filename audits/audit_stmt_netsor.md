# Statement audit: Tensor Programs compiler bridge (Netsor on master, Adam compiler on cl-r0c-integrated)

Read-only, on origin/master and origin/cl-r0c-integrated (180fbc2). Nothing built or run.

**Counts: soundness 0, over-strong-premise 2 (one root cause, both compilers), wording/coverage 4.**
No counterexample to a mask, a tie or an order credit was found. The real exposure is one unchecked encoding
assumption (N1/A1) and, on the Adam side, a missing term-to-plan theorem (A3).

File names differ from the brief: `NetsorTerm{Sound,Fwd,Bwd,Passes}`, `NetsorTie`, `NetsorLift`, `NetsorGain` live in
`Proofs/Core/`; `Core/` holds `Netsor`, `NetsorTermCompile`, `NetsorRowTie`, `NetsorLimit`, `NetsorTrain`.

## Skipped as already open (docs/todo.md O34, results/pro_prompts/o34_ties.md, prior audits)

- Kind strings in `NetsorRowTie` (`readsAt`, `Tie.kind`, `ruleGrad_*`): todo line 512. Checked anyway for a mismatched
  kind: see "Checked" below, no exploit.
- `tieAt`'s `layer` trusting `pout`; the full-exponent tie (axis constants are dropped by `unknownForm`): todo.
- The gradient route is proved at x* only; the Θ_p lift across the feasible set is unproved (`bwdRefusal`, the
  order-one-logit gap; todo "Gradient route ... Open").
- `plain` trusted as momentum- and decay-free SGD (`trainCheck`): todo.
- `lossDim` vs `seed_attained` (audit_certificates #3); `Attained.lean` has no proofs file (audit_stmt_cert #2).
- `EndToEnd.end_to_end` is a deliberate `sorry`, uncredited: the SGD stage (`trainCheck`, `train_sound`,
  `train_converge`, `Core/Witness.lean`) has no shipped consumer, so it was not audited.

## Findings

### N1. Netsor: batch and position labels are read as extent 1 whatever their declared size (over-strong-premise, latent)

- Where: `Core/NetsorTermCompile.lean` `axOf` (lines ~48-56): `.batch, _, _ | .position, _, _ => some .unit` never
  reads the label's `vd` size. `Proofs/Core/NetsorTermSound.lean` `envOf.ext` then gives those labels extent 1, and a
  non-produced input the constant 1 over a fixed label of extent 1.
- So `compile_sound` (`Proofs/Core/NetsorTermPasses.lean:1320`) ties the program to the one-example, one-position
  network with a single selected token. `envOf`'s docstring says so; nothing checks that the certificate's graph is
  that network, or that its batch and position counts do not grow along the axis.
- Reachable inputs: any fixed B, T > 1; a named-axis graph with `positions = Mono.of(width=1)`; a ray certificate
  (`axis ray`, `certificate.py:428`) whose ray also scales batch or sequence. `limitOf` has no
  `weights = [(axis, 1)]` guard (only `Witness.ray` and `AdamCredit.orders` have one).
- Why no counterexample: in the marked class (`unshared` requires `plain`) the compiler refuses every op that mixes
  positions or examples (`einRow`: "a contraction over more than the width"; `node` `.red` of a row not over the
  width; moves: "a node outside the program"), so each example's forward row and output gradient is the compiled
  one. The one compiling exception is a reduction of a constant over unit labels (`node`, `.scal e x` with
  `units over`), read as the identity at exponent `x`: over T growing positions the true value is T times larger.
  I did not build a graph that reaches a marked op through it.
- Callers: `limitOf` -> `restsOn` (forward premises swapped for `limitPremise`), `routeGrad` -> `attainedUpdates`.
- Fix: in `axOf`, a batch or position label is `unit` only when its `vd` entry is `_` or constant along the axis
  (`along c e == some 0`), else refuse; and refuse a `.red` of a constant over a non-singleton unit label, or carry
  its count. State in `limitPremise`'s text that the row is read per example and position.

### A1. Adam compiler: the same unchecked batch/position sizes (over-strong-premise; reachability SUSPECTED)

- Where: `Core/AdamCompile.lean:78-90` (`axes`): `.batch | .position | .key => some .unit`, no size read. The plan's
  batch and sequence length are the concrete numbers in `adRun` (`recipe`, lines ~478-497).
- `AdamCredit.orders` guards only `c.weights = [(c.axis, 1)]`: one named axis at rate 1, which does not stop positions
  or batch growing along it.
- Example: `positions = Mono.of(width=1)` with a bound `Trainer(seq=8)` compiles; `credit_sound` then proves the order
  for the fixed-seq-8 family while the LP rows are the growing-positions family's.
- Exposure looks low: `reading` needs `dy == -1`, `xs == [1, 1]`, `gains == [0]`, and a token-mean loss over growing
  positions normally moves `dy` off -1. No passing certificate was constructed.
- Caller: `AdamCredit.orders` -> `Cert.orderEvidence` -> `Derived.uncredited` (`Core/StepCoef.lean:494-501`).
- Fix: as N1, in `axes`.

### A2. `AdamCompile.compile_sound` is a regularity lemma, not a soundness statement (wording)

- Where: `Proofs/Core/AdamCompileSound.lean:545`. Conclusion: `compileFixed c = .ok b ∧ ∀ δ, (b.net δ).WF ∧
  (b.net δ).Poly` (and the union analogue for streams). `compileLinked_sound`, `compileBound_sound`
  (`Proofs/Core/AdamLink.lean:117,180`) lead with the same content.
- It ties nothing to the ops' terms, unlike Netsor's `CompileSound`. Hypotheses are decider outputs and it is not
  vacuous, but the shared name reads as the Adam analogue of the Netsor theorem.
- Fix: rename (`compile_regular`), or state the tie of A3.

### A3. No theorem ties the six panel ops' terms to the plan's cells (wording/coverage, CONFIRMED-BY-READING)

- Where: `classify` / `inferNode` (`Core/AdamCompile.lean:119-226`) map a valued term to
  `Op.lookup | linear | readout | rms | silu | add`. No file in `Proofs/Core/Adam*` mentions `inferNode`, `classify`,
  `blockAt` or `sitesOf`.
- Proved: head ops (`Linked.value_eq`, `pass_eq`, against `Link.run ... vt`) and mul gates (`Product.vjp`,
  `Realizes.raw_vjp`, `physical_eq`, against `vt.vjpInput`).
- Consequence: `Sound` (`Proofs/Core/AdamCredit.lean:627`) is about the mul term's VJP at an environment built from
  plan cells; that those cells are the upstream ops' `Valued.eval` rests on the unproved pattern matcher. The stated
  trust line (`Core/AdamCredit.lean:4-5`, "the trainer implements train") covers it only implicitly. The matcher is
  tight on inspection (label equalities, `summed == [i]`, `panel`, factor port).
- Caller: `credit_sound` -> `orderEvidence`.
- Fix: one `Valued.eval = Plan.pass` lemma per panel op in the style of `pass_eq`, or name the matcher in the trust
  line.

### A4. The Adam pipeline's only end-to-end non-vacuity witness is `#guard` (wording)

- Where: `Proofs/Core/AdamCredit.lean:680-811`, the only place a certificate text reaches
  `(name, out) ∈ c.orderEvidence`; the file labels it "not a kernel proof". `AdamSupportExample.accepted`
  (`decide +kernel`) witnesses `supportsGated` for a hand-built plan, not for `compile` of a certificate.
- Seven negative controls are present (zero retention, shifted `dy`, bypassed parameter, wrong row or claim).
- Fix: state it in the credit map; nothing else needed.

### N2. The limit theorems assume the trusted loss law; the stated premise does not name it (wording)

- Where: `limitOps_sound` (`Proofs/Core/NetsorLimit.lean`), `gradLimitOps_sound`, `gradNode_route_sound`
  (`Proofs/Core/NetsorGrad.lean:90`) all take `μ.Proved c`: `dOut = lossDim` and the loss gradient is exactly
  `softmax - e_y` for one target class, or identically one. It is linked to the model only through the trusted
  `lossLaw` / `lossDim` fields (`Model.Proved`'s docstring says so).
- The checker requires only `limitPremise` stated. Its text (`assumptions.py:770`, "Gaussian init draws") names the
  draws and nonzero base constants, not the objective, though the gradient route's positivity (`hne`) rests on it.
- Fix: add the loss law to `GAUSSIAN_INIT_DRAWS`'s text (or a second whole-model premise the route requires).

## Checked, no defect

Netsor (master):
- `compile_sound`: its only hypothesis is `compile c = .ok p`. `CompileSound` quantifies over every `μ`, `y`, `n > 0`
  and draw; forward rows equal `Valued.eval` of the op's own `vt` term at `envOf`; gradient rows equal the sum of the
  readers' `vjpInput`, seeded at x*'s normalisation (a fixed deterministic factor, stated). Not vacuous: `compile`
  demands a readout, a loss law and a width label. Encoding trust is `vt`, `vd`, `law`, `lossLaw`, `lossDim`, as the
  header says; the term-vs-torch link is the differential tests'.
- `gaugeGain_bwdClass`, `modelAt`: at `y = solved c` the gain is 1, so `limitOps_sound` (stated at `μ`) and
  `compile_sound` (stated at `modelAt`) agree at x*.
- `limitOps_sound`, `limitOps_gauge`, `withLimit_limit`, `restsOn_iff`: the mask is computed in Lean from `compile c`
  (`Chain.prepare`), never read from the certificate text; the swap is forward calls only, of the two
  `independentPremises`, and only where `limitPremise` is stated whole-model and undecided. The gauge lift covers
  every positive per-matrix rescaling, and `Expr.homog` admits only relu chains of one atom, so the forward claim
  holds at every LP point.
- `gradNode_route_sound`: hypotheses are membership in `gradNodes (withLimit c).1` and `nd.grad = some ps`; the
  conclusion is at x*, as its docstring and the todo say.
- Mismatched kinds: `Call.Read.kind` proves the rule's `op.kind` is the same op's `fields.kind`, and
  `Prog.passes` checks the compiled (term-derived) gradient row has the shape the kind's rule assumes (`d = dx` for
  bias, the transposed instruction of the op's own parameter at its own base constant for linear, a VJP of `dx` for
  act). A kind that disagrees with the term fails `synAt`, so `tie` is false. Two loose ends, both harmless to the
  form: the act branch compares neither the VJP's kernel with `fn` nor its pre-activation with the reader's input
  row (the act rule's exponent reads neither).
- `readsFrom_sound`: the one-pass `downFrom` is checked closed under the ops, so op order does not matter.
- `bwdForm` omits multi-input readers, but under `tie` none passes a gradient (`synAt` fails on its operand's row;
  `fwdOp` refuses stopped gradients), so the omission is not reachable.
- `ub_lift`, `row_tie`, `row_tie_gain`, `row_tie_marked`: hypotheses are verdict outputs, feasibility of `y` and the
  pins; consumed by nothing while `bwdLift` marks no op. Statements only; `NetsorGain` internals not audited.
- Non-Gaussian init: the certificate's `law` is `gaussian` for any sign-symmetric `InitLaw`, and
  `GAUSSIAN_INIT_DRAWS` is stated regardless. By design (`solve.py:10336`: the derivation does not know the law;
  `init_law.stated` restates coverage at codegen). Not counted.
- Trusted-path grep (`sorry`, `axiom`, `native_decide`, `implemented_by`, `unsafe`, `partial`, `opaque`) over the 15
  Netsor files read: clean.

Adam (cl-r0c-integrated):
- `credit_sound`: its hypothesis is exactly membership in `orderEvidence`; every premise of `Sound` is discharged by a
  check `orders` / `approve` runs (`adRun` present, `weights = [(axis, 1)]`, `approve`, `checkedLayer` on all keys,
  `op == .mul`, `certified` requiring equal label pairs in both sweeps).
- Coverage of the credit: `Proven` covers both slots, every position, every real channel and every `t ≤ steps`, for
  every floor δ and, on the indexed route, every window stream. `OrderAt` has `0 < C` and two-sided bounds.
- `checkSupport_sound`, `checked_joint` (`Proofs/Core/AdamOrder.lean:147,186`): hypothesis is the `checkSupport`
  boolean; `∀ D L`; the conclusion is what `Indexed.both` uses. `approve` never falls back from a failed stream to the
  fixed panel.
- Kind strings cannot select a mismatched lemma: `Plan.gate` (`Core/AdamCompileRows.lean:255-268`) requires the
  term-derived `op = .mul`, `product? t` on the parsed `vt`, `opInfo.kind = "mul"` from the same op's fields, and the
  wire equality `(out, ins, fields)` against `c.ops[i]`. Head kinds are set by `classify` from the term.
- Degenerate cases: `recipe` requires `steps > 0`, `seq > 0`, betas in range; `trajectory` a nonempty batch divisible
  by seq.
- Trusted-path grep over the 39 Adam files: clean.

## Depth of the read

- In full: `Core/{Netsor,NetsorLimit,NetsorRowTie,NetsorTermCompile,NetsorTrain}.lean`,
  `Proofs/Core/{NetsorTie,NetsorTermSound,NetsorLimit,NetsorGrad}.lean`, `Core/Witness.lean`,
  `Core/{AdamCredit,AdamOrder}.lean`.
- Substantial parts: `Proofs/Core/NetsorRowTie.lean` (definitions, `ruleGrad_*`, `Tie`, the four tie theorems),
  `Proofs/Core/NetsorLift.lean` (`gaugeGain`, `ub_lift`, `Lift.Sound`), `Core/{Attained,CertData,Gradient,Lazy}.lean`
  (the consumers), `certificate.py` 100-445, `Core/AdamCompile.lean`, `Proofs/Core/{AdamCredit,AdamCompileSound,
  AdamOrder,AdamLink}.lean`, `Core/StepCoef.lean` 415-550.
- Statements or grep only: `Proofs/Core/NetsorTerm{Fwd,Bwd,Passes}` (lemma list, `compile_sound`), `NetsorGain`,
  `NetsorTrain`, and the remaining `AdamLink*`, `AdamSupport*`, `AdamCompile{Gate,Moving,Product,Exec}` files.
- Not audited: the master-theorem side the bridge calls (`Prog.rows_converge`, `HomGrad.cv`, `GatedW.support`,
  `Net.gauge_row`), and the SGD stage.

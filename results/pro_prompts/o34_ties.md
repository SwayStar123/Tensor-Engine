# O34 backward lift: the point tie and the row tie

These are Lean statements against the shipped core (`formal/TensorEngine/`). Each closes a slice C gate before the
switch `bwdRoute` mask = `p.limitOps c .backward`. Both ties are proved; the switch waits on the order-one-logit lift.

What is already proved: `ub_lift` (`Proofs/Core/NetsorLift.lean`). At every feasible point y that agrees with the read's
pins, `BwdLift` holds for the compiled program rescaled by `gaugeGain c p y`. The two ties below connect that rescaled
program to the engine's network, and the gain to the row the report relabels.

## Point-to-network tie (~250 lines): DONE (`network_at`, `gaugeGain_bwdClass`, `Proofs/Core/NetsorTie.lean`)

    Prog.weightAt c p μ y n g q := μ.κ (p.params.idxOf q) * n ^ (evalR ((gaugeForm c q).getD []) y + fixedFactor c g)

`network_at`: assume `compile c = .ok p`, `p.unshared` and `p.kinkFree`. Then for every y, every μ and every n > 0, the
program at `μ.scaleκ (gaugeGain c p y n)` satisfies `ForwardW` and `vjpW` with weights `weightAt`. This covers ops that
carry only a multiplier, and bias and input constants that move. Route: `compile_sound`, `gaugeForm_gauge` (its x*
half is tied to `gauge`), `rpow_add`. `gaugeForm` reads the first op of a parameter; `sharedParam`'s refusal makes that
op unique (`InvF.fresh`).

## Row tie: DONE (`row_tie`, `row_tie_gain`, `row_tie_marked`, `Proofs/Core/NetsorRowTie.lean`)

`bwdForm c t` is a proof-side spec, not a twin: it runs `Rules.backward` (`Gen.backwardRules`) at each op's fields as
`gradNode` reads them (`fieldsOf`, `opInfo`, `context`), with the op's `sigma` and `alpha` as the unknowns `$i`, from a
unit seed at the loss input, one step per op (fuel `ops.length + 1`), and reads the unknowns' part of the one term it
gets (`unknownForm`, `Exp.lin`'s reading). A tensor read by several live ops has several terms and no form; a `Chain`
row (the seed, a backward G-var whose input is a chain, or a VJP of one: every row `bwdMarked` marks, `bwdOk_chain`)
has one.

    row_tie (hc : compile c = .ok p) (hr : Reads c) (hrow : p.rows.find? (fun r => r.tensor == t && r.backward) = some row)
        (hch : Chain p row.expr) : ∃ f, bwdForm c t = some f ∧ ∀ y, evalR f y - evalR f (solved c) =
          ((row.expr.atoms p.gainAtoms).map fun q => evalR (gaugeOf c p q) y - evalR (gaugeOf c p q) (solved c)).sum

`bwdForm_eval` has the exact form (no difference: the rule's fixed parts carry no unknown). `row_tie_gain` gives
n^Δ = `row.expr.facK (gaugeGain c p y n) (p.gainK (gaugeGain c p y n))`; `row_tie_marked` discharges `Chain` from a
`limitOps` mark. `Reads c` is the one hypothesis beyond `compile`: every op's backward call reads its fields, every
linear op has a factor (`linear_backward_random` reads one; a factorless linear op makes the rule throw), and the axis
is no `$i` key. Route, unlike the plan above: no `eval_subst`; a fuel induction on `gradTerms` over the backward pass's
invariant, which gained `InvB.syn` (a non-sum row is the seed or exactly one processed op's `Contrib`).

## Parked: the lift is not switched on

`bwdLift` still marks no op; `bwdRefusal` now names the remaining gap. RBI stays a stated premise, so nothing is
unsound. The gap: bound independence (a lift means something only if the gain bound uses no row reading a marked op's
backward edge) leaves, on the grid, only the stability rows, which give σ-sum ≤ −1: order-one logits. `ub_lift` and
`bwdLimitOps_lift_bounded` need a bounded gain relative to x*, where the logits vanish (`Prog.out_cv`) and the seed
converges to the constant ℓ'(0). With order-one logits f_n → f (a Gaussian in law, CLT over the readout), the seed
ℓ'(f_n) is random and reads the readout weights, so `val_seed_linear`'s seed-weighted sum of unit-seed rows no longer
separates the seed from the chain's Gram.

Needed theorem (shape): for a compiled `c`, a marked op `i` and a class rescaling (`BwdClass`, `gaugeGain_bwdClass`)
whose logits gain is at most B·√n, the marked tensor's mean square over n·F_n² (F_n = `facK` of its row) converges in
law to sᵀ K s with s = ℓ'(f) and K the backward Gram (`bwdLimitOps_gram`), jointly with the readout's √n-scaled limit
f, and sᵀ K s > 0 a.s. (`Model.CrossEntropy.ne_zero`). Carries over unchanged: `network_at` (the rescaled program is the
engine's network), `row_tie` (its exponent is the rule form's), `gaugeGain_bwdClass`, `compile_sound`. New: the joint
limit of a seed that is a function of an O(1) random logit and the chain's Gram (a master theorem with the readout's
CLT term).

## Lands with the switch

Bound independence: refuse a route whose bound's dual reads a marked op's backward edge. Credit kind: a master-theorem
lift claim in `tensor_engine/claims/` whose identity composes the lift above, `network_at` and `row_tie`; `.exact`,
conditioned on Gaussian init draws (`GAUSSIAN_INIT_DRAWS.consequence`); in a read that lifts, `Solved.relabelled`
reports it in place of `linear_backward_random`.

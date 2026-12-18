# O34 backward lift: the point tie and the row tie

These are Lean statements against the shipped core (`formal/TensorEngine/`). Each closes a slice C gate before the
switch `bwdRoute` mask = `p.limitOps c .backward`. Both ties are proved; the switch waits on the lift ("Parked").

What is already proved: `ub_lift` (`Proofs/Core/NetsorLift.lean`). At every feasible point y that agrees with the read's
pins, `BwdLift` holds for the compiled program rescaled by `gaugeGain c p y`. The two ties below connect that rescaled
program to the engine's network, and the gain to the row the report relabels.

## Point-to-network tie (~250 lines): DONE (`compile_sound`, `gaugeGain_bwdClass`, `Proofs/Core/NetsorTie.lean`)

    Prog.weightAt c p μ y n g q := μ.κ (p.params.idxOf q) * n ^ (evalR ((gaugeForm c q).getD []) y + fixedFactor c g)

`compile_sound`: assume `compile c = .ok p`, `p.unshared` and `p.kinkFree`. Then for every y, every μ and every n > 0, the
program at `μ.scaleκ (gaugeGain c p y n)` satisfies `ForwardW` and `vjpW` with weights `weightAt`. This covers ops that
carry only a multiplier, and bias and input constants that move. Route: `compile_sound`, `gaugeForm_gauge` (its x*
half is tied to `gauge`), `rpow_add`. `gaugeForm` reads the first op of a parameter; `sharedParam`'s refusal makes that
op unique (`InvF.fresh`).

## Row tie: DONE (`Proofs/Core/NetsorRowTie.lean`)

## Parked: the lift is not switched on

`bwdLift` still marks no op; `bwdRefusal` now names the remaining gap. RBI stays a stated premise, so nothing is
unsound. The gap: bound independence (a lift means something only if the gain bound uses no row reading a marked op's
backward edge) leaves, on the grid, only the stability rows, which give σ-sum ≤ −1: order-one logits. `ub_lift` and
`bwdLimitOps_lift_bounded` need a bounded gain relative to x*, where the logits vanish (`Prog.out_cv`) and the seed
converges to the constant ℓ'(0). With order-one logits f_n → f (a Gaussian in law, CLT over the readout), the seed
ℓ'(f_n) is random and reads the readout weights, so `val_seed_linear`'s seed-weighted sum of unit-seed rows no longer
separates the seed from the chain's Gram. `row_tie` itself takes the seed as `Exp.one` at every point (`out_g0`).

The lift also needs a proof that `bwdForm` (the backward rules evaluated with their scales as the LP's unknowns) is the
form of the certified backward row the report relabels: `gradNode` evaluates the rules at unit scales only, and no
certified row, `ub` line or dual is yet shown to have `bwdForm`'s form.

Needed theorem (shape): for a compiled `c`, a marked op `i` and a class rescaling (`BwdClass`, `gaugeGain_bwdClass`)
whose logits gain is at most B·√n, the marked tensor's mean square over n·F_n² (F_n = `facK` of its row) converges in
law to sᵀ K s with s = ℓ'(f) and K the backward Gram (`Prog.HomGrad.gram`), jointly with the readout's √n-scaled limit
f, and sᵀ K s > 0 a.s. (`Model.CrossEntropy.ne_zero`). Carries over unchanged: `compile_sound` (the rescaled program is the
engine's network), `row_tie` (its exponent is the rule form's), `gaugeGain_bwdClass`, `compile_sound`. New: the joint
limit of a seed that is a function of an O(1) random logit and the chain's Gram (a master theorem with the readout's
CLT term).

## Lands with the switch

Bound independence: refuse a route whose bound's dual reads a marked op's backward edge. Credit kind: a master-theorem
lift claim in `tensor_engine/claims/` whose identity composes the lift above, `compile_sound` and `row_tie`; `.exact`,
conditioned on Gaussian init draws (`GAUSSIAN_INIT_DRAWS.consequence`); in a read that lifts, `Solved.relabelled`
reports it in place of `linear_backward_random`.

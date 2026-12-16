# O34 backward lift: the point tie and the row tie

These are Lean statements to prove against the shipped core (`formal/TensorEngine/`). Each one closes a slice C gate
before the switch `bwdRoute` mask = `p.limitOps c .backward`.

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

## Row tie (~450–700 lines)

`bwdForm c t` is the rule form of a marked tensor t's whole backward row, summed over its fan-out.

`row_tie`: ∃ f, `bwdForm c t = some f` ∧ ∀ y, `evalR f y − evalR f (solved c)` = Σ over `r.expr.atoms p.gainAtoms` of
Δ`gaugeOf`. Corollary: n^(that difference) = `facK (gaugeGain) (gainK)`.

Route: `eval_subst` (`Proofs/Core/Replay.lean`, on the `Expr.substFrag` fragment), plus the fact that `Expr.specialize`
commutes with substitution.

It is owed for `linear_backward_random` only: `rests_bwdPremise` shows it is the one claim the table rests on random
backward independence.

## Claim that lands with both ties

A master-theorem lift claim in `tensor_engine/claims/`. Its identity is the composite of `ub_lift`, `network_at` and
`row_tie`; it is `.exact`, conditioned on Gaussian init draws through `GAUSSIAN_INIT_DRAWS.consequence`. In a read that
lifts, `Solved.relabelled` reports it in place of `linear_backward_random`.

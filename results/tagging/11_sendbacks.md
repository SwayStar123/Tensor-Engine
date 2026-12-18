# AbsInt obligations: batches 11 and 12

No local binder to rename. `Obligation.lean()` in `tensor_engine/claims/obligations.py` binds Ω, its
measurable space and any operation parameters, then applies `KindSound` or `StepKindSound`.
The ledger counts start **inside** these shared definitions. For example, changing the binder for
`n.op.op.kind = kind` in `AbsInt/Obligation.lean` would also change batch 10's
`obl_grouped_batched_identity_holds`; doing so in `AbsInt/Step.lean` would also change batch 13's
`obl_zero_step_identity_holds`. Inlining or specializing those predicates isn't a binder rename.

Each row below sends back **all** the indicated init (I) or step (S) hypotheses, expanded in the
shared lists below. The named precondition is one hypothesis, not a separate binder for each of
its clauses. The last column identifies what a single tag on it would have to cover. None of these
are shipped reads. A restriction in a local soundness theorem is not by itself a missing assumption
in a shipped rule.

## Batch 11 — 8 I + 6 S = 374

Theorem | Hypothesis | Why
---|---|---
`obl_grouped_fresh_gaussian_identity_holds` | I, `Pre.freshGaussianLinear C gauss` | Broadcast linear execution plus independent sources, orthogonal entries or Gaussian rows, fan-in, variance and multiplier bounds.
`obl_identity_exec_identity_holds` | 3 × I, `Pre.identityExec` | Separate shared binders for depth_stack, stop_gradient and stream; execution, shape and certificate maps fixed together.
`obl_identity_step_identity_holds` | S, `Pre.identityStep` | stop_gradient at both times; same execution, positive order and change map.
`obl_keymask_step_identity_holds` | S, `Pre.keymaskStep a` | Same visible set, size ratio, positive order and measurable changes.
`obl_keymask_visible_identity_holds` | I, `Pre.keymaskVisible a` | Fixed injection, no hidden diagonal, nonempty visible set and input size ≤ a times visible size.
`obl_lerp_det_step_identity_holds` | S, `Pre.lerpDetStep w sHi N0` | Deterministic weight bound plus broadcast update, moment orders and measurability.
`obl_lerp_deterministic_identity_holds` | I, `Pre.lerpDeterministic w sHi N0` | Deterministic execution plus nonnegative upper constant and pointwise weight-square bound.
`obl_lerp_orthogonal_identity_holds` | I, `Pre.lerpOrthogonal C` | Independent sources, mean-zero draw and two-sided second moments, not just the mixing formula.
`obl_lerp_step_identity_holds` | S, `Pre.lerpStep C Cw N0` | Random-init assumptions plus initial-weight fourth moment, broadcast update and measurability.
`obl_linear_fresh_gaussian_identity_holds` | I, `Pre.freshGaussianLinear C gauss` | Independent sources, row law, fan-in, variance and multiplier bounds in addition to execution.
`obl_linear_step_outer_identity_holds` | S, `Pre.linearStepOuter C CΔ two` | Fresh init, unchanged input, gain and fourth-moment declaration; two-sided case also requires an outer product, factor moment bound and update energy floor.
`obl_linear_step_unchanged_input_identity_holds` | S, `Pre.linearStepUpdate C CΔ two` | Declared update/input independence does not cover the whole binder: unchanged input, row orthogonality, second moments, gain and scale bounds also enter.

## Batch 12 — 9 I + 3 S = 357

Theorem | Hypothesis | Why
---|---|---
`obl_linear_zero_init_identity_holds` | I, `Pre.linearZero` | Zero-init branch, actual zero weights and certificate maps are one shared guard.
`obl_mul_fourth_moment_identity_holds` | I, `Pre.mulFourth` | Product execution and missing-fact check fixed together; missing effective fourth moments block certification, not a blanket input law.
`obl_norm_eps_dominated_identity_holds` | I, `Pre.normEpsDominated C l2` | Nonnegative ε, deterministic two-sided gain, and L2 size bounds alongside branch and layout.
`obl_offset_centered_identity_holds` | I, `Pre.offsetCentered c cLo cHi N0` | Fixed table with positive lower and finite upper mean-square bounds, not simply addition.
`obl_pool_fixed_any_identity_holds` | I, `Pre.poolFixed load` | Load sign, support and size ratio, zero block exponent and bias measurability alongside layout.
`obl_position_reduce_orthogonal_identity_holds` | I, `Pre.positionReduceOrthogonal C` | Position reduction premise relates to conditional orthogonality, not to all count, multiplier, layout and branch conditions.
`obl_reshape_bijection_identity_holds` | I, `Pre.reshapeExec` | Bijective reindexing, no pretrained part and fixed certificate maps share one guard.
`obl_reshape_step_identity_holds` | S, `Pre.reshapeStep` | Same bijection at both times, positive order and change map.
`obl_rope_rotation_identity_holds` | I, `Pre.ropeRows` | Row layout, rotation, no pretrained part and fixed certificate maps.
`obl_rope_step_identity_holds` | S, `Pre.ropeStep` | Same rotation, order at least two and measurable changes.
`obl_scale_constant_identity_holds` | I, `Pre.scale kf cHi cLo N0` | Multiplier square within two-sided power bounds with positive lower constant.
`obl_scale_step_identity_holds` | S, `Pre.scaleStep kf cHi cLo N0` | Same bounded multiplier at both times plus positive order and change map.

## Shared lists (one copy per kind)

Every line is out of local scope: its binder belongs to the definition in the first column.
Paths are relative to `formal/TensorEngine/AbsInt/`. The `pre` row below is the precondition
named for each theorem above, counted once.

Source | Hypothesis | Why
---|---|---
`Obligation.lean:KindSound` / `Step.lean:StepKindSound` | `∀ a, 0 ≤ r a` | Sign restriction on the ray, not a local op premise.
Same | `n.op.op.kind = kind` | Selects the kind; even this definitional equality has no claim-local binder.
Same | `pre A r asm S n μ ins od` / `pre A r asm S d n μ U ins od` | Guards the entire implication; naming individual clauses would require splitting it.
`Compose.lean:Node.LocalSound` / `Step.lean:StepNode.LocalSound` | `List.Forall₂ … cs` | Truth of input certificates (`ConcF` / `StepConc`) is an induction hypothesis, not a check of the data's law.
Same | `n.missingFact cs = none` / `n.missing d cs = none` | Successful missing-fact check of the abstract interpreter.
Same | `n.certify cs = some c` / `n.certify d cs = some c` | Names the successful transfer's result.
S only: `StepNode.LocalSound` | `d.MomentSat A r μ U`, `d.CrossSat A r μ ins` | Declaring update moments and change cross terms does not establish their integrability and numerical bounds. Neither is covered by the update independence premise.

I also unfolds the output certificate:

Source | Hypothesis | Why
---|---|---
`Net.lean:Conc`, `Facts` | `∀ s ∈ c.stated, asm s` twice | Arbitrary interpretation of a dynamic list; not one named premise.
`Conc`, `Cert.lean:Within`, `Net.lean:LawHolds` | `1 ≤ N`, `c.N0 ≤ N` each five times | Domain of integrability, scale bound, fourth moment, mixture and row conclusions respectively.
`Within` | `c.lo = some l` twice | Selects the lower constant for positivity and for the lower bound.
`LawHolds` | `c.law.m4 = some M`, `c.law.gmix = some T`, `c.law.rows = some w` | Select optional output facts; not assumptions of Gaussianity or bounded moments on inputs.
`LawHolds` | `ρ < w.R N`, `k < w.K N` | Row and column index domains.
`Net.lean:VecMeas` | `1 ≤ N` | Domain of measurability conclusion.

### Data and index binders

- I and S: `A : Finset String`, `r : String → ℝ`, `asm : String → Prop`, `S : String → ℝ → MeasurableSpace Ω`,
  `n : Node Ω` / `StepNode Ω`, `cs : List Cert` / `List StepCert`, `c : Cert` / `StepCert`.
  These are used in the body. The interpretation `asm` assigns propositions; it does not prove them.
- S also uses `d : UpdateDecl` and `U : Update Ω`. No `Prop` fields are premises in these structures,
  `Node`, `StepNode`, `Cert` or `DCert` (`StepCert` is a pair). The semantic requirements are the
  separate hypotheses above, not proof fields in the data. In particular `Cert.stated` contains names.
- I: `ω : Ω` in the row clause of `LawHolds` is not used by the index-range conclusion but is
  used by the nonnegativity and row-sum conclusions. No global inhabitant of arbitrary Ω.

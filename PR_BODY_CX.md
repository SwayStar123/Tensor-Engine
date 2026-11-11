Normalising an optimizer's step must preserve its retained state, and a first-step conformance exemption must describe the operation actually executed. This PR separates those declarations and refuses unsupported range laws and rank certificates.

Reviewed branch head: `e2796107c24800d06340fe4a169feaaa484d75b6` (`cl-audit-g3`). The latest REVIEW_CX corrections are prepared as **local edit-only changes awaiting integration**; they are not yet in that SHA. Final-head cloud verification is pending.

## Current contract

- Per-transform declarations distinguish retained second moments, step sizing and bias correction. Wrappers compose them; grafts inspect correction per component. Raw spheres retain inner schedules.
- Stored statistics declare sums/means, read and stored fans, concrete counts, support and epsilon placement. Dense support/batch/statistic eligibility requires one primitive-declared gradient-contributing application: ordinary ungrouped linear maps or unsliced biases. Detached forward applications cannot enlarge gradient support.
- Sparse occupancy/batch laws, transformed-gradient and Gram moment scales remain undetermined. Whole-group loss-scale recommendations refuse an unproved member law, and lint reports those refusals.
- Compounding reads executed damping placement. Block flush fractions refuse intermediate rounding; epsilon-inside-statistic fractions remain refused.
- Rank-one lifts compare total action gains at the executed optimizer and its rank-one control. One gradient-contributing use is required per parameter along the measured ray, counting broadcast copies and depth-tied executions. Both measuring paths validate executions. Unknown counts, overlapping blocks, coupled L2, sign-structure changes and changed damping regimes refuse the affected lift.
- Fixed-memory lag response is unavailable for slow filters rather than substituting a fixed momentum.
- Duplicate optimizer execution helpers are removed.

## Latest review corrections — awaiting integration

- **Tangent certificates removed.** Constraints refuse transform-derived first-step rank certificates by default. Only raw/normalised manifolds declare those gain rules applicable. Tangent sphere/Stiefel steps and undeclared constraints (including the spectral ball) refuse first-step bounds/conformance, even if the old calculation returned zero lift. Their derivations and execution remain conditional on stated assumptions. No tangent gain theorem is claimed.
- **Running-moment event rates removed.** Even one undamped spatial square is an average across time. Until its temporal law and clock are derived, every inferred running-moment row refuses numerical format placement, crossings and lint range guarantees. Instantaneous statistic scale exponents remain a stated approximation. There is no beta or step-count exception.
- **Executed broadcast control added.** The graph and backward pass check rank 1 for one use and rank min(width, copies) for fixed/growing broadcast copies.

Regressions written for the cloud:
`test_tangent_steps_refuse_transform_rank_one_certificates`,
`test_an_undeclared_constraint_refuses_transform_rank_one_certificates`,
`test_a_temporal_second_moment_has_no_square_law_window`,
`test_lint_refuses_temporal_second_moment_windows`, and the extended
`test_broadcast_copies_make_a_first_gradient_full_rank`.
The temporal regression executes two beta2=1/2 steps without dividing away the EMA gain and uses the correct root scale; the Gaussian ellipse bound is below 0.42% at the previously advertised 5% point.

## Verification

**Pending on the final integrated head.** No pytest, Lean, build, generator or torch-importing Python was run in this local correction pass. Static AST parsing and `git diff --check` passed. Historical results at `4928b2a0e` do not verify this candidate.

The local `NOTES_CX.md` handoff contains exact regeneration, focused/affected/full-suite and Lean commands. Cloud must regenerate claims (including Calculus/Pairing), solver/coefficient certificates, rulecheck claims, rule-language output, the derivation golden, Lean imports and the formalization map; integrate any generated diffs; then verify the actual final SHA and record raw summaries here before merge. No generated file was hand-edited. Execution-golden regeneration remains with the Windows reference workflow.

## Remaining gaps

Temporal moment laws/clocks; sparse occupancy and batch laws; post-moment/Gram scales; tangent first-step gain certificates; lifts across damping regimes; compounded block/epsilon-floor flush laws; general Gaussian-spectrum and declared-P_eff unit-RMS/Adam coverage. Raw/unconstrained Shampoo2 has coordinate-direction executed controls with exact damping correction, retaining its flat-spectrum assumption. O-4 remains task 79; the AdEMAMix follow-up remains in #171.

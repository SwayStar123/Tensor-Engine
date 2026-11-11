Task 108, group 3: optimizer state, step sizing, and first-step rank bounds.

## Implementation

Optimizer declarations separate retained second-moment state, whether that state sizes the step, and bias correction. Wrappers compose these declarations; graft correction is checked per component. Stored statistics describe their read terms, stored fan, reduction, damping placement, and support. Range and compounding consume those declarations rather than optimizer names.

Block flush and epsilon-onset laws are refused with `intermediate-rounding`, including fixed blocks: the executor rounds squares and reductions before applying the EMA gain. The former fixed-block chi-square flush claim is withdrawn. Entrywise flush readings retain their explicit Gaussian-gradient assumption. Block/floored square-law windows, unsupported sparse batch laws, and post-moment/Gram readings remain undetermined with stated reasons.

First-step rank bounds compare the executed optimizer's total action gain at rank one with its resolved gain. The premise requires one outer-product term per parameter along the entire measured ray, including broadcast copies and depth-tied executions. Unknown counts, coupled L2, sign-structure changes, and unsupported damping-regime changes refuse the relevant lift. Both measurement paths check proposed lifts against recorded parameter inputs. Slow-memory lag response requires the emitted clock rather than a fixed-momentum surrogate.

The executor cleanup removes duplicate transform execution paths. Lean changes document the engine connection; they establish no additional proof of the Python guards.

## Latest review fixes: local handoff, not yet pushed

The pushed head reviewed in `REVIEW_CX.md` is `5528a660fd0565b19ee2392c8aa810e9b1b7aad0`. The following follow-ups are written in the edit-only worktree and still require integration:

- Overlapping stream blocks now raise `overlapping-stream-blocks` when a parameter use belongs to multiple blocks. A last-writer membership map cannot establish which stream the executor repeats that use over. The new regression `test_overlapping_stream_blocks_refuse_a_lift_on_a_joint_width_depth_ray` executes GraphModel and backward at width/outer-depth ratios 1, 2, and 4, checks W's execution counts and gradient ranks, and requires both direct bound APIs to refuse. The inner depth remains one.
- `test_normalised_sphere_lift_matches_the_executed_action_ratio` replaces the fitted Gaussian slope tolerance with coordinate-projector gradients. It verifies the transform's scalar support exactly and compares the sphere-normalised action ratio with its exact reading using a derived float64 rounding bound. Wrong lifts displaced by either half-integer must be rejected. This deterministic fixture does not claim calibration for general Gaussian spectra.

## Verification state

The current follow-ups have only static verification: isolated stdlib AST parsing of the two edited Python files and `git diff --check` passed. No tests, torch imports, generators, Lean commands, or builds were run locally. Earlier test/build summaries do not verify this candidate and are omitted.

Cloud verification is pending. The edit-only handoff's `NOTES_CX.md` records the exact focused regressions, affected suites, full non-corpus suite, Lean builds, and every generator to rerun. Generated files were not hand-edited. Explain all generated diffs; execution goldens remain reserved for the Windows reference machine. After integration and cloud verification, update this description with the verified commit SHA and raw results.

## Remaining limits

Overlapping-block execution counts are explicitly refused rather than modelled. Rank lifts across unsupported damping regimes, rounded block flush laws, conditional sparse batch readings, and moments of quantities other than the gradient remain unproved or undetermined. An executed first-step check for raw/unconstrained Shampoo2 remains open.

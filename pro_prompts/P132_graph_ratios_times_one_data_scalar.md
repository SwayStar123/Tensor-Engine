# When do the optimal per-group learning rates of a network factor into graph-determined ratios times one dataset scalar?

## What this is for

I'm building a scaling engine. It derives, from a network's computation graph, the per-parameter rules that make hyperparameters transfer across width, depth, batch size and training length. It works in the infinite-width limit with Tensor Programs and never fits constants. What it leaves open is the O(1) **base constants**, one per parameter group.

The ideal I want to reach is this. **Within a given graph, the ratios between the groups' learning rates should be fixed by the graph alone**, as the ratios that make every group learn features at a balanced, maximal rate. **The dataset should contribute a single scalar**, a "difficulty" learning rate that rescales the whole graph's learning rates. Then a user tunes one number per dataset, and every architecture gets its own ratios from its own graph. That includes changing architectures: a dense transformer versus a hybrid with gated-delta-rule blocks. I need the theory of when this factorisation holds, what the graph ratios exactly are, and what the correction is when it fails. The results will be implemented in the engine and later formalised in Lean 4 + Mathlib.

Please give the complete theory, as far as it goes. Be ambitious: prove general theorems, give the ratios and the scalar in closed form where possible, and go beyond the targets where the mathematics leads. Label every claim **proved**, **heuristic** or **numerical**, with explicit hypotheses. For any target that is false, give the counterexample and the strongest true replacement. Write everything in your reply, not in attached files.

## The current theory (quote freely)

**Model (Q).**
- Per parameter group g, in output-space rate units ρ (output step per optimizer step), the risk is r(ρ) = aρ^{−α} + bρ/B_g, with a = M_g·Γ(α+1)(2T)^{−α}.
- μ_g([0, x]) ~ M_g x^α is the target residual's spectral mass near zero curvature, seen through group g's directions.
- B_g is the group's data exposure, b the per-sample gradient-noise level and T the horizon. The total risk is additive across groups.
- The optimum is ρ*_g = (α a_g B_g / b)^{1/(α+1)} ∝ (M_g B_g)^{1/(α+1)}.
- The base constant enters through ρ = κ_g c. κ_g is the group's output step per unit constant, which the engine computes from the graph and the init in the width limit; κ = J√B_g for Adam's weak-force rate.
- So c*_g = ρ*_g / κ_g.

**Theorem I.** If two architectures differ by components outside each other's function class, one cannot transfer the constants of the new components from the other's tuning. Two data laws indistinguishable to A give B different optima. This forbids transfer from A alone. It does not forbid computing B's constants from B's graph plus a data scalar.

**Known results from a related answer.** Computing c* from the data law and the graph works for a frozen quadratic model. For a feature-learning μP transformer under Adam, four issues arise:
1. tangent kernels don't determine Adam's response;
2. SGD's noise is state-dependent;
3. groups act on overlapping output directions, so their optima are joint;
4. with feature learning, the relevant object is the whole trajectory.

## Targets

1. **The factorisation.**
   - Give necessary and sufficient conditions under which the per-group optima factor as c*_g = D · r_g, with r_g determined by the graph and the initialisation law alone and D a single data-dependent scalar. The simplest case is r_g = 1/κ_g (times a graph-known exposure factor), which holds when ρ*_g is the same for all groups.
   - In model (Q) this requires M_g ∝ a graph-known quantity across groups, together with a common α and b. Say when the graph fixes the ratios M_g/M_{g'}. Examples to consider: groups along the same residual path, symmetry between heads or layers, and the width or depth limit making per-group masses concentrate.
2. **What "balanced maximal feature learning" fixes.**
   - Define the graph-only ratios r_g that maximise feature learning: every group's update moves its output (and the features downstream) by the same Θ(1) amount per step, with Θ(1/L) per residual block. Give them in terms of the engine's κ_g, or of whatever the engine should compute instead (Adam's actual response, not a tangent kernel).
   - Prove or refute that these ratios are loss-optimal in model (Q) under a stated data premise. Give the loss regret of using them when the premise fails, as a function of the spread of M_g across groups.
3. **Overlapping groups and the joint optimum.** When groups act on overlapping output directions, the per-group optima are joint. Does the joint optimum still factor as D · r_g? If not, give the graph-only r_g that minimises the worst-case regret over data laws with given summary statistics, and that regret.
4. **Feature learning and Adam.** Under μP with Adam, the update directions are not the gradient's. Give the right κ_g (the first-step output movement under the actual optimizer, which the engine computes), and say whether the factorisation survives along the trajectory, or only at init. Give the leading correction.
5. **The data scalar.**
   - Characterise D: what statistic of the data it is (in model (Q), a common (M/b)^{1/(α+1)} and α), and how it scales with the horizon T and the batch size. The engine already handles those scalings, so confirm they compose.
   - Is D the same across architectures trained on the same data? Give conditions, and the deviation when two architectures see different spectral masses of the same target.
6. **Cross-architecture.** With D tuned on architecture A and each architecture's own graph ratios, give the predicted loss regret on architecture B. Give the conditions under which it is small, and a pre-registered test: a single sweep of D per architecture, compared with freely tuned per-group constants, that distinguishes a valid factorisation from a failed premise.

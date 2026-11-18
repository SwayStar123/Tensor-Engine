# The optimal base learning rate of a network, per parameter group, computed from the data law and the computation graph in the width limit, with no tuning and no cross-architecture matching

## What this is for

I'm building a scaling engine. It derives, from a network's computation graph, the per-parameter rules (init scale, learning-rate multipliers, Adam ε, ...) that make hyperparameters transfer across width, depth, batch size and training length. It works in the infinite-width limit with Tensor Programs, and it never fits constants. What it leaves open is the O(1) **base constants**. Today the user tunes them once on a small proxy and the engine transfers them.

Tuning on one architecture cannot fix the base constants of another. A theorem (below) proves that a component with no counterpart in the tuned architecture cannot have its constant determined from that architecture's training. So I want to stop converting constants between architectures. Instead I want to **compute each network's optimal base constants directly from the data law and the graph**, data in at the start and loss out at the end, composed through the same primitive calculus that already gives the exponents.

The concrete target is a release demo. It shows a dense Llama-style transformer and a hybrid that replaces 3 of every 4 attention blocks with gated-delta-rule (GDN) or Kimi-delta (KDA) blocks, trained on the same text. The goal is to predict each one's optimal learning rate, or at least their ratio, without tuning the hybrid. The results will be implemented in the engine and later formalised in Lean 4 + Mathlib.

Please give the complete theory and construction, as far as it goes. Be ambitious: prove general theorems, give algorithms with their costs and error statements, and go beyond the targets where the mathematics leads. Label every claim **proved**, **heuristic** or **numerical**, with explicit hypotheses. For any target that is false, give the counterexample and the strongest true replacement. Write everything in your reply, not in attached files.

## The current theory (quote freely)

**Model (Q).**
- Per parameter group g, in output-space rate units ρ (output step per optimizer step), the risk is r(ρ) = aρ^{−α} + bρ/B_g, with a = M·Γ(α+1)(2T)^{−α}.
- μ_g([0, x]) ~ M x^α is the target's residual-weighted spectral mass near zero curvature, seen through group g's directions; α is its exponent.
- B_g is the group's data exposure, b the per-sample gradient-noise level and T the horizon.
- The total risk is additive across groups.
- The optimum is ρ* = (αaB_g/b)^{1/(α+1)}. The base constant enters through ρ = κ_g c, with κ_g the group's output step per unit constant. For Adam's weak-force rate κ = J√B_g, with J the group's Jacobian scale.
- So c*_g = ρ*_g / κ_g.

**What the engine already computes (theory only, from graph + init + data batches, in the width limit).**
- Each group's first-step gain a_h and curvature b_h of the held-out loss, and κ_h = E b_h / E a_h.
- The underlying per-group kernels between held-out and training rows. These are exact recursions for MLP and SwiGLU groups, and certified or unbiased estimates for attention and delta-rule heads at fixed head dimension.

**Theorem I (impossibility of transfer from A alone).**
- If architecture B has blocks u₁, u₂ orthogonal to A's output-space Jacobian span, then two data laws that swap their spectral masses (M₁, M₂) leave A's entire risk surface unchanged, while B's optima differ by |log(M₁/M₂)|/(α+1).
- **A refuted measurement.** In (Q) the initial gradient g₀ = He has spectral measure 2λμ(dλ). It under-weights the horizon-relevant window λ ≲ 1/(cT) by λ, so few-HVP probes of g₀ fail. Measured: 40 Lanczos nodes give −51%; the single-probe estimate is off by 1011×.

## Targets

1. **The spectral measure from the data and the graph.**
   - Define μ_g exactly, in the width limit, as the spectral measure of the target residual along group g's kernel at init. That kernel is the group's tangent kernel between data points, which the engine computes.
   - Give an algorithm that computes M_g and α_g, or μ_g on the horizon-relevant window λ ≲ 1/(cT), from data samples and the kernel recursion. It must not use a training run or a gradient probe. Avoid the λ under-weighting that defeated the gradient probe, for example by working with the kernel's eigendecomposition and the target's projection directly, or with a resolvent or Stieltjes-transform representation.
   - Give its statistical error from finitely many data samples, and the number of samples needed to resolve the window at a given T.
   - Give the noise level b from the same data: the per-sample gradient covariance projected on the group, which is also a kernel quantity.
2. **Absolute optimum vs ratio.** From target 1, c*_g follows for each group of each architecture separately. State which shared quantities cancel in a ratio c*_{B,h}/c*_{A,g} between two architectures trained on the same data (T, b, the loss), so that predicting the ratio needs fewer premises than predicting the absolute value. Make sure no matching of groups between A and B is needed: each architecture is computed alone.
3. **Feature learning.**
   - Under μP the kernels evolve during training, so the spectral measure that sets the optimum is the trained one, not the one at init. Give the leading correction to μ_g from feature learning, for example through the Tensor Programs limit of the first steps, or through a dynamical mean-field description.
   - Give a criterion under which μ at init predicts c* within a stated factor.
   - If the correction is O(1) generically, give a counterexample, and the cheapest theory-only quantity that captures it (no training run). One possibility is μ along the first step's updated kernel, which the engine can compute.
4. **Beyond model (Q).** Model (Q) assumes an additive quadratic risk with power-law spectral masses. Give the conditions on the data law and the architecture under which it holds at the horizon of interest, and what replaces Theorem S's formula when the spectral mass is not a power law near zero (for example a finite statistic of μ on the window).
5. **The engine rule.** State, per group, what the engine can now compute (an absolute c*, a ratio between architectures, or undetermined), its premises, its cost on a small model (B = 4, T = 32, width ∝ ∞, depth 4) and at the demo scale (T = 256, B = 2, depth 12, vocabulary 50304), and a pre-registered test against per-architecture sweeps that distinguishes a correct prediction from a failed premise.

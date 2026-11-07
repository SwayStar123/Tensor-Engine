I need variance-reduced, still exactly calibrated, statistical tests for width-scaling laws of neural networks. A hyperparameter-transfer engine predicts how many quantities scale with width. Its validation gates measure those quantities at a few widths over many random seeds and test the predicted law. Seed noise forces infeasible seed counts: 10⁴–10⁵ seeds for a slow-decay detector, and thousands for a learning-rate-optimum drift test. I want to remove most of that noise by coupling and control variates, without breaking calibration, for any architecture expressible as a Tensor Program. Results will be implemented and partly formalised in Lean 4 + Mathlib.

Give the complete end-goal results with full proofs. Label every claim **proved**, **heuristic** or **numerical**, and use named lemmas with explicit constants and rates. If a target is false, give the counterexample and the strongest true replacement. Generalise where you can.

## Setting
A NETSOR⊤ program (Tensor Programs) at width n describes a network and t steps of SGD or Adam under a maximal-update parametrisation: Gaussian initial matrices with N(0, σ²/n) entries, coordinatewise nonlinearities, and averaged scalars. The data stream (minibatch order) is a separate random source.

An observable Y_n is a finite collection of averaged scalars at step t, e.g.:
- the RMS² of a tensor's change, (1/n) Σ_i (Δx_i)²;
- the training loss.

The gate tests a derived law. Two examples:
- **Mixed-power law:** E Y_n = Σ_{k=0}^{K} a_k n^{−k} (a "lack-of-fit" F-type test with a mixed-power alternative a·n^{−0.3}), at widths n₁ < … < n_m (e.g. 128, …, 4096).
- **Learning-rate drift:** the location of the minimiser over learning rate of E L_n(η) is width-independent, tested by a slope across widths of fitted parabola vertices on a half-octave lr grid.

Today every (width, lr, seed) run uses independent randomness, and the statistics treat widths as independent.

## Take as given (don't re-prove)
- **The NETSOR⊤ master theorem**, including training (Tensor Programs IV/V): averaged scalars converge almost surely to deterministic limits.
- **The CLT for averaged scalars** (Tensor Programs' fluctuation results): √n (Y_n − Y_∞) converges in law to a centred Gaussian whose covariance is computable by the program's rules.
- **Proved elsewhere:** readouts that feed back need a two-level certificate. Treat them as a stated exception.

## Target
1. **Couplings across widths.** Construct a coupling of the initialisations (and data streams) at widths n₁ < … < n_m. Examples:
   - nested matrices, where the width-n weights are the leading n×n block of one infinite Gaussian array, rescaled;
   - a shared Gaussian-process or random-feature construction sampled at each width.

   Each width's marginal law must be exactly the uncoupled law, so each width's distribution is unchanged.
   - Derive the joint fluctuation limit of (√n_j (Y_{n_j} − Y_∞))_j under the coupling, and Cov(Y_{n_j}, Y_{n_l}) to leading order.
   - Compare the variance of the contrasts the gate uses (successive differences, the log-slope estimator, the lack-of-fit statistic's numerator) with the independent design, with explicit rates.
   - Which coupling is optimal (minimum contrast variance) among couplings with the exact marginals? Is nesting optimal, or does a different rescaling or ordering do better?
   - State exactly when coupling fails to help, e.g. permutation-symmetric programs where nesting leaves no correlation, or data-dependent selections.
2. **Control variates from the limit.** Using quantities computable from the same random draws, construct a per-seed control variate C_n with known mean whose correlation with Y_n tends to 1:
   - the program's first-order (linear-response / Gaussian fluctuation) term, evaluated on the realised initial Gaussian draws;
   - or the TP limit's kernel-level quantities.

   Give the residual variance of Y_n − β C_n and its rate in n. Say whether it is O(n^{−2}) against O(n^{−1}), and what the optimal β is. Give the cost of computing C_n relative to a training run.
3. **Calibrated tests on coupled data.** The gate's statistics must stay exactly or asymptotically calibrated at the stated level.
   - Give the generalised least-squares / lack-of-fit and slope tests with the cross-width covariance, either derived from part 1 or estimated with a stated, calibrated estimator.
   - Give the required seed counts against the independent design, as explicit formulas, for detecting (a) a mixed-power misfit of size δ and (b) a vertex drift of slope τ.
4. **The learning-rate optimum.** Give the variance of the fitted vertex location under common random numbers across the lr grid and across widths (the same seed at every lr and width), against independent runs.
   - Where the loss basin is flat (curvature κ, seed noise σ, r = σ/(κh²)), give the optimal design: grid spacing, number of grid points and allocation of seeds.
   - Is there an estimator of the optimum's drift that avoids locating each vertex, e.g. the sign or size of ∂E L/∂log η at the reference optimum, estimated by paired perturbation, with better power?
5. **Generality.** State everything for any program the master theorem covers (MLP, transformer, any width-scaled TP), and isolate what depends on the architecture: which tensors can be nested, and how biases, normalisations and attention enter.

Beyond these: whether the same coupling applies along depth (sub-sampling layers) and along training duration (prefix sharing of the data stream); and how the variance reduction interacts with the readout-feedback exception and with discontinuous routing.

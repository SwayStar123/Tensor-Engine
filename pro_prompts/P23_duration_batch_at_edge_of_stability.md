I need to know whether learning-rate scaling laws derived from an SDE (small-step) limit survive when training self-stabilises at the edge of stability. It decides which batch-size and training-duration rules a hyperparameter-transfer engine may ship, and whether a measured exponent that disagrees with the SDE prediction is explained. Results will be formalised in Lean 4 + Mathlib.

Give the complete end-goal result with full proofs. Label every claim **proved**, **heuristic** or **numerical**, and use named lemmas, explicit constants and explicit thresholds. If a target is false, give the counterexample and the strongest true replacement. Generalise where you can.

## Setting
Training runs K = D/B steps at batch B on D samples, with step size η_k = η·s(k/K) for a schedule s (constant, linear-to-0 or cosine-to-0).

Optimizers:
- SGD with a momentum kernel c (m_k = Σ_j c_j g_{k−j}, Σ c_j = 1), including heavy ball (c_j = (1−β)β^j);
- a normalised update, either sign of an EMA (sign-Adam) or Adam with fixed β1, β2 and ε → 0;
- for Adam, the curvature that matters is the preconditioned sharpness S = λ_max(P^{-1/2} H P^{-1/2}).

Loss model, with two features:
- **noise:** minibatch gradient noise of covariance Σ/B;
- **self-stabilisation:** along the top eigendirection the sharpness S(θ) depends on the slow coordinates, so a third-order term ½ E[x²] ∇S pushes S down when the iterate oscillates. This is the cubic model of Damian et al. (2023), whose time-averaged dynamics are a "central flow" (Cohen et al. 2024).

A momentum kernel's stability constant is bubbleforce(c): the smallest η·S at which a root of the characteristic polynomial z^{t+1} − z^t + η S Σ_k c_k z^{t−k} reaches the unit circle. It is 2 for SGD and 2(1+β)/(1−β) for heavy ball.

## Take as given (don't re-prove)
- **The SDE limit.** With η·S → 0 and the noise-to-signal ratio fixed, the dynamics converge to an SDE.
  - At fixed horizon its loss-optimal peak step scales as η* ∝ (B/D)^{1/2} for normalised updates with fixed memory (sign or Adam after an EMA).
  - For memory h ∝ K^{-g} it scales as η* ∝ K^{-(1+g)/2}; batch size cancels exactly at fixed K.
- **The measurement.** The tuned cosine-to-0 peak lr of Adam on a small transformer falls as T^{-γ} with γ ≈ 0.36 over T = 1k–16k steps, against the SDE prediction ½. A candidate explanation exists: a residual-spectrum exponent q with the schedule endpoint, γ = (3q − 2)/(3q + 1).
- **Self-stabilisation.** Damian et al. and Cohen et al.: at constant η, S equilibrates near bubbleforce(c)/η, and the time-averaged trajectory follows the central flow.

## Target
1. **Regimes.** For the loss model above, give the loss-optimal peak step η*(B, D, schedule) in each regime:
   - noise-limited: the SDE regime, η*·S ≪ bubbleforce;
   - stability-limited: η* at the self-stabilised ceiling;
   - the crossover between them.
   Give the explicit boundary in terms of the noise scale, the curvature profile S(θ) and B, D. Say which regime a fixed-horizon tuning sweep samples as D grows.
2. **Exponents.** In the stability-limited regime and at the crossover, what are η*'s exponents in B and D (or K)? Do they differ from the SDE exponents, and how?
   - Can the stability ceiling produce an effective γ < ½, e.g. 0.36, over a finite range of T?
   - Or does the ceiling act only on the constant, leaving the exponent at ½?
   - Compare with the spectrum explanation: which predicts what, and what measurement distinguishes them?
3. **Normalised updates.** The above is for SGD-type kernels. Extend it to sign / Adam using the preconditioned sharpness, and say where the scale invariance of a normalised update changes the self-stabilisation argument.
4. **A checkable condition.** Give a condition, measurable on a small model, under which the SDE exponents may be applied, e.g. η*·S/bubbleforce below an explicit threshold. Where the condition fails, give the replacement exponent or the minimal extra statistic. The engine reports either a derived rule or a stated assumption; it never fits.

Beyond these: the same for the momentum-memory clock (how β should move with B, D at the edge of stability), and the joint width–duration question (does μP's width scaling of S interact with the stability ceiling?).

# Width exponent of the weight–update correlation at the weight-decay equilibrium

This is a research question. Please give complete proofs or explicit counterexamples where you can. Label each part
PROVED, REFUTED (with the counterexample), or OPEN (with what you could show and what you conjecture, marked as such).
State every extra hypothesis you need. A clean answer in a restricted but non-trivial model is valuable; say exactly
which model.

## Setting

**Coupled weight decay.** A weight matrix W ∈ ℝ^{n_o × n_i} is trained by W_{t+1} = a W_t − η u_t, a = 1 − ηλ, where
u_t is the optimizer's update direction (normalised as below) and λ the decay. Define the step size U_t = ‖u_t‖_F, the
correlation

  c_t = ⟨W_t, u_t⟩ / (‖W_t‖_F ‖u_t‖_F),

and the engine's equilibrium reading: the decay is chosen so that the stationary radius r = lim ‖W_t‖_F equals the
weight's own scale (its init radius r_0 = ‖W_0‖_F, or for a zero-initialised weight one update's scale), computed
**assuming c_t = 0** and a stationary step.

**Derived parameterisation (the regime that matters).** Width n → ∞ with n_i, n_o ∝ n; a hidden matrix has init
entries N(0, 1/n) (so r_0 ≍ √n), its update has entries of order 1/n after the learning rate (μP-type with Adam: the
sign-like direction u_t has entries ±O(1), η ≍ 1/n, so ηU_t ≍ 1); a step-to-radius ratio ηU/r_0 ≍ n^{−1/2}. With
c_t = 0 the stationary radius solves (1 − a²) r² = η²U²K (K the update's temporal coherence, below), so the derived
decay is ηλ ≍ (ηU/r_0)² ≍ 1/n: the equilibrium is reached after ≍ n steps, by which time W_0 has decayed away and W_t
is made of past updates.

**Correlated steps.** With ⟨u_i, u_j⟩ = U² ρ_{|i−j|} stationary, K_a = 1 + 2 Σ_{d≥1} a^d ρ_d.

## Given results (you may use them)

- **Equilibrium identities (Lean-backed claim `weight_decay_equilibrium`).** (a) If ⟨W_t, u_t⟩ = 0 at every step and
  U constant, then exactly ‖W_t‖² − r*² = a^{2t}(‖W_0‖² − r*²), r*² = η²U²/(1 − a²), for 0 < ηλ < 2. (b) For ηU < r_0,
  λ = (1 − √(1 − x))/η, x = (ηU/r_0)², gives radius r_0 and x/2 ≤ ηλ ≤ x. (c) On a fixed-radius sphere coupled decay
  only rescales the learning rate. (d) With ⟨W_0, u_j⟩ = 0 and a stationary Toeplitz Gram,
  ‖W_t‖² = a^{2t}‖W_0‖² + η²U² Σ_{p,q<t} a^{p+q} ρ_{|p−q|} → η²U² K_a/(1 − a²). Orthogonality is exact for the current
  gradient of a scale-invariant weight (a weight followed by a normalisation) under a momentum-free linear step.
- **Correlation with nonzero c (elementary).** If c_t ≡ c and U_t ≡ U, the stationary radius solves
  (1 − a²) r² + 2aηU c r − η²U² = 0. So the engine's rule keeps its exponent iff |c| = O(√(1 − a²)) = O(√(ηλ)), i.e.
  iff |c| = O(ηU/r) = O(n^{−1/2}) in the derived parameterisation; |c| ≫ n^{−1/2} makes the c-term dominate and moves
  the radius exponent (c > 0: smaller radius than derived; c < 0: larger).
- **Hölder bound.** For an update of rank ≤ k, |⟨W, u⟩| ≤ ‖P_u W‖_F ‖u‖_F, P_u the projection onto u's row space;
  for W generic relative to that subspace this gives |c| ≲ √(k/n_i), the critical exponent 1/2 again for k = O(1).
- **At initialisation (Tensor Programs, Ż terms).** ⟨W_0, g xᵀ⟩ = gᵀ W_0 x is a coherent sum of order n · E[Z_g Z_z]
  where z = W_0 x: at step 0, c_0 ≍ n^{−1/2} generically (nonzero when the backward signal correlates with the layer's
  own output, e.g. through an activation derivative).

## Questions

Let γ be the exponent in |c_t| ≍ n^{−γ} at stationarity (t ≫ 1/(ηλ)), for the parameterisation above.

1. **Solvable model.** In at least one non-trivial model, compute γ (or c_t's limit law): e.g. (i) a two-layer
   network in the μP limit trained by SGD or sign descent on a teacher with label noise, hidden matrix W with decoupled
   or coupled decay at ηλ ≍ 1/n, inputs Gaussian; or (ii) a linear model W ↦ ½ E‖(W − W*)x‖² + noise, with W* of rank
   O(1) and norm comparable to r_0, sign or Adam-like updates. Say whether the persistent ("signal") component of the
   gradient makes ρ_d decay or stay of order (signal fraction)² over the n-step decay horizon, and therefore whether
   K_a grows with n.

2. **Generic exponent.** Prove γ ≥ 1/2 (rule exponent-correct) under hypotheses you state, or give a model with
   γ < 1/2 (REFUTED). In particular decide the scale-invariant case (W followed by a normalisation, so c_t = 0 for the
   raw gradient) with momentum β1 fixed: is the correlation introduced by momentum ≍ n^{−1/2} or larger?

3. **Signal accumulation.** If W* has a component the gradient keeps pushing toward, W_t at equilibrium contains
   ≍ (ηλ)^{−1} aligned updates. Show whether ⟨W_t, u_t⟩ then scales like ‖W_t‖ U (|c| = Θ(1) on that component)
   multiplied by the signal's share of u_t, and compute that share's width exponent in model (i) or (ii).

4. **What each answer changes (state as consequences).** (a) γ ≥ 1/2 with a computable constant: the decay rule keeps
   its exponent and the constant changes by the root of the quadratic above (give it). (b) γ < 1/2 with c > 0: the
   derived ηλ overstates the decay; give the corrected exponent of λ that restores r = r_0 (from the quadratic, solving
   for λ at given c(n)). (c) γ < 1/2 with c < 0: the derived decay cannot hold the radius; give the corrected exponent.
   (d) A sign-indefinite or non-stationary c_t: say what quantity replaces c in the equilibrium (a time average? its
   positive part?).

## What it discharges

- **Engine assumption** (`tensor_engine/assumptions.py`): `DECAY_EQUILIBRIUM` ("decay equilibrium": ⟨W_t, u_t⟩ = 0, or
  ⟨W_0, u_j⟩ = 0 with a stationary update Gram, and a stationary step). A proof of γ ≥ 1/2 in a stated class moves it
  to Proved for that class (the engine then states only the class membership); a refutation changes the decay rule's
  exponent as in 4, a finding to record. The triage's derived subcase (a scale-invariant weight under a momentum-free
  linear step, c ≡ 0) is the base case.
- **Shipped rule / claim tied:** `weight_decay_equilibrium` (read by `calculus.Optimizer.weight_decay` and
  `step_correlation.decay_correlation_factor`: wd = 2·ratio − lr, ratio = step/radius) and the SDE decay rule
  `sde_weight_decay` on the batch and duration axes.
- **Reach:** decay equilibrium 181 models. Uses P45 for the stationary step size of Adam-family updates along clocks.

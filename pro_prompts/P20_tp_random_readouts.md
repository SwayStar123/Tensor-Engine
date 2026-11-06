I need a Tensor Programs master theorem for programs in which a few non-averaged scalar readouts of wide vectors feed back into the wide computation. It decides whether hyperparameter transfer in width holds for architectures whose routing or mixing is computed from the stream (hyper-connection mixers, gates, routers). It will be formalised in Lean 4 + Mathlib.

Give the complete end-goal result with full proofs. Label every claim **proved**, **heuristic** or **numerical**, and use named lemmas with explicit hypotheses. If the target is false, give the counterexample and the strongest true replacement.

## Setting
A NETSOR⊤-style program in width d → ∞:
- Gaussian initial vectors and matrices with N(0, σ²/d) entries.
- MatMul, coordinatewise pseudo-Lipschitz nonlinearities, and averaged scalars (1/d)Σ_i φ(x_i, …), which concentrate to deterministic limits.

Add a new operation: a **readout** z = d^{−1/2} Σ_i u_i x_i, where u is a vector of the program and x a vector of the program.
- At initialisation with u Gaussian and independent of x, z is Θ(1) and does **not** concentrate: in the limit it is Gaussian with variance lim (1/d) Σ x_i² σ_u².
- A program has finitely many readouts z_1..z_R, possibly across finitely many inputs (tokens). Later operations may use them as scalar parameters: coordinatewise nonlinearities ψ(x_i; z_1..z_R), continuous (or locally Lipschitz) in z, and scalar multipliers.
- Example (hyper-connections): n parallel streams X_1..X_n ∈ ℝ^d with n fixed. A block reads z = mat(d^{−1/2} φᵀ RMSNorm(vec X)) ∈ ℝ^{n×n} and forms M = S(α z + b), with S a smooth map into nearly doubly stochastic matrices. It then updates X'_k = Σ_j M_jk X_j + c_k F(Σ_j a_j X_j), where F is a wide block and a, c come from similar readouts.

Training: a fixed number t of SGD or Adam steps on a loss computed from the program, in a maximal-update parametrisation. The readout vector u is trained too: with lr exponent chosen so its update moves z by Θ(1), u's update is correlated with x, so the updated readout has an LLN part plus the CLT part.

## Take as given
- The standard NETSOR⊤ master theorem (Yang), with pseudo-Lipschitz nonlinearities, including its version for training under abc-parametrisations (Tensor Programs IV / V): averaged scalars converge almost surely to deterministic limits.
- Fixed training time t and fixed program size; the width d is the only axis that grows.

## Target
1. **Master theorem with random readouts.**
   - The joint law of (z_1..z_R) converges.
   - Conditionally on the readouts, every averaged scalar converges, and the limit is a measurable, continuous function of the limiting readouts.
   - So the program's outputs converge in law to an explicit random limit, at initialisation and after t steps.
   - State the conditioning precisely. Readouts depend on the same Gaussian matrices as the rest of the program, so say how the Gaussian conditioning, or a fresh-u argument, goes through.
2. **What changes after training.**
   - After a step, z = d^{−1/2}(u + Δu)ᵀx splits into a Gaussian CLT part and a deterministic LLN part (from Δu's correlation with x).
   - Give the limit of this split.
   - Say which exponent of Δu makes the LLN part Θ(1): is it the same "fan-in" rule as a μP output layer?
3. **Transfer consequence.** For every fixed hyperparameter value, the training loss after t steps converges in law (and in expectation, under a moment bound you state) to a width-independent limit, uniformly on compact hyperparameter sets. Say whether the limit is deterministic or random, and whether its mean is continuous in the hyperparameters.
4. **Failure modes.** When does a readout break the theorem? For example:
   - ψ discontinuous in z (top-k, argmax);
   - a readout whose variance vanishes or blows up;
   - readouts that feed back into the vector u they are read with.
   For each, give the theorem's hypothesis that excludes it.

Beyond these: rates (an explicit d^{−1/2}-type bound on the distance to the limit law), and the joint limit when the number of readouts grows with d.

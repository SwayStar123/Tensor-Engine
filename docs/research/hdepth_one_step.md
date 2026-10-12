# HDEPTH after one gradient step (external unverified argument, 2026-10-12)

Unverified transcription of a gpt-6-astra-pro result (its proofs are not in the repo); numbers are the source's.

## Model and correspondence

A pre-norm residual MLP stack like `PNNet`: RMS norm without gain (eps ≥ 0 inside), untied Gaussian blocks
x_{l+1} = x_l + c B_l φ(A_l N(x_l)), c = c0 L^−½, m/n → ρ, fixed nonzero input, Gaussian embedding (coordinate
variance q0 > 0), readout V/n with fixed output dimension, loss gradient bounded, continuous at 0, ∇ℓ(0) ≠ 0;
tanh or ReLU; one SGD step (μP rates) or one first-step Adam step (ε_n = c e/n, e ≥ 0, sign included). It differs
from `prenorm_adam_trained_alpha_half` (ReLU, Adam histories, channel decomposition at a hybrid base point) in being
a width-first limit of one executed step, and in the quantity bounded: only the initial-weight part of the
propagated change, P_l = c B_l^0 [φ(A_l^0 N(x_l^1)) − φ(A_l^0 N(x_l^0))]. The source assigns every own-weight
effect, including the grown-weight part of the engine's dB_l,P (k_B G_B,l dh_l, propagation through A_l's update), to
the own term, so the engine's HDEPTH is not covered.

## Result

- **Initial-weight part.** The width-limit Gram Γ^L of the P_l satisfies, for every j ≤ L,
  Σ_{i,k<j} Γ_ik ≤ (1 + (j − 1)c²/(q0 + ε)) Σ_{i<j} Γ_ii, so the ratio is at most 1 + c0²/(q0 + ε) uniformly in L;
  cross-depth correlations are O(1/L), not zero.
- **How.** Each Gaussian block is conditioned on the adaptive forward/backward transcript; each P_l splits into a
  fresh term (independent across untied blocks) and a drift along the initial backward process, whose relative
  correlation is O(1/L). Gradient dependence on later blocks is kept, not assumed away.
- **Trained HORTH is false** (both arguments after the step; explicit SGD and sign-Adam examples); the source bounds
  it by O(1/L) in the stream energy. The engine's HORTH is an initialisation hypothesis and is not affected.
- **Checks (source):** κ ≈ 1.20 at L = 16, n = 512 (48 seeds; quadrature 1.195); joint ray n = m = L ≤ 128:
  1.14–1.23; three steps at n = L = 64: 0.98 (SGD), 0.95 (Adam), empirical only.

## Open

- The grown-weight part of dB_l,P, hence the engine's HDEPTH, even at one step.
- The joint ray L ≍ n (fixed-depth convergence constants are not uniform in L) and two or more steps.
- Verification of the argument; a Lean version would need the Gaussian-conditioning width limit.

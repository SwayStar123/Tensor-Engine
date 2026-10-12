# HDEPTH after one gradient step (external unverified argument, 2026-10-12)

Unverified transcription of a gpt-6-astra-pro result (its proofs are not in the repo); numbers are the source's.

## Model and correspondence

A pre-norm residual MLP stack like `PNNet`: RMS norm without gain (eps ≥ 0 inside), untied Gaussian blocks
x_{l+1} = x_l + c B_l φ(A_l N(x_l)), c = c0 L^−½, m/n → ρ, fixed nonzero input, Gaussian embedding (coordinate
variance q0 > 0), readout V/n with fixed output dimension, loss gradient bounded, continuous at 0, ∇ℓ(0) ≠ 0;
tanh or ReLU; one SGD step (μP rates) or one first-step Adam step (ε_n = c e/n, e ≥ 0, sign included). It differs
from `prenorm_adam_trained_alpha_half` (ReLU, Adam histories, channel decomposition at a hybrid base point) in being
a width-first limit of one executed step, and in the quantity bounded: only the initial-weight part of the
propagated change, P_l = c B_l^0 [φ(A_l^0 N(x_l^1)) − φ(A_l^0 N(x_l^0))]; the follow-up below covers an executed-network
analogue containing the grown-A and grown-B pieces; transfer to the engine's dB_l,P remains open.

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

## Follow-up: the full trained-weight channel (same source, unverified)

- **Source claims (full channel):** for the executed-network analogue of the engine's propagated channel,
  c B_l^1 [φ(A_l^1 u_l^1) − φ(A_l^1 u_l^0)] (grown-A and grown-B parts included; not reconciled with the hybrid
  base point and event truncation of `prenorm_adam_trained_alpha_half`), same model plus a positive embedding learning
  rate, width first, one SGD or first-step Adam step (sign included), tanh or ReLU: the width-limit Gram ratio is at
  most 1 + c0² R*² uniformly in L, with an explicit R* that depends on the learning-rate multipliers and does not blow
  up as ε → 0. The source attributes it to a fresh / drift decomposition; proof not checked.
- **Source claims (grown pieces):** an untied genuine-SGD witness (tanh, small c0) where the grown-B piece alone has
  κ = Θ(L); its amplitude is O(c²), so the full channel still has a depth-uniform
  Gram-ratio bound in the claimed width-first limit. Source reports full κ ≈ 1.01–1.09 and
  grown-only 12–53 (n = L ≤ 128), and full κ ≈ 8.8 at base SGD rate 5, L = 64.
- **Source claims (fixed unscaled Adam ε):** raw hidden changes are O(1/n); the n²-rescaled channel has an
  infinitesimal-SGD limit with the rate-free bound.
- **Source reports (two steps):** κ 0.86–1.39 at n = L ≤ 128; for SGD it claims stream coordinates and adjoints stay
  jointly Gaussian and gives the second terminal adjoint's Gram.

## Open
- Two or more steps: a depth-uniform relative drift bound through the second backward sweep (would give
  κ ≤ 4(1 + c0 K)²).
- The joint ray L ≍ n: a depth-independent weak-Gram estimate |Γ^n − Γ^∞|_ik ≤ (C/n) sqrt(Γ_ii Γ_kk).
- Transfer from the width-limit analogue to the engine's finite-width, event-truncated HDEPTH.
- Verification of the argument; a Lean version would need the Gaussian-conditioning width limit.

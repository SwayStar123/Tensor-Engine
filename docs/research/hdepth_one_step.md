# HDEPTH after one gradient step (external unverified argument, 2026-10-12)

Unverified transcription of a gpt-6-astra-pro result (its proofs are not in the repo); numbers are the source's.

## Model and correspondence

A pre-norm residual MLP stack like `PNNet`: RMS norm without gain (eps ≥ 0 inside), untied Gaussian blocks
x_{l+1} = x_l + c B_l φ(A_l N(x_l)), c = c0 L^−½, m/n → ρ, fixed nonzero input, Gaussian embedding (coordinate
variance q0 > 0), readout V/n with fixed output dimension, loss gradient bounded, continuous at 0, ∇ℓ(0) ≠ 0;
tanh or ReLU; one SGD step (μP rates) or one first-step Adam step (ε_n = c e/n, e ≥ 0, sign included). It differs
from `prenorm_adam_trained_alpha_half` (ReLU, Adam histories, channel decomposition at a hybrid base point) in being
a width-first limit of one executed step, and in the quantity bounded: only the initial-weight part of the
propagated change, P_l = c B_l^0 [φ(A_l^0 N(x_l^1)) − φ(A_l^0 N(x_l^0))]; the follow-up below covers the engine's full
dB_l,P.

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

- **Full channel.** For the engine's dB_l,P = c B_l^1 [φ(A_l^1 u_l^1) − φ(A_l^1 u_l^0)] (grown-A and grown-B parts
  included, nothing reassigned to the own channel), same model plus a positive embedding learning rate: width first,
  one SGD or first-step Adam step (sign included), tanh or ReLU, κ ≤ 1 + c0² R*² uniformly in L, with an explicit
  R* that depends on the learning-rate multipliers (no longer the rate-free 1 + c0²/(q0 + ε)) and does not blow up as
  ε → 0. Key steps: each dB_l,P = c(M_l + D_l(Z_{l+1})), M_l fresh and independent across blocks with E M_l² ≥ v* > 0
  uniformly in depth, and the drift ‖D_l‖ ≤ c R* ‖M_l‖.
- **Grown pieces can be coherent.** An untied genuine-SGD witness (tanh, small c0) has κ = Θ(L) for the grown-B piece
  alone; its amplitude is O(c²), so the full channel keeps κ = O(1). Depth-uniform incoherence holds for the whole
  propagated channel, not for each grown piece. Measured: full κ ≈ 1.01–1.09, grown-only 12–53 (n = L ≤ 128); a large
  base rate (SGD 5) gives full κ ≈ 8.8 at L = 64, so the constant is rate dependent.
- **Fixed unscaled Adam ε:** raw hidden changes are O(1/n); the n²-rescaled channel is an infinitesimal-SGD limit
  with the rate-free bound (tangent rates λ/ε).
- **Two steps:** for SGD at fixed depth and steps, stream coordinates and adjoints stay jointly Gaussian; the second
  terminal adjoint has an exact cross-history Gram and a depth-uniform bound. Measured κ 0.86–1.39 (n = L ≤ 128).
  Missing: a depth-uniform relative drift bound through the second backward sweep (then κ ≤ 4(1 + c0 K)²).
- **Joint ray:** a sufficient weak-Gram estimate |Γ^n − Γ^∞|_ik ≤ (C/n) sqrt(Γ_ii Γ_kk) with C depth independent
  would give κ_n ≤ (κ_∞ + C j/n)/(1 − C/n); not proved.

## Open
- Two or more steps (the relative drift bound above) and the joint ray L ≍ n (the weak-Gram estimate).
- Verification of the argument; a Lean version would need the Gaussian-conditioning width limit.

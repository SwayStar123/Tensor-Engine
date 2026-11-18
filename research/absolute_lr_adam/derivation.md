# (R) Adam's bounded, state-carrying response

Per coordinate j, the minibatch gradient at step t is g_t = μ(d_t) + ξ_t, E ξ_t = 0, Var ξ_t = s²(d_t). Adam keeps
m_t = (1−β₁) Σ_k β₁^k g_{t−k} and v_t = (1−β₂) Σ_k β₂^k g²_{t−k} and steps by lr · m̂/√v̂.

**Stationary response (heuristic: slow mean, Gaussian noise, v's fluctuation neglected).** If μ moves slowly on
v's memory 1/(1−β₂) = 20 steps, then
- v_t → E g² = μ² + s² (relative fluctuation √(2(1−β₂)/(1+β₂)) ≈ 0.23 at μ = 0),
- m_t = μ + noise of variance s²(1−β₁)/(1+β₁) ≈ 0.053 s²,

so

  u ≡ E[m/√v] ≈ μ / √(μ² + s²).                                                                       (R)

- **Low SNR (|μ| ≪ s):** u ≈ μ/s, linear with P = 1/s. At init this is the referee's frozen P₀ = 1/√v₀, since
  v₀ = μ₀² + s₀² ≈ s₀² wherever |μ₀| ≪ s₀.
- **High SNR:** u → sign μ, so |u| < 1. A coordinate driven far from equilibrium takes sign steps of size lr.
- **State-carrying:** μ² is the *current* mean gradient. A mode the linear response makes unstable grows |μ| and
  saturates. The frozen-P₀ model's exponential divergence becomes a bounded oscillation of amplitude ~lr per
  coordinate. This is the mechanism that removes F2's stiff q/k and rare-embedding modes. The *linear* operator at init
  is unchanged (its λ_max is still F2's), so the edge 38/λ_max is no longer a divergence edge.
- **Transient bound (proved, Cauchy–Schwarz):** for β₁² < β₂ and any gradient sequence,
  |m|/√v ≤ (1−β₁)/√((1−β₂)(1−β₁²/β₂)), which is **1.165** at (0.9, 0.95) before bias correction.
  - The figure lr/√(1−β₂) (4.47 lr) is the β₁ = 0 single-step bound.
  - At β₁ = 0.9 the first step after a silent stretch is (1−β₁)/√(1−β₂) = 0.447 lr.
  - (R)'s stationary bound 1 sits between the two.

**What the implementation freezes** (`run.py`, kind F2B):
- s² is the minibatch-noise variance at init, from 128 batches of 16 (state-dependent noise, issue 2, is neglected).
- μ is estimated by the bias-corrected momentum m̂ (its extra variance 0.053 s² in the denominator is neglected).
- Coordinates with zero variance at init get their tensor's median variance: 256 coordinates, the input-embedding rows
  of characters not sampled in 128 batches. In (R), a zero s² would make any later hit a permanent sign step.
- Everything else matches F1: frozen features, true CE, minibatch gradients, momentum, schedule, decoupled decay.

**Logit-space closure.** (R) is coordinatewise, so it does not close on logits. Its per-tensor coarsening does:

  u_g = (m̂_g/s_g) / √(1 + mean_g (m̂/s)²).

This needs only two kernels per tensor on the pilot logits, K_g = J_g diag(1/s_g) J_gᵀ and K̃_g = J_g diag(1/s_g²) J_gᵀ.
- Momentum is exact in logit space: m_g = J_gᵀ ρ, with ρ the EMA of the logit residual.
- Weight decay is exact: f ← f − η wd (Jθ₀ + f − f₀).
- The parameters are rebuilt once at the end for the held-out read-out: d = −a θ₀ − P J_gᵀ z_g.
- `logit_ode.py` implements this. It reproduces its parameter-space twin PG1 to 5 significant digits
  (`logs/lk1_check.txt`, `logs/pg1_check.txt`).

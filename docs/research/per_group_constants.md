# Per-group O(1) learning-rate constants (external analysis, 2026-10-12)

Source: a gpt-6-astra-pro run on "what sets the per-group base constants, and is one scalar left after the
parameterization?" Fixed-feature / quadratic models only (not the feature-learning μP limit); the transformer
measurements (vector +1.1 vs predicted −2.7 octaves, readout, W_v/W_o/W_k, Muon/HyperP factors) are not explained.

## Results

- **Not universal.** Two coordinates, noiseless, Adam's first direction (1,1), targets (a,b): any fixed rate ratio
  (s1,s2) leaves loss (s2 a − s1 b)²/(2(s1² + s2²)) that no scalar removes. Optimal relative constants are task
  statistics; with a degenerate loss (θ1 + θ2 − y)² they are not even identifiable.
- **The statistic is the residual-weighted spectrum** μ = ½ Σ_i λ_i A_i δ_{λ_i} (task error per curvature mode), not
  the Hessian spectrum, gradient RMS or token frequencies. Exact risk for an additive-noise quadratic with fixed
  preconditioner: R_T(c) = ∫(1 − cλ)^{2T} dμ + (c/B) ∫ (1 − (1 − cλ)^{2T})/(2 − cλ) dν. No fixed finite set of
  moments works for every horizon; for first-step Adam no fixed set of noise moments suffices (sign thresholds).
- **Horizon exponents are data dependent.** With μ([0,x]) ~ M x^α: c*_T ~ (αCB/D)^{1/(α+1)} T^{−α/(α+1)}, so group
  ratios drift as T^{p_h − p_g}; at a fixed token budget the batch factor is common to all groups.
- **Embeddings:** with Zipf frequencies p_j ~ j^{−ζ} and residual A_j ~ j^{−r}, α = (ζ + r − 1)/ζ; the frequency law
  alone does not fix the constant. Tuning-free per-token estimator: rate B/n_j (n_j the token's exposure count).
- **Tracking mechanism** (candidate for large vector / readout constants): a group whose conditional optimum moves
  (Δθ_g* = −H_gg^{-1} H_{g,−g} Δθ_{−g}) wants gain √(q/r) instead of log T / T. Toy numbers (q/r = 0.01, T = 488)
  give 3.6 octaves; confirmed in genuine Adam simulations (ratio 10–20 at T = 512, shared-rate loss penalty ~25%).
  Not shown to be the transformer's mechanism.
- **A shared adaptive schedule can still be optimal:** curvature-normalised θ ← θ − ĝ/(λ_g (t+1)) is minimax for
  Gaussian location in every group at once, although the groups' best constant rates differ. An lr-free method
  should estimate per-group geometry, not recover the best constant-rate vector.

## Consequence for this project

Exponents (the engine's job) and constants (task statistics) separate cleanly; the engine's scope is unchanged. The
lr-free hypothesis is restated in `CLAUDE.md`; the decisive test is todo P1 "Tracking test for the vector constants".

## Follow-up: feature learning, endogenous tracking, a guarantee (astra-pro, 2026-10-12)

Unverified transcription of the source's statements (its proofs are not in the repo); numbers are the source's.

- **Width transfer of constants.** Two-layer mean-field (μP) net, all groups trained (hidden, gain, bias, readout),
  finite support, fixed horizon T, SGD or Adam with ε ∝ 1/n kept in the particle state: finite-width and limit
  particles couple at O(1/n) in mean square, and the terminal risk converges uniformly over a compact set of constant
  vectors: δ_n := sup_c |R_n(c) − R_∞(c)| = O(C_T √(log n / n)), R_n the init-averaged expected terminal risk. So
  the width-n argmin is 2δ_n + 2δ_N suboptimal at width N. Constants transfer because the whole finite-horizon risk curve converges, not because a few statistics do.
  C_T can grow exponentially in T (no duration transfer); the init-averaged optimum moves O(1/n), a seed's O(n^−½).
  Standard mean-field coupling, stated for this setting; no depth, residual or attention.
- **Marginal q/r is not enough.** Endogenous tracking (the conditional optimum moved by the other groups' own
  updates) has a drift and a covariance with the group's own noise. Given the current error e (fixed),
  e⁺ = (1 − a)e + aξ − Δ with ξ centred, r = Var ξ, d = EΔ, q = Var Δ, c = Cov(ξ, Δ); the unconstrained minimiser of
  E(e⁺)² is a = (e² − ed + c)/(e² + r). At e = d = 0, Δ = ξ and Δ = −ξ both have q = r, but argmin_{a ≥ 0} is 1 and
  the boundary 0. In a two-step model (hidden/readout rate tied, primary-target noise of s.d. σ, bias weight κ in the
  loss, κ > 0 fixed), as σ → ∞ the optimal hidden/readout rate is ~1/((2 + κ)σ²) while the bias gain → 1: a
  curvature-normalised separation ∝ σ².
- **Degenerate optima.** With the w/a rates untied, the optimum freezes one factor (η_a = 0) at every tested σ. A
  unique positive constant vector cannot be assumed (compare todo "nondegeneracy").
- **A tuning-free guarantee, narrow model.** Gaussian location (Y_t = μ + ε_t, p ≥ 3, unknown σ²) realized by a
  feature-learning net whose readout is transported (a solved by its Gram inverse so that F_t equals a positive-part
  James–Stein estimate exactly, cancelling the realized feature drift): anytime expected risk ≤ the best
  rotation-equivariant constant-rate rule + (2 − 2/p + O(1/T)) σ²/T. Excludes coordinatewise Adam; the readout alone
  can express the target, so the net plays no statistical role.

Duration and batch (second follow-up, same source): see findings 2026-10-12. Under the SDE factors the rescaled force
√D·G diverges at a fixed task where G ≠ 0 (frozen-denominator scalar counterexample: fixed base rates have no
terminal-risk limit, the optimum falls as D^−½; Complete(d)P's ε ∝ √(D/B) instead gives an ε-dominated, momentum-SGD
limit). After a further D^−½ the dynamics and risk converge uniformly on a compact constant domain (error
O(B/D + 1/D)), but an optimizer can leave that domain: a two-mode group's corrected optimum diverges while a one-mode
group's converges. Batch transfer depends on each group's signal-to-noise B G_g²/Σ_gg (an exact two-step example
breaks a common batch ratio). With
long momentum the tracking statistic is the filtered response and lagged cross-covariance of the target motion,
not fresh q/r (fresh q is O(h³)); in the two-layer model a bias/hidden ratio ≈ 112 survives as both constants vanish.

Consequence: for this two-layer finite-support model, minimizers over a compact constant set transfer in init-averaged
terminal risk at fixed T; nothing here covers seedwise, duration, depth, residual or attention transfer. Drift and its
covariance with own noise can change a group's best gain, so an lr-free method should estimate them; whether
covariance-aware adaptation or transport closes the gap in feature-learning nets is untested (transport is proved only
in the Gaussian-location construction).

## Online constants by causal quadratic replay (external, gpt-pro 2026-10-15, unverified)
External, unverified (gpt-pro 2026-10-15; raw text `external/2026-10-15f:staged/results/qE_lr_free_constants.txt`). The source also wrote
`quadratic_constant_checks.py` (not in the repo). Not a cheap optimizer: it needs virtual states and a joint candidate grid.

**Proved by the source (additive-noise quadratics $f=(x-m_t)^\top H(x-m_t)/2$, $x^+=x-s_tD(c)g$, moving optimum
$m_{t+1}=m_t+d_t+\zeta_t$, $\mathrm{Cov}(\xi,\zeta)$ arbitrary).**
- Innovation covariance $W(A)=A\Sigma A^\top+AC^\top+CA^\top+Q$ ($A=s_tD(c)$ is block-diagonal and symmetric): the cross term with $C=\mathrm{Cov}(\zeta,\xi)$ is leading. Endogenous
  tracking is covered: the conditional optimum of group $g$ moves with the other groups' constants ($d_g,Q_g,C_g$ change when
  they do).
- **Regret.** Finite candidate grid of $N$ constant vectors, one virtual trajectory each, replayed with the exact gradient
  $g+H(x^{(j)}-x)$ and an audit loss from an independent audit gradient; exponential weights over blocks of length $\tau$,
  the sampled candidate executed on the physical run. If the common ball has radius $R$, every candidate contracts
  $\|I-sD(c)H\|_H\le1-\gamma$ and audit scores have range $\Lambda$, then
  $\mathbb E\sum f(x_t)-\min_j\mathbb E\sum f(x^{(j)}_t)\le\Lambda\sqrt{T\tau\log N/2}+2R^2T/(\gamma\tau)$, i.e. $O(\gamma^{-1/3}T^{2/3}(\log N)^{1/3})$.
  No independence between motion and noise is needed. A continuous grid adds $TRL_A\delta/\gamma$.
- **Power-law model** (commuting; $\lambda_i=\lambda_0i^{-p}$, $\lambda_ie_i^2/2=Ai^{-q}$, $\beta=(q-1)/p$): $R_T(a)=K(aT)^{-\beta}+Va$, so the
  optimal rate is $\propto T^{-\beta/(\beta+1)}$ with constants fixed by the residual alignment and the noise; $(1\pm\epsilon)$
  errors in $K,V$ keep the risk within $(1+\epsilon)/(1-\epsilon)$. Under a residual-energy envelope the regret is
  dimension-free: $\tilde O(T^{(\beta+1)/(2\beta+1)})$ for $\beta<1$, $\tilde O(T^{2/3})$ for $\beta\ge1$. Not extended to noncommuting coupling.

**Conditional or limiting.**
- Scaling stability needs a joint curvature cap $s_t\lambda_{\max}(D_{\max}^{1/2}\bar HD_{\max}^{1/2})\le1$ (per-group $H_{gg}$ checks are
  insufficient: $\mathbf1\mathbf1^\top+\varepsilon I$) and bounded constants $0<c_-\le c_g\le c_+$ on every axis; an extra needed power
  is a failed scaling certificate. The shared schedule must be broadcast identically to all candidates.
- Estimator hypotheses: two independent audit gradients separate from the update gradient (cross-fitting). One audit
  biases the statistics: $\mathbb Ev^a(g-g^a)^\top=\mathbb Ev\xi^\top-H^{-1}V$ is artificially negative.
- Errors add: score error $\varepsilon_t$ costs $2\sum\varepsilon_t$; a covariance error is amplified by $1/(\gamma(2-\gamma))$; a
  relative-risk guarantee needs relative covariance bounds (near cancellation), otherwise additive.
- Not covered: sign / Adam response is not determined by two moments (Rademacher against sparse three-point noise:
  $\mathbb E\,\mathrm{sign}(\mu+\xi)$ is $0$ against $1-p$), contraction for actual Adam / Muon histories, efficient certified compression
  (joint replay is exponential in the number of groups), unexcited curvature, target jumps, the terminal-risk ratio.

**Refuted or limiting examples (constructed).** One global scalar can be arbitrarily worse than per-group constants (two
groups, ratio $\Theta(\varepsilon^{-1/2})$); dropping $C$ misses exact cancellation ($v=-a_0\xi$ has zero innovation risk at
$a_0$); on-policy statistics need not identify the counterfactual response ($v(a)=(-a+F(a))\xi$).

**Source's own checks (unverified; its script is not here).** Replay discrepancy $2.2\times10^{-16}$; covariance recurrence 0.04909
against Monte Carlo 0.04913; cross-fit $C=-0.5$ gives $-0.49966$ against $-0.70199$ with one audit; $Q=0.25$ gives
0.24827 against naive 0.65274; the global scalar is 500x worse at $\varepsilon=10^{-6}$. Proposed falsification: two scalar
groups, unit Hessians, fixed clock, prescribed $(\xi,v)$ law, joint replay against $C$ deleted against best global scalar
against the exact grid oracle; then 32 to 128 power-law modes with coupling.

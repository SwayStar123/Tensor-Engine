# Diffusion limit of Adam-family filtered optimizers along batch and duration, in every memory class

This is a research problem with a definite target theorem. Please give complete proofs or explicit counterexamples.
Label each part PROVED, REFUTED (with the counterexample), or OPEN (with what you could show and what you conjecture,
marked as such). State every extra hypothesis you need; constants explicit where a part asks for bounds. A part proved
for a stated subclass (e.g. entrywise Adam with e > 0 only) is valuable: say exactly which subclass.

## Setting

**Scales.** A run has D tokens at B tokens per step, so K = D/B steps; put h = B/D = 1/K → 0 (B = B_K ≥ 1 may move
with K in any way). Normalised time is t = kh ∈ [0, 1].

**Gradient oracle.** Parameter θ ∈ ℝ^d, d fixed. At step k the optimizer receives g_k = s(√h F(θ_k) + ξ_k), where

- s = σB^{−1/2} is the per-step noise scale (batch mean of independent per-sample noise);
- F : ℝ^d → ℝ^d is Lipschitz (the normalised force; the mean gradient is A = s√h F ∝ σD^{−1/2}, the "weak force",
  and φ = |F| is the engine's mean-to-noise ratio A/σ at the base point);
- ξ_k = Σ(θ_k)^{1/2} ζ_k with Σ^{1/2} bounded and Lipschitz, Σ ⪰ λ_min I (λ_min > 0, unless a part drops it), and
  ζ_k iid with a law μ_B on ℝ^d: mean 0, covariance I, sup_B E|ζ|⁴ ≤ C₄ < ∞; ζ_k independent of (θ_j, m_j, v_j)_{j≤k}.
  The motivating instance is the batch mean μ_B = law of B^{−1/2} Σ_{b≤B} ζ^{(b)} for a fixed per-sample law μ_1 with
  E|ζ^{(b)}|⁴ < ∞, whose third cumulant is κ₃(μ_1)/√B. Gaussian innovations (μ_B = N(0, I)) are the special case the
  engine's Lean claims use.

**Optimizer (as executed: PyTorch order, zero-initialised EMAs).** Entrywise, coordinate i, step k ≥ 1:

  m_k = β1 m_{k−1} + (1 − β1) g_{k−1},  v_k = β2 v_{k−1} + (1 − β2) g_{k−1}²,
  θ_{k} = (1 − ηλ) θ_{k−1} − η u_k,

with one of the readouts

- **Adam (A):** u_k = (m_k/(1 − β1^k)) / (√(v_k/(1 − β2^k)) + ε), ε = e s (ε co-scaled with the noise, e > 0; e = 0
  as a separate case);
- **sign-like (S), degree 0, no second moment:** u_k = sign(ℓ_k) entrywise (sign 0 = 0), ℓ_k a linear filter of past
  gradients with nonnegative taps: sign descent (ℓ_k = g_{k−1}), signum (ℓ_k = m_k), and Lion, which with its own
  names reads c_t = β1 m_{t−1} + (1 − β1) g_t, θ_t = θ_{t−1} − η_t(sign(c_t) + λθ_{t−1}),
  m_t = β2 m_{t−1} + (1 − β2) g_t
  (docs/papers/lion.md, [L:1124-1131]; β1 is an interpolation weight, β2 the EMA factor);
- **general homogeneous readout (H):** u = Q(f, w) with f a linearly filtered state of grade p_a and w second-moment
  states of grade p_b (Q(λf, w) = λ^{p_a} Q(f, w), Q(f, λ²w) = λ^{p_b} Q(f, w)); A has (p_a, p_b) = (1, −1), S has
  (0, 0).

**Memory classes and clocks.** 1 − β1 = c1 h^{a1}, 1 − β2 = c2 h^{a2}, c1, c2 > 0, with gap orders a ∈ [0, 1]:

- **fixed:** a1 = a2 = 0 (betas fixed numbers in (0, 1); β1 = 0 allowed for A, giving RMSprop-type numerators);
- **hybrid:** a1 = 0, a2 = 1 (fixed first-moment filter, second moment on the B/D clock; A only);
- **slow:** a1 = a2 = 1 (both on the B/D clock; for S on the filter's clock);
- **fast** (between): a gap order in (0, 1) for a filter read by the readout.

The learning rate is η = c h^γ and decoupled decay ηλ = ℓh (ℓ ≥ 0). The engine's rule at the weak force is γ = 1/2
for A in every class, ε ∝ s ∝ B^{−1/2}D^0, per-step decay ηλ ∝ B/D (so λ ∝ (B/D)^{1/2}), and the clocks above; for a
degree-0 readout of a filter of gap order a its centred response law gives γ = (1 + a)/2 (derivation of that law below,
stated, not proved).

**Joint state.** (θ_k, m_k, v_k) (and Lion's m); for the slow class the rescaled M_k = m_k/(s√h), V_k = v_k/s².

## Given results (you may use them)

- **Scale invariance (Lean, `adam_sde_scale_invariance`).** The A step at gradients s(r + ξ) and ε = e s equals the step
  at r + ξ and e: the law of the steps depends on (s, ε, F) only through r = √h F and e. S is invariant
  too. So set s = 1.
- **Centring (Lean, `adam_sde_centring`).** If the innovations are independent across steps and entries, each
  sign-symmetric with E|ξ| < ∞ (laws may differ), then E u_k is odd in r: at r = 0 the offset is exactly 0 for every
  β-schedule and every k.
- **Frozen-parameter horizon increment (Lean, `adam_sde_limit_classes`, `adam_sde_limit_decay`).** For K executed A
  steps with any β1(K) ∈ [0, 1), β2(K) ∈ [b_min, 1) (b_min > 0: every class), θ frozen, iid N(0, 1) innovations,
  r = φ/√K and e > 0, S_K = Σ_t u_t has explicit two-sided bounds E S_K = Θ(φ√K) and Var S_K = Θ(K) for K ≥ φ²
  (constants not growing as e → 0), so η-scaled drift and diffusion are both Θ(1) iff η ∝ K^{−1/2}; the retention
  (1 − ηλ)^K stays in a compact of (0, 1) iff ηλ ∝ 1/K. Θ only, no limit constants, no moving parameter.
- **Linear response (Lean, `adam_sde_ema_linear_response`; Gaussian).** R_t(r) = E u_t satisfies |R_t(r) − J_t r| ≤
  L r² with J_t ≥ 1/(√3 + e) and L uniform in t ≥ 3, every β1, every β2 ≥ b_min.
- **EMA weights (Lean, `sde_filtered_noise`, `sde_filter_partial_sum`).** The bias-corrected EMA weights over k steps
  sum to 1 and their squares sum to Θ(max(1/k, 1 − β)) with constants 1/2 and 2.
- **Beta clock (Lean, `sde_beta_clock`).** 1 − β ≤ −log β ≤ (1 − β)/β; along a clock the rate −log β follows 1 − β.
- **Sign response (Lean, `post_filter_sign_response`).** 2Φ(r/s) − 1 has derivative √(2/π)/s at 0; the two-point
  average (sign(r + s) + sign(r − s))/2 vanishes for |r| < s (zero susceptibility).
- **P45, theorem C0 (companion problem; use its statement as a hypothesis, unverified until answered).** For the
  Cauchy–Schwarz constant S_t(β1, β2) = (Σ_k w_k²/u_k)^{1/2} of the bias-corrected weights, sup over sequences of the
  ε = 0 A step is S_t; along 1 − β1 = h', 1 − β2 = κh' it is bounded uniformly in t and small h' iff κ < 2 (κ in a
  compact of (0, 2)); κ ≥ 2 gives sup_t S_t = ∞ (adversarial spiky histories). In the slow class κ = c2/c1.
- **Paper proofs, unreviewed (docs/research/adam_sde_theorem.md).** v concentrates uniformly over a window of N steps
  iff (1 − β2) log N → 0 (hybrid and slow satisfy it, fixed never does); for constant betas, J_t → J_∞ and
  Var S_K(0)/K → Γ_∞ ∈ [1/(√3 + e)², 1/e²]; for hybrid and slow J̄_K → 1/(1 + e).
- **Malladi et al. (arXiv 2205.10287, docs/papers/adaptive_sde.md).** For the slow class with c1 = (1 − β1)/η²,
  c2 = (1 − β2)/η², σ0 = ση, ε0 = εη fixed, their Adam (it uses v_k, not v_{k+1}, in the step [prelim:6]) is an order-1
  weak approximation, from a warm start t0 > 0 on, of dθ = −(√γ2/γ1) P⁻¹ m dt, dm = c1(∇f − m)dt + σ0 c1 Σ^{1/2} dW,
  du = c2(diag Σ − u)dt, P = σ0 diag(u)^{1/2} + ε0√γ2 I, γi(t) = 1 − e^{−ci t} [sde:176-203, adam_sde:21-32], under a
  well-behaved oracle (Lipschitz C^∞ ∇f, bounded Lipschitz C^∞ Σ^{1/2}), low skewness |E z^{⊗3}| ≤ K₃/σ and bounded
  moments of every order [prelim:250-299]. Their batch rule: η√κ, 1 − β_i ×κ, ε/√κ [sqrt_scaling:8-10]. They state that
  with fixed betas the dynamics tend to deterministic SignGD [sde:18-26].

## Questions

1. **Slow class (OU limit).** For A with a1 = a2 = 1, γ = 1/2, prove that (θ_{⌊t/h⌋}, M_{⌊t/h⌋}, V_{⌊t/h⌋}) converges
   in law in D([0, 1]) to the solution of

     dθ = −c (γ1(t)^{−1} M)/(√(V/γ2(t)) + e) dt − ℓθ dt,  dM = c1(F(θ) − M)dt + c1 Σ(θ)^{1/2} dW,
     dV = c2(diag Σ(θ) − V)dt,  γi(t) = 1 − e^{−ci t}

   (entrywise; correct it if wrong), from a deterministic start, with no warm start (the executed bias correction and
   e > 0; say what changes at e = 0). Use only the fourth-moment hypothesis: decide whether the low-skewness and
   all-moment hypotheses of Malladi et al. are needed for convergence or only for their O(h) rate, and give the rate
   your hypotheses give. Prove the stochastic step bound sup_k E|u_k/√h|^p < ∞ (p ≤ 4) uniformly in h and in e ≥ 0
   (at e > 0, |u| ≤ |m̂|/e is trivial; the content is e → 0) **for every** κ = c2/c1 > 0, contrasting P45's adversarial
   bound (κ < 2 only). Also give the slow S limit (u = sign(M), a
   discontinuous drift: show the limit is well posed and the convergence survives the discontinuity, with γ = 1).

2. **Hybrid class.** For A with a1 = 0, a2 = 1, γ = 1/2: prove convergence of (θ, V) to dθ = −c(F dt + Σ^{1/2}dW)/(√V
   + e) − ℓθ dt (entrywise division), dV = c2(diag Σ − V)dt, the fast m averaging out with DC gain 1 and no correction
   drift (or compute the correction). Is a fast first-moment filter read nonlinearly on a slow second moment (e.g. sign
   or a normalised step after the filter) covered by part 3's averaging instead? Say which.

3. **Fixed class: averaged fast state.** At frozen θ and r = 0 the fast state (m_k, v_k) is a Markov chain driven by iid
   innovations. (a) Prove existence, uniqueness and geometric ergodicity of its stationary law π_θ (β1, β2 < 1),
   Lipschitz in θ in a Wasserstein distance. (b) Define R_θ(r) = E_{π_θ^r} u (stationary law at force r) and the
   long-run covariance Γ(θ) = Σ_{j∈ℤ} Cov_{π_θ}(u_0, u_j). Under differentiability of R at 0 with J(θ) = R'_θ(0), prove
   that with γ = 1/2 the parameter converges to dθ = −c J(θ)F(θ)dt − ℓθ dt + c Γ(θ)^{1/2} dW, the correction drift from
   the moving parameter vanishing (or compute it). (c) Offsets: with sign-symmetric innovations the offset is 0
   (centring). Otherwise R_θ(0) = b_B(θ) ≠ 0 in general, with |b_B| of the order of the third cumulant of μ_B; prove the
   drift stays finite iff b_B = O(√h), and for the batch mean (b_B ∝ κ₃/√B) translate it into B versus √D: the engine
   distinguishes above √D (centred limit), at √D (finite skew drift) and below (diverging drift, refused). (d) Reconcile
   with Malladi et al.'s fixed-beta SignGD statement [sde:18-26] (different noise scaling?).

4. **Fast clocks and the centred response law.** For a filter of gap order a ∈ (0, 1) read by (H): the engine states
   (exponents of h at s = 1, so A = 1/2 and b = 0; b the second-moment state's scale, v the exponent of the filter's
   squared-weight ratio max(Σf²/(Σf)², B/D), γ_f its DC-gain exponent) the filtered state's scale f = b + γ_f + v/2,
   mean response m = A + γ_f + (p_a − 1)f + p_b b, integrated covariance Γ = 2(p_a f + p_b b) − v, matching
   2m − Γ = h, lr = h − m.
   Prove the limit (a diffusion in θ alone, the fast filter averaged) and that law, or correct it. In particular prove
   γ = 1/2 for A and γ = (1 + a)/2 for S (EMA: v = a), and for Lion's argument filter on clocks (p1, p2) the stated
   v = min(2p1, p2) (correct it if wrong). Prove the Mehler sandwich the engine uses for the integrated covariance of a
   nonlinear readout of a Gaussian filtered state with nonnegative taps, ρ_j^{k0}‖J_{k0}T‖² ≤ Cov(T(R_0), T(R_j)) ≤
   ρ_j Var T (k0 the lowest nonzero chaos), and say what replaces it for non-Gaussian innovations.

5. **Susceptibility and where it fails.** (a) For A with e > 0 prove R_θ is C¹ near 0 with J ≻ 0 for every μ_B with
   finite fourth moment (not only Gaussian), with an explicit lower bound. (b) For S, R(r) = E sign(r + X) with X the
   stationary filtered noise: prove R'(0) exists in (0, ∞) iff X's distribution function is differentiable at 0 with
   positive derivative (2p_X(0)), and give the limit drift when it fails: an atom of X at 0 (sign descent with
   Rademacher innovations: zero response for |r| < 1, as above) and singular laws (an EMA of Rademacher innovations is a
   Bernoulli convolution: singular for β1 < 1/2 and for some β1 > 1/2). For each, give the response exponent of R near
   0 and the lr exponent it forces, or show no γ gives a nondegenerate limit. (c) For the batch mean of a lattice
   per-sample law, the innovation ξ = B^{−1/2}Σζ^{(b)} is lattice with spacing ∝ B^{−1/2} while r ∝ √h: find the
   condition on (B, D) under which the Gaussian susceptibility is recovered for sign descent and signum at fixed β1.
   (d) Adam at e = 0: is R differentiable at 0 for every continuous μ_B?

6. **Batch / duration exponents and their uniqueness.** From 1–5 prove: (a) the lr exponent γ is the unique one giving a
   nondegenerate limit (drift and diffusion both Θ(1)) in each case above; (b) the limit depends on e strictly, so
   matching runs forces ε ∝ s ∝ B^{−1/2}, with D-exponent 0 under this model; Complete(d)P scales ε by √(m_D/m_B)
   (docs/papers/complete_d_p.md, [tab:46-50]; a disagreement the engine records): say which hypothesis that reading
   would need; (c) per-step decoupled decay ηλ ∝ B/D; (d) clocks: the limit keeps c2 (resp. c1) iff a2 = 1 (a1 = 1) with
   c fixed; every a2 ∈ (0, 1) gives the same adiabatic limit V = diag Σ(θ) (c2 = ∞); transferring 1 − β by the clock's
   factor or β by the power β^{r'/r} gives the same limit with weak error O(h^{a}) difference; (e) one step's RMS: the
   exponent and constant of E|θ_{k+1} − θ_k + ηλθ_k|² per class (e.g. slow A: h²c² E[M²/(√V + e)²] under the stationary
   OU law of M), and the lifetime displacement of one step's innovation (the derivative of θ_K in ξ_k, truncated at the
   run's end), compared with the engine's readings: step RMS = lr times the readout at the states' RMS, first-moment
   RMS² = mean² + noise × squared-weight sum; step diffusion = lr × response × the filter's lifetime weight (1 for a
   bias-corrected EMA, with at most a log factor for steps inside the first filter memory); (f) off the weak-force
   family (A ≫ s√h, the mean dominating the averaged noise) the slow and hybrid limits become ODEs with lr from the
   drift alone, and the fixed class has no nondegenerate limit: confirm or correct.

7. **Terminal-risk transfer.** For a loss L with polynomial-growth C² derivatives, let R_K(z) = E L(θ_K) at lr
   η = z η0(K), η0 the matched rule. Prove R_K → R_∞ uniformly for z in compacts of (0, ∞) with a rate ε_K, R_∞(z) the
   limit diffusion's terminal risk at multiplier z. The engine's transfer assumption then reduces to a property of the
   limit: R_∞(z) − R_∞(z*) ≥ m (log z/z*)² near its minimiser z*; given that, the tuned optimum's log-distance to the
   rule is O(ε_K^{1/2}). Give ε_K per class and say whether R_∞ has a strict minimiser in a nontrivial example (a noisy
   quadratic with F(θ) = −Hθ).

8. **Exposure (optional).** Parameters of one model may see different effective batches and tokens (MoE experts see
   B·a/N per step), all sharing K steps. Show the joint limit holds blockwise with each block's own s_p and A_p, one
   clock h.

## What it discharges

Reach = models stating the assumption today, of the 195 in the measured baseline. Every family is stated by
`tensor_engine/sde.py` (`schedule`; the names are the `Stated` names, `tools/formalization_map.py` `stated_sites`).

- **iso-horizon training dynamics** (`ISO_HORIZON`, 185): "the normalised force, joint noise covariance and
  second-moment forcing converge on the visited states; relaxation clocks and decay are fixed in normalised time"
  becomes a theorem for the oracle class above (parts 1–3, 6c–d); the assumption narrows to class membership
  (Lipschitz F, bounded Lipschitz Σ^{1/2}, conditionally iid innovations with bounded fourth moment, the weak-force
  family). Its "constant decay horizon is not a final-loss claim" stays.
- **linear step-diffusion response** (`STEP_DIFFUSION_RESPONSE`, 185) and **filtered step RMS** (`FILTERED_RMS`, 179):
  derived from the limit with constants (6e) instead of stated with constants dropped.
- **two-moment dominance** (`TrainingScale.moments`, 185): its corner test is already an exact derivation; only A/σ at
  the base point is data, which no theorem supplies. What a proof discharges is the regime reading: on the weak-force
  family the limit exists for every φ = A/σ and is continuous in it (1–3), so the exponents need no side of 1 there
  and "near A = σ neither regime holds" is no longer a caveat for them; 6f settles the off-family rule. The
  "P_noise/B fixed along the scaled axes (not derived along width and depth)" clause stays.
- **uniform terminal-risk transfer** (`OPTIMUM_TRANSFER`, 185): reduced by 7 to a strict log-quadratic minimum of the
  limit risk, with ε_K from the weak-error rate instead of an assumed small remainder.
- **slow-memory OU limit** (`SLOW_MEMORY_RESPONSE`, 152): proved by 1 for A and S.
- **beta clock kept** (`BETA_CLOCK_KEPT`, 152): a convention whose choice 6d shows is immaterial in the limit (the
  stated "no identity proves either optimal" becomes "both give the same limit, to O(h^a)"); its consequence
  `sde_beta_clock` stays.
- **iid Gaussian innovations, frozen parameter** (`_gaussian_response_assumption`, 146): the moving-parameter joint
  limit it leaves assumed is proved (1–3), and Gaussianity is replaced by bounded fourth moments plus sign symmetry or
  the skew condition of 3c; Gaussian stays only where a constant (J, Γ) is read in closed form.
- **moving-beta step bound** (`MOVING_BETA_STEP_BOUND`, 115): P45 settles the adversarial bound (κ < 2); part 1's L^p
  bound for every κ, uniform as e → 0, shows the stochastic step keeps its exponent under the oracle class, so the
  engine can state the adversarial failure for κ ≥ 2 as a worst case instead of refusing the clock.
- **Zero-reach fixed-memory / hybrid response family** (stated by `schedule` on fixed, hybrid, fast and declared
  configurations, outside the measured models): `FAST_STATE_DIFFUSION_LIMIT` (part 4, beyond p16's noisy quadratic),
  `HYBRID_LIMIT` (part 2), `CENTRED_RESPONSE_LAW` (part 4, proved or corrected), `FIXED_MEMORY_RESPONSE` (part 3a–b),
  `DECLARED_RESPONSE` (part 3b gives the stationary response and integrated covariance a declared clock must supply,
  so the declaration becomes a check), plus `CENTRED_RESPONSE_SUSCEPTIBILITY`, `SIGN_SUSCEPTIBILITY` and
  `NONDEGENERATE_INNOVATIONS` (part 5: where the susceptibility exists, and the refusal where it does not).
- **Shipped claims tied:** `adam_sde_limit_classes`, `adam_sde_limit_decay`, `adam_sde_centring`,
  `adam_sde_ema_linear_response`, `sde_filtered_noise`, `sde_step_diffusion`, `sde_horizon_response`,
  `sde_fixed_mean_response`, `sde_fixed_integrated_covariance`, `sde_beta_clock`; `calculus.ADAM_RESPONSE_SCOPE`'s gaps
  ("the moving-parameter SDE limit", "the beta-clock exponents", "non-Gaussian innovations") are the target.

"""Schedules and lr-free identities (`sde.py`, `torch_optim.py`): the iso-horizon exponent algebra of the
batch / duration rules, the anytime rendering, the momentum random walk, the polynomial averaging weights and
the confinement null spread.

Two groups:

* `sde.py` claims (the `sde_*` and `anytime_*` ones). Their ``terms`` are the linear forms `sde.schedule` and
  `sde.anytime` evaluate (Monomial exponents over the axes batch B and tokens D). Where a rule is bilinear in
  an optimizer parameter (the update's gradient degree e, the damping's degree p) the engine passes the
  product as its own input (``update_gain`` = e * (gradient exponent), ``damped`` = p * (gradient exponent)),
  so that the claim stays a linear form in exponents. The Lean ``scaling`` statements hold for ARBITRARY
  exponent inputs, so any composition of the claims (as `schedule` does) is covered.
* `torch_optim.py` claims (`momentum_walk_*`, `polynomial_average_*`, `confinement_null_spread`). They state the
  closed forms of formulas torch_optim evaluates; they have no engine ``terms`` because torch_optim computes
  the scalar formulas itself (it is not routed through the claims; `tests/test_claims_schedules.py` checks the
  executed functions against the closed forms).

Lean: statements generated into `formal/TensorEngine/Generated/Schedules.lean`; proofs in
`formal/TensorEngine/Proofs/Schedules.lean`."""
from __future__ import annotations

from .core import F, Claim, PROBABILITY

AREA = "Schedules"

# ------------------------------------------------------------------------------------------------ sde.py

SDE_STEPS = Claim(
    name="sde_steps",
    used_by="sde.schedule (steps = D - B: the number of optimizer steps K = D / B for D tokens at B per step)",
    statement=("The number of optimizer steps K for a budget of D training tokens at B tokens per step is "
               "K = D / B (definition of the batch axis). Exponent reading: K = D^1 B^-1."),
    terms=((("tokens", F(1)), ("batch", F(-1))),),
    lean_identity="""
∀ (B D : ℝ), 0 < B → D / B * B = D
""",
    lean_scaling="""
∀ (N b d : ℝ), 0 < N → N ^ d / N ^ b = N ^ ({c0_tokens} * d + {c0_batch} * b)
""",
)

SDE_GRADIENT_NOISE = Claim(
    name="sde_gradient_noise",
    used_by="sde.schedule (sigma = -B/2: the per-step gradient noise is sigma ~ B^-1/2)",
    statement=("Model assumption of the SDE-matching principle: the minibatch gradient is the mean of n = B "
               "per-sample gradients whose noise parts xi_j are independent (as a family), mean zero, with "
               "the same second moment s^2 (each in L^2). Then E[(mean_j xi_j)^2] = s^2 / n exactly, so the "
               "per-step noise scale is sqrt(s^2 / n) = |s| n^(-1/2) (exponent -1/2 in the batch axis). "
               "Correlated samples (e.g. packed documents), non-identical per-sample variance scale across "
               "the compared batch sizes, or finite-population effects break the premise; the engine reads "
               "only the exponent."),
    terms=((("batch", F(-1, 2)),),),
    lean_identity=PROBABILITY + """
  (n : ℕ) (s : ℝ) (ξ : Fin n → Ω → ℝ),
  (∀ j, MemLp (ξ j) 2) →
  iIndepFun ξ →
  (∀ j, ∫ ω, ξ j ω = 0) →
  (∀ j, ∫ ω, (ξ j ω) ^ 2 = s ^ 2) →
  ∫ ω, (((n : ℝ))⁻¹ * ∑ j, ξ j ω) ^ 2 = s ^ 2 / n
""",
    lean_scaling="""
∀ (N s b : ℝ), 0 < N → Real.sqrt (s ^ 2 / N ^ b) = |s| * N ^ ({c0_batch} * b)
""",
)

SDE_NORMALISER = Claim(
    name="sde_normaliser",
    used_by=("sde.schedule (s = noise * (1 - e): the optimizer's normaliser, update = g / s = g^e, where e is "
             "the update's degree in the gradient, `Optimizer.noise_powers`)"),
    statement=("An update of degree e in the gradient size g, update = g^e, is the gradient g divided by the "
               "normaliser s = g / g^e = g^(1 - e): g / (g^1 (g^e)^-1) = g^e (SGD e = 1: s = 1; Adam / sign / "
               "Muon e = 0: s = g; Shampoo^2 e = -1: s = g^2). Exponent reading: with g ~ N^gradient and "
               "g^e ~ N^update_gain (= e * gradient), s ~ N^(gradient - update_gain)."),
    terms=((("gradient", F(1)), ("update_gain", F(-1))),),
    lean_identity="""
∀ (g e : ℝ), 0 < g → g / (g ^ {c0_gradient} * (g ^ e) ^ {c0_update_gain}) = g ^ e
""",
    lean_scaling="""
∀ (N γ u : ℝ), 0 < N → N ^ γ / N ^ u = N ^ ({c0_gradient} * γ + {c0_update_gain} * u)
""",
)

SDE_LEARNING_RATE = Claim(
    name="sde_learning_rate",
    used_by="sde.schedule (lr = -steps/2 - sigma + s: eta = K^-1/2 sigma^-1 s keeps K tau fixed)",
    statement=("Iso-horizon principle, noise regime (exact): a step of learning rate eta and gradient noise "
               "scale sigma, normalised by s, injects variance tau = (eta sigma / s)^2 (sde_injected_variance). "
               "For K steps, positive eta, sigma, s: the total injected variance K tau equals 1 (the base "
               "run's, after normalising to ratios against it) iff eta = K^-1/2 sigma^-1 s. Exponent "
               "reading: lr = -(1/2) steps - sigma + s (any exponents steps, sigma, normaliser: K tau = "
               "N^0). Assumptions of the principle (not of the algebra): the noise is the only thing that "
               "matters over the horizon and every step's noise is injected incoherently."),
    terms=((("steps", F(-1, 2)), ("sigma", F(-1)), ("normaliser", F(1))),),
    lean_identity="""
∀ (K σ s η : ℝ), 0 < K → 0 < σ → 0 < s → 0 < η →
  (K * (η * σ / s) ^ 2 = 1 ↔ η = K ^ {c0_steps} * σ ^ {c0_sigma} * s ^ {c0_normaliser})
""",
    lean_scaling="""
∀ (N k σe se : ℝ), 0 < N →
  N ^ k * (N ^ ({c0_steps} * k + {c0_sigma} * σe + {c0_normaliser} * se) * N ^ σe / N ^ se) ^ 2 = 1
""",
)

SDE_INJECTED_VARIANCE = Claim(
    name="sde_injected_variance",
    used_by="sde.schedule (tau = 2 (lr + sigma - s): the variance injected per step, which sets SDE time)",
    statement=("A step's noise part is eta sigma / s times a unit-variance xi. For K steps with independent, "
               "mean-zero, unit-second-moment xi_k (each in L^2) the total injected variance is exactly "
               "K (eta sigma / s)^2 = K tau. Exponent reading: tau = (eta sigma / s)^2 = "
               "N^(2 lr + 2 sigma - 2 normaliser)."),
    terms=((("lr", F(2)), ("sigma", F(2)), ("normaliser", F(-2))),),
    lean_identity=PROBABILITY + """
  (n : ℕ) (η σ s : ℝ) (ξ : Fin n → Ω → ℝ),
  (∀ k, MemLp (ξ k) 2) →
  iIndepFun ξ →
  (∀ k, ∫ ω, ξ k ω = 0) →
  (∀ k, ∫ ω, (ξ k ω) ^ 2 = 1) →
  ∫ ω, (∑ k, (η * σ / s) * ξ k ω) ^ 2 = n * (η * σ / s) ^ 2
""",
    lean_scaling="""
∀ (N a b c : ℝ), 0 < N →
  (N ^ a * N ^ b / N ^ c) ^ 2 = N ^ ({c0_lr} * a + {c0_sigma} * b + {c0_normaliser} * c)
""",
)

SDE_EPS = Claim(
    name="sde_eps",
    used_by=("sde.schedule (eps = noise * p: the damping eps keeps a fixed ratio to the quantity it is added "
             "to, ~ g^p, p from `Optimizer.noise_powers`)"),
    statement=("Definition of the damping rule: eps = r q with q the damped quantity (Adam's sqrt(v) ~ sigma, "
               "p = 1; Adafactor / Shampoo eigenvalues ~ sigma^2, p = 2) and r the fixed ratio, so eps / q = "
               "r. This identity is definitional; the content is the value of p, which comes from the "
               "optimizer calculus claims (e.g. `adam_damping`). Exponent reading: q = sigma^p ~ "
               "N^(sigma p), with the product p * (gradient exponent) passed as the input ``damped``."),
    terms=((("damped", F(1)),),),
    lean_identity="""
∀ (r σ p : ℝ), 0 < σ → r * σ ^ p / σ ^ p = r
""",
    lean_scaling="""
∀ (N σe p : ℝ), 0 < N → (N ^ σe) ^ p = N ^ ({c0_damped} * (σe * p))
""",
)

SDE_WEIGHT_DECAY = Claim(
    name="sde_weight_decay",
    used_by=("sde.schedule (weight_decay = tau - lr: PyTorch-coupled decay, step -eta * lambda * theta, "
             "fixed per unit SDE time)"),
    statement=("Coupled weight decay shrinks theta by eta lambda per step; per unit SDE time (per unit tau) "
               "that is eta lambda / tau. Holding it fixed (equal to 1 in ratios against the base run) gives "
               "lambda = tau / eta. Exponent reading: wd = tau - lr. Definitional given the principle."),
    terms=((("tau", F(1)), ("lr", F(-1))),),
    lean_identity="""
∀ (τ η : ℝ), 0 < τ → 0 < η → η * (τ ^ {c0_tau} * η ^ {c0_lr}) / τ = 1
""",
    lean_scaling="""
∀ (N t l : ℝ), 0 < N → N ^ l * N ^ ({c0_tau} * t + {c0_lr} * l) / N ^ t = 1
""",
)

SDE_WEIGHT_DECAY_DECOUPLED = Claim(
    name="sde_weight_decay_decoupled",
    used_by=("sde.schedule (weight_decay_decoupled = tau: original AdamW / AdamLH, step -lambda * theta, "
             "fixed per unit SDE time)"),
    statement=("Decoupled weight decay shrinks theta by lambda per step; per unit SDE time that is "
               "lambda / tau. Held fixed (1 in ratios): lambda = tau. Exponent reading: wd = tau. "
               "Definitional given the principle."),
    terms=((("tau", F(1)),),),
    lean_identity="""
∀ (τ : ℝ), 0 < τ → τ ^ {c0_tau} / τ = 1
""",
    lean_scaling="""
∀ (N t : ℝ), 0 < N → N ^ ({c0_tau} * t) / N ^ t = 1
""",
)

SDE_EMA_COMPLEMENT = Claim(
    name="sde_ema_complement",
    used_by=("sde.schedule (one_minus_beta = tau: an EMA's horizon 1 / (1 - beta) steps spans a fixed SDE "
             "time)"),
    statement=("An EMA with coefficient beta in [0, 1) weights the k-th most recent value by (1 - beta) "
               "beta^k: the weights sum to 1 and the mean age is beta / (1 - beta) = 1 / (1 - beta) - 1 steps "
               "(exact; the horizon in steps is 1 / (1 - beta) up to the O(1) offset). The horizon in SDE "
               "time is tau / (1 - beta); fixing it (to 1 in ratios) gives 1 - beta = tau. Exponent reading: "
               "1 - beta = N^(tau)."),
    terms=((("tau", F(1)),),),
    lean_identity="""
∀ (β : ℝ), 0 ≤ β → β < 1 →
  HasSum (fun k : ℕ => (1 - β) * β ^ k) 1 ∧
  HasSum (fun k : ℕ => (k : ℝ) * ((1 - β) * β ^ k)) (β / (1 - β))
""",
    lean_scaling="""
∀ (N t : ℝ), 0 < N → (N ^ ({c0_tau} * t))⁻¹ * N ^ t = 1
""",
)

ANYTIME_RULE = Claim(
    name="anytime_rule",
    used_by=("sde.anytime (factor = (t / t0)^p with p the rule's tokens exponent: a run stopped at t uses "
             "the hyperparameters of a planned run of length t, anchored at the value h(t0))"),
    statement=("The anytime rendering is exactly the planned-length power law h(D) = h* D^p evaluated at "
               "D = t and anchored at t0: h(t) = h(t0) (t / t0)^p = (h(t0) t0^-p) t^p. Exponent reading: the "
               "multiplier of a rule whose tokens exponent is p is (t / t0)^(1 * p). This is a rendering "
               "choice (adiabatic: the iterate relaxes much faster than the schedule changes), not a "
               "derivation; optimal short-horizon schedules are not prefixes of longer ones."),
    terms=((("tokens", F(1)),),),
    lean_identity="""
∀ (h0 t0 t p : ℝ), 0 < t0 → 0 < t → h0 * (t / t0) ^ p = (h0 * t0 ^ (-p)) * t ^ p
""",
    lean_scaling="""
∀ (ρ p : ℝ), 0 < ρ → ρ ^ p = ρ ^ ({c0_tokens} * p)
""",
)

ANYTIME_INJECTED_NOISE = Claim(
    name="anytime_injected_noise",
    used_by=("sde.anytime (audit item 8: the anytime rendering is NOT the iso-horizon invariant; under "
             "lr ~ t^-1/2 the total injected noise grows like log(t / t0))"),
    statement=("With the anytime learning rate eta_s = eta0 (s / t0)^k, k = the learning rate's tokens "
               "exponent (= the 'steps' coefficient of `sde_learning_rate` = -1/2, for every update degree e "
               "in the noise regime), the injected variance per step is eta_s^2 = eta0^2 t0 / s and, for "
               "natural 1 <= t0 <= T: eta0^2 t0 log((T + 1) / t0) <= sum_{s = t0..T} eta_s^2 <= "
               "eta0^2 (1 + t0 log(T / t0)) (exact inequalities from log(1 + 1/s) <= 1/s <= log(s / (s - 1))). "
               "So the sum grows without bound like log(T / t0); at the planned-length iso-horizon rule it "
               "would be fixed. Exponent reading: the summand eta_s^2 has tokens exponent 2 k (= -1, the "
               "borderline between a power law and a logarithm). Units: steps and tokens differ by the "
               "constant factor B, absorbed in t0, T (both measured in steps here)."),
    terms=((("lr", F(2)),),),
    constants=(("lr_tokens", SDE_LEARNING_RATE.coef(0, "steps")),),
    lean_identity="""
∀ (η0 : ℝ) (t0 T : ℕ), 0 < η0 → 1 ≤ t0 → t0 ≤ T →
  η0 ^ 2 * t0 * Real.log (((T : ℝ) + 1) / t0)
      ≤ ∑ s ∈ Finset.Icc t0 T, (η0 * ((s : ℝ) / t0) ^ {k_lr_tokens}) ^ 2 ∧
  ∑ s ∈ Finset.Icc t0 T, (η0 * ((s : ℝ) / t0) ^ {k_lr_tokens}) ^ 2
      ≤ η0 ^ 2 * (1 + t0 * Real.log ((T : ℝ) / t0))
""",
    lean_scaling="""
∀ (ρ α : ℝ), 0 < ρ → (ρ ^ α) ^ 2 = ρ ^ ({c0_lr} * α)
""",
)

GRADIENT_NOISE_SCALE = Claim(
    name="gradient_noise_scale",
    used_by=("sde.regime (the noise / signal regime boundary from a measured batch B and gradient noise scale "
             "B_noise: the noise regime is where the batch-reading term of the denominator max(1, B_noise / B) "
             "dominates, i.e. B < B_noise; sde.TrainingScale.measured builds a TrainingScale from it)"),
    statement=("McCandlish et al. (2018), the quadratic model of one SGD step, proved for the executed step on the "
               "model. ASSUMPTIONS: (i) local quadratic: around theta0 the loss is EXACTLY L(theta) = L0 + G^T "
               "(theta - theta0) + (1/2) (theta - theta0)^T H (theta - theta0) (a Taylor model; real losses "
               "match it only to second order in the step); (ii) SGD: theta1 = theta0 - eps g with the minibatch "
               "gradient g = (1/B) sum_b (G + xi_b), B >= 1 per-sample noises xi_b that are independent (as a "
               "family of R^d-valued variables), mean zero, coordinates in L^2, with the same covariance "
               "E[xi_b xi_b^T] = Sigma (only these moments are used; no Gaussianity, no identical law). "
               "(a) EXACTLY E[L(theta1)] - L(theta0) = -eps |G|^2 + (eps^2 / 2) (G^T H G + tr(H Sigma) / B). "
               "(b) If the curvature along G is positive, G^T H G > 0, and tr(H Sigma) >= 0 (e.g. H positive "
               "semidefinite): the expected change is uniquely minimised over eps at eps* = eps_max / (1 + "
               "B_noise / B), with eps_max = |G|^2 / (G^T H G) and the gradient noise scale B_noise = "
               "tr(H Sigma) / (G^T H G), and its minimum is Delta L* = Delta L_max / (1 + B_noise / B), Delta L_max "
               "= -|G|^4 / (2 G^T H G) (every other eps gives a strictly larger expected loss). "
               "(c) Steps / examples trade-off: (iii) B_noise and the best step's expected progress p_max = "
               "-Delta L_max are constant over the run, and the number of steps is a real number (the continuum "
               "reading McCandlish uses). Then S(B) = Delta / (p_max / (1 + B_noise / B)) steps make expected "
               "progress Delta, E(B) = B S(B) examples; with S_min = Delta / p_max and E_min = B_noise S_min, "
               "exactly (S / S_min - 1)(E / E_min - 1) = 1 for every B > 0, S > S_min and E > E_min, S -> S_min "
               "as B -> infinity and E -> E_min as B -> 0+ (so S_min and E_min are the infima). B_noise varies "
               "during real training (it grows as the loss falls), so (c) holds piecewise at best; the "
               "per-transform (Adam / sign / Muon) version is not claimed. Exponent reading: the denominator "
               "1 + B_noise / B is within a factor 2 of max(1, B_noise / B) = N^max(0, noise_scale - batch); "
               "the regime is NOISE where the batch-reading term dominates (eps* ~ B^1: the SDE rule's SGD "
               "learning rate at fixed tokens, `sde_learning_rate`) and SIGNAL where the constant term does "
               "(eps* ~ B^0: the stability limit), with the boundary at B = B_noise."),
    terms=((), (("noise_scale", F(1)), ("batch", F(-1)))),
    lean_identity="(" + PROBABILITY + """
  (d B : ℕ) (G θ0 : Fin d → ℝ) (H C : Fin d → Fin d → ℝ) (L0 a c T : ℝ) (L : (Fin d → ℝ) → ℝ)
  (ξ : Fin B → Ω → Fin d → ℝ) (g : Ω → Fin d → ℝ),
  0 < B →
  (∀ θ : Fin d → ℝ, L θ = L0 + ∑ i, G i * (θ i - θ0 i) + 1 / 2 * ∑ i, ∑ j, (θ i - θ0 i) * H i j * (θ j - θ0 j)) →
  (∀ b i, MemLp (fun ω => ξ b ω i) 2) →
  iIndepFun ξ →
  (∀ b i, ∫ ω, ξ b ω i = 0) →
  (∀ b i j, ∫ ω, ξ b ω i * ξ b ω j = C i j) →
  (∀ ω i, g ω i = ((B : ℝ))⁻¹ * ∑ b, (G i + ξ b ω i)) →
  a = ∑ i, G i ^ 2 → c = ∑ i, ∑ j, G i * H i j * G j → T = ∑ i, ∑ j, H i j * C j i →
  (∀ ε : ℝ, ∫ ω, (L (fun i => θ0 i - ε * g ω i) - L θ0) = -ε * a + ε ^ 2 / 2 * (c + T / B)) ∧
  (0 < c → 0 ≤ T →
    (∀ ε : ℝ, ε ≠ a / c / (1 + T / c / B) →
      ∫ ω, (L (fun i => θ0 i - a / c / (1 + T / c / B) * g ω i) - L θ0)
        < ∫ ω, (L (fun i => θ0 i - ε * g ω i) - L θ0)) ∧
    ∫ ω, (L (fun i => θ0 i - a / c / (1 + T / c / B) * g ω i) - L θ0)
      = -(a ^ 2) / (2 * c) / (1 + T / c / B))) ∧
∀ (Δ pmax Bn Smin Emin : ℝ) (S : ℝ → ℝ), 0 < Δ → 0 < pmax → 0 < Bn →
  (∀ B : ℝ, 0 < B → S B = Δ / (pmax / (1 + Bn / B))) → Smin = Δ / pmax → Emin = Bn * Smin →
  (∀ B : ℝ, 0 < B →
    (S B / Smin - 1) * (B * S B / Emin - 1) = 1 ∧ Smin < S B ∧ Emin < B * S B) ∧
  Filter.Tendsto S Filter.atTop (nhds Smin) ∧
  Filter.Tendsto (fun B => B * S B) (nhdsWithin 0 (Set.Ioi 0)) (nhds Emin)
""",
    lean_scaling="""
∀ (N b n : ℝ), 0 < N →
  max 1 (N ^ ({c1_noise_scale} * n + {c1_batch} * b)) ≤ 1 + N ^ n / N ^ b ∧
  1 + N ^ n / N ^ b ≤ 2 * max 1 (N ^ ({c1_noise_scale} * n + {c1_batch} * b))
""",
)

WEIGHT_DECAY_EQUILIBRIUM = Claim(
    name="weight_decay_equilibrium",
    used_by=("calculus.Optimizer.weight_decay and walk.decay_correlation_factor (coupled weight decay, "
             "wd = 2 ratio - lr, ratio = step / radius: the decay whose "
             "equilibrium weight norm is the weight's own scale, its init, or for a zero-initialised weight the grown "
             "scale = one update's; Assignment.weight_decay sets none on a sphere, where the radius replaces it)"),
    statement=("Principle: weight decay holds the weight at its own scale (equilibrium radius = init radius) instead "
               "of a fixed per-step decay lr * wd. ASSUMPTIONS (rotational equilibrium): the step is PyTorch-coupled, "
               "W_{t+1} = (1 - eta lambda) W_t - eta u_t, where U is the PER-STEP norm |u_t|. Part (a) assumes "
               "<W_t, u_t> = 0 at every step (exact for a current gradient of a scale-invariant weight, but generally "
               "false after momentum makes u_t correlated with earlier updates already in W_t), and constant |u_t| = U "
               "(an idealisation for Adam and Muon). (a) EXACTLY, for 0 < eta lambda < 2: |W_t|^2 - r*^2 = "
               "(1 - eta lambda)^(2t) (|W_0|^2 - r*^2), r*^2 = eta^2 U^2 / (1 - (1 - eta lambda)^2), and "
               "|W_t|^2 -> r*^2. (b) For eta U < r0, lambda = (1 - sqrt(1 - x)) / eta, x = (eta U/r0)^2, "
               "makes the radius r0 and x/2 <= eta lambda <= x: lambda is within a factor 2 of "
               "(step/radius)^2/eta. (c) On a fixed-radius sphere, coupled decay is a pure lr rescaling: "
               "retract(W - eta (u + lambda W)) = retract(W - eta/(1-eta lambda) u), so a sphere needs no "
               "weight decay, its radius replaces it. "
               "(d) CORRELATED STEPS: put a = 1-eta lambda, |a| < 1, <W_0,u_j> = 0, and "
               "<u_i,u_j> = U^2 rho_|i-j|, rho_0 = 1 (assumed, also when U = 0), |rho_d| <= 1, and a Gram "
               "that is exactly stationary (Toeplitz) from step 0. Zero-initialised EMAs and bias-corrected Adam "
               "are stationary only after burn-in. Then |W_t|^2 = "
               "a^(2t)|W_0|^2 + eta^2 U^2 sum_(p,q<t) a^(p+q) rho_|p-q|, tending to "
               "eta^2 U^2 K_a/(1-a^2), K_a = 1 + 2 sum_(d>=1) a^d rho_d. This holds in every real inner-product "
               "space; E = L^2(Omega) gives expectations when E<W_0,u_j> = 0 for every j. It applies to "
               "W-independent (pure-noise) gradients; real optimizer steps depend on W through gradients, so "
               "applying it to training is an assumption. If "
               "rho_d = kappa r^d for d >= 1, 0 <= r < 1, then K_a = 1 + 2 kappa a r/(1-a r). "
               "Exponent reading: ratio = step/radius, where step = eta U sqrt(K), the long-run step, and U sqrt(K) "
               "is the total update contribution (TUC; Kosson et al.) norm for linear filters. At fixed beta "
               "K = Theta(1), so step has exponent mu and the rule's "
               "terms are UNCHANGED. On batch/duration axes, transforms linear in the momentum buffer given their "
               "normaliser (SGD and Adam, whose v uses raw gradients) have U sqrt(K) equal to the injected-noise "
               "sqrt(tau), so ratio = tau/2 and sde_weight_decay gives wd = tau-lr. Constant |u| is exact for "
               "Muon with an exact full-rank polar and approximate for Adam. With U fixed by Muon's normalisation, "
               "eta U sqrt(K) ~ eta/sqrt(1-beta); when 1-beta ~ tau "
               "this does not shrink with tau, so the SDE rules do not describe them (open). A literal per-step "
               "reading of (b), with U the per-step norm, would instead make wd off by K. The ratio "
               "uses the weight's entry scale sigma; for a zero-init weight it uses the grown scale (one update's, "
               "mu), so ratio = 1 and wd = -lr, the lr * wd invariant cited by calculus' radius=\"update\" default. "
               "Here lr is the gauge's stored lr; the ratio is the same for stored and effective weights, hence wd "
               "is gauge-invariant given lr. A hidden matrix's decay is weaker by N^(2(mu-sigma)) than lr*wd = const."),
    terms=((("ratio", F(2)), ("lr", F(-1))),),
    lean_identity="""
(∀ {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E] (η wd U : ℝ) (W u : ℕ → E),
  (∀ t, W (t + 1) = (1 - η * wd) • W t - η • u t) →
  (∀ t, inner ℝ (W t) (u t) = 0) →
  (∀ t, ‖u t‖ = U) →
  0 < η * wd → η * wd < 2 →
  (∀ t : ℕ, ‖W t‖ ^ 2 - η ^ 2 * U ^ 2 / (1 - (1 - η * wd) ^ 2)
      = (1 - η * wd) ^ (2 * t) * (‖W 0‖ ^ 2 - η ^ 2 * U ^ 2 / (1 - (1 - η * wd) ^ 2))) ∧
  Filter.Tendsto (fun t => ‖W t‖ ^ 2) Filter.atTop (nhds (η ^ 2 * U ^ 2 / (1 - (1 - η * wd) ^ 2)))) ∧
(∀ (η U r0 wd : ℝ), 0 < η → 0 < U → 0 < r0 → η * U < r0 →
  wd = (1 - Real.sqrt (1 - (η * U / r0) ^ 2)) / η →
  η ^ 2 * U ^ 2 / (1 - (1 - η * wd) ^ 2) = r0 ^ 2 ∧
  (η * U / r0) ^ 2 / 2 ≤ η * wd ∧ η * wd ≤ (η * U / r0) ^ 2 ∧ 0 < η * wd ∧ η * wd < 2) ∧
(∀ {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E] (W u : E) (η wd r : ℝ),
  0 ≤ η * wd → η * wd < 1 →
  (r / ‖W - η • (u + wd • W)‖) • (W - η • (u + wd • W))
    = (r / ‖W - (η / (1 - η * wd)) • u‖) • (W - (η / (1 - η * wd)) • u)) ∧
(∀ {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]
    (a η U : ℝ) (W u : ℕ → E) (ρ : ℕ → ℝ),
  (∀ t, W (t + 1) = a • W t - η • u t) →
  (∀ j, inner ℝ (W 0) (u j) = 0) →
  (∀ i j, inner ℝ (u i) (u j) = U ^ 2 * ρ (Int.natAbs ((i : ℤ) - j))) →
  ρ 0 = 1 → (∀ d, |ρ d| ≤ 1) → |a| < 1 →
  (∀ t, ‖W t‖ ^ 2 = a ^ (2 * t) * ‖W 0‖ ^ 2 + η ^ 2 * U ^ 2 *
    ∑ p ∈ Finset.range t, ∑ q ∈ Finset.range t,
      a ^ (p + q) * ρ (Int.natAbs ((p : ℤ) - q))) ∧
  Summable (fun d : ℕ => a ^ (d + 1) * ρ (d + 1)) ∧
  Filter.Tendsto (fun t => ‖W t‖ ^ 2) Filter.atTop
    (nhds (η ^ 2 * U ^ 2 * (1 + 2 * ∑' d : ℕ, a ^ (d + 1) * ρ (d + 1)) / (1 - a ^ 2)))) ∧
(∀ (a κ r : ℝ), |a * r| < 1 →
  1 + 2 * ∑' d : ℕ, a ^ (d + 1) * (κ * r ^ (d + 1)) = 1 + 2 * κ * a * r / (1 - a * r)) ∧
(∀ {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]
    (a η U κ r : ℝ) (W u : ℕ → E) (ρ : ℕ → ℝ),
  (∀ t, W (t + 1) = a • W t - η • u t) →
  (∀ j, inner ℝ (W 0) (u j) = 0) →
  (∀ i j, inner ℝ (u i) (u j) = U ^ 2 * ρ (Int.natAbs ((i : ℤ) - j))) →
  ρ 0 = 1 → (∀ d, |ρ d| ≤ 1) → |a| < 1 →
  (∀ d, ρ (d + 1) = κ * r ^ (d + 1)) → |r| < 1 →
  Filter.Tendsto (fun t => ‖W t‖ ^ 2) Filter.atTop
    (nhds (η ^ 2 * U ^ 2 * (1 + 2 * κ * a * r / (1 - a * r)) / (1 - a ^ 2))))
""",
    lean_scaling="""
∀ (N q l : ℝ), 0 < N → (N ^ q) ^ 2 / N ^ l = N ^ ({c0_ratio} * q + {c0_lr} * l)
""",
)

# ------------------------------------------------------------------------------------------------ torch_optim.py

MOMENTUM_WALK_VARIANCE = Claim(
    name="momentum_walk_variance",
    used_by=("torch_optim.momentum_walk (not routed: torch_optim must not change; checked numerically in "
             "tests/test_claims_schedules.py)"),
    statement=("For beta in [0, 1) and t steps: S(t) = sum_{i,j<t} beta^|i-j| = t tau - 2 beta (1 - beta^t) / "
               "(1 - beta)^2 with tau = (1 + beta) / (1 - beta) (exact; beta = 0 gives S = t). "
               "`momentum_walk(t, beta)` is sqrt(S(t)). Meaning of S: it is the variance of the displacement "
               "sum_{i<t} x_i of a STATIONARY unit-variance AR(1) / EMA-filtered noise x with autocovariance "
               "beta^|i-j| (see `momentum_walk_ema_covariance`). The docstring's 'EMA momentum filter, in "
               "units of the step size' holds only with that normalisation: the step size is the stationary "
               "RMS of the filtered sequence (an EMA m = beta m + (1 - beta) xi of unit noise has stationary "
               "variance (1 - beta) / (1 + beta) = 1 / tau, so the walk of the EMA itself is sqrt(S / tau)), "
               "and the filter is already in its stationary state at step 0 (a zero-initialised EMA, or "
               "Adam's bias-corrected m / sqrt(v), is not)."),
    terms=(),
    lean_identity="""
∀ (β : ℝ) (t : ℕ), 0 ≤ β → β < 1 →
  ∑ i ∈ Finset.range t, ∑ j ∈ Finset.range t, β ^ Int.natAbs ((i : ℤ) - j)
    = t * ((1 + β) / (1 - β)) - 2 * β * (1 - β ^ t) / (1 - β) ^ 2
""",
)

MOMENTUM_WALK_EMA_COVARIANCE = Claim(
    name="momentum_walk_ema_covariance",
    used_by=("torch_optim.momentum_walk (the stationary EMA of unit white noise has autocovariance "
             "(1 - beta)/(1 + beta) beta^d: the model behind `momentum_walk_variance`)"),
    statement=("The EMA filter m_k = sum_{l>=0} w_l xi_{k-l}, w_l = (1 - beta) beta^l, of unit white noise xi "
               "(over the infinite past) has autocovariance Cov(m_k, m_{k+d}) = sum_l w_l w_{l+d} = "
               "(1 - beta) / (1 + beta) beta^d = beta^d / tau (exact, beta in [0, 1)). Hence the filtered "
               "sequence normalised to unit stationary variance (times sqrt(tau)) has autocovariance "
               "beta^|d|, and the variance of its t-step displacement is S(t) of `momentum_walk_variance`."),
    terms=(),
    lean_identity="""
∀ (β : ℝ) (d : ℕ), 0 ≤ β → β < 1 →
  HasSum (fun l : ℕ => ((1 - β) * β ^ l) * ((1 - β) * β ^ (l + d))) ((1 - β) / (1 + β) * β ^ d)
""",
)

POLYNOMIAL_AVERAGE_WEIGHTS = Claim(
    name="polynomial_average_weights",
    used_by=("torch_optim.EngineOptimizer._anytime_update (c = (r + 1) / (t + r), a <- (1 - c) a + c x; "
             "not routed: torch_optim must not change; checked numerically in tests/test_claims_schedules.py)"),
    statement=("The recursion a_t = (1 - c_t) a_{t-1} + c_t x_t with c_t = (r + 1) / (t + r), t = 1, 2, ... "
               "(real r >= 0; c_1 = 1, so a_0 is irrelevant) gives exactly a_T = sum_{s=1..T} w_{s,T} x_s with "
               "w_{s,T} = c_s prod_{u=s+1..T} (1 - c_u) >= 0, and sum_{s=1..T} w_{s,T} = 1 (a convex "
               "combination). Statement about the scalar recursion (per coordinate); the extrinsic "
               "renormalisation of sphere parameters after each update is not part of it."),
    terms=(),
    lean_identity="""
∀ (r : ℝ) (x a : ℕ → ℝ), 0 ≤ r →
  (∀ t : ℕ, a (t + 1) = (1 - (r + 1) / ((t : ℝ) + 1 + r)) * a t + (r + 1) / ((t : ℝ) + 1 + r) * x (t + 1)) →
  ∀ T : ℕ, 1 ≤ T →
    a T = ∑ s ∈ Finset.Icc 1 T, ((r + 1) / ((s : ℝ) + r) *
            ∏ u ∈ Finset.Ioc s T, (1 - (r + 1) / ((u : ℝ) + r))) * x s ∧
    ∑ s ∈ Finset.Icc 1 T, ((r + 1) / ((s : ℝ) + r) *
            ∏ u ∈ Finset.Ioc s T, (1 - (r + 1) / ((u : ℝ) + r))) = 1 ∧
    ∀ s ∈ Finset.Icc 1 T, 0 ≤ (r + 1) / ((s : ℝ) + r) * ∏ u ∈ Finset.Ioc s T, (1 - (r + 1) / ((u : ℝ) + r))
""",
)

POLYNOMIAL_AVERAGE_POWER_LAW = Claim(
    name="polynomial_average_power_law",
    used_by=("torch_optim.EngineOptimizer._anytime_update (weights ~ s^r: window ~ t / (r + 1); not routed: "
             "torch_optim must not change)"),
    statement=("For natural r and 1 <= s <= T the weights of `polynomial_average_weights` are exactly "
               "w_{s,T} = (r + 1) (s)_r / (T)_{r+1} with the rising factorial (a)_n = a (a + 1) ... "
               "(a + n - 1), and s^r <= (s)_r <= r! s^r for s >= 1: the weight is proportional to s^r within "
               "the constant factor r! (and to the exact (s)_r). Real (non-natural) r, which torch_optim "
               "also accepts, has the Gamma-function form (r + 1) Gamma(T) Gamma(s + r) / (Gamma(s) "
               "Gamma(T + r + 1)); that form is not stated here. Exponent reading: weights ~ s^(1 r)."),
    terms=((("power", F(1)),),),
    lean_identity="""
∀ (r s T : ℕ), 1 ≤ s → s ≤ T →
  ((r : ℝ) + 1) / ((s : ℝ) + r) * ∏ u ∈ Finset.Ioc s T, (1 - ((r : ℝ) + 1) / ((u : ℝ) + r))
    = ((r : ℝ) + 1) * (∏ i ∈ Finset.range r, ((s : ℝ) + i)) / ∏ i ∈ Finset.range (r + 1), ((T : ℝ) + i)
""",
    lean_scaling="""
∀ (r s : ℕ), 1 ≤ s →
  (s : ℝ) ^ ({c0_power} * (r : ℝ)) ≤ ∏ i ∈ Finset.range r, ((s : ℝ) + i) ∧
  ∏ i ∈ Finset.range r, ((s : ℝ) + i) ≤ (r.factorial : ℝ) * (s : ℝ) ^ ({c0_power} * (r : ℝ))
""",
)

CONFINEMENT_NULL_SPREAD = Claim(
    name="confinement_null_spread",
    used_by=("torch_optim.EngineOptimizer null_spread = sqrt(2 / D): relative spread of |displacement|^2 of "
             "a pure-noise walk (not routed: torch_optim must not change; checked in "
             "tests/test_claims_schedules.py)"),
    statement=("Model: the D coordinates of a pure-noise displacement are independent, X_i ~ N(0, v_i) "
               "(gaussianReal). Exactly: E|X|^2 = sum v_i and Var(|X|^2) = 2 sum v_i^2 (uses E[Z^4] = 3 v^2). "
               "With equal variances (v_i = w > 0, D >= 1 coordinates): Var(|X|^2) / E[|X|^2]^2 = 2 / D, so "
               "the relative standard deviation is sqrt(2 / D) (torch_optim's null_spread, used as a "
               "3-sigma threshold). With unequal variances the ratio is 2 sum v^2 / (sum v)^2 >= 2 / D "
               "(Cauchy-Schwarz): sqrt(2 / D) is then a LOWER bound on the null spread (the engine's "
               "sphere matrices have different step sizes `ratio * eta`). The Gaussian model is an "
               "approximation: sphere / angle constraints and temporal correlation of the walk are ignored "
               "(temporal correlation only changes the variances v_i: a momentum-filtered Gaussian walk still has "
               "a Gaussian displacement). "
               "Round 3, tails under the same model (the detector's false-trigger and miss probabilities): (a) "
               "lower tail (Laurent-Massart: Chernoff with the exact Gaussian Laplace transform E exp(-lam X^2) = "
               "1/sqrt(1 + 2 lam v) and log(1 + u) >= u - u^2/2; Lean `Sched3.gauss_sq_lower_tail`): for t >= 0, "
               "P(|X|^2 <= sum v - t) <= exp(-t^2 / (4 sum v^2)) (a moment-only version with 6 in place of 4, "
               "`Sched3.lower_tail_nonneg`, holds for any independent nonnegative terms with E Y^2 <= 3 (E Y)^2); "
               "(b) the detector's threshold sum v (1 - 3 sqrt(2/D)) (torch_optim: moved < noise (1 - 3 null_spread)) "
               "is crossed under the null with probability <= exp(-(9/2) (sum v)^2 / (D sum v^2)) = "
               "exp(-4.5 D_eff / D), D_eff = (sum v)^2 / sum v^2 <= D the participation ratio; (c) equal variances: "
               "<= e^-4.5 ~ 0.011 per check (the CLT value for large D is Phi(-3) ~ 0.00135; Chebyshev-Cantelli would "
               "give only 0.1); (d) upper tail (Chebyshev): P(|X|^2 >= sum v + delta) <= 2 sum v^2 / delta^2, so a "
               "confined walk whose mean is delta below the threshold is missed with probability <= 2 sum v'^2 / "
               "delta^2. Reading for the protocol 'detectors must be shown able to fire at different times': under "
               "the pure-noise null the false-trigger probability is bounded per check by a constant (e^{-4.5 D_eff/D}) "
               "independent of t, so by K checks it is <= K e^{-4.5 D_eff/D} (union bound; the checks' windows "
               "overlap, which the union bound allows); firing at the first check in every run is therefore NOT "
               "explained by null fluctuations, but by the mean of `moved` being below the reference: genuine "
               "confinement or a reference `noise` biased high. These bounds assume the reference equals the null "
               "mean exactly; its systematic error must be small against the margin 3 sqrt(2/D) (about 1% at D = "
               "1.8e5; the code's own estimate of the geodesic correction's residual is <~1-3%, and "
               "`sphere_walk_cosine`'s proved second-order error is larger), so at realistic D the statistical "
               "guarantee is dominated by calibration bias: the formal result alone cannot show the detector "
               "fires at different times; that needs runs where the crossing time moves with the problem. "
               "The executed statistic: torch_optim sums UNNORMALISED whole-matrix angles^2 over the sphere "
               "matrices m (moved = sum_m theta_m^2 against noise = sum_m Theta_m^2, Theta_m the curvature-corrected "
               "null angle of matrix m with D_m entries), so in this model each matrix's coordinates have variance "
               "Theta_m^2 / D_m and D_eff = (sum_m Theta_m^2)^2 / sum_m (Theta_m^4 / D_m) <= D = sum_m D_m, with "
               "equality iff Theta_m^2 is proportional to D_m. Unequal matrix sizes make D_eff < D even when every "
               "ratio is 1 (HyperP: D_eff / D ~ 0.82-0.86), so torch_optim's sqrt(2/D) understates the model's "
               "spread sqrt(2/D_eff). MEASURED on the shipped path (review simulation: pure-noise gradients, "
               "EngineOptimizer lr_free + anytime, HyperP width 1, D = 115200, 342 checks, 3 seeds): moved/noise "
               "mean 0.9957 +- 0.0004 (a -0.44% calibration bias of the reference), null sd 0.0034, BELOW both "
               "sqrt(2/D) = 0.0042 and sqrt(2/D_eff) = 0.0046 (orthogonalised steps fluctuate less than i.i.d. "
               "Gaussians: the Gaussian i.i.d. model OVERSTATES the executed walk's spread), and a false-trigger rate "
               "0.9% per check instead of the intended 0.135%. So the operative cause of excess triggers is the "
               "calibration bias (0.44% against a margin 3 x 0.0042 = 1.25%), not the spread; this Gaussian model "
               "is conservative for the spread, not for the bias. tests/test_claims_schedules.py checks D_eff from "
               "the shipped optimizer's anchors and the moved/noise ratios on a small model."),
    terms=(),
    constants=(("numerator", F(2)),),
    lean_identity=PROBABILITY + """
  (D : ℕ) (v : Fin D → NNReal) (X : Fin D → Ω → ℝ),
  (∀ i, HasLaw (X i) (gaussianReal 0 (v i))) →
  iIndepFun X →
  (∫ ω, ∑ i, (X i ω) ^ 2 = ∑ i, (v i : ℝ)) ∧
  (∫ ω, (∑ i, (X i ω) ^ 2 - ∑ i, (v i : ℝ)) ^ 2 = {k_numerator} * ∑ i, (v i : ℝ) ^ 2) ∧
  ((∑ i, (v i : ℝ)) ≠ 0 →
    (D : ℝ) ≠ 0 →
    {k_numerator} / D ≤ (∫ ω, (∑ i, (X i ω) ^ 2 - ∑ i, (v i : ℝ)) ^ 2) / (∑ i, (v i : ℝ)) ^ 2) ∧
  (∀ w : NNReal, w ≠ 0 → (∀ i, v i = w) → D ≠ 0 →
    (∫ ω, (∑ i, (X i ω) ^ 2 - ∑ i, (v i : ℝ)) ^ 2) / (∑ i, (v i : ℝ)) ^ 2 = {k_numerator} / D) ∧
  (0 < ∑ i, (v i : ℝ) ^ 2 → ∀ t : ℝ, 0 ≤ t →
    (volume : Measure Ω).real {ω | ∑ i, (X i ω) ^ 2 ≤ ∑ i, (v i : ℝ) - t}
      ≤ Real.exp (-(t ^ 2) / (4 * ∑ i, (v i : ℝ) ^ 2))) ∧
  (0 < ∑ i, (v i : ℝ) ^ 2 → D ≠ 0 →
    (volume : Measure Ω).real {ω | ∑ i, (X i ω) ^ 2 ≤ (∑ i, (v i : ℝ)) * (1 - 3 * Real.sqrt ({k_numerator} / D))}
      ≤ Real.exp (-(9 * (∑ i, (v i : ℝ)) ^ 2 / (2 * D * ∑ i, (v i : ℝ) ^ 2)))) ∧
  (∀ w : NNReal, w ≠ 0 → (∀ i, v i = w) → D ≠ 0 →
    (volume : Measure Ω).real {ω | ∑ i, (X i ω) ^ 2 ≤ (∑ i, (v i : ℝ)) * (1 - 3 * Real.sqrt ({k_numerator} / D))}
      ≤ Real.exp (-(9 / 2))) ∧
  (∀ δ : ℝ, 0 < δ →
    (volume : Measure Ω).real {ω | ∑ i, (v i : ℝ) + δ ≤ ∑ i, (X i ω) ^ 2}
      ≤ {k_numerator} * ∑ i, (v i : ℝ) ^ 2 / δ ^ 2)
""",
)

SPHERE_WALK_COSINE = Claim(
    name="sphere_walk_cosine",
    used_by=("torch_optim.EngineOptimizer anytime confinement test: cos(theta) = exp(-Theta^2 / 2) for the "
             "angle moved by a random walk on the sphere (not routed: torch_optim must not change; checked "
             "against a simulation in tests/test_claims_schedules.py)"),
    statement=("Random walk on the unit sphere of independent-direction steps: x_{k+1} = cos(e_k) x_k + "
               "sin(e_k) n_k with unit tangent direction n_k (the retraction of a tangent step of angle e_k). "
               "With c_k = <x_k, x_0> (c_0 = 1) and m_k = <n_k, x_0> integrable with mean zero (e.g. "
               "symmetric tangent noise), exactly E[cos theta_T] = E[c_T] = prod_k cos(e_k) (no independence "
               "or high-dimension needed: only the mean of m_k), and for |e_k| <= pi/2 this is at most "
               "exp(-Theta^2 / 2) with Theta^2 = sum_k e_k^2 (log cos e <= -e^2/2). So torch_optim's "
               "exp(-Theta^2 / 2) is the small-step form of the exact product and an UPPER bound on the mean "
               "cosine (the null angle it implies is a lower bound on E[theta]). What is NOT covered: (i) the "
               "typical angle equals the angle of the mean cosine only by concentration (high dimension); "
               "(ii) torch_optim applies the formula with Theta = (step angle) x (measured window walk), "
               "which for momentum-correlated steps is the RMS displacement, not sqrt(sum e_k^2); the "
               "product form assumes independent increments. "
               "Round 3, ANY (e.g. momentum-correlated) tangent directions: for the walk x_{k+1} = cos(e_k) x_k + "
               "sin(e_k) n_k in R^D (unit x_0, unit n_k tangent at x_k, measurable; no assumption on how the n_k "
               "depend on each other or on the past) with |e_k| <= 1, exactly cos theta_T = 1 - ||x_T - x_0||^2 / 2, "
               "and with the flat displacement a = sum_k e_k n_k: |E cos theta_T - (1 - (1/2) sum_ij e_i e_j "
               "E<n_i, n_j>)| <= E2 (2 sqrt(sum_ij e_i e_j E<n_i, n_j>) + E2) / 2, E2 = sum_k e_k^2 (from the "
               "per-path bound |cos theta_T - (1 - ||a||^2/2)| <= E2 (2 ||a|| + E2) / 2). For constant angle e and "
               "direction correlations E<n_i, n_j> = beta^|i-j| (beta >= 0; the normalised EMA-momentum model of "
               "`momentum_walk_variance`, S = sum_ij beta^|i-j| its closed form): |E cos theta_T - exp(-e^2 S / 2)| "
               "<= T e^2 (2 |e| sqrt(S) + T e^2) / 2 + (e^2 S)^2 / 8. So torch_optim's exp(-Theta^2 / 2) with "
               "Theta = e x momentum_walk is right to second order; relative to 1 - cos ~ Theta^2 / 2 the error is "
               "about 2 T e / sqrt(S) + (T e)^2 / S + Theta^2 / 4, i.e. ~ 2 Theta / tau + Theta^2 / 4 for T >> tau "
               "= (1 + beta)/(1 - beta): the regime is Theta << 1 (and Theta << tau). At the executed operating point "
               "(step angle e ~ 2^-8 under angle-DoG, Muon with Nesterov momentum 0.95 whose derived window walk is "
               "43.8 at T = 100, so S = 43.8^2 ~ 1920 and Theta ~ 0.15-0.17) the proved relative error is ~2% "
               "(2 T e / sqrt(S) ~ 1.8% plus Theta^2/4 ~ 0.7%), still above the confinement test's margin "
               "3 sqrt(2/D) ~ 1.25% at D = 115200 (see `confinement_null_spread`): the bound justifies the form of "
               "the reference, not its use at a 1% threshold (Muon's normalised directions are only approximately "
               "beta^|i-j|-correlated; the walk 43.8 is torch_optim's derived value). The exp-map step is a model "
               "of the executed normalising retraction (the step angle is arctan of the tangent step); the "
               "correlation beta^|i-j| of the normalised directions is an assumption (it holds for the EMA of "
               "white noise up to the normalisation)."),
    terms=(),
    lean_identity="(" + PROBABILITY + """
  (T : ℕ) (ε : ℕ → ℝ) (c m : ℕ → Ω → ℝ),
  (∀ k, Integrable (m k)) →
  (∀ k, ∫ ω, m k ω = 0) →
  (∀ ω, c 0 ω = 1) →
  (∀ k ω, c (k + 1) ω = Real.cos (ε k) * c k ω + Real.sin (ε k) * m k ω) →
  ∫ ω, c T ω = ∏ k ∈ Finset.range T, Real.cos (ε k) ∧
  ((∀ k, k < T → |ε k| ≤ Real.pi / 2) →
    ∫ ω, c T ω ≤ Real.exp (-(∑ k ∈ Finset.range T, ε k ^ 2) / 2))) ∧
(∀ {Ω : Type*} [MeasureSpace Ω] [IsProbabilityMeasure (volume : Measure Ω)]
  (D T : ℕ) (e : ℕ → ℝ) (x n : ℕ → Ω → EuclideanSpace ℝ (Fin D)),
  (∀ k, Measurable (x k)) → (∀ k, Measurable (n k)) →
  (∀ ω, ‖x 0 ω‖ = 1) → (∀ k ω, ‖n k ω‖ = 1) → (∀ k ω, inner ℝ (x k ω) (n k ω) = 0) →
  (∀ k ω, x (k + 1) ω = Real.cos (e k) • x k ω + Real.sin (e k) • n k ω) → (∀ k, k < T → |e k| ≤ 1) →
  (∀ ω, inner ℝ (x T ω) (x 0 ω) = 1 - ‖x T ω - x 0 ω‖ ^ 2 / 2) ∧
  |(∫ ω, inner ℝ (x T ω) (x 0 ω))
      - (1 - (∑ i ∈ Finset.range T, ∑ j ∈ Finset.range T, e i * e j * ∫ ω, inner ℝ (n i ω) (n j ω)) / 2)|
    ≤ (∑ k ∈ Finset.range T, e k ^ 2)
        * (2 * Real.sqrt (∑ i ∈ Finset.range T, ∑ j ∈ Finset.range T, e i * e j * ∫ ω, inner ℝ (n i ω) (n j ω))
            + ∑ k ∈ Finset.range T, e k ^ 2) / 2) ∧
∀ {Ω : Type*} [MeasureSpace Ω] [IsProbabilityMeasure (volume : Measure Ω)]
  (D T : ℕ) (e β : ℝ) (x n : ℕ → Ω → EuclideanSpace ℝ (Fin D)),
  (∀ k, Measurable (x k)) → (∀ k, Measurable (n k)) →
  (∀ ω, ‖x 0 ω‖ = 1) → (∀ k ω, ‖n k ω‖ = 1) → (∀ k ω, inner ℝ (x k ω) (n k ω) = 0) →
  (∀ k ω, x (k + 1) ω = Real.cos e • x k ω + Real.sin e • n k ω) → |e| ≤ 1 → 0 ≤ β →
  (∀ i j, i < T → j < T → ∫ ω, inner ℝ (n i ω) (n j ω) = β ^ Int.natAbs ((i : ℤ) - j)) →
  |(∫ ω, inner ℝ (x T ω) (x 0 ω))
      - Real.exp (-(e ^ 2 * ∑ i ∈ Finset.range T, ∑ j ∈ Finset.range T, β ^ Int.natAbs ((i : ℤ) - j)) / 2)|
    ≤ T * e ^ 2 * (2 * |e| * Real.sqrt (∑ i ∈ Finset.range T, ∑ j ∈ Finset.range T, β ^ Int.natAbs ((i : ℤ) - j))
          + T * e ^ 2) / 2
      + (e ^ 2 * ∑ i ∈ Finset.range T, ∑ j ∈ Finset.range T, β ^ Int.natAbs ((i : ℤ) - j)) ^ 2 / 8
""",
)

CLAIMS: tuple[Claim, ...] = (
    SDE_STEPS, SDE_GRADIENT_NOISE, SDE_NORMALISER, SDE_LEARNING_RATE, SDE_INJECTED_VARIANCE, SDE_EPS,
    SDE_WEIGHT_DECAY, SDE_WEIGHT_DECAY_DECOUPLED, SDE_EMA_COMPLEMENT, ANYTIME_RULE, ANYTIME_INJECTED_NOISE,
    GRADIENT_NOISE_SCALE, WEIGHT_DECAY_EQUILIBRIUM, MOMENTUM_WALK_VARIANCE, MOMENTUM_WALK_EMA_COVARIANCE, POLYNOMIAL_AVERAGE_WEIGHTS,
    POLYNOMIAL_AVERAGE_POWER_LAW, CONFINEMENT_NULL_SPREAD, SPHERE_WALK_COSINE,
)

# further Lean theorems (e.g. bridge lemmas about this area's ops) whose axioms the tests check
EXTRA_THEOREMS: tuple[str, ...] = ()

# the claims, exported by name from `tensor_engine.claims`
__all__ = [name for name, value in list(globals().items()) if isinstance(value, Claim)]

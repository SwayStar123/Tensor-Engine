"""Schedules (`sde.py`, `calculus.py`): the iso-horizon exponent algebra of the batch / duration rules, the
gradient noise scale and the weight-decay equilibrium.

The schedule compiles its linear forms directly from the claims' terms. A grade times an exponent
is supplied as one input so the forms remain linear.

Lean: statements generated into `formal/TensorEngine/Generated/Schedules.lean`; proofs in
`formal/TensorEngine/Proofs/Schedules.lean`."""
from __future__ import annotations

from .core import Bounds, Claim, F, PROBABILITY, claim_exports
from ..assumptions import (AT_LEAST_ONE_STEP, BETA_CLOCK_KEPT, CENTRED_RESPONSE_LAW, DECAY_EQUILIBRIUM,
                          DECAY_STEP_STATIONARITY, FILTERED_RMS, PER_SAMPLE_NOISE, STEP_DIFFUSION_RESPONSE)

AREA = "Schedules"
LEAN_IMPORTS: tuple[str, ...] = ("Mathlib.Probability.Moments.Basic",)
LEAN_OPENS = ("MeasureTheory", "ProbabilityTheory")

SDE_STEPS = Claim(
    name="sde_steps",
    bounds=Bounds.EXACT,
    used_by="sde.schedule (steps = D - B: the number of optimizer steps K = D / B for D tokens at B per step)",
    statement=("The number of optimizer steps K for a budget of D training tokens at B tokens per step is "
               "K = D / B (definition of the batch axis). Lean: for D >= B > 0 the executed ceil(D / B) lies between "
               "D / B and 2 D / B, so it has the same exponent (B <= D: `sde.AT_LEAST_ONE_STEP`). Exponent reading: K = D^1 B^-1."),
    terms=((("tokens", F(1)), ("batch", F(-1))),),
    lean_identity="""
(∀ (B D : ℝ), ∀ (hr_at_least_one_term : 0 < B), D / B * B = D) ∧
∀ (B D : ℝ), ∀ (hr_at_least_one_term : 0 < B),
  ∀ (hp_at_least_one_full_step : B ≤ D), D / B ≤ (⌈D / B⌉ : ℝ) ∧ (⌈D / B⌉ : ℝ) ≤ 2 * (D / B)
""",
    lean_scaling="""
∀ (N b d : ℝ), 0 < N → N ^ d / N ^ b = N ^ ({c0_tokens} * d + {c0_batch} * b)
""",
    rests=(AT_LEAST_ONE_STEP,),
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
  (n : ℕ) (s : ℝ) (ξ : Fin n → Ω → ℝ), ∀ (hr_at_least_one_term : 0 < n),
  ∀ (hr_memlp_two : ∀ j, MemLp (ξ j) 2 volume),
  iIndepFun ξ →
  (∀ j, ∫ ω, ξ j ω = 0) →
  (∀ j, ∫ ω, (ξ j ω) ^ 2 = s ^ 2) →
  ∫ ω, (((n : ℝ))⁻¹ * ∑ j, ξ j ω) ^ 2 = s ^ 2 / n
""",
    lean_scaling="""
∀ (N s b : ℝ), 0 < N → Real.sqrt (s ^ 2 / N ^ b) = |s| * N ^ ({c0_batch} * b)
""",
)

SDE_MOMENT_CANDIDATE = Claim(
    name="sde_moment_candidate",
    bounds=Bounds.EXACT,
    used_by="sde.TrainingScale.moments (noise candidate = sigma / sqrt(axis size))",
    statement=("Averaging independent, identically scaled centred noise over n observations divides its root "
               "second moment by sqrt(n). Exponent reading: candidate = source - axis / 2. The independence "
               "premise is the one stated by sde_gradient_noise; this claim records the arithmetic used for "
               "both the duration-averaged first moment and batch-averaged root second moment."),
    terms=((("source", F(1)), ("axis", F(-1, 2))),),
    lean_identity="""
∀ (s n : ℝ), Real.sqrt (s ^ 2 / n) = |s| / Real.sqrt n
""",
    lean_scaling="""
∀ (N s n : ℝ), 0 < N → N ^ s / Real.sqrt (N ^ n) = N ^ ({c0_source} * s + {c0_axis} * n)
""",
    rests=(PER_SAMPLE_NOISE,),
)

SDE_TRANSFORM_RESPONSE = Claim(
    name="sde_transform_response",
    used_by=("sde.schedule (u = p_a a + p_b b and co-scaled damping = q_a a + q_b b, with a the executed first "
             "moment's scale: times its filter's gain, heavy ball's partial sum)"),
    statement=("A transform's declared homogeneity is evaluated by adding its already-multiplied first- and "
               "second-moment contributions. Exponent reading: response = first_contribution + "
               "second_contribution. Passing the products as inputs keeps this claim linear in exponents."),
    terms=((("first_contribution", F(1)), ("second_contribution", F(1))),),
    lean_identity="""
∀ (x y : ℝ), Real.exp (x + y) = Real.exp x * Real.exp y
""",
    lean_scaling="""
∀ (N x y : ℝ), 0 < N → N ^ x * N ^ y = N ^ ({c0_first_contribution} * x + {c0_second_contribution} * y)
""",
)

SDE_FIXED_MEAN_RESPONSE = Claim(
    name="sde_fixed_mean_response",
    used_by=("core.schedule (m = A + gamma + (p_a - 1) f + p_b b: a readout of grade p_a in one filtered state "
             "of scale f, of DC-gain exponent gamma, and p_b in states concentrated at b)"),
    statement=("Algebra of the stated linear-response law: the mean A passes the filter (its DC gain, exponent gamma) "
               "and meets the readout's slope f^(p_a - 1) b^(p_b), f the filtered state's scale (b + gamma + v/2 where "
               "the noise dominates it, v the exponent of its filter's squared-weight ratio, sde_filtered_noise). The "
               "readout's scale r = p_a f + p_b b (sde_transform_response) is passed already multiplied. Exponent "
               "reading: m = mean_gradient + gain - filtered + readout; at gamma = v = 0 (fixed memory) f = b and it "
               "is A + (q - 1) b, q = p_a + p_b. Lean checks only that these coefficients compute the law's m; the "
               "law is stated (sde.CENTRED_RESPONSE_LAW)."),
    terms=((("mean_gradient", F(1)), ("gain", F(1)), ("filtered", F(-1)), ("readout", F(1))),),
    lean_identity="""
∀ (A γ f b pa pb : ℝ), A + γ + (pa - 1) * f + pb * b =
  {c0_mean_gradient} * A + {c0_gain} * γ + {c0_filtered} * f + {c0_readout} * (pa * f + pb * b)
""",
    lean_scaling="""
∀ (N A g r f : ℝ), 0 < N →
  N ^ A * (N ^ g * N ^ r) / N ^ f =
    N ^ ({c0_mean_gradient} * A + {c0_gain} * g + {c0_readout} * r + {c0_filtered} * f)
""",
    rests=(CENTRED_RESPONSE_LAW,),
)

SDE_FIXED_MATCHING = Claim(
    name="sde_fixed_matching",
    used_by=("sde.schedule (the fixed-memory matching condition 2 m - Gamma = h, and on slow and hybrid memory the "
             "iso-horizon family's: the mean gradient and its per-step covariance)"),
    statement=("Algebra of the stated fixed-memory matching condition compares twice the "
               "stationary mean-response exponent minus the integrated-covariance exponent equals the "
               "horizon exponent h. Exponent reading computes its left side."),
    terms=((("mean_response", F(2)), ("integrated_covariance", F(-1))),),
    lean_identity="""
∀ (m Gamma h : ℝ), 2 * m - Gamma = h ↔ 2 * m = h + Gamma
""",
    lean_scaling="""
∀ (N m g : ℝ), 0 < N → (N ^ m) ^ 2 / N ^ g = N ^ ({c0_mean_response} * m + {c0_integrated_covariance} * g)
""",
)

SDE_HORIZON_RESPONSE = Claim(
    name="sde_horizon_response",
    used_by="sde.schedule (emitted lr exponent, including an asserted duration on a derived joint match)",
    statement=("For step-count exponent K = -h, drift matching gives lr = h - m + Delta, with m = u for drift "
               "alone. Joint matching also requires 2 m - Gamma = h. A derived joint match adds (gamma_D - matched) "
               "times the parameter's tokens scale, with gamma_D asserted and matched the tokens power of the "
               "baseline lr plus the output first grade times the filter gain, minus Delta."),
    bounds=Bounds.EXACT,
    terms=((("horizon", F(1)), ("response", F(-1)), ("displacement", F(1)), ("duration_shift", F(1))),),
    lean_identity="""
(∀ (lr K m dl : ℝ),
  lr + K + m = dl ↔
    lr = {c0_horizon} * (-K) + {c0_response} * m + {c0_displacement} * dl) ∧
(∀ (lr K m Gamma dl : ℝ),
  (lr + K + m = dl ∧ 2 * lr + K + Gamma = 2 * dl) ↔
    (lr = {c0_horizon} * (-K) + {c0_response} * m + {c0_displacement} * dl ∧
      2 * m - Gamma = -K)) ∧
(∀ (K m dl gainD gammaD : ℝ),
  let baseline := {c0_horizon} * (-K) + {c0_response} * m + {c0_displacement} * dl
  baseline + {c0_duration_shift} * (gammaD - (baseline + gainD - dl)) = gammaD - gainD + dl)
""",
    lean_scaling="""
∀ (N h r dl s : ℝ), 0 < N →
  N ^ h * N ^ dl / N ^ r * N ^ s =
    N ^ ({c0_horizon} * h + {c0_response} * r + {c0_displacement} * dl + {c0_duration_shift} * s)
""",
)

SDE_DECAY_DISPLACEMENT = Claim(
    name="sde_decay_displacement",
    used_by="sde.schedule (lr * wd exponent = h + displacement - trained: decay moves the weight by Delta)",
    statement=("Decay the size of the update along batch and duration: decoupled decay lr wd moves a weight of trained "
               "scale s by s K lr wd over the run's K = (B/D)^-1 steps (exponent -h), which must be the displacement "
               "Delta the update travels. In exponents s + K + d = Delta iff d = h + Delta - s; s is the larger of the "
               "init's scale (none along batch and duration) and Delta, so d = h for Delta = 1 or a zero init."),
    terms=((("horizon", F(1)), ("displacement", F(1)), ("trained", F(-1))),),
    lean_identity="""
∀ (d K s dl : ℝ), s + K + d = dl ↔ d = {c0_horizon} * (-K) + {c0_displacement} * dl + {c0_trained} * s
""",
    lean_scaling="""
∀ (N h dl s : ℝ), 0 < N →
  N ^ h * N ^ dl / N ^ s = N ^ ({c0_horizon} * h + {c0_displacement} * dl + {c0_trained} * s)
""",
)

SDE_FILTERED_NOISE = Claim(
    name="sde_filtered_noise",
    used_by=("core.schedule (the bias-corrected first moment's noise: noise + averaging / 2) and "
             "(the readout's filtered state, averaging = its filter's squared-weight ratio "
             "exponent; the Lean statement covers the EMA's)"),
    statement=("Lean: the bias-corrected EMA weights w_j = (1 - beta) beta^j / (1 - beta^k) over k steps sum to 1 and "
               "their squares sum to between max(1/k, (1 - beta)/2) and 2 max(1/k, 1 - beta), i.e. "
               "Theta(max(1/k, 1 - beta)). Stated, not proved: independent per-step noise of variance s2 (s^2 / B, "
               "sde_gradient_noise) makes the filtered variance s2 times that sum; RMS^2 = mean^2 + variance and the "
               "dominance pick; the clock's constant c (1 - beta = c N^p) and the factor 1/(1 + beta) are dropped "
               "when the clock is compared with 1/k = B/D. Exponent reading: filtered = noise + averaging / 2, "
               "averaging = max(clock, -steps)."),
    terms=((("noise", F(1)), ("averaging", F(1, 2))),),
    lean_identity="""
∀ (β : ℝ) (k : ℕ), ∀ (hf_rendered_beta : 0 ≤ β), ∀ (hf_rendered_beta : β < 1), ∀ (hr_at_least_one_term : 0 < k),
  ∑ j ∈ Finset.range k, (1 - β) * β ^ j / (1 - β ^ k) = 1 ∧
  max (1 / (k : ℝ)) ((1 - β) / 2) ≤ ∑ j ∈ Finset.range k, ((1 - β) * β ^ j / (1 - β ^ k)) ^ 2 ∧
  ∑ j ∈ Finset.range k, ((1 - β) * β ^ j / (1 - β ^ k)) ^ 2 ≤ 2 * max (1 / (k : ℝ)) (1 - β)
""",
    lean_scaling="""
∀ (N n v : ℝ), 0 < N → Real.sqrt (N ^ v * (N ^ n) ^ 2) = N ^ ({c0_noise} * n + {c0_averaging} * v)
""",
    rests=(FILTERED_RMS,),
)

SDE_FIXED_INTEGRATED_COVARIANCE = Claim(
    name="sde_fixed_integrated_covariance",
    used_by=("core.schedule (Gamma = 2 r - v, v the exponent of the readout filter's squared-weight ratio)"),
    statement=("Algebra of the stated covariance law: the readout's per-step covariance (its scale r = p_a f + p_b b, "
               "squared) summed over its filter's correlation length, which the squared-weight ratio of exponent v "
               "shortens: Gamma = 2 r - v. For p_a = 1 it is a linear filter's integrated covariance, the DC gain "
               "squared times the per-step covariance; for a nonlinear readout of Gaussian states Mehler's sandwich "
               "gives it for nonnegative taps (both stated, not proved here). The product r is passed already "
               "multiplied; at v = 0 it is 2 q b. Lean checks the coefficients compute 2 r - v and, at p_a = 1 with "
               "f = b + v/2 + gamma (sde_filtered_noise's coefficients, its constants here, plus the gain), "
               "2 (1 + p_b) b + 2 gamma: v cancels."),
    terms=((("readout", F(2)), ("averaging", F(-1))),),
    constants=(("filtered_noise", dict(SDE_FILTERED_NOISE.terms[0])["noise"]),
               ("filtered_averaging", dict(SDE_FILTERED_NOISE.terms[0])["averaging"])),
    lean_identity="""
(∀ (r v : ℝ), {c0_readout} * r + {c0_averaging} * v = 2 * r - v) ∧
∀ (γ b v pb : ℝ),
  {c0_readout} * (({k_filtered_noise} * b + {k_filtered_averaging} * v + γ) + pb * b) + {c0_averaging} * v =
    2 * ((1 + pb) * b + γ)
""",
    lean_scaling="""
∀ (N r v : ℝ), 0 < N → (N ^ r) ^ 2 / N ^ v = N ^ ({c0_readout} * r + {c0_averaging} * v)
""",
    rests=(CENTRED_RESPONSE_LAW,),
)

SDE_STEP_RMS = Claim(
    name="sde_step_rms",
    used_by="sde.schedule (update = lr + p_a s_1 + p_b b: one step's entry RMS)",
    statement=("One step is the learning rate times the transform output, which its homogeneity evaluates at the "
               "filtered states' RMS scales: the first moment's (its filter sum times the larger of the mean and "
               "the noise at its squared-weight ratio, the sum divided out for bias correction) and the root second "
               "moment b. "
               "Exponent reading: step = lr + first_contribution + second_contribution, the contributions passed "
               "already multiplied (composition only; the content is in sde_filtered_noise)."),
    terms=((("lr", F(1)), ("first_contribution", F(1)), ("second_contribution", F(1))),),
    lean_identity="""
∀ (l x y : ℝ), Real.exp l * (Real.exp x * Real.exp y) = Real.exp (l + x + y)
""",
    lean_scaling="""
∀ (N l x y : ℝ), 0 < N →
  N ^ l * (N ^ x * N ^ y) = N ^ ({c0_lr} * l + {c0_first_contribution} * x + {c0_second_contribution} * y)
""",
)


def _filter_dc_gain(constants, *, a: float, c: float, r: float) -> float:
    if abs(r) >= 1:
        raise ValueError(f"sde_step_diffusion: filter ratio {r} is not summable")
    return a + c * r / (1 - r)


SDE_STEP_DIFFUSION = Claim(
    name="sde_step_diffusion",
    bounds=Bounds.EXACT,
    used_by=("sde.schedule (step_diffusion = lr + response + gain: one step's batch noise carried over its "
             "lifetime)"),
    statement=("Proved: a filter h_0 = a, h_k = c r^k (|r| < 1, `linear_filter.Filter.geometric`) carries one input to "
               "a total weight sum_k h_k = a + c r / (1 - r); an EMA (a = c = 1 - beta) gives 1 and heavy ball "
               "(a = c = 1) gives 1 / (1 - beta). Stated (sde.STEP_DIFFUSION_RESPONSE): the lifetime "
               "displacement of one step's batch noise is lr times the update's response to it times that weight "
               "(truncated at the run's end). Exponent reading: step_diffusion = lr + response "
               "+ gain."),
    terms=((("lr", F(1)), ("response", F(1)), ("gain", F(1))),),
    evaluator=_filter_dc_gain,
    lean_identity="""
(∀ (a c r : ℝ), |r| < 1 → a + ∑' k : ℕ, c * r ^ (k + 1) = a + c * r / (1 - r)) ∧
(∀ (β : ℝ), ∀ (hf_rendered_beta : 0 ≤ β), ∀ (hf_rendered_beta : β < 1), (1 - β) + ∑' k : ℕ, (1 - β) * β ^ (k + 1) = 1) ∧
(∀ (β : ℝ), ∀ (hf_rendered_beta : 0 ≤ β), ∀ (hf_rendered_beta : β < 1), 1 + ∑' k : ℕ, 1 * β ^ (k + 1) = 1 / (1 - β))
""",
    lean_scaling="""
∀ (N l r g : ℝ), 0 < N → N ^ l * N ^ r * N ^ g = N ^ ({c0_lr} * l + {c0_response} * r + {c0_gain} * g)
""",
    rests=(STEP_DIFFUSION_RESPONSE,),
)

SDE_BETA_CLOCK = Claim(
    name="sde_beta_clock",
    used_by=("sde.BETA_CLOCK_KEPT (a beta's memory rate -log beta follows its clock 1 - beta, which "
             "torch_bridge.param_groups transfers)"),
    statement=("Lean: (1) for beta > 0, 1 - beta <= -log beta <= (1 - beta) / beta. (2) Rate = clock in exponents: "
               "for betas beta_K in (0, 1) with 1 - beta_K = Theta(K^-a), -log beta_K = Theta(K^-a) when a > 0 (then "
               "beta_K -> 1) or beta_K stays above some beta0 > 0. (3) At a = 0 the bound is exact: -log beta_K = "
               "Theta(1) iff beta_K stays above some beta0 > 0; (4) it can fail: beta_K = exp(-(K + 1)) has "
               "1 - beta_K = Theta(1) but -log beta_K = K + 1 unbounded. A fixed clock's "
               "beta is a fixed number in (0, 1); at beta = 0 (no memory) the rate has no clock."),
    terms=(),
    lean_identity="""
(∀ (β : ℝ), ∀ (hp_beta_clock_kept : 0 < β), 1 - β ≤ -Real.log β ∧ -Real.log β ≤ (1 - β) / β) ∧
(∀ (β : ℕ → ℝ) (a : ℝ), ∀ (hp_beta_clock_kept : ∀ᶠ K in Filter.atTop, 0 < β K ∧ β K < 1),
  ∀ (hp_beta_clock_kept : (0 < a ∨ ∃ β₀ : ℝ, 0 < β₀ ∧ ∀ᶠ K in Filter.atTop, β₀ ≤ β K)),
  ∀ (hp_beta_clock_kept : (fun K => 1 - β K) =Θ[Filter.atTop] (fun K : ℕ => (K : ℝ) ^ (-a))),
  (fun K => -Real.log (β K)) =Θ[Filter.atTop] (fun K : ℕ => (K : ℝ) ^ (-a))) ∧
(∀ (β : ℕ → ℝ), ∀ (hp_beta_clock_kept : ∀ᶠ K in Filter.atTop, 0 < β K ∧ β K < 1),
  ∀ (hp_beta_clock_kept : (fun K => 1 - β K) =Θ[Filter.atTop] (fun _ : ℕ => (1 : ℝ))),
  ((fun K => -Real.log (β K)) =Θ[Filter.atTop] (fun _ : ℕ => (1 : ℝ)) ↔
    ∃ β₀ : ℝ, 0 < β₀ ∧ ∀ᶠ K in Filter.atTop, β₀ ≤ β K)) ∧
(∃ β : ℕ → ℝ, (∀ K, 0 < β K ∧ β K < 1) ∧
  (fun K => 1 - β K) =Θ[Filter.atTop] (fun _ : ℕ => (1 : ℝ)) ∧
  ¬ (fun K => -Real.log (β K)) =O[Filter.atTop] (fun _ : ℕ => (1 : ℝ)))
""",
    rests=(BETA_CLOCK_KEPT,),
)

GRADIENT_NOISE_SCALE = Claim(
    name="gradient_noise_scale",
    used_by=("research: the noise regime is where the batch-reading term of the denominator max(1, B_noise / B) "
             "dominates, i.e. B < B_noise; the engine states its regime through the SDE inputs, nothing reads this "
             "claim"),
    statement=("McCandlish et al. (2018), the quadratic model "
               "of one SGD step, proved for the executed step on the "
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
               "-Delta L_max are constant over the run, and the number of steps is a real number (an engine sufficient condition for McCandlish et al.'s full-run trade-off). Then S(B) = Delta / (p_max / (1 + B_noise / B)) "
               "steps make expected "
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
    counts=("batch",),                  # B counts examples; B_noise is a task statistic, read at 1
    terms_kind="identity",
    power=1,
    term_constants=(F(1), F(1)),          # 1 + B_noise / B, exactly
    lean_identity="(" + PROBABILITY + """
  (d B : ℕ) (G θ0 : Fin d → ℝ) (H C : Fin d → Fin d → ℝ) (L0 a c T : ℝ) (L : (Fin d → ℝ) → ℝ)
  (ξ : Fin B → Ω → Fin d → ℝ) (g : Ω → Fin d → ℝ),
  ∀ (hr_at_least_one_term : 0 < B),
  (∀ θ : Fin d → ℝ, L θ = L0 + ∑ i, G i * (θ i - θ0 i) + 1 / 2 * ∑ i, ∑ j, (θ i - θ0 i) * H i j * (θ j - θ0 j)) →
  ∀ (hr_memlp_two : ∀ b i, MemLp (fun ω => ξ b ω i) 2 volume),
  iIndepFun ξ →
  (∀ b i, ∫ ω, ξ b ω i = 0) →
  (∀ b i j, ∫ ω, ξ b ω i * ξ b ω j = C i j) →
  ∀ (hd_batch_gradient : ∀ ω i, g ω i = ((B : ℝ))⁻¹ * ∑ b, (G i + ξ b ω i)),
  ∀ (hd_quadratic_coefficients : a = ∑ i, G i ^ 2), ∀ (hd_quadratic_coefficients : c = ∑ i, ∑ j, G i * H i j * G j),
  ∀ (hd_quadratic_coefficients : T = ∑ i, ∑ j, H i j * C j i),
  (∀ ε : ℝ, ∫ ω, (L (fun i => θ0 i - ε * g ω i) - L θ0) = -ε * a + ε ^ 2 / 2 * (c + T / B)) ∧
  (0 < c → 0 ≤ T →
    (∀ ε : ℝ, ∀ (hd_other_step : ε ≠ a / c / (1 + T / c / B)),
      ∫ ω, (L (fun i => θ0 i - a / c / (1 + T / c / B) * g ω i) - L θ0)
        < ∫ ω, (L (fun i => θ0 i - ε * g ω i) - L θ0)) ∧
    ∫ ω, (L (fun i => θ0 i - a / c / (1 + T / c / B) * g ω i) - L θ0)
      = -(a ^ 2) / (2 * c) / (1 + T / c / B))) ∧
∀ (Δ pmax Bn Smin Emin : ℝ) (S : ℝ → ℝ), 0 < Δ → 0 < pmax → 0 < Bn →
  ∀ (hd_noise_scale_curve : ∀ B : ℝ, 0 < B → S B = Δ / (pmax / (1 + Bn / B))),
  ∀ (hd_noise_scale_curve : Smin = Δ / pmax), ∀ (hd_noise_scale_curve : Emin = Bn * Smin),
  (∀ B : ℝ, ∀ (hr_at_least_one_term : 0 < B),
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
    bounds=Bounds.EXACT,
    used_by=("calculus.Optimizer.weight_decay (coupled weight decay, "
             "wd = 2 ratio - lr, ratio = step / radius: the decay whose "
             "equilibrium weight norm is the weight's own scale, its init, or for a zero-initialised weight the grown "
             "scale = one update's; Assignment.weight_decay sets none on a sphere, where the radius replaces it; "
             "parameterize states assumptions.DECAY_STEP_STATIONARITY for every derived decay, with "
             "assumptions.DECAY_EQUILIBRIUM stated, or DECAY_EQUILIBRIUM_TANGENT decided where decay_tangent_momentum proves "
             "it)"),
    statement=("Principle: weight decay holds a weight at its own scale (equilibrium radius = init radius), rather "
               "than imposing a fixed per-step decay lr * wd. ASSUMPTIONS: coupled decay gives "
               "W_{t+1} = (1 - eta lambda) W_t - eta u_t, with per-step norm |u_t| = U. "
               "(a) If <W_t,u_t> = 0 at every step and U is constant, then, exactly for 0 < eta lambda < 2, "
               "|W_t|^2 - r*^2 = (1 - eta lambda)^(2t) (|W_0|^2 - r*^2), where "
               "r*^2 = eta^2 U^2 / (1 - (1 - eta lambda)^2), and |W_t|^2 -> r*^2. Orthogonality is exact "
               "for a current gradient of a scale-invariant weight, but momentum generally correlates u_t with "
               "updates already in W_t. (b) For eta U < r0, lambda = (1 - sqrt(1 - x)) / eta, "
               "x = (eta U/r0)^2, gives radius r0 and x/2 <= eta lambda <= x: within a factor 2 of "
               "(step/radius)^2/eta. (c) On a fixed-radius sphere, coupled decay only rescales lr: "
               "retract(W - eta (u + lambda W)) = retract(W - eta/(1-eta lambda) u); the sphere's radius "
               "therefore replaces weight decay. "
               "(d) CORRELATED STEPS: let a = 1-eta lambda, |a| < 1, <W_0,u_j> = 0, and "
               "<u_i,u_j> = U^2 rho_|i-j|, with rho_0 = 1, |rho_d| <= 1, and a stationary Toeplitz Gram from "
               "step 0 (zero-initialised EMAs and bias-corrected Adam require burn-in). Then "
               "|W_t|^2 = a^(2t)|W_0|^2 + eta^2 U^2 sum_(p,q<t) a^(p+q) rho_|p-q|, tending to "
               "eta^2 U^2 K_a/(1-a^2), K_a = 1 + 2 sum_(d>=1) a^d rho_d. This is valid in any real "
               "inner-product space; E = L^2(Omega) gives expectations when E<W_0,u_j> = 0. It directly covers "
               "W-independent gradients; its use in training, where gradients depend on W, is an "
               "assumption. For rho_d = kappa r^d (d >= 1), 0 <= r < 1, "
               "K_a = 1 + 2 kappa a r/(1-a r). "
               "Read off (a), not a proved part: no decay holds a radius below the step, as by (a) "
               "r*^2 = eta^2 U^2 / (1 - a^2) >= (eta U)^2 (by (d) the same with the step eta U sqrt(K)), so the "
               "engine reads step / radius <= 1 only; (b) covers eta U < r0, exponent 0 rests on 0 < lr wd < 1 "
               "(assumptions.DECAY_STEP_STATIONARITY). "
               "Exponent reading: the radius is the weight's entry scale sigma and step = eta U sqrt(K), the "
               "long-run step; U sqrt(K) is the total update contribution (TUC; Kosson et al.) norm for linear "
               "filters. K = Theta(1) is proved for W-independent i.i.d. mean zero gradients through a fixed-beta filter "
               "(a mean mu adds the lag-independent rho = mu^2 / E g^2 (beta = 0), so i.i.d. gradients uniform on "
               "{0, 2} give K = 1/(1-a)) and "
               "for tangent raw gradients through fixed-beta linear momentum (`decay_tangent_momentum`); in training "
               "it is stated (assumptions.DECAY_EQUILIBRIUM: frozen, alternating or biased-sign updates give "
               "K = Theta(1/(1-a)) or Theta(1-a), `decay_coherence_certificate`). Temporal coherence and the radial "
               "correlation it induces are one correction: K counts it once. On batch/duration axes, "
               "transforms linear in the momentum buffer given their normaliser (SGD and Adam, whose v uses raw "
               "gradients) have U sqrt(K) equal to injected-noise sqrt(tau), hence ratio = tau/2 and "
               "wd = tau-lr (sde.schedule reads `sde_decay_displacement` instead). Constant |u| is exact for Muon with an exact full-rank polar "
               "and approximate for Adam. Muon's normalisation instead fixes U, giving "
               "eta U sqrt(K) ~ eta/sqrt(1-beta); when 1-beta ~ tau this does not shrink with tau, so the SDE "
               "rules do not describe it (open). Reading (b) literally with per-step U would make wd off by K. "
               "For a zero-init weight the radius is its grown scale (one update's, mu), so ratio = 1 and wd = -lr, "
               "the lr * wd invariant behind calculus' radius=\"update\" default. The ratio is unchanged between "
               "stored and effective weights, so wd is gauge-invariant given the stored lr. A hidden matrix's decay "
               "is weaker by N^(2(mu-sigma)) than lr*wd = const."),
    terms=((("ratio", F(2)), ("lr", F(-1))),),
    lean_identity="""
(∀ {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E] (η wd U : ℝ) (W u : ℕ → E),
  ∀ (hd_decay_recursion : ∀ t, W (t + 1) = (1 - η * wd) • W t - η • u t),
  (∀ t, inner ℝ (W t) (u t) = 0) →
  (∀ t, ‖u t‖ = U) →
  0 < η * wd → η * wd < 2 →
  (∀ t : ℕ, ‖W t‖ ^ 2 - η ^ 2 * U ^ 2 / (1 - (1 - η * wd) ^ 2)
      = (1 - η * wd) ^ (2 * t) * (‖W 0‖ ^ 2 - η ^ 2 * U ^ 2 / (1 - (1 - η * wd) ^ 2))) ∧
  Filter.Tendsto (fun t => ‖W t‖ ^ 2) Filter.atTop (nhds (η ^ 2 * U ^ 2 / (1 - (1 - η * wd) ^ 2)))) ∧
(∀ (η U r0 wd : ℝ), 0 < η → 0 < U → 0 < r0 → η * U < r0 →
  ∀ (hd_equilibrium_solution : wd = (1 - Real.sqrt (1 - (η * U / r0) ^ 2)) / η),
  η ^ 2 * U ^ 2 / (1 - (1 - η * wd) ^ 2) = r0 ^ 2 ∧
  (η * U / r0) ^ 2 / 2 ≤ η * wd ∧ η * wd ≤ (η * U / r0) ^ 2 ∧ 0 < η * wd ∧ η * wd < 2) ∧
(∀ {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E] (W u : E) (η wd r : ℝ),
  0 ≤ η * wd → η * wd < 1 →
  (r / ‖W - η • (u + wd • W)‖) • (W - η • (u + wd • W))
    = (r / ‖W - (η / (1 - η * wd)) • u‖) • (W - (η / (1 - η * wd)) • u)) ∧
(∀ {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]
    (a η U : ℝ) (W u : ℕ → E) (ρ : ℕ → ℝ),
  ∀ (hd_decay_recursion : ∀ t, W (t + 1) = a • W t - η • u t),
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
  ∀ (hd_decay_recursion : ∀ t, W (t + 1) = a • W t - η • u t),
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
    rests=(DECAY_EQUILIBRIUM,),
)

_SPACE = "{E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]"
_K = "(1 - a ^ 2) * ‖W‖ ^ 2 / (η * ‖u‖) ^ 2"
_SHARE = "(η * ‖u‖ / ‖W‖)"
_RADIAL = "(inner ℝ W u / (‖W‖ * ‖u‖))"

WEIGHT_DECAY_STEADY_STATE = Claim(
    name="weight_decay_steady_state",
    used_by=("assumptions.DECAY_EQUILIBRIUM (at a live norm-steady step its K = Theta(1) needs no coherence premise "
             "where lr wd = Theta(1), calculus.Optimizer.weight_decay's radius=\"update\" horizon reading; under "
             "radius=\"init\" a radial share of the step share's order suffices. The engine still states the "
             "assumption)"),
    statement=("Coupled or decoupled decay W' = a W - eta u, 0 < a = 1 - lr wd < 1, with no orthogonality or "
               "correlation premise. Scope: (b) and (d) read one live norm-steady step, |a W - eta u| = |W| with "
               "u != 0 (W = u = 0, the collapse attractor, is norm-steady and excluded; (d) also needs W != 0); the "
               "steady radius (1 - a^2) |W|^2 = (eta |u|)^2 is exact only at a live tangent step (<W,u> = 0: an "
               "exactly scale-invariant weight with a nonzero gradient, (d)); a group its signal holds sits at the "
               "fixed point (c) instead; (a) reads no steady step. (a) Pathwise, for eta >= 0 and steps eta u_t = a W_t - W_{t+1} with "
               "lo <= |u_t| <= U: "
               "max(|W_t|, |W_{t+1}|) >= eta lo / (1 + a) and |W_t| <= eta U / (1 - a) + a^t |W_0| at every t. "
               "(b) With K = (1 - a^2) |W|^2 / (eta |u|)^2, lr wd >= delta gives delta / 2 <= K <= 2 / delta: "
               "K = Theta(1) at lr wd = Theta(1), whatever that step's radial share (from the band "
               "(1 - a) / (1 + a) <= K <= (1 + a) / (1 - a), which is `decay_coherence_certificate` (b) and is not "
               "restated). (c) The fixed point, where decay balances the update: W = (1 - eta wd) W - eta u iff "
               "wd W = -u, of radius |u| / |wd| (for wd > 0 the band's top, independent of lr). (d) On the step share "
               "s = eta |u| / |W| and radial share c = <W,u> / (|W| |u|): 1 - a^2 = s^2 - 2 a c s exactly "
               "(`decay_radius_branches` (b) at q = s), so c < s / (2 a), lr wd >= a (-c) s, K = 1 at c = 0, and "
               "-C s <= c <= s / 4 gives s^2 / 4 <= lr wd <= (1 + 2 C) s^2: a norm-steady step then has "
               "lr wd = Theta(s^2) when the radial share is of the step share's order (any balance has "
               "c / s = -(K - 1) / (2 a), `decay_coherence_certificate` (b); a one-pole momentum step's "
               "K = (1 + a beta) / (1 - a beta), `decay_tangent_momentum`, gives c / s = -beta / (1 - a beta), so it "
               "needs C of order 1 / (1 - beta)), and a negative share beyond that order excludes it (a witness in C "
               "has "
               "c = 0). (e) s, c and the recursion are unchanged under (W, u) -> (kappa W, kappa u), kappa != 0: "
               "stored against effective weights. Not covered: that training reaches a norm-steady state, whether "
               "one exists for a product group with no signal (it has thresholds), a two-sided pathwise size of |u_t| "
               "((a) takes it as given; assumptions.DECAY_STEP_STATIONARITY states only E|u_t|^2 -> U^2), and the radial share under radius=\"init\"."),
    terms=(),
    lean_identity=f"""
(∀ {_SPACE} (a η lo U : ℝ) (W : ℕ → E),
  ∀ (hp_decay_step_stationarity : 0 < a) (hp_decay_step_stationarity : a < 1) (hd_learning_rate : 0 ≤ η)
    (hd_step_bounds : ∀ t, η * lo ≤ ‖a • W t - W (t + 1)‖) (hd_step_bounds : ∀ t, ‖a • W t - W (t + 1)‖ ≤ η * U),
  ∀ t, η * lo / (1 + a) ≤ max ‖W t‖ ‖W (t + 1)‖ ∧ ‖W t‖ ≤ η * U / (1 - a) + a ^ t * ‖W 0‖) ∧
(∀ {_SPACE} (a η : ℝ) (W u : E),
  ∀ (hp_decay_step_stationarity : 0 < a) (hp_decay_step_stationarity : a < 1) (hd_learning_rate : 0 < η)
    (hd_live_step : u ≠ 0) (hd_norm_steady_step : ‖a • W - η • u‖ = ‖W‖)
    (δ : ℝ) (hd_decay_rate_floor : 0 < δ) (hd_decay_rate_floor : δ ≤ 1 - a),
  δ / 2 ≤ {_K} ∧ {_K} ≤ 2 / δ) ∧
(∀ {_SPACE} (η wd : ℝ) (W u : E), ∀ (hd_learning_rate : η ≠ 0),
  (W = (1 - η * wd) • W - η • u ↔ wd • W = -u) ∧
  (∀ (hd_fixed_point : W = (1 - η * wd) • W - η • u), |wd| * ‖W‖ = ‖u‖)) ∧
(∀ {_SPACE} (a η : ℝ) (W u : E),
  ∀ (hp_decay_step_stationarity : 0 < a) (hp_decay_step_stationarity : a < 1) (hd_learning_rate : 0 < η)
    (hd_live_step : W ≠ 0) (hd_live_step : u ≠ 0) (hd_norm_steady_step : ‖a • W - η • u‖ = ‖W‖),
  1 - a ^ 2 = {_SHARE} ^ 2 - 2 * a * {_RADIAL} * {_SHARE} ∧
  {_RADIAL} < {_SHARE} / (2 * a) ∧
  a * -{_RADIAL} * {_SHARE} ≤ 1 - a ∧
  (∀ (hd_tangent_step : inner ℝ W u = 0), (1 - a ^ 2) * ‖W‖ ^ 2 = (η * ‖u‖) ^ 2) ∧
  (∀ (C : ℝ) (hd_radial_share_window : 0 ≤ C) (hd_radial_share_window : -(C * {_SHARE}) ≤ {_RADIAL})
      (hd_radial_share_window : {_RADIAL} ≤ {_SHARE} / 4),
    {_SHARE} ^ 2 / 4 ≤ 1 - a ∧ 1 - a ≤ (1 + 2 * C) * {_SHARE} ^ 2)) ∧
(∀ {_SPACE} (κ a η : ℝ) (W u : E), ∀ (hd_gauge_rescaling : κ ≠ 0),
  κ • (a • W - η • u) = a • (κ • W) - η • (κ • u) ∧
  η * ‖κ • u‖ / ‖κ • W‖ = η * ‖u‖ / ‖W‖ ∧
  inner ℝ (κ • W) (κ • u) / (‖κ • W‖ * ‖κ • u‖) = inner ℝ W u / (‖W‖ * ‖u‖))
""",
    rests=(DECAY_STEP_STATIONARITY,),
)

CLAIMS: tuple[Claim, ...] = (
    SDE_STEPS, SDE_GRADIENT_NOISE, SDE_MOMENT_CANDIDATE, SDE_TRANSFORM_RESPONSE,
    SDE_FIXED_MEAN_RESPONSE, SDE_FIXED_INTEGRATED_COVARIANCE, SDE_FIXED_MATCHING,
    SDE_HORIZON_RESPONSE, SDE_DECAY_DISPLACEMENT, SDE_FILTERED_NOISE, SDE_STEP_RMS, SDE_STEP_DIFFUSION,
    SDE_BETA_CLOCK,
    GRADIENT_NOISE_SCALE,
    WEIGHT_DECAY_EQUILIBRIUM, WEIGHT_DECAY_STEADY_STATE,
)

# further Lean theorems (e.g. bridge lemmas about this area's ops) whose axioms the tests check; the first witness is
# `weight_decay_equilibrium`'s part (a) only, the second both ends of the norm-steady radius band and an
# orthogonal steady step
EXTRA_THEOREMS: tuple[str, ...] = ("weight_decay_equilibrium_nonvacuous", "weight_decay_steady_state_attained")

# the claims, exported by name from `tensor_engine.claims`
__all__ = claim_exports(globals())


PROGRAM_FORMS = tuple(c for c in CLAIMS if c.terms and c.name.startswith("sde_") and c is not SDE_GRADIENT_NOISE)


def extra_generated_files():
    """Compile the schedule's linear forms directly from the claim terms."""
    from pathlib import Path

    lines = ["/- GENERATED by `python -m tensor_engine.claims --write` from the schedule claims. -/",
             "import TensorEngine.Rules.Exp", "", "namespace TensorEngine.Core.Time.Forms", "",
             "open TensorEngine.Rules", ""]
    for claim in PROGRAM_FORMS:
        (terms,) = claim.terms
        args = " ".join(name for name, _ in terms)
        lines.append(f"def {claim.name[4:]} ({args} : Exp) : Exp :=")
        expression = ""
        for name, coefficient in terms:
            term = name if abs(coefficient) == 1 else f"(Exp.smul ({abs(coefficient)}) {name})"
            if expression:
                expression += " + " if coefficient > 0 else " - "
            elif coefficient < 0:
                expression = "Exp.neg "
            expression += term
        lines.extend([f"  {expression}", ""])
    lines.append("end TensorEngine.Core.Time.Forms")
    path = Path(__file__).resolve().parents[2] / "formal" / "TensorEngine" / "Core" / "TimeForms.lean"
    return {path: "\n".join(lines) + "\n"}

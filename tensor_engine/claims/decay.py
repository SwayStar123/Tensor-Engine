"""Weight-decay equilibrium coherence (P46): when the derived decay's K_a = Theta(1) premise
(`assumptions.DECAY_EQUILIBRIUM`) holds, and witnesses where it fails.

Coupled decay W_{t+1} = a W_t - eta u_t, a = 1 - lr wd. The rule reads the radius R^2 = (eta U)^2 K_a / (1 - a^2) with
K_a = Theta(1); the energy balance ties K_a to the radial share c_eff = <W,u> / (R U). `decay_box` bounds the
transient, |W_t - a^t W_0| <= eta U (1 - a^t) / (1 - a), and inverts the horizon and fixed-point crossovers.

Lean: statements generated into `formal/TensorEngine/Generated/Decay.lean`; proofs in
`formal/TensorEngine/Proofs/Decay.lean`."""
from __future__ import annotations

from .core import Claim, claim_exports
from .. import assumptions

AREA = "Decay"
LEAN_IMPORTS = ("Mathlib.Analysis.InnerProductSpace.LinearMap",
                "Mathlib.Analysis.SpecialFunctions.Pow.Real", "Mathlib.Analysis.SpecialFunctions.Sqrt",
                "Mathlib.Basic.Real.Sign")
LEAN_OPENS = ("Filter", "Topology")
EXTRA_THEOREMS = ("decay_tangent_momentum_witness",)

_SPACE = "{E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]"

DECAY_TANGENT_MOMENTUM = Claim(
    name="decay_tangent_momentum",
    discharges=("decay equilibrium on a scale-invariant weight",),
    used_by=("assumptions.DECAY_EQUILIBRIUM_TANGENT (decided at the use: parameterization.parameterize records it "
             "where rescaling.scale_invariant finds an exact one-parameter gauge per copy and the step is an unweighted "
             "one-pole linear filter with pole beta in [0, 1)) and assumptions.DECAY_EQUILIBRIUM (its special case)"),
    statement=("(a) A loss invariant under W -> s W (s > 0) and differentiable at W with gradient g has <W, g> = 0. "
               "(b) Coupled decay W_{t+1} = a W_t - eta m_t with linear momentum m_{t+1} = beta m_t + c g_{t+1} and "
               "tangent raw gradients (<W_t, g_t> = 0) gives P_{t+1} = beta (a P_t - eta n_t) and S_{t+1} = a^2 S_t - "
               "2 a eta P_t + eta^2 n_t, P = <W, m>, S = |W|^2, n = |m|^2. (c) These linear recursions with "
               "0 < a < 1, 0 <= beta < 1 and n_t -> U^2 give P_t -> -beta eta U^2 / (1 - a beta) and S_t -> eta^2 U^2 "
               "K / (1 - a^2), K = (1 + a beta) / (1 - a beta): pathwise when |m_t|^2 -> U^2, and for the "
               "expectations when E|m_t|^2 -> U^2 (the recursions hold pathwise and are linear). (d) Then c = -beta "
               "sqrt((1 - a^2) / (1 - a^2 beta^2)) and 1 <= K <= (1 + beta) / (1 - beta) at every a: fixed beta keeps "
               "K = Theta(1) (beta = 0: the exact orthogonal case, K = 1). Witness: an exact rotating orbit in C at "
               "a = 3/5, beta = 4/5."),
    terms=(),
    lean_identity=f"""
(∀ {_SPACE} (L : E → ℝ) (W g : E),
  HasFDerivAt L (innerSL ℝ g) W → ∀ (hf_scale_invariant : ∀ s : ℝ, 0 < s → L (s • W) = L W), inner ℝ W g = 0) ∧
(∀ {_SPACE} (a β η c : ℝ) (W m g : ℕ → E),
  ∀ (hd_decay_recursion : ∀ t, W (t + 1) = a • W t - η • m t),
  ∀ (hd_moment_update : ∀ t, m (t + 1) = β • m t + c • g (t + 1)),
  (∀ t, inner ℝ (W t) (g t) = 0) →
  ∀ t, inner ℝ (W (t + 1)) (m (t + 1)) = β * (a * inner ℝ (W t) (m t) - η * ‖m t‖ ^ 2) ∧
    ‖W (t + 1)‖ ^ 2 = a ^ 2 * ‖W t‖ ^ 2 - 2 * a * η * inner ℝ (W t) (m t) + η ^ 2 * ‖m t‖ ^ 2) ∧
(∀ (a β η U : ℝ) (P S n : ℕ → ℝ),
  ∀ (hd_decay_statistics : ∀ t, P (t + 1) = β * (a * P t - η * n t)),
  ∀ (hd_decay_statistics : ∀ t, S (t + 1) = a ^ 2 * S t - 2 * a * η * P t + η ^ 2 * n t),
  Tendsto n atTop (𝓝 (U ^ 2)) →
  0 < a → a < 1 → ∀ (hf_rendered_beta : 0 ≤ β) (hf_rendered_beta : β < 1),
  Tendsto P atTop (𝓝 (-(β * η * U ^ 2) / (1 - a * β))) ∧
  Tendsto S atTop (𝓝 (η ^ 2 * U ^ 2 * ((1 + a * β) / (1 - a * β)) / (1 - a ^ 2)))) ∧
(∀ (a β η U : ℝ), 0 < a → a < 1 → ∀ (hf_rendered_beta : 0 ≤ β) (hf_rendered_beta : β < 1), 0 < η → 0 < U →
  -(β * η * U ^ 2) / (1 - a * β) /
      (Real.sqrt (η ^ 2 * U ^ 2 * ((1 + a * β) / (1 - a * β)) / (1 - a ^ 2)) * U)
    = -β * Real.sqrt ((1 - a ^ 2) / (1 - a ^ 2 * β ^ 2)) ∧
  1 ≤ (1 + a * β) / (1 - a * β) ∧ (1 + a * β) / (1 - a * β) ≤ (1 + β) / (1 - β))
""",
)

DECAY_COHERENCE_CERTIFICATE = Claim(
    name="decay_coherence_certificate",
    used_by=("assumptions.DECAY_EQUILIBRIUM (the radial share c_eff its K_a = Theta(1) premise is equivalent to, and "
             "the attained extremes of K_a refuting it in general)"),
    statement=("(a) One step: |a W - eta u|^2 = a^2 |W|^2 - 2 a eta <W,u> + eta^2 |u|^2. (b) A stationary balance "
               "(1 - a^2) R^2 + 2 a eta M = eta^2 U^2 (R, U > 0, 0 < a < 1) with K = (1 - a^2) R^2 / (eta U)^2 gives "
               "M / (R U) = -sqrt(1 - a^2) (K - 1) / (2 a sqrt K); with |M| <= R U, "
               "(1 - a) / (1 + a) <= K <= (1 + a) / (1 - a). (c) Both bounds are attained: a frozen update u_t = u "
               "gives |W_t|^2 -> eta^2 |u|^2 / (1 - a)^2 (K = (1 + a)/(1 - a) = (2N - d)/d at a = 1 - d/N), an "
               "alternating one u_t = (-1)^t u gives eta^2 |u|^2 / (1 + a)^2 (K = (1 - a)/(1 + a)). (d) A numeric "
               "witness, not a theorem about the sign update: unbiased noise xi = -3 w.p. 3/4, 9 w.p. 1/4 makes "
               "sign(x + xi) average -1/2 on |x| <= 2, and the assumed mean recursion mu_{t+1} = a mu_t + eta/2 tends "
               "to eta / (2 (1 - a)), 1/2 at eta = 1 - a = 1/N."),
    terms=(),
    lean_identity=f"""
(∀ {_SPACE} (a η : ℝ) (W u : E),
  ‖a • W - η • u‖ ^ 2 = a ^ 2 * ‖W‖ ^ 2 - 2 * a * η * inner ℝ W u + η ^ 2 * ‖u‖ ^ 2) ∧
(∀ (a η U R M K : ℝ), 0 < a → a < 1 → 0 < η → 0 < U → 0 < R →
  (1 - a ^ 2) * R ^ 2 + 2 * a * η * M = η ^ 2 * U ^ 2 →
  ∀ (hd_decay_coherence : K = (1 - a ^ 2) * R ^ 2 / (η ^ 2 * U ^ 2)),
  M / (R * U) = -Real.sqrt (1 - a ^ 2) * (K - 1) / (2 * a * Real.sqrt K) ∧
  (|M| ≤ R * U → (1 - a) / (1 + a) ≤ K ∧ K ≤ (1 + a) / (1 - a))) ∧
(∀ {_SPACE} (a η : ℝ) (u : E) (W : ℕ → E), 0 < a → a < 1 →
  (∀ (hd_decay_recursion : ∀ t, W (t + 1) = a • W t - η • u),
    Tendsto (fun t => ‖W t‖ ^ 2) atTop (𝓝 (η ^ 2 * ‖u‖ ^ 2 / (1 - a) ^ 2))) ∧
  (∀ (hd_decay_recursion : ∀ t, W (t + 1) = a • W t - η • ((-1 : ℝ) ^ t • u)),
    Tendsto (fun t => ‖W t‖ ^ 2) atTop (𝓝 (η ^ 2 * ‖u‖ ^ 2 / (1 + a) ^ 2)))) ∧
(∀ (N d : ℝ), 0 < d → d < N → (1 + (1 - d / N)) / (1 - (1 - d / N)) = (2 * N - d) / d) ∧
((3 / 4 : ℝ) * (-3) + 1 / 4 * 9 = 0 ∧
  ∀ x : ℝ, |x| ≤ 2 → (3 / 4 : ℝ) * Real.sign (x - 3) + 1 / 4 * Real.sign (x + 9) = -1 / 2) ∧
(∀ (a η : ℝ) (μ : ℕ → ℝ), 0 < a → a < 1 → ∀ (hd_decay_statistics : ∀ t, μ (t + 1) = a * μ t + η / 2),
  Tendsto μ atTop (𝓝 (η / (2 * (1 - a)))))
""",
)

DECAY_RADIUS_BRANCHES = Claim(
    name="decay_radius_branches",
    used_by=("assumptions.DECAY_EQUILIBRIUM (what a nonzero radial share c does to the radius and to the decay that "
             "would restore it; calculus.Optimizer.weight_decay reads K_a = Theta(1), i.e. c_eff = O(sqrt(1 - a)))"),
    statement=("(a) With a constant radial share c, the balance R^2 = a^2 R^2 - 2 a eta c R U + eta^2 U^2 (R >= 0, "
               "0 < a < 1) has R = r_perp (sqrt(1 + z^2) - z), r_perp = eta U / sqrt(1 - a^2), z = a c / sqrt(1 - a^2). "
               "(b) At a target radius r0 with q = eta U / r0 in (0, 1) and |c| <= 1, a balances iff "
               "a = q c +- sqrt(1 - q^2 (1 - c^2)); the - branch has a < 0, and the + branch has nonnegative decay "
               "(a <= 1) iff c <= q / 2: a dominant positive share has no nonnegative-decay repair."),
    terms=(),
    lean_identity="""
(∀ (a η U c R : ℝ), 0 < a → a < 1 → 0 < η → 0 < U → 0 ≤ R →
  R ^ 2 = a ^ 2 * R ^ 2 - 2 * a * η * c * R * U + η ^ 2 * U ^ 2 →
  R = η * U / Real.sqrt (1 - a ^ 2) *
    (Real.sqrt (1 + (a * c / Real.sqrt (1 - a ^ 2)) ^ 2) - a * c / Real.sqrt (1 - a ^ 2))) ∧
(∀ (q c a : ℝ), 0 < q → q < 1 → |c| ≤ 1 →
  ((1 = a ^ 2 - 2 * a * c * q + q ^ 2 ↔
      a = q * c + Real.sqrt (1 - q ^ 2 * (1 - c ^ 2)) ∨ a = q * c - Real.sqrt (1 - q ^ 2 * (1 - c ^ 2))) ∧
    q * c - Real.sqrt (1 - q ^ 2 * (1 - c ^ 2)) < 0 ∧
    (q * c + Real.sqrt (1 - q ^ 2 * (1 - c ^ 2)) ≤ 1 ↔ c ≤ q / 2)))
""",
)

DECAY_ADAM_TANGENT_ORBIT = Claim(
    name="decay_adam_tangent_orbit",
    used_by=("assumptions.DECAY_EQUILIBRIUM (refutes protection by raw-gradient tangency and a fixed positive Adam "
             "eps: the reason a scale-invariant Adam weight stays stated)"),
    statement=("A stationary-buffer Adam orbit (fixed 0 <= beta1, beta2 < 1, eps > 0; buffers at their stationary "
               "values, bias corrections at their limit 1) under coupled decay W' = a W - eta u, 0 < a < 1, on the "
               "scale-invariant loss F(x, y) = log(y^2 / x^2) / 2: (i) for x, y != 0 its partial derivatives are -1/x "
               "and 1/y, and F(s x, s y) = F(x, y) for s != 0; (ii) with kappa = (1 - beta1) / (1 + beta1), H, b > 0 "
               "solving (1 - a) H (1 + eps H) = eta and (1 + a) b (1 + eps b) = eta kappa (positive roots, which "
               "exist for eta > 0), x_t = H, y_t = (-1)^t b, m = (-1/H, kappa (-1)^t / b), v = (1/H^2, 1/b^2) satisfy "
               "at every t the tangency of (i)'s gradient, the buffer recurrences m' = beta1 m + (1 - beta1) g(W'), "
               "v' = beta2 v + (1 - beta2) g(W')^2, and W' = a W - eta u with u = m / (sqrt(v) + eps) = "
               "(-1/(1 + eps H), (-1)^t kappa / (1 + eps b)), exactly. The x update is frozen "
               "(K = (1 + a)/(1 - a), `decay_coherence_certificate`) and the radial work <W_t, u_t> = "
               "-H/(1 + eps H) + kappa b/(1 + eps b) is the same at every step (P46 open answer, item 4). Not covered: "
               "Adam from zero buffers with bias correction (`Ops.adamUpdate`), which reaches the orbit's buffers only "
               "in the limit; the executed step from the stationary state is tests/test_weight_decay.py's."),
    terms=(),
    lean_identity="""
(∀ (x y : ℝ) (hd_orbit_domain : x ≠ 0) (hd_orbit_domain : y ≠ 0),
  HasDerivAt (fun x' : ℝ => Real.log (y ^ 2 / x' ^ 2) / 2) (-1 / x) x ∧
  HasDerivAt (fun y' : ℝ => Real.log (y' ^ 2 / x ^ 2) / 2) (1 / y) y ∧
  ∀ (s : ℝ) (hd_orbit_domain : s ≠ 0), Real.log ((s * y) ^ 2 / (s * x) ^ 2) / 2 = Real.log (y ^ 2 / x ^ 2) / 2) ∧
(∀ (a η ε κ : ℝ), 0 < a → a < 1 → 0 < ε → 0 < η → 0 < κ →
  ∃ H b : ℝ, 0 < H ∧ 0 < b ∧ (1 - a) * H * (1 + ε * H) = η ∧ (1 + a) * b * (1 + ε * b) = η * κ) ∧
(∀ (a η ε β₁ β₂ κ H b : ℝ), 0 < a → a < 1 → 0 < ε → ∀ (hf_optimizer_betas : 0 ≤ β₁) (hf_optimizer_betas : β₁ < 1)
  (hf_optimizer_betas : 0 ≤ β₂) (hf_optimizer_betas : β₂ < 1) (hd_witness_size : 0 < H) (hd_witness_size : 0 < b),
  ∀ (hd_orbit_parameters : κ * (1 + β₁) = 1 - β₁) (hd_orbit_parameters : (1 - a) * H * (1 + ε * H) = η)
    (hd_orbit_parameters : (1 + a) * b * (1 + ε * b) = η * κ),
  ∀ t : ℕ,
    let σ : ℝ := (-1) ^ t
    let σ' : ℝ := (-1) ^ (t + 1)
    let ux : ℝ := -1 / H / (Real.sqrt (1 / H ^ 2) + ε)
    let uy : ℝ := κ * σ / b / (Real.sqrt (1 / b ^ 2) + ε)
    H * (-1 / H) + σ * b * (1 / (σ * b)) = 0 ∧
    -1 / H = β₁ * (-1 / H) + (1 - β₁) * (-1 / H) ∧
    κ * σ' / b = β₁ * (κ * σ / b) + (1 - β₁) * (1 / (σ' * b)) ∧
    1 / H ^ 2 = β₂ * (1 / H ^ 2) + (1 - β₂) * (-1 / H) ^ 2 ∧
    1 / b ^ 2 = β₂ * (1 / b ^ 2) + (1 - β₂) * (1 / (σ * b)) ^ 2 ∧
    H = a * H - η * ux ∧ σ' * b = a * (σ * b) - η * uy ∧
    ux = -1 / (1 + ε * H) ∧ H * ux + σ * b * uy = -H / (1 + ε * H) + κ * b / (1 + ε * b))
""",
)

DECAY_BOX = Claim(
    name="decay_box",
    used_by=("decay_reading.readings (the crossovers `edge` and `fixed_at`), decay_reading.holds_at (the rendered "
             "range, at the actual share), the `Stated` records DECAY_BOX and DECAY_FIXED_POINT; a comparison under "
             "the unit normalization of U and the init, the policy `DECAY_BOX` states"),
    statement=("(a) Coupled decay W_{t+1} = a W_t - eta u_t (0 <= a < 1, eta >= 0) with |u_t| <= U stays in the box "
               "|W_t - a^t W_0| <= eta U (1 - a^t) / (1 - a), d = 1 - a = lr wd; (b) attained at every t by the scalar "
               "history W_0 = 0, u_t = U, for every such a, eta, U >= 0. (c) For a retention q in (0, 1) and wd > 0, "
               "(1 - q) / q <= wd iff q >= 1 / (1 + wd): the horizon edge at r = 1. (d) With P = P0 r^-rho, "
               "P0 = 1 / wd (wd, rho, r > 0), the retained init q is at least the box term P (1 - q) iff "
               "r >= ((1 - q) / (q wd))^(1/rho). (e) The exact retention (1 - d r^-rho)^K (K, r > 0, d r^-rho < 1) "
               "is at most t in (0, 1) iff r^rho <= d / (1 - t^(1/K))."),
    terms=(),
    lean_identity="""
(∀ {E : Type*} [NormedAddCommGroup E] [NormedSpace ℝ E] (a η U : ℝ) (W u : ℕ → E), 0 ≤ a → a < 1 → 0 ≤ η →
  ∀ (hp_decay_box : ∀ t, ‖u t‖ ≤ U) (hd_decay_recursion : ∀ t, W (t + 1) = a • W t - η • u t),
  ∀ t, ‖W t - a ^ t • W 0‖ ≤ η * U * (1 - a ^ t) / (1 - a)) ∧
(∀ (a η U : ℝ), 0 ≤ a → a < 1 → 0 ≤ η → ∀ (hd_norm_envelope : 0 ≤ U),
  ∃ W : ℕ → ℝ, W 0 = 0 ∧ (∀ t, W (t + 1) = a * W t - η * U) ∧
    ∀ t, |W t - a ^ t * W 0| = η * U * (1 - a ^ t) / (1 - a)) ∧
(∀ (wd q : ℝ) (hf_decay_crossover : 0 < wd) (hf_decay_crossover : 0 < q) (hf_decay_crossover : q < 1),
  ((1 - q) / q ≤ wd ↔ 1 / (1 + wd) ≤ q)) ∧
(∀ (wd ρ q r : ℝ) (hf_decay_crossover : 0 < wd) (hf_decay_crossover : 0 < ρ) (hf_decay_crossover : 0 < q)
  (hf_decay_crossover : q < 1) (hd_positive_scale_base : 0 < r),
  (1 / wd * r ^ (-ρ) * (1 - q) ≤ q ↔ ((1 - q) / (q * wd)) ^ (1 / ρ) ≤ r)) ∧
(∀ (d ρ K t r : ℝ) (hf_declared_decay_run : 0 < K) (hf_decay_crossover : 0 < t) (hf_decay_crossover : t < 1)
  (hd_positive_scale_base : 0 < r) (hf_rendered_decay : d * r ^ (-ρ) < 1),
  ((1 - d * r ^ (-ρ)) ^ K ≤ t ↔ r ^ ρ ≤ d / (1 - t ^ (1 / K))))
""",
    rests=(assumptions.DECAY_BOX, assumptions.DECAY_FIXED_POINT),
)

CLAIMS = (DECAY_TANGENT_MOMENTUM, DECAY_COHERENCE_CERTIFICATE, DECAY_RADIUS_BRANCHES, DECAY_ADAM_TANGENT_ORBIT,
          DECAY_BOX)

__all__ = claim_exports(globals())

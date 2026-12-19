"""The widened sign Stein bound (P41): a sign-like update's action on its tested input as a sum over fan-in of
Z_j = x_j sign(G_j), G_j = c x_j + R_j. What the second moment, a fixed-probability small ball, and the coherent-regime
high-probability bound need; the exact response law; the Gaussian P_eff; and the counterexamples to the stronger
readings `assumptions.TESTED_USE_NONCANCELLATION` and `assumptions.CONDITIONAL_GAUSSIAN_UPDATE_COHERENCE` once made.

Not formalised (Mathlib reach): the scalar response bound q1 |c| / sqrt(v + kappa c^2) <= |mu| <= q2 |c| / sqrt(v)
under conditional symmetry and small-ball / log-concave remainders, the odd-moment sign and tau interpretations,
the median versions, and the tanh asymptotics (tested by quadrature in `tests/test_sign_response.py`). The tested-use
assumption instead instantiates the moment theorems with the actual response, rho = |mu| and a = b = 1.

Lean: statements generated into `formal/TensorEngine/Generated/SignStein.lean`; proofs in
`formal/TensorEngine/Proofs/SignStein.lean` (lemmas under `formal/TensorEngine/Proofs/SignStein/`)."""
from __future__ import annotations

from .core import PROBABILITY, Claim, claim_exports
from ..assumptions import CONDITIONAL_GAUSSIAN_UPDATE_COHERENCE

AREA = "SignStein"
LEAN_IMPORTS: tuple[str, ...] = ("TensorEngine.Proofs.AdamPositions.Witness",)
LEAN_OPENS = ("MeasureTheory", "ProbabilityTheory")
EXTRA_THEOREMS: tuple[str, ...] = ()

_TERMS = ("Z_j = x_j sign(G_j) is input coordinate j's term of one output row's action y = sum_j Z_j of a sign update "
          "on its tested input (n = fan-in), with reference response scale rho >= 0 and D = n + n^2 rho^2. "
          "For `assumptions.TESTED_USE_NONCANCELLATION`, assume a common mean mu = E Z_j across the n terms, "
          "take s mu = |mu|, rho = |mu| and a = b = 1: D = n + n^2/P_sign with response count P_sign = mu^-2 "
          "(infinite at mu = 0). ")

SIGN_RESPONSE_SUM = Claim(
    name="sign_response_sum",
    used_by=("assumptions.CONDITIONAL_GAUSSIAN_UPDATE_COHERENCE (the coherence a sign update's action reads is the actual "
             "response mu, P_sign = mu^-2, not the covariance P_eff)"),
    statement=("For pairs (x_j, G_j) independent across j (any law within a pair), E x_j^2 = 1, G_j != 0 almost "
               "surely and the common actual response mu = E[x_j sign G_j]: E (sum_j x_j sign G_j)^2 = n + n (n - 1) "
               "mu^2 exactly. So the coherent term is governed by mu (P_sign = mu^-2, infinite at mu = 0); the "
               "Gaussian model's mu = sqrt(2/pi) rho gives P_sign = (pi/2) P_eff (`sign_update_coherence`)."),
    terms=(),
    lean_identity=PROBABILITY + """
  {n : ℕ} (X G : Fin n → Ω → ℝ) (μ : ℝ),
  ∀ (hr_memlp_two : ∀ j, MemLp (X j) 2 volume) (hr_measurable : ∀ j, AEMeasurable (G j) volume),
  ∀ (hp_conditionally_gaussian_update_coherence :
    ∀ j k, j ≠ k → IndepFun (fun ω => (X j ω, G j ω)) (fun ω => (X k ω, G k ω)) volume),
  ∀ (hp_conditionally_gaussian_update_coherence : ∀ j, ∫ ω, X j ω ^ 2 = 1)
    (hp_conditionally_gaussian_update_coherence : ∀ j, ∀ᵐ ω, G j ω ≠ 0)
    (hp_conditionally_gaussian_update_coherence : ∀ j, ∫ ω, X j ω * Real.sign (G j ω) = μ),
  ∫ ω, (∑ j, X j ω * Real.sign (G j ω)) ^ 2 = n + n * (n - 1) * μ ^ 2
""",
    rests=(CONDITIONAL_GAUSSIAN_UPDATE_COHERENCE,),
)

SIGN_SUM_SECOND_MOMENT = Claim(
    name="sign_sum_second_moment",
    used_by=("assumptions.TESTED_USE_NONCANCELLATION (its root-second-moment reading for independent coordinates; the "
             "bound under dependence)"),
    statement=(_TERMS + "(a) Z_j pairwise independent in L^2 with tau <= E Z_j^2 <= 1 (tau = 1 for atomless "
               "conditional laws, 1/2 under small-ball bounds alone: these interpretations are unformalised) and "
               "aligned means a rho <= s E Z_j <= b rho (s^2 = 1, a >= 0; inequalities are hypotheses): "
               "tau n + a^2 n (n - 1) rho^2 <= E y^2 <= n + b^2 n (n - 1) "
               "rho^2; (b) hence, for rho <= 1, A_* D <= E y^2 <= B_* D with A_* = min(tau/2, a^2), B_* = max(1, b^2); "
               "(c) without independence n^2 a^2 rho^2 <= E y^2 <= n^2 only. Identical laws are not needed."),
    terms=(),
    lean_identity="(" + PROBABILITY + """
  {n : ℕ} (Z : Fin n → Ω → ℝ) (s τ a b ρ : ℝ),
  ∀ (hr_memlp_two : ∀ j, MemLp (Z j) 2 volume), (∀ j k, j ≠ k → IndepFun (Z j) (Z k)) →
  ∀ (hd_response_sign : s ^ 2 = 1), 0 ≤ a → 0 ≤ ρ →
  (∀ j, τ ≤ ∫ ω, Z j ω ^ 2 ∧ ∫ ω, Z j ω ^ 2 ≤ 1) →
  (∀ j, a * ρ ≤ s * ∫ ω, Z j ω ∧ s * ∫ ω, Z j ω ≤ b * ρ) →
  τ * n + a ^ 2 * (n * (n - 1)) * ρ ^ 2 ≤ ∫ ω, (∑ j, Z j ω) ^ 2 ∧
    ∫ ω, (∑ j, Z j ω) ^ 2 ≤ n + b ^ 2 * (n * (n - 1)) * ρ ^ 2) ∧
(∀ (n : ℕ) (τ a b ρ H : ℝ), 0 ≤ τ → ρ ^ 2 ≤ 1 →
  τ * n + a ^ 2 * (n * (n - 1)) * ρ ^ 2 ≤ H → H ≤ n + b ^ 2 * (n * (n - 1)) * ρ ^ 2 →
  min (τ / 2) (a ^ 2) * (n + n ^ 2 * ρ ^ 2) ≤ H ∧ H ≤ max 1 (b ^ 2) * (n + n ^ 2 * ρ ^ 2)) ∧
""" + PROBABILITY + """
  {n : ℕ} (Z : Fin n → Ω → ℝ) (s a ρ : ℝ),
  ∀ (hr_memlp_two : ∀ j, MemLp (Z j) 2 volume) (hd_response_sign : s ^ 2 = 1), 0 ≤ a → 0 ≤ ρ →
  (∀ j, ∫ ω, Z j ω ^ 2 ≤ 1) → (∀ j, a * ρ ≤ s * ∫ ω, Z j ω) →
  (n : ℝ) ^ 2 * a ^ 2 * ρ ^ 2 ≤ ∫ ω, (∑ j, Z j ω) ^ 2 ∧ ∫ ω, (∑ j, Z j ω) ^ 2 ≤ (n : ℝ) ^ 2
""",
)

SIGN_SUM_SMALL_BALL = Claim(
    name="sign_sum_small_ball",
    used_by=("assumptions.TESTED_USE_NONCANCELLATION (the fixed-probability reading: a fixed fraction of the "
             "prediction with a fixed positive probability, independent coordinates or an aggregate certificate)"),
    statement=(_TERMS + "(a) For y in L^4 with central fourth moment E (y - E y)^4 <= K0 (E y^2)^2: E y^4 <= K_* "
               "(E y^2)^2, K_* = K0 + 2 sqrt K0 + 3. (b) Paley-Zygmund: if moreover A D <= E y^2, A D > 0, then for "
               "0 < lambda < 1, Pr(y^2 >= lambda A D) >= (1 - lambda)^2 / K_*. (c) Independent coordinates: Z_j "
               "independent in L^4 with E Z_j^2 <= 1, E Z_j^4 <= kappa and E Z_j E Z_j^3 >= 0 (conditional symmetry "
               "gives both odd moments the sign of c: unformalised) and tau n <= E y^2 (tau > 0) give (a)'s "
               "hypothesis with K0 = "
               "(kappa + 3) / tau^2. Under dependence (a) and (b) apply with an aggregate certificate in place of (c): "
               "E (y - E y)^4 <= K4 n^2 and E y^2 >= (tau - eta) n give K0 = K4 / (tau - eta)^2."),
    terms=(),
    lean_identity="(" + PROBABILITY + """
  (y : Ω → ℝ) (K0 : ℝ) (hr_memlp_four : MemLp y 4 volume), 0 ≤ K0 →
  ∫ ω, (y ω - ∫ ω', y ω') ^ 4 ≤ K0 * (∫ ω, y ω ^ 2) ^ 2 →
  ∫ ω, y ω ^ 4 ≤ (K0 + 2 * Real.sqrt K0 + 3) * (∫ ω, y ω ^ 2) ^ 2) ∧
(""" + PROBABILITY + """
  (y : Ω → ℝ) (A D K0 l : ℝ) (hr_memlp_four : MemLp y 4 volume), 0 ≤ K0 → 0 < A * D → A * D ≤ ∫ ω, y ω ^ 2 →
  ∫ ω, (y ω - ∫ ω', y ω') ^ 4 ≤ K0 * (∫ ω, y ω ^ 2) ^ 2 → ∀ (hd_small_ball_fraction : 0 < l)
    (hd_small_ball_fraction : l < 1),
  (1 - l) ^ 2 / (K0 + 2 * Real.sqrt K0 + 3) ≤ volume.real {ω | l * (A * D) ≤ y ω ^ 2}) ∧
""" + PROBABILITY + """
  {n : ℕ} (Z : Fin n → Ω → ℝ) (κ τ : ℝ), iIndepFun Z → ∀ (hr_memlp_four : ∀ j, MemLp (Z j) 4 volume),
  (∀ j, ∫ ω, Z j ω ^ 2 ≤ 1) → (∀ j, ∫ ω, Z j ω ^ 4 ≤ κ) → (∀ j, 0 ≤ (∫ ω, Z j ω) * ∫ ω, Z j ω ^ 3) →
  0 < τ → τ * n ≤ ∫ ω, (∑ j, Z j ω) ^ 2 →
  ∫ ω, (∑ j, Z j ω - ∫ ω', ∑ j, Z j ω') ^ 4 ≤ (κ + 3) / τ ^ 2 * (∫ ω, (∑ j, Z j ω) ^ 2) ^ 2
""",
)

SIGN_SUM_COHERENT = Claim(
    name="sign_sum_coherent",
    used_by=("assumptions.TESTED_USE_NONCANCELLATION (the coherent-regime high-confidence bound: "
             "n / P_sign >= 4 / delta, instantiated at a = 1 and rho = |mu|)"),
    statement=(_TERMS + "Z_j pairwise independent in L^2 with E Z_j^2 <= 1 and a rho <= s E Z_j (s^2 = 1, 0 < a <= 1), "
               "0 < delta <= 1: if n rho^2 >= 4 / (a^2 delta) then Pr(y^2 >= a^2 D / 8) >= 1 - delta "
               "(Chebyshev about E y, whose size is at least a n rho, against Var y <= n)."),
    terms=(),
    lean_identity=PROBABILITY + """
  {n : ℕ} (Z : Fin n → Ω → ℝ) (s a ρ δ : ℝ),
  ∀ (hr_memlp_two : ∀ j, MemLp (Z j) 2 volume), (∀ j k, j ≠ k → IndepFun (Z j) (Z k)) → ∀ (hd_response_sign : s ^ 2 = 1),
  0 < a → a ≤ 1 → ∀ (hd_confidence_level : 0 < δ) (hd_confidence_level : δ ≤ 1), 0 ≤ ρ →
  (∀ j, ∫ ω, Z j ω ^ 2 ≤ 1) → (∀ j, a * ρ ≤ s * ∫ ω, Z j ω) →
  4 ≤ a ^ 2 * δ * (n * ρ ^ 2) →
  1 - δ ≤ volume.real {ω | a ^ 2 / 8 * (n + n ^ 2 * ρ ^ 2) ≤ (∑ j, Z j ω) ^ 2}
""",
)

SIGN_NONCANCELLATION_COUNTEREXAMPLES = Claim(
    name="sign_noncancellation_counterexamples",
    used_by=("assumptions.TESTED_USE_NONCANCELLATION and assumptions.CONDITIONAL_GAUSSIAN_UPDATE_COHERENCE (what they no "
             "longer claim: every draw, scalar marginals alone, unbounded kurtosis)"),
    statement=("(a) Every-draw noncancellation is false: two independent Rademacher terms (independent Rademacher "
               "inputs, c = 0, symmetric remainders) sum to zero with probability exactly 1/2, so no positive "
               "threshold is exceeded with probability above 1/2. (b) The kappa^-1/2 order is necessary: x = +-sqrt K "
               "with probability 1/(2K) each and 0 otherwise (E x^2 = 1, E x^4 = K), c = 1, any remainder in "
               "(-sqrt 3, sqrt 3) (variance 1 when uniform): mu = K^-1/2 for K >= 3, so mu / rho = sqrt(2/K), "
               "rho = |c| / sqrt(c^2 + v) here. (c) "
               "Scalar marginals do not give noncancellation under dependence: iid Rademacher X_j, n = 2m, balanced "
               "signs eps_j, one shared remainder R (R_j = eps_j X_j R; every scalar law meets the scalar hypotheses): "
               "y = n 1{|R| < c} for |R| != c, and for R uniform on [-sqrt 3, sqrt 3], Pr(|R| < c) = c / sqrt 3 "
               "(0 < c <= sqrt 3), so at c = n^-1/2 (covariance count n + 1) Pr(y != 0) = (3n)^-1/2 -> 0."),
    terms=(),
    lean_identity="(" + PROBABILITY + """
  (Z₁ Z₂ : Ω → ℝ), IndepFun Z₁ Z₂ → ∀ (hr_measurable : Measurable Z₁) (hr_measurable : Measurable Z₂),
  volume.real {ω | Z₁ ω = 1} = 1 / 2 → volume.real {ω | Z₁ ω = -1} = 1 / 2 →
  volume.real {ω | Z₂ ω = 1} = 1 / 2 → volume.real {ω | Z₂ ω = -1} = 1 / 2 →
  volume.real {ω | Z₁ ω + Z₂ ω = 0} = 1 / 2 ∧ ∀ (θ : ℝ) (hd_positive_tolerance : 0 < θ),
    volume.real {ω | θ ≤ (Z₁ ω + Z₂ ω) ^ 2} ≤ 1 / 2) ∧
(∀ K : ℝ, 3 ≤ K →
  1 / (2 * K) + 1 / (2 * K) + (1 - 1 / K) = 1 ∧
  1 / (2 * K) * Real.sqrt K ^ 2 + 1 / (2 * K) * (-Real.sqrt K) ^ 2 + (1 - 1 / K) * 0 ^ 2 = 1 ∧
  1 / (2 * K) * Real.sqrt K ^ 4 + 1 / (2 * K) * (-Real.sqrt K) ^ 4 + (1 - 1 / K) * 0 ^ 4 = K ∧
  ∀ r : ℝ, |r| < Real.sqrt 3 →
    1 / (2 * K) * (Real.sqrt K * Real.sign (Real.sqrt K + r))
      + 1 / (2 * K) * (-Real.sqrt K * Real.sign (-Real.sqrt K + r)) + (1 - 1 / K) * (0 * Real.sign (0 + r))
      = 1 / Real.sqrt K ∧
    (1 / Real.sqrt K) / (1 / Real.sqrt (1 ^ 2 + 1)) = Real.sqrt (2 / K)) ∧
(∀ (m : ℕ) (X : Fin (2 * m) → ℝ) (c r : ℝ), (∀ j, X j = 1 ∨ X j = -1) → 0 < c → |r| ≠ c →
  ∑ j : Fin (2 * m), X j * Real.sign (c * X j + (if (j : ℕ) < m then 1 else -1) * X j * r)
    = if |r| < c then 2 * (m : ℝ) else 0) ∧
∀ c : ℝ, 0 < c → c ≤ Real.sqrt 3 →
  (1 / (2 * Real.sqrt 3)) * volume.real (Set.Icc (-Real.sqrt 3) (Real.sqrt 3) ∩ {r | |r| < c}) = c / Real.sqrt 3
""",
)

ACTIVATED_COVARIANCE_COUNTEREXAMPLES = Claim(
    name="activated_covariance_counterexamples",
    used_by=("assumptions.CONDITIONAL_GAUSSIAN_UPDATE_COHERENCE (no covariance comparison for ReLU or exact-GELU "
             "coordinates) and `positions_stein`"),
    statement=("ReLU positions (Z, -Z, W, -W), Z, W independent N(0, 1), tested input Z_+ (P41 open answer). (a) Upper "
               "family G_t = (1 + t) Z_+ + (a - t)(-Z)_+ - k|W|, a = pi - 1, k = pi/2: Cov(Z_+, G_t) = t/2, E G_t = 0 "
               "and Var G_t = Q_0 + (1 - a) t + t^2 (Q_0 = 3 pi^2/4 - 2 pi + 1), so the covariance fraction vanishes "
               "like t while the response tends to L_0 / sqrt(pi) (raw) with L_0 = 2 / sqrt(1 + pi^2/4) - 1 > 0. (b) "
               "Lower family k = sqrt 3: the raw response factor 2 / sqrt(1 + k^2) - 1 is 0 while the covariance "
               "factor pi - 2k is not. Lean covers only this arithmetic on the given constants sigma^2, m (themselves the "
               "ReLU moments, not derived in Lean); the responses (24)-(25), the centred root k_* and the exact-GELU "
               "limits are checked by quadrature through the shipped probe (tests/test_sign_response.py)."),
    terms=(),
    lean_identity="""
(∀ t : ℝ,
  let σ2 := (Real.pi - 1) / (2 * Real.pi)
  let m := 1 / Real.sqrt (2 * Real.pi)
  let a := Real.pi - 1
  let k := Real.pi / 2
  (1 + t) * σ2 - (a - t) * m ^ 2 = t / 2 ∧ (1 + t) * m + (a - t) * m - k * (2 * m) = 0 ∧
  (1 + t) ^ 2 * σ2 + (a - t) ^ 2 * σ2 - 2 * (1 + t) * (a - t) * m ^ 2 + k ^ 2 * (1 - 4 * m ^ 2)
    = 3 * Real.pi ^ 2 / 4 - 2 * Real.pi + 1 + (1 - a) * t + t ^ 2) ∧
0 < 2 / Real.sqrt (1 + Real.pi ^ 2 / 4) - 1 ∧ 2 / Real.sqrt (1 + Real.sqrt 3 ^ 2) - 1 = 0 ∧
  Real.pi - 2 * Real.sqrt 3 ≠ 0
""",
)

GAUSSIAN_EFFECTIVE_POSITIONS = Claim(
    name="gaussian_effective_positions",
    conditional_on=("jointly Gaussian positions (the declared P_eff)",),
    used_by=("assumptions.declared_positions (the Gaussian covariance count, proportional to the response count "
             "mu^-2; not derived for network data) and `positions_effective`"),
    statement=("Here P_eff denotes the covariance count, proportional to mu^-2. "
               "Jointly Gaussian positions with covariance S, backward coefficients g and tested position i "
               "(S_ii > 0, Q = g^T S g > 0, gamma = (S g)_i != 0): (a) the regression split G = c x + R of the summed "
               "gradient on the normalised tested input has c = gamma / sqrt S_ii, v = Q - c^2, P_eff = (c^2 + v) / c^2 = "
               "Q S_ii / gamma^2, v >= 0 given the Cauchy-Schwarz step gamma^2 <= S_ii Q (a hypothesis here, proved in "
               "`positions_effective` (a); R uncorrelated with x, hence independent under joint "
               "Gaussianity: `positions_stein`). (b) Independent positions (S diagonal, entries sigma_p^2): P_eff = sum_p (g_p sigma_p)^2 / "
               "(g_i sigma_i)^2, between P m^2 / M^2 and P M^2 / m^2 when m <= |g_p| sigma_p <= M: Theta(P) only where the "
               "products stay comparable. (c) Correlations with the tested position at least rho0 > 0 (S_ip >= rho0 "
               "sqrt(S_ii S_pp)), coefficients of one sign, any covariance (S_pq <= sqrt(S_pp S_qq)): P_eff <= rho0^-2. "
               "(d) Vanishing covariance alone does not make P_eff diverge: S = I_2, g = (eps, 0) has tested covariance "
               "eps -> 0 and P_eff = 1; g = (eps, 1) gives 1 + eps^-2. (e) Gaussian sum: n + (2/pi) n (n - 1) rho^2 "
               "lies in [D / 2, D] for rho^2 <= 1."),
    terms=(),
    lean_identity="""
(∀ {P : ℕ} (S : Fin P → Fin P → ℝ) (g : Fin P → ℝ) (i : Fin P),
  0 < S i i → 0 < ∑ p, ∑ q, g p * g q * S p q → ∑ p, S i p * g p ≠ 0 →
  let γ := ∑ p, S i p * g p
  let Q := ∑ p, ∑ q, g p * g q * S p q
  let c := γ / Real.sqrt (S i i)
  (c ^ 2 + (Q - c ^ 2)) / c ^ 2 = Q * S i i / γ ^ 2 ∧ (γ ^ 2 ≤ S i i * Q → 0 ≤ Q - c ^ 2)) ∧
(∀ {P : ℕ} (σ g : Fin P → ℝ) (i : Fin P), g i * σ i ≠ 0 →
  (∑ p, ∑ q, g p * g q * (if p = q then σ p ^ 2 else 0)) * σ i ^ 2
      / (∑ p, (if i = p then σ i ^ 2 else 0) * g p) ^ 2 = ∑ p, (g p * σ p) ^ 2 / (g i * σ i) ^ 2 ∧
  ∀ m M : ℝ, 0 < m → (∀ p, m ≤ |g p * σ p| ∧ |g p * σ p| ≤ M) →
    P * m ^ 2 / M ^ 2 ≤ ∑ p, (g p * σ p) ^ 2 / (g i * σ i) ^ 2 ∧
    ∑ p, (g p * σ p) ^ 2 / (g i * σ i) ^ 2 ≤ P * M ^ 2 / m ^ 2) ∧
(∀ {P : ℕ} (S : Fin P → Fin P → ℝ) (g : Fin P → ℝ) (i : Fin P) (ρ₀ : ℝ),
  0 < ρ₀ → 0 < S i i → ∀ (hp_jointly_gaussian_positions_the_declared_p_eff_ : ∀ p, 0 ≤ S p p)
    (hp_jointly_gaussian_positions_the_declared_p_eff_ : ∀ p q, S p q ≤ Real.sqrt (S p p * S q q)),
  (∀ p, ρ₀ * Real.sqrt (S i i * S p p) ≤ S i p) → (∀ p, 0 ≤ g p) → ∑ p, S i p * g p ≠ 0 →
  (∑ p, ∑ q, g p * g q * S p q) * S i i / (∑ p, S i p * g p) ^ 2 ≤ 1 / ρ₀ ^ 2) ∧
(∀ ε : ℝ, ε ≠ 0 →
  let S : Fin 2 → Fin 2 → ℝ := fun p q => if p = q then 1 else 0
  (∑ p, S 0 p * ![ε, 0] p = ε ∧
    (∑ p, ∑ q, ![ε, 0] p * ![ε, 0] q * S p q) * S 0 0 / (∑ p, S 0 p * ![ε, 0] p) ^ 2 = 1) ∧
  (∑ p, ∑ q, ![ε, 1] p * ![ε, 1] q * S p q) * S 0 0 / (∑ p, S 0 p * ![ε, 1] p) ^ 2 = 1 + 1 / ε ^ 2) ∧
∀ (n : ℕ) (ρ : ℝ), ρ ^ 2 ≤ 1 →
  (n + n ^ 2 * ρ ^ 2) / 2 ≤ n + 2 / Real.pi * (n * (n - 1)) * ρ ^ 2 ∧
  n + 2 / Real.pi * (n * (n - 1)) * ρ ^ 2 ≤ n + n ^ 2 * ρ ^ 2
""",
)

SIGN_STEIN_WITNESS = Claim(
    name="sign_stein_witness",
    used_by=("non-vacuity of `sign_response_sum`, `sign_sum_second_moment`, `sign_sum_small_ball` and "
             "`sign_sum_coherent`"),
    statement=("On the Gaussian positions space (`positions_witness`: n x 2 independent N(0, 1)), x_j = Z_j0 and G_j = "
               "Z_j0 + Z_j1 (two independent positions, covariance count 2, response count pi) satisfy every "
               "hypothesis of `sign_response_sum` "
               "with mu = pi^-1/2 for every n, and Z_j = x_j sign G_j those of the other claims with tau = 1, s = 1, "
               "a = b = (2/pi)^1/2, rho = 2^-1/2, kappa = 3, mean and third moment of one sign: E y^2 = n + n (n - 1) / pi."),
    terms=(),
    lean_identity="""
∀ n : ℕ,
  let X : Fin n → AdamPositions.NoiseSpace n 2 → ℝ := fun j ω => AdamPositions.noise n 2 j 0 ω
  let G : Fin n → AdamPositions.NoiseSpace n 2 → ℝ :=
    fun j ω => AdamPositions.noise n 2 j 0 ω + AdamPositions.noise n 2 j 1 ω
  let Z : Fin n → AdamPositions.NoiseSpace n 2 → ℝ := fun j ω => X j ω * Real.sign (G j ω)
  (∀ j, MemLp (X j) 2) ∧ (∀ j, AEMeasurable (G j)) ∧
  (∀ j k, j ≠ k → IndepFun (fun ω => (X j ω, G j ω)) (fun ω => (X k ω, G k ω))) ∧
  (∀ j, ∫ ω, X j ω ^ 2 = 1) ∧ (∀ j, ∀ᵐ ω, G j ω ≠ 0) ∧
  (∀ j, ∫ ω, X j ω * Real.sign (G j ω) = 1 / Real.sqrt Real.pi) ∧
  iIndepFun Z ∧ (∀ j, MemLp (Z j) 4) ∧ (∀ j, ∫ ω, Z j ω ^ 2 = 1) ∧ (∀ j, ∫ ω, Z j ω ^ 4 = 3) ∧
  (∀ j, 0 ≤ (∫ ω, Z j ω) * ∫ ω, Z j ω ^ 3) ∧
  ∫ ω, (∑ j, Z j ω) ^ 2 = n + n * (n - 1) * (1 / Real.sqrt Real.pi) ^ 2
""",
)

CLAIMS = (SIGN_RESPONSE_SUM, SIGN_SUM_SECOND_MOMENT, SIGN_SUM_SMALL_BALL, SIGN_SUM_COHERENT,
          SIGN_NONCANCELLATION_COUNTEREXAMPLES, ACTIVATED_COVARIANCE_COUNTEREXAMPLES, GAUSSIAN_EFFECTIVE_POSITIONS,
          SIGN_STEIN_WITNESS)

__all__ = claim_exports(globals())

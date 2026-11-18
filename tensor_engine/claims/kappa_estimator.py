"""The kappa estimator's exact steps (`Proofs/KappaEstimator/`; P115, P112): the class compression of the limit readout's
a and b, their integration over i.i.d. labels, the class-constant cancellation, the distinct-particle U-statistic, and
the Richardson weights and remainder bounds of `tp.kappa`'s particle and step extrapolations."""
from __future__ import annotations

from .core import PROBABILITY, Claim, claim_exports

AREA = "KappaEstimator"
LEAN_IMPORTS: tuple[str, ...] = ("Mathlib.Probability.Distributions.Gaussian.Real",
                                 "Mathlib.Analysis.Matrix.MeasurableSpace")
LEAN_OPENS = ("MeasureTheory", "ProbabilityTheory")
EXTRA_THEOREMS: tuple[str, ...] = ()

# the uniform prediction u = 1/K, the residual u - e_y at zero logits and H0 = diag u - u u^T
_UNIFORM = """
  let u : Fin K → ℝ := fun _ => (K : ℝ)⁻¹
  let r0 : Fin K → Fin K → ℝ := fun y => u - Pi.single y 1
  let H0 : Matrix (Fin K) (Fin K) ℝ := Matrix.diagonal u - Matrix.vecMulVec u u"""

LIMIT_READOUT_CLASS_IDENTITIES = Claim(
    name="limit_readout_class_identities",
    used_by=("tp.kernel.row_kernels (its class-free reading: at the r^0 logits r_c^T r_d = [c = d] - 1/K and "
             "r_c^T H0 r_d = ([c = d] - 1/K) / K, so a and b are the row kernel k contracted with label equalities and "
             "no K-sized tape is formed; P115 (1)-(2))"),
    statement=("K >= 1 classes, u = 1/K, r_c = u - e_c, H0 = diag u - u u^T: r_c^T r_d = [c = d] - 1/K, H0 r_d = r_d / K, "
               "r_c^T H0 r_d = ([c = d] - 1/K) / K. D distinct labels have residual Gram C_D = I - 1 1^T / K, with "
               "C_D 1 = (1 - D/K) 1 and C_D x = x for x orthogonal to 1. For held-out rows a (weights v), step rows i "
               "(weights q), a row kernel k_ai, a scalar lam and labels y: with fdot_a = -lam sum_i q_i k_ai r_(y_i), "
               "a = -sum_a v_a r_(y_a)^T fdot_a = lam sum_(a, i) v_a q_i k_ai ([y_a = y_i] - 1/K) and "
               "b = sum_a v_a fdot_a^T H0 fdot_a = (lam^2 / K) sum_(a, i, j) v_a q_i q_j k_ai k_aj ([y_i = y_j] - 1/K). "
               "Exact."),
    terms=(),
    lean_identity="""
∀ {K : ℕ}, 0 < K →""" + _UNIFORM + """
  (∀ c d : Fin K, r0 c ⬝ᵥ r0 d = (if c = d then 1 else 0) - (K : ℝ)⁻¹) ∧
  (∀ d : Fin K, Matrix.mulVec H0 (r0 d) = (K : ℝ)⁻¹ • r0 d) ∧
  (∀ c d : Fin K, r0 c ⬝ᵥ Matrix.mulVec H0 (r0 d) = (K : ℝ)⁻¹ * ((if c = d then 1 else 0) - (K : ℝ)⁻¹)) ∧
  (∀ {D : ℕ} (cls : Fin D → Fin K), Function.Injective cls →
    let C : Matrix (Fin D) (Fin D) ℝ := Matrix.of fun i j => r0 (cls i) ⬝ᵥ r0 (cls j)
    C = 1 - (K : ℝ)⁻¹ • Matrix.of (fun _ _ => (1 : ℝ)) ∧
      Matrix.mulVec C (fun _ => 1) = (1 - (D : ℝ) / K) • (fun _ => (1 : ℝ)) ∧
      ∀ x : Fin D → ℝ, ∑ i, x i = 0 → Matrix.mulVec C x = x) ∧
  ∀ {NH NT : ℕ} (lam : ℝ) (k : Matrix (Fin NH) (Fin NT) ℝ) (q : Fin NT → ℝ) (v : Fin NH → ℝ)
      (yH : Fin NH → Fin K) (yT : Fin NT → Fin K),
    let fdot : Fin NH → Fin K → ℝ := fun a => -(lam • ∑ i, (q i * k a i) • r0 (yT i))
    lam * ∑ a, ∑ i, v a * q i * k a i * ((if yH a = yT i then 1 else 0) - (K : ℝ)⁻¹)
        = -(∑ a, v a * (r0 (yH a) ⬝ᵥ fdot a)) ∧
      ∑ a, v a * (fdot a ⬝ᵥ Matrix.mulVec H0 (fdot a))
        = lam ^ 2 / K * ∑ a, ∑ i, ∑ j, v a * q i * q j * k a i * k a j *
            ((if yT i = yT j then 1 else 0) - (K : ℝ)⁻¹)
""",
)

IID_LABEL_INTEGRATION = Claim(
    name="iid_label_integration",
    used_by=("tp.kernel.row_kernels (its targets are i.i.d. per row, `DataLaw`: the expectation over labels of the a "
             "and b its row kernel gives, held-out and step labels independent, c_ii = 1 - 1/K and "
             "c_ij = |pi|^2 - 1/K; P115 step 2's A and B)"),
    statement=("(1) Labels i.i.d. with law pi on K >= 1 classes (finite expectation over the product law): "
               "E[r_(y_i)^T r_(y_j)] = |pi|^2 - 1/K for independent i, j and 1 - 1/K for i = j. So, for "
               "`limit_readout_class_identities`' a and b, E a = lam (|pi|^2 - 1/K) sum_(a, i) v_a q_i k_ai over "
               "independent held-out and step labels, and E b = (lam^2 / K) sum_(a, i, j) v_a q_i q_j k_ai k_aj c_ij "
               "with c_ii = 1 - 1/K and c_ij = |pi|^2 - 1/K (i != j). (2) The same on a probability space: measurable, "
               "pairwise independent labels y_1..y_n with P(y_i = c) = pi_c have, for any weights w, "
               "E sum_(i, j) w_ij r_(y_i)^T r_(y_j) = sum_(i, j) w_ij c_ij (a: w pairs held-out with step rows; b: "
               "w_ij = sum_a v_a q_i q_j k_ai k_aj, by `limit_readout_class_identities`). (3) The cross terms of "
               "independent centred rows vanish: pairwise independent, square-integrable e_1..e_n of mean 0 and "
               "variance 1 and constants x have E (sum_i x_i e_i)^2 = sum_i x_i^2. Exact."),
    terms=(),
    lean_identity="""
(∀ {K NH NT : ℕ} (π : Fin K → ℝ), 0 < K → (∀ c, 0 ≤ π c) → ∑ c, π c = 1 →""" + _UNIFORM + """
  let P : (n : ℕ) → (Fin n → Fin K) → ℝ := fun n y => ∏ i, π (y i)
  let C : (n : ℕ) → Fin n → Fin n → ℝ := fun _ i j => if i = j then 1 - (K : ℝ)⁻¹ else ∑ c, π c ^ 2 - (K : ℝ)⁻¹
  (∑ c, ∑ d, π c * π d * (r0 c ⬝ᵥ r0 d) = ∑ c, π c ^ 2 - (K : ℝ)⁻¹ ∧
    ∑ c, π c * (r0 c ⬝ᵥ r0 c) = 1 - (K : ℝ)⁻¹) ∧
  (∀ (lam : ℝ) (k : Matrix (Fin NH) (Fin NT) ℝ) (q : Fin NT → ℝ) (v : Fin NH → ℝ),
    let fdot : (Fin NT → Fin K) → Fin NH → Fin K → ℝ := fun yT a => -(lam • ∑ i, (q i * k a i) • r0 (yT i))
    ∑ yH : Fin NH → Fin K, ∑ yT : Fin NT → Fin K,
        P NH yH * P NT yT * -(∑ a, v a * (r0 (yH a) ⬝ᵥ fdot yT a))
      = lam * (∑ c, π c ^ 2 - (K : ℝ)⁻¹) * ∑ a, ∑ i, v a * q i * k a i ∧
    ∑ yT : Fin NT → Fin K, P NT yT * ∑ a, v a * (fdot yT a ⬝ᵥ Matrix.mulVec H0 (fdot yT a))
      = lam ^ 2 / K * ∑ a, ∑ i, ∑ j, v a * q i * q j * k a i * k a j * C NT i j) ∧
  """ + PROBABILITY + """ {n : ℕ} (y : Fin n → Ω → Fin K), (∀ i, Measurable (y i)) →
    (∀ i j, i ≠ j → IndepFun (y i) (y j)) → (∀ i d, ∫ ω, (if y i ω = d then (1 : ℝ) else 0) = π d) →
    ∀ w : Matrix (Fin n) (Fin n) ℝ,
      ∫ ω, ∑ i, ∑ j, w i j * (r0 (y i ω) ⬝ᵥ r0 (y j ω)) = ∑ i, ∑ j, w i j * C n i j) ∧
(""" + PROBABILITY + """ {n : ℕ} (e : Fin n → Ω → ℝ) (x : Fin n → ℝ), (∀ i, MemLp (e i) 2) →
  (∀ i j, i ≠ j → IndepFun (e i) (e j)) → (∀ i, ∫ ω, e i ω = 0) → (∀ i, ∫ ω, e i ω ^ 2 = 1) →
  ∫ ω, (∑ i, x i * e i ω) ^ 2 = ∑ i, x i ^ 2)
""",
)

CLASS_PERM_CANCELLATION = Claim(
    name="class_perm_cancellation",
    used_by=("tp.kappa._class_constant and tp.kappa._NO_GRADIENT (class-constant init logits under a uniform target law: "
             "the prediction is u and the population residual E_y r0(y) is 0, so the held-out E[a] vanishes in the "
             "limit; P87 Theorem 2, the class-permutation form)"),
    statement=("(1) A vector of R^K fixed by every class permutation is class-constant. (2) Every residual with entries "
               "summing to 0 (r0 = u - e_y, p - e_y) is orthogonal to a class-constant vector. (3) Class-constant logits "
               "have softmax u = 1/K. (4) Uniform targets average r0 to 0: (1/K) sum_y (u - e_y) = 0. (5) If the law of "
               "an integrable random vector T in R^K is invariant under every class permutation, r^T E T = 0 for every r "
               "with entries summing to 0. Exact."),
    terms=(),
    lean_identity="""
(∀ {K : ℕ} (v : Fin K → ℝ), (∀ σ : Equiv.Perm (Fin K), v ∘ σ = v) → ∀ i j, v i = v j) ∧
(∀ {K : ℕ} (v r : Fin K → ℝ), (∀ i j, v i = v j) → ∑ i, r i = 0 → r ⬝ᵥ v = 0) ∧
(∀ {K : ℕ} (f : Fin K → ℝ), (∀ i j, f i = f j) →
  (fun i => Real.exp (f i) / ∑ j, Real.exp (f j)) = fun _ => (K : ℝ)⁻¹) ∧
(∀ {K : ℕ}, 0 < K → ∑ y : Fin K, (K : ℝ)⁻¹ • ((fun _ => (K : ℝ)⁻¹) - Pi.single y (1 : ℝ)) = 0) ∧
(""" + PROBABILITY + """ {K : ℕ} (T : Ω → Fin K → ℝ), (∀ i, Integrable fun ω => T ω i) →
  (∀ σ : Equiv.Perm (Fin K), IdentDistrib (fun ω => T ω ∘ σ) T) →
  ∀ r : Fin K → ℝ, ∑ i, r i = 0 → r ⬝ᵥ (fun i => ∫ ω, T ω i) = 0)
""",
)

USTAT_UNBIASED = Claim(
    name="ustat_unbiased",
    used_by=("not yet consumed by the engine: the distinct-particle estimator P115 (25)-(26) proposes for the kappa "
             "estimator's quadratic contraction (todo O0), unbiased at every V >= 2 where `tp.kappa._particle` "
             "extrapolates a V-particle average's 1/V bias"),
    statement=("(1) Streaming (P115 (26)): for x_1..x_V in R^D and any matrix C, sum_(p != q) x_p^T C x_q = S^T C S - "
               "sum_p x_p^T C x_p, S = sum_p x_p. (2) For V >= 2 pairwise independent, integrable F_1..F_V in R^D with a "
               "common mean mu (not necessarily identically distributed: two particle halves, two head sets sharing "
               "one label pattern), the U-statistic (V (V - 1))^-1 sum_(p != q) <F_p, F_q> has expectation |mu|^2 "
               "(P115 (25)). Exact."),
    terms=(),
    lean_identity="""
(∀ {V D : ℕ} (x : Fin V → Fin D → ℝ) (C : Matrix (Fin D) (Fin D) ℝ),
  ∑ p, ∑ q, (if p = q then 0 else x p ⬝ᵥ Matrix.mulVec C (x q))
    = (∑ p, x p) ⬝ᵥ Matrix.mulVec C (∑ p, x p) - ∑ p, x p ⬝ᵥ Matrix.mulVec C (x p)) ∧
(""" + PROBABILITY + """ {V D : ℕ} (F : Fin V → Ω → Fin D → ℝ), 2 ≤ V →
  (∀ p i, Integrable fun ω => F p ω i) → (∀ p q, p ≠ q → IndepFun (F p) (F q)) →
  (∀ p q i, ∫ ω, F p ω i = ∫ ω, F q ω i) → ∀ p0 : Fin V,
  ∫ ω, ((V : ℝ) * (V - 1))⁻¹ * ∑ p, ∑ q, (if p = q then 0 else F p ω ⬝ᵥ F q ω)
    = ∑ i, (∫ ω, F p0 ω i) ^ 2)
""",
)

USTAT_VARIANCE = Claim(
    name="ustat_variance",
    used_by=("not yet consumed by the engine: the replica standard error of the distinct-particle estimator "
             "`ustat_unbiased` (P115 (27)), the degree-2 Hoeffding decomposition"),
    statement=("V >= 2 independent, identically distributed, square-integrable F_1..F_V in R^D with mean mu and "
               "covariance Sigma: the U-statistic B = (V (V - 1))^-1 sum_(p != q) <F_p, F_q> has "
               "E (B - |mu|^2)^2 = (4/V) mu^T Sigma mu + 2 tr(Sigma^2) / (V (V - 1)). Exact."),
    terms=(),
    lean_identity="(" + PROBABILITY + """ {V D : ℕ} (F : Fin V → Ω → Fin D → ℝ), 2 ≤ V →
  (∀ p i, MemLp (fun ω => F p ω i) 2) → iIndepFun F → (∀ p q, IdentDistrib (F p) (F q)) → ∀ p0 : Fin V,
  let μ : Fin D → ℝ := fun i => ∫ ω, F p0 ω i
  let S : Matrix (Fin D) (Fin D) ℝ := Matrix.of fun i j => ∫ ω, (F p0 ω i - μ i) * (F p0 ω j - μ j)
  let B : Ω → ℝ := fun ω => ((V : ℝ) * (V - 1))⁻¹ * ∑ p, ∑ q, (if p = q then 0 else F p ω ⬝ᵥ F q ω)
  ∫ ω, (B ω - μ ⬝ᵥ μ) ^ 2
    = 4 / V * (μ ⬝ᵥ Matrix.mulVec S μ) + 2 / ((V : ℝ) * (V - 1)) * (S * S).trace)
""",
)

RICHARDSON_STEP_BOUND = Claim(
    name="richardson_step_bound",
    used_by=("tp.kappa._richardson and tp.kappa._step_bound (kappa = (4 kappa_(h/2) - kappa_h) / 3, the removed h^2 term "
             "(kappa_(h/2) - kappa_h) / 3, and the remainder bound 4 q term / (3 - 4 q), q = rho^2 / (1 - rho^2), refused at "
             "rho^2 >= 3/7; its premise is `assumptions.KAPPA_STEP_EXPANSION`)"),
    statement=("kappa_h = kappa + sum_(j >= 1) k_j h^(2j) with |k_j h^(2j)| <= rho^(2j - 2) K, K = |k_1 h^2|, 0 <= rho, "
               "rho^2 < 3/7 (written with x_j = k_(j+1) h^(2j+2), so kappa_(h/2) carries x_j 4^-(j+1)): the series "
               "converge; T = (kappa_(h/2) - kappa_h) / 3 = sum_j x_j (4^-(j+1) - 1) / 3; the extrapolation's remainder "
               "(4 kappa_(h/2) - kappa_h) / 3 - kappa = sum_j x_j (4^-j - 1) / 3 (its h^2 term cancels); "
               "K (1/4 - q/3) <= |T|; |remainder| <= K q / 3; and for every t >= |T|, |remainder| <= "
               "4 q t / (3 - 4 q) (`_step_bound`'s value). Exact."),
    terms=(),
    lean_identity="""
∀ (κ ρ : ℝ) (x : ℕ → ℝ), 0 ≤ ρ → ρ ^ 2 < 3 / 7 → (∀ j, |x j| ≤ ρ ^ (2 * j) * |x 0|) →
  let q : ℝ := ρ ^ 2 / (1 - ρ ^ 2)
  let κh : ℝ := κ + ∑' j, x j
  let κh2 : ℝ := κ + ∑' j, x j * (1 / 4) ^ (j + 1)
  let T : ℝ := (κh2 - κh) / 3
  let rem : ℝ := (4 * κh2 - κh) / 3 - κ
  Summable x ∧ T = ∑' j, x j * ((1 / 4) ^ (j + 1) - 1) / 3 ∧ rem = ∑' j, x j * ((1 / 4) ^ j - 1) / 3 ∧
    |x 0| * (1 / 4 - q / 3) ≤ |T| ∧ |rem| ≤ |x 0| * q / 3 ∧
    ∀ t : ℝ, |T| ≤ t → |rem| ≤ 4 * q * t / (3 - 4 * q)
""",
)

PARTICLE_BIAS_WEIGHTS = Claim(
    name="particle_bias_weights",
    used_by=("tp.kappa._particle (with kappa_N = kappa (1 + c1/N + c2/N^2 + c3/N^3 + ...), "
             "(8 kappa_2V - 6 kappa_V + kappa_(V/2)) / 3 cancels c1 and c2, so (6 kappa_V - kappa_(V/2) - 5 kappa_2V) / 3 "
             "is kappa_2V's bias up to -kappa c3 / V^3; its premise is `assumptions.KAPPA_PARTICLE_BIAS`; P112 Cor. 5)"),
    statement=("With kappa_N = kappa (1 + c1/N + c2/N^2 + c3/N^3) + R(N), V > 0: (8 kappa_2V - 6 kappa_V + kappa_(V/2)) / 3 "
               "= kappa (1 + c3/V^3) + (8 R(2V) - 6 R(V) + R(V/2)) / 3, and (6 kappa_V - kappa_(V/2) - 5 kappa_2V) / 3 = "
               "(kappa_2V - kappa) - kappa c3/V^3 - (8 R(2V) - 6 R(V) + R(V/2)) / 3. The weights take N^-j to "
               "lambda_j V^-j, lambda_j = (2^j - 6 + 2^(3 - j)) / 3: lambda_0 = 1, lambda_1 = lambda_2 = 0, "
               "lambda_3 = 1. Exact."),
    terms=(),
    lean_identity="""
(∀ (κ c1 c2 c3 V : ℝ) (R : ℝ → ℝ), 0 < V →
  let κN : ℝ → ℝ := fun N => κ * (1 + c1 / N + c2 / N ^ 2 + c3 / N ^ 3) + R N
  (8 * κN (2 * V) - 6 * κN V + κN (V / 2)) / 3
      = κ * (1 + c3 / V ^ 3) + (8 * R (2 * V) - 6 * R V + R (V / 2)) / 3 ∧
    (6 * κN V - κN (V / 2) - 5 * κN (2 * V)) / 3
      = (κN (2 * V) - κ) - κ * c3 / V ^ 3 - (8 * R (2 * V) - 6 * R V + R (V / 2)) / 3) ∧
(∀ (j : ℕ) (V : ℝ), 0 < V →
  (8 * ((2 * V) ^ j)⁻¹ - 6 * (V ^ j)⁻¹ + ((V / 2) ^ j)⁻¹) / 3 = ((2 : ℝ) ^ j - 6 + 8 / 2 ^ j) / 3 * (V ^ j)⁻¹) ∧
((2 : ℝ) ^ 0 - 6 + 8 / 2 ^ 0) / 3 = 1 ∧ ((2 : ℝ) ^ 1 - 6 + 8 / 2 ^ 1) / 3 = 0 ∧
  ((2 : ℝ) ^ 2 - 6 + 8 / 2 ^ 2) / 3 = 0 ∧ ((2 : ℝ) ^ 3 - 6 + 8 / 2 ^ 3) / 3 = 1
""",
)

CLAIMS = (LIMIT_READOUT_CLASS_IDENTITIES, IID_LABEL_INTEGRATION, CLASS_PERM_CANCELLATION, USTAT_UNBIASED,
          USTAT_VARIANCE, RICHARDSON_STEP_BOUND, PARTICLE_BIAS_WEIGHTS)

__all__ = claim_exports(globals())

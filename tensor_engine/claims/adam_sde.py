"""One coordinate of the executed Adam step under iid gradient innovations, Gaussian except for the centring and
cross-covariance claims, which need only a sign-symmetric law (task 47, parts A-D of
`docs/research/adam_sde_theorem.md`).

The step is u = (Σ_k a_k g_k) / (√(Σ_k c_k g_k²) + ε) with GENERAL weight rows a, c over the innovations of a
window, so the general-row claims cover the bias-corrected EMA rows of any β schedule at every step; with
g_k = f + s ξ_k (ξ iid N(0, 1)) and ε = e s it reads, by scale invariance, u = Σ a (r + ξ) / (√(Σ c (r + ξ)²) + e),
r = f / s. No exponent reading: these are the exact finite-size facts behind `sde.schedule`'s stated response
laws for Adam. `sde.schedule` reads them through the transform data `Transform.centring_claims` /
`response_claims` (`Innovations`); the denominator moments and window bound (hybrid and slow memory) are not yet
read. `adam_sde_executed_tie` identifies the executed `Ops.adamUpdate` with this step for constant betas and a frozen
parameter (gradients of constant mean and scale over the window), so every claim applies to it there; the shipped
running-product bias correction for changing betas is not tied.

Lean: statements generated into `formal/TensorEngine/Generated/AdamSde.lean`; proofs in
`formal/TensorEngine/Proofs/AdamSde.lean` (helpers in `Proofs/AdamSde/`)."""
from __future__ import annotations

from .core import Claim, PROBABILITY, claim_exports

AREA = "AdamSde"
LEAN_IMPORTS: tuple[str, ...] = ("Mathlib.Probability.Distributions.Gaussian.Real", "TensorEngine.OpsReal.Updates")
LEAN_OPENS = ("MeasureTheory", "ProbabilityTheory")

IID_GAUSSIAN = """
  iIndepFun ξ → (∀ k, HasLaw (ξ k) (gaussianReal 0 1)) →"""
IID_SYMMETRIC = """
  μ.map (fun y => -y) = μ → iIndepFun ξ → (∀ k, HasLaw (ξ k) μ) →"""

ADAM_SDE_SCALE_INVARIANCE = Claim(
    name="adam_sde_scale_invariance",
    used_by=("Elementwise.response_claims, read by sde.schedule; the change of variables behind its co-scaled eps "
             "(EpsilonResponse.CO_SCALED): the step at gradients f + s ξ and ε = e s is the step at f / s + ξ and e"),
    statement=("For any weight rows a, c, innovations ξ, f, e and s > 0: "
               "Σ a (f + s ξ) / (√(Σ c (f + s ξ)²) + e s) = Σ a (f/s + ξ) / (√(Σ c (f/s + ξ)²) + e). So the law of "
               "the steps depends on (f, s, ε) only through r = f / s and e = ε / s."),
    terms=(),
    lean_identity="""
∀ (n : ℕ) (a c ξ : Fin n → ℝ) (f s e : ℝ), 0 < s →
  (∑ k, a k * (f + s * ξ k)) / (Real.sqrt (∑ k, c k * (f + s * ξ k) ^ 2) + e * s) =
    (∑ k, a k * (f / s + ξ k)) / (Real.sqrt (∑ k, c k * (f / s + ξ k) ^ 2) + e)
""",
)

ADAM_SDE_CENTRING = Claim(
    name="adam_sde_centring",
    used_by=("Elementwise.centring_claims and response_claims, read by sde.schedule; for stated sign-symmetric "
             "innovations (Gaussian among them), the zero offset of the fixed-memory step at every batch size, with "
             "no B vs √D condition, and the centring of the Gaussian response"),
    statement=("For iid innovations ξ with a sign-symmetric integrable law μ (μ∘neg = μ, E|ξ| < ∞), any weight rows "
               "a, c and e > 0, the step u(r) = Σ a (r + ξ) / (√(Σ c (r + ξ)²) + e) is integrable, odd in mean, "
               "E u(−r) = −E u(r), and E u(0) = 0."),
    terms=(),
    lean_identity=PROBABILITY + """
  (n : ℕ) (μ : Measure ℝ) [IsProbabilityMeasure μ] (ξ : Fin n → Ω → ℝ) (a c : Fin n → ℝ) (e : ℝ),
  Integrable (fun y => y) μ →""" + IID_SYMMETRIC + """ 0 < e →
  let u : ℝ → Ω → ℝ := fun r ω =>
    (∑ k, a k * (r + ξ k ω)) / (Real.sqrt (∑ k, c k * (r + ξ k ω) ^ 2) + e)
  (∀ r, Integrable (u r)) ∧ (∀ r, ∫ ω, u (-r) ω = -∫ ω, u r ω) ∧ ∫ ω, u 0 ω = 0
""",
)

ADAM_SDE_CROSS_COVARIANCE = Claim(
    name="adam_sde_cross_covariance",
    used_by=("Elementwise.response_claims, read by sde.schedule; the covariance kernel of two steps sharing "
             "innovations, behind its integrated covariance for Adam"),
    statement=("For iid innovations with a sign-symmetric law μ and E ξ² < ∞: E[ξ_i ξ_j φ(ξ²)] = 0 for i ≠ j and "
               "bounded measurable φ (the integrand is integrable, so the zero is not the Bochner convention for "
               "non-integrable integrands); hence at r = 0 two steps u_s, u_t over a common window (rows a₁, c₁ and a₂, c₂, "
               "e > 0) have "
               "Cov(u_s, u_t) = Σ_k a₁_k a₂_k E[ξ_k² ψ₁ ψ₂] with ψ = 1 / (√(Σ c ξ²) + e), which is ≥ 0 when "
               "a₁_k a₂_k ≥ 0."),
    terms=(),
    lean_identity=PROBABILITY + """
  (n : ℕ) (μ : Measure ℝ) [IsProbabilityMeasure μ] (ξ : Fin n → Ω → ℝ) (a₁ c₁ a₂ c₂ : Fin n → ℝ) (e : ℝ),
  Integrable (fun y => y ^ 2) μ →""" + IID_SYMMETRIC + """ 0 < e →
  let ψ : (Fin n → ℝ) → Ω → ℝ := fun c ω => 1 / (Real.sqrt (∑ k, c k * ξ k ω ^ 2) + e)
  let u : (Fin n → ℝ) → (Fin n → ℝ) → Ω → ℝ := fun a c ω => (∑ k, a k * ξ k ω) * ψ c ω
  (∀ (φ : (Fin n → ℝ) → ℝ) (B : ℝ) (i j : Fin n), Measurable φ → (∀ y, |φ y| ≤ B) → i ≠ j →
    Integrable (fun ω => ξ i ω * ξ j ω * φ (fun k => ξ k ω ^ 2)) ∧
      ∫ ω, ξ i ω * ξ j ω * φ (fun k => ξ k ω ^ 2) = 0) ∧
  covariance (u a₁ c₁) (u a₂ c₂) volume =
    ∑ k, a₁ k * a₂ k * ∫ ω, ξ k ω ^ 2 * ψ c₁ ω * ψ c₂ ω ∧
  ((∀ k, 0 ≤ a₁ k * a₂ k) → 0 ≤ covariance (u a₁ c₁) (u a₂ c₂) volume)
""",
)

ADAM_SDE_SUSCEPTIBILITY_BOUNDS = Claim(
    name="adam_sde_susceptibility_bounds",
    used_by=("Elementwise.response_claims, read by sde.schedule; the finite, nonzero susceptibility of Adam's "
             "response under Gaussian innovations (what CENTRED_RESPONSE_SUSCEPTIBILITY states otherwise); "
             "J = dE u/dr at 0 is adam_sde_susceptibility"),
    statement=("For iid N(0, 1) innovations, rows a, c ≥ 0 with unit sums and e > 0, "
               "J = Σ_k a_k E[ξ_k² / (√(Σ c ξ²) + e)] satisfies Σ_k a_k / (√(1 + 2 c_k) + e) ≤ J ≤ 1 / e and "
               "|J − 1/(1 + e)| ≤ √6 ρ / (e (1 + e)), ρ = √(Σ c²) (Jensen under ξ_k² dP from below, "
               "AM-GM with E ξ⁴ = 3 and E(V − 1)² = 2ρ² for the concentration). The 1/e bound is vacuous at the "
               "shipped e = ε/s ≲ 1e-3; the e-free bound J ≤ √(2/π) Σ_k a_k / √c_k holds when c_k = 0 ⇒ a_k = 0 "
               "(√V ≥ √c_k |ξ_k| and E|ξ| = √(2/π))."),
    terms=(),
    lean_identity=PROBABILITY + """
  (n : ℕ) (ξ : Fin n → Ω → ℝ) (a c : Fin n → ℝ) (e : ℝ),""" + IID_GAUSSIAN + """ 0 < e →
  (∀ k, 0 ≤ a k) → (∀ k, 0 ≤ c k) → ∑ k, a k = 1 → ∑ k, c k = 1 →
  let J := ∑ k, a k * ∫ ω, ξ k ω ^ 2 / (Real.sqrt (∑ l, c l * ξ l ω ^ 2) + e)
  ∑ k, a k / (Real.sqrt (1 + 2 * c k) + e) ≤ J ∧ J ≤ 1 / e ∧
    |J - 1 / (1 + e)| ≤ Real.sqrt 6 * Real.sqrt (∑ k, c k ^ 2) / (e * (1 + e)) ∧
    ((∀ k, c k = 0 → a k = 0) → J ≤ Real.sqrt (2 / Real.pi) * ∑ k, a k / Real.sqrt (c k))
""",
)

ADAM_SDE_SUSCEPTIBILITY = Claim(
    name="adam_sde_susceptibility",
    used_by=("Elementwise.response_claims, read by sde.schedule; Adam's linear susceptibility under Gaussian "
             "innovations: R(r) = E u(r) is differentiable with R'(0) = J"),
    statement=("For iid N(0, 1) innovations, ANY weight rows a, c and e > 0, R(r) = E u(r), "
               "u(r) = Σ a (r + ξ) / (√(Σ c (r + ξ)²) + e), is differentiable at every r with "
               "R'(r) = E[u(r) Σ_k ξ_k] (Gaussian shift along 𝟙: the derivative falls on the density), and "
               "R'(0) = J = Σ_k a_k E[ξ_k² / (√(Σ c ξ²) + e)] (sign flips remove the cross terms)."),
    terms=(),
    lean_identity=PROBABILITY + """
  (n : ℕ) (ξ : Fin n → Ω → ℝ) (a c : Fin n → ℝ) (e : ℝ),""" + IID_GAUSSIAN + """ 0 < e →
  let u : ℝ → Ω → ℝ := fun r ω =>
    (∑ k, a k * (r + ξ k ω)) / (Real.sqrt (∑ k, c k * (r + ξ k ω) ^ 2) + e)
  (∀ r, HasDerivAt (fun r => ∫ ω, u r ω) (∫ ω, u r ω * ∑ k, ξ k ω) r) ∧
    HasDerivAt (fun r => ∫ ω, u r ω) (∑ k, a k * ∫ ω, ξ k ω ^ 2 / (Real.sqrt (∑ l, c l * ξ l ω ^ 2) + e)) 0
""",
)

ADAM_SDE_DENOMINATOR_SECOND_MOMENT = Claim(
    name="adam_sde_denominator_second_moment",
    used_by=("not yet consumed by the engine; the second-moment concentration that the hybrid and slow memory "
             "classes (1 − β2 → 0) rely on"),
    statement=("For iid N(0, 1) innovations, a row c with Σ c = 1 and any r: V = Σ c (r + ξ)² has "
               "E(V − (1 + r²))² = (2 + 4r²) Σ c² exactly, so E(V/(1 + r²) − 1)² ≤ 2 Σ c²."),
    terms=(),
    lean_identity=PROBABILITY + """
  (n : ℕ) (ξ : Fin n → Ω → ℝ) (c : Fin n → ℝ) (r : ℝ),""" + IID_GAUSSIAN + """ ∑ k, c k = 1 →
  let V : Ω → ℝ := fun ω => ∑ k, c k * (r + ξ k ω) ^ 2
  ∫ ω, (V ω - (1 + r ^ 2)) ^ 2 = (2 + 4 * r ^ 2) * ∑ k, c k ^ 2 ∧
  ∫ ω, (V ω / (1 + r ^ 2) - 1) ^ 2 ≤ 2 * ∑ k, c k ^ 2
""",
)

ADAM_SDE_INTEGRATED_COVARIANCE = Claim(
    name="adam_sde_integrated_covariance",
    used_by=("Elementwise.response_claims, read by sde.schedule; at r = 0, Adam's integrated covariance "
             "(Gamma = 2qb with q = 0) is within e-dependent factors of Var M_K at every batch size"),
    statement=("For iid N(0, 1) innovations, K rows a ≥ 0, c ≥ 0 with Σ_k c_tk = 1 over a common window and "
               "e > 0, S = Σ_t u_t and M = Σ_t Σ_k a_tk ξ_k (W_k = Σ_t a_tk) satisfy Var M = Σ W², "
               "Σ_k (Σ_t a_tk / (√(1 + 2c_tk) + e))² ≤ Var S, Σ W² / (√3 + e)² ≤ Var S ≤ Σ W² / e², and "
               "|Var S − Σ W² / (1 + e)²| ≤ 2√6 / (e² (1 + e)) Σ_k W_k Σ_t a_tk ρ_t. The 1/e² bound is vacuous at the "
               "shipped e; the e-free bound Var S ≤ Σ_k (Σ_t a_tk / √c_tk)² holds when c_tk = 0 ⇒ a_tk = 0 "
               "(|ξ_k| Σ_t a_tk ψ_t ≤ Σ_t a_tk / √c_tk pathwise)."),
    terms=(),
    lean_identity=PROBABILITY + """
  (n K : ℕ) (ξ : Fin n → Ω → ℝ) (a c : Fin K → Fin n → ℝ) (e : ℝ),""" + IID_GAUSSIAN + """ 0 < e →
  (∀ t k, 0 ≤ a t k) → (∀ t k, 0 ≤ c t k) → (∀ t, ∑ k, c t k = 1) →
  let ψ : Fin K → Ω → ℝ := fun t ω => 1 / (Real.sqrt (∑ k, c t k * ξ k ω ^ 2) + e)
  let S : Ω → ℝ := fun ω => ∑ t, (∑ k, a t k * ξ k ω) * ψ t ω
  let M : Ω → ℝ := fun ω => ∑ t, ∑ k, a t k * ξ k ω
  let W : Fin n → ℝ := fun k => ∑ t, a t k
  variance M volume = ∑ k, W k ^ 2 ∧
  ∑ k, (∑ t, a t k / (Real.sqrt (1 + 2 * c t k) + e)) ^ 2 ≤ variance S volume ∧
  (∑ k, W k ^ 2) / (Real.sqrt 3 + e) ^ 2 ≤ variance S volume ∧
  variance S volume ≤ (∑ k, W k ^ 2) / e ^ 2 ∧
  |variance S volume - (∑ k, W k ^ 2) / (1 + e) ^ 2|
    ≤ 2 * Real.sqrt 6 / (e ^ 2 * (1 + e)) * ∑ k, W k * ∑ t, a t k * Real.sqrt (∑ l, c t l ^ 2) ∧
  ((∀ t k, c t k = 0 → a t k = 0) → variance S volume ≤ ∑ k, (∑ t, a t k / Real.sqrt (c t k)) ^ 2)
""",
)

ADAM_SDE_DENOMINATOR_FOURTH_MOMENT = Claim(
    name="adam_sde_denominator_fourth_moment",
    used_by="not yet consumed by the engine; fourth-moment concentration of v̂ (hybrid / slow memory classes)",
    statement=("For iid N(0, 1) innovations, a row c with Σ c = 1 and any r: V = Σ c (r + ξ)² has "
               "E(V − (1 + r²))⁴ = 48 (1 + 4r²) Σ c⁴ + 12 (1 + 2r²)² (Σ c²)² exactly (independence induction; "
               "κ4 = 48 (1 + 4r²)), so E(V/(1 + r²) − 1)⁴ ≤ 48 Σ c⁴ + 12 (Σ c²)²."),
    terms=(),
    lean_identity=PROBABILITY + """
  (n : ℕ) (ξ : Fin n → Ω → ℝ) (c : Fin n → ℝ) (r : ℝ),""" + IID_GAUSSIAN + """ ∑ k, c k = 1 →
  let V : Ω → ℝ := fun ω => ∑ k, c k * (r + ξ k ω) ^ 2
  ∫ ω, (V ω - (1 + r ^ 2)) ^ 4 =
      48 * (1 + 4 * r ^ 2) * ∑ k, c k ^ 4 + 12 * (1 + 2 * r ^ 2) ^ 2 * (∑ k, c k ^ 2) ^ 2 ∧
    ∫ ω, (V ω / (1 + r ^ 2) - 1) ^ 4 ≤ 48 * ∑ k, c k ^ 4 + 12 * (∑ k, c k ^ 2) ^ 2
""",
)

ADAM_SDE_DENOMINATOR_WINDOW = Claim(
    name="adam_sde_denominator_window",
    used_by="not yet consumed by the engine; uniform denominator concentration over a window of K steps",
    statement=("For iid N(0, 1) innovations, K rows c_t with Σ_k c_tk = 1 over a common window, any r and λ > 0: "
               "P(∃ t, |V_t/(1 + r²) − 1| ≥ λ) ≤ Σ_t (48 Σ c_t⁴ + 12 ρ_t⁴)/λ⁴ (Markov on the fourth power, "
               "union bound). Sufficient only: vanishes when Σ_t ρ_t⁴ → 0, stronger than the sharp "
               "(1 − β2) log N → 0. A window containing step 1 has ρ_1 = 1, so the bound is at least 60/λ⁴, vacuous for "
               "λ ≲ 2.8: it is meant for rows after a burn-in."),
    terms=(),
    lean_identity=PROBABILITY + """
  (n K : ℕ) (ξ : Fin n → Ω → ℝ) (c : Fin K → Fin n → ℝ) (r lam : ℝ),""" + IID_GAUSSIAN + """
  (∀ t, ∑ k, c t k = 1) → 0 < lam →
  let V : Fin K → Ω → ℝ := fun t ω => ∑ k, c t k * (r + ξ k ω) ^ 2
  volume.real {ω | ∃ t, lam ≤ |V t ω / (1 + r ^ 2) - 1|} ≤
    ∑ t, (48 * ∑ k, c t k ^ 4 + 12 * (∑ k, c t k ^ 2) ^ 2) / lam ^ 4
""",
)

ADAM_SDE_EXECUTED_TIE = Claim(
    name="adam_sde_executed_tie",
    used_by="Elementwise.response_claims, read by sde.schedule; ties the AdamSde claims to the executed op Ops.adamUpdate",
    statement=("At gradients g_j = f + s ξ_j (constant mean f and scale s over the window: a frozen parameter) and "
               "eps = e s (s > 0, constant β1, β2 ∈ [0, 1)), the executed one-coordinate Adam update at every step "
               "t + 1 ≤ K equals Σ_k a_tk (f/s + ξ_{k+1}) / (√(Σ_k c_tk (f/s + ξ_{k+1})²) + e), with a, c the "
               "shipped bias-corrected EMA rows on the window Fin K (zero for k > t); these are nonnegative with "
               "unit sums, and for β2 > 0 c_tk = 0 ⇒ a_tk = 0, so every AdamSde claim applies to the executed op at "
               "r = f/s. Constant betas only: the shipped running-product bias correction for changing betas is not "
               "tied."),
    terms=(),
    lean_identity="""
∀ (K : ℕ) (b1 b2 f s e : ℝ) (ξ : ℕ → ℝ), 0 ≤ b1 → b1 < 1 → 0 ≤ b2 → b2 < 1 → 0 < s →
  let a : Fin K → Fin K → ℝ := fun t k => if k ≤ t then Ops.emaWeight b1 ((t : ℕ) + 1) ((k : ℕ) + 1) else 0
  let c : Fin K → Fin K → ℝ := fun t k => if k ≤ t then Ops.emaWeight b2 ((t : ℕ) + 1) ((k : ℕ) + 1) else 0
  (∀ t k, 0 ≤ a t k) ∧ (∀ t, ∑ k, a t k = 1) ∧ (∀ t k, 0 ≤ c t k) ∧ (∀ t, ∑ k, c t k = 1) ∧
  (0 < b2 → ∀ t k, c t k = 0 → a t k = 0) ∧
  ∀ t : Fin K, Ops.adamUpdate b1 b2 (e * s) (fun j => f + s * ξ j) ((t : ℕ) + 1) =
    (∑ k, a t k * (f / s + ξ ((k : ℕ) + 1))) /
      (Real.sqrt (∑ k, c t k * (f / s + ξ ((k : ℕ) + 1)) ^ 2) + e)
""",
)

ADAM_SDE_EMA_RHO = Claim(
    name="adam_sde_ema_rho",
    used_by="not yet consumed by the engine; ρ_t² of the shipped β2 rows (burn-in, window conditions)",
    statement="For 0 ≤ β < 1, t ≥ 1: Σ_{k=1}^t emaWeight β t k² = ((1 − β)/(1 + β)) ((1 + β^t)/(1 − β^t)).",
    terms=(),
    lean_identity="""
∀ (b : ℝ) (t : ℕ), 0 ≤ b → b < 1 → 1 ≤ t →
  ∑ k ∈ Finset.Icc 1 t, Ops.emaWeight b t k ^ 2 = (1 - b) / (1 + b) * ((1 + b ^ t) / (1 - b ^ t))
""",
)

ADAM_SDE_EMA_LAMBDA = Claim(
    name="adam_sde_ema_lambda",
    used_by=("Elementwise.response_claims, read by sde.schedule; the β-dependent constants of the shipped rows in linear_response "
             "(Λ_t² = Σ a²/c) and susceptibility_bounds (Σ a/√c), uniform in t"),
    statement=("For the shipped bias-corrected EMA rows a = emaWeight β1, c = emaWeight β2 at step t + 1 "
               "(0 ≤ β1 < 1, 0 < β2 < 1): Σ_k a_k²/c_k = P Σ_j (β1²/β2)^j with P between (1 − β1)² and 1/(1 − β2), so "
               "Λ_t² ≤ β2/((1 − β2)(β2 − β1²)) for every t when β1² < β2, and Λ_t² ≥ (1 − β1)² (t + 1) when "
               "β2 ≤ β1²; likewise Σ_k a_k/√c_k = Q Σ_j (β1/√β2)^j with Q between 1 − β1 and 1/√(1 − β2), so it is "
               "≤ √β2/(√(1 − β2)(√β2 − β1)) when β1 < √β2 and ≥ (1 − β1)(t + 1) when √β2 ≤ β1. Hence Λ_t is "
               "bounded in t iff β1² < β2, and Σ_k a_k/√c_k iff β1 < √β2."),
    terms=(),
    lean_identity="""
∀ (K : ℕ) (b1 b2 : ℝ) (t : Fin K), 0 ≤ b1 → b1 < 1 → 0 < b2 → b2 < 1 →
  let a : Fin K → ℝ := fun k => if k ≤ t then Ops.emaWeight b1 ((t : ℕ) + 1) ((k : ℕ) + 1) else 0
  let c : Fin K → ℝ := fun k => if k ≤ t then Ops.emaWeight b2 ((t : ℕ) + 1) ((k : ℕ) + 1) else 0
  (b1 ^ 2 < b2 → ∑ k, a k ^ 2 / c k ≤ b2 / ((1 - b2) * (b2 - b1 ^ 2))) ∧
  (b2 ≤ b1 ^ 2 → (1 - b1) ^ 2 * ((t : ℕ) + 1) ≤ ∑ k, a k ^ 2 / c k) ∧
  (b1 < Real.sqrt b2 →
    ∑ k, a k / Real.sqrt (c k) ≤ Real.sqrt b2 / (Real.sqrt (1 - b2) * (Real.sqrt b2 - b1))) ∧
  (Real.sqrt b2 ≤ b1 → (1 - b1) * ((t : ℕ) + 1) ≤ ∑ k, a k / Real.sqrt (c k))
""",
)

ADAM_SDE_VAR_M_LOWER = Claim(
    name="adam_sde_var_m_lower",
    used_by="not yet consumed by the engine; Var M_K ≥ K in every memory class (window n = K)",
    statement=("For K unit-sum rows over n innovations, Σ_k W_k = K (W_k = Σ_t a_tk), so by Cauchy–Schwarz "
               "K² ≤ n Σ_k W_k²; on the shipped window (n = K) Var M_K = Σ W² ≥ K."),
    terms=(),
    lean_identity="""
∀ (n K : ℕ) (a : Fin K → Fin n → ℝ), (∀ t, ∑ k, a t k = 1) →
  ∑ k, ∑ t, a t k = K ∧ (K : ℝ) ^ 2 ≤ n * ∑ k, (∑ t, a t k) ^ 2
""",
)

ADAM_SDE_LINEAR_RESPONSE = Claim(
    name="adam_sde_linear_response",
    used_by="Elementwise.response_claims, read by sde.schedule; the drift remainder of Adam's linear response",
    statement=("For iid N(0, 1) innovations, rows with Σ a = Σ c = 1, c ≥ 0 and c_k = 0 ⇒ a_k = 0, e > 0: "
               "|E u(r) − J r| ≤ (1 + 2Λ) r² / e² for every r, Λ = √(Σ a²/c) (pathwise |m| ≤ Λ √V and "
               "|u''| ≤ (2 + 4Λ)/e²). Λ_t of the shipped EMA rows is bounded in t exactly when β1² < β2 "
               "(`adam_sde_ema_lambda`); the β-free constant needs E V^{-1} < ∞ (Lemma N), not formalized."),
    terms=(),
    lean_identity=PROBABILITY + """
  (n : ℕ) (ξ : Fin n → Ω → ℝ) (a c : Fin n → ℝ) (e : ℝ),""" + IID_GAUSSIAN + """ 0 < e →
  (∀ k, 0 ≤ c k) → (∀ k, c k = 0 → a k = 0) → ∑ k, a k = 1 → ∑ k, c k = 1 →
  let u : ℝ → Ω → ℝ := fun r ω =>
    (∑ k, a k * (r + ξ k ω)) / (Real.sqrt (∑ k, c k * (r + ξ k ω) ^ 2) + e)
  let J := ∑ k, a k * ∫ ω, ξ k ω ^ 2 / (Real.sqrt (∑ l, c l * ξ l ω ^ 2) + e)
  ∀ r, |(∫ ω, u r ω) - J * r| ≤ (1 + 2 * Real.sqrt (∑ k, a k ^ 2 / c k)) / e ^ 2 * r ^ 2
""",
)

CLAIMS = (ADAM_SDE_SCALE_INVARIANCE, ADAM_SDE_CENTRING, ADAM_SDE_CROSS_COVARIANCE, ADAM_SDE_SUSCEPTIBILITY,
          ADAM_SDE_LINEAR_RESPONSE, ADAM_SDE_SUSCEPTIBILITY_BOUNDS, ADAM_SDE_DENOMINATOR_SECOND_MOMENT,
          ADAM_SDE_DENOMINATOR_FOURTH_MOMENT, ADAM_SDE_DENOMINATOR_WINDOW, ADAM_SDE_INTEGRATED_COVARIANCE,
          ADAM_SDE_EXECUTED_TIE, ADAM_SDE_EMA_RHO, ADAM_SDE_EMA_LAMBDA, ADAM_SDE_VAR_M_LOWER)
EXTRA_THEOREMS: tuple[str, ...] = ()
__all__ = claim_exports(globals())

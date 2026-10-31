"""One coordinate of the executed Adam step under iid gradient innovations, Gaussian except for the centring and
cross-covariance claims, which need only a sign-symmetric law (task 47, parts A-D of
`docs/research/adam_sde_theorem.md`).

The step is u = (Σ_k a_k g_k) / (√(Σ_k c_k g_k²) + ε) with GENERAL weight rows a, c over the innovations of a
window, so every statement covers the bias-corrected EMA rows of any β schedule at every step; with
g_k = f + s ξ_k (ξ iid N(0, 1)) and ε = e s it reads, by scale invariance, u = Σ a (r + ξ) / (√(Σ c (r + ξ)²) + e),
r = f / s. No exponent reading: these are the exact finite-size facts behind `sde.schedule`'s stated response
laws for Adam. `sde.schedule` reads them through the transform data `Transform.centring_claims` /
`response_claims` (`Innovations`); the denominator second moment (hybrid and slow memory) is not yet read.

Lean: statements generated into `formal/TensorEngine/Generated/AdamSde.lean`; proofs in
`formal/TensorEngine/Proofs/AdamSde.lean` (helpers in `Proofs/AdamSde/`)."""
from __future__ import annotations

from .core import Claim, PROBABILITY, claim_exports

AREA = "AdamSde"
LEAN_IMPORTS: tuple[str, ...] = (
    "Mathlib.Probability.Distributions.Gaussian.Real",
    "Mathlib.Probability.HasLaw",
    "Mathlib.Probability.Moments.Covariance",
    "Mathlib.Probability.Moments.Variance",
)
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
    statement=("For iid innovations with a sign-symmetric law μ: E[ξ_i ξ_j φ(ξ²)] = 0 for i ≠ j and measurable φ; "
               "hence, when E ξ² < ∞, at r = 0 two steps u_s, u_t over a common window (rows a₁, c₁ and a₂, c₂, "
               "e > 0) have "
               "Cov(u_s, u_t) = Σ_k a₁_k a₂_k E[ξ_k² ψ₁ ψ₂] with ψ = 1 / (√(Σ c ξ²) + e), which is ≥ 0 when "
               "a₁_k a₂_k ≥ 0."),
    terms=(),
    lean_identity=PROBABILITY + """
  (n : ℕ) (μ : Measure ℝ) [IsProbabilityMeasure μ] (ξ : Fin n → Ω → ℝ) (a₁ c₁ a₂ c₂ : Fin n → ℝ) (e : ℝ),
  Integrable (fun y => y ^ 2) μ →""" + IID_SYMMETRIC + """ 0 < e →
  let ψ : (Fin n → ℝ) → Ω → ℝ := fun c ω => 1 / (Real.sqrt (∑ k, c k * ξ k ω ^ 2) + e)
  let u : (Fin n → ℝ) → (Fin n → ℝ) → Ω → ℝ := fun a c ω => (∑ k, a k * ξ k ω) * ψ c ω
  (∀ (φ : (Fin n → ℝ) → ℝ) (i j : Fin n), Measurable φ → i ≠ j →
    ∫ ω, ξ i ω * ξ j ω * φ (fun k => ξ k ω ^ 2) = 0) ∧
  covariance (u a₁ c₁) (u a₂ c₂) volume =
    ∑ k, a₁ k * a₂ k * ∫ ω, ξ k ω ^ 2 * ψ c₁ ω * ψ c₂ ω ∧
  ((∀ k, 0 ≤ a₁ k * a₂ k) → 0 ≤ covariance (u a₁ c₁) (u a₂ c₂) volume)
""",
)

ADAM_SDE_SUSCEPTIBILITY_BOUNDS = Claim(
    name="adam_sde_susceptibility_bounds",
    used_by=("Elementwise.response_claims, read by sde.schedule; the finite, nonzero susceptibility of Adam's "
             "response under Gaussian innovations (what CENTRED_RESPONSE_SUSCEPTIBILITY states otherwise). Bounds "
             "on J only: J = dE u/dr at 0 is not yet proved"),
    statement=("For iid N(0, 1) innovations, rows a, c ≥ 0 with unit sums and e > 0, "
               "J = Σ_k a_k E[ξ_k² / (√(Σ c ξ²) + e)] satisfies Σ_k a_k / (√(1 + 2 c_k) + e) ≤ J ≤ 1 / e and "
               "|J − 1/(1 + e)| ≤ √6 ρ / (e (1 + e)), ρ = √(Σ c²) (Jensen under ξ_k² dP from below, "
               "AM-GM with E ξ⁴ = 3 and E(V − 1)² = 2ρ² for the concentration)."),
    terms=(),
    lean_identity=PROBABILITY + """
  (n : ℕ) (ξ : Fin n → Ω → ℝ) (a c : Fin n → ℝ) (e : ℝ),""" + IID_GAUSSIAN + """ 0 < e →
  (∀ k, 0 ≤ a k) → (∀ k, 0 ≤ c k) → ∑ k, a k = 1 → ∑ k, c k = 1 →
  let J := ∑ k, a k * ∫ ω, ξ k ω ^ 2 / (Real.sqrt (∑ l, c l * ξ l ω ^ 2) + e)
  ∑ k, a k / (Real.sqrt (1 + 2 * c k) + e) ≤ J ∧ J ≤ 1 / e ∧
    |J - 1 / (1 + e)| ≤ Real.sqrt 6 * Real.sqrt (∑ k, c k ^ 2) / (e * (1 + e))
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
               "|Var S − Σ W² / (1 + e)²| ≤ 2√6 / (e² (1 + e)) Σ_k W_k Σ_t a_tk ρ_t."),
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
    ≤ 2 * Real.sqrt 6 / (e ^ 2 * (1 + e)) * ∑ k, W k * ∑ t, a t k * Real.sqrt (∑ l, c t l ^ 2)
""",
)

CLAIMS = (ADAM_SDE_SCALE_INVARIANCE, ADAM_SDE_CENTRING, ADAM_SDE_CROSS_COVARIANCE, ADAM_SDE_SUSCEPTIBILITY_BOUNDS,
          ADAM_SDE_DENOMINATOR_SECOND_MOMENT, ADAM_SDE_INTEGRATED_COVARIANCE)
EXTRA_THEOREMS: tuple[str, ...] = ()
__all__ = claim_exports(globals())

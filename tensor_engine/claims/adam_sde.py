"""One coordinate of the executed Adam step u = (Σ_k a_k g_k) / (√(Σ_k c_k g_k²) + ε) under iid gradient innovations,
for general weight rows a, c (so the bias-corrected EMA rows of any β schedule are covered): Gaussian, except the
centring and cross-covariance claims, which need a sign-symmetric law (task 47; `docs/research/adam_sde_theorem.md`).
`sde.schedule` reads them through `Transform.centring_claims` / `response_claims` / `response_scope` (`Innovations`),
for constant betas and a frozen parameter (`adam_sde_executed_tie`), with the β-free response (`neg_moment`,
`linear_response_uniform`, `ema_linear_response`) and the e-free claims `adam_sde_limit_classes` consumes; the
denominator moments, the window bound, `adam_sde_ema_rho` and `ema_lambda` (context) are not read. Lean: statements
in `Generated/AdamSde.lean`, proofs in `Proofs/AdamSde.lean` (helpers in `Proofs/AdamSde/`)."""
from __future__ import annotations

from .core import Bounds, Claim, PROBABILITY, claim_exports

AREA = "AdamSde"
LEAN_IMPORTS: tuple[str, ...] = ("Mathlib.Probability.Distributions.Gaussian.Real", "TensorEngine.OpsReal.Updates")
LEAN_OPENS = ("MeasureTheory", "ProbabilityTheory")

IID_GAUSSIAN = """
  iIndepFun ξ → (∀ k, HasLaw (ξ k) (gaussianReal 0 1)) →"""
IID_SYMMETRIC = """
  μ.map (fun y => -y) = μ → iIndepFun ξ → (∀ k, HasLaw (ξ k) μ) →"""
# independent entries with their own symmetric laws
INDEPENDENT_SYMMETRIC = """
  (∀ k, Integrable (fun y => y) (μ k)) → (∀ k, (μ k).map (fun y => -y) = μ k) →
  iIndepFun ξ → (∀ k, HasLaw (ξ k) (μ k)) →"""

ADAM_SDE_SCALE_INVARIANCE = Claim(
    name="adam_sde_scale_invariance",
    used_by=("Elementwise.response_claims, read by sde.schedule; the change of variables behind its co-scaled eps "
             "(EpsilonResponse.CO_SCALED): the step at gradients f + s ξ and ε = e s is the step at f / s + ξ and e"),
    statement=("For any weight rows a, c, innovations ξ, f, e and s > 0: "
               "Σ a (f + s ξ) / (√(Σ c (f + s ξ)²) + e s) = Σ a (f/s + ξ) / (√(Σ c (f/s + ξ)²) + e). So the law of "
               "the steps depends on (f, s, ε) only through r = f / s and e = ε / s."),
    terms=(),
    lean_identity="""
∀ (n : ℕ) (a c ξ : Fin n → ℝ) (f s e : ℝ) (hd_positive_rescaling : 0 < s),
  (∑ k, a k * (f + s * ξ k)) / (Real.sqrt (∑ k, c k * (f + s * ξ k) ^ 2) + e * s) =
    (∑ k, a k * (f / s + ξ k)) / (Real.sqrt (∑ k, c k * (f / s + ξ k) ^ 2) + e)
""",
)

ADAM_SDE_CENTRING = Claim(
    name="adam_sde_centring",
    used_by=("Elementwise.centring_claims and response_claims, read by sde.schedule; for stated sign-symmetric "
             "innovations (Gaussian among them), the zero offset of the fixed-memory step at every batch size, with "
             "no B vs √D condition, and the centring of the Gaussian response"),
    statement=("For independent innovations ξ_k with sign-symmetric integrable laws μ_k (μ_k∘neg = μ_k, E|ξ_k| < ∞; "
               "not nec. identical), any weight rows a, c and e > 0, the step u(r) = Σ a (r + ξ) / (√(Σ c (r + ξ)²) "
               "+ e) is integrable, odd in mean, E u(−r) = −E u(r), and E u(0) = 0 (the proof flips the signs of all "
               "coordinates, which preserves ⊗ μ_k)."),
    terms=(),
    lean_identity=PROBABILITY + """
  (n : ℕ) (μ : Fin n → Measure ℝ) [hd_probability_space : ∀ k, IsProbabilityMeasure (μ k)]
  (ξ : Fin n → Ω → ℝ) (a c : Fin n → ℝ) (e : ℝ),""" + INDEPENDENT_SYMMETRIC + """ 0 < e →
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
               "non-integrable integrands); hence at r = 0 two steps u_s, u_t over a common window (rows a₁, c₁ and "
               "a₂, c₂, e > 0) have Cov(u_s, u_t) = Σ_k a₁_k a₂_k E[ξ_k² ψ₁ ψ₂] with ψ = 1 / (√(Σ c ξ²) + e), "
               "which is ≥ 0 when a₁_k a₂_k ≥ 0."),
    terms=(),
    lean_identity=PROBABILITY + """
  (n : ℕ) (μ : Measure ℝ) [hd_probability_space : IsProbabilityMeasure μ] (ξ : Fin n → Ω → ℝ) (a₁ c₁ a₂ c₂ : Fin n → ℝ) (e : ℝ),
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
               "AM-GM with E ξ⁴ = 3 and E(V − 1)² = 2ρ² for the concentration). The 1/e bound and the concentration "
               "bound are vacuous at the shipped e = ε/s ≲ 1e-3; the e-free bound J ≤ √(2/π) Σ_k a_k / √c_k holds "
               "when c_k = 0 ⇒ a_k = 0 (√V ≥ √c_k |ξ_k| and E|ξ| = √(2/π)) but is uniform in t on the shipped rows "
               "only for β1 < √β2 (adam_sde_ema_lambda). Superseded for the shipped rows by the t-uniform e-free "
               "J ≤ √(3K₁) of adam_sde_ema_linear_response_efree."),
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
               "|Var S − Σ W² / (1 + e)²| ≤ 2√6 / (e² (1 + e)) Σ_k W_k Σ_t a_tk ρ_t. The 1/e² bound and the "
               "concentration bound are vacuous at the shipped e; the e-free bound Var S ≤ Σ_k (Σ_t a_tk / √c_tk)² "
               "holds when c_tk = 0 ⇒ a_tk = 0 (|ξ_k| Σ_t a_tk ψ_t ≤ Σ_t a_tk / √c_tk pathwise) but, on the shipped "
               "rows, is t-uniform (so O(K)) only for β1 < √β2 (adam_sde_ema_lambda). Superseded for the shipped "
               "rows by adam_sde_ema_integrated_covariance_efree (Var S_K = O(K) at every e)."),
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
               "(1 − β2) log N → 0. A window containing step 1 has ρ_1 = 1, so the bound is at least 60/λ⁴, vacuous "
               "for λ ≲ 2.8: it is meant for rows after a burn-in."),
    terms=(),
    lean_identity=PROBABILITY + """
  (n K : ℕ) (ξ : Fin n → Ω → ℝ) (c : Fin K → Fin n → ℝ) (r lam : ℝ),""" + IID_GAUSSIAN + """
  (∀ t, ∑ k, c t k = 1) → ∀ (hd_positive_tolerance : 0 < lam),
  let V : Fin K → Ω → ℝ := fun t ω => ∑ k, c t k * (r + ξ k ω) ^ 2
  volume.real {ω | ∃ t, lam ≤ |V t ω / (1 + r ^ 2) - 1|} ≤
    ∑ t, (48 * ∑ k, c t k ^ 4 + 12 * (∑ k, c t k ^ 2) ^ 2) / lam ^ 4
""",
)

ADAM_SDE_EXECUTED_TIE = Claim(
    name="adam_sde_executed_tie",
    used_by=("Elementwise.response_claims, read by sde.schedule; ties the AdamSde claims to the executed op "
             "Ops.adamUpdate"),
    statement=("At gradients g_j = f + s ξ_j (constant mean f and scale s over the window: a frozen parameter) and "
               "eps = e s (s > 0, constant β1, β2 ∈ [0, 1)), the executed one-coordinate Adam update at every step "
               "t + 1 ≤ K equals Σ_k a_tk (f/s + ξ_{k+1}) / (√(Σ_k c_tk (f/s + ξ_{k+1})²) + e), with a, c the "
               "shipped bias-corrected EMA rows on the window Fin K (zero for k > t); these are nonnegative with "
               "unit sums, and for β2 > 0 c_tk = 0 ⇒ a_tk = 0, so every AdamSde claim applies to the executed op at "
               "r = f/s. Constant betas only: the shipped running-product bias correction for changing betas is not "
               "tied."),
    terms=(),
    lean_identity="""
∀ (K : ℕ) (b1 b2 f s e : ℝ) (ξ : ℕ → ℝ) (hf_optimizer_betas : 0 ≤ b1) (hf_optimizer_betas : b1 < 1)
  (hf_optimizer_betas : 0 ≤ b2) (hf_optimizer_betas : b2 < 1), 0 < s →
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
∀ (b : ℝ) (t : ℕ) (hf_optimizer_betas : 0 ≤ b) (hf_optimizer_betas : b < 1) (hd_step_count : 1 ≤ t),
  ∑ k ∈ Finset.Icc 1 t, Ops.emaWeight b t k ^ 2 = (1 - b) / (1 + b) * ((1 + b ^ t) / (1 - b ^ t))
""",
)

ADAM_SDE_EMA_LAMBDA = Claim(
    name="adam_sde_ema_lambda",
    used_by=("context only, no longer read: the engine's window is β2 > 0 (adam_sde_ema_linear_response), not "
             "β1² < β2; the β-dependent constants of the shipped rows in linear_response (Λ_t² = Σ a²/c) and "
             "susceptibility_bounds (Σ a/√c), uniform in t when β1² < β2"),
    statement=("For the shipped bias-corrected EMA rows a = emaWeight β1, c = emaWeight β2 at step t + 1 "
               "(0 ≤ β1 < 1, 0 < β2 < 1): Σ_k a_k²/c_k = P Σ_j (β1²/β2)^j with P between (1 − β1)² and 1/(1 − β2), so "
               "Λ_t² ≤ β2/((1 − β2)(β2 − β1²)) for every t when β1² < β2, and Λ_t² ≥ (1 − β1)² (t + 1) when "
               "β2 ≤ β1²; likewise Σ_k a_k/√c_k = Q Σ_j (β1/√β2)^j with Q between 1 − β1 and 1/√(1 − β2), so it is "
               "≤ √β2/(√(1 − β2)(√β2 − β1)) when β1 < √β2 and ≥ (1 − β1)(t + 1) when √β2 ≤ β1. Hence Λ_t is "
               "bounded in t iff β1² < β2, and Σ_k a_k/√c_k iff β1 < √β2."),
    terms=(),
    lean_identity="""
∀ (K : ℕ) (b1 b2 : ℝ) (t : Fin K) (hf_optimizer_betas : 0 ≤ b1) (hf_optimizer_betas : b1 < 1), 0 < b2 →
  ∀ (hf_optimizer_betas : b2 < 1),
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
    used_by=("Elementwise.response_claims, read by sde.schedule; the lower half of Var M_K = Θ(K) in every memory "
             "class (window n = K)"),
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
               "(`adam_sde_ema_lambda`); the β-free constant is adam_sde_linear_response_uniform."),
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

ADAM_SDE_NEG_MOMENT = Claim(
    name="adam_sde_neg_moment",
    used_by=("Elementwise.response_claims, read by sde.schedule; the denominator input of "
             "adam_sde_linear_response_uniform (p = 1) and of adam_sde_ema_neg_moment, which adam_sde_limit_classes "
             "consumes at p = 1, 2, 3"),
    statement=("For iid N(0, 1) innovations, a row c ≥ 0 with at least m > 2p weights c_k ≥ c_* > 0 (p ≥ 1) and any r: "
               "V = Σ c (r + ξ)² has 1/V^p integrable and E[1/V^p] ≤ 1/Π_{j < p} ((m − 2p + 2j) c_*), the "
               "χ²_m moment E[(c_* χ²_m)^{−p}] (exact for m equal weights and r = 0). 1/V^p = ∫_0^∞ λ^{p−1} e^{−λV} "
               "dλ/(p − 1)!, Tonelli, E e^{−λ c (r + ξ)²} ≤ (1 + 2λc)^{−1/2} by completing the square, and "
               "∫_0^∞ λ^{p−1} (1 + 2λc_*)^{−m/2} dλ as a double Γ integral. Only the m largest weights enter."),
    terms=(),
    lean_identity=PROBABILITY + """
  (n : ℕ) (ξ : Fin n → Ω → ℝ) (c : Fin n → ℝ) (cs r : ℝ) (m p : ℕ),""" + IID_GAUSSIAN + """
  (∀ k, 0 ≤ c k) → 0 < cs → ∀ (hd_inverse_order : 1 ≤ p), 2 * p < m → m ≤ (Finset.univ.filter fun k => cs ≤ c k).card →
  let V : Ω → ℝ := fun ω => ∑ k, c k * (r + ξ k ω) ^ 2
  Integrable (fun ω => 1 / V ω ^ p) ∧
    ∫ ω, 1 / V ω ^ p ≤ 1 / ∏ j ∈ Finset.range p, (((m : ℝ) - 2 * p + 2 * j) * cs)
""",
)

ADAM_SDE_EMA_NEG_MOMENT = Claim(
    name="adam_sde_ema_neg_moment",
    bounds=Bounds.UPPER,
    used_by=("Elementwise.response_claims, read by sde.schedule through adam_sde_limit_classes, which consumes it at "
             "p = 1, 2, 3 (the denominator moments of the e-free remainder, susceptibility and integrated "
             "covariance of the shipped rows)"),
    statement=("For the shipped bias-corrected β2 rows (as in adam_sde_executed_tie, β2 = β2(K) ∈ [β_min, 1) for each "
               "window of K steps, β_min > 0), iid N(0, 1) innovations ξ_1, ξ_2, …, p ≥ 1 and every step t + 1 ≥ 2p + 1 "
               "and shift s: E[1/V_t(s)^p] ≤ K_p = ((2p + 1) exp(1/β_min)/β_min^{2p})^p/Π_{i < p} (2i + 1), uniform "
               "in t, K and β2 (adam_sde_neg_moment on the j + 2p newest weights, j = min(t + 1 − 2p, ⌊1/(1 − β2)⌋), "
               "all ≥ c_* = (1 − β2) β2^{j+2p−1}/(1 − β2^{t+1}): (j + 2p) c_* ≥ β2^{2p} exp(−1/β2) and "
               "(j + 2i)/(j + 2p) ≥ (2i + 1)/(2p + 1)). K₁ = 3 exp(1/β_min)/β_min² (adam_sde_ema_linear_response's "
               "K_V), K₂ = (5 exp(1/β_min)/β_min⁴)²/3, K₃ = (7 exp(1/β_min)/β_min⁶)³/15; as β_min → 1, K₁, K₂, K₃ → "
               "8.2, 62, 469 against the uniform optimum of the χ² bound, 3, 8.4, 23 (the two worst cases, step "
               "2p + 1 at β2 → 1 and t ≫ 1/(1 − β2), are combined, which costs about e^p). It blows up as β_min → 0, "
               "like the paper's Lemma N."),
    terms=(),
    lean_identity=PROBABILITY + """
  (ξ : ℕ → Ω → ℝ) (b2 : ℕ → ℝ) (bmin : ℝ) (p : ℕ),
  iIndepFun ξ → (∀ j, HasLaw (ξ j) (gaussianReal 0 1)) →
  0 < bmin → (∀ K, bmin ≤ b2 K ∧ b2 K < 1) → ∀ (hd_inverse_order : 1 ≤ p),
  let c : (K : ℕ) → Fin K → Fin K → ℝ := fun K t k =>
    if k ≤ t then Ops.emaWeight (b2 K) ((t : ℕ) + 1) ((k : ℕ) + 1) else 0
  let Kp := ((2 * p + 1) * Real.exp (1 / bmin) / bmin ^ (2 * p)) ^ p / ∏ i ∈ Finset.range p, (2 * (i : ℝ) + 1)
  ∀ (K : ℕ) (t : Fin K), 2 * p ≤ (t : ℕ) → ∀ s : ℝ,
    Integrable (fun ω => 1 / (∑ k, c K t k * (s + ξ ((k : ℕ) + 1) ω) ^ 2) ^ p) ∧
      ∫ ω, 1 / (∑ k, c K t k * (s + ξ ((k : ℕ) + 1) ω) ^ 2) ^ p ≤ Kp
""",
)

ADAM_SDE_LINEAR_RESPONSE_UNIFORM = Claim(
    name="adam_sde_linear_response_uniform",
    used_by="Elementwise.response_claims, read by sde.schedule; the β-free form of adam_sde_linear_response",
    statement=("For iid N(0, 1) innovations, rows a, c ≥ 0 with unit sums, c_k = 0 ⇒ a_k = 0, e > 0, and "
               "E[1/V(s)] ≤ K (1/V(s) integrable) for V(s) = Σ c (s + ξ)², |s| ≤ 1, K > 0: "
               "|E u(r) − J r| ≤ max((1 + 2√(2K))/e², 3/e) r² for every r. No Λ = √(Σ a²/c): along the line the "
               "pathwise |u''| ≤ (2 + 4|m|/√V)/e², Tonelli moves E inside the Taylor integral, and AM–GM gives "
               "E|m|/√V ≤ √(E m² · E[1/V]) ≤ √(2K); |r| > 1 is the crude |E u| + |J r| ≤ (1 + 2|r|)/e. The 1/e² "
               "factor is the same as in adam_sde_linear_response (large at the shipped e = ε/s)."),
    terms=(),
    lean_identity=PROBABILITY + """
  (n : ℕ) (ξ : Fin n → Ω → ℝ) (a c : Fin n → ℝ) (e K : ℝ),""" + IID_GAUSSIAN + """ 0 < e →
  (∀ k, 0 ≤ a k) → (∀ k, 0 ≤ c k) → (∀ k, c k = 0 → a k = 0) → ∑ k, a k = 1 → ∑ k, c k = 1 → 0 < K →
  (∀ s, |s| ≤ 1 → Integrable (fun ω => 1 / ∑ k, c k * (s + ξ k ω) ^ 2) ∧
    ∫ ω, 1 / ∑ k, c k * (s + ξ k ω) ^ 2 ≤ K) →
  let u : ℝ → Ω → ℝ := fun r ω =>
    (∑ k, a k * (r + ξ k ω)) / (Real.sqrt (∑ k, c k * (r + ξ k ω) ^ 2) + e)
  let J := ∑ k, a k * ∫ ω, ξ k ω ^ 2 / (Real.sqrt (∑ l, c l * ξ l ω ^ 2) + e)
  ∀ r, |(∫ ω, u r ω) - J * r| ≤ max ((1 + 2 * Real.sqrt (2 * K)) / e ^ 2) (3 / e) * r ^ 2
""",
)

ADAM_SDE_EMA_LINEAR_RESPONSE = Claim(
    name="adam_sde_ema_linear_response",
    used_by=("Elementwise.response_claims, read by sde.schedule; the e-dependent remainder (1/e²) of Adam's response "
             "for steps t + 1 ≥ 3, uniform in t, K and β1 for every β2 ≥ β_min > 0, so the response claims need no "
             "window beyond β2 > 0 (steps 1, 2: adam_sde_linear_response with Λ² ≤ 2/β2, the lemma lambda_sq_early). "
             "adam_sde_limit_classes uses the e-free form instead (adam_sde_ema_linear_response_efree)"),
    statement=("For the shipped bias-corrected rows (as in adam_sde_executed_tie) at step t + 1 ≥ 3 of a window of K "
               "steps, iid N(0, 1) innovations ξ_1, ξ_2, …, any β1 ∈ [0, 1), β2 ∈ [β_min, 1) with β_min > 0 and "
               "e > 0: E[1/V(r)] ≤ K_V = 3 exp(1/β_min)/β_min² for every r (adam_sde_neg_moment on the j + 2 newest "
               "weights, j = min(t − 1, ⌊1/(1 − β2)⌋)), and |E u(r) − J r| ≤ max((1 + 2√(2K_V))/e², 3/e) r² for "
               "every r: uniform in t, K and β1, with K_V depending on β_min only (K_V → 3 exp(1) as β_min → 1, so no "
               "growth as β2 → 1), unlike Λ_t (adam_sde_ema_lambda). K_V blows up as β_min → 0 (the paper's Lemma N "
               "has β2^{-3}); steps 1, 2 are not covered (adam_sde_linear_response with Λ² ≤ 2/β2 gives them)."),
    terms=(),
    lean_identity=PROBABILITY + """
  (ξ : ℕ → Ω → ℝ) (K : ℕ) (b1 b2 bmin e : ℝ) (t : Fin K),
  iIndepFun ξ → (∀ j, HasLaw (ξ j) (gaussianReal 0 1)) →
  ∀ (hf_optimizer_betas : 0 ≤ b1) (hf_optimizer_betas : b1 < 1), 0 < bmin → bmin ≤ b2 → ∀ (hf_optimizer_betas : b2 < 1),
    0 < e → 2 ≤ (t : ℕ) →
  let a : Fin K → ℝ := fun k => if k ≤ t then Ops.emaWeight b1 ((t : ℕ) + 1) ((k : ℕ) + 1) else 0
  let c : Fin K → ℝ := fun k => if k ≤ t then Ops.emaWeight b2 ((t : ℕ) + 1) ((k : ℕ) + 1) else 0
  let KV := 3 * Real.exp (1 / bmin) / bmin ^ 2
  (∀ r, Integrable (fun ω => 1 / ∑ k, c k * (r + ξ ((k : ℕ) + 1) ω) ^ 2) ∧
    ∫ ω, 1 / ∑ k, c k * (r + ξ ((k : ℕ) + 1) ω) ^ 2 ≤ KV) ∧
  ∀ r, |(∫ ω, (∑ k, a k * (r + ξ ((k : ℕ) + 1) ω)) /
        (Real.sqrt (∑ k, c k * (r + ξ ((k : ℕ) + 1) ω) ^ 2) + e)) -
      (∑ k, a k * ∫ ω, ξ ((k : ℕ) + 1) ω ^ 2 / (Real.sqrt (∑ l, c l * ξ ((l : ℕ) + 1) ω ^ 2) + e)) * r|
    ≤ max ((1 + 2 * Real.sqrt (2 * KV)) / e ^ 2) (3 / e) * r ^ 2
""",
)

ADAM_SDE_LINEAR_RESPONSE_EFREE = Claim(
    name="adam_sde_linear_response_efree",
    bounds=Bounds.UPPER,
    used_by=("the general-rows form of adam_sde_ema_linear_response_efree (J and the remainder without a power "
             "of e), consumed through it by adam_sde_limit_classes"),
    statement=("For iid N(0, 1) innovations, rows a, c ≥ 0 with unit sums, c_k = 0 ⇒ a_k = 0, e > 0, and "
               "E[1/V(s)] ≤ K₁, E[1/V(s)³] ≤ K₃ (integrable) for V(s) = Σ c (s + ξ)², |s| ≤ 1: J ≤ √(3K₁) and "
               "|E u(r) − J r| ≤ (K₁ + 2√(2K₃)) r² for |r| ≤ 1, with no power of e. J: x_k² ψ ≤ x_k²/√V and AM–GM "
               "with E ξ⁴ = 3. Remainder: along the line the pathwise |u''| ≤ 2/(√V + e)² + 4|m|/(√V (√V + e)²) "
               "(the fundamental theorem of calculus off the one point where V may vanish), ≤ 2/V + 4|m|/V^{3/2} "
               "where V > 0, which holds a.s.; Tonelli and AM–GM E|m|/V^{3/2} ≤ √(E m² · E[1/V³]) with "
               "E m² ≤ 1 + s² ≤ 2."),
    terms=(),
    lean_identity=PROBABILITY + """
  (n : ℕ) (ξ : Fin n → Ω → ℝ) (a c : Fin n → ℝ) (e K₁ K₃ : ℝ),""" + IID_GAUSSIAN + """ 0 < e →
  (∀ k, 0 ≤ a k) → (∀ k, 0 ≤ c k) → (∀ k, c k = 0 → a k = 0) → ∑ k, a k = 1 → ∑ k, c k = 1 → 0 < K₁ → 0 < K₃ →
  (∀ s, |s| ≤ 1 → Integrable (fun ω => 1 / ∑ k, c k * (s + ξ k ω) ^ 2) ∧
    ∫ ω, 1 / ∑ k, c k * (s + ξ k ω) ^ 2 ≤ K₁) →
  (∀ s, |s| ≤ 1 → Integrable (fun ω => 1 / (∑ k, c k * (s + ξ k ω) ^ 2) ^ 3) ∧
    ∫ ω, 1 / (∑ k, c k * (s + ξ k ω) ^ 2) ^ 3 ≤ K₃) →
  let u : ℝ → Ω → ℝ := fun r ω =>
    (∑ k, a k * (r + ξ k ω)) / (Real.sqrt (∑ k, c k * (r + ξ k ω) ^ 2) + e)
  let J := ∑ k, a k * ∫ ω, ξ k ω ^ 2 / (Real.sqrt (∑ l, c l * ξ l ω ^ 2) + e)
  J ≤ Real.sqrt (3 * K₁) ∧ ∀ r, |r| ≤ 1 → |(∫ ω, u r ω) - J * r| ≤ (K₁ + 2 * Real.sqrt (2 * K₃)) * r ^ 2
""",
)

ADAM_SDE_EMA_LINEAR_RESPONSE_EFREE = Claim(
    name="adam_sde_ema_linear_response_efree",
    bounds=Bounds.UPPER,
    used_by=("Elementwise.response_claims, read by sde.schedule through adam_sde_limit_classes, which consumes it "
             "(the e-free form of adam_sde_ema_linear_response: its drift at the shipped e = ε/s)"),
    statement=("For the shipped bias-corrected rows (as in adam_sde_executed_tie; β1 = β1(K) ∈ [0, 1), "
               "β2 = β2(K) ∈ [β_min, 1) for each window of K steps, β_min > 0), iid N(0, 1) innovations and e > 0: "
               "J_t ≤ √(3K₁) at every step t + 1 ≥ 3 and |E u_t(r) − J_t r| ≤ (K₁ + 2√(2K₃)) r² for |r| ≤ 1 at every "
               "step t + 1 ≥ 7, with K₁ = 3 exp(1/β_min)/β_min² and K₃ = (7 exp(1/β_min)/β_min⁶)³/15 "
               "(adam_sde_ema_neg_moment at p = 1, 3 in adam_sde_linear_response_efree): uniform in t, K, the betas "
               "and e. The constants are O(1) (K₃ ≈ 469 as β_min → 1), "
               "against the 1/e² of adam_sde_ema_linear_response; steps 1–6 keep the e-dependent remainder."),
    terms=(),
    lean_identity=PROBABILITY + """
  (ξ : ℕ → Ω → ℝ) (b1 b2 : ℕ → ℝ) (bmin e : ℝ),
  iIndepFun ξ → (∀ j, HasLaw (ξ j) (gaussianReal 0 1)) → 0 < e → 0 < bmin →
  (∀ K, 0 ≤ b1 K ∧ b1 K < 1 ∧ bmin ≤ b2 K ∧ b2 K < 1) →
  let a : (K : ℕ) → Fin K → Fin K → ℝ := fun K t k =>
    if k ≤ t then Ops.emaWeight (b1 K) ((t : ℕ) + 1) ((k : ℕ) + 1) else 0
  let c : (K : ℕ) → Fin K → Fin K → ℝ := fun K t k =>
    if k ≤ t then Ops.emaWeight (b2 K) ((t : ℕ) + 1) ((k : ℕ) + 1) else 0
  let K₁ := 3 * Real.exp (1 / bmin) / bmin ^ 2
  let K₃ := (7 * Real.exp (1 / bmin) / bmin ^ 6) ^ 3 / 15
  let J : (K : ℕ) → Fin K → ℝ := fun K t =>
    ∑ k, a K t k * ∫ ω, ξ ((k : ℕ) + 1) ω ^ 2 / (Real.sqrt (∑ l, c K t l * ξ ((l : ℕ) + 1) ω ^ 2) + e)
  (∀ (K : ℕ) (t : Fin K), 2 ≤ (t : ℕ) → J K t ≤ Real.sqrt (3 * K₁)) ∧
  ∀ (K : ℕ) (t : Fin K), 6 ≤ (t : ℕ) → ∀ r, |r| ≤ 1 →
    |(∫ ω, (∑ k, a K t k * (r + ξ ((k : ℕ) + 1) ω)) /
        (Real.sqrt (∑ k, c K t k * (r + ξ ((k : ℕ) + 1) ω) ^ 2) + e)) - J K t * r|
      ≤ (K₁ + 2 * Real.sqrt (2 * K₃)) * r ^ 2
""",
)

ADAM_SDE_INTEGRATED_COVARIANCE_EFREE = Claim(
    name="adam_sde_integrated_covariance_efree",
    used_by=("the general-rows form of adam_sde_ema_integrated_covariance_efree (the diffusion upper bound without "
             "a power of e), consumed through it by adam_sde_limit_classes"),
    statement=("For iid N(0, 1) innovations, K rows a ≥ 0, c ≥ 0 over a common window with c_tk = 0 ⇒ a_tk = 0, "
               "e > 0, and E[1/V_t²] ≤ K₂ (integrable, V_t = Σ_k c_tk ξ_k²) for the rows t ≥ t₀: at r = 0, "
               "S ∈ L² and √Var S ≤ (3K₂)^{1/4} √(Σ_k W_k²) + √(Σ_k (Σ_{t < t₀} a_tk/√c_tk)²), with no power of e. "
               "Var S = Σ_k E[ξ_k² B_k²], B_k = Σ_t a_tk ψ_t (adam_sde_cross_covariance); E[ξ_k² ψ_t²] ≤ √(3K₂) for "
               "t ≥ t₀ (ψ² ≤ 1/V, AM–GM, E ξ⁴ = 3) and ≤ 1/c_tk for t < t₀ (|ξ_k| ψ_t ≤ 1/√c_tk), then "
               "E(Σ_t a_tk |ξ_k| ψ_t)² ≤ (Σ_t a_tk β_t)² (weighted Cauchy–Schwarz) and Minkowski over k."),
    terms=(),
    lean_identity=PROBABILITY + """
  (n K : ℕ) (ξ : Fin n → Ω → ℝ) (a c : Fin K → Fin n → ℝ) (e K₂ : ℝ) (t₀ : ℕ),""" + IID_GAUSSIAN + """
  0 < e → 0 < K₂ → (∀ t k, 0 ≤ a t k) → (∀ t k, 0 ≤ c t k) → (∀ t k, c t k = 0 → a t k = 0) →
  (∀ t : Fin K, t₀ ≤ (t : ℕ) → Integrable (fun ω => 1 / (∑ k, c t k * ξ k ω ^ 2) ^ 2) ∧
    ∫ ω, 1 / (∑ k, c t k * ξ k ω ^ 2) ^ 2 ≤ K₂) →
  let ψ : Fin K → Ω → ℝ := fun t ω => 1 / (Real.sqrt (∑ k, c t k * ξ k ω ^ 2) + e)
  let S : Ω → ℝ := fun ω => ∑ t, (∑ k, a t k * ξ k ω) * ψ t ω
  let W : Fin n → ℝ := fun k => ∑ t, a t k
  MemLp S 2 ∧ Real.sqrt (variance S volume) ≤ Real.sqrt (Real.sqrt (3 * K₂)) * Real.sqrt (∑ k, W k ^ 2) +
    Real.sqrt (∑ k, (∑ t : Fin K, if (t : ℕ) < t₀ then a t k / Real.sqrt (c t k) else 0) ^ 2)
""",
)

ADAM_SDE_EMA_INTEGRATED_COVARIANCE_EFREE = Claim(
    name="adam_sde_ema_integrated_covariance_efree",
    used_by=("Elementwise.response_claims, read by sde.schedule through adam_sde_limit_classes, which consumes it "
             "(the e-free form of adam_sde_integrated_covariance's Var S ≤ Var M/e², at r = 0)"),
    statement=("For the shipped bias-corrected rows (β1 = β1(K) ∈ [0, 1), β2 = β2(K) ∈ [β_min, 1), β_min > 0), "
               "iid N(0, 1) innovations, e > 0 and every window of K steps at r = 0: S_K ∈ L² and "
               "√Var S_K ≤ (3K₂)^{1/4} √(6K) + 8/β_min^{3/2}, K₂ = (5 exp(1/β_min)/β_min⁴)²/3 "
               "(adam_sde_integrated_covariance_efree with t₀ = 4, adam_sde_ema_neg_moment at p = 2, "
               "Σ_k W_k² ≤ 6K from adam_sde_limit_column_sums; steps 1–4 have weights ≥ β2³/4, so their "
               "term is ≤ 4 · 2/β_min^{3/2}). Uniform in K, the betas and e: Var S_K = O(K) at the shipped e."),
    terms=(),
    lean_identity=PROBABILITY + """
  (ξ : ℕ → Ω → ℝ) (b1 b2 : ℕ → ℝ) (bmin e : ℝ),
  iIndepFun ξ → (∀ j, HasLaw (ξ j) (gaussianReal 0 1)) → 0 < e → 0 < bmin →
  (∀ K, 0 ≤ b1 K ∧ b1 K < 1 ∧ bmin ≤ b2 K ∧ b2 K < 1) →
  let a : (K : ℕ) → Fin K → Fin K → ℝ := fun K t k =>
    if k ≤ t then Ops.emaWeight (b1 K) ((t : ℕ) + 1) ((k : ℕ) + 1) else 0
  let c : (K : ℕ) → Fin K → Fin K → ℝ := fun K t k =>
    if k ≤ t then Ops.emaWeight (b2 K) ((t : ℕ) + 1) ((k : ℕ) + 1) else 0
  let K₂ := (5 * Real.exp (1 / bmin) / bmin ^ 4) ^ 2 / 3
  let S : ℕ → Ω → ℝ := fun K ω => ∑ t : Fin K,
    (∑ k, a K t k * ξ ((k : ℕ) + 1) ω) / (Real.sqrt (∑ k, c K t k * ξ ((k : ℕ) + 1) ω ^ 2) + e)
  ∀ K : ℕ, MemLp (S K) 2 ∧ Real.sqrt (variance (S K) volume) ≤
    Real.sqrt (Real.sqrt (3 * K₂)) * Real.sqrt (6 * K) + 8 / (bmin * Real.sqrt bmin)
""",
)

CLAIMS = (ADAM_SDE_SCALE_INVARIANCE, ADAM_SDE_CENTRING, ADAM_SDE_CROSS_COVARIANCE, ADAM_SDE_SUSCEPTIBILITY,
          ADAM_SDE_LINEAR_RESPONSE, ADAM_SDE_SUSCEPTIBILITY_BOUNDS, ADAM_SDE_DENOMINATOR_SECOND_MOMENT,
          ADAM_SDE_DENOMINATOR_FOURTH_MOMENT, ADAM_SDE_DENOMINATOR_WINDOW, ADAM_SDE_INTEGRATED_COVARIANCE,
          ADAM_SDE_EXECUTED_TIE, ADAM_SDE_EMA_RHO, ADAM_SDE_EMA_LAMBDA, ADAM_SDE_VAR_M_LOWER, ADAM_SDE_NEG_MOMENT,
          ADAM_SDE_LINEAR_RESPONSE_UNIFORM, ADAM_SDE_EMA_LINEAR_RESPONSE, ADAM_SDE_EMA_NEG_MOMENT,
          ADAM_SDE_LINEAR_RESPONSE_EFREE, ADAM_SDE_EMA_LINEAR_RESPONSE_EFREE, ADAM_SDE_INTEGRATED_COVARIANCE_EFREE,
          ADAM_SDE_EMA_INTEGRATED_COVARIANCE_EFREE)
EXTRA_THEOREMS: tuple[str, ...] = ()
__all__ = claim_exports(globals())

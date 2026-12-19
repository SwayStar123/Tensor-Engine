"""The AdamSde claims for Adam-family steps whose numerator rows do not sum to 1 (task 47): AdEMAMix's step is Adam's at
the same second moment with the slow EMA added to the numerator, rows a = a_fast + α a_slow with Σ a = 1 + α (1 − β3^t);
AdamW's decay would weight the steps of a window by (1 − η λ)^(K − t) (no transform reads that case). The unit-sum
claims of `adam_sde` rescale (J, the remainder and Var M scale with Σ a); `AdEMAMix.response_claims` reads them,
`sde.schedule` through it. Lean:
statements in `Generated/AdamSdeVariants.lean`, proofs in `Proofs/AdamSdeVariants.lean`."""
from __future__ import annotations

from .adam_sde import IID_GAUSSIAN
from .core import Claim, PROBABILITY, claim_exports

AREA = "AdamSdeVariants"
LEAN_IMPORTS: tuple[str, ...] = ("Mathlib.Probability.Distributions.Gaussian.Real", "TensorEngine.OpsReal.Updates")
LEAN_OPENS = ("MeasureTheory", "ProbabilityTheory")

# AdEMAMix's numerator rows on the window Fin K: the bias-corrected fast EMA plus α times the uncorrected slow EMA
MIXTURE_ROW = """if k ≤ t then
      Ops.emaWeight b1 ((t : ℕ) + 1) ((k : ℕ) + 1) + α * ((1 - b3) * b3 ^ ((t : ℕ) - (k : ℕ))) else 0"""

ADAM_SDE_MIXTURE_TIE = Claim(
    name="adam_sde_mixture_tie",
    used_by=("AdEMAMix.centring_claims and response_claims, read by sde.schedule; ties the AdamSde claims to "
             "AdEMAMix's executed step (no warmup), whose Python execution tests/test_adam_sde_variants.py checks "
             "against Ops.adamUpdate's (Elementwise) at betas (β1, β2) and (β3, β2)"),
    statement=("At gradients g_j = f + s ξ_j and eps = e s (s > 0, constant β1, β2, β3 ∈ [0, 1), α ≥ 0), the "
               "executed AdEMAMix step at t + 1 ≤ K, Adam(β1, β2) + α (1 − β3^(t+1)) Adam(β3, β2) (the uncorrected "
               "slow EMA over the shared v̂), equals Σ_k a_tk (f/s + ξ_{k+1}) / (√(Σ_k c_tk (f/s + ξ_{k+1})²) + e) "
               "with a = the bias-corrected β1 row plus α (1 − β3) β3^(t−k), c the β2 row: a, c ≥ 0, "
               "Σ_k a_tk = 1 + α (1 − β3^(t+1)), Σ_k c_tk = 1, and for β2 > 0 c_tk = 0 ⇒ a_tk = 0."),
    terms=(),
    lean_identity="""
∀ (K : ℕ) (b1 b2 b3 α f s e : ℝ) (ξ : ℕ → ℝ) (hf_optimizer_betas : 0 ≤ b1) (hf_optimizer_betas : b1 < 1)
  (hf_optimizer_betas : 0 ≤ b2) (hf_optimizer_betas : b2 < 1) (hf_slow_beta_floor : 0 ≤ b3), b3 < 1 →
  ∀ (hf_mix_weight : 0 ≤ α), 0 < s →
  let a : Fin K → Fin K → ℝ := fun t k => """ + MIXTURE_ROW + """
  let c : Fin K → Fin K → ℝ := fun t k => if k ≤ t then Ops.emaWeight b2 ((t : ℕ) + 1) ((k : ℕ) + 1) else 0
  (∀ t k, 0 ≤ a t k) ∧ (∀ t, ∑ k, a t k = 1 + α * (1 - b3 ^ ((t : ℕ) + 1))) ∧ (∀ t k, 0 ≤ c t k) ∧
  (∀ t, ∑ k, c t k = 1) ∧ (0 < b2 → ∀ t k, c t k = 0 → a t k = 0) ∧
  ∀ t : Fin K, Ops.adamUpdate b1 b2 (e * s) (fun j => f + s * ξ j) ((t : ℕ) + 1) +
      α * (1 - b3 ^ ((t : ℕ) + 1)) * Ops.adamUpdate b3 b2 (e * s) (fun j => f + s * ξ j) ((t : ℕ) + 1) =
    (∑ k, a t k * (f / s + ξ ((k : ℕ) + 1))) /
      (Real.sqrt (∑ k, c t k * (f / s + ξ ((k : ℕ) + 1)) ^ 2) + e)
""",
)

ADAM_SDE_SCALED_SUSCEPTIBILITY_BOUNDS = Claim(
    name="adam_sde_scaled_susceptibility_bounds",
    used_by=("AdEMAMix.response_claims, read by sde.schedule; adam_sde_susceptibility_bounds for numerator rows "
             "of any sum A = Σ a (AdEMAMix: 1 + α (1 − β3^t))"),
    statement=("For iid N(0, 1) innovations, a ≥ 0, c ≥ 0 with Σ c = 1 and e > 0, J = Σ_k a_k E[ξ_k² / (√(Σ c ξ²) + "
               "e)] satisfies Σ_k a_k / (√(1 + 2 c_k) + e) ≤ J ≤ A / e, |J − A/(1 + e)| ≤ A √6 ρ / (e (1 + e)) "
               "(A = Σ a, ρ = √(Σ c²)), and J ≤ √(2/π) Σ_k a_k / √c_k when c_k = 0 ⇒ a_k = 0."),
    terms=(),
    lean_identity=PROBABILITY + """
  (n : ℕ) (ξ : Fin n → Ω → ℝ) (a c : Fin n → ℝ) (e : ℝ),""" + IID_GAUSSIAN + """ 0 < e →
  (∀ k, 0 ≤ a k) → (∀ k, 0 ≤ c k) → ∑ k, c k = 1 →
  let J := ∑ k, a k * ∫ ω, ξ k ω ^ 2 / (Real.sqrt (∑ l, c l * ξ l ω ^ 2) + e)
  ∑ k, a k / (Real.sqrt (1 + 2 * c k) + e) ≤ J ∧ J ≤ (∑ k, a k) / e ∧
    |J - (∑ k, a k) / (1 + e)| ≤ (∑ k, a k) * (Real.sqrt 6 * Real.sqrt (∑ k, c k ^ 2) / (e * (1 + e))) ∧
    ((∀ k, c k = 0 → a k = 0) → J ≤ Real.sqrt (2 / Real.pi) * ∑ k, a k / Real.sqrt (c k))
""",
)

ADAM_SDE_SCALED_LINEAR_RESPONSE = Claim(
    name="adam_sde_scaled_linear_response",
    used_by=("AdEMAMix.response_claims, read by sde.schedule; adam_sde_linear_response for numerator rows of any "
             "positive sum A (steps 1, 2 of adam_sde_mixture_linear_response)"),
    statement=("For iid N(0, 1) innovations, c ≥ 0 with Σ c = 1, c_k = 0 ⇒ a_k = 0, A = Σ a > 0 and e > 0: "
               "|E u(r) − J r| ≤ (A + 2Λ) r² / e² for every r, Λ = √(Σ a²/c) (u is A times the unit-sum step of a/A, "
               "whose Λ is Λ/A)."),
    terms=(),
    lean_identity=PROBABILITY + """
  (n : ℕ) (ξ : Fin n → Ω → ℝ) (a c : Fin n → ℝ) (e : ℝ),""" + IID_GAUSSIAN + """ 0 < e →
  (∀ k, 0 ≤ c k) → (∀ k, c k = 0 → a k = 0) → 0 < ∑ k, a k → ∑ k, c k = 1 →
  let u : ℝ → Ω → ℝ := fun r ω =>
    (∑ k, a k * (r + ξ k ω)) / (Real.sqrt (∑ k, c k * (r + ξ k ω) ^ 2) + e)
  let J := ∑ k, a k * ∫ ω, ξ k ω ^ 2 / (Real.sqrt (∑ l, c l * ξ l ω ^ 2) + e)
  ∀ r, |(∫ ω, u r ω) - J * r| ≤ (∑ k, a k + 2 * Real.sqrt (∑ k, a k ^ 2 / c k)) / e ^ 2 * r ^ 2
""",
)

ADAM_SDE_SCALED_VAR_M_LOWER = Claim(
    name="adam_sde_scaled_var_m_lower",
    used_by=("AdEMAMix.response_claims, read by sde.schedule; Var M_K ≥ K for rows summing to at least 1 "
             "(AdEMAMix), and (Σ_t A_t)² / n for any row sums A_t (the general form: AdamW's decay weights would be "
             "a case, read by no transform)"),
    statement=("For K rows over n innovations with sums A_t = Σ_k a_tk: Σ_k W_k = Σ_t A_t (W_k = Σ_t a_tk), so "
               "(Σ_t A_t)² ≤ n Σ_k W_k² by Cauchy–Schwarz, and K² ≤ n Σ_k W_k² when every A_t ≥ 1."),
    terms=(),
    lean_identity="""
∀ (n K : ℕ) (a : Fin K → Fin n → ℝ),
  ∑ k, ∑ t, a t k = ∑ t, ∑ k, a t k ∧ (∑ t, ∑ k, a t k) ^ 2 ≤ n * ∑ k, (∑ t, a t k) ^ 2 ∧
    ((∀ t, 1 ≤ ∑ k, a t k) → (K : ℝ) ^ 2 ≤ n * ∑ k, (∑ t, a t k) ^ 2)
""",
)

ADAM_SDE_MIXTURE_LINEAR_RESPONSE = Claim(
    name="adam_sde_mixture_linear_response",
    used_by=("AdEMAMix.response_claims, read by sde.schedule; the e-dependent remainder of AdEMAMix's response, "
             "uniform in t, K, β1 and β3 and linear in 1 + α (β2 ≥ β_min > 0): the β2 row alone sets the denominator; "
             "adam_sde_mixture_efree is the e-free form"),
    statement=("For AdEMAMix's rows at any step t + 1 (0 ≤ β1, β3 < 1, β2 ∈ [β_min, 1), β_min > 0, α ≥ 0, e > 0, "
               "iid N(0, 1) innovations): |E u(r) − J r| ≤ (1 + α) L r² for every r, with "
               "L = max((1 + 2√(2 K_V))/e², 3/e, (1 + 2√(2/β_min))/e²), K_V = 3 exp(1/β_min)/β_min². For t + 1 ≥ 3 "
               "this is adam_sde_ema_linear_response's E[1/V] ≤ K_V (the β2 row only) in "
               "adam_sde_linear_response_uniform for the unit-sum row a/A, times A = 1 + α (1 − β3^(t+1)) ≤ 1 + α; "
               "at steps 1, 2 adam_sde_scaled_linear_response with Λ ≤ (1 + α) √(2/β2) (Minkowski over the fast and "
               "slow rows; their β2 weights are ≥ β2/2). No window: the β1² < β2 and β3² < β2 of Λ_t "
               "(adam_sde_ema_lambda) are not needed."),
    terms=(),
    lean_identity=PROBABILITY + """
  (ξ : ℕ → Ω → ℝ) (K : ℕ) (b1 b2 b3 α bmin e : ℝ) (t : Fin K),
  iIndepFun ξ → (∀ j, HasLaw (ξ j) (gaussianReal 0 1)) →
  ∀ (hf_optimizer_betas : 0 ≤ b1) (hf_optimizer_betas : b1 < 1) (hf_slow_beta_floor : 0 ≤ b3), b3 < 1 →
    ∀ (hf_mix_weight : 0 ≤ α), 0 < bmin → bmin ≤ b2 → ∀ (hf_optimizer_betas : b2 < 1), 0 < e →
  let a : Fin K → ℝ := fun k => """ + MIXTURE_ROW + """
  let c : Fin K → ℝ := fun k => if k ≤ t then Ops.emaWeight b2 ((t : ℕ) + 1) ((k : ℕ) + 1) else 0
  let KV := 3 * Real.exp (1 / bmin) / bmin ^ 2
  let L := max (max ((1 + 2 * Real.sqrt (2 * KV)) / e ^ 2) (3 / e)) ((1 + 2 * Real.sqrt (2 / bmin)) / e ^ 2)
  ∀ r, |(∫ ω, (∑ k, a k * (r + ξ ((k : ℕ) + 1) ω)) /
        (Real.sqrt (∑ k, c k * (r + ξ ((k : ℕ) + 1) ω) ^ 2) + e)) -
      (∑ k, a k * ∫ ω, ξ ((k : ℕ) + 1) ω ^ 2 / (Real.sqrt (∑ l, c l * ξ ((l : ℕ) + 1) ω ^ 2) + e)) * r|
    ≤ (1 + α) * L * r ^ 2
""",
)

MIXTURE_COMMON = """
  (ξ : ℕ → Ω → ℝ) (b1 b2 b3 α bmin e : ℝ),
  iIndepFun ξ → (∀ j, HasLaw (ξ j) (gaussianReal 0 1)) →
  ∀ (hf_optimizer_betas : 0 ≤ b1) (hf_optimizer_betas : b1 < 1) (hf_slow_beta_floor : 0 ≤ b3), b3 < 1 →
    ∀ (hf_mix_weight : 0 ≤ α), 0 < bmin → bmin ≤ b2 → ∀ (hf_optimizer_betas : b2 < 1), 0 < e →"""

ADAM_SDE_MIXTURE_EFREE = Claim(
    name="adam_sde_mixture_efree",
    used_by=("AdEMAMix.response_claims, read by sde.schedule; the e-free J and r² remainder of AdEMAMix's response "
             "(adam_sde_mixture_linear_response keeps the 1/e² factor), linear in 1 + α"),
    statement=("For AdEMAMix's rows (0 ≤ β1, β3 < 1, β2 ∈ [β_min, 1), β_min > 0, α ≥ 0, e > 0, iid N(0, 1) "
               "innovations) and K₁ = 3 exp(1/β_min)/β_min², K₃ = (7 exp(1/β_min)/β_min⁶)³/15 as in "
               "adam_sde_ema_linear_response_efree: J ≤ (1 + α) √(3K₁) at every step t + 1 ≥ 3 and "
               "|E u(r) − J r| ≤ (1 + α) (K₁ + 2√(2K₃)) r² for |r| ≤ 1 at every step t + 1 ≥ 7, with no power of e. "
               "The row a/A, A = 1 + α (1 − β3^(t+1)) ≤ 1 + α, has unit sum and the denominator is Adam's own β2 row, "
               "so adam_sde_linear_response_efree applies with adam_sde_ema_neg_moment at p = 1, 3; J and the "
               "remainder scale with A. Steps 1–6 and |r| > 1 keep the 1/e² remainder of "
               "adam_sde_mixture_linear_response."),
    terms=(),
    lean_identity=PROBABILITY + MIXTURE_COMMON + """
  ∀ (K : ℕ) (t : Fin K),
  let a : Fin K → ℝ := fun k => """ + MIXTURE_ROW + """
  let c : Fin K → ℝ := fun k => if k ≤ t then Ops.emaWeight b2 ((t : ℕ) + 1) ((k : ℕ) + 1) else 0
  let K₁ := 3 * Real.exp (1 / bmin) / bmin ^ 2
  let K₃ := (7 * Real.exp (1 / bmin) / bmin ^ 6) ^ 3 / 15
  let J := ∑ k, a k * ∫ ω, ξ ((k : ℕ) + 1) ω ^ 2 / (Real.sqrt (∑ l, c l * ξ ((l : ℕ) + 1) ω ^ 2) + e)
  (2 ≤ (t : ℕ) → J ≤ (1 + α) * Real.sqrt (3 * K₁)) ∧
  (6 ≤ (t : ℕ) → ∀ r, |r| ≤ 1 →
    |(∫ ω, (∑ k, a k * (r + ξ ((k : ℕ) + 1) ω)) /
        (Real.sqrt (∑ k, c k * (r + ξ ((k : ℕ) + 1) ω) ^ 2) + e)) - J * r|
      ≤ (1 + α) * (K₁ + 2 * Real.sqrt (2 * K₃)) * r ^ 2)
""",
)

ADAM_SDE_MIXTURE_COVARIANCE_EFREE = Claim(
    name="adam_sde_mixture_covariance_efree",
    used_by=("AdEMAMix.response_claims, read by sde.schedule; the e-free diffusion upper bound of AdEMAMix's "
             "integrated covariance at r = 0 (adam_sde_integrated_covariance keeps the 1/e² factor), linear in 1 + α"),
    statement=("For AdEMAMix's rows (constants as in adam_sde_mixture_efree) and every window of K steps at r = 0: "
               "S_K ∈ L² and √Var S_K ≤ (1 + α) ((3K₂)^{1/4} √(6K) + 8/β_min^{3/2}), K₂ = (5 exp(1/β_min)/β_min⁴)²/3, "
               "(1 + α) times adam_sde_ema_integrated_covariance_efree's bound, so Var S_K = O(K) at every e. "
               "adam_sde_integrated_covariance_efree (no unit-sum hypothesis on a) with t₀ = 4 and "
               "adam_sde_ema_neg_moment at p = 2 for the β2 rows; its Σ_k W_k² term is ≤ (1 + α)² 6K and its "
               "early-step term ≤ (1 + α) 8/β_min^{3/2}, both by Minkowski over the fast and slow rows (the row "
               "weight β_t = α (1 − β3^(t+1)) ≤ α) from the fast rows' column sums and early sums."),
    terms=(),
    lean_identity=PROBABILITY + MIXTURE_COMMON + """
  let a : (K : ℕ) → Fin K → Fin K → ℝ := fun K t k => """ + MIXTURE_ROW + """
  let c : (K : ℕ) → Fin K → Fin K → ℝ := fun K t k =>
    if k ≤ t then Ops.emaWeight b2 ((t : ℕ) + 1) ((k : ℕ) + 1) else 0
  let K₂ := (5 * Real.exp (1 / bmin) / bmin ^ 4) ^ 2 / 3
  let S : ℕ → Ω → ℝ := fun K ω => ∑ t : Fin K,
    (∑ k, a K t k * ξ ((k : ℕ) + 1) ω) / (Real.sqrt (∑ k, c K t k * ξ ((k : ℕ) + 1) ω ^ 2) + e)
  ∀ K : ℕ, MemLp (S K) 2 ∧ Real.sqrt (variance (S K) volume) ≤
    (1 + α) * (Real.sqrt (Real.sqrt (3 * K₂)) * Real.sqrt (6 * K) + 8 / (bmin * Real.sqrt bmin))
""",
)

CLAIMS = (ADAM_SDE_MIXTURE_TIE, ADAM_SDE_SCALED_SUSCEPTIBILITY_BOUNDS, ADAM_SDE_SCALED_LINEAR_RESPONSE,
          ADAM_SDE_SCALED_VAR_M_LOWER, ADAM_SDE_MIXTURE_LINEAR_RESPONSE, ADAM_SDE_MIXTURE_EFREE,
          ADAM_SDE_MIXTURE_COVARIANCE_EFREE)
EXTRA_THEOREMS: tuple[str, ...] = ()
__all__ = claim_exports(globals())

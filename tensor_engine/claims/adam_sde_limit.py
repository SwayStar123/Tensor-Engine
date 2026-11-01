"""The step from the AdamSde claims to the batch / duration exponents (task 47, `docs/research/adam_sde_theorem.md`
part E): K = D/B executed Adam steps (the shipped bias-corrected rows) at a frozen parameter under iid N(0, 1)
innovations, weak force r = φ/√K, co-scaled eps = e s. The horizon increment S_K = Σ_t u_t has mean Θ(φ √K) and
standard deviation Θ(√K) with explicit constants, so η S_K has drift and diffusion both Θ(1) iff η ∝ K^(-1/2) = (B/D)^½;
a decoupled per-step decay keeps the retention (1 − λ)^K in (0, 1) iff λ ∝ B/D. Fixed memory unconditionally; hybrid
and slow memory given a remainder bound uniform in K for steps t ≥ 3 (the only non-uniform input: Λ_t grows with K).
Not read by the engine: tests/test_adam_sde_limit.py checks the exponents against `sde.schedule`. Lean: statements in
`Generated/AdamSdeLimit.lean`, proofs in `Proofs/AdamSdeLimit.lean` (helpers in `Proofs/AdamSdeLimit/`)."""
from __future__ import annotations

from fractions import Fraction as F

from .adam_sde import IID_GAUSSIAN
from .core import Claim, PROBABILITY, claim_exports

AREA = "AdamSdeLimit"
LEAN_IMPORTS: tuple[str, ...] = ("Mathlib.Probability.Distributions.Gaussian.Real",
                                 "Mathlib.Analysis.SpecialFunctions.Pow.Real", "TensorEngine.OpsReal.Updates")
LEAN_OPENS = ("MeasureTheory", "ProbabilityTheory")


def _rows(b1: str, b2: str) -> str:
    """The shipped rows on the window Fin K, for each K."""
    return f"""
  let a : (K : ℕ) → Fin K → Fin K → ℝ := fun K t k =>
    if k ≤ t then Ops.emaWeight {b1} ((t : ℕ) + 1) ((k : ℕ) + 1) else 0
  let c : (K : ℕ) → Fin K → Fin K → ℝ := fun K t k =>
    if k ≤ t then Ops.emaWeight {b2} ((t : ℕ) + 1) ((k : ℕ) + 1) else 0"""


def _increment(b1: str, b2: str) -> str:
    """S_K: the sum of the K executed updates at gradients f + s ξ_j with f/s = φ/√K and eps = e s."""
    return f"""
  let S : ℕ → Ω → ℝ := fun K ω => ∑ t : Fin K,
    Ops.adamUpdate {b1} {b2} (e * s K) (fun j => φ * s K / Real.sqrt K + s K * ξ j ω) ((t : ℕ) + 1)"""


# |E u_t(r) − J_t r| ≤ L r² for row t of window K (the form of `adam_sde_linear_response`)
REMAINDER = """|(∫ ω, (∑ k, a K t k * (r + ξ ((k : ℕ) + 1) ω)) /
        (Real.sqrt (∑ k, c K t k * (r + ξ ((k : ℕ) + 1) ω) ^ 2) + e)) -
      (∑ k, a K t k * ∫ ω, ξ ((k : ℕ) + 1) ω ^ 2 / (Real.sqrt (∑ l, c K t l * ξ ((l : ℕ) + 1) ω ^ 2) + e)) * r|
      ≤ L * r ^ 2"""


def _bounds(rem: str) -> str:
    return f"""
    φ * Real.sqrt K / (Real.sqrt 3 + e) - {rem} * φ ^ 2 ≤ ∫ ω, S K ω ∧
      ∫ ω, S K ω ≤ φ * Real.sqrt K / e + {rem} * φ ^ 2 ∧
      Real.sqrt K * (1 / (Real.sqrt 3 + e) - (1 + e) / e ^ 2 * φ) ≤ Real.sqrt (variance (S K) volume) ∧
      Real.sqrt (variance (S K) volume) ≤ Real.sqrt K * (Real.sqrt 6 / e + (1 + e) / e ^ 2 * φ)"""


_GENERAL = PROBABILITY + """
  (ξ : ℕ → Ω → ℝ) (b1 b2 s : ℕ → ℝ) (e φ bmin L : ℝ),""" + IID_GAUSSIAN.replace("∀ k", "∀ j").replace("ξ k", "ξ j") + """
  0 < e → 0 ≤ φ → 0 < bmin → (∀ K, 0 ≤ b1 K ∧ b1 K < 1 ∧ bmin ≤ b2 K ∧ b2 K < 1 ∧ 0 < s K) →""" + _rows("(b1 K)", "(b2 K)") + """
  (∀ (K : ℕ) (t : Fin K), 2 ≤ (t : ℕ) → ∀ r : ℝ,
    """ + REMAINDER.replace("\n", "\n  ") + """) →""" + _increment("(b1 K)", "(b2 K)")

ADAM_SDE_LIMIT_COLUMN_SUMS = Claim(
    name="adam_sde_limit_column_sums",
    used_by=("not read by the engine; with adam_sde_var_m_lower, Var M_K = Σ W² = Θ(K) for every β1 (so in every "
             "memory class, β1 may depend on K): the diffusion scale behind adam_sde_limit_lr"),
    statement=("For the shipped bias-corrected rows a_tk = emaWeight β (t+1) (k+1) (k ≤ t) on a window of K steps, "
               "0 ≤ β < 1: a_tk ≤ 1/(t+1) + (1 − β) β^(t−k) (β^t (1 + t(1 − β)) ≤ 1, Bernoulli), so the column sum "
               "W_k = Σ_t a_tk ≤ 1 + H_k with H_k = Σ_{t ≥ k} 1/(t+1); Σ_k H_k² ≤ 2K (exactly 2K − H_0, by "
               "induction on K) gives K ≤ Σ_k W_k² ≤ 6K, uniformly in β."),
    terms=(),
    lean_identity="""
∀ (K : ℕ) (b : ℝ), 0 ≤ b → b < 1 →
  let a : Fin K → Fin K → ℝ := fun t k => if k ≤ t then Ops.emaWeight b ((t : ℕ) + 1) ((k : ℕ) + 1) else 0
  (∀ k, ∑ t, a t k ≤ 1 + ∑ t : Fin K, if k ≤ t then 1 / ((t : ℝ) + 1) else 0) ∧
    (K : ℝ) ≤ ∑ k, (∑ t, a t k) ^ 2 ∧ ∑ k, (∑ t, a t k) ^ 2 ≤ 6 * K
""",
)

ADAM_SDE_LIMIT_FIXED = Claim(
    name="adam_sde_limit_fixed",
    used_by=("not read by the engine; the fixed memory class (constant β1² < β2): discharges the remainder "
             "hypothesis of adam_sde_limit_lr at every step, so its bounds and exponent hold unconditionally"),
    statement=("For K executed Adam steps (constant 0 ≤ β1, β1² < β2 < 1) at gradients f + s ξ_j, iid N(0, 1) ξ, "
               "f/s = φ/√K, φ ≥ 0, eps = e s (e > 0): every step has |E u_t(r) − J_t r| ≤ L r² with "
               "L = (1 + 2Λ)/e², Λ² = β2/((1 − β2)(β2 − β1²)) (adam_sde_linear_response, adam_sde_ema_lambda), and "
               "S_K = Σ_t u_t satisfies φ√K/(√3 + e) − Lφ² ≤ E S_K ≤ φ√K/e + Lφ² and "
               "√K (1/(√3 + e) − (1 + e)φ/e²) ≤ √Var S_K ≤ √K (√6/e + (1 + e)φ/e²), for every K. The constants are "
               "e-dependent (vacuous as e → 0, like the 1/e bounds of adam_sde) and the variance lower bound is "
               "positive only for φ < e²/((√3 + e)(1 + e))."),
    terms=(),
    lean_identity=PROBABILITY + """
  (ξ : ℕ → Ω → ℝ) (s : ℕ → ℝ) (b1 b2 e φ : ℝ),""" + IID_GAUSSIAN.replace("∀ k", "∀ j").replace("ξ k", "ξ j") + """
  0 < e → 0 ≤ φ → 0 ≤ b1 → b1 ^ 2 < b2 → b2 < 1 → (∀ K, 0 < s K) →""" + _rows("b1", "b2") + """
  let L := (1 + 2 * Real.sqrt (b2 / ((1 - b2) * (b2 - b1 ^ 2)))) / e ^ 2""" + _increment("b1", "b2") + """
  (∀ (K : ℕ) (t : Fin K) (r : ℝ), """ + REMAINDER.replace("\n", "\n  ") + """) ∧
  ∀ K : ℕ,""" + _bounds("L") + "\n",
)

ADAM_SDE_LIMIT_LR = Claim(
    name="adam_sde_limit_lr",
    used_by=("not read by the engine (sde.schedule's lr = horizon − response comes from sde_horizon_response for "
             "every transform); tests/test_adam_sde_limit.py checks that its exponent is sde.schedule's Adam lr for "
             "fixed, hybrid and slow memory under TrainingScale.weak_force()"),
    statement=("For K executed Adam steps with betas β1(K) ∈ [0, 1), β2(K) ∈ [bmin, 1) (any memory class; bmin > 0), "
               "gradients f + s ξ_j with iid N(0, 1) ξ, f/s = φ/√K and eps = e s: if every step t ≥ 3 has "
               "|E u_t(r) − J_t r| ≤ L r² (L uniform in K; steps 1, 2 are discharged with Λ² ≤ 2/β2), then "
               "S_K = Σ_t u_t has the two-sided bounds of adam_sde_limit_fixed with L' = max(L, (1 + 2√(2/bmin))/e²) "
               "(the Var bounds need no remainder: Σ W² ∈ [K, 6K] and the pathwise |u(r) − u(0)| ≤ |r|(1/e + |m|/e²)). "
               "Exponent reading: for 0 < φ < e²/((√3 + e)(1 + e)) and η_K = η0 K^(−γ), η0 > 0, the drift η_K E S_K "
               "is eventually in some [m, M] ⊂ (0, ∞) iff γ = 1/2, and so is the diffusion η_K² Var S_K: "
               "lr ∝ h^½, h = B/D = 1/K."),
    terms=((("horizon", F(1, 2)),),),
    lean_identity=_GENERAL + """
  let L' := max L ((1 + 2 * Real.sqrt (2 / bmin)) / e ^ 2)
  ∀ K : ℕ,""" + _bounds("L'") + "\n",
    lean_scaling=_GENERAL + """
  ∀ η0 γ : ℝ, 0 < η0 → 0 < φ → φ < e ^ 2 / ((Real.sqrt 3 + e) * (1 + e)) →
  let η : ℕ → ℝ := fun K => η0 * (K : ℝ) ^ (-γ)
  ((∃ m M : ℝ, 0 < m ∧ ∀ᶠ K : ℕ in Filter.atTop, m ≤ η K * ∫ ω, S K ω ∧ η K * ∫ ω, S K ω ≤ M) ↔
      γ = {c0_horizon}) ∧
    ((∃ m M : ℝ, 0 < m ∧ ∀ᶠ K : ℕ in Filter.atTop,
        m ≤ η K ^ 2 * variance (S K) volume ∧ η K ^ 2 * variance (S K) volume ≤ M) ↔ γ = {c0_horizon})
""",
)

ADAM_SDE_LIMIT_DECAY = Claim(
    name="adam_sde_limit_decay",
    used_by=("not read by the engine; tests/test_adam_sde_limit.py checks that its exponent is sde.schedule's "
             "decoupled weight decay for fixed, hybrid and slow memory under TrainingScale.weak_force()"),
    statement=("A decoupled per-step decay ℓ/K over the horizon of K steps retains e^(−2ℓ) ≤ (1 − ℓ/K)^K ≤ e^(−ℓ) "
               "when 2ℓ ≤ K. Exponent reading: for λ_K = c K^(−γ), c > 0, the retention (1 − λ_K)^K is eventually in "
               "some [m, M] ⊂ (0, 1) iff γ = 1, i.e. per-step decay ∝ h = B/D (the lr-coupled λ ∝ h/η = (B/D)^½ "
               "follows with adam_sde_limit_lr)."),
    terms=((("horizon", F(1)),),),
    lean_identity="""
∀ (l : ℝ) (K : ℕ), 0 ≤ l → 2 * l ≤ K →
  Real.exp (-(2 * l)) ≤ (1 - l / K) ^ K ∧ (1 - l / K) ^ K ≤ Real.exp (-l)
""",
    lean_scaling="""
∀ c γ : ℝ, 0 < c →
  ((∃ m M : ℝ, 0 < m ∧ M < 1 ∧ ∀ᶠ K : ℕ in Filter.atTop,
      m ≤ (1 - c * (K : ℝ) ^ (-γ)) ^ K ∧ (1 - c * (K : ℝ) ^ (-γ)) ^ K ≤ M) ↔ γ = {c0_horizon})
""",
)

CLAIMS = (ADAM_SDE_LIMIT_COLUMN_SUMS, ADAM_SDE_LIMIT_FIXED, ADAM_SDE_LIMIT_LR, ADAM_SDE_LIMIT_DECAY)
EXTRA_THEOREMS: tuple[str, ...] = ()
__all__ = claim_exports(globals())

"""The step from the AdamSde claims to the batch / duration exponents (task 47, `docs/research/adam_sde_theorem.md`
part E). Hypotheses: K = D/B executed Adam steps (the shipped bias-corrected rows) at a frozen parameter, iid N(0, 1)
innovations, the weak force f/s = φ/√K, eps = e s co-scaled with the noise s, any β1(K) ∈ [0, 1) and β2(K) ∈ [bmin, 1)
with bmin > 0 (so the fixed, hybrid and slow clocks are instances). Then for every fixed φ ≥ 0 and e > 0 the horizon
increment S_K = Σ_t u_t has, eventually in K, mean Θ(φ √K) (φ > 0) and standard deviation Θ(√K), the constants
depending on e only through the lower bounds' 1/(√3 + e), so η S_K has drift and diffusion both Θ(1) iff
η ∝ K^(-1/2) = (B/D)^½; a decoupled per-step decay keeps the retention (1 − λ)^K in (0, 1) iff λ ∝ B/D. Θ only (no
limit constants), and the constants are large (K₃ ≈ 9.3·10⁴ even as bmin → 1). Not proved: the moving-parameter SDE
limit, the β-clock exponents (the frozen model is indifferent to the clocks), the sharp regimes C5 / C6, Var M
asymptotics beyond Θ(K), non-Gaussian innovations (`calculus.ADAM_RESPONSE_SCOPE`). Listed by
`Elementwise.response_claims`; tests/test_adam_sde_limit.py checks the exponents against `sde.schedule`. Lean:
statements in `Generated/AdamSdeLimit.lean`, proofs in `Proofs/AdamSdeLimit.lean` (helpers in
`Proofs/AdamSdeLimit/`)."""
from __future__ import annotations

from fractions import Fraction as F

from .core import Claim, PROBABILITY, claim_exports

AREA = "AdamSdeLimit"
LEAN_IMPORTS: tuple[str, ...] = ("Mathlib.Probability.Distributions.Gaussian.Real", "TensorEngine.OpsReal.Updates")
LEAN_OPENS = ("MeasureTheory", "ProbabilityTheory")

# one iid N(0, 1) stream; window K reads ξ_1..ξ_K, as Ops.adamUpdate does
IID_GAUSSIAN_STREAM = """
  iIndepFun ξ → (∀ j, HasLaw (ξ j) (gaussianReal 0 1)) →"""


def _increment(b1: str, b2: str) -> str:
    """S_K: the sum of the K executed updates at gradients f + s ξ_j with f/s = φ/√K and eps = e s."""
    return f"""
  let S : ℕ → Ω → ℝ := fun K ω => ∑ t : Fin K,
    Ops.adamUpdate {b1} {b2} (e * s K) (fun j => φ * s K / Real.sqrt K + s K * ξ j ω) ((t : ℕ) + 1)"""


_CLASSES = PROBABILITY + """
  (ξ : ℕ → Ω → ℝ) (b1 b2 s : ℕ → ℝ) (e φ bmin : ℝ),""" + IID_GAUSSIAN_STREAM + """
  0 < e → 0 ≤ φ → 0 < bmin →
  (∀ K, 0 ≤ b1 K ∧ b1 K < 1 ∧ bmin ≤ b2 K ∧ b2 K < 1 ∧ 0 < s K) →""" + _increment("(b1 K)", "(b2 K)")

# the negative moments of adam_sde_ema_neg_moment at p = 1, 2, 3
_NEG_MOMENTS = """
  let K₁ := 3 * Real.exp (1 / bmin) / bmin ^ 2
  let K₂ := (10 * Real.exp (1 / bmin) / bmin ^ 4) ^ 2
  let K₃ := (21 * Real.exp (1 / bmin) / bmin ^ 6) ^ 3 / 2"""

ADAM_SDE_LIMIT_COLUMN_SUMS = Claim(
    name="adam_sde_limit_column_sums",
    used_by=("Elementwise.response_claims, read by sde.schedule; with adam_sde_var_m_lower, Var M_K = Σ W² = Θ(K) for "
             "every β1 (so in every memory class, β1 may depend on K): the diffusion scale behind "
             "adam_sde_limit_classes"),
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

ADAM_SDE_LIMIT_CLASSES = Claim(
    name="adam_sde_limit_classes",
    used_by=("Elementwise.response_claims, read by sde.schedule: cited as proved, under the default Gaussian "
             "innovations, for fixed (the derived response) and for hybrid and slow memory (next to their stated joint "
             "limit); tests/test_adam_sde_limit.py checks that its exponent is sde.schedule's Adam lr for all three "
             "under TrainingScale.weak_force()"),
    statement=("For K executed Adam steps with betas β1(K) ∈ [0, 1), β2(K) ∈ [bmin, 1) for every K, bmin > 0, any "
               "dependence on K (so the fixed, hybrid and slow clocks are instances), gradients f + s ξ_j with iid "
               "N(0, 1) ξ, f/s = φ/√K for a fixed φ ≥ 0 of any size and eps = e s (e > 0, any size), the horizon "
               "increment S_K = Σ_t u_t satisfies, eventually in K: φ√K/(2(√3 + e)) ≤ E S_K ≤ (√(3K₁) + 1) φ√K "
               "(when φ > 0) and K/(4(√3 + e)²) ≤ Var S_K ≤ (24√(3K₂) + 4φ²(2K₁ + 10 + 4K₃/3) + 1) K, with "
               "K_p the negative moments of adam_sde_ema_neg_moment (K₁ = 3 exp(1/bmin)/bmin², "
               "K₂ = (10 exp(1/bmin)/bmin⁴)², K₃ = (21 exp(1/bmin)/bmin⁶)³/2): no constant grows as e → 0 (the shipped "
               "e = ε/s ≲ 1e-3), and none depends on φ except the variance ceiling. Θ only (no limit constants), and "
               "the constants are large (K₃ ≈ 9.3·10⁴ even as bmin → 1). Diffusion lower bound (D4): "
               "Var S ≥ Cov(S, M)²/Var M for M = Σ_k W_k ξ_k, Var M = Σ W² ∈ [K, 6K]; Cov(S(0), M) ≥ Σ W²/(√3 + e) "
               "(sign flips, Jensen); each step t + 1 ≥ 7 moves E[ξ_k u_t] by at most |r| (a_tk K₁ + c_tk (156 + 3K₃)) "
               "(one-coordinate Gaussian integration by parts on the line derivative, whose ξ_k-slope is "
               "≤ a_k/V + c_k (polynomial + 3/V³) for every e), so Cov moves by O(|r| K) = O(φ√K), and steps 1–6 "
               "(Σ a²/c ≤ 6/bmin⁵, |u_t| ≤ √Λ_t) by O(√K). Upper: Var S(0) from "
               "adam_sde_ema_integrated_covariance_efree, E(u_t(r) − u_t(0))² ≤ r² (2K₁ + 10 + 4K₃/3). Drift: "
               "adam_sde_ema_linear_response_efree for steps t + 1 ≥ 7, J_t ≥ 1/(√3 + e). Exponent reading: for "
               "η_K = η0 K^(−γ), η0 > 0, the drift η_K E S_K (φ > 0) and the diffusion η_K² Var S_K (every φ ≥ 0) "
               "are eventually in some [m, M] ⊂ (0, ∞) iff γ = 1/2: lr ∝ h^½, h = B/D = 1/K."),
    terms=((("horizon", F(1, 2)),),),
    lean_identity=_CLASSES + _NEG_MOMENTS + """
  (0 < φ → ∀ᶠ K : ℕ in Filter.atTop, φ * Real.sqrt K / (2 * (Real.sqrt 3 + e)) ≤ ∫ ω, S K ω ∧
    ∫ ω, S K ω ≤ (Real.sqrt (3 * K₁) + 1) * φ * Real.sqrt K) ∧
  ∀ᶠ K : ℕ in Filter.atTop, K / (4 * (Real.sqrt 3 + e) ^ 2) ≤ variance (S K) volume ∧
    variance (S K) volume ≤ (24 * Real.sqrt (3 * K₂) + 4 * φ ^ 2 * (2 * K₁ + 10 + 4 / 3 * K₃) + 1) * K
""",
    lean_scaling=_CLASSES + """
  ∀ η0 γ : ℝ, 0 < η0 →
  let η : ℕ → ℝ := fun K => η0 * (K : ℝ) ^ (-γ)
  (0 < φ → ((∃ m M : ℝ, 0 < m ∧ ∀ᶠ K : ℕ in Filter.atTop, m ≤ η K * ∫ ω, S K ω ∧ η K * ∫ ω, S K ω ≤ M) ↔
      γ = {c0_horizon})) ∧
    ((∃ m M : ℝ, 0 < m ∧ ∀ᶠ K : ℕ in Filter.atTop,
        m ≤ η K ^ 2 * variance (S K) volume ∧ η K ^ 2 * variance (S K) volume ≤ M) ↔ γ = {c0_horizon})
""",
)

ADAM_SDE_LIMIT_DECAY = Claim(
    name="adam_sde_limit_decay",
    used_by=("Elementwise.response_claims, read by sde.schedule (cited like adam_sde_limit_classes); "
             "tests/test_adam_sde_limit.py checks that its exponent is sde.schedule's decoupled weight decay for "
             "fixed, hybrid and slow memory under TrainingScale.weak_force()"),
    statement=("A decoupled per-step decay ℓ/K over the horizon of K steps retains e^(−2ℓ) ≤ (1 − ℓ/K)^K ≤ e^(−ℓ) "
               "when 2ℓ ≤ K. Exponent reading: for λ_K = c K^(−γ), c > 0, the retention (1 − λ_K)^K is eventually in "
               "some [m, M] ⊂ (0, 1) iff γ = 1, i.e. per-step decay ∝ h = B/D (the lr-coupled λ ∝ h/η = (B/D)^½ "
               "follows with adam_sde_limit_classes)."),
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

CLAIMS = (ADAM_SDE_LIMIT_COLUMN_SUMS, ADAM_SDE_LIMIT_CLASSES, ADAM_SDE_LIMIT_DECAY)
EXTRA_THEOREMS: tuple[str, ...] = ()
__all__ = claim_exports(globals())

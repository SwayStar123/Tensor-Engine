"""Gaussian Poincare, even-moment and restricted-event moment bounds for Lipschitz functions under `stdGaussian E`.

The statements are Mathlib-level, not about the shipped engine.
"""
from .core import Claim, claim_exports

AREA = "VardimPoincare"
LEAN_IMPORTS = ("Mathlib.Probability.Distributions.Gaussian.Multivariate",)
AXIOM_IMPORTS = ()
LEAN_OPENS = ("MeasureTheory", "ProbabilityTheory")

_USED_BY = "Research infrastructure for the pseudo-Lipschitz VarDim uniform-moment theorem; no engine rule yet"

GAUSSIAN_POINCARE_LIPSCHITZ = Claim(
    name="gaussian_poincare_lipschitz",
    used_by=_USED_BY,
    statement=(
        "For every K-Lipschitz f on any finite-dimensional real inner product space E, Var f <= K^2 under "
        "stdGaussian E, with a constant independent of dimension. Proved on the product law by the 1-D Hoeffding "
        "covariance kernel, Efron-Stein tensorisation and convolution smoothing (no Rademacher theorem), then "
        "transported along an orthonormal basis; EuclideanSpace / product-law callers reach stdGaussian via Mathlib's "
        "map_pi_eq_stdGaussian. NOT covered: non-Gaussian laws, local Lipschitz constants."
    ),
    terms=(),
    lean_identity="""
∀ {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]
  [hd_gaussian_space : FiniteDimensional ℝ E] [MeasurableSpace E] [hd_gaussian_space : BorelSpace E]
  {K : NNReal} {f : E → ℝ}, LipschitzWith K f → Var[f; stdGaussian E] ≤ K ^ 2
""",
)

GAUSSIAN_LIPSCHITZ_MOMENT = Claim(
    name="gaussian_lipschitz_moment",
    used_by=_USED_BY,
    statement=(
        "For every K-Lipschitz f on any finite-dimensional real inner product space E and every r >= 1, "
        "E (f - E f)^(2r) <= (r K)^(2r) under stdGaussian E, i.e. ||f - E f||_q <= (q/2) K for even q, with a "
        "constant independent of dimension. Via Poincare applied to (f - E f)^r on smooth approximants. NOT covered: "
        "odd q (use the even bound), tightness for r >= 2 (the linear witness attains the bound only at q = 2)."
    ),
    terms=(),
    lean_identity="""
∀ {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]
  [hd_gaussian_space : FiniteDimensional ℝ E] [MeasurableSpace E] [hd_gaussian_space : BorelSpace E]
  {K : NNReal} {f : E → ℝ}, LipschitzWith K f → ∀ (r : ℕ) (hd_moment_order : 1 ≤ r),
  ∫ x, (f x - ∫ y, f y ∂stdGaussian E) ^ (2 * r) ∂stdGaussian E ≤ (r * K) ^ (2 * r)
""",
)

RESTRICTED_EVENT_LIPSCHITZ_MOMENT = Claim(
    name="restricted_event_lipschitz_moment",
    used_by=_USED_BY,
    statement=(
        "For a measurable event S under stdGaussian E and f K-Lipschitz on S only, centred at its conditional mean "
        "m = E[f | S]: E (1_S (f - m))^(2r) <= ((r + P(S)^(-1/2)) K)^(2r) for r >= 1, with a constant independent "
        "of dimension (P(S) = 0 is trivial: the indicator vanishes a.e., and Lean's 1/sqrt 0 = 0); P(S) >= 1/2 "
        "gives q/2 + sqrt 2. Via the McShane extension F of f, Jensen on the conditional law for "
        "|E F - m| <= K / sqrt P(S), and the convexity split of (|Y| + c)^(2r). NOT covered: centring at the "
        "unconditional mean."
    ),
    terms=(),
    lean_identity="""
∀ {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]
  [hd_gaussian_space : FiniteDimensional ℝ E] [MeasurableSpace E] [hd_gaussian_space : BorelSpace E]
  {K : NNReal} {f : E → ℝ} {S : Set E} (hd_measurable_event : MeasurableSet S),
  LipschitzOnWith K f S → ∀ (r : ℕ) (hd_moment_order : 1 ≤ r),
  ∫ x, (S.indicator (fun x => f x - ∫ y, f y ∂(stdGaussian E)[|S]) x) ^ (2 * r) ∂stdGaussian E ≤
    ((r + 1 / Real.sqrt ((stdGaussian E).real S)) * K) ^ (2 * r)
""",
)

GAUSSIAN_POINCARE_WITNESS = Claim(
    name="gaussian_poincare_witness",
    used_by="Nondegenerate witness for gaussian_poincare_lipschitz; no engine rule",
    statement=(
        "For a unit vector e of any finite-dimensional real inner product space E, f(x) = K <e, x> is K-Lipschitz "
        "with Var f = K^2 under stdGaussian E, so the Poincare bound is attained for every K >= 0 and dimension >= 1."
    ),
    terms=(),
    lean_identity="""
∀ {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]
  [hd_gaussian_space : FiniteDimensional ℝ E] [MeasurableSpace E] [hd_gaussian_space : BorelSpace E]
  {e : E} (hd_unit_direction : ‖e‖ = 1), ∀ K : NNReal,
  LipschitzWith K (fun x => K * inner ℝ e x) ∧ Var[fun x => K * inner ℝ e x; stdGaussian E] = K ^ 2
""",
)

CLAIMS = (GAUSSIAN_POINCARE_LIPSCHITZ, GAUSSIAN_LIPSCHITZ_MOMENT, RESTRICTED_EVENT_LIPSCHITZ_MOMENT,
          GAUSSIAN_POINCARE_WITNESS)
EXTRA_THEOREMS = (
    "Poincare.gaussian_poincare_one", "Poincare.efron_stein", "Poincare.poincare_smooth",
    "Poincare.exists_smooth_euclLip", "Poincare.euclLip_gradient_bound", "Poincare.EuclLip.memLp",
    "Poincare.variance_le_of_smooth", "Poincare.gaussian_lipschitz_moment",
)

__all__ = claim_exports(globals())

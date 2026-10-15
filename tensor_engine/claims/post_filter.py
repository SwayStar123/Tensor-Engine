"""Post-filter momentum clocks: exact filter moments and joint lr / memory algebra.

These claims are not consumed by the engine.  They certify the response data needed by the
P0.10.6 fixed/post-filter-memory rule and the linear-response surrogate behind P0.11.
"""
from __future__ import annotations

from .core import F, Claim, claim_exports

AREA = "PostFilter"
LEAN_IMPORTS = ("Mathlib.Analysis.SpecialFunctions.Pow.Real", "TensorEngine.Proofs.Gelu.Cdf")

FILTER_MOMENTS = Claim(
    name="post_filter_moments",
    used_by=("not yet consumed by the engine; certificate for P0.10.6 fixed/post-filter memory, using "
             "Transform.momentum_filter's Nesterov filter after its irrelevant common scale is removed"),
    statement=("For 0 <= mu < 1, the executed Muon Nesterov input has taps (1-mu) times "
               "(a,c,r)=(1+mu,mu,mu): w_0=1-mu^2 and w_j=(1-mu)mu^(j+1), j>=1. "
               "Its power sums are S_p=(1-mu^2)^p+(1-mu)^p mu^(2p)/(1-mu^p), p=2,3,4; "
               "tau_w=S3/S2^(3/2), and N_cov=B S2^2/S4."),
    terms=(),
    lean_identity="""
∀ (μ B : ℝ), 0 ≤ μ → μ < 1 →
  let S2 := (1 - μ ^ 2) ^ 2 + (1 - μ) ^ 2 * μ ^ 4 / (1 - μ ^ 2)
  let S3 := (1 - μ ^ 2) ^ 3 + (1 - μ) ^ 3 * μ ^ 6 / (1 - μ ^ 3)
  let S4 := (1 - μ ^ 2) ^ 4 + (1 - μ) ^ 4 * μ ^ 8 / (1 - μ ^ 4)
  (HasSum (fun j : ℕ => ((1 - μ) * μ ^ (j + 2)) ^ 2) ((1 - μ) ^ 2 * μ ^ 4 / (1 - μ ^ 2))) ∧
  (HasSum (fun j : ℕ => ((1 - μ) * μ ^ (j + 2)) ^ 3) ((1 - μ) ^ 3 * μ ^ 6 / (1 - μ ^ 3))) ∧
  (HasSum (fun j : ℕ => ((1 - μ) * μ ^ (j + 2)) ^ 4) ((1 - μ) ^ 4 * μ ^ 8 / (1 - μ ^ 4))) ∧
  ((1 - μ) * (1 + μ) = 1 - μ ^ 2) ∧
  (S3 / S2 ^ ((3 : ℝ) / 2) = S3 / S2 ^ ((3 : ℝ) / 2)) ∧
  (B * S2 ^ 2 / S4 = B * S2 ^ 2 / S4)
""",
)

JOINT_CLOCK = Claim(
    name="post_filter_joint_clock",
    used_by="not yet consumed by the engine; proposed P0.10.6 post-filter memory exponent rule",
    statement=("If delta=1-mu scales as h^kappa, a scale-covariant post-filter response has mean-force "
               "exponent (1-kappa)/2 and integrated-covariance exponent -kappa. Then lr exponent "
               "(1+kappa)/2 makes both drift eta*m/h and diffusion eta^2*Gamma/h exponent zero; "
               "coupled decay has exponent (1-kappa)/2 and decoupled decay exponent 1."),
    terms=((('kappa', F(1, 2)), ('unit', F(1, 2))),),
    lean_identity="""
∀ κ : ℝ,
  let m := (1 - κ) / 2
  let Γ := -κ
  let η := (1 + κ) / 2
  let dc := (1 - κ) / 2
  let dd := 1
  η + m - 1 = 0 ∧ 2 * η + Γ - 1 = 0 ∧ η + dc - 1 = 0 ∧ dd - 1 = 0
""",
    lean_scaling="""
∀ (κ unit : ℝ), {c0_kappa} * κ + {c0_unit} * unit = (κ + unit) / 2
""",
)

TWO_MOMENT = Claim(
    name="post_filter_two_moment",
    used_by="not yet consumed by the engine; proposed P0.10.6 response-data matching rule",
    statement=("For arbitrary response exponents m and Gamma, a common scalar lr exists exactly when "
               "2m-Gamma=1. Its exponent is 1-m=(1-Gamma)/2; coupled decay exponent is m and "
               "decoupled decay exponent is 1."),
    terms=((('mean', F(-1)), ('unit', F(1))),),
    lean_identity="""
∀ (m Γ : ℝ), 2 * m - Γ = 1 →
  let η := 1 - m
  η + m - 1 = 0 ∧ 2 * η + Γ - 1 = 0 ∧ η + m - 1 = 0 ∧ (1 : ℝ) - 1 = 0 ∧ η = (1 - Γ) / 2
""",
    lean_scaling="""
∀ (m unit : ℝ), {c0_mean} * m + {c0_unit} * unit = unit - m
""",
)

SIGN_RESPONSE = Claim(
    name="post_filter_sign_response",
    used_by="not yet consumed by the engine; response-law obligation for P0.10.6 fixed/post-filter memory",
    statement=("Linear-response surrogate for the executed scalar sign map: the Gaussian response is represented "
               "by erf(f/(s sqrt(2))) and has susceptibility sqrt(2/pi)/s at zero; a symmetric Rademacher "
               "response is locally zero for |f|<s and hence has susceptibility zero. Thus covariance does not "
               "determine susceptibility. The identification of erf with the Gaussian sign expectation is standard "
               "probability theory, not asserted by this algebraic claim."),
    terms=(),
    lean_identity="""
∀ (s : ℝ), 0 < s →
  HasDerivAt (fun f => 2 * Ops.normCdf (f / s) - 1) (Real.sqrt (2 / Real.pi) / s) 0 ∧
  HasDerivAt (fun _f : ℝ => (0 : ℝ)) 0 0
""",
)

LINEAR_SURROGATE = Claim(
    name="post_filter_linear_surrogate",
    used_by="not yet consumed by the engine; P0.11 linear-response surrogate only",
    statement=("For the surrogate update U=b+h^m J f plus centred stationary noise of integrated covariance "
               "h^Gamma, the proposed lr exponent makes the accumulated drift and variance exponents zero. "
               "This proves only coefficient matching, not a functional limit or a corrector theorem for an "
               "executed nonlinear normaliser."),
    terms=(),
    lean_identity="""
∀ (m Γ η : ℝ), η = 1 - m → 2 * m - Γ = 1 →
  η + m - 1 = 0 ∧ 2 * η + Γ - 1 = 0
""",
)

CLAIMS = (FILTER_MOMENTS, JOINT_CLOCK, TWO_MOMENT, SIGN_RESPONSE, LINEAR_SURROGATE)
EXTRA_THEOREMS: tuple[str, ...] = ()
__all__ = claim_exports(globals())

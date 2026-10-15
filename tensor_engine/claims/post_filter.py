"""Algebraic certificates for post-filter clock claims."""
from __future__ import annotations

from .core import F, Claim, claim_exports

AREA = "PostFilter"
LEAN_IMPORTS = ("Mathlib.Analysis.SpecialFunctions.Pow.Real", "Mathlib.Basic.Real.Sign", "TensorEngine.Proofs.Gelu.Cdf")

FILTER_MOMENTS = Claim(
    name="post_filter_moments",
    used_by=("not yet consumed by the engine; checks the taps returned by a transform's momentum_filter after "
             "removing a common scale"),
    statement=("For the complete taps w_0=1-mu^2 and w_(j+1)=(1-mu)mu^(j+2), the power sums are "
               "S_p=(1-mu^2)^p+(1-mu)^p mu^(2p)/(1-mu^p), p=2,3,4. The derived tau_w and "
               "N_cov are positive and satisfy their denominator-cleared relations when B>0."),
    terms=(),
    lean_identity="""
∀ (μ B : ℝ), 0 ≤ μ → μ < 1 → 0 < B →
  let w : ℕ → ℝ := fun j => match j with
    | 0 => 1 - μ ^ 2
    | k + 1 => (1 - μ) * μ ^ (k + 2)
  let S2 := (1 - μ ^ 2) ^ 2 + (1 - μ) ^ 2 * μ ^ 4 / (1 - μ ^ 2)
  let S3 := (1 - μ ^ 2) ^ 3 + (1 - μ) ^ 3 * μ ^ 6 / (1 - μ ^ 3)
  let S4 := (1 - μ ^ 2) ^ 4 + (1 - μ) ^ 4 * μ ^ 8 / (1 - μ ^ 4)
  let τw := S3 / S2 ^ ((3 : ℝ) / 2)
  let Ncov := B * S2 ^ 2 / S4
  HasSum (fun j => w j ^ 2) S2 ∧
  HasSum (fun j => w j ^ 3) S3 ∧
  HasSum (fun j => w j ^ 4) S4 ∧
  0 < τw ∧ 0 < Ncov ∧
  τw * S2 ^ ((3 : ℝ) / 2) = S3 ∧ Ncov * S4 = B * S2 ^ 2
""",
)

JOINT_CLOCK_ALGEBRA = Claim(
    name="post_filter_joint_clock_algebra",
    used_by="not yet consumed by the engine; conditional exponent arithmetic only",
    statement=("For 0<=kappa<=1, assuming mean-response exponent (1-kappa)/2 and integrated-covariance "
               "exponent -kappa, substitution gives the displayed lr and coupled-decay equalities. If the "
               "decoupled per-step shrinkage has exponent dd and its accumulated D-step effect is order one, "
               "so dd-1=0, then dd=1."),
    terms=((('kappa', F(1, 2)), ('unit', F(1, 2))),),
    lean_identity="""
∀ (κ dd : ℝ), 0 ≤ κ → κ ≤ 1 → dd - 1 = 0 →
  let m := (1 - κ) / 2
  let g := -κ
  let η := (1 + κ) / 2
  let dc := (1 - κ) / 2
  η + m - 1 = 0 ∧ 2 * η + g - 1 = 0 ∧ η + dc - 1 = 0 ∧ dd = 1
""",
    lean_scaling="""
∀ (κ unit : ℝ), {c0_kappa} * κ + {c0_unit} * unit = (κ + unit) / 2
""",
)

RESPONSE_EXPONENT_ALGEBRA = Claim(
    name="post_filter_response_exponent_algebra",
    used_by="not yet consumed by the engine; conditional exponent arithmetic only",
    statement=("If assumed response exponents m and g satisfy 2m-g=1, lr exponent 1-m matches the "
               "drift and variance powers and equals (1-g)/2."),
    terms=((('mean', F(-1)), ('unit', F(1))),),
    lean_identity="""
∀ (m g : ℝ), 2 * m - g = 1 →
  let η := 1 - m
  η + m - 1 = 0 ∧ 2 * η + g - 1 = 0 ∧ η = (1 - g) / 2
""",
    lean_scaling="""
∀ (m unit : ℝ), {c0_mean} * m + {c0_unit} * unit = unit - m
""",
)

SIGN_RESPONSE = Claim(
    name="post_filter_sign_response",
    used_by="not yet consumed by the engine; analytic response identities only",
    statement=("The Gaussian-CDF analytic response has derivative sqrt(2/pi)/s at zero. The explicit "
               "two-point average of sign(f+s) and sign(f-s) is zero for |f|<s and has derivative zero."),
    terms=(),
    lean_identity="""
∀ (s : ℝ), 0 < s →
  HasDerivAt (fun f => 2 * Ops.normCdf (f / s) - 1) (Real.sqrt (2 / Real.pi) / s) 0 ∧
  (∀ f : ℝ, |f| < s → (Real.sign (f + s) + Real.sign (f - s)) / 2 = 0) ∧
  HasDerivAt (fun f => (Real.sign (f + s) + Real.sign (f - s)) / 2) 0 0
""",
)

CLAIMS = (FILTER_MOMENTS, JOINT_CLOCK_ALGEBRA, RESPONSE_EXPONENT_ALGEBRA, SIGN_RESPONSE)
EXTRA_THEOREMS: tuple[str, ...] = ()
__all__ = claim_exports(globals())

"""The sign map's exact Gaussian laws (`Proofs/SignLaws/`): the arcsine law of two signs of correlated Gaussians, which
`calculus.Elementwise.correlation_map` returns for an undamped sign step."""
from __future__ import annotations

from .core import PROBABILITY, Claim, claim_exports

AREA = "SignLaws"
LEAN_IMPORTS: tuple[str, ...] = ("Mathlib.Probability.Distributions.Gaussian.Real",
                                 "Mathlib.Analysis.SpecialFunctions.Trigonometric.Inverse",
                                 "Mathlib.Basic.Real.Sign")
LEAN_OPENS = ("MeasureTheory", "ProbabilityTheory")
EXTRA_THEOREMS: tuple[str, ...] = ()

SIGN_PRODUCT_ARCSINE = Claim(
    name="sign_product_arcsine",
    used_by=("calculus.Elementwise.correlation_map (its undamped branch returns 2/pi arcsin(rho), the correlation of two "
             "sign outputs whose Gaussian inputs have correlation rho; `dual.Dual.correlation_map` reuses it for a sign "
             "dual step, and `step_correlation` reads it as the step's correlation map)"),
    statement=("Z1, Z2 independent N(0, 1), |rho| <= 1 and Y = rho Z1 + sqrt(1 - rho^2) Z2 (so (Z1, Y) is the standard "
               "bivariate normal of correlation rho): E[sign Z1 sign Y] = (2/pi) arcsin rho, and the orthant probability "
               "P(Z1 > 0, Y > 0) = 1/4 + arcsin(rho) / (2 pi). Sign is scale invariant, so the first identity is the "
               "correlation of sign(X) and sign(Y) for any centred jointly Gaussian X, Y of correlation rho. Exact."),
    terms=(),
    lean_identity="(" + PROBABILITY + """ (Z1 Z2 : Ω → ℝ) (ρ : ℝ),
  IndepFun Z1 Z2 → HasLaw Z1 (gaussianReal 0 1) → HasLaw Z2 (gaussianReal 0 1) → |ρ| ≤ 1 →
  let Y : Ω → ℝ := fun ω => ρ * Z1 ω + Real.sqrt (1 - ρ ^ 2) * Z2 ω
  ∫ ω, Real.sign (Z1 ω) * Real.sign (Y ω) = 2 / Real.pi * Real.arcsin ρ ∧
    (volume {ω | 0 < Z1 ω ∧ 0 < Y ω}).toReal = 1 / 4 + Real.arcsin ρ / (2 * Real.pi))
""",
)

CLAIMS = (SIGN_PRODUCT_ARCSINE,)

__all__ = claim_exports(globals())

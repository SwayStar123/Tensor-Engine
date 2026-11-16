"""Adam's first-step kernel gain in closed form (`Proofs/AdamKernel/`): E[X psi(Y)] for jointly Gaussian X, Y and
psi the sign or the damped sign (`tp.limits.AdamEntrywise.kernel_gain`'s `_closed`), the damped derivative's half-line
form and bounds (`tp.expectation.damped_derivative_mean`), the damped step's distance from sign (`tp.limits._sign`'s
eps term), and the damped sign as a sign mixture (P85 (3.12))."""
from __future__ import annotations

from .core import PROBABILITY, Claim, claim_exports

AREA = "AdamKernel"
LEAN_IMPORTS: tuple[str, ...] = ("Mathlib.Probability.Distributions.Gaussian.Real",
                                 "Mathlib.Probability.Independence.Basic",
                                 "Mathlib.Basic.Real.Sign")
LEAN_OPENS = ("MeasureTheory", "ProbabilityTheory")
EXTRA_THEOREMS: tuple[str, ...] = ()

GAUSSIAN_PSI_CLOSED = Claim(
    name="gaussian_psi_closed",
    used_by=("tp.limits.AdamEntrywise.kernel_gain (its `_closed` branch: one centred Gaussian factor given the rest, "
             "E[X psi(Y)] = C E psi'(sqrt(V) Z) with C = Cov(X, Y), V = Var Y, and `_psi_mean`'s sign value "
             "sqrt(2 / pi) / sqrt(V))"),
    statement=("Z_1..Z_R independent N(0, 1), a != 0, X = <b, Z>, Y = <a, Z> (so C = <a, b> = Cov(X, Y), V = |a|^2 = "
               "Var Y): E[X sign Y] = C sqrt(2/pi) / sqrt V, and for psi(y) = y / (|y| + eps), eps > 0, "
               "E[X psi(Y)] = C E[psi'(sqrt V Z)] with psi'(y) = eps / (|y| + eps)^2 and Z ~ N(0, 1) (Stein's identity "
               "after the regression X = (C / V) Y + an independent Gaussian). Exact."),
    terms=(),
    lean_identity="(" + PROBABILITY + """ {R : ℕ} (Z : Fin R → Ω → ℝ) (a b : Fin R → ℝ),
  iIndepFun Z → (∀ l, HasLaw (Z l) (gaussianReal 0 1)) → a ≠ 0 →
  let X : Ω → ℝ := fun ω => ∑ l, b l * Z l ω
  let Y : Ω → ℝ := fun ω => ∑ l, a l * Z l ω
  let C : ℝ := ∑ l, a l * b l
  let V : ℝ := ∑ l, a l * a l
  ∫ ω, X ω * Real.sign (Y ω) = C * (Real.sqrt (2 / Real.pi) / Real.sqrt V) ∧
    ∀ ε : ℝ, 0 < ε →
      ∫ ω, X ω * (Y ω / (|Y ω| + ε)) = C * ∫ z, ε / (Real.sqrt V * |z| + ε) ^ 2 ∂(gaussianReal 0 1))
""",
)

DAMPED_DERIVATIVE_KERNEL = Claim(
    name="damped_derivative_kernel",
    used_by=("tp.expectation.damped_derivative_mean (E psi'(sqrt(v) Z) = K(e) / sqrt(v), e = eps / sqrt(v), K(e) the "
             "half-line integral its quadrature evaluates, and the bound K(e) <= min(2 phi(0), 1/e) its error constant "
             "M reads)"),
    statement=("v > 0, eps > 0, e = eps / sqrt v, phi the standard normal density: E[eps / (sqrt v |Z| + eps)^2] = "
               "K(e) / sqrt v for Z ~ N(0, 1), K(e) = int_0^inf 2 e / (x + e)^2 phi(x) dx, and 0 <= K(e) <= 2 phi(0), "
               "K(e) <= 1 / e. Exact."),
    terms=(),
    lean_identity="""
∀ v ε : ℝ, 0 < v → 0 < ε →
  let e : ℝ := ε / Real.sqrt v
  let Ke : ℝ := ∫ x in Set.Ioi 0, 2 * e / (x + e) ^ 2 * gaussianPDFReal 0 1 x
  ∫ z, ε / (Real.sqrt v * |z| + ε) ^ 2 ∂(gaussianReal 0 1) = Ke / Real.sqrt v ∧
    0 ≤ Ke ∧ Ke ≤ 2 * gaussianPDFReal 0 1 0 ∧ Ke ≤ 1 / e
""",
)

DAMPED_SIGN_GAP = Claim(
    name="damped_sign_gap",
    used_by=("tp.limits._sign (the eps part of its error, at most sqrt(E X^2) (4 eps (2 pi)^(-1/2) E V^(-1/2))^(1/2) "
             "by |psi - sign| <= min(1, eps / |y|): the pointwise gap, its Gaussian mean square and the Cauchy-Schwarz "
             "step)"),
    statement=("psi(y) = y / (|y| + eps), eps > 0: (1) |psi(y) - sign y| <= min(1, eps / |y|) for every y (0 at y = 0). "
               "(2) Y ~ N(0, v), v > 0: E (psi(Y) - sign Y)^2 <= 4 eps / (sqrt(2 pi) sqrt v). (3) Any X in L^2 and "
               "measurable Y: |E[X psi(Y)] - E[X sign Y]| <= sqrt(E X^2) sqrt(E (psi(Y) - sign Y)^2). Exact; the mean "
               "square is in fact at most 2 eps / (sqrt(2 pi) sqrt v)."),
    terms=(),
    lean_identity="""
(∀ ε y : ℝ, 0 < ε → |y / (|y| + ε) - Real.sign y| ≤ min 1 (ε / |y|)) ∧
(∀ ε : ℝ, 0 < ε → ∀ v : NNReal, v ≠ 0 →
  ∫ y, (y / (|y| + ε) - Real.sign y) ^ 2 ∂(gaussianReal 0 v)
    ≤ 4 * ε / (Real.sqrt (2 * Real.pi) * Real.sqrt v)) ∧
(""" + PROBABILITY + """ (X Y : Ω → ℝ) (ε : ℝ), 0 < ε → MemLp X 2 → Measurable Y →
  |(∫ ω, X ω * (Y ω / (|Y ω| + ε))) - ∫ ω, X ω * Real.sign (Y ω)|
    ≤ Real.sqrt (∫ ω, X ω ^ 2) * Real.sqrt (∫ ω, (Y ω / (|Y ω| + ε) - Real.sign (Y ω)) ^ 2))
""",
)

DAMPED_SIGN_MIXTURE = Claim(
    name="damped_sign_mixture",
    used_by=("not yet consumed by the engine: it would make `tp.limits._sign`'s damped case exact, E[X psi(Y)] = "
             "E[X sign(Y + N)] with N independent of density eta / (2 (eta + |n|)^2), where its eps term now bounds "
             "the gap (`damped_sign_gap`); P85 (3.12)"),
    statement=("eta > 0: n -> eta / (2 (eta + |n|)^2) is a probability density, and for every t, "
               "int sign(t + n) eta / (2 (eta + |n|)^2) dn = t / (|t| + eta): the damped sign is the sign averaged over "
               "this noise. Exact."),
    terms=(),
    lean_identity="""
∀ η t : ℝ, 0 < η →
  (∫ n, η / (2 * (η + |n|) ^ 2) = 1) ∧
    ∫ n, Real.sign (t + n) * (η / (2 * (η + |n|) ^ 2)) = t / (|t| + η)
""",
)

CLAIMS = (GAUSSIAN_PSI_CLOSED, DAMPED_DERIVATIVE_KERNEL, DAMPED_SIGN_GAP, DAMPED_SIGN_MIXTURE)

__all__ = claim_exports(globals())

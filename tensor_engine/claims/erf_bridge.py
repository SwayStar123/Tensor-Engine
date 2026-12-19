"""The Float erf algorithm (Ops.floatErf, Ops/Gelu.lean) over the reals: truncation error bounds of its Maclaurin series and continued fraction against Real erf.

Lean: statements generated into `formal/TensorEngine/Generated/ErfBridge.lean`; proofs in
`formal/TensorEngine/Proofs/ErfBridge.lean` (lemmas under `formal/TensorEngine/Proofs/ErfBridge/`).
Formalization round 4.

Round 3 proved the executable exact GELU is x Phi(x) over the reals, where erf is the true one; on Float Lean's core
has no erf, so `Ops.floatErf` computes it (Maclaurin series on |t| < 1, Laplace's continued fraction on 1 <= |t| < 6,
+-1 beyond). Float rounding is not proved for any op in this project, so the bridge proved here is the one that
removes everything except rounding: the SAME algorithm (same 40 series terms, depth-300 continued fraction, branch
thresholds, same operations in the same order) written once for any scalar type (`ErfBridge.erfPos`, `taylorLoop`,
`cfLoop`), which is the executed Float code at Float (by `rfl`) and, evaluated over the reals (`ErfBridge.realErf`),
is within explicit bounds of the true erf on every branch. tests/test_claims_erf_bridge.py transcribes the real-valued
algorithm in mpmath and checks it against the Lean-executed Float GELU and the bounds on a dense grid.
"""
from __future__ import annotations

from .core import Claim

AREA = "ErfBridge"
LEAN_IMPORTS: tuple[str, ...] = ("Mathlib.Probability.CDF", "Mathlib.Probability.Distributions.Gaussian.Real",
                                 "TensorEngine.Proofs.ErfBridge.GeluBridge")
LEAN_OPENS = ("MeasureTheory", "ProbabilityTheory")
EXTRA_THEOREMS: tuple[str, ...] = ()

_ALGORITHM = (
    "The algorithm (`Ops.floatErf` of Ops/Gelu.lean, written for any scalar type in ErfBridge/Alg.lean): for t = |x|, "
    "t < 1: (2/sqrt(pi)) T where T is the loop a_0 = t, s_0 = t, a_n = -a_{n-1} t^2 / n, s_n = s_{n-1} + a_n/(2n+1) "
    "for n = 1..39 (`taylorLoop`); 1 <= t < 6: 1 - exp(-t^2)/sqrt(pi)/V where V is the loop f = t, then "
    "f <- t + (k/2)/f for k = 300, 299, ..., 1 (`cfLoop`, bottom-up evaluation of t + (1/2)/(t + 1/(t + (3/2)/(t + ...))) "
    "truncated at depth 300 with tail t); t >= 6: 1; odd in x. `realErf` is this over the reals (exact arithmetic, no "
    "rounding): the statements below are about it, and `erf` is the true error function `Ops.ScalarErf.erf` at the "
    "reals, erf x = 2 Phi(sqrt 2 x) - 1 with Phi Mathlib's standard normal CDF (Mathlib has no Real.erf).")

ERF_BRIDGE_FLOAT_IS_GENERIC = Claim(
    name="erf_bridge_float_is_generic",
    used_by=("the reading of every other erf_bridge claim as a statement about the executed Float erf: the real-valued "
             "algorithm is the executed code with exact arithmetic (docs/formalization.md: the Float exact GELU)"),
    statement=("Transcription, exact. `ErfBridge.taylorLoop`, `ErfBridge.cfLoop`, `ErfBridge.erfPos` are the Maclaurin "
               "loop, the continued-fraction loop and the three branches of `Ops.floatErf`, written once for any "
               "scalar type with `Scalar.ofNat` for the numerals and `Nat.toFloat`. At Float they are the executed "
               "functions, by `rfl`: taylorLoop t = `Ops.erfTaylorSum` t, cfLoop t = `Ops.erfcContFrac` t, and "
               "`Ops.floatErf` x = x if NaN, else the sign-restored `erfPos |x|` (`Float.abs`). Over the reals "
               "`ErfBridge.realErf` is the same code (the odd extension of `erfPos` at |x|, exact arithmetic). "
               "Not proved: that Float's rounding (each of the ~700 operations) is small; that is numerical only "
               "(tests/test_claims_erf_bridge.py: the Lean-executed Float GELU / backward agree with the real-valued "
               "algorithm to ~2e-16, and the float64 emulation of the same code, which tracks the Lean Float "
               "path, is within ~3 ulp of mpmath's erf on a 2801-point grid of [-7, 7]; the Lean Float erf itself "
               "is not measured in isolation). " + _ALGORITHM),
    terms=(),
    lean_identity="""
(∀ t : Float, ErfBridge.taylorLoop t = Ops.erfTaylorSum t) ∧
(∀ t : Float, ErfBridge.cfLoop t = Ops.erfcContFrac t) ∧
(∀ x : Float, Ops.floatErf x =
  if x.isNaN then x else if x < 0 then -(ErfBridge.erfPos x.abs) else ErfBridge.erfPos x.abs) ∧
(∀ x : ℝ, ErfBridge.realErf x = if x < 0 then -(ErfBridge.erfPos |x|) else ErfBridge.erfPos |x|)
""",
)

ERF_BRIDGE_SERIES = Claim(
    name="erf_bridge_series",
    used_by="erf_bridge_total (branch |t| < 1 of the real-valued algorithm)",
    statement=("Branch 1 (Maclaurin loop), exact, over the reals. The loop `taylorLoop` is the partial sum "
               "T_40(t) = sum_{k<40} (-1)^k t^(2k+1) / (k! (2k+1)) (the recursion a_n = -a_{n-1} t^2/n gives "
               "a_n = (-1)^n t^(2n+1)/n!). For t >= 0 and every m, (2/sqrt(pi)) T_{2m}(t) <= erf t <= (2/sqrt(pi)) "
               "T_{2m+1}(t) (the partial sums of the alternating series of the integral of exp(-s^2) bracket erf: "
               "from the brackets of the integral of the Maclaurin sums of exp(-s^2/2), `ActLower.integral_bounds`, "
               "with erf t = 2 Phi(sqrt 2 t) - 1 = (2/sqrt(pi)) int_0^t exp(-s^2) ds). Hence for 0 <= t < 1, "
               "|erfPos t - erf t| <= (2/sqrt(pi)) t^81 / (40! 81) <= 1e-40 (here the next term is below 1e-49). "
               "Real arithmetic; Float rounding in the series (the alternating terms cancel, worst near t = 0.91, a "
               "few ulp) is not covered. " + _ALGORITHM),
    terms=(),
    lean_identity="""
(∀ t : ℝ, ErfBridge.taylorLoop t = ErfBridge.taylorPoly t 40) ∧
(∀ (t : ℝ) (m : ℕ) (hd_erf_domain : 0 ≤ t),
  2 / Real.sqrt Real.pi * ErfBridge.taylorPoly t (2 * m) ≤ (Ops.ScalarErf.erf t : ℝ) ∧
  (Ops.ScalarErf.erf t : ℝ) ≤ 2 / Real.sqrt Real.pi * ErfBridge.taylorPoly t (2 * m + 1)) ∧
(∀ (t : ℝ) (hd_erf_domain : 0 ≤ t) (hd_erf_domain : t < 1),
  |(ErfBridge.erfPos t : ℝ) - Ops.ScalarErf.erf t| ≤ 1 / 10 ^ 40)
""",
)

ERF_BRIDGE_CONTINUED_FRACTION = Claim(
    name="erf_bridge_continued_fraction",
    used_by="erf_bridge_total (branch 1 <= |t| < 6 of the real-valued algorithm)",
    statement=("Branch 2 (Laplace's continued fraction), over the reals. With the moments J_m(t) = int_0^inf u^m "
               "exp(-u^2 - 2 t u) du (t >= 0: positive, finite) integration by parts gives 2 J_1 + 2 t J_0 = 1 and "
               "(n+1) J_n = 2 J_{n+2} + 2 t J_{n+1}; so rho_n = J_{n+1}/J_n satisfies rho_n (t + rho_{n+1}) = (n+1)/2, "
               "J_0 = 1/(2 (t + rho_0)), and with 1 - Phi(sqrt 2 t) = exp(-t^2) J_0 / sqrt(pi) (translation and "
               "scaling of the Gaussian tail) Laplace's representation 1 - erf t = exp(-t^2) / (sqrt(pi) (t + rho_0)) "
               "(rho_0 = J_1/J_0 = the continued fraction t + (1/2)/(t + 1/(t + ...)) minus t). The depth-300 loop "
               "value V = `cfLoop t` is the Moebius iterate D_{300+1}/D_300 (D_0 = 1, D_1 = t, D_{j+2} = t D_{j+1} + "
               "c_j D_j, c_j = (300 - j)/2), and the exact tail started at t + rho_300 reproduces t + rho_0; the "
               "determinant recursion gives |t + rho_0 - V| <= ((N+1)/2) (prod c_i) / D_N(1)^2 for t >= 1 (D_N "
               "increasing in t and in the start value, 0 < rho_N <= (N+1)/(2t)), and that constant for N = 300 "
               "(exact rationals, kernel `decide`; actual value 1.9e-19) is below 1e-18. Hence for t >= 1 "
               "|t + rho_0 - cfLoop t| <= 1e-18 and, for 1 <= t < 6, |erfPos t - erf t| <= 1e-18 (using "
               "exp(-t^2) <= 1, sqrt(pi) >= 1, t + rho_0 >= 1, V >= 1; the true error is ~1e-21, at t = 1). "
               "Real arithmetic; Float rounding of exp(-t^2) and of the 300 divisions is not covered. "
               + _ALGORITHM),
    terms=(),
    lean_identity="""
(∀ (t : ℝ) (hd_erf_domain : 0 ≤ t), 2 * ErfBridge.mom t 1 + 2 * t * ErfBridge.mom t 0 = 1 ∧
  ∀ n : ℕ, 0 < ErfBridge.mom t n ∧
    ((n : ℝ) + 1) * ErfBridge.mom t n = 2 * ErfBridge.mom t (n + 2) + 2 * t * ErfBridge.mom t (n + 1)) ∧
(∀ (t : ℝ) (hd_erf_domain : 0 ≤ t), 1 - (Ops.ScalarErf.erf t : ℝ) =
  Real.exp (-t ^ 2) / (Real.sqrt Real.pi * (t + ErfBridge.mom t 1 / ErfBridge.mom t 0))) ∧
(∀ (t : ℝ) (hd_erf_domain : 1 ≤ t), |(t + ErfBridge.mom t 1 / ErfBridge.mom t 0) - ErfBridge.cfLoop t| ≤ 1 / 10 ^ 18) ∧
(∀ (t : ℝ) (hd_erf_domain : 1 ≤ t) (hd_erf_domain : t < 6),
  |(ErfBridge.erfPos t : ℝ) - Ops.ScalarErf.erf t| ≤ 1 / 10 ^ 18)
""",
)

ERF_BRIDGE_TAIL = Claim(
    name="erf_bridge_tail",
    used_by="erf_bridge_total (branch |t| >= 6 of the real-valued algorithm)",
    statement=("Branch 3 (the +-1 tail), over the reals: erfPos t = 1 for t >= 6, and 0 <= 1 - erf t <= "
               "exp(-t^2)/(sqrt(pi) t) (Laplace's representation with t + rho_0 >= t) <= exp(-36)/6 <= "
               "1/(2.4e16) (exp 36 >= 4e15 from exp 1 > 2.7182818283), so |erfPos t - erf t| <= 1/(2e16) "
               "(erfc 6 = 2.15e-17). Real arithmetic: Float rounding of exp, of sqrt(pi) and of the "
               "comparison with 6 is not covered. " + _ALGORITHM),
    terms=(),
    lean_identity="""
∀ (t : ℝ) (hd_erf_domain : 6 ≤ t), ErfBridge.erfPos t = 1 ∧ 0 ≤ 1 - (Ops.ScalarErf.erf t : ℝ) ∧
  |(ErfBridge.erfPos t : ℝ) - Ops.ScalarErf.erf t| ≤ 1 / (2 * 10 ^ 16)
""",
)

ERF_BRIDGE_TOTAL = Claim(
    name="erf_bridge_total",
    used_by=("the float-bridge gap of erf_bridge_gelu and of every claim about the exact GELU "
             "(act_gelu_exact, act_lower): the executed algorithm differs from the true erf by at most 5e-17 "
             "before rounding"),
    statement=("The algorithm over the reals against the true erf, for every real x: |realErf x - erf x| <= "
               "1/(2e16) = 5e-17 (attained in order of magnitude only just above |x| = 6, where the +-1 branch "
               "ignores erfc(6) = 2.15e-17), and <= 1e-18 for |x| < 6 (the series branch is below 1e-40, the "
               "continued-fraction branch below 1e-18; the true maximum there is ~9e-22). erf is odd, so both "
               "follow from the branch bounds for t = |x| (`erf_bridge_series`, `erf_bridge_continued_fraction`, "
               "`erf_bridge_tail`). Real arithmetic: the executed Float erf adds rounding (measured on the float64 "
               "emulation of the same code, not on the Lean Float erf itself: at most ~3 ulp of mpmath's erf on a "
               "2801-point grid of [-7, 7], asserted <= 6 in tests/test_claims_erf_bridge.py), which is not proved. "
               + _ALGORITHM),
    terms=(),
    lean_identity="""
(∀ x : ℝ, (Ops.ScalarErf.erf (-x) : ℝ) = -(Ops.ScalarErf.erf x : ℝ)) ∧
(∀ x : ℝ, |ErfBridge.realErf x - (Ops.ScalarErf.erf x : ℝ)| ≤ 1 / (2 * 10 ^ 16)) ∧
(∀ (x : ℝ) (hd_erf_domain : |x| < 6), |ErfBridge.realErf x - (Ops.ScalarErf.erf x : ℝ)| ≤ 1 / 10 ^ 18)
""",
)

ERF_BRIDGE_GELU = Claim(
    name="erf_bridge_gelu",
    used_by=("the exact GELU's executable transcription: `Ops.gelu` / `Ops.geluVjp` with the algorithm's erf are "
             "within explicit bounds of x Phi(x) and dy (Phi(x) + x phi(x)) (act_gelu_exact), so the claims about "
             "gelu (act_bounded_forward, act_lower, ...) transfer to the executed algorithm up to those bounds "
             "and Float rounding"),
    statement=("`Ops.gelu` and `Ops.geluVjp` (ATen's formulas: x (1/2) (1 + erf(x sqrt(1/2))); dy ((1/2)(1 + "
               "erf(x sqrt(1/2))) + x (2/sqrt(pi)) sqrt(1/2) (1/2) exp(-x x/2))) over the reals with the erf "
               "function replaced by e (`geluWith e`, `geluVjpWith e`: the same generic ops, the `ScalarErf` "
               "instance changed locally; with the true erf they are the shipped ops). With e = `realErf` (the "
               "executed erf algorithm, exact arithmetic): |gelu - x Phi(x)| <= (|x|/2) delta, delta = 1/(2e16), "
               "for every x, and <= 4e-18 for |x| < 8 (every erf argument then has |s| < 6); |backward - dy (Phi(x) "
               "+ x phi(x))| <= (|dy|/2) delta for every x, dy (the pdf factor uses the real exp). Phi is the "
               "standard normal CDF `cdf (gaussianReal 0 1)`, phi = `gaussianPDFReal 0 1`. Real arithmetic; Float "
               "rounding of the whole GELU (erf, exp, products) is not covered (measured: ~2e-16 against these "
               "values, tests/test_claims_erf_bridge.py). " + _ALGORITHM),
    terms=(),
    lean_identity="""
(∀ (e : ℝ → ℝ) (x : ℝ), ErfBridge.geluWith e x = x * (1 / 2) * (1 + e (x * Real.sqrt (1 / 2)))) ∧
(∀ (e : ℝ → ℝ) (dy x : ℝ), ErfBridge.geluVjpWith e dy x = dy * ((1 / 2) * (1 + e (x * Real.sqrt (1 / 2))) +
  x * (2 / Real.sqrt Real.pi * Real.sqrt (1 / 2) * (1 / 2) * Real.exp (x * x * -(1 / 2))))) ∧
(∀ x : ℝ, ErfBridge.geluWith (fun s => (Ops.ScalarErf.erf s : ℝ)) x = Ops.gelu x) ∧
(∀ dy x : ℝ, ErfBridge.geluVjpWith (fun s => (Ops.ScalarErf.erf s : ℝ)) dy x = Ops.geluVjp dy x) ∧
(∀ x : ℝ, |ErfBridge.geluWith ErfBridge.realErf x - x * cdf (gaussianReal 0 1) x| ≤
  |x| / 2 * (1 / (2 * 10 ^ 16))) ∧
(∀ (x : ℝ) (hd_erf_domain : |x| < 8), |ErfBridge.geluWith ErfBridge.realErf x - x * cdf (gaussianReal 0 1) x| ≤ 4 / 10 ^ 18) ∧
(∀ dy x : ℝ, |ErfBridge.geluVjpWith ErfBridge.realErf dy x -
  dy * (cdf (gaussianReal 0 1) x + x * gaussianPDFReal 0 1 x)| ≤ |dy| / 2 * (1 / (2 * 10 ^ 16)))
""",
)

CLAIMS: tuple[Claim, ...] = (ERF_BRIDGE_FLOAT_IS_GENERIC, ERF_BRIDGE_SERIES, ERF_BRIDGE_CONTINUED_FRACTION,
                             ERF_BRIDGE_TAIL, ERF_BRIDGE_TOTAL, ERF_BRIDGE_GELU)

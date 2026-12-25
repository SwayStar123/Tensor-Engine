"""Quantitative rates for the infinite-width limits at init: O(1/n) mean square, O(n^-1/2) in L¹, explicit constants.

* `mlp_init_rate`, `mlp_pair_rate`: the MLP at init with one fixed input / two inputs through the same weights; the
  constants grow geometrically in depth. Sharper ones: `mlp_init_rate_homogeneous` (positively homogeneous φ, linear
  growth) and `first_layer_rate` (first layer, any φ).
* `used_once_init_rate` (programs whose matrices are each used once; `gauss_iter_wsum` for its limits) and
  `residual_init_rate` (the abstract residual MLP; `embed_law` for its embedding): RMS-scale rates.
* `rms_window`, `mse_window_interval`: from a mean-square or RMS rate to the probability that a statistic leaves a
  window around its reported value. `residual_init_window` composes `residual_init_rate`, `embed_law` and `rms_window`
  for the executed residual MLP.

`min_width` reads every claim but `mlp_pair_rate` and the three that only `residual_init_window` builds on
(`residual_init_rate`, `embed_law`, `rms_window`); `mlp_pair_rate` quantifies `mlp_gaussian_process_limit`
(tensor_engine/claims/limits.py, same objects) and validates reading a hidden layer's scale as a width-independent
constant. The constants are single-sourced: the Lean statements render the expressions below, which each claim's
evaluator encloses in exact arithmetic. Lean statements are generated into `formal/TensorEngine/Generated/Rates.lean`;
proofs are in `formal/TensorEngine/Proofs/Rates/` (`*Defs.lean` hold the constants the statements name).
"""
from __future__ import annotations

import math
from fractions import Fraction
from functools import reduce
from typing import NamedTuple, Sequence

from .coefficient_certificates import Expr, claim_enclosure, lit, render_lean, theta
from .core import Bounds, Claim, claim_exports

AREA = "Rates"
LEAN_IMPORTS: tuple[str, ...] = ("TensorEngine.Proofs.Rates.PairDefs", "TensorEngine.Proofs.Rates.HomDefs",
                                 "TensorEngine.Proofs.Rates.ResidualWindow")
LEAN_OPENS = ("MeasureTheory",)


# Raw left-nested builders, not `coefficient_certificates.mul`: its normal form reorders factors, and the rendered
# Lean must keep Defs.lean's term shape.
def _left(op: str, first: Expr, *rest: Expr) -> Expr:
    return reduce(lambda a, b: (op, a, b), rest, first)


def _mul(*xs: Expr) -> Expr:
    return _left("mul", *xs)


def _add(*xs: Expr) -> Expr:
    return _left("add", *xs)


def _pow(a: Expr, k: int) -> Expr:
    return ("pow", a, k)


def _div(a: Expr, b: Expr) -> Expr:
    return ("mul", a, ("inv", b))


SIGMA, PHI0, LIP, KERNEL, WIDTH, POST = (theta(name) for name in
                                         ("sigma", "phi0", "lipschitz", "kernel", "width", "post"))
# C_(l+1) from the layer-l values q_l and C_l (2 a L / sqrt 0 reads 0: Lean's x / 0 = 0, as `value` does)
POST_STEP = _add(
    _mul(lit(8), _pow(PHI0, 4)),
    _mul(lit(48), _pow(LIP, 4), _pow(KERNEL, 2)),
    _mul(_add(_div(_mul(lit(48), _pow(LIP, 4)), WIDTH),
              _pow(_add(_pow(LIP, 2), _div(_mul(lit(2), PHI0, LIP), ("sqrt", KERNEL, None))), 2)),
         _pow(SIGMA, 4), POST))
MS_CONST = _add(_mul(lit(4), _pow(KERNEL, 2)), _mul(_add(_div(lit(4), WIDTH), lit(1)), _pow(SIGMA, 4), POST))
_LEAN = {"sigma": "σ", "phi0": "|φ 0|", "lipschitz": "L", "kernel": "Limits.kernel σ φ q0 l", "width": "n",
         "post": "Rates.postConst σ φ L q0 n l"}


Interval = tuple[Fraction, Fraction]


class RateConstants(NamedTuple):
    post: list[Interval]    # enclosures of Rates.postConst at each layer
    ms: list[Interval]      # enclosures of Rates.msConst at each layer


def _interval(x) -> Interval:
    lo, hi = x if isinstance(x, tuple) else (x, x)
    return Fraction(lo), Fraction(hi)


def _rate_constants(_constants, *, sigma, lipschitz, phi0, kernel: Sequence, width) -> RateConstants:
    """Rigorous enclosures of the constants at layers 0..len(kernel)-1, evaluating the expressions the generated Lean
    states exactly (rational interval arithmetic, no float overflow). ``sigma``, ``lipschitz``, ``phi0`` (|φ 0|), the
    entries of ``kernel`` (q_l) and ``width`` are numbers or (lo, hi) pairs; the claim has no named constants."""
    post, ms, c = [], [], (Fraction(0), Fraction(0))
    for q in kernel:
        point = {"sigma": _interval(sigma), "phi0": _interval(phi0), "lipschitz": _interval(lipschitz),
                 "width": _interval(width), "kernel": _interval(q), "post": c}
        post.append(c)
        ms.append(claim_enclosure(MS_CONST, point))
        c = claim_enclosure(POST_STEP, point)
    return RateConstants(post, ms)


MLP_INIT_RATE = Claim(
    name="mlp_init_rate",
    bounds=Bounds.UPPER,
    terms_kind="bound",
    used_by=("min_width (`_generic_ms`, `_certificates`: the width from which a layer's predicted RMS holds, from "
             "msConst) and validation (tests/test_claims_rates.py): the finite-width fluctuation of a hidden layer's "
             "mean square around the Gaussian-process kernel q_l at init is O(n^-1/2), with an explicit constant; "
             "quantifies mlp_gaussian_process_limit, behind reading init activation scales as width-independent "
             "constants"),
    statement=("Rate of the Gaussian-process limit of an MLP at init, single FIXED input. Setting exactly as "
               "mlp_gaussian_process_limit (`Limits.law`, `Limits.pre`): input x in R^d0 fixed (d0 arbitrary, fixed "
               "as n grows), every hidden layer of width n >= 1, layer l+1 computes h^(l+1) = `Ops.linear "
               "(σ/√fan_in) W^(l+1) a^l` with a^0 = x, a^l = φ(h^l), fan_in = d0 then n, independent weight "
               "matrices with iid N(0, 1) entries, no biases. Hypothesis on φ: L-Lipschitz, |φ y - φ y'| <= "
               "L |y - y'| for all y, y' (covers relu, tanh, sigmoid, silu, gelu, sin, leaky relu; φ 0 may be "
               "nonzero). No other hypothesis: σ, x arbitrary, q_l = 0 allowed. Let q_l = `Limits.kernel` "
               "(q_0 = σ² ms(x), q_(l+1) = σ² E φ(√q_l Z)²), a = |φ 0|, and the explicit constants "
               "(`Rates/Defs.lean`; the first conjuncts restate them) C_0(n) = 0, C_(l+1)(n) = 8 a⁴ + 48 L⁴ q_l² "
               "+ (48 L⁴/n + (L² + 2 a L/√q_l)²) σ⁴ C_l(n) (2aL/√0 reads 0, Lean's x/0 = 0; C_l(n)/n bounds "
               "E(ms(a^l) - P_l)², P_0 = ms(x), P_(l+1) = E φ(√q_l Z)²). For 0 <= L and 0 < n <= m: 0 <= C_l(n), "
               "C_l(m) <= C_l(n) (decreasing in n, proved) and so C_l(n) <= C_l(1), an n-independent constant "
               "(last conjunct of the first part). Then for every depth l and "
               "width n >= 1 (expectations as lower integrals over the weights of layers 1..l+1, so no "
               "integrability side condition is hidden): (1) E (ms(h^(l+1)) - q_l)² <= (4 q_l² + (4/n + 1) σ⁴ "
               "C_l(n)) / n; (2) for every Lψ-Lipschitz test function ψ: E ((1/n) Σ_i ψ(h^(l+1)_i) - "
               "E ψ(√q_l Z))² <= Lψ² (3 q_l/2 + (1/(2n) + 1) σ⁴ C_l(n) / q_l) / n (when q_l = 0 the right side "
               "reads 0, and indeed h^(l+1) = 0 identically then); and in L¹ (Jensen, proved): E|ms(h^(l+1)) - q_l| <= "
               "√(msConst_l(n)/n) and E|(1/n) Σ_i ψ(h_i) - E ψ(√q_l Z)| <= √(testConst_l(n)/n), the O(n^-1/2) "
               "rate. The constants grow "
               "geometrically in depth (factor ~ (L² + 2aL/√q_l)² σ⁴ per layer, vs the true ~ (σ² dG/dq)² with "
               "G(q) = E φ(√q Z)²; loose: crude fourth-moment and Lipschitz bounds, not optimised; the measured "
               "slack of the mean-square bound is input- and activation-dependent: ~2x at the first layer, "
               "~7-200x at the second, ~7-2000x at the third for sigmoid / relu / tanh on one input, "
               "tests/test_claims_rates.py). "
               "Gaussian weights are used (given the previous layers, h^(l+1) is exactly iid N(0, σ² ms(a^l))). "
               "NOT covered here: several inputs (the cross-input kernel: see mlp_pair_rate, two inputs, φ bounded "
               "and Lipschitz), non-Gaussian weights, biases, "
               "pseudo-Lipschitz (non-Lipschitz) φ or ψ. No exponent reading."),
    terms=(),
    lean_identity=f"""
(∀ (σ : ℝ) (φ : ℝ → ℝ) (L q0 : ℝ) (n : ℕ),
  Rates.postConst σ φ L q0 n 0 = 0 ∧
  (∀ l : ℕ, Rates.postConst σ φ L q0 n (l + 1) = {render_lean(POST_STEP, _LEAN)}) ∧
  (∀ l : ℕ, Rates.msConst σ φ L q0 n l = {render_lean(MS_CONST, _LEAN)}) ∧
  (∀ (Lψ : ℝ) (l : ℕ), Rates.testConst σ φ L Lψ q0 n l
      = Lψ ^ 2 * (3 * Limits.kernel σ φ q0 l / 2
          + (1 / (2 * n) + 1) * σ ^ 4 * Rates.postConst σ φ L q0 n l / Limits.kernel σ φ q0 l)) ∧
  (∀ (hf_activation_lipschitz : 0 ≤ L), ∀ (hr_at_least_one_term : 0 < n), ∀ l : ℕ, 0 ≤ Rates.postConst σ φ L q0 n l
      ∧ Rates.postConst σ φ L q0 n l ≤ Rates.postConst σ φ L q0 1 l
      ∧ ∀ m : ℕ, ∀ (hd_larger_width : n ≤ m), Rates.postConst σ φ L q0 m l ≤ Rates.postConst σ φ L q0 n l)) ∧
∀ (d0 : ℕ) (x : Fin d0 → ℝ) (σ : ℝ) (φ : ℝ → ℝ) (L : ℝ),
  ∀ (hf_activation_lipschitz : ∀ y y', |φ y - φ y'| ≤ L * |y - y'|),
  ∀ (l n : ℕ), ∀ (hr_at_least_one_term : 0 < n),
    ∫⁻ z, ENNReal.ofReal ((Ops.meanSquare n (Limits.pre d0 n σ φ x l z)
        - Limits.kernel σ φ (Ops.meanSquare d0 x) l) ^ 2) ∂(Limits.law d0 n (l + 1))
      ≤ ENNReal.ofReal (Rates.msConst σ φ L (Ops.meanSquare d0 x) n l / n) ∧
    ∫⁻ z, ENNReal.ofReal |Ops.meanSquare n (Limits.pre d0 n σ φ x l z)
        - Limits.kernel σ φ (Ops.meanSquare d0 x) l| ∂(Limits.law d0 n (l + 1))
      ≤ ENNReal.ofReal (Real.sqrt (Rates.msConst σ φ L (Ops.meanSquare d0 x) n l / n)) ∧
    ∀ (ψ : ℝ → ℝ) (Lψ : ℝ), (∀ y y', |ψ y - ψ y'| ≤ Lψ * |y - y'|) →
      ∫⁻ z, ENNReal.ofReal (((∑ i, ψ (Limits.pre d0 n σ φ x l z i)) / n
          - Limits.gaussAvg ψ (Limits.kernel σ φ (Ops.meanSquare d0 x) l).toNNReal) ^ 2)
          ∂(Limits.law d0 n (l + 1))
        ≤ ENNReal.ofReal (Rates.testConst σ φ L Lψ (Ops.meanSquare d0 x) n l / n) ∧
      ∫⁻ z, ENNReal.ofReal |(∑ i, ψ (Limits.pre d0 n σ φ x l z i)) / n
          - Limits.gaussAvg ψ (Limits.kernel σ φ (Ops.meanSquare d0 x) l).toNNReal| ∂(Limits.law d0 n (l + 1))
        ≤ ENNReal.ofReal (Real.sqrt (Rates.testConst σ φ L Lψ (Ops.meanSquare d0 x) n l / n))
""",
    evaluator=_rate_constants,
)

MLP_PAIR_RATE = Claim(
    name="mlp_pair_rate",
    used_by=("validation (tests/test_claims_rates.py): the cross-input kernel of an MLP at init (two inputs through "
             "the same weights, the object behind every multi-token / batched forward pass) concentrates at "
             "rate n^-1/2 with an explicit constant; extends mlp_init_rate (one input) to the 2 x 2 kernel"),
    statement=("Rate of the cross-input (2 x 2) kernel of an MLP at init: two FIXED inputs x, x' in R^d0 pushed "
               "through the SAME weights (`Limits.pre d0 n σ φ x l z` and `... x' l z` on the same weight draw z, "
               "`Limits.law`: independent layers, iid N(0, 1) entries, executed `Ops.linear (σ/√fan_in)`, no "
               "biases). Limit: the pair kernel Σ_l = `Rates.kernel2` (Σ_0 = σ² [[ms x, ⟨x, x'⟩], [⟨x, x'⟩, "
               "ms x']], ⟨u, v⟩ = `Rates.meanProd` = (1/d) Σ_j u_j v_j; Σ_(l+1) = σ² E[(φ(U)², φ(U) φ(U'), "
               "φ(U')²)] for (U, U') ~ N(0, Σ_l)), with E f(U, U') = `Rates.gauss2 f Σ` defined through the "
               "Cholesky map (U, U') = (√a Z₀, (c/√a) Z₀ + √(b − c²/a) Z₁), Z ~ N(0, I₂) (the second conjunct "
               "proves its covariance is [[a, c], [c, b]] when a > 0, a b ≥ c²). Hypotheses: φ L-Lipschitz AND "
               "bounded, |φ| <= B (boundedness is a PROOF CONVENIENCE: it makes φ(y₁)φ(y₂) bounded and Lipschitz; "
               "covers tanh, sigmoid, sin, erf, NOT relu / gelu / silu; the true theorem is expected without it, "
               "not proved); width n >= 2 (the proof uses an orthonormal "
               "pair in R^n); and Σ_k NON-DEGENERATE for every k <= l: Σ_k.a > 0 and Σ_k.b − Σ_k.c²/Σ_k.a > 0 "
               "(det > 0; the constants contain 1/Σ.a and 1/√(det/Σ.a), and the rate can degrade when the two "
               "inputs become collinear in the limit; bound (1) below uses it only for k < l; Σ_0 non-degenerate "
               "forces d0 >= 2). Constants "
               "(`Rates/PairDefs.lean`, restated in the first conjuncts): C_0 = 0, C_(l+1) = 3 B⁴ + 36 B² L² "
               "cholGain(Σ_l) σ⁴ C_l, C_l/n bounding E[(ms a − P.a)² + (⟨a, a'⟩ − P.c)² + (ms a' − P.b)²] for the "
               "layer inputs (a, a') and their limit P = Σ_l/σ²; cholGain(S) = 3 (1/a + cα² + cβ²) with "
               "cα = (1 + √(b/a))/√a and cβ = (1 + 2 |c/√a| cα + cα²)/√(b − c²/a) + 2√b + 1/√b (a perturbation "
               "bound of the Cholesky factor in which only the LIMIT appears in denominators). Then for every "
               "depth l and width n >= 2 (lower integrals): (1) E(⟨h^(l+1)(x), h^(l+1)(x')⟩_n − Σ_l.c)² <= "
               "crossConst/n, crossConst = 8 (Σ_l.a² + Σ_l.b²) + (8/n + 2) σ⁴ C_l, and E|⟨h, h'⟩_n − Σ_l.c| <= "
               "√(crossConst/n); (2) for every ψ : R² → R with |ψ y − ψ y'| <= Lψ (|y₁ − y'₁| + |y₂ − y'₂|): "
               "E((1/n) Σ_i ψ(h_i, h'_i) − E ψ(U, U'))² <= pairTestConst/n, pairTestConst = Lψ² (6 (Σ_l.a + "
               "Σ_l.b) + (2/(n Σ_l.a) + 2/(n Σ_l.b) + 3 cholGain(Σ_l)) σ⁴ C_l), and the L¹ form with the square "
               "root. Proof: given the previous layers the row pairs (h_i, h'_i) are iid with the law of the "
               "Cholesky image for the empirical Gram matrix (Gram–Schmidt + rotation invariance of the standard "
               "Gaussian, `Rates.map_pair`); exact iid mean-square error; Cholesky perturbation; the cross term "
               "by polarization through the one-input layer. Loose constants (geometric in depth, crude "
               "perturbation bounds; the measured slack is input-dependent: for (1) ~13-16x at layer 1, 15-40x at "
               "layer 2 and 1e5-1e9 at layer 3, for the test-function bound (2) ~1e4 at layer 2 and 1e8 or more "
               "at layer 3, tanh / sigmoid / sin, 300 seeds). NOT covered: more than two inputs, unbounded φ, "
               "non-Gaussian weights, biases, degenerate limit kernels. No exponent reading."),
    terms=(),
    lean_identity="""
(∀ (σ : ℝ) (φ : ℝ → ℝ) (d0 : ℕ) (x x' : Fin d0 → ℝ),
  Rates.kernel2 σ φ x x' 0
      = ⟨σ ^ 2 * Ops.meanSquare d0 x, σ ^ 2 * Rates.meanProd d0 x x', σ ^ 2 * Ops.meanSquare d0 x'⟩ ∧
  ∀ l : ℕ, Rates.kernel2 σ φ x x' (l + 1)
      = ⟨σ ^ 2 * Rates.gauss2 (fun y => φ y.1 ^ 2) (Rates.kernel2 σ φ x x' l),
        σ ^ 2 * Rates.gauss2 (fun y => φ y.1 * φ y.2) (Rates.kernel2 σ φ x x' l),
        σ ^ 2 * Rates.gauss2 (fun y => φ y.2 ^ 2) (Rates.kernel2 σ φ x x' l)⟩) ∧
(∀ S : Rates.Cov2, 0 < S.a → 0 ≤ S.b - S.c ^ 2 / S.a →
  Rates.gauss2 (fun y => y.1 ^ 2) S = S.a ∧ Rates.gauss2 (fun y => y.1 * y.2) S = S.c ∧
    Rates.gauss2 (fun y => y.2 ^ 2) S = S.b) ∧
(∀ S : Rates.Cov2, Rates.cholGain S
    = 3 * (1 / S.a + ((1 + Real.sqrt S.b / Real.sqrt S.a) / Real.sqrt S.a) ^ 2
      + ((1 + 2 * |S.c / Real.sqrt S.a| * ((1 + Real.sqrt S.b / Real.sqrt S.a) / Real.sqrt S.a)
            + ((1 + Real.sqrt S.b / Real.sqrt S.a) / Real.sqrt S.a) ^ 2) / Real.sqrt (S.b - S.c ^ 2 / S.a)
          + 2 * Real.sqrt S.b + 1 / Real.sqrt S.b) ^ 2)) ∧
(∀ (σ : ℝ) (φ : ℝ → ℝ) (B L : ℝ) (d0 : ℕ) (x x' : Fin d0 → ℝ) (n : ℕ),
  Rates.pairConst σ φ B L x x' 0 = 0 ∧
  (∀ l : ℕ, Rates.pairConst σ φ B L x x' (l + 1)
      = 3 * B ^ 4 + 36 * B ^ 2 * L ^ 2 * Rates.cholGain (Rates.kernel2 σ φ x x' l) * σ ^ 4
        * Rates.pairConst σ φ B L x x' l) ∧
  (∀ l : ℕ, Rates.crossConst σ φ B L x x' n l
      = 8 * ((Rates.kernel2 σ φ x x' l).a ^ 2 + (Rates.kernel2 σ φ x x' l).b ^ 2)
        + (8 / n + 2) * σ ^ 4 * Rates.pairConst σ φ B L x x' l) ∧
  (∀ (Lψ : ℝ) (l : ℕ), Rates.pairTestConst σ φ B L Lψ x x' n l
      = Lψ ^ 2 * (6 * ((Rates.kernel2 σ φ x x' l).a + (Rates.kernel2 σ φ x x' l).b)
        + (2 / (n * (Rates.kernel2 σ φ x x' l).a) + 2 / (n * (Rates.kernel2 σ φ x x' l).b)
          + 3 * Rates.cholGain (Rates.kernel2 σ φ x x' l)) * σ ^ 4 * Rates.pairConst σ φ B L x x' l))) ∧
∀ (d0 : ℕ) (x x' : Fin d0 → ℝ) (σ : ℝ) (φ : ℝ → ℝ) (L B : ℝ),
  (∀ y y', |φ y - φ y'| ≤ L * |y - y'|) → (∀ y, |φ y| ≤ B) →
  ∀ (l n : ℕ), 2 ≤ n →
  (∀ k ≤ l, 0 < (Rates.kernel2 σ φ x x' k).a
      ∧ 0 < (Rates.kernel2 σ φ x x' k).b - (Rates.kernel2 σ φ x x' k).c ^ 2 / (Rates.kernel2 σ φ x x' k).a) →
    ∫⁻ z, ENNReal.ofReal ((Rates.meanProd n (Limits.pre d0 n σ φ x l z) (Limits.pre d0 n σ φ x' l z)
        - (Rates.kernel2 σ φ x x' l).c) ^ 2) ∂(Limits.law d0 n (l + 1))
      ≤ ENNReal.ofReal (Rates.crossConst σ φ B L x x' n l / n) ∧
    ∫⁻ z, ENNReal.ofReal |Rates.meanProd n (Limits.pre d0 n σ φ x l z) (Limits.pre d0 n σ φ x' l z)
        - (Rates.kernel2 σ φ x x' l).c| ∂(Limits.law d0 n (l + 1))
      ≤ ENNReal.ofReal (Real.sqrt (Rates.crossConst σ φ B L x x' n l / n)) ∧
    ∀ (ψ : ℝ × ℝ → ℝ) (Lψ : ℝ), (∀ y y' : ℝ × ℝ, |ψ y - ψ y'| ≤ Lψ * (|y.1 - y'.1| + |y.2 - y'.2|)) →
      ∫⁻ z, ENNReal.ofReal (((∑ i, ψ (Limits.pre d0 n σ φ x l z i, Limits.pre d0 n σ φ x' l z i)) / n
          - Rates.gauss2 ψ (Rates.kernel2 σ φ x x' l)) ^ 2) ∂(Limits.law d0 n (l + 1))
        ≤ ENNReal.ofReal (Rates.pairTestConst σ φ B L Lψ x x' n l / n) ∧
      ∫⁻ z, ENNReal.ofReal |(∑ i, ψ (Limits.pre d0 n σ φ x l z i, Limits.pre d0 n σ φ x' l z i)) / n
          - Rates.gauss2 ψ (Rates.kernel2 σ φ x x' l)| ∂(Limits.law d0 n (l + 1))
        ≤ ENNReal.ofReal (Real.sqrt (Rates.pairTestConst σ φ B L Lψ x x' n l / n))
""",
)


# ---- used-once programs: the constants of `Rates/UsedOnceDefs.lean` as expressions ---------------------------------
LIP_K, ESUM, VAR, G, FOURTH, ABS_SIGMA, X_K, RSUM, VSUM = (theta(name) for name in
    ("lip", "esum", "var", "g", "fourth", "abs_sigma", "x", "rsum", "vsum"))
VARIANCE = _add(FOURTH, ("neg", _pow(G, 2)))                    # E φ⁴ − (E φ²)², of uoVar and of homKappa
X_STEP = _add(_mul(LIP_K, ("sqrt", ESUM, None)), ("sqrt", _div(VAR, G), None))
E_STEP = _mul(ABS_SIGMA, X_K)
READ = _add(("sqrt", RSUM, None), ("sqrt", _mul(lit(2), VSUM), None))
V_STEP = _mul(_pow(SIGMA, 2), G)                                 # v_k = σ_k² G_k (`Limits.progVar`)
_UO_LEAN = {"lip": "Lφ k", "esum": "∑ j, w k j ^ 2 * e j ^ 2", "var": "Rates.uoVar σ φ k", "g": "Rates.uoG σ φ k",
            "abs_sigma": "|σ k|", "x": "Rates.uoX σ φ Lφ w k (Rates.uoE σ φ Lφ w k)",
            "rsum": "∑ j, a j ^ 2 * Rates.uoE σ φ Lφ w k j ^ 2",
            "vsum": "∑ j, a j ^ 2 * (Limits.progVar σ φ k j : ℝ)",
            "fourth": "Limits.gaussIter k (Limits.progVar σ φ k) (fun u => φ k u ^ 4)"}


class UsedOnceConstants(NamedTuple):
    limit: list[Interval]          # v_k = `Limits.progVar` of each instruction
    error: list[Interval]          # e_k = `Rates.uoE`, √n × the L² bound on r̂_k − √v_k
    read: list[Interval]           # `Rates.uoRead` of each readout
    mean_square: list[Interval]    # Σ_j a_j² v_j of each readout: the squared limit of the readout's RMS


def _iadd(a: Interval, b: Interval) -> Interval:
    return a[0] + b[0], a[1] + b[1]


def _weighted_sum(coefficients, values, squared: bool) -> Interval:
    """Σ_j c_j² x_j² (squared) or Σ_j c_j² x_j over the entries of ``coefficients`` (j -> interval), x_j >= 0
    intervals."""
    term = _mul(_pow(theta("c"), 2), _pow(theta("x"), 2) if squared else theta("x"))
    total = (Fraction(0), Fraction(0))
    for j, c in coefficients.items():
        total = _iadd(total, claim_enclosure(term, {"c": _interval(c), "x": values[j]}))
    return total


def _used_once_constants(_constants, *, sigma, lipschitz, weights, moments, readouts) -> UsedOnceConstants:
    """Rigorous enclosures of `Rates.uoE`, `Limits.progVar` and `Rates.uoRead` of the program with instruction k
    reading ψ_k(Σ_j weights[k][j] g^j) (σ_k = sigma[k], Lφ_k = lipschitz[k]; a constant input: no weights, Lφ = 0), by
    evaluating the expressions the generated Lean states in exact rational interval arithmetic. ``moments(k, Q)``: the
    enclosures of (E ψ_k(√Q Z)², E ψ_k(√Q Z)⁴) at the variance interval Q of the functional (`Rates.uoG` and its
    fourth moment: `gauss_iter_wsum`); the claim has no named constants. A negative variance enclosure is clipped at
    0."""
    v: list[Interval] = []
    e: list[Interval] = []
    for k, (s, lip, w) in enumerate(zip(sigma, lipschitz, weights)):
        g, fourth = moments(k, _weighted_sum(w, v, False))
        var = claim_enclosure(VARIANCE, {"fourth": fourth, "g": g})
        point = {"lip": _interval(lip), "esum": _weighted_sum(w, e, True), "var": (max(var[0], Fraction(0)), var[1]),
                 "g": g}
        x = claim_enclosure(X_STEP, point)
        s = _interval(s)
        abs_sigma = (Fraction(0) if s[0] < 0 < s[1] else min(abs(s[0]), abs(s[1])), max(abs(s[0]), abs(s[1])))
        v.append(claim_enclosure(V_STEP, {"sigma": s, "g": g}))
        e.append(claim_enclosure(E_STEP, {"abs_sigma": abs_sigma, "x": x}))
    read, mean_square = [], []
    for a in readouts:
        vsum = _weighted_sum(a, v, False)
        read.append(claim_enclosure(READ, {"rsum": _weighted_sum(a, e, True), "vsum": vsum}))
        mean_square.append(vsum)
    return UsedOnceConstants(v, e, read, mean_square)


_PROGRAM = """∀ (σ : ℕ → ℝ) (φ : (k : ℕ) → (Fin k → ℝ) → ℝ) (Lφ : ℕ → ℝ) (w : (k : ℕ) → Fin k → ℝ)"""

USED_ONCE_INIT_RATE = Claim(
    name="used_once_init_rate",
    bounds=Bounds.UPPER,
    terms_kind="bound",
    used_by=("min_width (`_used_once`: the constants uoVar, uoX, uoE, uoRead of the first conjuncts, evaluated at a "
             "residual-MLP-shaped program, whose `add` / `scale` / `residual` ops are `Combine` instructions of the "
             "stream and whose `act` is the nonlinearity). The rate itself is about the abstract `Limits.gvars`: the "
             "executed forward's bound with these constants is `residual_init_window`, whose width `min_width` "
             "reads (`_UsedOnce.width`), and `_used_once` refuses every other program; quantifies netsor_master "
             "(`Limits.netsor_master`) for programs with every matrix used once"),
    statement=(
        "Rate of the master theorem for NETSOR programs in which every matrix is used once (`Limits.gvars`, "
        "`Limits.progLaw`: instruction k computes g^k = `Ops.linear` (σ_k/√n) W^k x^k with a fresh n × n matrix of iid "
        "N(0, 1) entries and x^k_i = φ_k(g^0_i, ..., g^(k-1)_i)). Hypothesis: φ_k is Lipschitz through one linear "
        "functional, |φ_k u − φ_k u'| <= Lφ_k |Σ_j w_kj (u_j − u'_j)| (plain chain: w = e_(k-1); residual stream: "
        "w = (1, c, ..., c); constant input: Lφ = 0); no sign condition on Lφ is needed. Limits v = `progVar` "
        "(v_k = σ_k² G_k, G_k = `uoG` = E φ_k(Z)², Z_j ~ N(0, v_j) independent). Constants (`Rates/UsedOnceDefs.lean`, "
        "restated in the first conjuncts): X_k = Lφ_k (Σ_j w_kj² e_j²)^½ + (uoVar_k / G_k)^½, uoVar_k = E φ_k(Z)⁴ − "
        "G_k², e_k = |σ_k| X_k (x / 0 = 0). Then for every width n >= 1 and k (lower integrals): (1) E (rms x^k − "
        "√G_k)² <= X_k² / n; (2) for every fixed a ∈ R^k, E (rms(Σ_j a_j g^j) − (Σ_j a_j² v_j)^½)² <= ((Σ_j a_j² "
        "e_j²)^½ + (2 Σ_j a_j² v_j)^½)² / n = uoRead²/n (a = e_j: the G-var g^j itself). Proof: given the past, g^k = "
        "r̂_k ξ_k with ξ_k ~ N(0, I_n) independent of the past (exact resampling); couple to the ideal program "
        "x*^k = φ_k(√v ⊙ ξ) on the same ξ; ℓ²(rows) triangle inequality at root scale (a linear recursion: no growth "
        "degrees, no pivots); the columns are martingale increments; the ideal rows are iid. Sufficient, not tight: "
        "Lipschitz propagation is worst case (relu chains ×2 per layer in n; residual stream with c = 1 exponential in "
        "depth) and errors add in root scale (Minkowski). About `Limits.gvars`, not about an executed forward: an "
        "executed program needs its own bridge (`residual_init_rate`)."),
    terms=(),
    lean_identity=f"""
({_PROGRAM},
  (∀ k, Rates.uoVar σ φ k = {render_lean(VARIANCE, _UO_LEAN)}) ∧
  (∀ (k : ℕ) (e : Fin k → ℝ), Rates.uoX σ φ Lφ w k e = {render_lean(X_STEP, _UO_LEAN)}) ∧
  (∀ k : ℕ, Rates.uoE σ φ Lφ w (k + 1) (Fin.last k) = {render_lean(E_STEP, _UO_LEAN)} ∧
    ∀ j : Fin k, Rates.uoE σ φ Lφ w (k + 1) j.castSucc = Rates.uoE σ φ Lφ w k j) ∧
  (∀ (k : ℕ) (a : Fin k → ℝ), Rates.uoRead σ φ Lφ w k a = {render_lean(READ, _UO_LEAN)})) ∧
{_PROGRAM},
  ∀ (hf_residual_input_lipschitz : ∀ k (u u' : Fin k → ℝ), |φ k u - φ k u'| ≤ Lφ k * |∑ j, w k j * (u j - u' j)|),
  ∀ n k : ℕ, ∀ (hr_at_least_one_term : 0 < n),
    ∫⁻ ω, ENNReal.ofReal ((Real.sqrt (Ops.meanSquare n (fun i => φ k (Limits.gvars σ φ n k ω i)))
        - Real.sqrt (Rates.uoG σ φ k)) ^ 2) ∂(Limits.progLaw n k)
      ≤ ENNReal.ofReal (Rates.uoX σ φ Lφ w k (Rates.uoE σ φ Lφ w k) ^ 2 / n) ∧
    ∀ a : Fin k → ℝ,
      ∫⁻ ω, ENNReal.ofReal ((Real.sqrt (Ops.meanSquare n (fun i => ∑ j, a j * Limits.gvars σ φ n k ω i j))
          - Real.sqrt (∑ j, a j ^ 2 * (Limits.progVar σ φ k j : ℝ))) ^ 2) ∂(Limits.progLaw n k)
        ≤ ENNReal.ofReal (Rates.uoRead σ φ Lφ w k a ^ 2 / n)
""",
    evaluator=_used_once_constants,
)

RESIDUAL_INIT_RATE = Claim(
    name="residual_init_rate",
    bounds=Bounds.UPPER,
    used_by=("residual_init_window (its rate for the abstract residual MLP); the executed-forward bridge of "
             "used_once_init_rate for residual_init_limit"),
    statement=(
        "The instance of used_once_init_rate for the residual MLP of residual_init_limit (`Programs.ResNet.execX`: the "
        "stream x_l = g^0 + c Σ_(1 <= j <= l) g^j, g^0 = (s0/√n) W^0 1, block k reads act x_(k-1); `initσ`, `initφ`, "
        "`resQ`, `Fsq`), act La-Lipschitz, any s0, σw, c, L: for every width n >= 1 and block l < L, (1) the branch "
        "output `Ops.linear (σw/√n) W^(l+1) (act x_l)` has E (rms − (σw² F(q_l))^½)² <= uoRead(e_(l+1))² / n; and for "
        "l <= L, (2) the executed stream x_l has E (rms x_l − √q_l)² <= uoRead(cf c)² / n. The constants are those of "
        "used_once_init_rate with Lφ_k = La on the blocks (0 on the constant input) and w_k = `cf c`; σ at index "
        "L + 1 and later is not read. The embedding is the constant-input G-var of residual_init_limit: embed_law says "
        "a fan-in-d0 layer on a fixed x, or a lookup column, has the law of (s/√n) W 1 with s = std √(d0 ms(x)) "
        "(lookup: s = std)."),
    terms=(),
    lean_identity="""
∀ (act : ℝ → ℝ) (La s0 σw c : ℝ) (L : ℕ),
  ∀ (hf_activation_lipschitz : ∀ x y, |act x - act y| ≤ La * |x - y|),
  ∀ n l : ℕ, ∀ (hr_at_least_one_term : 0 < n),
    (∀ (hd_layer_index : l < L), ∫⁻ ω, ENNReal.ofReal ((Real.sqrt (Ops.meanSquare n
          (Ops.linear (σw / Real.sqrt n) ω.2 (fun j => act (Programs.ResNet.execX act s0 σw c l ω.1 j))))
        - Real.sqrt (σw ^ 2 * Programs.ResNet.Fsq act (Programs.ResNet.resQ act s0 σw c l))) ^ 2)
        ∂(Limits.progLaw n (l + 2))
      ≤ ENNReal.ofReal (Rates.uoRead (Programs.ResNet.initσ s0 σw 0 L) (Programs.ResNet.initφ act c L)
          (fun k => if 1 ≤ k ∧ k ≤ L then La else 0) (fun _ j => Programs.ResNet.cf c j) (l + 2)
          (fun j => if (j : ℕ) = l + 1 then 1 else 0) ^ 2 / n)) ∧
    (∀ (hd_layer_index : l ≤ L),
      ∫⁻ ω, ENNReal.ofReal ((Real.sqrt (Ops.meanSquare n (Programs.ResNet.execX act s0 σw c l ω))
        - Real.sqrt (Programs.ResNet.resQ act s0 σw c l)) ^ 2) ∂(Limits.progLaw n (l + 1))
      ≤ ENNReal.ofReal (Rates.uoRead (Programs.ResNet.initσ s0 σw 0 L) (Programs.ResNet.initφ act c L)
          (fun k => if 1 ≤ k ∧ k ≤ L then La else 0) (fun _ j => Programs.ResNet.cf c j) (l + 1)
          (fun j => Programs.ResNet.cf c j) ^ 2 / n))
""",
)

GAUSS_ITER_WSUM = Claim(
    name="gauss_iter_wsum",
    used_by=("min_width (`_used_once`: the limits G_k = E ψ_k(√Q Z)² and E ψ_k(√Q Z)⁴ of an instruction reading "
             "ψ_k(Σ_j a_j g^j), as Gaussian averages of ψ_k² and ψ_k⁴ at variance Q = Σ_j a_j² v_j, by quadrature of "
             "the activation `act` applies, in `_gaussian_moments`)"),
    statement=("The iterated Gaussian integral of f(Σ_j a_j u_j), u_j ~ N(0, v_j) independent (`Limits.gaussIter`), "
               "for f pseudo-Lipschitz (|f x − f y| <= La (1 + |x| + |y|)^p |x − y|, La >= 0), is the "
               "one-dimensional Gaussian average of f at variance Σ_j a_j² v_j. So uoG and the fourth moment of "
               "used_once_init_rate are `Limits.gaussAvg` of ψ² and ψ⁴ (Lipschitz ψ: ψ² and ψ⁴ are pseudo-Lipschitz of "
               "degrees 1 and 3)."),
    terms=(),
    lean_identity="""
∀ (m : ℕ) (a : Fin m → ℝ) (f : ℝ → ℝ) (La : ℝ) (p : ℕ), 0 ≤ La → Programs.ResNet.PL1 f La p →
  ∀ v : Fin m → NNReal,
    Limits.gaussIter m v (fun u => f (∑ j, a j * u j)) = Limits.gaussAvg f (∑ j, a j ^ 2 * (v j : ℝ)).toNNReal
""",
)

EMBED_LAW = Claim(
    name="embed_law",
    used_by=("residual_init_window (its first layer: a `linear` op reading a graph input — a dense input of "
             "stated mean square or a one-hot lookup — is the constant-input G-var g^0 = (s0/√n) W 1 of "
             "residual_init_rate, s0 = std √(fan_in ms(x)), lookup s0 = std)"),
    statement=("A fan-in-d0 layer on a fixed x, (s/√d0) W x with W an n × d0 matrix of iid N(0, 1) entries, has the "
               "law of the n × n layer (s √ms(x) / √n) W' 1 on the all-ones vector (both are iid N(0, s² ms(x)) per "
               "coordinate); a lookup is the instance d0 = vocabulary, x a one-hot (as `residual_init_window` uses "
               "it), a single column d0 = 1, x = 1."),
    terms=(),
    lean_identity="""
∀ (n d0 : ℕ) (s : ℝ) (x : Fin d0 → ℝ),
  (Limits.weightLaw n d0).map (fun W => Ops.linear (s / Real.sqrt d0) W x)
    = (Limits.weightLaw n n).map (fun W =>
        Ops.linear (s * Real.sqrt (Ops.meanSquare d0 x) / Real.sqrt n) W (fun _ => 1))
""",
)

_UNIT_WINDOW = """∫⁻ ω, ENNReal.ofReal ((X ω - x) ^ 2) ∂μ ≤ ENNReal.ofReal (M / n)"""

RMS_WINDOW = Claim(
    name="rms_window",
    used_by=("residual_init_window ((1) the weighted ℓ² combination of the positions, (2) from E (X − r)² <= M/n for X "
             "the executed RMS of a `linear` op output to the probability that it leaves [p/F, F p] around the "
             "engine's prediction p, the limit r lying in the enclosure [r_lo, r_hi] of the used-once constants)"),
    statement=(
        "RMS-scale windows. (1) Positions: for X_a a.e. measurable, w_a, M_a >= 0, E (X_a − r_a)² <= M_a/n: "
        "E (√Σ w_a X_a² − √Σ w_a r_a²)² <= Σ w_a M_a / n (reverse triangle inequality in weighted ℓ²; no independence "
        "across a). (2) Reported value r_t (the engine's prediction) and true limit x both in [r_lo, r_hi], F' = F "
        "min(r_lo/r_t, r_t/r_hi) > 1, E (X − x)² <= M/n: P(X < r_t/F or X > F r_t) <= M / (n (r_lo (1 − 1/F'))²) "
        "(Chebyshev). Lower integrals, no "
        "integrability side condition; the a.e. measurability of the executed RMS is `measurable_rms_gvars` / "
        "`measurable_rms_input` (a continuous function of the Gaussian weights)."),
    terms=(),
    lean_identity=f"""
(∀ {{Ω ι : Type*}} [MeasurableSpace Ω] (μ : Measure Ω) (s : Finset ι) (X : ι → Ω → ℝ),
  ∀ (hr_measurable : ∀ a ∈ s, AEMeasurable (X a) μ), ∀ (r M w : ι → ℝ) (n : ℕ),
  ∀ (hd_nonnegative_weights : ∀ a ∈ s, 0 ≤ w a), (∀ a ∈ s, 0 ≤ M a) →
    (∀ a ∈ s, ∫⁻ ω, ENNReal.ofReal ((X a ω - r a) ^ 2) ∂μ ≤ ENNReal.ofReal (M a / n)) →
    ∫⁻ ω, ENNReal.ofReal ((Real.sqrt (∑ a ∈ s, w a * X a ω ^ 2) - Real.sqrt (∑ a ∈ s, w a * r a ^ 2)) ^ 2) ∂μ
      ≤ ENNReal.ofReal ((∑ a ∈ s, w a * M a) / n)) ∧
(∀ {{Ω : Type*}} [MeasurableSpace Ω] (μ : Measure Ω) (X : Ω → ℝ), ∀ (hr_measurable : AEMeasurable X μ),
  ∀ (rlo rhi rt x F M : ℝ) (n : ℕ),
    ∀ (hf_rms_window : 0 < rlo), ∀ (hf_rms_window : rlo ≤ rt), ∀ (hf_rms_window : rt ≤ rhi), rlo ≤ x → x ≤ rhi →
    ∀ (hf_rms_window : 1 < F * min (rlo / rt) (rt / rhi)), {_UNIT_WINDOW} →
    μ {{ω | X ω < rt / F ∨ F * rt < X ω}}
      ≤ ENNReal.ofReal (M / (n * (rlo * (1 - 1 / (F * min (rlo / rt) (rt / rhi)))) ^ 2)))
""",
)

_WIN_V = "σw ^ 2 * Programs.ResNet.Fsq act (Programs.ResNet.resQ act (s * Real.sqrt (Ops.meanSquare d0 (x a))) σw c l)"
_WIN_X = ("Real.sqrt (∑ a ∈ P, w a * Ops.meanSquare n (Ops.linear (σw / Real.sqrt n) ω.2 "
          "(fun j => act (Rates.execE act σw c s (x a) l ω.1 j))))")

def _window_width(_constants, *, r_lo: Fraction, r_hi: Fraction, rt: Fraction, factor: Fraction, delta: Fraction,
                  m: Fraction) -> int | None:
    """The least width n >= 1 at which the claim's failure bound M / (n (r_lo (1 - 1/F'))²), F' = F min(r_lo/rt,
    rt/r_hi), is at most ``delta``; None where F' <= 1 (the claim's window hypothesis fails)."""
    window = factor * min(r_lo / rt, rt / r_hi)
    if window <= 1:
        return None
    return max(1, math.ceil(m / (delta * (r_lo * (1 - 1 / window)) ** 2)))


RESIDUAL_INIT_WINDOW = Claim(
    name="residual_init_window",
    bounds=Bounds.UPPER,
    terms_kind="bound",
    evaluator=_window_width,
    used_by=("min_width (`_used_once`, `_UsedOnce.width`: the init RMS over the positions of a `linear` op output of "
             "a program whose `act` reads the stream `g^0 + c Σ g^j` of `add` / `scale` / `residual` Combine "
             "instructions with one nonlinearity, one σ and one c, its first matrix on a graph input; the constants "
             "are those of used_once_init_rate, whose evaluator the width reads)"),
    statement=(
        "The executed residual MLP (`Rates.execE`: layer 0 is `Ops.linear (s/√d0) W⁰ x` with W⁰ an n × d0 matrix of "
        "iid N(0, 1) entries, independent of the block matrices; a lookup is d0 = vocabulary, x a one-hot, "
        "s = std √d0) at inputs x_a with weights w_a >= 0 through the same matrices. For block l + 1, l < L, act "
        "La-Lipschitz, the weighted RMS R of the branch outputs `Ops.linear (σw/√n) W^(l+1) (act x_l)` over a "
        "satisfies, for the limit r = (Σ_a w_a σw² F(q_l(a)))^½ and a reported r_t both in [r_lo, r_hi] (r_lo > 0, "
        "q_0(a) = s² ms(x_a)) and F' = F min(r_lo/r_t, r_t/r_hi) > 1: P(R < r_t/F or R > F r_t) <= "
        "(Σ_a w_a uoRead_a²) / (n (r_lo (1 − 1/F'))²), uoRead_a the constant of used_once_init_rate at "
        "s0 = s √ms(x_a) (`residual_init_rate` (1) carried to the executed model by `embed_law`, combined over a by "
        "`rms_window` (1), windowed by `rms_window` (2))."),
    terms=(),
    lean_identity=f"""
∀ (act : ℝ → ℝ) (La s σw c : ℝ) (L : ℕ),
  ∀ (hf_activation_lipschitz : ∀ x y, |act x - act y| ≤ La * |x - y|),
  ∀ (d0 : ℕ) {{ι : Type*}} (P : Finset ι) (x : ι → Fin d0 → ℝ) (w : ι → ℝ),
  ∀ (hd_nonnegative_weights : ∀ a ∈ P, 0 ≤ w a),
  ∀ n l : ℕ, ∀ (hr_at_least_one_term : 0 < n), ∀ (hd_layer_index : l < L), ∀ rlo rhi rt F : ℝ,
    ∀ (hf_rms_window : 0 < rlo), ∀ (hf_rms_window : rlo ≤ rt), ∀ (hf_rms_window : rt ≤ rhi),
    rlo ≤ Real.sqrt (∑ a ∈ P, w a * ({_WIN_V})) → Real.sqrt (∑ a ∈ P, w a * ({_WIN_V})) ≤ rhi →
    ∀ (hf_rms_window : 1 < F * min (rlo / rt) (rt / rhi)),
      Limits.law d0 n (l + 2) {{ω | {_WIN_X} < rt / F ∨ F * rt < {_WIN_X}}}
        ≤ ENNReal.ofReal ((∑ a ∈ P, w a * Rates.uoRead (Programs.ResNet.initσ (s * Real.sqrt (Ops.meanSquare d0 (x a))) σw 0 L)
              (Programs.ResNet.initφ act c L) (fun k => if 1 ≤ k ∧ k ≤ L then La else 0)
              (fun _ j => Programs.ResNet.cf c j) (l + 2) (fun j => if (j : ℕ) = l + 1 then 1 else 0) ^ 2)
            / (n * (rlo * (1 - 1 / (F * min (rlo / rt) (rt / rhi)))) ^ 2))
""",
)

MSE_WINDOW_INTERVAL = Claim(
    name="mse_window_interval",
    used_by=("min_width (`_Chain._width`: the mean-square window of a chain certificate (`mlp_init_rate`, "
             "`mlp_init_rate_homogeneous`, `first_layer_rate`) around the engine's prediction q_t, the limit lying "
             "anywhere in the enclosure [q_lo, q_hi] of its kernel recursion)"),
    statement=("Mean-square scale of rms_window (2): X a.e. measurable, the true limit x and the reported value r_t in "
               "[r_lo, r_hi] (r_lo > 0), F'² = F² min(r_lo/r_t, r_t/r_hi) > 1 and E (X − x)² <= M/n give P(X < r_t/F² "
               "or X > F² r_t) <= M / (n (r_lo (1 − 1/F'²))²). F is the ratio on the RMS: the window is [r_t/F², "
               "F² r_t] on the mean square."),
    terms=(),
    lean_identity=f"""
∀ {{Ω : Type*}} [MeasurableSpace Ω] (μ : Measure Ω) (X : Ω → ℝ), ∀ (hr_measurable : AEMeasurable X μ),
  ∀ (rlo rhi rt x F M : ℝ) (n : ℕ),
    ∀ (hf_mse_window : 0 < rlo), ∀ (hf_mse_window : rlo ≤ rt), ∀ (hf_mse_window : rt ≤ rhi), rlo ≤ x → x ≤ rhi →
    ∀ (hf_mse_window : 1 < F ^ 2 * min (rlo / rt) (rt / rhi)), {_UNIT_WINDOW} →
    μ {{ω | X ω < rt / F ^ 2 ∨ F ^ 2 * rt < X ω}}
      ≤ ENNReal.ofReal (M / (n * (rlo * (1 - 1 / (F ^ 2 * min (rlo / rt) (rt / rhi)))) ^ 2))
""",
)

# ---- homogeneous chains: `Rates.homSq` / `homConst` / `homMs` as expressions ----------------------------------------
G1, KAPPA, SQ, CONST = (theta(name) for name in ("g1", "kappa", "sq", "const"))
HOM_SQ_STEP = _mul(_pow(SIGMA, 4), _add(_pow(G1, 2), _div(KAPPA, WIDTH)), SQ)
HOM_CONST_STEP = _mul(_pow(SIGMA, 4), _add(_mul(KAPPA, SQ), _mul(_pow(G1, 2), CONST)))
HOM_MS = _mul(_pow(SIGMA, 4), _add(_mul(lit(2), SQ), CONST))
HOM_VARIANCE = _add(theta("fourth"), ("neg", _pow(G1, 2)))
_HOM_LEAN = {"sigma": "σ", "g1": "Rates.homG φ", "kappa": "Rates.homKappa φ", "width": "n",
             "sq": "Rates.homSq σ φ q0 n l", "const": "Rates.homConst σ φ q0 n l",
             "fourth": "Limits.gaussAvg (fun z => φ z ^ 4) 1"}


class HomConstants(NamedTuple):
    ms: list[Interval]      # enclosures of Rates.homMs at each layer


def _hom_constants(_constants, *, sigma, gain, fourth, q0, width, depth: int) -> HomConstants:
    """Enclosures of `Rates.homMs` at layers 0..depth-1, from the expressions the generated Lean states: ``sigma``,
    ``gain`` (G(1) = E φ(Z)²), ``fourth`` (E φ(Z)⁴), ``q0`` (the mean square of the input, `Ops.meanSquare d0 x`) and
    ``width`` are numbers or (lo, hi) pairs."""
    g1 = _interval(gain)
    kappa = claim_enclosure(HOM_VARIANCE, {"fourth": _interval(fourth), "g1": g1})
    kappa = (max(kappa[0], Fraction(0)), kappa[1])
    q0 = _interval(q0)
    point = {"sigma": _interval(sigma), "g1": g1, "kappa": kappa, "width": _interval(width)}
    sq = claim_enclosure(_pow(theta("q0"), 2), {"q0": q0})
    const, ms = (Fraction(0), Fraction(0)), []
    for _ in range(depth):
        point = {**point, "sq": sq, "const": const}
        ms.append(claim_enclosure(HOM_MS, point))
        const = claim_enclosure(HOM_CONST_STEP, point)
        sq = claim_enclosure(HOM_SQ_STEP, point)
    return HomConstants(ms)


MLP_INIT_RATE_HOMOGENEOUS = Claim(
    name="mlp_init_rate_homogeneous",
    bounds=Bounds.UPPER,
    terms_kind="bound",
    used_by=("min_width (`_homogeneous_ms`, `_certificates`, `_approximations`: the width of a plain chain `linear`, "
             "`act`, ... whose `act` declares `Activation.homogeneity_claim`; linear, not geometric, growth in depth)"),
    statement=(
        "Setting of mlp_init_rate (`Limits.pre`, `Limits.law`; any d0, x, σ, l, n >= 1) for φ positively homogeneous, "
        "φ(c y) = c φ(y) for c >= 0 (relu, leaky relu, id; Lipschitz follows and is not assumed). With G(1) = E φ(Z)² "
        "(`Rates.homG`), κ = Var φ(Z)² (`homKappa`), S_0 = q0², S_(l+1) = σ⁴ (G(1)² + κ/n) S_l (`homSq`: E ms(a^l)² "
        "<= S_l at q0 = ms x), C_0 = 0, C_(l+1) = σ⁴ (κ S_l + G(1)² C_l) (`homConst`, C_l/n bounds E (ms(a^l) − "
        "P_l)²): E (ms(h^(l+1)) − q_l)² <= σ⁴ (2 S_l + C_l) / n (`homMs`). Homogeneity gives the exact conditional "
        "variance κ V² and gain G(V) = G(1) V, so the recursion has the true gain σ² G(1) (1 for relu at σ² = 2: C_l "
        "→ 5 l q0² as n → ∞ there) where mlp_init_rate has σ⁴ L⁴ per layer. `homMs` is decreasing in n (n <= m: "
        "homMs(m) <= homMs(n)), so a width certified at n holds at every larger width."),
    terms=(),
    lean_identity=f"""
(∀ (σ : ℝ) (φ : ℝ → ℝ) (q0 : ℝ) (n : ℕ),
  Rates.homSq σ φ q0 n 0 = q0 ^ 2 ∧
  (∀ l : ℕ, Rates.homSq σ φ q0 n (l + 1) = {render_lean(HOM_SQ_STEP, _HOM_LEAN)}) ∧
  Rates.homConst σ φ q0 n 0 = 0 ∧
  (∀ l : ℕ, Rates.homConst σ φ q0 n (l + 1) = {render_lean(HOM_CONST_STEP, _HOM_LEAN)}) ∧
  (∀ l : ℕ, Rates.homMs σ φ q0 n l = {render_lean(HOM_MS, _HOM_LEAN)})) ∧
(∀ φ : ℝ → ℝ, Rates.homG φ = Limits.gaussAvg (fun z => φ z ^ 2) 1 ∧
  Rates.homKappa φ = {render_lean(HOM_VARIANCE, _HOM_LEAN)}) ∧
(∀ (σ : ℝ) (φ : ℝ → ℝ) (q0 : ℝ),
  ∀ (hf_homogeneous_activation : ∀ c y : ℝ, 0 ≤ c → φ (c * y) = c * φ y),
  ∀ n m : ℕ, ∀ (hr_at_least_one_term : 0 < n), ∀ (hd_larger_width : n ≤ m),
    ∀ l : ℕ, Rates.homMs σ φ q0 m l ≤ Rates.homMs σ φ q0 n l) ∧
∀ (d0 : ℕ) (x : Fin d0 → ℝ) (σ : ℝ) (φ : ℝ → ℝ),
  ∀ (hf_homogeneous_activation : ∀ c y : ℝ, 0 ≤ c → φ (c * y) = c * φ y),
  ∀ l n : ℕ, ∀ (hr_at_least_one_term : 0 < n),
    ∫⁻ z, ENNReal.ofReal ((Ops.meanSquare n (Limits.pre d0 n σ φ x l z)
        - Limits.kernel σ φ (Ops.meanSquare d0 x) l) ^ 2) ∂(Limits.law d0 n (l + 1))
      ≤ ENNReal.ofReal (Rates.homMs σ φ (Ops.meanSquare d0 x) n l / n)
""",
    evaluator=_hom_constants,
)

FIRST_LAYER_MS = _mul(lit(2), _pow(KERNEL, 2))                   # 2 q_0²
_FIRST_LEAN = {"kernel": "Limits.kernel σ φ (Ops.meanSquare d0 x) 0"}


class FirstLayerConstants(NamedTuple):
    ms: list[Interval]      # enclosure of M = 2 q_0² at layer 0


def _first_layer_constants(_constants, *, kernel) -> FirstLayerConstants:
    """The enclosure of 2 q_0², q_0 = `Limits.kernel` at layer 0 (a number or a (lo, hi) pair)."""
    return FirstLayerConstants([claim_enclosure(FIRST_LAYER_MS, {"kernel": _interval(kernel)})])


FIRST_LAYER_RATE = Claim(
    name="first_layer_rate",
    bounds=Bounds.UPPER,
    terms_kind="bound",
    used_by=("min_width (`_first_layer_ms`, `_certificates`: the width of a matrix on a graph input, with no "
             "nonlinearity upstream; its constant does not involve φ and is sharper than mlp_init_rate's 4 q_0²)"),
    statement=("First layer of the MLP of mlp_init_rate, any φ (`Limits.pre … 0` does not depend on φ; any d0, x, σ, "
               "n >= 1): with q_0 = `Limits.kernel` at layer 0 = σ² ms(x), E (ms(h^1) − q_0)² <= 2 q_0² / n (the "
               "exact χ² variance: h^1 is iid N(0, q_0) per coordinate)."),
    terms=(),
    lean_identity=f"""
∀ (d0 : ℕ) (x : Fin d0 → ℝ) (σ : ℝ) (φ : ℝ → ℝ) (n : ℕ), ∀ (hr_at_least_one_term : 0 < n),
  ∫⁻ z, ENNReal.ofReal ((Ops.meanSquare n (Limits.pre d0 n σ φ x 0 z)
      - Limits.kernel σ φ (Ops.meanSquare d0 x) 0) ^ 2) ∂(Limits.law d0 n 1)
    ≤ ENNReal.ofReal ({render_lean(FIRST_LAYER_MS, _FIRST_LEAN)} / n)
""",
    evaluator=_first_layer_constants,
)

CLAIMS: tuple[Claim, ...] = (MLP_INIT_RATE, MLP_PAIR_RATE, USED_ONCE_INIT_RATE, RESIDUAL_INIT_RATE,
                             MLP_INIT_RATE_HOMOGENEOUS, FIRST_LAYER_RATE, GAUSS_ITER_WSUM, EMBED_LAW, RMS_WINDOW,
                             RESIDUAL_INIT_WINDOW, MSE_WINDOW_INTERVAL)

# further Lean theorems (the lemmas the claim is built from) whose axioms the tests check
EXTRA_THEOREMS: tuple[str, ...] = (
    "Rates.pi_avg_sq_dev", "Rates.fourth_le", "Rates.gauss_sq_diff", "Rates.gauss_sq_lip", "Rates.var_lip_le",
    "Rates.gauss_lip_sq", "Rates.layer_mse", "Rates.post_mse", "Rates.pre_ms_mse", "Rates.pre_test_mse",
    "Rates.gaussAvg_sq_pos", "Rates.pre_eq_zero", "Rates.postConst_le_one",
    "Rates.lintegral_abs_le_sqrt", "Rates.pre_ms_l1", "Rates.pre_test_l1",
    "Rates.pair_orthonormal", "Rates.map_pair", "Rates.chol_perturb", "Rates.gauss2_sq_diff", "Rates.var_lip_chol",
    "Rates.pair_inner", "Rates.entry_bound", "Rates.test_bound", "Rates.cross_bound", "Rates.post_pair_mse",
    "Rates.pair_cross_mse", "Rates.pair_test_mse", "Rates.pair_cross_l1", "Rates.pair_test_l1",
    "Rates.two_le_of_nondeg", "Rates.postConst_antitone", "Rates.homMs_antitone",
    "Rates.gauss2_moments",
    "Rates.measurable_pre", "Rates.measurable_ms_pre", "Rates.measurable_rms_gvars", "Rates.measurable_rms_input",
)

# the claims, exported by name from `tensor_engine.claims`
__all__ = claim_exports(globals())

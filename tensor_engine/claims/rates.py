"""Quantitative rates for infinite-width limits at init (O(1/n) mean-square, O(n^-1/2) L¹ convergence), round 3.

Claims: `mlp_init_rate` (one input) and `mlp_pair_rate` (two inputs through the same weights). Lean: statements
generated into `formal/TensorEngine/Generated/Rates.lean`; proofs assembled in `formal/TensorEngine/Proofs/Rates.lean`
from `formal/TensorEngine/Proofs/Rates/`:
  * `Defs.lean` / `PairDefs.lean`: the explicit constants (`Rates.postConst`, `msConst`, `testConst`; `Rates.Cov2`,
    `chol`, `gauss2`, `kernel2`, `cholGain`, `pairConst`, `crossConst`, `pairTestConst`) the statements name;
  * `Gaussian.lean`: one-variance Gaussian bounds (Lipschitz functions, exact mean-square error of an iid average,
    fourth moment, Lipschitz dependence of Gaussian averages on √v);
  * `MLP.lean`: one layer given the previous ones, the induction over depth, the degenerate case q_l = 0;
  * `L1.lean`: Jensen for lower integrals, the L¹ rates;
  * `Ortho.lean`: the law of a pair of rows (Gram–Schmidt and rotation invariance of the standard Gaussian);
  * `Chol.lean`: Cholesky perturbation with only the limit in denominators;
  * `Gauss2.lean`: Gaussian pair averages for Lipschitz test functions of a pair;
  * `PairLayer.lean`: one layer for a pair of inputs (row averages, the cross term by polarization);
  * `Pair.lean`: the induction over depth for the pair kernel and the claim's consequences.

The claims quantify `mlp_gaussian_process_limit` (tensor_engine/claims/limits.py, same MLP objects): the hidden
activations' Gram data is width-independent up to an O(n^-1/2) fluctuation with an explicit constant. No rule
computes from them; they validate reading a hidden layer's scale as a deterministic constant at finite width.
`mlp_init_rate`'s constants are single-sourced: the Lean statement renders the expressions `POST_STEP` / `MS_CONST`,
which the claim's evaluator encloses in exact arithmetic (`min_width` reads it).
"""
from __future__ import annotations

from fractions import Fraction
from functools import reduce
from typing import NamedTuple, Sequence

from .coefficient_certificates import Expr, claim_enclosure, lit, render_lean, theta
from .core import Claim, claim_exports

AREA = "Rates"
LEAN_IMPORTS: tuple[str, ...] = ("TensorEngine.Proofs.Rates.Defs", "TensorEngine.Proofs.Rates.PairDefs")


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
    used_by=("min_width (`min_widths`: the width from which a layer's predicted RMS holds, from msConst) and "
             "validation (tests/test_claims_rates.py): the finite-width fluctuation of a hidden layer's mean square "
             "around the Gaussian-process kernel q_l at init is O(n^-1/2), with an explicit constant; quantifies "
             "mlp_gaussian_process_limit, behind reading init activation scales as width-independent constants"),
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
  (0 ≤ L → 0 < n → ∀ l : ℕ, 0 ≤ Rates.postConst σ φ L q0 n l
      ∧ Rates.postConst σ φ L q0 n l ≤ Rates.postConst σ φ L q0 1 l
      ∧ ∀ m : ℕ, n ≤ m → Rates.postConst σ φ L q0 m l ≤ Rates.postConst σ φ L q0 n l)) ∧
∀ (d0 : ℕ) (x : Fin d0 → ℝ) (σ : ℝ) (φ : ℝ → ℝ) (L : ℝ), (∀ y y', |φ y - φ y'| ≤ L * |y - y'|) →
  ∀ (l n : ℕ), 0 < n →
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
               "at layer 3, tanh / sigmoid / sin, 300 seeds). NOT covered: more than two inputs, unbounded φ, non-Gaussian "
               "weights, biases, degenerate limit kernels. No exponent reading."),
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

CLAIMS: tuple[Claim, ...] = (MLP_INIT_RATE, MLP_PAIR_RATE)

# further Lean theorems (the lemmas the claim is built from) whose axioms the tests check
EXTRA_THEOREMS: tuple[str, ...] = (
    "Rates.pi_avg_sq_dev", "Rates.fourth_le", "Rates.gauss_sq_diff", "Rates.gauss_sq_lip", "Rates.var_lip_le",
    "Rates.gauss_lip_sq", "Rates.layer_mse", "Rates.post_mse", "Rates.pre_ms_mse", "Rates.pre_test_mse",
    "Rates.gaussAvg_sq_pos", "Rates.pre_eq_zero", "Rates.postConst_le_one",
    "Rates.lintegral_abs_le_sqrt", "Rates.pre_ms_l1", "Rates.pre_test_l1",
    "Rates.pair_orthonormal", "Rates.map_pair", "Rates.chol_perturb", "Rates.gauss2_sq_diff", "Rates.var_lip_chol",
    "Rates.pair_inner", "Rates.entry_bound", "Rates.test_bound", "Rates.cross_bound", "Rates.post_pair_mse",
    "Rates.pair_cross_mse", "Rates.pair_test_mse", "Rates.pair_cross_l1", "Rates.pair_test_l1",
    "Rates.two_le_of_nondeg", "Rates.postConst_antitone",
    "Rates.gauss2_moments",
)

# the claims, exported by name from `tensor_engine.claims`
__all__ = claim_exports(globals())

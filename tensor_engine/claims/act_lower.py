"""Nondegeneracy of activations: Gaussian lower bounds and rational brackets for E[phi(z)^2], E[phi'(z)^2].

The act rules return the input's exponent ([x] forward, [g] backward) as an UPPER bound (`act_bounded_forward`,
`act_backward`: |tanh z| <= |z|, |phi'| <= c). This area proves the matching LOWER bounds (the rules' terms are
attained, with explicit constants), the two-sided rational brackets the coefficient certificates can use as atoms,
and the positivity of the Gaussian-process kernel recursion. Every statement is about the executed activations
(`Ops.tanhAct`, `Ops.silu`, `Ops.sigmoid`, `Ops.relu` and the backward maps `Ops.*Vjp`, `formal/TensorEngine/Ops/
Elementwise.lean`) and Gaussians are Mathlib's `gaussianReal`.

`gaussian_bracket(kind, a, b)` computes, in exact `Fraction` arithmetic, a rational enclosure of the moment
`kind` over every variance v in [a, b] that `bracket_ok` accepts; `bracket_ok` mirrors Lean's
`ActLower.bracketOk` (formal/TensorEngine/Proofs/ActLower/Check.lean) test by test, and `act_gaussian_brackets`
proves every enclosure it accepts. The quadrature constants of `tensor_engine/constants.py` lie inside the
brackets (tests/test_claims_act_lower.py).

Lean: statements generated into `formal/TensorEngine/Generated/ActLower.lean`; proofs in
`formal/TensorEngine/Proofs/ActLower.lean` (helpers in `Proofs/ActLower/{Pointwise,Gaussian,Check,Brackets,
Compose}.lean`)."""
from __future__ import annotations

import math
from fractions import Fraction

from .core import F, Claim, PROBABILITY
from .elementwise import ACT_BACKWARD, ACT_BOUNDED_FORWARD

AREA = "ActLower"
# Lean modules the generated statements import (besides Mathlib and TensorEngine.OpsReal): the executed activations
# over ℝ, the GP kernel recursion (`Limits.kernel`) and the rational bracket checks (`ActLower.bracketOk`)
LEAN_IMPORTS = ("TensorEngine.OpsReal.Elementwise", "TensorEngine.Proofs.Limits.Defs",
                "TensorEngine.Proofs.ActLower.Check")

# ----- forward: E[phi(X)^2] is bounded below ----------------------------------------------------------------------

ACT_TANH_LOWER = Claim(
    name="act_tanh_lower",
    used_by=("ATTAINS (act forward, tanh: the [x] term of `act_bounded_forward` is attained for x <= 0); coefficient "
             "certificates (a tanh forward reading: `act_gaussian_brackets`, moment tanhSq)"),
    statement=("tanh as executed (`Ops.tanhAct`) does not lose its input's scale. (1) Any law (a probability space, "
               "X in L^4, m = E[X^2], M = E[X^4]): m^2 <= (m + M) E[tanh(X)^2], i.e. E[tanh(X)^2] >= m / (1 + kappa m) "
               "with kappa = M / m^2 (the fourth-moment ratio; kappa = 3 for a Gaussian, `gaussian_layer_kurtosis`). "
               "Proof: tanh^2 x >= x^2 / (1 + x^2) (|sinh x| >= |x|), whose quadratic minorant tangent at x^2 = M/m "
               "integrates to exactly that bound (the best bound from m and M alone, attained by a two-point law). "
               "(2) Gaussian z ~ N(0, v): v / (1 + 3v) <= E[tanh(z)^2] <= 1 - 1/sqrt(1 + 2v) (upper: "
               "tanh^2 <= 1 - exp(-z^2) and E exp(-z^2) = 1/sqrt(1 + 2v)), hence (1/4) min(v, 1) <= E[tanh(z)^2] "
               "(<= min(v, 1), `act_gaussian_moments`). Exponent reading: for an input of exponent x <= 0 "
               "(v = N^(2x) <= 1, the rule's BOUNDED_INPUT requirement) the output's mean square is between "
               "(1/4) N^(2x) and N^(2x): the rule's [x] is attained with constant 1/4. For x > 0 tanh saturates "
               "(Theta(1)), which the requirement excludes. The Gaussian statement is about the pre-activation's "
               "law at init (the GP limit, `mlp_limit`); the moment form holds at any finite width given E[X^4]."),
    terms=ACT_BOUNDED_FORWARD.terms,
    constants=(("min_coef", F(1, 4)),),
    lean_identity="(" + PROBABILITY + """ (X : Ω → ℝ), MemLp X 4 →
    (∫ ω, (X ω) ^ 2) ^ 2 ≤ ((∫ ω, (X ω) ^ 2) + ∫ ω, (X ω) ^ 4) * ∫ ω, (Ops.tanhAct (X ω)) ^ 2) ∧
  ∀ (v : NNReal),
    (v : ℝ) / (1 + 3 * v) ≤ ∫ z, (Ops.tanhAct z) ^ 2 ∂(gaussianReal 0 v) ∧
    {k_min_coef} * min (v : ℝ) 1 ≤ ∫ z, (Ops.tanhAct z) ^ 2 ∂(gaussianReal 0 v) ∧
    ∫ z, (Ops.tanhAct z) ^ 2 ∂(gaussianReal 0 v) ≤ 1 - 1 / Real.sqrt (1 + 2 * v)
""",
    lean_scaling="""
∀ (N ξ : ℝ), 1 ≤ N → ξ ≤ 0 →
  {k_min_coef} * (N ^ ({c0_x} * ξ)) ^ 2 ≤ ∫ z, (Ops.tanhAct z) ^ 2 ∂(gaussianReal 0 ((N ^ ξ) ^ 2).toNNReal) ∧
    ∫ z, (Ops.tanhAct z) ^ 2 ∂(gaussianReal 0 ((N ^ ξ) ^ 2).toNNReal) ≤ (N ^ ξ) ^ 2
""",
)

ACT_SILU_LOWER = Claim(
    name="act_silu_lower",
    used_by=("ATTAINS (act forward, silu: the [x] term of `act_bounded_forward` is attained, at every input scale "
             "for a symmetric input); coefficient certificates (`act_gaussian_brackets`, moment siluSq)"),
    statement=("SiLU as executed (`Ops.silu`: x sigma(x)). (1) Gaussian z ~ N(0, v), every v >= 0: "
               "v/4 <= E[silu(z)^2] <= v/2, exactly from the symmetry of the law: silu(z)^2 + silu(-z)^2 = "
               "z^2 (s^2 + (1 - s)^2), s = sigma(z), and 1/2 <= s^2 + (1 - s)^2 <= 1. (2) Any law (X in L^4) and any "
               "R > 0: (E[X^2] - E[X^4]/R^2) / (1 + e^R)^2 <= E[silu(X)^2] (|silu x| >= |x| / (1 + e^|x|); the "
               "minorant x^2 - x^4/R^2 is negative for |x| > R), informative when E[X^4] < R^2 E[X^2], e.g. "
               "kappa E[X^2] < R^2. Exponent reading: for a Gaussian (symmetric) input of ANY exponent x the output's "
               "mean square is between N^(2x)/4 and N^(2x)/2, so the rule's [x] is attained with constant 1/4 and "
               "is also exact up to 2 for x > 0 (finding: unlike tanh, silu's forward scale does not need the "
               "BOUNDED_INPUT requirement; a large symmetric input behaves like relu)."),
    terms=ACT_BOUNDED_FORWARD.terms,
    constants=(("lower_coef", F(1, 4)), ("upper_coef", F(1, 2))),
    lean_identity="""(∀ (v : NNReal),
    {k_lower_coef} * (v : ℝ) ≤ ∫ z, (Ops.silu z) ^ 2 ∂(gaussianReal 0 v) ∧
      ∫ z, (Ops.silu z) ^ 2 ∂(gaussianReal 0 v) ≤ {k_upper_coef} * (v : ℝ)) ∧
  """ + PROBABILITY + """ (X : Ω → ℝ) (R : ℝ), MemLp X 4 → 0 < R →
    ((∫ ω, (X ω) ^ 2) - (∫ ω, (X ω) ^ 4) / R ^ 2) / (1 + Real.exp R) ^ 2 ≤ ∫ ω, (Ops.silu (X ω)) ^ 2
""",
    lean_scaling="""
∀ (N ξ : ℝ), 0 < N →
  {k_lower_coef} * (N ^ ({c0_x} * ξ)) ^ 2 ≤ ∫ z, (Ops.silu z) ^ 2 ∂(gaussianReal 0 ((N ^ ξ) ^ 2).toNNReal) ∧
    ∫ z, (Ops.silu z) ^ 2 ∂(gaussianReal 0 ((N ^ ξ) ^ 2).toNNReal) ≤ {k_upper_coef} * (N ^ ξ) ^ 2
""",
)

# ----- backward: E[phi'(X)^2] is bounded below ---------------------------------------------------------------------

ACT_BACKWARD_LOWER = Claim(
    name="act_backward_lower",
    used_by=("ATTAINS (act backward, relu / tanh / sigmoid / silu: the [g] term of `act_backward` is attained); "
             "coefficient certificates (the gradient readings through tanh / sigmoid / silu: "
             "`act_gaussian_brackets`, moments ...D)"),
    statement=("The backward maps as executed (`Ops.reluVjp`, `Ops.tanhVjp`, `Ops.sigmoidVjp`, `Ops.siluVjp`) are "
               "dy * phi'(x), so (1) for an incoming gradient G independent of the pre-activation X (both "
               "measurable; at init: gradient independence), E[vjp(G, X)^2] = E[G^2] E[phi'(X)^2] exactly, and the "
               "constant E[phi'(X)^2] is bounded below: (2) Gaussian z ~ N(0, v): E[relu'(z)^2] = P(z > 0) = 1/2 "
               "(v != 0; torch's relu'(0) = 0 is a null event), E[tanh'(z)^2] = E[sech^4 z] >= 1/sqrt(1 + 4v) "
               "(sech^2 >= exp(-z^2), E exp(-2z^2) = 1/sqrt(1 + 4v)), E[sigmoid'(z)^2] = E[sech^4(z/2)]/16 >= "
               "1/(16 sqrt(1 + v)), E[silu'(z)^2] >= 1/8 (silu'(z)^2 + silu'(-z)^2 >= 1/4: silu' >= sigma >= 1/2 on "
               "z >= 0); (3) any law in L^2 (no symmetry): E[tanh'(X)^2] >= exp(-2 E[X^2]) and E[sigmoid'(X)^2] >= "
               "exp(-E[X^2]/2)/16 (the tangent line of exp). Exponent reading: with E[G^2] = N^(2 gamma) and "
               "v = N^(2 xi), xi <= 0: E[vjp^2] >= c N^(2 gamma) with c = 1/2 (relu), 1/3 (tanh: 1/sqrt(5) >= 1/3), "
               "1/32 (sigmoid: 1/(16 sqrt 2) >= 1/32), 1/8 (silu): the rule's [g] is attained (relu and silu at "
               "every input scale; tanh and sigmoid lose a factor ~ N^(-xi) for xi > 0, saturation)."),
    terms=ACT_BACKWARD.terms,
    constants=(("relu_moment", F(1, 2)), ("tanh_coef", F(1, 3)), ("sigmoid_coef", F(1, 32)),
               ("silu_coef", F(1, 8))),
    lean_identity="(" + PROBABILITY + """ (G X : Ω → ℝ), Measurable G → Measurable X → IndepFun G X →
    ∫ ω, (Ops.reluVjp (G ω) (X ω)) ^ 2 = (∫ ω, (G ω) ^ 2) * ∫ ω, (Ops.reluVjp 1 (X ω)) ^ 2 ∧
    ∫ ω, (Ops.tanhVjp (G ω) (X ω)) ^ 2 = (∫ ω, (G ω) ^ 2) * ∫ ω, (Ops.tanhVjp 1 (X ω)) ^ 2 ∧
    ∫ ω, (Ops.sigmoidVjp (G ω) (X ω)) ^ 2 = (∫ ω, (G ω) ^ 2) * ∫ ω, (Ops.sigmoidVjp 1 (X ω)) ^ 2 ∧
    ∫ ω, (Ops.siluVjp (G ω) (X ω)) ^ 2 = (∫ ω, (G ω) ^ 2) * ∫ ω, (Ops.siluVjp 1 (X ω)) ^ 2) ∧
  (∀ v : NNReal, v ≠ 0 → ∫ z, (Ops.reluVjp 1 z) ^ 2 ∂(gaussianReal 0 v) = {k_relu_moment}) ∧
  (∀ v : NNReal, 1 / Real.sqrt (1 + 4 * v) ≤ ∫ z, (Ops.tanhVjp 1 z) ^ 2 ∂(gaussianReal 0 v)) ∧
  (∀ v : NNReal, 1 / (16 * Real.sqrt (1 + v)) ≤ ∫ z, (Ops.sigmoidVjp 1 z) ^ 2 ∂(gaussianReal 0 v)) ∧
  (∀ v : NNReal, {k_silu_coef} ≤ ∫ z, (Ops.siluVjp 1 z) ^ 2 ∂(gaussianReal 0 v)) ∧
  """ + PROBABILITY + """ (X : Ω → ℝ), MemLp X 2 →
    Real.exp (-(2 * ∫ ω, (X ω) ^ 2)) ≤ ∫ ω, (Ops.tanhVjp 1 (X ω)) ^ 2 ∧
    Real.exp (-((∫ ω, (X ω) ^ 2) / 2)) / 16 ≤ ∫ ω, (Ops.sigmoidVjp 1 (X ω)) ^ 2
""",
    lean_scaling="""
∀ (N γ ξ : ℝ), 1 ≤ N → ξ ≤ 0 →
  {k_relu_moment} * (N ^ ({c0_g} * γ)) ^ 2
      ≤ (N ^ γ) ^ 2 * ∫ z, (Ops.reluVjp 1 z) ^ 2 ∂(gaussianReal 0 ((N ^ ξ) ^ 2).toNNReal) ∧
    {k_tanh_coef} * (N ^ ({c0_g} * γ)) ^ 2
      ≤ (N ^ γ) ^ 2 * ∫ z, (Ops.tanhVjp 1 z) ^ 2 ∂(gaussianReal 0 ((N ^ ξ) ^ 2).toNNReal) ∧
    {k_sigmoid_coef} * (N ^ ({c0_g} * γ)) ^ 2
      ≤ (N ^ γ) ^ 2 * ∫ z, (Ops.sigmoidVjp 1 z) ^ 2 ∂(gaussianReal 0 ((N ^ ξ) ^ 2).toNNReal) ∧
    {k_silu_coef} * (N ^ ({c0_g} * γ)) ^ 2
      ≤ (N ^ γ) ^ 2 * ∫ z, (Ops.siluVjp 1 z) ^ 2 ∂(gaussianReal 0 ((N ^ ξ) ^ 2).toNNReal)
""",
)

# ----- rational brackets (coefficient-checker atoms) ---------------------------------------------------------------

ACT_GAUSSIAN_BRACKETS = Claim(
    name="act_gaussian_brackets",
    used_by=("coefficient certificates (atoms for E phi(sqrt(q) Z)^2 and E phi'(sqrt(q) Z)^2 over a box of q: "
             "`act_lower.gaussian_bracket` computes the enclosure, `ActLower.bracketOk` checks it); "
             "tests/test_claims_act_lower.py (the quadrature constants of constants.py lie inside)"),
    statement=("Two-sided rational brackets for the Gaussian moments of the executed activations, valid over a box "
               "of variances: if the rational test `ActLower.bracketOk k a b lo hi` passes (Proofs/ActLower/Check.lean, "
               "exact Rat arithmetic, no irrational number computed) then lo <= m_k(v) <= hi for EVERY real v in "
               "[a, b], where m_k(v) is E[phi(z)^2] (tanhSq, siluSq, sigmoidSq) or E[phi'(z)^2] (reluD, tanhD, "
               "sigmoidD, siluD) for z ~ N(0, v). The closed-form bounds behind the tests (each monotone in v, "
               "checked at the weaker box end; square roots checked by squaring): tanh^2 in [v/(1+3v), "
               "1 - 1/sqrt(1+2v)]; silu^2 in [v/4, v/2]; sigmoid^2 in [1/4 + v/(4(4+3v)), 1/2 - 1/(4 sqrt(1+v/2))]; "
               "relu'^2 = 1/2 (v > 0); tanh'^2 in [1/sqrt(1+4v), (1+2v)/(1+3v)]; sigmoid'^2 in [1/(16 sqrt(1+v)), "
               "(2+v)/(8(4+3v))]; silu'^2 in [1/8, 9/4]. At v = 1 (quadrature in brackets): tanh^2 0.394 in "
               "[0.25, 0.423]; silu^2 0.356 in [0.25, 0.5]; sigmoid^2 0.293 in [0.286, 0.296]; tanh'^2 0.464 in "
               "[0.447, 0.75]; sigmoid'^2 0.0448 in [0.0442, 0.0536]; silu'^2 0.380 in [0.125, 2.25]. The "
               "brackets are crude where the theory is (silu', the tanh lower bound: only the second and fourth "
               "moments enter), never fitted. No exponent reading."),
    terms=(),
    lean_identity="""
∀ (a b lo hi : ℚ) (v : ℝ), (a : ℝ) ≤ v → v ≤ b →
  (ActLower.bracketOk .tanhSq a b lo hi = true →
    (lo : ℝ) ≤ ∫ z, (Ops.tanhAct z) ^ 2 ∂(gaussianReal 0 v.toNNReal) ∧
      ∫ z, (Ops.tanhAct z) ^ 2 ∂(gaussianReal 0 v.toNNReal) ≤ hi) ∧
  (ActLower.bracketOk .siluSq a b lo hi = true →
    (lo : ℝ) ≤ ∫ z, (Ops.silu z) ^ 2 ∂(gaussianReal 0 v.toNNReal) ∧
      ∫ z, (Ops.silu z) ^ 2 ∂(gaussianReal 0 v.toNNReal) ≤ hi) ∧
  (ActLower.bracketOk .sigmoidSq a b lo hi = true →
    (lo : ℝ) ≤ ∫ z, (Ops.sigmoid z) ^ 2 ∂(gaussianReal 0 v.toNNReal) ∧
      ∫ z, (Ops.sigmoid z) ^ 2 ∂(gaussianReal 0 v.toNNReal) ≤ hi) ∧
  (ActLower.bracketOk .reluD a b lo hi = true →
    (lo : ℝ) ≤ ∫ z, (Ops.reluVjp 1 z) ^ 2 ∂(gaussianReal 0 v.toNNReal) ∧
      ∫ z, (Ops.reluVjp 1 z) ^ 2 ∂(gaussianReal 0 v.toNNReal) ≤ hi) ∧
  (ActLower.bracketOk .tanhD a b lo hi = true →
    (lo : ℝ) ≤ ∫ z, (Ops.tanhVjp 1 z) ^ 2 ∂(gaussianReal 0 v.toNNReal) ∧
      ∫ z, (Ops.tanhVjp 1 z) ^ 2 ∂(gaussianReal 0 v.toNNReal) ≤ hi) ∧
  (ActLower.bracketOk .sigmoidD a b lo hi = true →
    (lo : ℝ) ≤ ∫ z, (Ops.sigmoidVjp 1 z) ^ 2 ∂(gaussianReal 0 v.toNNReal) ∧
      ∫ z, (Ops.sigmoidVjp 1 z) ^ 2 ∂(gaussianReal 0 v.toNNReal) ≤ hi) ∧
  (ActLower.bracketOk .siluD a b lo hi = true →
    (lo : ℝ) ≤ ∫ z, (Ops.siluVjp 1 z) ^ 2 ∂(gaussianReal 0 v.toNNReal) ∧
      ∫ z, (Ops.siluVjp 1 z) ^ 2 ∂(gaussianReal 0 v.toNNReal) ≤ hi)
""",
)

# ----- the Gaussian-process kernel stays positive -----------------------------------------------------------------

ACT_KERNEL_POS = Claim(
    name="act_kernel_pos",
    used_by=("Limits (`mlp_limit` / `mlp_second_moment`: the kernel q_l is positive at every depth, so the GP limit's "
             "pre-activations never degenerate to 0); nondegeneracy of init-forward witness paths through activations"),
    statement=("The Gaussian-process kernel recursion `Limits.kernel` (q_0 = sigma^2 q0, q_{l+1} = sigma^2 "
               "E phi(sqrt(q_l) Z)^2, the variance of layer l+1's pre-activations in the width limit, `mlp_limit`) "
               "is positive at every depth l, for sigma != 0, q0 > 0 and any continuous phi with polynomial growth "
               "(|phi y| <= C (1 + |y|^p)) that is not identically zero: phi^2 is positive on a nonempty open set, "
               "which N(0, q) charges for q > 0 (Mathlib: Lebesgue measure is absolutely continuous w.r.t. "
               "`gaussianReal`), and integrable by the growth bound. In particular for the executed activations "
               "relu, tanh, sigmoid and silu. Positivity only: the constants are the brackets above. "
               "No exponent reading."),
    terms=(),
    lean_identity="""
(∀ (σ q0 : ℝ) (φ : ℝ → ℝ) (C : ℝ) (p : ℕ), σ ≠ 0 → 0 < q0 → Continuous φ →
    (∀ y, |φ y| ≤ C * (1 + |y| ^ p)) → (∃ z, φ z ≠ 0) → ∀ l, 0 < Limits.kernel σ φ q0 l) ∧
  ∀ (σ q0 : ℝ), σ ≠ 0 → 0 < q0 → ∀ l,
    0 < Limits.kernel σ Ops.relu q0 l ∧ 0 < Limits.kernel σ Ops.tanhAct q0 l ∧
      0 < Limits.kernel σ Ops.sigmoid q0 l ∧ 0 < Limits.kernel σ Ops.silu q0 l
""",
)

CLAIMS: tuple[Claim, ...] = (ACT_TANH_LOWER, ACT_SILU_LOWER, ACT_BACKWARD_LOWER, ACT_GAUSSIAN_BRACKETS,
                             ACT_KERNEL_POS)

# further Lean theorems whose axioms the tests check: the closed-form brackets, the moment-only lower bounds, the
# enclosure soundness in the form a coefficient-checker atom needs, and the independence factorisation
EXTRA_THEOREMS: tuple[str, ...] = (
    "ActLower.tanh_sq_lower_moments", "ActLower.silu_sq_lower_moments", "ActLower.tanhVjp_sq_lower_moments",
    "ActLower.sigmoidVjp_sq_lower_moments", "ActLower.gauss_tanh_sq_lower", "ActLower.gauss_tanh_sq_upper",
    "ActLower.gauss_silu_sq", "ActLower.gauss_sigmoid_sq", "ActLower.gauss_reluVjp_sq", "ActLower.gauss_tanhVjp_sq",
    "ActLower.gauss_sigmoidVjp_sq", "ActLower.gauss_siluVjp_sq", "ActLower.integral_exp_neg_mul_sq",
    "ActLower.bracketOk_sound", "ActLower.vjp_sq_indep", "ActLower.kernel_pos")

# ======================================================================================================================
# Rational brackets (exact Fraction arithmetic). `bracket_ok` is Lean's `ActLower.bracketOk`, test by test;
# `gaussian_bracket` computes an enclosure it accepts (rounded outward to `digits` decimals).

# moment kind -> Lean constructor of `ActLower.Moment`
LEAN_MOMENT = {"tanh_sq": "tanhSq", "silu_sq": "siluSq", "sigmoid_sq": "sigmoidSq", "relu_d": "reluD",
               "tanh_d": "tanhD", "sigmoid_d": "sigmoidD", "silu_d": "siluD"}
# activation -> (forward moment, derivative moment)
MOMENTS = {"tanh": ("tanh_sq", "tanh_d"), "silu": ("silu_sq", "silu_d"), "sigmoid": ("sigmoid_sq", "sigmoid_d"),
           "relu": (None, "relu_d")}


def bracket_ok(kind: str, a, b, lo, hi) -> bool:
    """Mirror of Lean's `ActLower.bracketOk`: lo <= m_kind(v) <= hi for every variance v in [a, b]."""
    a, b, lo, hi = (Fraction(t) for t in (a, b, lo, hi))
    box = 0 <= a <= b
    if kind == "tanh_sq":
        return box and lo * (1 + 3 * a) <= a and (1 <= hi or (1 - hi) * (1 - hi) * (1 + 2 * b) <= 1)
    if kind == "silu_sq":
        return box and 4 * lo <= a and b <= 2 * hi
    if kind == "sigmoid_sq":
        return (box and (4 * lo - 1) * (4 + 3 * a) <= a
                and (1 <= 2 * hi or 2 * ((1 - 2 * hi) * (1 - 2 * hi)) * (2 + b) <= 1))
    if kind == "relu_d":
        return 0 < a <= b and 2 * lo <= 1 and 1 <= 2 * hi
    if kind == "tanh_d":
        return box and (lo <= 0 or lo * lo * (1 + 4 * b) <= 1) and 1 + 2 * a <= hi * (1 + 3 * a)
    if kind == "sigmoid_d":
        return box and (lo <= 0 or 256 * (lo * lo) * (1 + b) <= 1) and 2 + a <= hi * (8 * (4 + 3 * a))
    if kind == "silu_d":
        return box and 8 * lo <= 1 and 9 <= 4 * hi
    raise ValueError(f"unknown moment {kind!r}")


def _down(q: Fraction, digits: int) -> Fraction:
    scale = 10 ** digits
    return Fraction(math.floor(q * scale), scale)


def _up(q: Fraction, digits: int) -> Fraction:
    scale = 10 ** digits
    return Fraction(math.ceil(q * scale), scale)


def _inv_sqrt_down(c: Fraction, x: Fraction, digits: int) -> Fraction:
    """The largest n / 10^digits with c (n / 10^digits)^2 x <= 1, i.e. a rational <= 1/sqrt(c x) (c, x > 0)."""
    scale = 10 ** digits
    n = math.isqrt(math.floor(Fraction(scale * scale) / (c * x)))
    return Fraction(n, scale)


def gaussian_bracket(kind: str, a, b=None, digits: int = 6) -> tuple[Fraction, Fraction]:
    """A rational enclosure (lo, hi) of the moment ``kind`` over every variance in [a, b] (b = a by default) that
    `bracket_ok` (and Lean's `ActLower.bracketOk`) accepts; bounds rounded outward to ``digits`` decimals."""
    a = Fraction(a)
    b = a if b is None else Fraction(b)
    if not 0 <= a <= b:
        raise ValueError(f"bad variance box [{a}, {b}]")
    if kind == "tanh_sq":
        lo, hi = _down(a / (1 + 3 * a), digits), 1 - _inv_sqrt_down(Fraction(1), 1 + 2 * b, digits)
    elif kind == "silu_sq":
        lo, hi = _down(a / 4, digits), _up(b / 2, digits)
    elif kind == "sigmoid_sq":
        lo = _down(Fraction(1, 4) + a / (4 * (4 + 3 * a)), digits)
        hi = (1 - _inv_sqrt_down(Fraction(2), 2 + b, digits)) / 2   # 2 (1 - 2 hi)^2 (2 + b) <= 1
    elif kind == "relu_d":
        if a <= 0:
            raise ValueError("relu' needs a positive variance (at v = 0 the pre-activation is 0 and relu'(0) = 0)")
        lo, hi = Fraction(1, 2), Fraction(1, 2)
    elif kind == "tanh_d":
        lo, hi = _inv_sqrt_down(Fraction(1), 1 + 4 * b, digits), _up((1 + 2 * a) / (1 + 3 * a), digits)
    elif kind == "sigmoid_d":
        lo = _inv_sqrt_down(Fraction(256), 1 + b, digits)
        hi = _up((2 + a) / (8 * (4 + 3 * a)), digits)
    elif kind == "silu_d":
        lo, hi = Fraction(1, 8), Fraction(9, 4)
    else:
        raise ValueError(f"unknown moment {kind!r}")
    assert bracket_ok(kind, a, b, lo, hi), (kind, a, b, lo, hi)
    return lo, hi


# the claims, exported by name from `tensor_engine.claims`
__all__ = [name for name, value in list(globals().items()) if isinstance(value, Claim)]

"""Nondegeneracy of activations: Gaussian / symmetric-law lower bounds and rational brackets for E phi(z)^2, E phi'(z)^2.

The act rules return the input's exponent ([x] forward, [g] backward) as an UPPER bound (`act_bounded_forward`,
`act_backward`: |tanh z| <= |z|, |phi'| <= c). This area proves the matching LOWER bounds (the rules' terms are
attained, with explicit constants; leaky ReLU's deterministically, from a slope bounded away from 0), the
two-sided rational brackets the coefficient certificates can use as atoms, and the positivity of the Gaussian-process
kernel recursion. Every statement is about the executed activations (`Ops.tanhAct`, `Ops.silu`, `Ops.sigmoid`,
`Ops.relu` and the backward maps `Ops.*Vjp`, `formal/TensorEngine/Ops/Elementwise.lean`; exact GELU `Ops.gelu` =
x Phi(x) and `Ops.geluVjp`, `formal/TensorEngine/Ops/Gelu.lean`) and Gaussians are Mathlib's `gaussianReal`.

`gaussian_bracket(kind, a, b)` computes, in exact `Fraction` arithmetic, a rational enclosure of the moment
`kind` over every variance v in [a, b] that `bracket_ok` accepts; `bracket_ok` mirrors Lean's
`ActLower.bracketOk` (formal/TensorEngine/Proofs/ActLower/Check.lean) test by test, and `act_gaussian_brackets`
proves every enclosure it accepts. The quadrature constants of `tensor_engine/constants.py` lie inside the
brackets (tests/test_claims_act_lower.py).

Lean: statements generated into `formal/TensorEngine/Generated/ActLower.lean`; proofs in
`formal/TensorEngine/Proofs/ActLower.lean` (helpers in `Proofs/ActLower/{Pointwise,Gaussian,Check,Brackets,
Compose,Moments}.lean`; GELU: `Proofs/Gelu/{Cdf,Pointwise,Gaussian}.lean`)."""
from __future__ import annotations

import functools
import math
from fractions import Fraction

from .core import Bounds, F, Claim, PROBABILITY, claim_exports
from .elementwise import ACT_BACKWARD, ACT_BOUNDED_FORWARD, ACT_LIPSCHITZ
from ..assumptions import ACT_GRADIENT_INDEPENDENCE, ATTAINED_GATE_GRADIENT, GAUSSIAN_ACT_INPUT

AREA = "ActLower"
# Lean modules the generated statements import: the executed activations over ℝ, the GP kernel recursion
# (`Limits.kernel`) and the rational bracket checks (`ActLower.bracketOk`)
LEAN_IMPORTS: tuple[str, ...] = ("Mathlib.Probability.CDF",
                                 "Mathlib.Probability.Distributions.Gaussian.Real", "TensorEngine.Ops.ElementwiseVjp",
                                 "TensorEngine.Ops.Gates", "TensorEngine.OpsReal.Gelu", "TensorEngine.Ops.GeluTanh",
                                 "TensorEngine.Proofs.ActLower.CdfCheck",
                                 "TensorEngine.Proofs.ActLower.Check", "TensorEngine.Proofs.Limits.Defs")
LEAN_OPENS = ("MeasureTheory", "ProbabilityTheory")


# the consumer of the symmetric-law clauses: the "symmetric activation input" reading, discharged where
# `measurable.symmetric_input` certifies the input (each entry's sign flips alone under a law-preserving slice flip)
_SYMMETRIC_USE = ("at every input scale for a symmetric input: the per-entry step of the 'symmetric activation input' "
                  "reading, discharged where `measurable.symmetric_input` certifies the input")


def _pair_identity(op: str) -> str:
    """Lean: lower E z^2 <= E phi(z)^2 <= upper E z^2 on every symmetric measure (z =d -z) with finite E z^2."""
    return f"""∀ (μ : Measure ℝ), μ.map (fun z => -z) = μ →
    ∀ (hr_memlp_two : Integrable (fun z : ℝ => z ^ 2) μ),
    {{k_lower_coef}} * ∫ z, z ^ 2 ∂μ ≤ ∫ z, ({op}) ^ 2 ∂μ ∧
      ∫ z, ({op}) ^ 2 ∂μ ≤ {{k_upper_coef}} * ∫ z, z ^ 2 ∂μ"""


def _pair_scaling(op: str) -> str:
    """Lean: the pairing bounds read at E z^2 = N^(2 xi), every N > 0 and xi."""
    return f"""
∀ (N ξ : ℝ), 0 < N → ∀ (μ : Measure ℝ), μ.map (fun z => -z) = μ →
    ∀ (hr_memlp_two : Integrable (fun z : ℝ => z ^ 2) μ)
      (hd_mean_square_scale : ∫ z, z ^ 2 ∂μ = (N ^ ξ) ^ 2),
  {{k_lower_coef}} * (N ^ ({{c0_x}} * ξ)) ^ 2 ≤ ∫ z, ({op}) ^ 2 ∂μ ∧
    ∫ z, ({op}) ^ 2 ∂μ ≤ {{k_upper_coef}} * (N ^ ξ) ^ 2
"""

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
    lean_identity="(" + PROBABILITY + """ (X : Ω → ℝ) (hr_memlp_four : MemLp X 4 volume),
    (∫ ω, (X ω) ^ 2) ^ 2 ≤ ((∫ ω, (X ω) ^ 2) + ∫ ω, (X ω) ^ 4) * ∫ ω, (Ops.tanhAct (X ω)) ^ 2) ∧
  ∀ (v : NNReal),
    (v : ℝ) / (1 + 3 * v) ≤ ∫ z, (Ops.tanhAct z) ^ 2 ∂(gaussianReal 0 v) ∧
    {k_min_coef} * min (v : ℝ) 1 ≤ ∫ z, (Ops.tanhAct z) ^ 2 ∂(gaussianReal 0 v) ∧
    ∫ z, (Ops.tanhAct z) ^ 2 ∂(gaussianReal 0 v) ≤ 1 - 1 / Real.sqrt (1 + 2 * v)
""",
    lean_scaling="""
∀ (N ξ : ℝ), 1 ≤ N → ∀ (hp_gaussian_activation_input : ξ ≤ 0),
  {k_min_coef} * (N ^ ({c0_x} * ξ)) ^ 2 ≤ ∫ z, (Ops.tanhAct z) ^ 2 ∂(gaussianReal 0 ((N ^ ξ) ^ 2).toNNReal) ∧
    ∫ z, (Ops.tanhAct z) ^ 2 ∂(gaussianReal 0 ((N ^ ξ) ^ 2).toNNReal) ≤ (N ^ ξ) ^ 2
""",
    rests=(GAUSSIAN_ACT_INPUT,),
)

ACT_SILU_LOWER = Claim(
    name="act_silu_lower",
    bounds=Bounds.LOWER,
    used_by=("ATTAINS (act forward, silu: the [x] term of `act_bounded_forward` is attained, " + _SYMMETRIC_USE
             + "); coefficient certificates (`act_gaussian_brackets`, moment siluSq)"),
    statement=("SiLU as executed (`Ops.silu`: x sigma(x)). (1) Any symmetric law (z =d -z) with finite second moment "
               "m = E z^2, the Gaussian N(0, v) among them: m/4 <= E[silu(z)^2] <= m/2, from pairing z with -z: "
               "silu(z)^2 + silu(-z)^2 = z^2 (s^2 + (1 - s)^2), s = sigma(z), and 1/2 <= s^2 + (1 - s)^2 <= 1. "
               "(2) Any law (X in L^4) and any "
               "R > 0: (E[X^2] - E[X^4]/R^2) / (1 + e^R)^2 <= E[silu(X)^2] (|silu x| >= |x| / (1 + e^|x|); the "
               "minorant x^2 - x^4/R^2 is negative for |x| > R), informative when E[X^4] < R^2 E[X^2], e.g. "
               "kappa E[X^2] < R^2. Exponent reading: for a symmetric input of ANY exponent x (E z^2 = N^(2x)) the "
               "output's mean square is between N^(2x)/4 and N^(2x)/2, so the rule's [x] is attained with constant "
               "1/4 and is also exact up to 2 for x > 0 (finding: unlike tanh, silu's forward scale does not need the "
               "BOUNDED_INPUT requirement; a large symmetric input behaves like relu)."),
    terms=ACT_BOUNDED_FORWARD.terms,
    constants=(("lower_coef", F(1, 4)), ("upper_coef", F(1, 2))),
    lean_identity=("(" + _pair_identity("Ops.silu z") + ") ∧\n  " + PROBABILITY
                   + """ (X : Ω → ℝ) (R : ℝ)
    (hr_memlp_four : MemLp X 4 volume) (hd_cutoff_radius : 0 < R),
    ((∫ ω, (X ω) ^ 2) - (∫ ω, (X ω) ^ 4) / R ^ 2) / (1 + Real.exp R) ^ 2 ≤ ∫ ω, (Ops.silu (X ω)) ^ 2
"""),
    lean_scaling=_pair_scaling("Ops.silu z"),
)

# ----- backward: E[phi'(X)^2] is bounded below ---------------------------------------------------------------------

_VJPS = ("relu", "tanh", "sigmoid", "silu", "abs", "relu6", "hardSigmoid", "hardswish", "geluTanh", "sin")
_FACTOR = " ∧\n".join(f"    ∫ ω, (Ops.{f}Vjp (G ω) (X ω)) ^ 2 = (∫ ω, (G ω) ^ 2) * ∫ ω, (Ops.{f}Vjp 1 (X ω)) ^ 2"
                      for f in _VJPS)
# (constant, executed map) of the exponent reading: at every input scale, and at xi <= 0 (v = N^(2 xi) <= 1: the
# saturating maps, whose input the derivation keeps O(1), `activations` scale class "bounded_input")
_EVERY_SCALE = (("relu_moment", "reluVjp"), ("silu_coef", "siluVjp"), ("abs_moment", "absVjp"),
                ("hardswish_coef", "hardswishVjp"), ("gelu_tanh_coef", "geluTanhVjp"), ("sin_coef", "sinVjp"))
_BOUNDED_SCALE = (("tanh_coef", "tanhVjp"), ("sigmoid_coef", "sigmoidVjp"), ("relu6_coef", "relu6Vjp"),
                  ("hardsigmoid_coef", "hardSigmoidVjp"))
_GAUSS = "∂(gaussianReal 0 ((N ^ ξ) ^ 2).toNNReal)"


def _read(pairs) -> str:
    return " ∧\n".join(f"""    {{k_{k}}} * (N ^ ({{c0_g}} * γ)) ^ 2
      ≤ (N ^ γ) ^ 2 * ∫ z, (Ops.{f} 1 z) ^ 2 {_GAUSS}""" for k, f in pairs)


ACT_BACKWARD_LOWER = Claim(
    name="act_backward_lower",
    used_by=("ATTAINS (act backward, relu / tanh / sigmoid / silu / abs / relu6 / hardsigmoid / hardswish / gelu_tanh / "
             "sin: the [g] term of `act_backward` is attained, under the 'activation gradient independence' reading); "
             "coefficient certificates (the gradient readings through tanh / sigmoid / silu: "
             "`act_gaussian_brackets`, moments ...D)"),
    statement=("Per entry, in expectation. The backward maps as executed (`Ops.<act>Vjp`) are dy * phi'(x), so for "
               "an incoming gradient G independent of the pre-activation X, E[vjp(G, X)^2] = E[G^2] E[phi'(X)^2] "
               "exactly, and E[phi'(X)^2] is bounded below. Gaussian z ~ N(0, v): E[relu'(z)^2] = 1/2, "
               "E[abs'(z)^2] = 1, E[tanh'(z)^2] >= 1/sqrt(1 + 4v), E[sigmoid'(z)^2] >= 1/(16 sqrt(1 + v)), "
               "E[silu'(z)^2] >= 1/8, E[sin'(z)^2] = (1 + e^(-2v))/2; pairing z with -z, c <= phi'(z)^2 + phi'(-z)^2 "
               "on (0, r) gives E[phi'(z)^2] >= (c/2)(1 - v/r^2) (`ActLower.gauss_sq_lower_interval`), and >= c/2 "
               "when it holds on all of (0, inf): relu6 (c = 1, r = 6), hardsigmoid (c = 1/18, r = 3), hardswish and "
               "gelu_tanh (c = 1/4). The kinked maps need v > 0 (at v = 0 torch's phi'(0) may be 0). Any law in "
               "L^2: E[tanh'(X)^2] >= exp(-2 E[X^2]), E[sigmoid'(X)^2] >= exp(-E[X^2]/2)/16. Exponent reading, "
               "E[G^2] = N^(2 gamma), v = N^(2 xi): E[vjp^2] >= c N^(2 gamma) at every xi with c = 1/2 (relu), 1 "
               "(abs), 1/8 (silu, hardswish, gelu_tanh), 1/2 (sin); at xi <= 0 with c = 1/3 (tanh), 1/32 "
               "(sigmoid), 35/72 (relu6), 2/81 (hardsigmoid), which saturate for xi > 0 (the derivation keeps "
               "their input O(1))."),
    terms=ACT_BACKWARD.terms,
    constants=(("relu_moment", F(1, 2)), ("tanh_coef", F(1, 3)), ("sigmoid_coef", F(1, 32)),
               ("silu_coef", F(1, 8)), ("abs_moment", F(1)), ("relu6_coef", F(35, 72)),
               ("hardsigmoid_coef", F(2, 81)), ("hardswish_coef", F(1, 8)), ("gelu_tanh_coef", F(1, 8)),
               ("sin_coef", F(1, 2))),
    lean_identity="(" + PROBABILITY + """ (G X : Ω → ℝ)
    (hr_measurable : Measurable G) (hr_measurable : Measurable X)
    (hp_activation_gradient_independence : IndepFun G X volume),
""" + _FACTOR + """) ∧
  (∀ v : NNReal, v ≠ 0 → ∫ z, (Ops.reluVjp 1 z) ^ 2 ∂(gaussianReal 0 v) = {k_relu_moment}) ∧
  (∀ v : NNReal, 1 / Real.sqrt (1 + 4 * v) ≤ ∫ z, (Ops.tanhVjp 1 z) ^ 2 ∂(gaussianReal 0 v)) ∧
  (∀ v : NNReal, 1 / (16 * Real.sqrt (1 + v)) ≤ ∫ z, (Ops.sigmoidVjp 1 z) ^ 2 ∂(gaussianReal 0 v)) ∧
  (∀ v : NNReal, {k_silu_coef} ≤ ∫ z, (Ops.siluVjp 1 z) ^ 2 ∂(gaussianReal 0 v)) ∧
  (∀ v : NNReal, v ≠ 0 → ∫ z, (Ops.absVjp 1 z) ^ 2 ∂(gaussianReal 0 v) = {k_abs_moment}) ∧
  (∀ v : NNReal, v ≠ 0 → 1 / 2 * (1 - (v : ℝ) / 36) ≤ ∫ z, (Ops.relu6Vjp 1 z) ^ 2 ∂(gaussianReal 0 v)) ∧
  (∀ v : NNReal, v ≠ 0 → 1 / 36 * (1 - (v : ℝ) / 9) ≤ ∫ z, (Ops.hardSigmoidVjp 1 z) ^ 2 ∂(gaussianReal 0 v)) ∧
  (∀ v : NNReal, v ≠ 0 → {k_hardswish_coef} ≤ ∫ z, (Ops.hardswishVjp 1 z) ^ 2 ∂(gaussianReal 0 v)) ∧
  (∀ v : NNReal, v ≠ 0 → {k_gelu_tanh_coef} ≤ ∫ z, (Ops.geluTanhVjp 1 z) ^ 2 ∂(gaussianReal 0 v)) ∧
  (∀ v : NNReal, ∫ z, (Ops.sinVjp 1 z) ^ 2 ∂(gaussianReal 0 v) = (1 + Real.exp (-2 * (v : ℝ))) / 2) ∧
  """ + PROBABILITY + """ (X : Ω → ℝ) (hr_memlp_two : MemLp X 2 volume),
    Real.exp (-(2 * ∫ ω, (X ω) ^ 2)) ≤ ∫ ω, (Ops.tanhVjp 1 (X ω)) ^ 2 ∧
    Real.exp (-((∫ ω, (X ω) ^ 2) / 2)) / 16 ≤ ∫ ω, (Ops.sigmoidVjp 1 (X ω)) ^ 2
""",
    lean_scaling=f"""
(∀ (N γ ξ : ℝ), 0 < N →
{_read(_EVERY_SCALE)}) ∧
  ∀ (N γ ξ : ℝ) (hd_scale_ray : 1 ≤ N) (hp_activation_gradient_independence : ξ ≤ 0),
{_read(_BOUNDED_SCALE)}
""",
    rests=(ACT_GRADIENT_INDEPENDENCE,),
)

# ----- exact GELU: forward and backward lower bounds ---------------------------------------------------------------

ACT_GELU_LOWER = Claim(
    name="act_gelu_lower",
    used_by=("ATTAINS (act forward, gelu: the [x] term of `act_bounded_forward` is attained, " + _SYMMETRIC_USE
             + "); coefficient certificates (`act_gaussian_brackets`, moment geluSq)"),
    statement=("Exact GELU as executed (`Ops.gelu` = x Phi(x), Phi the standard normal CDF, `act_gelu_exact`). "
               "(1) Any symmetric law (z =d -z) with finite second moment m = E z^2, the Gaussian N(0, v) among them: "
               "m/4 <= E[gelu(z)^2] <= m/2, from pairing z with -z: gelu(z)^2 + gelu(-z)^2 = "
               "z^2 (Phi^2 + (1 - Phi)^2) (Phi(-z) = 1 - Phi(z)) and "
               "1/2 <= Phi^2 + (1 - Phi)^2 <= 1. (2) Any law (X in L^4) and any R > 0: "
               "(E[X^2] - E[X^4]/R^2) Phi(-R)^2 <= E[gelu(X)^2] (|gelu x| >= |x| Phi(-R) for |x| <= R; the minorant "
               "x^2 - x^4/R^2 is negative for |x| > R). Exponent reading: for a symmetric input of ANY exponent x "
               "(E z^2 = N^(2x)) the output's mean square is between N^(2x)/4 and N^(2x)/2, so the rule's [x] is "
               "attained with constant 1/4 (as for silu, `act_silu_lower`: a large symmetric input behaves like "
               "relu). The Gaussian quadrature value at v = 1 is about 0.425."),
    terms=ACT_BOUNDED_FORWARD.terms,
    constants=(("lower_coef", F(1, 4)), ("upper_coef", F(1, 2))),
    lean_identity=("(" + _pair_identity("Ops.gelu z") + ") ∧\n  " + PROBABILITY
                   + """ (X : Ω → ℝ) (R : ℝ)
    (hr_memlp_four : MemLp X 4 volume) (hd_cutoff_radius : 0 < R),
    ((∫ ω, (X ω) ^ 2) - (∫ ω, (X ω) ^ 4) / R ^ 2) * cdf (gaussianReal 0 1) (-R) ^ 2 ≤ ∫ ω, (Ops.gelu (X ω)) ^ 2
"""),
    lean_scaling=_pair_scaling("Ops.gelu z"),
)

ACT_GELU_BACKWARD_LOWER = Claim(
    name="act_gelu_backward_lower",
    used_by=("ATTAINS (act backward, gelu: the [g] term of `act_backward` is attained); coefficient certificates "
             "(`act_gaussian_brackets`, moment geluD)"),
    statement=("The executed GELU backward (`Ops.geluVjp` = dy gelu'(x), gelu' = Phi + x phi, `act_gelu_exact`). "
               "(1) For an incoming gradient G independent of the pre-activation X (both measurable; at init: "
               "gradient independence), E[geluVjp(G, X)^2] = E[G^2] E[gelu'(X)^2] exactly. (2) Gaussian z ~ N(0, v), "
               "every v >= 0: 1/4 <= E[gelu'(z)^2] <= 13/16, from gelu'(-z) = 1 - gelu'(z) (so gelu'(z)^2 + "
               "gelu'(-z)^2 = a^2 + (1 - a)^2 >= 1/2) and -1/4 <= gelu' <= 5/4 (so a^2 + (1 - a)^2 <= 13/8). "
               "Exponent reading: with E[G^2] = N^(2 gamma), E[vjp^2] >= (1/4) N^(2 gamma) at every input scale "
               "(no saturation, like relu and silu): the rule's [g] is attained. The quadrature value at v = 1 is "
               "about 0.456 (and tends to 1/4 as v -> 0: gelu'(0) = 1/2)."),
    terms=ACT_BACKWARD.terms,
    constants=(("gelu_coef", F(1, 4)),),
    lean_identity="(" + PROBABILITY + """ (G X : Ω → ℝ)
    (hr_measurable : Measurable G) (hr_measurable : Measurable X)
    (hp_activation_gradient_independence : IndepFun G X volume),
    ∫ ω, (Ops.geluVjp (G ω) (X ω)) ^ 2 = (∫ ω, (G ω) ^ 2) * ∫ ω, (Ops.geluVjp 1 (X ω)) ^ 2) ∧
  ∀ v : NNReal, {k_gelu_coef} ≤ ∫ z, (Ops.geluVjp 1 z) ^ 2 ∂(gaussianReal 0 v) ∧
    ∫ z, (Ops.geluVjp 1 z) ^ 2 ∂(gaussianReal 0 v) ≤ 13 / 16
""",
    lean_scaling="""
∀ (N γ ξ : ℝ), 0 < N →
  {k_gelu_coef} * (N ^ ({c0_g} * γ)) ^ 2
    ≤ (N ^ γ) ^ 2 * ∫ z, (Ops.geluVjp 1 z) ^ 2 ∂(gaussianReal 0 ((N ^ ξ) ^ 2).toNNReal)
""",
    rests=(ACT_GRADIENT_INDEPENDENCE,),
)

# ----- leaky ReLU and abs: deterministic lower bounds (slope bounded away from 0) ----------------------------------

ACT_LEAKY_RELU_BACKWARD_LOWER = Claim(
    name="act_leaky_relu_backward_lower",
    bounds=Bounds.LOWER,
    used_by="ATTAINS (act backward, leaky_relu: the [g] term of `act_backward` is attained)",
    statement=("The executed leaky ReLU backward (`Ops.leakyReluVjp s`: dy where x > 0, dy s else) at a slope s in "
               "[0, 1] has |vjp| >= s |dy| entrywise, so ms(vjp(dy, x)) >= s^2 ms(dy) for every dy and x. "
               "Deterministic, no input law. Exponent reading: at the registry's slopes s in (0, 1], with "
               "ms(dy) = N^(2 gamma), ms(vjp) >= s^2 N^(2 gamma): the rule's [g] is attained with constant s^2."),
    terms=ACT_BACKWARD.terms,
    lean_identity="""
∀ (s : ℝ) (hf_leaky_slope : 0 ≤ s) (hf_leaky_slope : s ≤ 1) (n : ℕ) (dy x : Fin n → ℝ),
  s ^ 2 * Ops.meanSquare n dy ≤ Ops.meanSquare n (fun i => Ops.leakyReluVjp s (dy i) (x i))
""",
    lean_scaling="""
∀ (N γ s : ℝ), 0 < N → ∀ (hf_leaky_slope : 0 < s) (hf_leaky_slope : s ≤ 1) (n : ℕ) (dy x : Fin n → ℝ)
  (hd_mean_square_scale : Ops.meanSquare n dy = (N ^ γ) ^ 2),
  s ^ 2 * (N ^ ({c0_g} * γ)) ^ 2 ≤ Ops.meanSquare n (fun i => Ops.leakyReluVjp s (dy i) (x i))
""",
)

ACT_LEAKY_RELU_CHANGE_LOWER = Claim(
    name="act_leaky_relu_change_lower",
    bounds=Bounds.LOWER,
    used_by="ATTAINS (act delta, leaky_relu: the [dx] term of `act_lipschitz` is attained)",
    statement=("Leaky ReLU as executed (`Ops.leakyRelu s`: x where x > 0, x s else) at a slope s in [0, 1] is "
               "monotone with slopes in [s, 1], so |leakyRelu(x + d) - leakyRelu(x)| >= s |d| entrywise and "
               "ms(leakyRelu(x + d) - leakyRelu(x)) >= s^2 ms(d) for every x and d (the matching upper bound is "
               "`act_lipschitz`). Deterministic, no input law, no assumption on the size of d. Exponent reading: at "
               "the registry's slopes s in (0, 1], with ms(d) = N^(2 delta), the change's mean square is "
               ">= s^2 N^(2 delta): the rule's [dx] is attained with constant s^2."),
    terms=ACT_LIPSCHITZ.terms,
    lean_identity="""
∀ (s : ℝ) (hf_leaky_slope : 0 ≤ s) (hf_leaky_slope : s ≤ 1) (n : ℕ) (x d : Fin n → ℝ),
  s ^ 2 * Ops.meanSquare n d ≤ Ops.meanSquare n (fun i => Ops.leakyRelu s (x i + d i) - Ops.leakyRelu s (x i))
""",
    lean_scaling="""
∀ (N δ s : ℝ), 0 < N → ∀ (hf_leaky_slope : 0 < s) (hf_leaky_slope : s ≤ 1) (n : ℕ) (x d : Fin n → ℝ)
  (hd_mean_square_scale : Ops.meanSquare n d = (N ^ δ) ^ 2),
  s ^ 2 * (N ^ ({c0_dx} * δ)) ^ 2
    ≤ Ops.meanSquare n (fun i => Ops.leakyRelu s (x i + d i) - Ops.leakyRelu s (x i))
""",
)

# ----- the declared Lipschitz constants `OpBound` reads -------------------------------------------------------------

# rationals at most the floats `Activation.lipschitz` of silu, gelu_tanh and bounded_decay (`activations.py`: 1.09984,
# 1.129, 0.30197; the float 1.09984 is below the decimal, so silu's is 1.0998399)
DECLARED_LIPSCHITZ = (("declared_silu", F(10998399, 10000000)), ("declared_gelu_tanh", F(1129, 1000)),
                      ("declared_bounded_decay", F(30197, 100000)))

ACT_LIPSCHITZ_DECLARED = Claim(
    name="act_lipschitz_declared",
    bounds=Bounds.UPPER,
    used_by=("primitives.act (`OpBound`: the declared `Activation.lipschitz` of silu, gelu_tanh and bounded_decay "
             "are Lipschitz constants)"),
    statement=("The activations as executed (`Ops.silu`, `Ops.geluTanh`, `Ops.boundedDecay`) are Lipschitz with "
               "constants 1.0998399, 1.129 and 0.30197, each at most the declared float (true sups 1.0998393, "
               "1.1289931, 0.3019624). Proof: sup |phi'| <= c, on [-16, 16] by a bisection the kernel runs on the "
               "interval jets of `Core/Program.lean` (`ActLower.slopeOk`), beyond it by exponential tails. "
               "Deterministic. gelu's declared constant, the float of the exact sup Phi(sqrt 2) + sqrt 2 "
               "phi(sqrt 2), is not covered: its proved constant stays `act_lipschitz`'s 5/4. No exponent reading."),
    terms=(),
    constants=DECLARED_LIPSCHITZ,
    lean_identity="""
∀ (a b : ℝ),
  |Ops.silu a - Ops.silu b| ≤ {k_declared_silu} * |a - b| ∧
  |Ops.geluTanh a - Ops.geluTanh b| ≤ {k_declared_gelu_tanh} * |a - b| ∧
  |Ops.boundedDecay a - Ops.boundedDecay b| ≤ {k_declared_bounded_decay} * |a - b|
""",
)

# ----- bounded_decay: a lower bound on its slope over an O(1) input, any law ---------------------------------------

ACT_BOUNDED_DECAY_BACKWARD_LOWER = Claim(
    name="act_bounded_decay_backward_lower",
    bounds=Bounds.LOWER,
    used_by="ATTAINS (act backward, bounded_decay: the [g] term of `act_backward` is attained given "
             "`attained gate gradient`: E x^2 <= 1, gradient independent of x)",
    statement=("The executed decay gate's backward (`Ops.boundedDecayVjp`, torch autograd of min(exp(-5 sigmoid x), "
               "1 - 2^-24)) is dy * phi'(x), so (1) for an incoming gradient G independent of the pre-activation X, "
               "E[vjp(G, X)^2] = E[G^2] E[phi'(X)^2]; (2) pointwise phi'(x)^2 >= c (1 - x^2 / 4), c = 25 e^-10 / 121 "
               "(on |x| <= 2 the gate is below its cap, exp(-5 sigmoid x) >= e^-5 and sigmoid x (1 - sigmoid x) >= "
               "1/11), so any law in L^2 has E[phi'(X)^2] >= c (1 - E[X^2] / 4). Exponent reading: with E[G^2] = "
               "N^(2 gamma) and E[X^2] <= N^(2 xi), xi <= 0: E[vjp^2] >= (3 c / 4) N^(2 gamma), the rule's [g] "
               "attained."),
    terms=ACT_BACKWARD.terms,
    lean_identity="(" + PROBABILITY + """ (G X : Ω → ℝ)
    (hr_measurable : Measurable G) (hr_measurable : Measurable X)
    (hp_attained_gate_gradient : IndepFun G X volume),
    ∫ ω, (Ops.boundedDecayVjp (G ω) (X ω)) ^ 2 = (∫ ω, (G ω) ^ 2) * ∫ ω, (Ops.boundedDecayVjp 1 (X ω)) ^ 2) ∧
  """ + PROBABILITY + """ (X : Ω → ℝ) (hr_memlp_two : MemLp X 2 volume),
    25 * Real.exp (-10) / 121 * (1 - (∫ ω, (X ω) ^ 2) / 4) ≤ ∫ ω, (Ops.boundedDecayVjp 1 (X ω)) ^ 2
""",
    lean_scaling="""
∀ (N γ ξ : ℝ), 1 ≤ N → ξ ≤ 0 → """ + PROBABILITY + """ (X : Ω → ℝ) (hr_memlp_two : MemLp X 2 volume),
  ∫ ω, (X ω) ^ 2 ≤ (N ^ ξ) ^ 2 →
  75 * Real.exp (-10) / 484 * (N ^ ({c0_g} * γ)) ^ 2 ≤ (N ^ γ) ^ 2 * ∫ ω, (Ops.boundedDecayVjp 1 (X ω)) ^ 2
""",
    rests=(ATTAINED_GATE_GRADIENT,),
)

# ----- relu6, gelu_tanh, hardswish, sin: forward lower bounds (also AbsInt's moment witnesses, Kinds/ActMore) --------

def _moment_lower(fn: str, executed: str, op: str, a: F, b: F, hi: F, derivation: str, rests: tuple = ()) -> Claim:
    """On z ~ N(0, v): l a v <= E[phi(z)^2] + l^2 b v^2 for every l in [0, 1], and E[phi(z)^2] <= hi v (AbsInt's
    `quadMoments`). The reading's constant is max over l of (l a - l^2 b), for v <= 1."""
    best = min(F(1), a / (2 * b))
    lower = best * a - best ** 2 * b
    bounded = "∀ (hp_gaussian_activation_input : ξ ≤ 0)," if GAUSSIAN_ACT_INPUT in rests else "ξ ≤ 0 →"
    return Claim(
        name=f"act_{fn}_lower",
        used_by=f"ATTAINS (act forward, {fn}: the [x] term of its forward rule is attained, for x <= 0)",
        statement=(f"{executed} on z ~ N(0, v), every v >= 0: (1) for every l in [0, 1], l a v <= E[phi(z)^2] + "
                   f"l^2 b v^2, and (2) E[phi(z)^2] <= hi v, with a = {a}, b = {b}, hi = {hi}: {derivation} "
                   f"Exponent reading: for an input of exponent x <= 0 (v = N^(2x) <= 1, the rule's BOUNDED_INPUT "
                   f"requirement) v^2 <= v, so E[phi(z)^2] >= (l a - l^2 b) v, largest at l = min(1, a/(2b)) = "
                   f"{best}: the rule's [x] is attained with constant {lower}. For x > 0 {fn} saturates, which the "
                   f"requirement excludes."),
        terms=ACT_BOUNDED_FORWARD.terms,
        constants=(("linear_coef", a), ("quartic_coef", b), ("upper_coef", hi), ("lower_coef", lower)),
        rests=rests,
        lean_identity=f"""
(∀ (l : ℝ) (hd_interpolation : 0 ≤ l) (hd_interpolation : l ≤ 1) (v : NNReal),
    l * {{k_linear_coef}} * v ≤ ∫ z, ({op}) ^ 2 ∂(gaussianReal 0 v) + l ^ 2 * {{k_quartic_coef}} * (v : ℝ) ^ 2) ∧
  ∀ (v : NNReal), ∫ z, ({op}) ^ 2 ∂(gaussianReal 0 v) ≤ {{k_upper_coef}} * v
""",
        lean_scaling=f"""
∀ (N ξ : ℝ), 1 ≤ N → {bounded}
  {{k_lower_coef}} * (N ^ ({{c0_x}} * ξ)) ^ 2 ≤ ∫ z, ({op}) ^ 2 ∂(gaussianReal 0 ((N ^ ξ) ^ 2).toNNReal) ∧
    ∫ z, ({op}) ^ 2 ∂(gaussianReal 0 ((N ^ ξ) ^ 2).toNNReal) ≤ {{k_upper_coef}} * (N ^ ξ) ^ 2
""",
    )


def _pair_lower(fn: str, executed: str, op: str, s: str) -> Claim:
    """phi(z) = z s(z) with s(-z) = 1 - s(z), 0 <= s <= 1: E z^2/4 <= E phi(z)^2 <= E z^2/2 on every symmetric law."""
    return Claim(
        name=f"act_{fn}_lower",
        used_by=f"ATTAINS (act forward, {fn}: the [x] term of its forward rule is attained, {_SYMMETRIC_USE})",
        statement=(f"{executed}, on any symmetric law (z =d -z) with finite second moment m = E z^2, the Gaussian "
                   f"N(0, v) among them: m/4 <= E[phi(z)^2] <= m/2. It is z s(z) with {s}, s(-z) = 1 - s(z) and "
                   f"0 <= s <= 1, so pairing z with -z, phi(z)^2 + phi(-z)^2 = z^2 (s^2 + (1 - s)^2) is in "
                   f"[z^2/2, z^2] (as for silu, `act_silu_lower`). Exponent reading: for a symmetric input of ANY "
                   f"exponent x (E z^2 = N^(2x)) the output's mean square is between N^(2x)/4 and N^(2x)/2: the "
                   f"rule's [x] is attained with constant 1/4."),
        terms=ACT_BOUNDED_FORWARD.terms,
        constants=(("lower_coef", F(1, 4)), ("upper_coef", F(1, 2))),
        lean_identity=_pair_identity(op),
        lean_scaling=_pair_scaling(op),
    )


ACT_RELU6_LOWER = _moment_lower(
    "relu6", "ReLU6 as executed (`Ops.relu6` = min(max(z, 0), 6))", "Ops.relu6 z", F(1, 2), F(1, 48), F(1, 2),
    "pointwise l relu(z)^2 <= relu6(z)^2 + l^2 z^4/144, with E relu(z)^2 = v/2 and E z^4 = 3 v^2; relu6^2 <= relu^2.")
ACT_GELU_TANH_LOWER = _pair_lower(
    "gelu_tanh", "The tanh-approximated GELU as executed (`Ops.geluTanh`)", "Ops.geluTanh z",
    "s(z) = (1 + tanh(beta (z + 0.044715 z^3)))/2, beta = ATen's kBeta")
ACT_HARDSWISH_LOWER = _pair_lower(
    "hardswish", "Hardswish as executed (`Ops.hardswish`)", "Ops.hardswish z", "s = `Ops.hardSigmoid`")
ACT_SIN_LOWER = _moment_lower(
    "sin", "sin as executed (`Ops.Scalar.sin`)", "Ops.Scalar.sin z", F(1), F(1), F(1),
    "E[sin(z)^2] = (1 - e^(-2v))/2 (sin^2 = (1 - cos 2z)/2 and E cos 2z = e^(-2v), the Gaussian characteristic "
    "function), e^(-2v) <= e^(-2lv) <= 1 - 2lv + 2l^2 v^2; sin^2 <= z^2.", rests=(GAUSSIAN_ACT_INPUT,))

ACT_ABS_MEAN = Claim(
    name="act_abs_mean",
    used_by=("coefficient certificates (the mean |.| of a silu / gelu layer's output, which an Adam step-1 coefficient "
             "bound needs: E|phi(z)| = sqrt(v / (2 pi)) for z ~ N(0, v))"),
    statement=("SiLU and exact GELU as executed (`Ops.silu` = x sigma(x), `Ops.gelu` = x Phi(x)) under a centred "
               "Gaussian z ~ N(0, v), every v >= 0: E|silu(z)| = E|gelu(z)| = E|z| / 2, exactly. Both are x s(x) with "
               "0 <= s <= 1 and s(-x) = 1 - s(x), so |act(z)| + |act(-z)| = |z| (s(z) + s(-z)) = |z|, and the law is "
               "symmetric. With E|z| = sqrt(2 v / pi) (the Gaussian absolute moment, proved as "
               "`Updates.integral_abs_gaussianReal`, formal/TensorEngine/Proofs/Updates.lean, v > 0) the mean |.| is "
               "sqrt(v / (2 pi)), monotone in v. No exponent reading."),
    terms=(),
    constants=(("abs_ratio", F(1, 2)),),
    lean_identity="""
∀ (v : NNReal),
  ∫ z, |Ops.silu z| ∂(gaussianReal 0 v) = (∫ z, |z| ∂(gaussianReal 0 v)) * {k_abs_ratio} ∧
    ∫ z, |Ops.gelu z| ∂(gaussianReal 0 v) = (∫ z, |z| ∂(gaussianReal 0 v)) * {k_abs_ratio}
""",
)

ACT_HOMOGENEOUS_MEAN = Claim(
    name="act_homogeneous_mean",
    used_by=("`Primitive.centred_mean` (`defn.bounds.centred_mean`: a homogeneous phi on a centred law has mean "
             "(phi(1) + phi(-1)) E|z| / 2), read by "
             "`roles._op_mean` (at init such a write of inputs mean zero given the earlier blocks adds a mean of a "
             "Theta(1) share, read coherently over depth at its output's scale) and `Act.capture_law` (Law.MEAN)"),
    statement=("(1) For every integrable law of z with mean zero, the executed homogeneous activations have "
               "E relu(z) = E|z| / 2, E leaky_relu_s(z) = (1 - s) E|z| / 2 (every real s), E |z| = E|z|: each is "
               "(phi(1) + phi(-1)) E|z| / 2, since phi(z) = ((phi(1) + phi(-1)) |z| + (phi(1) - phi(-1)) z) / 2. "
               "(2) The mean's share: (E z^2)^3 <= (E|z|)^2 E z^4 (Hoelder), so with kurtosis at most k, "
               "(E|z|)^2 >= E z^2 / k: on a Gaussian (k = 3; E|z| = 2 sqrt(v / (2 pi)), so E relu(z) = "
               "sqrt(v / (2 pi))) the mean is a fixed share of the output's scale, E phi^2 being "
               "(phi(1)^2 + phi(-1)^2) E z^2 / 2 (act_relu_forward, act_leaky_relu_forward). (3) Writes y_m whose every "
               "coordinate has mean at least c_m >= 0 sum to E ms(sum_m y_m) >= (sum_m c_m)^2 (Jensen). The depth "
               "reading is the engine's: (1)-(3) give the L writes' sum at least (L c)^2 at mean c, coherent; with z "
               "Gaussian given the past at a random variance, c is read at the variance's typical value (it "
               "concentrates at large width). No exponent reading."),
    terms=(),
    lean_identity="""
(∀ (μ : Measure ℝ) [hd_probability_space : IsProbabilityMeasure μ]
  (hr_integrable : Integrable (fun z => z) μ), ∫ z, z ∂μ = 0 →
  ∫ z, Ops.relu z ∂μ = (∫ z, |z| ∂μ) / 2 ∧
  (∀ s : ℝ, ∫ z, Ops.leakyRelu s z ∂μ = (1 - s) * (∫ z, |z| ∂μ) / 2) ∧
  ∫ z, Ops.absAct z ∂μ = ∫ z, |z| ∂μ) ∧
(∀ (μ : Measure ℝ) [hd_probability_space : IsProbabilityMeasure μ] (hr_memlp_four : MemLp (fun z => z) 4 μ),
  (∫ z, z ^ 2 ∂μ) ^ 3 ≤ (∫ z, |z| ∂μ) ^ 2 * ∫ z, z ^ 4 ∂μ) ∧
(∀ v : NNReal, ∫ z, |z| ∂(gaussianReal 0 v) = 2 * Real.sqrt (v / (2 * Real.pi))) ∧
(""" + PROBABILITY + """ (n M : ℕ) (y : Fin M → Fin n → Ω → ℝ) (c : Fin M → ℝ)
  (hr_at_least_one_term : 0 < n) (hr_memlp_two : ∀ m i, MemLp (y m i) 2),
  (∀ m, 0 ≤ c m) → (∀ m i, c m ≤ ∫ ω, y m i ω) →
  (∑ m, c m) ^ 2 ≤ ∫ ω, Ops.meanSquare n (fun i => ∑ m, y m i ω))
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
               "[a, b], where m_k(v) is E[phi(z)^2] (tanhSq, siluSq, sigmoidSq, geluSq) or E[phi'(z)^2] (reluD, "
               "tanhD, sigmoidD, siluD, geluD) for z ~ N(0, v), gelu the exact GELU x Phi(x). The closed-form bounds behind the tests (each monotone in v, "
               "checked at the weaker box end; square roots checked by squaring): tanh^2 in [v/(1+3v), "
               "1 - 1/sqrt(1+2v)]; silu^2 in [v/4, v/2]; sigmoid^2 in [1/4 + v/(4(4+3v)), 1/2 - 1/(4 sqrt(1+v/2))]; "
               "relu'^2 = 1/2 (v > 0); tanh'^2 in [1/sqrt(1+4v), (1+2v)/(1+3v)]; sigmoid'^2 in [1/(16 sqrt(1+v)), "
               "(2+v)/(8(4+3v))]; silu'^2 in [1/8, 9/4]; gelu^2 in [v/4, v/2]; gelu'^2 in [1/4, 13/16]. At v = 1 (quadrature in brackets): tanh^2 0.394 in "
               "[0.25, 0.423]; silu^2 0.356 in [0.25, 0.5]; sigmoid^2 0.293 in [0.286, 0.296]; tanh'^2 0.464 in "
               "[0.447, 0.75]; sigmoid'^2 0.0448 in [0.0442, 0.0536]; silu'^2 0.380 in [0.125, 2.25]; gelu^2 0.425 "
               "in [0.25, 0.5]; gelu'^2 0.456 in [0.25, 0.8125]. The "
               "brackets are crude where the theory is (silu', the tanh lower bound: only the second and fourth "
               "moments enter), never fitted. No exponent reading."),
    terms=(),
    lean_identity="""
∀ (a b lo hi : ℚ) (v : ℝ) (hd_bracket_argument : (a : ℝ) ≤ v) (hd_bracket_argument : v ≤ b),
  (∀ (hf_gaussian_bracket : ActLower.bracketOk .tanhSq a b lo hi = true),
    (lo : ℝ) ≤ ∫ z, (Ops.tanhAct z) ^ 2 ∂(gaussianReal 0 v.toNNReal) ∧
      ∫ z, (Ops.tanhAct z) ^ 2 ∂(gaussianReal 0 v.toNNReal) ≤ hi) ∧
  (∀ (hf_gaussian_bracket : ActLower.bracketOk .siluSq a b lo hi = true),
    (lo : ℝ) ≤ ∫ z, (Ops.silu z) ^ 2 ∂(gaussianReal 0 v.toNNReal) ∧
      ∫ z, (Ops.silu z) ^ 2 ∂(gaussianReal 0 v.toNNReal) ≤ hi) ∧
  (∀ (hf_gaussian_bracket : ActLower.bracketOk .sigmoidSq a b lo hi = true),
    (lo : ℝ) ≤ ∫ z, (Ops.sigmoid z) ^ 2 ∂(gaussianReal 0 v.toNNReal) ∧
      ∫ z, (Ops.sigmoid z) ^ 2 ∂(gaussianReal 0 v.toNNReal) ≤ hi) ∧
  (∀ (hf_gaussian_bracket : ActLower.bracketOk .reluD a b lo hi = true),
    (lo : ℝ) ≤ ∫ z, (Ops.reluVjp 1 z) ^ 2 ∂(gaussianReal 0 v.toNNReal) ∧
      ∫ z, (Ops.reluVjp 1 z) ^ 2 ∂(gaussianReal 0 v.toNNReal) ≤ hi) ∧
  (∀ (hf_gaussian_bracket : ActLower.bracketOk .tanhD a b lo hi = true),
    (lo : ℝ) ≤ ∫ z, (Ops.tanhVjp 1 z) ^ 2 ∂(gaussianReal 0 v.toNNReal) ∧
      ∫ z, (Ops.tanhVjp 1 z) ^ 2 ∂(gaussianReal 0 v.toNNReal) ≤ hi) ∧
  (∀ (hf_gaussian_bracket : ActLower.bracketOk .sigmoidD a b lo hi = true),
    (lo : ℝ) ≤ ∫ z, (Ops.sigmoidVjp 1 z) ^ 2 ∂(gaussianReal 0 v.toNNReal) ∧
      ∫ z, (Ops.sigmoidVjp 1 z) ^ 2 ∂(gaussianReal 0 v.toNNReal) ≤ hi) ∧
  (∀ (hf_gaussian_bracket : ActLower.bracketOk .siluD a b lo hi = true),
    (lo : ℝ) ≤ ∫ z, (Ops.siluVjp 1 z) ^ 2 ∂(gaussianReal 0 v.toNNReal) ∧
      ∫ z, (Ops.siluVjp 1 z) ^ 2 ∂(gaussianReal 0 v.toNNReal) ≤ hi) ∧
  (∀ (hf_gaussian_bracket : ActLower.bracketOk .geluSq a b lo hi = true),
    (lo : ℝ) ≤ ∫ z, (Ops.gelu z) ^ 2 ∂(gaussianReal 0 v.toNNReal) ∧
      ∫ z, (Ops.gelu z) ^ 2 ∂(gaussianReal 0 v.toNNReal) ≤ hi) ∧
  (∀ (hf_gaussian_bracket : ActLower.bracketOk .geluD a b lo hi = true),
    (lo : ℝ) ≤ ∫ z, (Ops.geluVjp 1 z) ^ 2 ∂(gaussianReal 0 v.toNNReal) ∧
      ∫ z, (Ops.geluVjp 1 z) ^ 2 ∂(gaussianReal 0 v.toNNReal) ≤ hi)
""",
)

NORMAL_CDF_BRACKETS = Claim(
    name="normal_cdf_brackets",
    used_by=("a coefficient-checker atom for values of the standard normal CDF (e.g. a relu layer's change with a "
             "shifted pre-activation, E[W relu(Z + aW + b)] = a Phi(b / sqrt(q + a^2))); read by the coefficient checker's `Atom.cdf` (round 4: relu readout "
             "certificates, claims.coefficients `atom_cdf_enclosure`). `act_lower.cdf_ok` / `cdf_bracket` mirror the check"),
    statement=("Rational brackets of the standard normal CDF Phi = `cdf (gaussianReal 0 1)` over a box of arguments: if "
               "the rational test `ActLower.cdfOk m a b lo hi` passes (Proofs/ActLower/CdfCheck.lean, exact Rat "
               "arithmetic) then lo <= Phi(v) <= hi for EVERY real v in [a, b]. Behind the test: Phi(q) = 1/2 + "
               "I(q)/sqrt(2 pi), I(q) = integral of exp(-t^2/2) over [0, q] (Phi' = phi, `act_gelu_exact`); the "
               "Maclaurin partial sums of exp(-u) alternate around it for u >= 0 (proved by induction: "
               "(-1)^n (exp(-t^2/2) - P_n(t)) has derivative t (-1)^(n-1) (exp(-t^2/2) - P_(n-1)(t)) and vanishes at 0), "
               "so I(q) lies between the integrated partial sums with 2m and 2m + 1 terms (q >= 0); sqrt(2 pi) in "
               "[2.506628274631, 2.506628274632] from pi's 20-digit bounds; Phi(-q) = 1 - Phi(q); Phi increasing. "
               "With m = 30 the brackets are tight to ~1e-12 for |q| <= 4 (e.g. Phi(1) in [0.84134474, "
               "0.84134475]); valid but loose beyond. No exponent reading."),
    terms=(),
    lean_identity="""
∀ (m : ℕ) (a b lo hi : ℚ) (v : ℝ) (hd_bracket_argument : (a : ℝ) ≤ v) (hd_bracket_argument : v ≤ b)
  (hf_cdf_bracket : ActLower.cdfOk m a b lo hi = true),
  (lo : ℝ) ≤ cdf (gaussianReal 0 1) v ∧ cdf (gaussianReal 0 1) v ≤ hi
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
               "Also for the exact GELU (`Ops.gelu`). No exponent reading."),
    terms=(),
    lean_identity="""
(∀ (σ q0 : ℝ) (φ : ℝ → ℝ) (C : ℝ) (p : ℕ), σ ≠ 0 → 0 < q0 → Continuous φ →
    (∀ y, |φ y| ≤ C * (1 + |y| ^ p)) → (∃ z, φ z ≠ 0) → ∀ l, 0 < Limits.kernel σ φ q0 l) ∧
  ∀ (σ q0 : ℝ), σ ≠ 0 → 0 < q0 → ∀ l,
    0 < Limits.kernel σ Ops.relu q0 l ∧ 0 < Limits.kernel σ Ops.tanhAct q0 l ∧
      0 < Limits.kernel σ Ops.sigmoid q0 l ∧ 0 < Limits.kernel σ Ops.silu q0 l ∧
      0 < Limits.kernel σ Ops.gelu q0 l
""",
)

CLAIMS: tuple[Claim, ...] = (ACT_TANH_LOWER, ACT_SILU_LOWER, ACT_BACKWARD_LOWER, ACT_GELU_LOWER,
                             ACT_GELU_BACKWARD_LOWER, ACT_LEAKY_RELU_BACKWARD_LOWER, ACT_LEAKY_RELU_CHANGE_LOWER,
                             ACT_LIPSCHITZ_DECLARED,
                             ACT_BOUNDED_DECAY_BACKWARD_LOWER,
                             ACT_RELU6_LOWER, ACT_GELU_TANH_LOWER, ACT_HARDSWISH_LOWER,
                             ACT_SIN_LOWER, ACT_ABS_MEAN, ACT_HOMOGENEOUS_MEAN, ACT_GAUSSIAN_BRACKETS, NORMAL_CDF_BRACKETS,
                             ACT_KERNEL_POS)

# further Lean theorems whose axioms the tests check: the closed-form brackets, the moment-only lower bounds, the
# enclosure soundness in the form a coefficient-checker atom needs, and the independence factorisation
EXTRA_THEOREMS: tuple[str, ...] = (
    "ActLower.tanh_sq_lower_moments", "ActLower.silu_sq_lower_moments", "ActLower.tanhVjp_sq_lower_moments",
    "ActLower.sigmoidVjp_sq_lower_moments", "ActLower.gauss_tanh_sq_lower", "ActLower.gauss_tanh_sq_upper",
    "ActLower.gauss_silu_sq", "ActLower.gauss_sigmoid_sq", "ActLower.gauss_reluVjp_sq", "ActLower.gauss_tanhVjp_sq",
    "ActLower.gauss_sigmoidVjp_sq", "ActLower.gauss_siluVjp_sq", "ActLower.gauss_absVjp_sq",
    "ActLower.gauss_relu6Vjp_sq", "ActLower.gauss_hardSigmoidVjp_sq", "ActLower.gauss_hardswishVjp_sq",
    "ActLower.gauss_geluTanhVjp_sq", "ActLower.gauss_sinVjp_sq", "ActLower.integral_exp_neg_mul_sq",
    "ActLower.bracketOk_sound", "ActLower.vjp_sq_indep", "ActLower.kernel_pos", "ActLower.gauss_sq_lower_pair",
    "ActLower.gauss_sq_lower_interval", "ActLower.gauss_sq_lower_half", "ActLower.vjp_sq_indep_more",
    "Gelu.gauss_gelu_sq", "Gelu.gauss_geluVjp_sq", "Gelu.gelu_sq_lower_moments", "Gelu.geluVjp_sq_indep",
    "Gelu.kernel_pos_gelu", "ActLower.alt_bound", "ActLower.integral_bounds")

# ======================================================================================================================
# Rational brackets (exact Fraction arithmetic). `bracket_ok` is Lean's `ActLower.bracketOk`, test by test;
# `gaussian_bracket` computes an enclosure it accepts (rounded outward to `digits` decimals).

# moment kind -> Lean constructor of `ActLower.Moment`
LEAN_MOMENT = {"tanh_sq": "tanhSq", "silu_sq": "siluSq", "sigmoid_sq": "sigmoidSq", "relu_d": "reluD",
               "tanh_d": "tanhD", "sigmoid_d": "sigmoidD", "silu_d": "siluD", "gelu_sq": "geluSq", "gelu_d": "geluD"}
# activation -> (forward moment, derivative moment)
MOMENTS = {"tanh": ("tanh_sq", "tanh_d"), "silu": ("silu_sq", "silu_d"), "sigmoid": ("sigmoid_sq", "sigmoid_d"),
           "relu": (None, "relu_d"), "gelu": ("gelu_sq", "gelu_d")}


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
    if kind == "gelu_sq":
        return box and 4 * lo <= a and b <= 2 * hi
    if kind == "gelu_d":
        return box and 4 * lo <= 1 and 13 <= 16 * hi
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
    elif kind == "gelu_sq":
        lo, hi = _down(a / 4, digits), _up(b / 2, digits)
    elif kind == "gelu_d":
        lo, hi = Fraction(1, 4), Fraction(13, 16)
    else:
        raise ValueError(f"unknown moment {kind!r}")
    assert bracket_ok(kind, a, b, lo, hi), (kind, a, b, lo, hi)
    return lo, hi


# ======================================================================================================================
# Rational brackets of the standard normal CDF (exact Fraction arithmetic): `cdf_ok` is Lean's `ActLower.cdfOk`.

SQRT_TWO_PI = (Fraction(2506628274631, 10 ** 12), Fraction(2506628274632, 10 ** 12))


@functools.cache
def _cdf_coef(k: int) -> Fraction:
    coef = Fraction(1)
    for j in range(1, k + 1):
        coef = -coef / (2 * j)
    return coef


@functools.lru_cache(maxsize=4096)
def _cdf_series(q: Fraction, n: int) -> Fraction:
    return sum((_cdf_coef(k) * q ** (2 * k + 1) / (2 * k + 1) for k in range(n)), Fraction(0))


def cdf_series(q, n: int) -> Fraction:
    """Lean's `cdfSeries q n`: sum_{k<n} c_k q^(2k+1) / (2k+1), c_k = (-1)^k / (2^k k!)."""
    return _cdf_series(Fraction(q), n)


def cdf_lower(m: int, q) -> Fraction:
    q = Fraction(q)
    if q >= 0:
        return Fraction(1, 2) + max(cdf_series(q, 2 * m), Fraction(0)) / SQRT_TWO_PI[1]
    return Fraction(1, 2) - cdf_series(-q, 2 * m + 1) / SQRT_TWO_PI[0]


def cdf_upper(m: int, q) -> Fraction:
    q = Fraction(q)
    if q >= 0:
        return Fraction(1, 2) + cdf_series(q, 2 * m + 1) / SQRT_TWO_PI[0]
    return Fraction(1, 2) - max(cdf_series(-q, 2 * m), Fraction(0)) / SQRT_TWO_PI[1]


def cdf_ok(m: int, a, b, lo, hi) -> bool:
    """Mirror of Lean's `ActLower.cdfOk`: lo <= Phi(v) <= hi for every v in [a, b]."""
    a, b, lo, hi = (Fraction(t) for t in (a, b, lo, hi))
    return a <= b and lo <= cdf_lower(m, a) and cdf_upper(m, b) <= hi


def cdf_bracket(a, b=None, m: int = 30, digits: int = 9) -> tuple[Fraction, Fraction]:
    """A rational enclosure of Phi over [a, b] that `cdf_ok` (and Lean's `ActLower.cdfOk`) accepts, rounded outward."""
    a = Fraction(a)
    b = a if b is None else Fraction(b)
    lo, hi = _down(cdf_lower(m, a), digits), _up(cdf_upper(m, b), digits)
    assert cdf_ok(m, a, b, lo, hi), (a, b, lo, hi)
    return lo, hi


# the claims, exported by name from `tensor_engine.claims`
__all__ = claim_exports(globals())

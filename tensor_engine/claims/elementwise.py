"""Elementwise and structural ops: act, bias, gain, mul, add, residual, lerp, offset,
concat, expand (forward and backward).

Lean: statements generated into `formal/TensorEngine/Generated/Elementwise.lean`; proofs in
`formal/TensorEngine/Proofs/Elementwise.lean`; the ops they are about in
`formal/TensorEngine/Ops/Elementwise.lean` (executed on Float by `primcheck_elementwise` and compared with
torch by `tests/test_lean_differential_elementwise.py`)."""
from __future__ import annotations

from ..assumptions import (ACT_CHANGE_IN_RANGE, ACT_GRADIENT_INDEPENDENCE, ATTAINED_ACCUMULATED_UPDATE,
                           ATTAINED_TRAINING_GRADIENT_SUM, CONTRACTED_CONCAT_AXIS, DEPTH_TIED_BLOCKS,
                           INJECTIVE_SELECTION, INPUT_PROPORTIONAL_UPDATE, MULTIPLIER_SCALE_BOUNDS,
                           NONCANCELLING_CHANGE_TERMS, PER_LAYER_BUFFERS_DIFFER, PRODUCT_CHANGE_MOMENTS,
                           RELU_CHANGE_UNMASKED, REPEATED_SELECTION, REPRESENTATIVE_SELECTION, SYMMETRIC_ACT_INPUT,
                           UNCORRELATED_COPY_GRADIENTS, WRITES_MEAN_ZERO_OVER_DEPTH)
from .core import Bounds, Claim, F, GRADIENT_INDEPENDENCE, LowerCredit, PROBABILITY, claim_exports

AREA = "Elementwise"
# Lean modules the generated statements import: the area's executable ops (`Ops/Elementwise.lean`; abs, exp, leaky
# ReLU, sqrt: `Ops/ElementwiseVjp.lean`; exact GELU: `OpsReal/Gelu.lean`; tanh GELU: `Ops/GeluTanh.lean`;
# bounded_decay, softplus: `Ops/Gates.lean`)
LEAN_IMPORTS: tuple[str, ...] = ("Mathlib.Basic.Real.Sign", "Mathlib.Probability.CDF",
                                 "Mathlib.Probability.Distributions.Gaussian.Real",
                                 "Mathlib.Probability.Independence.Integration",
                                 "TensorEngine.Ops.ElementwiseVjp",
                                 "TensorEngine.OpsReal.Gelu", "TensorEngine.Ops.GeluTanh", "TensorEngine.Ops.Gates",
                                 "TensorEngine.Serves")
LEAN_OPENS = ("MeasureTheory", "ProbabilityTheory")

# ----- activations ---------------------------------------------------------------------------------------

ACT_RELU_FORWARD = Claim(
    name="act_relu_forward",
    bounds=Bounds.EXACT,
    used_by="rules.forward (act, relu: output scale = input scale)",
    statement=("ReLU as executed (`Ops.relu`: max(x, 0); `torch_ops.act(x, 'relu')`). It is positively "
               "homogeneous, relu(c z) = c relu(z) for c >= 0, so scaling the input by N^x scales the output by "
               "exactly the same factor whatever the input's distribution: exponent x (deterministic). Its "
               "Gaussian second moment is decided by the verified core (`Core/Moment.lean`)."),
    terms=((("x", F(1)),),),
    lean_identity="""
∀ (c z : ℝ) (hd_nonnegative_rescaling : 0 ≤ c), Ops.relu (c * z) = c * Ops.relu z
""",
    lean_scaling="""
∀ (N ξ : ℝ), 0 < N → (N ^ ξ) ^ 2 = (N ^ ({c0_x} * ξ)) ^ 2
""",
)

ACT_GELU_EXACT = Claim(
    name="act_gelu_exact",
    used_by=("the gelu conjuncts of act_bounded_forward / act_backward_adjoint / act_backward / act_lipschitz / "
             "act_gaussian_moments and act_lower's gelu claims (what `Ops.gelu` and `Ops.geluVjp` are over ℝ)"),
    statement=("Exact GELU as executed (`Ops.gelu`: x (1/2) (1 + erf(x sqrt(1/2))), ATen's formula for "
               "`F.gelu(approximate='none')`; `Ops.geluVjp`: ATen's GeluBackward dy (cdf + x pdf), cdf = (1/2)(1 + "
               "erf(x sqrt(1/2))), pdf = (2/sqrt(pi)) sqrt(1/2) (1/2) exp(-x^2/2)). Over the reals the error function "
               "is the true one, written through Mathlib's standard normal CDF Phi = `cdf (gaussianReal 0 1)` (Mathlib "
               "has no erf): erf x = 2 Phi(sqrt(2) x) - 1, so gelu x = x Phi(x). Proved: Phi' = phi, the standard "
               "normal density `gaussianPDFReal 0 1` (Phi is the integral of phi over (-inf, x]: "
               "`Gelu.normCdf_eq_integral`); the executed "
               "backward is dy (Phi(x) + x phi(x)) = dy gelu'(x) (HasDerivAt); -1/4 <= gelu' <= 5/4 (|x| phi(x) <= "
               "1/4; the true range is about [-0.129, 1.129]); gelu'(-x) = 1 - gelu'(x) and Phi(-x) = 1 - Phi(x). "
               "On Float, Lean's core has no erf: `Ops.floatErf` (formal/TensorEngine/Ops/Gelu.lean) computes it "
               "(Maclaurin series for |t| < 1, Laplace's continued fraction for erfc on 1 <= |t| < 6, +-1 beyond); "
               "that algorithm is validated numerically only, not proved (tests/test_lean_differential_elementwise.py: "
               "within ~2e-16 of torch on a dense grid, forward and backward), as Float rounding is for every op. "
               "Deterministic. No exponent reading."),
    terms=(),
    lean_identity="""
(∀ x : ℝ, (Ops.ScalarErf.erf x : ℝ) = 2 * cdf (gaussianReal 0 1) (Real.sqrt 2 * x) - 1) ∧
  (∀ x : ℝ, Ops.gelu x = x * cdf (gaussianReal 0 1) x) ∧
  (∀ x : ℝ, HasDerivAt (cdf (gaussianReal 0 1)) (gaussianPDFReal 0 1 x) x) ∧
  (∀ dy x : ℝ, Ops.geluVjp dy x = dy * (cdf (gaussianReal 0 1) x + x * gaussianPDFReal 0 1 x)) ∧
  (∀ x : ℝ, HasDerivAt (fun y : ℝ => Ops.gelu y) (Ops.geluVjp 1 x) x) ∧
  (∀ x : ℝ, cdf (gaussianReal 0 1) (-x) = 1 - cdf (gaussianReal 0 1) x) ∧
  (∀ x : ℝ, -(1 / 4) ≤ Ops.geluVjp 1 x ∧ Ops.geluVjp 1 x ≤ 5 / 4) ∧
  (∀ x : ℝ, Ops.geluVjp 1 (-x) = 1 - Ops.geluVjp 1 x)
""",
)

ACT_BOUNDED_FORWARD = Claim(
    name="act_bounded_forward",
    bounds=Bounds.UPPER,
    terms_kind="bound",
    used_by=("rules.forward (act: tanh, silu, gelu, relu6, hardswish; the BOUNDED_INPUT requirement that the input be "
             "O(1))"),
    statement=("tanh, SiLU, exact GELU, ReLU6 and hardswish as executed (`Ops.tanhAct`, `Ops.silu`, `Ops.gelu` = x "
               "Phi(x), Phi the standard normal CDF, `act_gelu_exact`; `Ops.relu6` = min(max(x, 0), 6); "
               "`Ops.hardswish` = x min(max(x + 3, 0), 6) / 6). "
               "Per entry, deterministic: |tanh z| <= |z|, |tanh z| <= 1, |tanh z| >= |z| / (1 + |z|); "
               "|silu z| <= |z|, |silu z| >= |z| / (1 + exp|z|); |gelu z| <= |z|, |gelu z| >= |z| Phi(-|z|); "
               "|relu6 z| <= |z|, |relu6 z| <= 6; |hardswish z| <= |z|, |hardswish z| >= |z| (1/2 - |z| / 6). "
               "Hence for a vector with every entry "
               "bounded by R: ms(x) / (1 + R)^2 <= ms(tanh x) <= min(ms(x), 1), "
               "ms(x) / (1 + exp R)^2 <= ms(silu x) <= ms(x), Phi(-R)^2 ms(x) <= ms(gelu x) <= ms(x), "
               "ms(relu6 x) <= ms(x) and ms(hardswish x) <= ms(x), with (1/2 - R/6)^2 ms(x) <= ms(hardswish x) "
               "when R <= 3 (ms = mean square). relu6 has no deterministic lower bound (it is 0 on z <= 0, so an "
               "all-negative input gives 0), nor has hardswish for R >= 3 (0 on z <= -3): for them the rule's [x] "
               "is an upper bound only. So for an O(1)-bounded input "
               "the output's scale is at most the input's (exponent x: the rule's [x]), up to constants both ways "
               "for tanh, silu and gelu; for a large "
               "input tanh saturates at 1 (so [x] is only right for x <= 0, which is the BOUNDED_INPUT "
               "requirement). The two-sided bounds need |x_i| <= R for every entry; a Gaussian input has "
               "unbounded entries, which this claim does not cover (it needs a tail bound; for a Gaussian input "
               "see act_silu_lower / act_gelu_lower / act_relu6_lower / act_hardswish_lower)."),
    terms=((("x", F(1)),),),
    lean_identity="""
(∀ z : ℝ, |Ops.tanhAct z| ≤ |z| ∧ |Ops.tanhAct z| ≤ 1 ∧ |z| / (1 + |z|) ≤ |Ops.tanhAct z|) ∧
  (∀ z : ℝ, |Ops.silu z| ≤ |z| ∧ |z| / (1 + Real.exp |z|) ≤ |Ops.silu z|) ∧
  (∀ z : ℝ, |Ops.gelu z| ≤ |z| ∧ |z| * cdf (gaussianReal 0 1) (-|z|) ≤ |Ops.gelu z|) ∧
  (∀ z : ℝ, |Ops.relu6 z| ≤ |z| ∧ |Ops.relu6 z| ≤ 6) ∧
  (∀ z : ℝ, |Ops.hardswish z| ≤ |z| ∧ |z| * (1 / 2 - |z| / 6) ≤ |Ops.hardswish z|) ∧
  ∀ (n : ℕ) (R : ℝ) (x : Fin n → ℝ) (hd_entry_bound : ∀ i, |x i| ≤ R),
    Ops.meanSquare n (fun i => Ops.tanhAct (x i)) ≤ Ops.meanSquare n x ∧
    Ops.meanSquare n (fun i => Ops.tanhAct (x i)) ≤ 1 ∧
    Ops.meanSquare n x / (1 + R) ^ 2 ≤ Ops.meanSquare n (fun i => Ops.tanhAct (x i)) ∧
    Ops.meanSquare n (fun i => Ops.silu (x i)) ≤ Ops.meanSquare n x ∧
    Ops.meanSquare n x / (1 + Real.exp R) ^ 2 ≤ Ops.meanSquare n (fun i => Ops.silu (x i)) ∧
    Ops.meanSquare n (fun i => Ops.gelu (x i)) ≤ Ops.meanSquare n x ∧
    cdf (gaussianReal 0 1) (-R) ^ 2 * Ops.meanSquare n x ≤ Ops.meanSquare n (fun i => Ops.gelu (x i)) ∧
    Ops.meanSquare n (fun i => Ops.relu6 (x i)) ≤ Ops.meanSquare n x ∧
    Ops.meanSquare n (fun i => Ops.hardswish (x i)) ≤ Ops.meanSquare n x ∧
    (R ≤ 3 → (1 / 2 - R / 6) ^ 2 * Ops.meanSquare n x ≤ Ops.meanSquare n (fun i => Ops.hardswish (x i)))
""",
    lean_scaling="""
∀ (N ξ : ℝ), 0 < N →
  (N ^ ξ) ^ 2 = (N ^ ({c0_x} * ξ)) ^ 2
""",
)

ACT_SIGMOID_FORWARD = Claim(
    name="act_sigmoid_forward",
    bounds=Bounds.EXACT,
    used_by="primitives.act.Act.rule_set (the forward rule of sigmoid, `Activation.forward_claim`)",
    statement=("The sigmoid as executed (`Ops.sigmoid`: 1 / (1 + exp(-x))) is strictly between 0 and 1 and, per "
               "entry, sigmoid(z) >= 1 / (1 + exp|z|); so for a vector with every entry bounded by R (and "
               "n > 0): 1 / (1 + exp R)^2 <= ms(sigmoid x) <= 1. From the mean square alone (what the rule reads: "
               "an input of exponent <= 0 has ms(x) <= M): at most n M / (2M + 1) < n / 2 entries have x_i^2 > "
               "2M + 1 (Markov), so ms(sigmoid x) >= (1 / (1 + exp sqrt(2M + 1)))^2 / 2. The output's scale is "
               "therefore Theta(1) (exponent 0) for every O(1) input: sigmoid(0) = 1/2, it does NOT shrink with a small "
               "input (the forward rule reads this exponent 0; for the change dsigmoid ~ dx / 4 the delta "
               "rule's [dx] is right). "
               "Deterministic."),
    terms=((),),
    lean_identity="""
(∀ z : ℝ, 0 < Ops.sigmoid z ∧ Ops.sigmoid z < 1 ∧ 1 / (1 + Real.exp |z|) ≤ Ops.sigmoid z) ∧
  (∀ (n : ℕ) (R : ℝ) (x : Fin n → ℝ) (hr_at_least_one_term : 0 < n) (hd_entry_bound : ∀ i, |x i| ≤ R),
    1 / (1 + Real.exp R) ^ 2 ≤ Ops.meanSquare n (fun i => Ops.sigmoid (x i)) ∧
    Ops.meanSquare n (fun i => Ops.sigmoid (x i)) ≤ 1) ∧
  ∀ (n : ℕ) (M : ℝ) (x : Fin n → ℝ) (hr_at_least_one_term : 0 < n) (hd_mean_square_bound : Ops.meanSquare n x ≤ M),
    (1 / (1 + Real.exp (Real.sqrt (2 * M + 1)))) ^ 2 / 2 ≤ Ops.meanSquare n (fun i => Ops.sigmoid (x i))
""",
    lean_scaling="""
∀ (N : ℝ), 0 < N → (N ^ (0 : ℝ)) ^ 2 = 1
""",
)

ACT_HARDSIGMOID_FORWARD = Claim(
    name="act_hardsigmoid_forward",
    bounds=Bounds.EXACT,
    used_by=("rules.forward (act, hardsigmoid: a nonzero bounded output has exponent zero); the symmetric-law lower "
             "bound is the per-entry step of the 'symmetric activation input' reading, discharged where "
             "`measurable.symmetric_input` certifies the input"),
    statement=("Hard-sigmoid as executed (`Ops.hardSigmoid`) is clamp(x / 6 + 1/2, 0, 1): per entry 0 <= "
               "hardsigmoid(z) <= 1, so the output's mean square is at most 1 whatever the input's law (the forward "
               "rule's exponent 0 as an upper bound, deterministic), and its value at zero is 1/2. Under any "
               "symmetric input law (z =d -z; the Gaussian N(0, v) among them) pairing z with -z gives "
               "1/4 <= E[hardsigmoid(z)^2] <= 1 (h(z) + h(-z) = 1, so h(z)^2 + h(-z)^2 >= 1/2). Thus even the "
               "degenerate shrinking-input witness z = 0 has second moment 1/4, so under a symmetric law the forward "
               "exponent is zero; there is no deterministic lower bound (entries <= -3 give 0)."),
    terms=((),),
    lean_identity="""
(∀ z : ℝ, 0 ≤ Ops.hardSigmoid z ∧ Ops.hardSigmoid z ≤ 1) ∧
  Ops.hardSigmoid (0 : ℝ) = 1 / 2 ∧
  ∀ (μ : Measure ℝ) (hd_probability_space : IsProbabilityMeasure μ)
    (hp_symmetric_activation_input : μ.map (fun z => -z) = μ),
    1 / 4 ≤ ∫ z, (Ops.hardSigmoid z) ^ 2 ∂μ ∧ ∫ z, (Ops.hardSigmoid z) ^ 2 ∂μ ≤ 1
""",
    lean_scaling="""
∀ (N : ℝ), 0 < N → (N ^ (0 : ℝ)) ^ 2 = 1
""",
    rests=(SYMMETRIC_ACT_INPUT,),
)

ACT_ABS_FORWARD = Claim(
    name="act_abs_forward",
    bounds=Bounds.EXACT,
    used_by="rules.forward (act, abs: output scale = input scale)",
    statement=("abs as executed (`Ops.absAct` = |x|; `torch_ops.act(x, 'abs')`). It is positively homogeneous, |c "
               "z| = c |z| for c >= 0, so scaling the input by N^x scales the output by exactly the same factor "
               "whatever the input's distribution: exponent x (deterministic). And |z|^2 = z^2 for every z, so "
               "ms(|x|) = ms(x) for every input (deterministic). Its Gaussian second moment is decided by the verified "
               "core (`Core/Moment.lean`)."),
    terms=((("x", F(1)),),),
    lean_identity="""
(∀ (c z : ℝ) (hd_nonnegative_rescaling : 0 ≤ c), Ops.absAct (c * z) = c * Ops.absAct z) ∧
  ∀ z : ℝ, Ops.absAct z ^ 2 = z ^ 2
""",
    lean_scaling="""
∀ (N ξ : ℝ), 0 < N → (N ^ ξ) ^ 2 = (N ^ ({c0_x} * ξ)) ^ 2
""",
)


ACT_LEAKY_RELU_FORWARD = Claim(
    name="act_leaky_relu_forward",
    bounds=Bounds.EXACT,
    used_by=("rules.forward (act, leaky_relu: output scale = input scale), at every negative slope s the engine runs "
             "(activations.Parameter)"),
    statement=("Leaky ReLU at negative slope s as executed (`Ops.leakyRelu s`: x for x > 0, x s else; F.leaky_relu). "
               "For every s (one statement for the family): (1) it is positively homogeneous, phi(c z) = c phi(z) for "
               "c >= 0, so an input N^x u (u's law fixed) gives the output N^x phi(u); (2) for 0 <= s <= 1: s^2 z^2 <= phi(z)^2 <= z^2 for every z, so s^2 ms(x) <= "
               "ms(phi(x)) <= ms(x) for every input whatever its distribution: exponent x, attained within s^2 when "
               "s > 0 (deterministic; at s = 0 only the upper bound, relu's lower one needs the input's law). Its Gaussian "
               "second moment is decided by the verified core (`Core/Moment.lean`)."),
    terms=((("x", F(1)),),),
    lean_identity="""
(∀ s : ℝ, ∀ (c z : ℝ) (hd_nonnegative_rescaling : 0 ≤ c), Ops.leakyRelu s (c * z) = c * Ops.leakyRelu s z) ∧
  ∀ (s : ℝ) (hf_leaky_slope : 0 ≤ s)
    (hf_leaky_slope : s ≤ 1), ∀ z : ℝ, s ^ 2 * z ^ 2 ≤ Ops.leakyRelu s z ^ 2 ∧ Ops.leakyRelu s z ^ 2 ≤ z ^ 2
""",
    lean_scaling="""
∀ (N ξ : ℝ), 0 < N → (N ^ ξ) ^ 2 = (N ^ ({c0_x} * ξ)) ^ 2
""",
)

ACT_EXP_FORWARD = Claim(
    name="act_exp_forward",
    bounds=Bounds.EXACT,
    used_by="rules.forward (act, exp: a nonzero output on a bounded input range has exponent zero)",
    statement=("exp as executed (`Ops.Scalar.exp` = Real.exp; torch.exp) is positive with exp 0 = 1 and, per entry, "
               "e^-R <= exp z <= e^R for |z| <= R; so for a vector with every entry bounded by R (n > 0): e^(-2R) <= "
               "ms(exp x) <= e^(2R). On a bounded input range (`assumptions.bounded_input_range`, the BOUNDED_INPUT "
               "requirement) the output's scale is therefore O(1), exponent 0, also for a shrinking input (exp x -> "
               "1). Deterministic."),
    terms=((),),
    lean_identity="""
Ops.Scalar.exp (0 : ℝ) = 1 ∧ (∀ z : ℝ, 0 < Ops.Scalar.exp z) ∧
  ∀ (n : ℕ) (R : ℝ) (x : Fin n → ℝ) (hr_at_least_one_term : 0 < n) (hp_bounded_input_range : ∀ i, |x i| ≤ R),
    Real.exp (-R) ^ 2 ≤ Ops.meanSquare n (fun i => Ops.Scalar.exp (x i)) ∧
    Ops.meanSquare n (fun i => Ops.Scalar.exp (x i)) ≤ Real.exp R ^ 2
""",
    lean_scaling="""
∀ (N : ℝ), 0 < N → (N ^ (0 : ℝ)) ^ 2 = 1
""",
)

ACT_EXP_LIPSCHITZ = Claim(
    name="act_exp_lipschitz",
    bounds=Bounds.EXACT,
    used_by="rules.delta (act, exp: the output's change is bounded by the input's on a bounded range)",
    statement=("exp is e^R-Lipschitz on [-R, R]: |exp a - exp b| <= e^R |a - b| for |a|, |b| <= R (the mean value "
               "theorem, exp' = exp <= e^R there), and |exp a - exp b| >= e^-R |a - b| (exp' >= e^-R). Hence for a "
               "change d keeping every entry in the range: e^(-2R) ms(d) <= ms(exp(x + d) - exp x) <= e^(2R) ms(d), "
               "attained within e^(4R). Deterministic. exp is not Lipschitz on the reals, so the delta rule's [dx] "
               "rests on the range (`assumptions.bounded_input_range`)."),
    terms=((("dx", F(1)),),),
    lean_identity="""
∀ (n : ℕ) (R : ℝ) (x d : Fin n → ℝ) (hp_bounded_input_range : ∀ i, |x i| ≤ R ∧ |x i + d i| ≤ R),
  Real.exp (-R) ^ 2 * Ops.meanSquare n d
      ≤ Ops.meanSquare n (fun i => Ops.Scalar.exp (x i + d i) - Ops.Scalar.exp (x i)) ∧
    Ops.meanSquare n (fun i => Ops.Scalar.exp (x i + d i) - Ops.Scalar.exp (x i))
      ≤ Real.exp R ^ 2 * Ops.meanSquare n d
""",
    lean_scaling="""
∀ (N δ : ℝ), 0 < N → (N ^ δ) ^ 2 = (N ^ ({c0_dx} * δ)) ^ 2
""",
)

ACT_EXP_BACKWARD = Claim(
    name="act_exp_backward",
    bounds=Bounds.EXACT,
    used_by="rules.backward (act, exp: the input's gradient is the output's times exp of the input)",
    statement=("The derivative of exp is exp (HasDerivAt), so its executed backward `Ops.expVjp` (torch's dy * exp(x)) "
               "is dy * exp x, and exp x is at most e^R on |x| <= R. So for every entry of x in the range: e^(-2R) "
               "ms(dy) <= ms(expVjp(dy, x)) <= e^(2R) ms(dy), attained "
               "within e^(4R). Deterministic. The rule's [g] rests on the range (`assumptions.bounded_input_range`)."),
    terms=((("g", F(1)),),),
    lean_identity="""
(∀ z : ℝ, HasDerivAt Real.exp (Real.exp z) z) ∧ (∀ dy z : ℝ, Ops.expVjp dy z = dy * Real.exp z) ∧
  ∀ (n : ℕ) (R : ℝ) (dy x : Fin n → ℝ) (hp_bounded_input_range : ∀ i, |x i| ≤ R),
    Real.exp (-R) ^ 2 * Ops.meanSquare n dy ≤ Ops.meanSquare n (fun i => Ops.expVjp (dy i) (x i)) ∧
      Ops.meanSquare n (fun i => Ops.expVjp (dy i) (x i)) ≤ Real.exp R ^ 2 * Ops.meanSquare n dy
""",
    lean_scaling="""
∀ (N γ : ℝ), 0 < N → (N ^ γ) ^ 2 = (N ^ ({c0_g} * γ)) ^ 2
""",
)

# a claim per entry, in expectation: over a probability law
_PER_ENTRY_LAW = "∀ {Ω : Type*} [MeasurableSpace Ω] (P : Measure Ω) [hd_probability_space : IsProbabilityMeasure P]"

# exp on a sub-Gaussian input (`assumptions.subgaussian_input`): per entry, in expectation, under the MGF bound
# E e^(lambda x) <= e^(lambda^2 v / 2) at the fixed lambda each reading needs
ACT_EXP_SUBGAUSSIAN_FORWARD = Claim(
    name="act_exp_subgaussian_forward",
    bounds=Bounds.EXACT,
    used_by="rules.forward (act, exp on a sub-Gaussian input: exponent zero)",
    statement=("exp as executed (`Ops.Scalar.exp`) of a real random variable x with E e^(2x) <= e^(2v) and "
               "E e^(-2x) <= e^(2v) (the sub-Gaussian MGF bound at lambda = 2 and -2, proxy v) and E|x| finite: "
               "-v <= E x and e^(2 E x) <= E[exp(x)^2] <= e^(2v). Upper: exp(x)^2 = e^(2x). Lower: Jensen "
               "(e^y >= e^m (1 + y - m) at m = 2 E x); the mean bound is Jensen at -2. So an entry's expected square "
               "is Theta(1) (exponent 0, at least e^(-2v)) for v = O(1), centred or not (a bias moves the mean; the "
               "bound at -2 keeps it at least -v). In expectation per entry; typical entries reach it only past a "
               "width crossover set by v (`assumptions.subgaussian_input`)."),
    terms=((),),
    lean_identity=_PER_ENTRY_LAW + """ (x : Ω → ℝ) (v : ℝ)
  (hr_integrable : Integrable x P) (hr_integrable : Integrable (fun ω => Real.exp (2 * x ω)) P)
  (hr_integrable : Integrable (fun ω => Real.exp (-2 * x ω)) P)
  (hp_sub_gaussian_input : mgf x P 2 ≤ Real.exp (2 * v)) (hp_sub_gaussian_input : mgf x P (-2) ≤ Real.exp (2 * v)),
    -v ≤ ∫ ω, x ω ∂P ∧ Real.exp (2 * ∫ ω, x ω ∂P) ≤ ∫ ω, Ops.Scalar.exp (x ω) ^ 2 ∂P ∧
      ∫ ω, Ops.Scalar.exp (x ω) ^ 2 ∂P ≤ Real.exp (2 * v)
""",
    lean_scaling="""
∀ (N : ℝ), 0 < N → (N ^ (0 : ℝ)) ^ 2 = 1
""",
)

ACT_EXP_SUBGAUSSIAN_CHANGE = Claim(
    name="act_exp_subgaussian_change",
    bounds=Bounds.EXACT,
    used_by="rules.delta (act, exp on a sub-Gaussian input: the output's change has the input change's exponent)",
    statement=("For real random variables x (the input) and d (its change) with E e^(4x), E e^(-4x), "
               "E e^(4(x + d)), E e^(-4(x + d)) all <= e^(8v) (the MGF bound at lambda = 4 and -4 for the input and "
               "the changed input) and E d^4 <= k^2 (E d^2)^2 (the change's kurtosis at most k^2), with "
               "D = exp(x + d) - exp x: E D^2 <= 4 k e^(4v) E d^2 and E d^2 <= 2 k e^(4v) E D^2, and E D^2 is finite. "
               "Upper: |e^a - e^b| <= |a - b| (e^a + e^b) (exp is convex), so D^2 <= 2 d^2 (e^(2x) + e^(2(x+d))), "
               "and E[d^2 e^(2y)] <= sqrt(E d^4) sqrt(E e^(4y)) (Cauchy-Schwarz, by AM-GM). Lower: |e^a - e^b| >= "
               "|a - b| e^(min(a, b)), so d^2 <= D^2 (e^(-2x) + e^(-2(x+d))) and 2 t d^2 <= t^2 D^2 + d^2 (e^(-2x) + "
               "e^(-2(x+d))) for t > 0, the same Cauchy-Schwarz bound at y = -x, -(x + d). So the change's "
               "exponent is attained for v, k = O(1); no decorrelation of d from x needed. In expectation per entry."),
    terms=((("dx", F(1)),),),
    lean_identity=_PER_ENTRY_LAW + """ (x d : Ω → ℝ) (v k : ℝ)
  (hr_measurable : AEMeasurable x P) (hr_measurable : AEMeasurable d P)
  (hr_integrable : Integrable (fun ω => d ω ^ 4) P)
  (hr_integrable : Integrable (fun ω => Real.exp (4 * x ω)) P)
  (hr_integrable : Integrable (fun ω => Real.exp (4 * (x ω + d ω))) P)
  (hr_integrable : Integrable (fun ω => Real.exp (-4 * x ω)) P)
  (hr_integrable : Integrable (fun ω => Real.exp (-4 * (x ω + d ω))) P)
  (hp_sub_gaussian_input : mgf x P 4 ≤ Real.exp (8 * v)) (hp_sub_gaussian_input : mgf (fun ω => x ω + d ω) P 4 ≤ Real.exp (8 * v))
  (hp_sub_gaussian_input : mgf x P (-4) ≤ Real.exp (8 * v)) (hp_sub_gaussian_input : mgf (fun ω => x ω + d ω) P (-4) ≤ Real.exp (8 * v))
  (hp_sub_gaussian_input : 0 ≤ k) (hp_sub_gaussian_input : ∫ ω, d ω ^ 4 ∂P ≤ k ^ 2 * (∫ ω, d ω ^ 2 ∂P) ^ 2),
    Integrable (fun ω => (Ops.Scalar.exp (x ω + d ω) - Ops.Scalar.exp (x ω)) ^ 2) P ∧
    ∫ ω, (Ops.Scalar.exp (x ω + d ω) - Ops.Scalar.exp (x ω)) ^ 2 ∂P ≤ 4 * k * Real.exp (4 * v) * ∫ ω, d ω ^ 2 ∂P ∧
    ∫ ω, d ω ^ 2 ∂P
      ≤ 2 * k * Real.exp (4 * v) * ∫ ω, (Ops.Scalar.exp (x ω + d ω) - Ops.Scalar.exp (x ω)) ^ 2 ∂P
""",
    lean_scaling="""
∀ (N δ : ℝ), 0 < N → (N ^ δ) ^ 2 = (N ^ ({c0_dx} * δ)) ^ 2
""",
)

ACT_EXP_SUBGAUSSIAN_BACKWARD = Claim(
    name="act_exp_subgaussian_backward",
    bounds=Bounds.EXACT,
    used_by="rules.backward (act, exp on a sub-Gaussian input: the input's gradient has the output gradient's scale)",
    statement=("exp's executed backward `Ops.expVjp` (dy exp x) on a square-integrable output gradient g "
               "independent of the input x, "
               "with E e^(2x) <= e^(2v) and E e^(-2x) <= e^(2v) (the MGF bound at lambda = 2 and -2) and E|x| "
               "finite: E[expVjp(g, x)^2] = E g^2 E[exp(x)^2] exactly, so e^(2 E x) E g^2 <= E[expVjp(g, x)^2] <= "
               "e^(2v) E g^2 (Jensen and the MGF bound, as act_exp_subgaussian_forward), with -v <= E x (Jensen at "
               "-2): the gradient's exponent, attained (at least e^(-2v) E g^2) for v = O(1), centred or not. The "
               "independence is the premise act_backward_lower also reads. In expectation per entry."),
    terms=((("g", F(1)),),),
    lean_identity=_PER_ENTRY_LAW + """ (g x : Ω → ℝ) (v : ℝ)
  (hp_activation_gradient_independence : IndepFun g x P) (hr_memlp_two : MemLp g 2 P) (hr_integrable : Integrable x P)
  (hr_integrable : Integrable (fun ω => Real.exp (2 * x ω)) P)
  (hr_integrable : Integrable (fun ω => Real.exp (-2 * x ω)) P)
  (hp_sub_gaussian_input : mgf x P 2 ≤ Real.exp (2 * v)) (hp_sub_gaussian_input : mgf x P (-2) ≤ Real.exp (2 * v)),
    ∫ ω, Ops.expVjp (g ω) (x ω) ^ 2 ∂P = (∫ ω, g ω ^ 2 ∂P) * ∫ ω, Ops.Scalar.exp (x ω) ^ 2 ∂P ∧
    -v ≤ ∫ ω, x ω ∂P ∧
    Real.exp (2 * ∫ ω, x ω ∂P) * ∫ ω, g ω ^ 2 ∂P ≤ ∫ ω, Ops.expVjp (g ω) (x ω) ^ 2 ∂P ∧
    ∫ ω, Ops.expVjp (g ω) (x ω) ^ 2 ∂P ≤ Real.exp (2 * v) * ∫ ω, g ω ^ 2 ∂P
""",
    lean_scaling="""
∀ (N γ : ℝ), 0 < N → (N ^ γ) ^ 2 = (N ^ ({c0_g} * γ)) ^ 2
""",
    rests=(ACT_GRADIENT_INDEPENDENCE,),
)

# exp on a nonpositive input (`assumptions.nonpositive_input`): exp' = exp <= 1 there, at every step
ACT_EXP_NONPOSITIVE_FORWARD = Claim(
    name="act_exp_nonpositive_forward",
    bounds=Bounds.EXACT,
    used_by="rules.forward (act, exp on a nonpositive input: exponent zero)",
    statement=("exp as executed (`Ops.Scalar.exp` = Real.exp) maps z <= 0 into (0, 1], so ms(exp x) <= 1 for every "
               "vector of nonpositive entries. From the mean square alone (what the rule reads: an input of exponent "
               "<= 0 has ms(x) <= M): at most n M / (2M + 1) < n / 2 entries have x_i^2 > 2M + 1 (Markov), and the "
               "others have exp(x_i) >= e^-sqrt(2M + 1), so ms(exp x) >= e^(-2 sqrt(2M + 1)) / 2. The output's "
               "scale is therefore Theta(1) (exponent 0) for every O(1) nonpositive input, also a shrinking one "
               "(exp x -> 1), with no range bound below. Deterministic."),
    terms=((),),
    lean_identity="""
(∀ (z : ℝ) (hf_nonpositive_input : z ≤ 0), 0 < Ops.Scalar.exp z ∧ Ops.Scalar.exp z ≤ 1) ∧
  ∀ (n : ℕ) (M : ℝ) (x : Fin n → ℝ) (hr_at_least_one_term : 0 < n)
    (hf_nonpositive_input : ∀ i, x i ≤ 0) (hp_nonpositive_input : Ops.meanSquare n x ≤ M),
    Real.exp (-Real.sqrt (2 * M + 1)) ^ 2 / 2 ≤ Ops.meanSquare n (fun i => Ops.Scalar.exp (x i)) ∧
    Ops.meanSquare n (fun i => Ops.Scalar.exp (x i)) ≤ 1
""",
    lean_scaling="""
∀ (N : ℝ), 0 < N → (N ^ (0 : ℝ)) ^ 2 = 1
""",
)

ACT_EXP_NONPOSITIVE_CHANGE = Claim(
    name="act_exp_nonpositive_change",
    bounds=Bounds.UPPER,
    used_by="rules.delta (act, exp on a nonpositive input: the output's change is at most the input's)",
    statement=("exp is 1-Lipschitz on (-inf, 0]: |exp a - exp b| <= |a - b| for a, b <= 0 (exp a - exp b = "
               "exp b (e^(a-b) - 1) <= (a - b) exp a for b <= a, and exp a <= 1). So for a change d keeping every "
               "entry nonpositive, ms(exp(x + d) - exp x) <= ms(d). Deterministic; no lower bound (an entry driven "
               "to -inf stops moving), so the rule's [dx] is an upper bound here."),
    terms=((("dx", F(1)),),),
    lean_identity="""
∀ (n : ℕ) (x d : Fin n → ℝ) (hf_nonpositive_input : ∀ i, x i ≤ 0 ∧ x i + d i ≤ 0),
  Ops.meanSquare n (fun i => Ops.Scalar.exp (x i + d i) - Ops.Scalar.exp (x i)) ≤ Ops.meanSquare n d
""",
    lean_scaling="""
∀ (N δ : ℝ), 0 < N → (N ^ δ) ^ 2 = (N ^ ({c0_dx} * δ)) ^ 2
""",
)

ACT_EXP_NONPOSITIVE_BACKWARD = Claim(
    name="act_exp_nonpositive_backward",
    bounds=Bounds.EXACT,
    used_by="rules.backward (act, exp on a nonpositive input: the input's gradient has the output gradient's scale)",
    statement=("exp's executed backward `Ops.expVjp` (torch's dy * exp(x)) is dy exp x, and 0 < exp x <= 1 on "
               "x <= 0, so ms(expVjp(dy, x)) <= ms(dy) for every input of nonpositive entries (deterministic, over a "
               "vector). Lower, in expectation for every entry (a random variable, not a vector): an output gradient "
               "entry g independent of a nonpositive input entry x with E x^2 <= M (the bounded-input requirement, "
               "read per entry): E[expVjp(g, x)^2] = E g^2 E[exp(x)^2], and "
               "exp(x)^2 >= e^(-2 sqrt(2M + 1)) (1 - x^2 / (2M + 1)) pointwise (the right side is <= 0 past "
               "|x| = sqrt(2M + 1)), so E[exp(x)^2] >= e^(-2 sqrt(2M + 1)) (M + 1) / (2M + 1) >= "
               "e^(-2 sqrt(2M + 1)) / 2: the gradient's exponent, attained for M = O(1). The independence is the "
               "premise act_backward_lower and act_exp_subgaussian_backward read."),
    terms=((("g", F(1)),),),
    lean_identity=("""
(∀ dy z : ℝ, Ops.expVjp dy z = dy * Real.exp z) ∧
  (∀ (n : ℕ) (dy x : Fin n → ℝ) (hf_nonpositive_input : ∀ i, x i ≤ 0),
    Ops.meanSquare n (fun i => Ops.expVjp (dy i) (x i)) ≤ Ops.meanSquare n dy) ∧
  """ + _PER_ENTRY_LAW + """ (g x : Ω → ℝ) (M : ℝ)
    (hp_activation_gradient_independence : IndepFun g x P) (hr_memlp_two : MemLp g 2 P)
    (hr_measurable : AEMeasurable x P) (hf_nonpositive_input : ∀ ω, x ω ≤ 0)
    (hr_integrable : Integrable (fun ω => x ω ^ 2) P) (hp_nonpositive_input : ∫ ω, x ω ^ 2 ∂P ≤ M),
      ∫ ω, Ops.expVjp (g ω) (x ω) ^ 2 ∂P = (∫ ω, g ω ^ 2 ∂P) * ∫ ω, Ops.Scalar.exp (x ω) ^ 2 ∂P ∧
      Real.exp (-Real.sqrt (2 * M + 1)) ^ 2 / 2 * ∫ ω, g ω ^ 2 ∂P ≤ ∫ ω, Ops.expVjp (g ω) (x ω) ^ 2 ∂P
"""),
    lean_scaling="""
∀ (N γ : ℝ), 0 < N → (N ^ γ) ^ 2 = (N ^ ({c0_g} * γ)) ^ 2
""",
    rests=(ACT_GRADIENT_INDEPENDENCE,),
)

ACT_SQRT_FORWARD = Claim(
    name="act_sqrt_forward",
    bounds=Bounds.UPPER,
    used_by="rules.forward (act, sqrt: a nonzero output of an input floored at m > 0 has exponent zero)",
    statement=("sqrt as executed (`Ops.sqrtAct`: torch.sqrt) squares back to its nonnegative input, so ms(sqrt x) = "
               "mean(x); for a vector with every entry at least m > 0 (n > 0): m <= ms(sqrt x) and ms(sqrt x)^2 = "
               "mean(x)^2 <= ms(x). On an O(1) input floored at a positive constant "
               "(`assumptions.positive_input_floor`, "
               "the BOUNDED_INPUT requirement) the output's scale is therefore O(1), exponent 0. Deterministic."),
    terms=((),),
    lean_identity="""
(∀ (z : ℝ) (hf_positive_input_floor : 0 ≤ z), Ops.sqrtAct z ^ 2 = z) ∧
  ∀ (n : ℕ) (m : ℝ) (x : Fin n → ℝ) (hr_at_least_one_term : 0 < n)
    (hf_positive_input_floor : 0 < m) (hf_positive_input_floor : ∀ i, m ≤ x i),
    m ≤ Ops.meanSquare n (fun i => Ops.sqrtAct (x i)) ∧
    Ops.meanSquare n (fun i => Ops.sqrtAct (x i)) ^ 2 ≤ Ops.meanSquare n x
""",
    lean_scaling="""
∀ (N : ℝ), 0 < N → (N ^ (0 : ℝ)) ^ 2 = 1
""",
)

ACT_SQRT_LIPSCHITZ = Claim(
    name="act_sqrt_lipschitz",
    bounds=Bounds.UPPER,
    used_by="rules.delta (act, sqrt: the output's change is bounded by the input's on an input floored at m > 0)",
    statement=("sqrt is 1 / (2 sqrt m)-Lipschitz on [m, inf), m > 0: |sqrt a - sqrt b| = |a - b| / (sqrt a + sqrt b) "
               "<= |a - b| / (2 sqrt m). Hence for a change d keeping every entry at least m: ms(sqrt(x + d) - sqrt x) "
               "<= ms(d) / (4 m). Deterministic; an upper bound (sqrt' >= 1 / (2 sqrt M) only on a bounded range "
               "[m, M]). sqrt is not Lipschitz at 0, so the delta rule's [dx] rests on the floor "
               "(`assumptions.positive_input_floor`)."),
    terms=((("dx", F(1)),),),
    lean_identity="""
∀ (n : ℕ) (m : ℝ) (x d : Fin n → ℝ) (hf_positive_input_floor : 0 < m)
  (hf_positive_input_floor : ∀ i, m ≤ x i ∧ m ≤ x i + d i),
  Ops.meanSquare n (fun i => Ops.sqrtAct (x i + d i) - Ops.sqrtAct (x i)) ≤ 1 / (4 * m) * Ops.meanSquare n d
""",
    lean_scaling="""
∀ (N δ : ℝ), 0 < N → (N ^ δ) ^ 2 = (N ^ ({c0_dx} * δ)) ^ 2
""",
)

ACT_SQRT_BACKWARD = Claim(
    name="act_sqrt_backward",
    bounds=Bounds.UPPER,
    used_by="rules.backward (act, sqrt: the input's gradient is the output's over 2 sqrt x, on an input floored at m)",
    statement=("The derivative of sqrt at x > 0 is 1 / (2 sqrt x) (HasDerivAt), which its executed backward "
               "`Ops.sqrtVjp` (torch's dy / (2 sqrt x)) multiplies the gradient by, at most 1 / (2 sqrt m) on [m, "
               "inf). "
               "So for every entry of x at least m > 0: ms(sqrtVjp(dy, x)) <= ms(dy) / (4 m). Deterministic; the "
               "rule's "
               "[g] rests on the floor (`assumptions.positive_input_floor`)."),
    terms=((("g", F(1)),),),
    lean_identity="""
(∀ (z : ℝ) (hf_positive_input_floor : 0 < z), HasDerivAt Real.sqrt (Ops.sqrtVjp 1 z) z) ∧
  ∀ (n : ℕ) (m : ℝ) (dy x : Fin n → ℝ) (hf_positive_input_floor : 0 < m) (hf_positive_input_floor : ∀ i, m ≤ x i),
    Ops.meanSquare n (fun i => Ops.sqrtVjp (dy i) (x i)) ≤ 1 / (4 * m) * Ops.meanSquare n dy
""",
    lean_scaling="""
∀ (N γ : ℝ), 0 < N → (N ^ γ) ^ 2 = (N ^ ({c0_g} * γ)) ^ 2
""",
)

ACT_BACKWARD_ADJOINT = Claim(
    name="act_backward_adjoint",
    used_by=("rules.backward (act: the executed backward maps are the vector-Jacobian products of the activations "
             "routed to act_backward, off their kinks)"),
    statement=("The executed backward maps of the activations act_backward bounds (identity's `id`, `Ops.tanhVjp`, "
               "`Ops.sigmoidVjp`, `Ops.siluVjp`, `Ops.geluVjp`, `Ops.reluVjp`, `Ops.sinVjp`, `Ops.geluTanhVjp`, "
               "`Ops.relu6Vjp`, `Ops.hardswishVjp`, `Ops.hardSigmoidVjp`, `Ops.boundedDecayVjp`, `Ops.absVjp` (dy "
               "sgn(x), torch's sgn 0 = 0), `Ops.leakyReluVjp s`; what torch autograd of `torch_ops.act` computes, "
               "checked by tests/test_lean_differential_elementwise.py) are the vector-Jacobian products of the "
               "executed activations: for every direction v, the derivative at t = 0 of t -> sum_i dy_i act(x_i + t "
               "v_i) is sum_i vjp(dy_i, x_i) v_i (HasDerivAt). Off the kinks only, where torch's subgradient choice is "
               "not a derivative: relu, abs and leaky ReLU need x_i != 0, relu6 x_i not in {0, 6}, hardswish and "
               "hardsigmoid x_i not in {-3, 3}, bounded_decay exp(-5 sigmoid(x_i)) != 1 - 2^-24 (its float32 cap). "
               "hardsigmoid's executed slope is ATen's float32 fl32(1/6) = (1 + 2^-25) / 6, so its backward is the "
               "VJP times 1 + 2^-25 (the derivative is 67108864 / 67108866 times it). Deterministic. No exponent "
               "reading."),
    terms=(),
    lean_identity="""
∀ (n : ℕ) (dy x v : Fin n → ℝ),
  HasDerivAt (fun t : ℝ => ∑ i, dy i * Ops.tanhAct (x i + t * v i))
      (∑ i, Ops.tanhVjp (dy i) (x i) * v i) 0 ∧
    HasDerivAt (fun t : ℝ => ∑ i, dy i * Ops.sigmoid (x i + t * v i))
      (∑ i, Ops.sigmoidVjp (dy i) (x i) * v i) 0 ∧
    HasDerivAt (fun t : ℝ => ∑ i, dy i * Ops.silu (x i + t * v i))
      (∑ i, Ops.siluVjp (dy i) (x i) * v i) 0 ∧
    HasDerivAt (fun t : ℝ => ∑ i, dy i * Ops.gelu (x i + t * v i))
      (∑ i, Ops.geluVjp (dy i) (x i) * v i) 0 ∧
    ((∀ i, x i ≠ 0) →
      HasDerivAt (fun t : ℝ => ∑ i, dy i * Ops.relu (x i + t * v i))
        (∑ i, Ops.reluVjp (dy i) (x i) * v i) 0) ∧
    HasDerivAt (fun t : ℝ => ∑ i, dy i * id (x i + t * v i)) (∑ i, id (dy i) * v i) 0 ∧
    HasDerivAt (fun t : ℝ => ∑ i, dy i * Ops.Scalar.sin (x i + t * v i))
      (∑ i, Ops.sinVjp (dy i) (x i) * v i) 0 ∧
    HasDerivAt (fun t : ℝ => ∑ i, dy i * Ops.geluTanh (x i + t * v i))
      (∑ i, Ops.geluTanhVjp (dy i) (x i) * v i) 0 ∧
    ((∀ i, x i ≠ 0 ∧ x i ≠ 6) →
      HasDerivAt (fun t : ℝ => ∑ i, dy i * Ops.relu6 (x i + t * v i))
        (∑ i, Ops.relu6Vjp (dy i) (x i) * v i) 0) ∧
    ((∀ i, x i ≠ -3 ∧ x i ≠ 3) →
      HasDerivAt (fun t : ℝ => ∑ i, dy i * Ops.hardswish (x i + t * v i))
        (∑ i, Ops.hardswishVjp (dy i) (x i) * v i) 0) ∧
    ((∀ i, x i ≠ -3 ∧ x i ≠ 3) →
      HasDerivAt (fun t : ℝ => ∑ i, dy i * Ops.hardSigmoid (x i + t * v i))
        (∑ i, 67108864 / 67108866 * Ops.hardSigmoidVjp (dy i) (x i) * v i) 0) ∧
    ((∀ i, Real.exp (-5 * Ops.sigmoid (x i)) ≠ 1 - 1 / 16777216) →
      HasDerivAt (fun t : ℝ => ∑ i, dy i * Ops.boundedDecay (x i + t * v i))
        (∑ i, Ops.boundedDecayVjp (dy i) (x i) * v i) 0) ∧
    ((∀ i, x i ≠ 0) →
      HasDerivAt (fun t : ℝ => ∑ i, dy i * Ops.absAct (x i + t * v i)) (∑ i, Ops.absVjp (dy i) (x i) * v i) 0) ∧
    ∀ s : ℝ, (∀ i, x i ≠ 0) →
      HasDerivAt (fun t : ℝ => ∑ i, dy i * Ops.leakyRelu s (x i + t * v i))
        (∑ i, Ops.leakyReluVjp s (dy i) (x i) * v i) 0
""",
)

# sup |vjp(1, x)| of each activation's executed backward (`activations.py` routes it to ACT_BACKWARD), one constant per
# activation, "backward_<registry name>"; hardsigmoid's is ATen's float32 slope fl32(1/6) = 11184811 / 2^26 > 1/6
ACT_BACKWARD_CONSTANTS = (
    ("backward_identity", F(1)), ("backward_relu", F(1)), ("backward_relu6", F(1)),
    ("backward_hardsigmoid", F(11184811, 2 ** 26)), ("backward_hardswish", F(3, 2)), ("backward_tanh", F(1)),
    ("backward_gelu", F(5, 4)), ("backward_gelu_tanh", F(7, 4)), ("backward_silu", F(3, 2)),
    ("backward_sigmoid", F(1, 4)), ("backward_sin", F(1)), ("backward_bounded_decay", F(5, 4)), ("backward_abs", F(1)),
    ("backward_leaky_relu", F(1)))

ACT_BACKWARD = Claim(
    name="act_backward",
    bounds=Bounds.UPPER,
    terms_kind="bound",
    used_by="rules.backward (act: gradient scale = the output gradient's)",
    statement=("The backward maps of the activations as executed (torch autograd of `torch_ops.act`, checked by "
               "tests/test_lean_differential_elementwise.py; identity's is `id`, the others `Ops.<act>Vjp`, with "
               "torch's choice at a kink: 0 at relu's, relu6's and hardsigmoid's, one side at hardswish's, half at "
               "bounded_decay's float32 cap, sgn 0 = 0 at abs's, s at leaky ReLU's) multiply dy entrywise by a factor "
               "with |factor| <= c, c = `backward_<activation>`: identity 1, relu 1, relu6 1, tanh 1, sin 1, abs 1, "
               "leaky ReLU 1 (`Ops.leakyReluVjp s` at every slope s in [0, 1]), sigmoid 1/4, hardsigmoid fl32(1/6) "
               "(ATen's float32 slope), hardswish 3/2, silu 3/2 (true sup ~1.1), gelu 5/4 (gelu' = Phi + x phi, "
               "`act_gelu_exact`), bounded_decay 5/4 (5 sigmoid' exp(-5 sigmoid)), gelu_tanh 7/4 (true sup ~1.13). "
               "Hence ms(vjp) <= c^2 ms(dy) for every dy and x. Deterministic. The rule's gradient exponent g is an "
               "upper bound; its attainment is `act_backward_lower`'s, read under 'activation gradient independence'."),
    terms=((("g", F(1)),),),
    constants=ACT_BACKWARD_CONSTANTS,
    lean_identity="""
∀ (n : ℕ) (dy x : Fin n → ℝ),
  Ops.meanSquare n (fun i => Ops.reluVjp (dy i) (x i)) ≤ {k_backward_relu} ^ 2 * Ops.meanSquare n dy ∧
  Ops.meanSquare n (fun i => Ops.tanhVjp (dy i) (x i)) ≤ {k_backward_tanh} ^ 2 * Ops.meanSquare n dy ∧
  Ops.meanSquare n (fun i => Ops.sigmoidVjp (dy i) (x i)) ≤ {k_backward_sigmoid} ^ 2 * Ops.meanSquare n dy ∧
  Ops.meanSquare n (fun i => Ops.siluVjp (dy i) (x i)) ≤ {k_backward_silu} ^ 2 * Ops.meanSquare n dy ∧
  Ops.meanSquare n (fun i => Ops.geluVjp (dy i) (x i)) ≤ {k_backward_gelu} ^ 2 * Ops.meanSquare n dy ∧
  Ops.meanSquare n (fun i => id (dy i)) ≤ {k_backward_identity} ^ 2 * Ops.meanSquare n dy ∧
  Ops.meanSquare n (fun i => Ops.relu6Vjp (dy i) (x i)) ≤ {k_backward_relu6} ^ 2 * Ops.meanSquare n dy ∧
  Ops.meanSquare n (fun i => Ops.hardSigmoidVjp (dy i) (x i))
    ≤ {k_backward_hardsigmoid} ^ 2 * Ops.meanSquare n dy ∧
  Ops.meanSquare n (fun i => Ops.hardswishVjp (dy i) (x i)) ≤ {k_backward_hardswish} ^ 2 * Ops.meanSquare n dy ∧
  Ops.meanSquare n (fun i => Ops.geluTanhVjp (dy i) (x i)) ≤ {k_backward_gelu_tanh} ^ 2 * Ops.meanSquare n dy ∧
  Ops.meanSquare n (fun i => Ops.sinVjp (dy i) (x i)) ≤ {k_backward_sin} ^ 2 * Ops.meanSquare n dy ∧
  Ops.meanSquare n (fun i => Ops.boundedDecayVjp (dy i) (x i))
    ≤ {k_backward_bounded_decay} ^ 2 * Ops.meanSquare n dy ∧
  Ops.meanSquare n (fun i => Ops.absVjp (dy i) (x i)) ≤ {k_backward_abs} ^ 2 * Ops.meanSquare n dy ∧
  ∀ (s : ℝ) (hf_leaky_slope : 0 ≤ s) (hf_leaky_slope : s ≤ 1),
    Ops.meanSquare n (fun i => Ops.leakyReluVjp s (dy i) (x i)) ≤ {k_backward_leaky_relu} ^ 2 * Ops.meanSquare n dy
""",
    lean_scaling="""
∀ (N γ : ℝ), 0 < N →
  (N ^ γ) ^ 2 = (N ^ ({c0_g} * γ)) ^ 2
""",
)

ACT_GAUSSIAN_MOMENTS = Claim(
    name="act_gaussian_moments",
    used_by=("tests/test_claims_elementwise.py (provable brackets for the quadrature constants of tanh / silu / "
             "sigmoid / gelu that constants.act_rms computes; the engine reads nothing from this claim)"),
    statement=("For a Gaussian pre-activation z ~ N(0, v) (the unit-scaling assumption of constants.py) and the "
               "activations as executed: E[tanh(z)^2] <= min(v, 1); E[silu(z)^2] <= v and E[gelu(z)^2] <= v "
               "(|act z| <= |z|, `act_bounded_forward`); and sigmoid(z) = 1/2 + tanh(z/2)/2, so E[sigmoid(z)^2] = "
               "1/4 + E[tanh(z/2)^2] / 4 (the cross term is the mean of an odd function under a symmetric "
               "law), which lies in [1/4, 1]. These are brackets, not the constants: tanh and silu have no "
               "closed-form E[act^2] (constants.py evaluates it by quadrature; erf-gelu's is closed form, "
               "closed_forms.Gelu); the brackets make those constants checkable (tests/test_claims_elementwise.py). "
               "Exact constants are other claims': `act_relu_forward`, `act_leaky_relu_forward`, `act_abs_mean` "
               "(two-sided Gaussian brackets for silu and gelu: `act_silu_lower`, `act_gelu_lower`). No exponent "
               "reading."),
    terms=(),
    lean_identity="""
∀ (v : NNReal),
  ∫ z, (Ops.tanhAct z) ^ 2 ∂(gaussianReal 0 v) ≤ min (v : ℝ) 1 ∧
  ∫ z, (Ops.silu z) ^ 2 ∂(gaussianReal 0 v) ≤ (v : ℝ) ∧
  ∫ z, (Ops.gelu z) ^ 2 ∂(gaussianReal 0 v) ≤ (v : ℝ) ∧
  ∫ z, (Ops.sigmoid z) ^ 2 ∂(gaussianReal 0 v)
    = 1 / 4 + (∫ z, (Ops.tanhAct (z / 2)) ^ 2 ∂(gaussianReal 0 v)) / 4 ∧
  1 / 4 ≤ ∫ z, (Ops.sigmoid z) ^ 2 ∂(gaussianReal 0 v) ∧
  ∫ z, (Ops.sigmoid z) ^ 2 ∂(gaussianReal 0 v) ≤ 1
""",
)

# sup |act'| of each activation `activations.py` routes to ACT_LIPSCHITZ (a Lipschitz constant, not necessarily the
# smallest); one constant per activation, "lipschitz_<registry name>"
ACT_LIPSCHITZ_CONSTANTS = (
    ("lipschitz_identity", F(1)), ("lipschitz_relu6", F(1)),
    ("lipschitz_hardsigmoid", F(1, 6)), ("lipschitz_hardswish", F(3, 2)),
    ("lipschitz_gelu", F(5, 4)), ("lipschitz_gelu_tanh", F(7, 4)), ("lipschitz_silu", F(3, 2)),
    ("lipschitz_sin", F(1)), ("lipschitz_bounded_decay", F(5, 4)), ("lipschitz_abs", F(1)),
    ("lipschitz_leaky_relu", F(1)))

ACT_LIPSCHITZ = Claim(
    name="act_lipschitz",
    bounds=Bounds.UPPER,
    used_by=("rules.delta (act: the change of the output is bounded by the change of the input); "
             "defn.queries.instruction (act: the Lipschitz constant L that min_width gives mlp_init_rate)"),
    statement=("The activations as executed are Lipschitz: |act(a) - act(b)| <= c |a - b| with c the constants "
               "`lipschitz_<activation>` (identity, `Ops.relu6`, `Ops.hardSigmoid`, `Ops.hardswish` "
               "(ATen's x min(max(x + 3, 0), 6) / 6 = x `Ops.hardSigmoid` x), `Ops.gelu`, `Ops.geluTanh`, "
               "`Ops.silu`, `Ops.Scalar.sin`, `Ops.absAct`, `Ops.leakyRelu s` at every slope s in [0, 1], and "
               "`Ops.boundedDecay`, the decay gate min(exp(-5 `Ops.sigmoid`), 1 - 2^-24) at the shipped g_min = -5 "
               "and its float32 cap: a min with a constant is 1-Lipschitz; relu, tanh and sigmoid read their change "
               "claims act_relu_change and act_saturating_change). silu's, gelu's and "
               "gelu_tanh's are bounds on the true values 1.1, 1.13 and 1.13 (the first two as the derivative bounds "
               "of `act_backward`; gelu_tanh's is 1 + (3/2)(1/2), from |u| sech^2 u <= 1/2 for the tanh argument u). "
               "The constants proved here are these Lean ones; the engine's quantitative bound (`primitives.act`, "
               "`OpBound`) uses the smaller declared `Activation.lipschitz` (gelu, gelu_tanh, silu, bounded_decay), "
               "which are grid-checked (tests/test_lipschitz.py), not proved. Hence the change of an activation's "
               "output caused by a change d of its input obeys, for every x and d: ms(act(x + d) - act(x)) <= c^2 "
               "ms(d). Deterministic, no assumption on the size of d (a large change can saturate the map and be "
               "smaller). The delta rule's [dx] is therefore an upper bound, attained when act' is O(1) on a "
               "non-vanishing fraction of the entries."),
    terms=((("dx", F(1)),),),
    constants=ACT_LIPSCHITZ_CONSTANTS,
    lean_identity="""
∀ (n : ℕ) (x d : Fin n → ℝ),
  Ops.meanSquare n (fun i => Ops.silu (x i + d i) - Ops.silu (x i)) ≤ {k_lipschitz_silu} ^ 2 * Ops.meanSquare n d ∧
  Ops.meanSquare n (fun i => Ops.gelu (x i + d i) - Ops.gelu (x i)) ≤ {k_lipschitz_gelu} ^ 2 * Ops.meanSquare n d ∧
  Ops.meanSquare n (fun i => id (x i + d i) - id (x i)) ≤ {k_lipschitz_identity} ^ 2 * Ops.meanSquare n d ∧
  Ops.meanSquare n (fun i => Ops.relu6 (x i + d i) - Ops.relu6 (x i)) ≤ {k_lipschitz_relu6} ^ 2 * Ops.meanSquare n d ∧
  Ops.meanSquare n (fun i => Ops.hardSigmoid (x i + d i) - Ops.hardSigmoid (x i))
    ≤ {k_lipschitz_hardsigmoid} ^ 2 * Ops.meanSquare n d ∧
  Ops.meanSquare n (fun i => Ops.hardswish (x i + d i) - Ops.hardswish (x i))
    ≤ {k_lipschitz_hardswish} ^ 2 * Ops.meanSquare n d ∧
  Ops.meanSquare n (fun i => Ops.geluTanh (x i + d i) - Ops.geluTanh (x i))
    ≤ {k_lipschitz_gelu_tanh} ^ 2 * Ops.meanSquare n d ∧
  Ops.meanSquare n (fun i => Ops.Scalar.sin (x i + d i) - Ops.Scalar.sin (x i))
    ≤ {k_lipschitz_sin} ^ 2 * Ops.meanSquare n d ∧
  Ops.meanSquare n (fun i => Ops.boundedDecay (x i + d i) - Ops.boundedDecay (x i))
    ≤ {k_lipschitz_bounded_decay} ^ 2 * Ops.meanSquare n d ∧
  Ops.meanSquare n (fun i => Ops.absAct (x i + d i) - Ops.absAct (x i))
    ≤ {k_lipschitz_abs} ^ 2 * Ops.meanSquare n d ∧
  ∀ (s : ℝ) (hf_leaky_slope : 0 ≤ s)
    (hf_leaky_slope : s ≤ 1), Ops.meanSquare n (fun i => Ops.leakyRelu s (x i + d i) - Ops.leakyRelu s (x i))
    ≤ {k_lipschitz_leaky_relu} ^ 2 * Ops.meanSquare n d
""",
    lean_scaling="""
∀ (N δ : ℝ), 0 < N →
  (N ^ δ) ^ 2 = (N ^ ({c0_dx} * δ)) ^ 2
""",
)

# relu's change Delta(x, d) = relu(x + d) - relu(x) and its sign-flipped partner Delta(-x, -d)
_RELU_DELTA = "(Ops.relu (p.1 + p.2) - Ops.relu p.1)"
_RELU_CHANGE = "(fun i => Ops.relu (x i + d i) - Ops.relu (x i))"
# the change's entries active before and after the step (the rest set to 0): relu passes them unchanged
_ACTIVE = "(fun i => if 0 ≤ x i ∧ 0 ≤ x i + d i then d i else 0)"

ACT_RELU_CHANGE = Claim(
    name="act_relu_change",
    bounds=Bounds.EXACT,
    used_by=("rules.delta (act, relu: the output's change is the input's within constants, on a change relu does not "
             "mask, `assumptions.RELU_CHANGE_UNMASKED`); defn.queries.instruction (its Lipschitz constant)"),
    statement=("ReLU as executed (`Ops.relu` = max(x, 0)). Pairing: relu(u) - relu(-u) = u, so Delta(x, d) - "
               "Delta(-x, -d) = d for all x, d, Delta(x, d) = relu(x + d) - relu(x); and |Delta(x, d)| <= |d| "
               "(1-Lipschitz). Hence d^2 <= 2 (Delta(x, d)^2 + Delta(-x, -d)^2) pointwise, and for every measure on "
               "pairs (x, d) invariant under (x, d) -> (-x, -d) with E d^2 finite: E d^2 / 4 <= E Delta^2 <= E d^2 "
               "(per entry; the mean square over entries follows). Deterministically also ms(d_+) <= ms(Delta) <= "
               "ms(d), d_+ the change on the entries with x_i >= 0 and x_i + d_i >= 0 (0 elsewhere), where Delta = d. "
               "Exponent reading: E ms(d) = N^(2 delta) gives N^(2 delta) / 4 <= E ms(Delta) <= N^(2 delta) on a "
               "jointly sign-symmetric change, and rho N^(2 delta) <= ms(Delta) where ms(d_+) >= rho ms(d) "
               "(`assumptions.RELU_CHANGE_UNMASKED`, rho independent of N): the rule's [dx] is attained. A change on "
               "the inactive half only (x, x + d < 0) is removed (Delta = 0), which the premise excludes."),
    terms=((("dx", F(1)),),),
    constants=(("lipschitz_relu", F(1)), ("relu_pairing_floor", F(1, 4))),
    regime=RELU_CHANGE_UNMASKED,
    lean_identity=f"""
(∀ u : ℝ, Ops.relu u - Ops.relu (-u) = u) ∧
  (∀ a b : ℝ, (Ops.relu (a + b) - Ops.relu a) - (Ops.relu (-a + -b) - Ops.relu (-a)) = b) ∧
  (∀ a b : ℝ, |Ops.relu a - Ops.relu b| ≤ {{k_lipschitz_relu}} * |a - b|) ∧
  (∀ (μ : Measure (ℝ × ℝ)) (hp_relu_change_unmasked : μ.map (fun p => (-p.1, -p.2)) = μ)
    (hr_integrable : Integrable (fun p : ℝ × ℝ => p.2 ^ 2) μ),
    {{k_relu_pairing_floor}} * ∫ p, p.2 ^ 2 ∂μ ≤ ∫ p, {_RELU_DELTA} ^ 2 ∂μ ∧
      ∫ p, {_RELU_DELTA} ^ 2 ∂μ ≤ {{k_lipschitz_relu}} ^ 2 * ∫ p, p.2 ^ 2 ∂μ) ∧
  ∀ (n : ℕ) (x d : Fin n → ℝ),
    Ops.meanSquare n d ≤ 2 * (Ops.meanSquare n {_RELU_CHANGE} +
        Ops.meanSquare n (fun i => Ops.relu (-x i + -d i) - Ops.relu (-x i))) ∧
      Ops.meanSquare n {_ACTIVE} ≤ Ops.meanSquare n {_RELU_CHANGE} ∧
      Ops.meanSquare n {_RELU_CHANGE} ≤ {{k_lipschitz_relu}} ^ 2 * Ops.meanSquare n d
""",
    lean_scaling=f"""
∀ (N δ : ℝ), 0 < N →
  (∀ (μ : Measure (ℝ × ℝ)) (hp_relu_change_unmasked : μ.map (fun p => (-p.1, -p.2)) = μ)
    (hr_integrable : Integrable (fun p : ℝ × ℝ => p.2 ^ 2) μ)
    (hd_change_scale : ∫ p, p.2 ^ 2 ∂μ = (N ^ δ) ^ 2),
    {{k_relu_pairing_floor}} * (N ^ ({{c0_dx}} * δ)) ^ 2 ≤ ∫ p, {_RELU_DELTA} ^ 2 ∂μ ∧
      ∫ p, {_RELU_DELTA} ^ 2 ∂μ ≤ {{k_lipschitz_relu}} ^ 2 * (N ^ ({{c0_dx}} * δ)) ^ 2) ∧
  ∀ (ρ : ℝ) (n : ℕ) (x d : Fin n → ℝ) (hd_change_scale : Ops.meanSquare n d = (N ^ δ) ^ 2)
    (hp_relu_change_unmasked : ρ * Ops.meanSquare n d ≤ Ops.meanSquare n {_ACTIVE}),
    ρ * (N ^ ({{c0_dx}} * δ)) ^ 2 ≤ Ops.meanSquare n {_RELU_CHANGE} ∧
      Ops.meanSquare n {_RELU_CHANGE} ≤ {{k_lipschitz_relu}} ^ 2 * (N ^ ({{c0_dx}} * δ)) ^ 2
""",
    rests=(RELU_CHANGE_UNMASKED,),
)

# the change's entries that stay in |x| <= R before and after the step (the rest set to 0)
_IN_RANGE = "(fun i => if |x i| ≤ R ∧ |x i + d i| ≤ R then d i else 0)"

ACT_SATURATING_CHANGE = Claim(
    name="act_saturating_change",
    bounds=Bounds.EXACT,
    used_by=("rules.delta (act, tanh and sigmoid: the output's change is the input's within constants, on a change "
             "that keeps a share of its mass in a bounded range, `assumptions.ACT_CHANGE_IN_RANGE`); "
             "defn.queries.instruction (their Lipschitz constants)"),
    statement=("tanh and sigmoid as executed (`Ops.tanhAct`, `Ops.sigmoid`). Their derivatives 1 - tanh^2 and "
               "sigma (1 - sigma) are at most 1 and 1/4 everywhere and, on |y| <= R, at least c(R) = 1 - tanh(R)^2 "
               "resp. sigma(R) (1 - sigma(R)), both positive for every R (the derivatives are even and decrease in "
               "|y|). By the mean value theorem: |f(a) - f(b)| <= L |a - b| for all a, b, and c(R) |a - b| <= "
               "|f(a) - f(b)| for |a|, |b| <= R. Hence for every x, change d and R: c(R)^2 ms(d_R) <= ms(f(x + d) - "
               "f(x)) <= L^2 ms(d), d_R the change on the entries with |x_i|, |x_i + d_i| <= R (0 elsewhere). "
               "Deterministic. Exponent reading: where ms(d_R) >= rho ms(d), rho and R independent of N "
               "(`assumptions.ACT_CHANGE_IN_RANGE`; rho = 1 when every entry stays in the range), ms(d) = N^(2 delta) "
               "gives c(R)^2 rho N^(2 delta) <= ms(Delta) <= L^2 N^(2 delta): the rule's [dx] is attained. A change "
               "on saturated entries only is not (tanh' -> 0), which the premise excludes."),
    terms=((("dx", F(1)),),),
    constants=(("lipschitz_tanh", F(1)), ("lipschitz_sigmoid", F(1, 4))),
    regime=ACT_CHANGE_IN_RANGE,
    lean_identity=f"""
(∀ R : ℝ, 0 < 1 - Ops.tanhAct R ^ 2 ∧ 0 < Ops.sigmoid R * (1 - Ops.sigmoid R)) ∧
  (∀ a b : ℝ, |Ops.tanhAct a - Ops.tanhAct b| ≤ {{k_lipschitz_tanh}} * |a - b| ∧
    |Ops.sigmoid a - Ops.sigmoid b| ≤ {{k_lipschitz_sigmoid}} * |a - b|) ∧
  (∀ (R a b : ℝ) (hp_activation_change_in_range : |a| ≤ R) (hp_activation_change_in_range : |b| ≤ R),
    (1 - Ops.tanhAct R ^ 2) * |a - b| ≤ |Ops.tanhAct a - Ops.tanhAct b| ∧
      Ops.sigmoid R * (1 - Ops.sigmoid R) * |a - b| ≤ |Ops.sigmoid a - Ops.sigmoid b|) ∧
  ∀ (n : ℕ) (R : ℝ) (x d : Fin n → ℝ),
    (1 - Ops.tanhAct R ^ 2) ^ 2 * Ops.meanSquare n {_IN_RANGE}
        ≤ Ops.meanSquare n (fun i => Ops.tanhAct (x i + d i) - Ops.tanhAct (x i)) ∧
      Ops.meanSquare n (fun i => Ops.tanhAct (x i + d i) - Ops.tanhAct (x i))
        ≤ {{k_lipschitz_tanh}} ^ 2 * Ops.meanSquare n d ∧
    (Ops.sigmoid R * (1 - Ops.sigmoid R)) ^ 2 * Ops.meanSquare n {_IN_RANGE}
        ≤ Ops.meanSquare n (fun i => Ops.sigmoid (x i + d i) - Ops.sigmoid (x i)) ∧
      Ops.meanSquare n (fun i => Ops.sigmoid (x i + d i) - Ops.sigmoid (x i))
        ≤ {{k_lipschitz_sigmoid}} ^ 2 * Ops.meanSquare n d
""",
    lean_scaling=f"""
∀ (N δ R ρ : ℝ) (n : ℕ) (x d : Fin n → ℝ), 0 < N → ∀ (hd_change_scale : Ops.meanSquare n d = (N ^ δ) ^ 2)
  (hp_activation_change_in_range : ρ * Ops.meanSquare n d ≤ Ops.meanSquare n {_IN_RANGE}),
  (1 - Ops.tanhAct R ^ 2) ^ 2 * ρ * (N ^ ({{c0_dx}} * δ)) ^ 2
      ≤ Ops.meanSquare n (fun i => Ops.tanhAct (x i + d i) - Ops.tanhAct (x i)) ∧
    Ops.meanSquare n (fun i => Ops.tanhAct (x i + d i) - Ops.tanhAct (x i))
      ≤ {{k_lipschitz_tanh}} ^ 2 * (N ^ ({{c0_dx}} * δ)) ^ 2 ∧
    (Ops.sigmoid R * (1 - Ops.sigmoid R)) ^ 2 * ρ * (N ^ ({{c0_dx}} * δ)) ^ 2
      ≤ Ops.meanSquare n (fun i => Ops.sigmoid (x i + d i) - Ops.sigmoid (x i)) ∧
    Ops.meanSquare n (fun i => Ops.sigmoid (x i + d i) - Ops.sigmoid (x i))
      ≤ {{k_lipschitz_sigmoid}} ^ 2 * (N ^ ({{c0_dx}} * δ)) ^ 2
""",
    rests=(ACT_CHANGE_IN_RANGE,),
)

# ----- mul (GLU gates) -------------------------------------------------------------------------------------

MUL_FORWARD = Claim(
    name="mul_forward",
    bounds=Bounds.EXACT,
    used_by="rules.forward (mul: [a + b])",
    statement=("The elementwise product as executed (`Ops.mulElem`: a * b) of two independent random entries "
               "X, Y (both with finite second moment): E[(XY)^2] = E[X^2] E[Y^2]. No mean-zero assumption "
               "is needed, only independence of the two tensors' entries. For a GLU's two projections "
               "x = W1 u, y = W2 u at init (independent matrices, i.i.d. mean-zero entries) the entries are "
               "independent GIVEN u, for any distribution of the weights; unconditionally they share |u|: "
               "E[(xy)^2] = E[x^2] E[y^2] E[|u|^4] / E[|u|^2]^2 (= 1 + 2/d for a Gaussian u of dimension d), so "
               "the identity is exact when |u| is deterministic (after a norm) and holds to leading order when "
               "|u| concentrates. Exponent: a + b. For dependent factors the exponent is the same for "
               "a Gaussian pair but the constant changes: X = Y gives E[X^4] = 3 E[X^2]^2 (not covered by "
               "this claim). Unlike the sums (`add_forward`, `residual_forward`), uncorrelatedness is NOT "
               "enough here: the identity needs X^2 and Y^2 uncorrelated (a fourth-moment condition); "
               "X = S Z, Y = S' Z with independent signs S, S' and one Gaussian Z are uncorrelated but "
               "E[(XY)^2] = E[Z^4] = 3 E[X^2] E[Y^2]. So independence is kept as the hypothesis."),
    terms=((("a", F(1)), ("b", F(1))),),
    lean_identity=PROBABILITY + """
  (X Y : Ω → ℝ)
  (hr_memlp_two : MemLp X 2 volume)
  (hr_memlp_two : MemLp Y 2 volume),
  IndepFun X Y →
  ∫ ω, (Ops.mulElem (X ω) (Y ω)) ^ 2 = (∫ ω, (X ω) ^ 2) * ∫ ω, (Y ω) ^ 2
""",
    lean_scaling="""
∀ (N α β : ℝ), 0 < N →
  (N ^ α) ^ 2 * (N ^ β) ^ 2 = (N ^ ({c0_a} * α + {c0_b} * β)) ^ 2
""",
)

MUL_BACKWARD_ADJOINT = Claim(
    name="mul_backward_adjoint",
    used_by="rules.backward (mul: the executed backward is the vector-Jacobian product of Ops.mulElem)",
    statement=("The backward map of the product as executed (`Ops.mulElem dy other`: the gradient w.r.t. a is "
               "dy * b, w.r.t. b is dy * a; what torch autograd of `a * b` computes, checked by "
               "tests/test_lean_differential_elementwise.py) is the vector-Jacobian product: the derivative at "
               "t = 0 of t -> sum_i dy_i (a_i + t v_i) b_i is sum_i (dy_i b_i) v_i, and likewise in b. "
               "Deterministic. No exponent reading."),
    terms=(),
    lean_identity="""
∀ (n : ℕ) (dy a b v w : Fin n → ℝ),
  HasDerivAt (fun t : ℝ => ∑ i, dy i * Ops.mulElem (a i + t * v i) (b i))
      (∑ i, Ops.mulElem (dy i) (b i) * v i) 0 ∧
    HasDerivAt (fun t : ℝ => ∑ i, dy i * Ops.mulElem (a i) (b i + t * w i))
      (∑ i, Ops.mulElem (dy i) (a i) * w i) 0
""",
)

MUL_BACKWARD = Claim(
    name="mul_backward",
    bounds=Bounds.EXACT,
    conditional_on=(GRADIENT_INDEPENDENCE,),
    used_by="rules.backward (mul: [g + b, g + a])",
    statement=("The gradient w.r.t. one factor of a product as executed (`Ops.mulElem dy other`, see "
               "`mul_backward_adjoint`) for an incoming gradient entry DY independent of the other factor's "
               "entry B (the standard gradient-independence approximation: in a real network the gradient is "
               "computed from a pass that used B, so this is exact only in the wide limit): "
               "E[(DY B)^2] = E[DY^2] E[B^2]. Exponent: g + other. As for `mul_forward`, uncorrelated DY, B "
               "would not suffice (the identity needs DY^2 and B^2 uncorrelated), so independence is kept."),
    terms=((("g", F(1)), ("other", F(1))),),
    lean_identity=PROBABILITY + """
  (DY B : Ω → ℝ)
  (hr_memlp_two : MemLp DY 2 volume)
  (hr_memlp_two : MemLp B 2 volume)
  (hp_gradient_independence_the_init_weights_independent_of_the_changes_reaching_them_gia_ : IndepFun DY B volume),
  ∫ ω, (Ops.mulElem (DY ω) (B ω)) ^ 2 = (∫ ω, (DY ω) ^ 2) * ∫ ω, (B ω) ^ 2
""",
    lean_scaling="""
∀ (N γ β : ℝ), 0 < N →
  (N ^ γ) ^ 2 * (N ^ β) ^ 2 = (N ^ ({c0_g} * γ + {c0_other} * β)) ^ 2
""",
)

MUL_DELTA = Claim(
    name="mul_delta",
    bounds=Bounds.UPPER,
    used_by=("the change of a product (mul, and the bilinear ops contract / attend / mix / route / pool with their "
             "sum gain)"),
    statement=("The change of a product as executed (`Ops.mulElem`) when its factors change by da, db: "
               "(a + da)(b + db) - a b = da b + a db + da db, exactly (the three terms of the rules' "
               "product change). For vectors, ms(change) <= 3 (ms(da b) + ms(a db) + ms(da db)) "
               "(deterministic, (p + q + r)^2 <= 3 (p^2 + q^2 + r^2)), so the max of the three terms' scales "
               "is the change's scale up to a constant, with equality of the exponent unless the terms cancel. Reading each "
               "term's exponent as da + b etc., as attained, is `product change moments`, stated by every op whose "
               "change this is (a summed op's operands typically share the batch axis, so Cauchy-Schwarz per kept "
               "index does not suffice). Below, on `change terms not anticorrelated` and `product change moments` the "
               "change's mean square is at least each term's, so the scale is attained."),
    terms=((("da", F(1)), ("b", F(1))), (("a", F(1)), ("db", F(1))), (("da", F(1)), ("db", F(1)))),
    counts=(),
    terms_kind="bound",
    lean_identity="""
(∀ a b da db : ℝ,
  Ops.mulElem (a + da) (b + db) - Ops.mulElem a b
    = Ops.mulElem da b + Ops.mulElem a db + Ops.mulElem da db) ∧
  ∀ (n : ℕ) (a b da db : Fin n → ℝ),
    Ops.meanSquare n (fun i => Ops.mulElem (a i + da i) (b i + db i) - Ops.mulElem (a i) (b i))
      ≤ 3 * (Ops.meanSquare n (fun i => Ops.mulElem (da i) (b i))
        + Ops.meanSquare n (fun i => Ops.mulElem (a i) (db i))
        + Ops.meanSquare n (fun i => Ops.mulElem (da i) (db i)))
""",
    lean_scaling="""
∀ (N α β δa δb : ℝ), 0 < N →
  (N ^ ({c0_da} * δa + {c0_b} * β)) ^ 2 = (N ^ δa) ^ 2 * (N ^ β) ^ 2 ∧
  (N ^ ({c1_a} * α + {c1_db} * δb)) ^ 2 = (N ^ α) ^ 2 * (N ^ δb) ^ 2 ∧
  (N ^ ({c2_da} * δa + {c2_db} * δb)) ^ 2 = (N ^ δa) ^ 2 * (N ^ δb) ^ 2
""",
    lower=LowerCredit(
        conditions=(NONCANCELLING_CHANGE_TERMS.name, PRODUCT_CHANGE_MOMENTS.name),
        lean="""
∀ (n : ℕ) (a b da db : Fin n → ℝ)
  (hp_change_terms_not_anticorrelated : 0 ≤ ∑ i, Ops.mulElem (da i) (b i) * Ops.mulElem (a i) (db i))
  (hp_change_terms_not_anticorrelated : 0 ≤ ∑ i, Ops.mulElem (da i) (b i) * Ops.mulElem (da i) (db i))
  (hp_change_terms_not_anticorrelated : 0 ≤ ∑ i, Ops.mulElem (a i) (db i) * Ops.mulElem (da i) (db i)),
  (Ops.meanSquare n (fun i => Ops.mulElem (da i) (b i))
      ≤ Ops.meanSquare n (fun i => Ops.mulElem (a i + da i) (b i + db i) - Ops.mulElem (a i) (b i)) ∧
    Ops.meanSquare n (fun i => Ops.mulElem (a i) (db i))
      ≤ Ops.meanSquare n (fun i => Ops.mulElem (a i + da i) (b i + db i) - Ops.mulElem (a i) (b i)) ∧
    Ops.meanSquare n (fun i => Ops.mulElem (da i) (db i))
      ≤ Ops.meanSquare n (fun i => Ops.mulElem (a i + da i) (b i + db i) - Ops.mulElem (a i) (b i))) ∧
  (∀ (κ : ℝ) (hp_product_change_moments : 0 < κ)
    (hp_product_change_moments : κ * Ops.meanSquare n da * Ops.meanSquare n b
      ≤ Ops.meanSquare n (fun i => Ops.mulElem (da i) (b i))),
    κ * Ops.meanSquare n da * Ops.meanSquare n b
      ≤ Ops.meanSquare n (fun i => Ops.mulElem (a i + da i) (b i + db i) - Ops.mulElem (a i) (b i))) ∧
  (∀ (κ : ℝ) (hp_product_change_moments : 0 < κ)
    (hp_product_change_moments : κ * Ops.meanSquare n a * Ops.meanSquare n db
      ≤ Ops.meanSquare n (fun i => Ops.mulElem (a i) (db i))),
    κ * Ops.meanSquare n a * Ops.meanSquare n db
      ≤ Ops.meanSquare n (fun i => Ops.mulElem (a i + da i) (b i + db i) - Ops.mulElem (a i) (b i))) ∧
  ∀ (κ : ℝ) (hp_product_change_moments : 0 < κ)
    (hp_product_change_moments : κ * Ops.meanSquare n da * Ops.meanSquare n db
      ≤ Ops.meanSquare n (fun i => Ops.mulElem (da i) (db i))),
    κ * Ops.meanSquare n da * Ops.meanSquare n db
      ≤ Ops.meanSquare n (fun i => Ops.mulElem (a i + da i) (b i + db i) - Ops.mulElem (a i) (b i))
""",
    ),
)

# ----- sums: bias, add, offset ---------------------------------------------------------------------------

ADD_FORWARD = Claim(
    name="add_forward",
    bounds=Bounds.EXACT,
    used_by="rules.forward (bias: [x, b]; add: [a, b]; offset: [x, 1])",
    statement=("The sum of two tensors as executed (`Ops.biasAdd`: x + b; the `add` op; `Ops.offsetBy` for a "
               "constant): for random entries X, Y with finite second moments that are orthogonal, "
               "E[XY] = 0 (the only property the identity uses: e.g. uncorrelated with one of them mean "
               "zero; independence with E[X] = 0 implies it, `add_forward_identity_of_indep`, but so does a "
               "dependent pair such as X = S Z, Y = S' Z with independent signs S, S' and a shared Z): "
               "E[(X + Y)^2] = E[X^2] + E[Y^2]. So the sum's scale exponent is the max of the parts' (the "
               "rule's [x, b] / list(xs)). For a constant offset c (Y = c): E[(X + c)^2] = E[X^2] + c^2 (X mean "
               "zero): exponent max(x, 0). If the parts are correlated (E[XY] != 0) the sum can "
               "cancel (x = -b gives 0): the max is then only an upper bound up to a constant, see "
               "`add_bound`."),
    terms=((("a", F(1)),), (("b", F(1)),)),
    counts=(),
    terms_kind="identity",
    lean_identity=PROBABILITY + """
  (X Y : Ω → ℝ) (c : ℝ),
  (∀ (hr_memlp_two : MemLp X 2 volume) (hr_memlp_two : MemLp Y 2 volume), ∫ ω, X ω * Y ω = 0 →
    ∫ ω, (Ops.biasAdd (X ω) (Y ω)) ^ 2 = (∫ ω, (X ω) ^ 2) + ∫ ω, (Y ω) ^ 2) ∧
  (∀ (hr_memlp_two : MemLp X 2 volume), ∫ ω, X ω = 0 → ∫ ω, (Ops.offsetBy (X ω) c) ^ 2 = (∫ ω, (X ω) ^ 2) + c ^ 2)
""",
    lean_scaling="""
∀ (N α β : ℝ), 0 < N →
  (N ^ α) ^ 2 + (N ^ β) ^ 2 = (N ^ ({c0_a} * α)) ^ 2 + (N ^ ({c1_b} * β)) ^ 2
""",
    rests=(ATTAINED_ACCUMULATED_UPDATE,),
)

ADD_BOUND = Claim(
    name="add_bound",
    bounds=Bounds.UPPER,
    used_by="rules.delta (bias, add, offset: the change of a sum is the sum of the changes)",
    statement=("For any two tensors, with no assumption on their relation (so also for changes, which are "
               "correlated by construction): (x + y)^2 <= 2 (x^2 + y^2) per entry and "
               "ms(x + y) <= 2 (ms(x) + ms(y)) for vectors (`Ops.biasAdd`). The scale of a sum is at most the "
               "max of the parts' scales up to the constant 2 (the rule's max of the terms); a lower bound "
               "needs the parts not to cancel (independent mean-zero parts: `add_forward`; a nonnegative inner "
               "product: ms(x + y) >= ms(x), ms(y), the lower credit on `change terms not anticorrelated`). If one part is "
               "zero (an absent change) the sum is the other, exactly."),
    terms=((("a", F(1)),), (("b", F(1)),)),
    counts=(),
    terms_kind="bound",
    lean_identity="""
(∀ x y : ℝ, (Ops.biasAdd x y) ^ 2 ≤ 2 * (x ^ 2 + y ^ 2)) ∧
  (∀ x : ℝ, Ops.biasAdd x 0 = x) ∧
  ∀ (n : ℕ) (x y : Fin n → ℝ),
    Ops.meanSquare n (fun i => Ops.biasAdd (x i) (y i)) ≤ 2 * (Ops.meanSquare n x + Ops.meanSquare n y)
""",
    lean_scaling="""
∀ (N α β : ℝ), 0 < N →
  2 * ((N ^ α) ^ 2 + (N ^ β) ^ 2) = 2 * ((N ^ ({c0_a} * α)) ^ 2 + (N ^ ({c1_b} * β)) ^ 2)
""",
    lower=LowerCredit(
        conditions=(NONCANCELLING_CHANGE_TERMS.name,),
        lean="""
∀ (n : ℕ) (x y : Fin n → ℝ) (hp_change_terms_not_anticorrelated : 0 ≤ ∑ i, x i * y i),
  Ops.meanSquare n x ≤ Ops.meanSquare n (fun i => Ops.biasAdd (x i) (y i)) ∧
    Ops.meanSquare n y ≤ Ops.meanSquare n (fun i => Ops.biasAdd (x i) (y i))
""",
    ),
)

ADD_BACKWARD = Claim(
    name="add_backward",
    bounds=Bounds.EXACT,
    used_by="rules.backward (bias / add / offset, and the stream input of a residual: [g])",
    statement=("The backward map of a sum as executed (`Ops.biasAdd`) passes the gradient through unchanged to "
               "both summands: the derivative at t = 0 of t -> sum_i dy_i (x_i + t v_i + y_i) is sum_i dy_i v_i, "
               "and likewise in y (the gradient w.r.t. a broadcast bias also sums over the copies: "
               "`broadcast_backward_adjoint`). Deterministic. Exponent g."),
    terms=((("g", F(1)),),),
    lean_identity="""
∀ (n : ℕ) (dy x y v w : Fin n → ℝ),
  HasDerivAt (fun t : ℝ => ∑ i, dy i * Ops.biasAdd (x i + t * v i) (y i)) (∑ i, dy i * v i) 0 ∧
    HasDerivAt (fun t : ℝ => ∑ i, dy i * Ops.biasAdd (x i) (y i + t * w i)) (∑ i, dy i * w i) 0
""",
    lean_scaling="""
∀ (N γ : ℝ), 0 < N →
  (N ^ γ) ^ 2 = (N ^ ({c0_g} * γ)) ^ 2
""",
)

# ----- gain, scale ---------------------------------------------------------------------------------------

GAIN_FORWARD = Claim(
    name="gain_forward",
    bounds=Bounds.EXACT,
    used_by="rules.forward (gain: [sigma + x]; scale: [x + factor])",
    statement=("A learned gain as executed (`Ops.gainMul`: x_i * w_i, `torch_ops.gain`; the `scale` op is the "
               "case of one fixed multiplier c, `Ops.scaleBy`): ms(x w) = (sum_i w_i^2 x_i^2) / n exactly, so "
               "for a uniform gain ms(c x) = c^2 ms(x) and, whenever lo <= w_i^2 <= hi for all i, "
               "lo ms(x) <= ms(x w) <= hi ms(x). Deterministic. Reading for the rule, which uses the gain's "
               "entry scale (exponent sigma) as the multiplier: two-sided only under `multiplier scale bounds`, "
               "which requires a positive lower and finite upper bound at that scale uniformly over entries and "
               "sizes. A bound with lo = 0 gives no attainment. The identity uses the mean weighted by x_i^2, "
               "not the gain's own RMS (as for `rms_norm_output_nonuniform`). The engine leaves the premise stated."),
    terms=((("sigma", F(1)), ("x", F(1))),),
    lean_identity="""
∀ (n : ℕ) (lo hi : ℝ) (w x : Fin n → ℝ),
  Ops.meanSquare n (fun i => Ops.gainMul (x i) (w i)) = (∑ i, w i ^ 2 * x i ^ 2) / n ∧
  (∀ c : ℝ, Ops.meanSquare n (fun i => Ops.scaleBy (x i) c) = c ^ 2 * Ops.meanSquare n x) ∧
  (∀ (hp_multiplier_scale_bounds : ∀ i, lo ≤ w i ^ 2),
    lo * Ops.meanSquare n x ≤ Ops.meanSquare n (fun i => Ops.gainMul (x i) (w i))) ∧
  (∀ (hp_multiplier_scale_bounds : ∀ i, w i ^ 2 ≤ hi),
    Ops.meanSquare n (fun i => Ops.gainMul (x i) (w i)) ≤ hi * Ops.meanSquare n x)
""",
    lean_scaling="""
∀ (N σ ξ : ℝ), 0 < N →
  (N ^ σ) ^ 2 * (N ^ ξ) ^ 2 = (N ^ ({c0_sigma} * σ + {c0_x} * ξ)) ^ 2
""",
    rests=(MULTIPLIER_SCALE_BOUNDS,),
)

GAIN_BACKWARD = Claim(
    name="gain_backward",
    bounds=Bounds.EXACT,
    used_by="rules.backward (gain: [g + sigma]; scale: [g + factor])",
    statement=("The backward map of a gain w.r.t. its input as executed (`Ops.gainVjpX dy w`: dy_i * w_i; "
               "what torch autograd of `torch_ops.gain` computes) is the vector-Jacobian product: the "
               "derivative at t = 0 of t -> sum_i dy_i (x_i + t v_i) w_i is sum_i (dy_i w_i) v_i; and "
               "ms(dy w) = (sum_i dy_i^2 w_i^2) / n, so for a uniform multiplier c (the `scale` op) "
               "ms = c^2 ms(dy), and lo ms(dy) <= ms(dy w) <= hi ms(dy) for lo <= w_i^2 <= hi. "
               "Deterministic. Reading exponent g + sigma requires `multiplier scale bounds` just as in "
               "`gain_forward`: lo must be positive and both bounds uniform at the declared multiplier scale. "
               "The engine leaves this premise stated; the multiplier's own RMS does not establish it."),
    terms=((("g", F(1)), ("sigma", F(1))),),
    lean_identity="""
∀ (n : ℕ) (lo hi : ℝ) (dy w x v : Fin n → ℝ),
  HasDerivAt (fun t : ℝ => ∑ i, dy i * Ops.gainMul (x i + t * v i) (w i))
      (∑ i, Ops.gainVjpX (dy i) (w i) * v i) 0 ∧
    Ops.meanSquare n (fun i => Ops.gainVjpX (dy i) (w i)) = (∑ i, dy i ^ 2 * w i ^ 2) / n ∧
    (∀ c : ℝ, Ops.meanSquare n (fun i => Ops.gainVjpX (dy i) c) = c ^ 2 * Ops.meanSquare n dy) ∧
    (∀ (hp_multiplier_scale_bounds : ∀ i, lo ≤ w i ^ 2),
      lo * Ops.meanSquare n dy ≤ Ops.meanSquare n (fun i => Ops.gainVjpX (dy i) (w i))) ∧
    (∀ (hp_multiplier_scale_bounds : ∀ i, w i ^ 2 ≤ hi),
      Ops.meanSquare n (fun i => Ops.gainVjpX (dy i) (w i)) ≤ hi * Ops.meanSquare n dy)
""",
    lean_scaling="""
∀ (N γ σ : ℝ), 0 < N →
  (N ^ γ) ^ 2 * (N ^ σ) ^ 2 = (N ^ ({c0_g} * γ + {c0_sigma} * σ)) ^ 2
""",
    rests=(MULTIPLIER_SCALE_BOUNDS,),
)

GAIN_DELTA = Claim(
    name="gain_delta",
    bounds=Bounds.UPPER,
    used_by="rules.delta (gain: [sigma + dx, mu + x, grown + dx])",
    statement=("The change of a gain's output as executed (`Ops.gainMul`: x * w) when the input changes by dx and "
               "the gain by dw: (x + dx)(w + dw) - x w = dx w + x dw + dx dw, exactly; for vectors "
               "ms(change) <= 3 (ms(dx w) + ms(x dw) + ms(dx dw)) (deterministic), the same product identity as "
               "`mul_delta`. The rule's terms: the gain is w = w0 + G (random init part of scale "
               "sigma, accumulated updates of scale grown), so dx w gives sigma + dx and grown + dx; x dw gives "
               "mu + x (mu: one step's scale); dx dw gives mu + dx, which grown + dx covers (the engine's "
               "accumulated scale equals its step's, grown = mu). In a channel without a live update (mu absent) "
               "the change is dx w: [sigma + dx, grown + dx]. The grown / second-order term exceeds both "
               "first-order ones only if grown > sigma AND dx > x: an input that is small at init but changes by "
               "Theta(1), e.g. muP logits (x = n^-1/2, dx = 1) under a learned logit scale."),
    terms=((("sigma", F(1)), ("dx", F(1))), (("mu", F(1)), ("x", F(1))), (("grown", F(1)), ("dx", F(1)))),
    counts=(),
    terms_kind="bound",
    lean_identity="""
(∀ x w dx dw : ℝ,
  Ops.gainMul (x + dx) (w + dw) - Ops.gainMul x w
    = Ops.gainMul dx w + Ops.gainMul x dw + Ops.gainMul dx dw) ∧
  ∀ (n : ℕ) (x w dx dw : Fin n → ℝ),
    Ops.meanSquare n (fun i => Ops.gainMul (x i + dx i) (w i + dw i) - Ops.gainMul (x i) (w i))
      ≤ 3 * (Ops.meanSquare n (fun i => Ops.gainMul (dx i) (w i))
        + Ops.meanSquare n (fun i => Ops.gainMul (x i) (dw i))
        + Ops.meanSquare n (fun i => Ops.gainMul (dx i) (dw i)))
""",
    lean_scaling="""
∀ (N σ δ μ ξ : ℝ), 0 < N →
  (N ^ ({c0_sigma} * σ + {c0_dx} * δ)) ^ 2 = (N ^ σ) ^ 2 * (N ^ δ) ^ 2 ∧
  (N ^ ({c1_mu} * μ + {c1_x} * ξ)) ^ 2 = (N ^ μ) ^ 2 * (N ^ ξ) ^ 2 ∧
  (N ^ ({c2_grown} * μ + {c2_dx} * δ)) ^ 2 = (N ^ μ) ^ 2 * (N ^ δ) ^ 2
""",
)

# ----- broadcast parameters and repeated features: the backward sums over the copies -------------------------

BROADCAST_BACKWARD_ADJOINT = Claim(
    name="broadcast_backward_adjoint",
    used_by="rules.param_activation (bias, gain) and rules.backward (expand): gradients of broadcast / copied things",
    statement=("The backward maps of the ops that use one parameter (or feature) in K places, as executed: a bias "
               "vector b added to K rows (`Ops.biasVjpB dy j = sum_c dy_cj`), a gain vector w multiplying K rows "
               "(`Ops.gainVjpW dy x j = sum_c dy_cj x_cj`) and a feature repeated K times "
               "(`Ops.expandVjp dy j = sum_c dy_jc`, the backward of `Ops.expandCopies` = "
               "torch.repeat_interleave) are the vector-Jacobian products (checked against torch autograd by "
               "tests/test_lean_differential_elementwise.py): the derivative at t = 0 of t -> <dy, op(.. + t u)> is "
               "<vjp, u> (HasDerivAt). So the gradient of a broadcast parameter is the SUM over its copies "
               "(`broadcast_backward_sum` for the size of that sum). Deterministic. No exponent reading."),
    terms=(),
    lean_identity="""
(∀ (K n : ℕ) (dy x : Fin K → Fin n → ℝ) (b w u : Fin n → ℝ),
  HasDerivAt (fun t : ℝ => ∑ c, ∑ j, dy c j * Ops.biasAdd (x c j) (b j + t * u j))
      (∑ j, Ops.biasVjpB dy j * u j) 0 ∧
    HasDerivAt (fun t : ℝ => ∑ c, ∑ j, dy c j * Ops.gainMul (x c j) (w j + t * u j))
      (∑ j, Ops.gainVjpW dy x j * u j) 0) ∧
  ∀ (n K : ℕ) (dy : Fin n → Fin K → ℝ) (x v : Fin n → ℝ),
    HasDerivAt (fun t : ℝ => ∑ j, ∑ c, dy j c * Ops.expandCopies K (fun j' => x j' + t * v j') j c)
      (∑ j, Ops.expandVjp dy j * v j) 0
""",
)

BROADCAST_BACKWARD_SUM = Claim(
    name="broadcast_backward_sum",
    bounds=Bounds.EXACT,
    used_by="rules.param_activation (bias, norm) and rules.backward (expand)",
    statement=("The gradient of a bias broadcast over K rows (`Ops.biasVjpB`) or of a feature repeated K times "
               "(`Ops.expandVjp`) is the sum over the K incoming gradient entries dy_c = m + xi_c (xi_c mean zero, "
               "of finite second moment s_c^2 = E[xi_c^2] and pairwise uncorrelated, E[xi_c xi_c'] = 0 for "
               "c != c'; m a common part, e.g. what training aligns): E[(sum_c dy_c)^2] = K^2 m^2 + sum_c s_c^2; "
               "for a common s_c = s this is K^2 m^2 + K s^2 (`broadcast_backward_sum_identity_equal_moments`; "
               "the same identity as `sum_of_mean_plus_noise`, here for the executed backward ops). Only second "
               "moments enter: independence implies the hypothesis (`broadcast_backward_sum_identity_of_indep`) "
               "but is not needed (e.g. xi_c = S_c Z with independent signs S_c and one shared Z are dependent "
               "and uncorrelated). The exponent reading takes the copies' moments at one scale s = N^noise "
               "(sum_c s_c^2 = K s^2); if they differ it is an upper bound with s^2 the largest s_c^2 (and exact "
               "up to a constant when they are all of that scale). "
               "With K = N^copies: exponent max(copies + mean, copies/2 + noise): coherent (m) "
               "when training has aligned the entries, a CLT sum (xi) at init. Uncorrelatedness across copies "
               "is the assumption, and fails for copies whose noise is correlated (e.g. heads sharing a query "
               "that see the same data)."),
    terms=((("copies", F(1)), ("mean", F(1))), (("copies", F(1, 2)), ("noise", F(1)))),
    counts=("copies",),
    terms_kind="identity",
    term_constants=(F(1), F(1)),          # K^2 m^2 + K s^2 at equal moments
    lean_identity=PROBABILITY + """
  (K n : ℕ) (m : ℝ) (ξ : Fin K → Ω → ℝ) (j : Fin n)
  (hr_memlp_two : ∀ c, MemLp (ξ c) 2 volume)
  (hp_uncorrelated_copy_gradients : ∀ c c', c ≠ c' → ∫ ω, ξ c ω * ξ c' ω = 0)
  (hp_uncorrelated_copy_gradients : ∀ c, ∫ ω, ξ c ω = 0),
  ∫ ω, (Ops.biasVjpB (fun c _ => m + ξ c ω) j) ^ 2 = (K : ℝ) ^ 2 * m ^ 2 + ∑ c, ∫ ω, (ξ c ω) ^ 2 ∧
  ∫ ω, (Ops.expandVjp (fun _ c => m + ξ c ω) j) ^ 2 = (K : ℝ) ^ 2 * m ^ 2 + ∑ c, ∫ ω, (ξ c ω) ^ 2
""",
    lean_scaling="""
∀ (N k μ σ : ℝ), 0 < N →
  (N ^ k) ^ 2 * (N ^ μ) ^ 2 + N ^ k * (N ^ σ) ^ 2
    = (N ^ ({c0_copies} * k + {c0_mean} * μ)) ^ 2 + (N ^ ({c1_copies} * k + {c1_noise} * σ)) ^ 2
""",
    rests=(UNCORRELATED_COPY_GRADIENTS, ATTAINED_TRAINING_GRADIENT_SUM),
)

# This sum reads the supplied x and dy scales; any normalisation regime belongs to their producers.
GAIN_PARAM_GRADIENT = Claim(
    name="gain_param_gradient",
    bounds=Bounds.UPPER,
    used_by="rules.param_activation (gain, lerp weight, normalized-residual step)",
    statement=("The gradient of a gain vector broadcast over K rows (`Ops.gainVjpW dy x j = sum_c dy_cj x_cj`) for "
               "incoming gradient entries dy_c = m + xi_c (xi_c mean zero, of finite second moment "
               "s_c^2 = E[xi_c^2], pairwise uncorrelated: E[xi_c xi_c'] = 0 for c != c'; independence implies "
               "this, `gain_param_gradient_identity_of_indep`, but is not needed) and fixed x: "
               "E[(sum_c x_c (m + xi_c))^2] = (sum_c x_c)^2 m^2 + sum_c x_c^2 s_c^2; for a common s_c = s, "
               "(sum_c x_c)^2 m^2 + (sum_c x_c^2) s^2 (`gain_param_gradient_identity_equal_moments`). The "
               "exponent reading takes the s_c at one scale N^noise; if they differ it is an upper bound with "
               "s^2 the largest s_c^2. With K = N^copies "
               "entries x_c of scale N^x that do not cancel in sum_c x_c (e.g. one sign, or a common part): "
               "exponent max(copies + x + mean, copies/2 + x + noise); for entries x_c of random sign "
               "(sum_c x_c)^2 ~ K x^2 and the coherent term is an over-estimate."),
    terms=((("copies", F(1)), ("x", F(1)), ("mean", F(1))), (("copies", F(1, 2)), ("x", F(1)), ("noise", F(1)))),
    counts=("copies",),                 # (sum_c x_c)^2 <= K^2 x^2 only where x does not cancel
    terms_kind="bound",
    lean_identity=PROBABILITY + """
  (K n : ℕ) (m : ℝ) (ξ : Fin K → Ω → ℝ) (x : Fin K → Fin n → ℝ) (j : Fin n)
  (hr_memlp_two : ∀ c, MemLp (ξ c) 2 volume)
  (hp_uncorrelated_copy_gradients : ∀ c c', c ≠ c' → ∫ ω, ξ c ω * ξ c' ω = 0)
  (hp_uncorrelated_copy_gradients : ∀ c, ∫ ω, ξ c ω = 0),
  ∫ ω, (Ops.gainVjpW (fun c _ => m + ξ c ω) x j) ^ 2
    = (∑ c, x c j) ^ 2 * m ^ 2 + ∑ c, x c j ^ 2 * ∫ ω, (ξ c ω) ^ 2
""",
    lean_scaling="""
∀ (N k ξ μ σ : ℝ), 0 < N →
  (N ^ k * N ^ ξ) ^ 2 * (N ^ μ) ^ 2 + (N ^ k * (N ^ ξ) ^ 2) * (N ^ σ) ^ 2
    = (N ^ ({c0_copies} * k + {c0_x} * ξ + {c0_mean} * μ)) ^ 2
      + (N ^ ({c1_copies} * k + {c1_x} * ξ + {c1_noise} * σ)) ^ 2
""",
    rests=(UNCORRELATED_COPY_GRADIENTS,),
)

# ----- residual -------------------------------------------------------------------------------------------

RESIDUAL_FORWARD = Claim(
    name="residual_forward",
    bounds=Bounds.EXACT,
    used_by="rules.forward (residual: branches summed over depth stay within the stream's scale at init)",
    statement=("A stream x0 through L residual blocks as executed (`Ops.residualStack`: L applications of "
               "`Ops.residualAdd`, h <- h + factor * branch_l, = torch_ops.residual L times) whose branches b_l "
               "are mean zero, of finite second moment s_l^2 = E[b_l^2] and pairwise uncorrelated, "
               "E[b_l b_l'] = 0 for l != l': E[(output)^2] = x0^2 + factor^2 sum_l s_l^2; for a common s_l = s, "
               "x0^2 + L factor^2 s^2 (`residual_forward_identity_equal_moments`). This is the CLT stack identity "
               "the rule's depth term rests on. x0 is a fixed number; for a random start apply the identity "
               "given x0: when the branches' last weights are independent of x0 (below) the hypotheses hold "
               "given x0, so E[out^2 | x0] = x0^2 + factor^2 sum_l E[b_l^2 | x0], and averaging gives "
               "E[x0^2] + factor^2 sum_l s_l^2 (the equal-moment form needs s_l not to depend on x0, which holds "
               "for pre-norm blocks with Gaussian weights, since |norm(h)|^2 = d up to the norm's eps). Only "
               "second moments enter: independent branches satisfy the hypothesis "
               "(`residual_forward_identity_of_indep`), but it does not need independence, and that matters, "
               "since block l's branch is computed from the stream, which contains the earlier branches, so the "
               "branches are in general dependent (single-token pre-norm blocks with Gaussian weights give "
               "exactly independent branches; dependence comes from blocks without a norm, norm gains, several "
               "tokens sharing the weights). At init the uncorrelatedness is exact for branches whose last op is "
               "a random matrix W_l with E[W_l] = 0 entrywise, independent of x0, of all earlier blocks' weights "
               "and of the block's own other weights, with f(h_l) b_l' integrable: b_l = W_l f(h_l) gives "
               "E[b_l b_l'] = E[W_l] E[f(h_l) b_l'] = 0 for l' < l, and E[b_l] = 0. The per-branch moments may "
               "differ (without a norm they grow with depth, as the stream does); the exponent reading takes them "
               "at one scale N^branch (sum_l s_l^2 = L s^2): an upper bound with s^2 the largest s_l^2 if they "
               "differ, exact up to a constant when all are of that scale (equal for pre-norm blocks). Exponent: "
               "max(stream, factor + depth/2 + branch); the rule requires the second term to be <= the first "
               "(the stream is not dominated by the branches) and returns [stream]. For branches that share a "
               "common part (what training aligns) the sum is coherent, L^2 instead of L: "
               "`sum_of_mean_plus_noise` (the rule's `sum_gains`)."),
    terms=((("stream", F(1)),), (("factor", F(1)), ("depth", F(1, 2)), ("branch", F(1)))),
    counts=("depth",),
    terms_kind="identity",
    term_constants=(F(1), F(1)),          # x0^2 + L factor^2 s^2 at equal moments
    lean_identity=PROBABILITY + """
  (L : ℕ) (a x0 : ℝ) (b : Fin L → Ω → ℝ)
  (hr_memlp_two : ∀ l, MemLp (b l) 2 volume),
  ∀ (hp_writes_mean_zero_over_depth : ∀ l l', l ≠ l' → ∫ ω, b l ω * b l' ω = 0)
  (hp_writes_mean_zero_over_depth : ∀ l, ∫ ω, b l ω = 0),
  ∫ ω, (Ops.residualStack a x0 (fun l => b l ω)) ^ 2 = x0 ^ 2 + a ^ 2 * ∑ l, ∫ ω, (b l ω) ^ 2
""",
    lean_scaling="""
∀ (N ς k κ β : ℝ), 0 < N →
  (N ^ ς) ^ 2 + N ^ k * ((N ^ κ) ^ 2 * (N ^ β) ^ 2)
    = (N ^ ({c0_stream} * ς)) ^ 2 + (N ^ ({c1_factor} * κ + {c1_depth} * k + {c1_branch} * β)) ^ 2
""",
    rests=(PER_LAYER_BUFFERS_DIFFER, WRITES_MEAN_ZERO_OVER_DEPTH, DEPTH_TIED_BLOCKS),
)

RESIDUAL_BACKWARD = Claim(
    name="residual_backward",
    bounds=Bounds.EXACT,
    used_by="rules.backward (residual: [g, g + factor]; normalized: factor + step)",
    statement=("The backward map of a residual add as executed (`Ops.residualAdd`: x + factor * branch): "
               "the gradient w.r.t. the stream is dy (exactly the add's backward) and w.r.t. the branch "
               "`Ops.scaleBy dy factor` = factor * dy: the derivative at t = 0 of t -> <dy, residualAdd (x + t v) "
               "br a> is <dy, v> and of t -> <dy, residualAdd x (br + t w) a> is <a dy, w> (HasDerivAt); and "
               "ms(a dy) = a^2 ms(dy). Deterministic. Exponents: stream g, branch g + factor (for a "
               "normalised residual the factor is the fixed factor times the learned step)."),
    terms=((("g", F(1)), ("factor", F(1))),),
    lean_identity="""
∀ (n : ℕ) (a : ℝ) (dy x br v w : Fin n → ℝ),
  HasDerivAt (fun t : ℝ => ∑ i, dy i * Ops.residualAdd (x i + t * v i) (br i) a) (∑ i, dy i * v i) 0 ∧
    HasDerivAt (fun t : ℝ => ∑ i, dy i * Ops.residualAdd (x i) (br i + t * w i) a)
      (∑ i, Ops.scaleBy (dy i) a * w i) 0 ∧
    Ops.meanSquare n (fun i => Ops.scaleBy (dy i) a) = a ^ 2 * Ops.meanSquare n dy
""",
    lean_scaling="""
∀ (N γ κ : ℝ), 0 < N →
  (N ^ γ) ^ 2 * (N ^ κ) ^ 2 = (N ^ ({c0_g} * γ + {c0_factor} * κ)) ^ 2
""",
)

# ----- lerp (HDiT skips) ----------------------------------------------------------------------------------

LERP_FORWARD = Claim(
    name="lerp_forward",
    bounds=Bounds.UPPER,
    used_by="rules.forward (lerp: [a, sigma + b, sigma + a])",
    statement=("`torch.lerp` as executed (`Ops.lerpMix`: ATen's two-branch formula start + w (end - start) for "
               "|w| < 1/2, end - (end - start)(1 - w) otherwise) equals a + w (b - a) exactly, for every weight. "
               "For orthogonal entries X, Y (finite second moments, E[XY] = 0: the only property used; "
               "independent mean-zero entries satisfy it, `lerp_forward_identity_of_indep`, and so do "
               "dependent uncorrelated ones) and a fixed weight w: E[lerp(X, Y, w)^2] = "
               "(1 - w)^2 E[X^2] + w^2 E[Y^2]. Deterministically (any entries), lerp^2 <= 3 (a^2 + w^2 b^2 + w^2 a^2): "
               "the three terms of the rule's forward, so the output's scale is the max of them up to a "
               "constant, with an exponent equal to it unless terms cancel (at w = 1 the output is b and the "
               "a-term is absent: the rule's [a, ...] over-estimates there; the (1 - w)^2 factor is "
               "bounded below by 1/4 for |w| <= 1/2, the learned O(1) weight of the HDiT skips)."),
    terms=((("a", F(1)),), (("sigma", F(1)), ("b", F(1))), (("sigma", F(1)), ("a", F(1)))),
    counts=(),
    terms_kind="bound",
    lean_identity=PROBABILITY + """
  (X Y : Ω → ℝ) (w : ℝ),
  (∀ a b : ℝ, Ops.lerpMix a b w = a + w * (b - a)) ∧
  (∀ a b : ℝ, (Ops.lerpMix a b w) ^ 2 ≤ 3 * (a ^ 2 + w ^ 2 * b ^ 2 + w ^ 2 * a ^ 2)) ∧
  (∀ (hr_memlp_two : MemLp X 2 volume) (hr_memlp_two : MemLp Y 2 volume), ∫ ω, X ω * Y ω = 0 →
    ∫ ω, (Ops.lerpMix (X ω) (Y ω) w) ^ 2 = (1 - w) ^ 2 * (∫ ω, (X ω) ^ 2) + w ^ 2 * ∫ ω, (Y ω) ^ 2)
""",
    lean_scaling="""
∀ (N α β σ : ℝ), 0 < N →
  3 * ((N ^ α) ^ 2 + (N ^ σ) ^ 2 * (N ^ β) ^ 2 + (N ^ σ) ^ 2 * (N ^ α) ^ 2)
    = 3 * ((N ^ ({c0_a} * α)) ^ 2 + (N ^ ({c1_sigma} * σ + {c1_b} * β)) ^ 2
      + (N ^ ({c2_sigma} * σ + {c2_a} * α)) ^ 2)
""",
)

LERP_BACKWARD = Claim(
    name="lerp_backward",
    bounds=Bounds.EXACT,
    used_by="rules.backward (lerp: [g, g + sigma]; the claim's exponent is the second, the gradient to `b`)",
    statement=("The backward maps of `torch.lerp` as executed (`Ops.lerpVjpA dy w` = dy (1 - w) to the start, "
               "`Ops.lerpVjpB dy w` = dy w to the end, `Ops.lerpVjpW dy a b` = dy (b - a) to the weight; torch "
               "autograd of torch.lerp, checked by tests/test_lean_differential_elementwise.py) are the "
               "vector-Jacobian products: the derivatives at t = 0 of t -> <dy, lerp(a + t v, b, w)>, "
               "<dy, lerp(a, b + t v, w)> and <dy, lerp(a, b, w + t u)> are <vjp_a, v>, <vjp_b, v>, "
               "<vjp_w, u>. And ms(lerpVjpB dy w) = (sum_i dy_i^2 w_i^2) / n, ms(lerpVjpA dy w) <= 2 (ms(dy) + "
               "ms(dy w)). Deterministic. Exponents: to the end g + sigma (the claim's reading); to the start "
               "max(g, g + sigma), which the rule reads as g, valid for an O(1) weight (sigma <= 0)."),
    terms=((("g", F(1)), ("sigma", F(1))),),
    lean_identity="""
∀ (n : ℕ) (dy a b w v u : Fin n → ℝ),
  HasDerivAt (fun t : ℝ => ∑ i, dy i * Ops.lerpMix (a i + t * v i) (b i) (w i))
      (∑ i, Ops.lerpVjpA (dy i) (w i) * v i) 0 ∧
    HasDerivAt (fun t : ℝ => ∑ i, dy i * Ops.lerpMix (a i) (b i + t * v i) (w i))
      (∑ i, Ops.lerpVjpB (dy i) (w i) * v i) 0 ∧
    HasDerivAt (fun t : ℝ => ∑ i, dy i * Ops.lerpMix (a i) (b i) (w i + t * u i))
      (∑ i, Ops.lerpVjpW (dy i) (a i) (b i) * u i) 0 ∧
    Ops.meanSquare n (fun i => Ops.lerpVjpB (dy i) (w i)) = (∑ i, dy i ^ 2 * w i ^ 2) / n ∧
    Ops.meanSquare n (fun i => Ops.lerpVjpA (dy i) (w i))
      ≤ 2 * (Ops.meanSquare n dy + Ops.meanSquare n (fun i => Ops.lerpVjpB (dy i) (w i)))
""",
    lean_scaling="""
∀ (N γ σ : ℝ), 0 < N →
  (N ^ γ) ^ 2 * (N ^ σ) ^ 2 = (N ^ ({c0_g} * γ + {c0_sigma} * σ)) ^ 2
""",
)

LERP_DELTA = Claim(
    name="lerp_delta",
    bounds=Bounds.UPPER,
    used_by="rules.delta (lerp: [da, sigma + db, sigma + da, mu + a, mu + b, grown + db, grown + da])",
    statement=("The change of `torch.lerp` as executed (`Ops.lerpMix`) when start, end and weight change by da, "
               "db, dw: lerp(a + da, b + db, w + dw) - lerp(a, b, w) = (1 - w) da + w db + dw (b - a) + "
               "dw (db - da), exactly; for vectors ms(change) <= 7 (ms(da) + ms(w db) + ms(w da) + ms(dw a) + "
               "ms(dw b) + ms(dw db) + ms(dw da)) (deterministic), so the change's scale is at most the max of the "
               "seven terms' (an upper bound: terms can cancel, e.g. b = a). The rule's terms: da (the O(1) factor "
               "1 - w), the weight w = w0 + G (init part of scale sigma, accumulated updates of scale grown) in "
               "w db / w da (sigma + db, sigma + da, and grown + db, grown + da), mu + a and mu + b (dw (b - a), mu "
               "one step's scale), and the second-order dw db / dw da (mu + db, mu + da), which grown + db / "
               "grown + da cover (the engine's accumulated scale equals its step's, grown = mu). In a channel "
               "without a live update only the da / db terms remain. The grown terms exceed the others only if "
               "grown > sigma and db > b (or da > a)."),
    terms=((("da", F(1)),), (("sigma", F(1)), ("db", F(1))), (("sigma", F(1)), ("da", F(1))),
           (("mu", F(1)), ("a", F(1))), (("mu", F(1)), ("b", F(1))),
           (("grown", F(1)), ("db", F(1))), (("grown", F(1)), ("da", F(1)))),
    counts=(),
    terms_kind="bound",
    lean_identity="""
(∀ a b w da db dw : ℝ,
  Ops.lerpMix (a + da) (b + db) (w + dw) - Ops.lerpMix a b w
    = (1 - w) * da + w * db + dw * (b - a) + dw * (db - da)) ∧
  ∀ (n : ℕ) (a b w da db dw : Fin n → ℝ),
    Ops.meanSquare n (fun i => Ops.lerpMix (a i + da i) (b i + db i) (w i + dw i) - Ops.lerpMix (a i) (b i) (w i))
      ≤ 7 * (Ops.meanSquare n da + Ops.meanSquare n (fun i => w i * db i)
        + Ops.meanSquare n (fun i => w i * da i) + Ops.meanSquare n (fun i => dw i * a i)
        + Ops.meanSquare n (fun i => dw i * b i) + Ops.meanSquare n (fun i => dw i * db i)
        + Ops.meanSquare n (fun i => dw i * da i))
""",
    lean_scaling="""
∀ (N α β σ δa δb μ : ℝ), 0 < N →
  (N ^ ({c0_da} * δa)) ^ 2 = (N ^ δa) ^ 2 ∧
  (N ^ ({c1_sigma} * σ + {c1_db} * δb)) ^ 2 = (N ^ σ) ^ 2 * (N ^ δb) ^ 2 ∧
  (N ^ ({c2_sigma} * σ + {c2_da} * δa)) ^ 2 = (N ^ σ) ^ 2 * (N ^ δa) ^ 2 ∧
  (N ^ ({c3_mu} * μ + {c3_a} * α)) ^ 2 = (N ^ μ) ^ 2 * (N ^ α) ^ 2 ∧
  (N ^ ({c4_mu} * μ + {c4_b} * β)) ^ 2 = (N ^ μ) ^ 2 * (N ^ β) ^ 2 ∧
  (N ^ ({c5_grown} * μ + {c5_db} * δb)) ^ 2 = (N ^ μ) ^ 2 * (N ^ δb) ^ 2 ∧
  (N ^ ({c6_grown} * μ + {c6_da} * δa)) ^ 2 = (N ^ μ) ^ 2 * (N ^ δa) ^ 2
""",
)

# ----- structural: concat, expand ------------------------------------------------------------------------

RESHAPE_FORWARD = Claim(
    name="reshape_forward",
    bounds=Bounds.EXACT,
    used_by="rules.forward / rules.delta (a reshape or permutation, `Reshape` without `slice`: [x] / [dx])",
    statement=("A reshape or permutation of the entries as executed (`Ops.reindex sigma x`: entry i is x[sigma i]) "
               "is a bijection sigma, so the mean square is exactly the input's: [x]. The bijection is the executed "
               "torch reshape / permute of all entries (`Reshape.run`: a feature regroup, an axis order, a traced "
               "physical_shape over batch x positions x features); `Reshape.reshape` checks only the exponents (equal "
               "sizes) and that an order is a permutation. Selections read `select_forward`. The same identity "
               "applies to a change dx. Deterministic."),
    terms=((("x", F(1)),),),
    lean_identity="""
∀ (m n : ℕ) (σ : Fin m → Fin n) (x : Fin n → ℝ)
  (hd_reshape : Function.Bijective σ), Ops.meanSquare m (Ops.reindex σ x) = Ops.meanSquare n x
""",
    lean_scaling="""
∀ (N ξ : ℝ), 0 < N →
  (N ^ ξ) ^ 2 = (N ^ ({c0_x} * ξ)) ^ 2
""",
)

RESHAPE_BACKWARD_SCATTER = Claim(
    name="reshape_backward_scatter",
    bounds=Bounds.EXACT,
    used_by="rules.backward (a reshape or permutation, a bijection: the output gradient scattered back, unchanged)",
    statement=("The backward of an injective selection of m output entries from n input entries scatters each "
               "output gradient into its selected input and is zero elsewhere. Consequently n times the input "
               "gradient mean square equals m times the output-gradient mean square. If m and n scale with "
               "exponents output_size and input_size, its RMS exponent is "
               "g + (output_size - input_size) / 2. Read for a bijection (`Reshape` without `slice`: m = n, exponent g); a "
               "selection reads `select_backward_scatter`."),
    terms=((('g', F(1)), ('output_size', F(1, 2)), ('input_size', F(-1, 2))),),
    lean_identity="""
∀ (m n : ℕ) (σ : Fin m → Fin n) (dy : Fin m → ℝ) (hp_injective_selection : Function.Injective σ),
  (n : ℝ) * Ops.meanSquare n (Ops.scatter σ dy) = (m : ℝ) * Ops.meanSquare m dy
""",
    lean_scaling="""
∀ (N γ output_size input_size : ℝ), 0 < N →
  (N ^ ({c0_g} * γ + {c0_output_size} * output_size + {c0_input_size} * input_size)) ^ 2 =
    (N ^ γ) ^ 2 * N ^ output_size / N ^ input_size
""",
    rests=(INJECTIVE_SELECTION,),
)

SELECT_FORWARD = Claim(
    name="select_forward",
    bounds=Bounds.EXACT,
    used_by=("rules.forward / rules.delta (a selection, `Reshape` with `slice`: a feature slice, an index select, a "
             "position gather) and the concat backward (each part's slice of g): [x] / [dx]"),
    statement=("A selection of entries as executed (`Ops.reindex sigma x` for any sigma: entry i is x[sigma i]) has "
               "m ms(out) = sum_j c_j x_j^2, c_j the number of times entry j is selected (0 or 1 for a slice, any "
               "count for a gather with repeats). The rules read [x]: the selected entries' mean square is of the "
               "whole input's order. The selection does not decide that (a slice holding all the energy has a larger "
               "scale, one holding none a smaller). EXACT pins the identity; the reading is exact only given the "
               "premise `assumptions.REPRESENTATIVE_SELECTION`, which every reader states (a reshape selection, a "
               "concat's slices of g). Deterministic."),
    terms=((("x", F(1)),),),
    lean_identity="""
∀ (m n : ℕ) (σ : Fin m → Fin n) (x : Fin n → ℝ),
  (m : ℝ) * Ops.meanSquare m (Ops.reindex σ x)
    = ∑ j, ((Finset.univ.filter fun i => σ i = j).card : ℝ) * x j ^ 2
""",
    lean_scaling="""
∀ (N ξ : ℝ), 0 < N →
  (N ^ ξ) ^ 2 = (N ^ ({c0_x} * ξ)) ^ 2
""",
    rests=(REPRESENTATIVE_SELECTION, INPUT_PROPORTIONAL_UPDATE, CONTRACTED_CONCAT_AXIS),
)

SELECT_BACKWARD_SCATTER = Claim(
    name="select_backward_scatter",
    bounds=Bounds.EXACT,
    used_by="rules.backward (a selection, `Reshape` with `slice`: scatter-add the output gradient into the input)",
    statement=("The backward of a selection of m output entries from n input entries scatter-adds each output "
               "gradient into its selected input: n ms(dx) = sum_j (sum_{i: sigma i = j} dy_i)^2. For an injective "
               "selection (each entry taken at most once: a range, an integer, a mask, distinct indices, an unbind) "
               "n ms(dx) = m ms(dy); an entry taken at most r times gives n ms(dx) <= r m ms(dy) (Cauchy-Schwarz over "
               "each entry's copies). The rules read g + (output_size - input_size) / 2, i.e. n ms(dx) = Theta(m "
               "ms(dy)); for a selection that may repeat an index its copies' gradients add, so this holds when each "
               "entry is taken a bounded number of times (implied by a recorded fixed index table) and there is no "
               "cancellation among the copies, the stated premise (`assumptions.REPEATED_SELECTION`, stated whenever "
               "the index map may repeat)."),
    terms=((('g', F(1)), ('output_size', F(1, 2)), ('input_size', F(-1, 2))),),
    lean_identity="""
∀ (m n : ℕ) (σ : Fin m → Fin n) (dy : Fin m → ℝ),
  (n : ℝ) * Ops.meanSquare n (Ops.scatter σ dy) = ∑ j, (∑ i ∈ Finset.univ.filter (fun i => σ i = j), dy i) ^ 2 ∧
  (∀ (hp_injective_selection : Function.Injective σ),
    (n : ℝ) * Ops.meanSquare n (Ops.scatter σ dy) = (m : ℝ) * Ops.meanSquare m dy) ∧
  ∀ r : ℕ, Serves.upper (∀ (hp_repeated_selection : ∀ j, (Finset.univ.filter (fun i => σ i = j)).card ≤ r),
    (n : ℝ) * Ops.meanSquare n (Ops.scatter σ dy) ≤ (r : ℝ) * ((m : ℝ) * Ops.meanSquare m dy))
""",
    lean_scaling="""
∀ (N γ output_size input_size : ℝ), 0 < N →
  (N ^ ({c0_g} * γ + {c0_output_size} * output_size + {c0_input_size} * input_size)) ^ 2 =
    (N ^ γ) ^ 2 * N ^ output_size / N ^ input_size
""",
    rests=(REPEATED_SELECTION, INJECTIVE_SELECTION),
)

CONCAT_FORWARD = Claim(
    name="concat_forward",
    bounds=Bounds.EXACT,
    used_by=("the concat primitive's rule set: forward / delta (per part, scale + (size - total) / 2, the max over the "
             "parts; total = the largest part's size) and the training term of its backward. A positions concat's "
             "parts all have the output's feature dims (size = total), so each reads its own scale: no position "
             "joins features, and the max is the per-position envelope, not a position-weighted mean"),
    statement=("The concatenation of k feature vectors as executed (`Ops.concat2` = torch.cat of two; "
               "`Ops.concatParts` nests it for k) has mean square ms(cat) = sum_i n_i ms_i / sum_i n_i, the "
               "size-weighted mean (an identity). With D = max_i n_i (the rule's total: the largest part's size) and "
               "the shares n_i ms_i / D, ms(cat) lies between the largest share / k and k times it: Theta(max of the "
               "shares) for a fixed number of parts. In exponents (n_i = N^size_i, D = N^total; the rule refuses parts "
               "growing along different axes): the output's scale is Theta(N^max_i(a_i + (size_i - total) / 2)), the "
               "exponent exact, its constant within [1/k, k] of the largest term's (D / sum_i n_i in [1/k, 1]). Parts "
               "of comparable size give the max of their scales; a part that is a vanishing fraction of the total is "
               "diluted by it (a size-1 part at scale N next to a size-N part at scale 1 gives N^(1/2), not N). "
               "Deterministic."),
    terms=((("a", F(1)), ("size_a", F(1, 2)), ("total", F(-1, 2))),
           (("b", F(1)), ("size_b", F(1, 2)), ("total", F(-1, 2)))),
    counts=("size_a", "size_b", "total"),
    terms_kind="identity",
    term_constants=(F(1), F(1)),          # each part's share of the total (m + n) ms(cat), exactly
    lean_identity="""
(∀ (m n : ℕ) (a : Fin m → ℝ) (b : Fin n → ℝ),
  ((m : ℝ) + n) * Ops.meanSquare (m + n) (Ops.concat2 a b) = m * Ops.meanSquare m a + n * Ops.meanSquare n b) ∧
(∀ (k : ℕ) (n : Fin k → ℕ) (a : (i : Fin k) → Fin (n i) → ℝ),
  Ops.concatSize k n = ∑ i, n i ∧
  (Ops.concatSize k n : ℝ) * Ops.meanSquare (Ops.concatSize k n) (Ops.concatParts k n a)
    = ∑ i, (n i : ℝ) * Ops.meanSquare (n i) (a i) ∧
  (∀ i, (n i : ℝ) / (Finset.univ.sup n : ℕ) * Ops.meanSquare (n i) (a i)
    ≤ k * Ops.meanSquare (Ops.concatSize k n) (Ops.concatParts k n a)) ∧
  (∀ (s : ℝ) (hd_concat_max : ∀ i, (n i : ℝ) / (Finset.univ.sup n : ℕ) * Ops.meanSquare (n i) (a i) ≤ s),
    Ops.meanSquare (Ops.concatSize k n) (Ops.concatParts k n a) ≤ k * s))
""",
    lean_scaling="""
∀ (N α β sa sb t : ℝ), 0 < N →
  (N ^ ({c0_a} * α + {c0_size_a} * sa + {c0_total} * t)) ^ 2 = N ^ sa * (N ^ α) ^ 2 / N ^ t ∧
  (N ^ ({c1_b} * β + {c1_size_b} * sb + {c1_total} * t)) ^ 2 = N ^ sb * (N ^ β) ^ 2 / N ^ t
""",
)

EXPAND_FORWARD = Claim(
    name="expand_forward",
    bounds=Bounds.EXACT,
    used_by="rules.forward / rules.delta (expand: [x], repeated features keep their scale)",
    statement=("A feature vector repeated K times per feature as executed (`Ops.expandCopies` = "
               "torch.repeat_interleave; the key/value heads shared by several query heads in grouped-query "
               "attention): the copies are exact, sum_j sum_c out_jc^2 = K sum_j x_j^2, so (K >= 1) the "
               "mean square over the n K output entries equals the input's. Deterministic. Exponent x. The "
               "copies are perfectly correlated, which matters downstream (their gradients add coherently "
               "or independently: `broadcast_backward_sum`) but not for the scale."),
    terms=((("x", F(1)),),),
    lean_identity="""
∀ (n K : ℕ) (x : Fin n → ℝ),
  ∑ j, ∑ c, (Ops.expandCopies K x j c) ^ 2 = (K : ℝ) * ∑ j, x j ^ 2 ∧
  (∀ (hr_at_least_one_term : 0 < K), (∑ j, ∑ c, (Ops.expandCopies K x j c) ^ 2) / ((n : ℝ) * K) = Ops.meanSquare n x)
""",
    lean_scaling="""
∀ (N ξ : ℝ), 0 < N →
  (N ^ ξ) ^ 2 = (N ^ ({c0_x} * ξ)) ^ 2
""",
)

CLAIMS: tuple[Claim, ...] = (
    ACT_GELU_EXACT, ACT_RELU_FORWARD, ACT_BOUNDED_FORWARD, ACT_SIGMOID_FORWARD, ACT_HARDSIGMOID_FORWARD,
    ACT_ABS_FORWARD, ACT_LEAKY_RELU_FORWARD, ACT_EXP_FORWARD, ACT_EXP_LIPSCHITZ, ACT_EXP_BACKWARD,
    ACT_EXP_SUBGAUSSIAN_FORWARD, ACT_EXP_SUBGAUSSIAN_CHANGE, ACT_EXP_SUBGAUSSIAN_BACKWARD,
    ACT_EXP_NONPOSITIVE_FORWARD, ACT_EXP_NONPOSITIVE_CHANGE, ACT_EXP_NONPOSITIVE_BACKWARD,
    ACT_SQRT_FORWARD, ACT_SQRT_LIPSCHITZ, ACT_SQRT_BACKWARD, ACT_GAUSSIAN_MOMENTS, ACT_LIPSCHITZ,
    ACT_RELU_CHANGE, ACT_SATURATING_CHANGE,
    ACT_BACKWARD_ADJOINT, ACT_BACKWARD,
    MUL_FORWARD, MUL_BACKWARD_ADJOINT, MUL_BACKWARD, MUL_DELTA,
    ADD_FORWARD, ADD_BOUND, ADD_BACKWARD,
    GAIN_FORWARD, GAIN_BACKWARD, GAIN_DELTA,
    BROADCAST_BACKWARD_ADJOINT, BROADCAST_BACKWARD_SUM, GAIN_PARAM_GRADIENT,
    RESIDUAL_FORWARD, RESIDUAL_BACKWARD,
    LERP_FORWARD, LERP_BACKWARD, LERP_DELTA,
    RESHAPE_FORWARD, RESHAPE_BACKWARD_SCATTER, SELECT_FORWARD, SELECT_BACKWARD_SCATTER, CONCAT_FORWARD,
    EXPAND_FORWARD,
)

# further Lean theorems (e.g. bridge lemmas about this area's ops) whose axioms the tests check
EXTRA_THEOREMS: tuple[str, ...] = ("integral_odd_gaussian", "Ops.residualStack_eq",
                                   "Ops.lerpMix_real", "Ops.gelu_real", "Ops.geluVjp_real",
                                   "Gelu.hasDerivAt_normCdf", "Gelu.normCdf_add_neg", "Gelu.normCdf_eq_integral",
                                   # the earlier independence versions of the weakened (pairwise-uncorrelated)
                                   # identities, proved as corollaries of the new ones
                                   "add_forward_identity_of_indep", "lerp_forward_identity_of_indep",
                                   "broadcast_backward_sum_identity_of_indep",
                                   "gain_param_gradient_identity_of_indep", "residual_forward_identity_of_indep",
                                   # the common-second-moment (s^2) forms of the per-term-moment identities
                                   "broadcast_backward_sum_identity_equal_moments",
                                   "gain_param_gradient_identity_equal_moments",
                                   "residual_forward_identity_equal_moments")

# the claims, exported by name from `tensor_engine.claims`
__all__ = claim_exports(globals())

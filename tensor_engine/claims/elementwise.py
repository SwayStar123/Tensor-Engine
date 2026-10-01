"""Elementwise and structural ops: act, bias, gain, mul, add, residual, normalized residual, lerp, offset,
concat, expand (forward and backward).

Lean: statements generated into `formal/TensorEngine/Generated/Elementwise.lean`; proofs in
`formal/TensorEngine/Proofs/Elementwise.lean`; the ops they are about in
`formal/TensorEngine/Ops/Elementwise.lean` (executed on Float by `primcheck_elementwise` and compared with
torch by `tests/test_lean_differential_elementwise.py`)."""
from __future__ import annotations

from .core import F, Claim, PROBABILITY

AREA = "Elementwise"
# Lean modules the generated statements import (besides Mathlib and TensorEngine.OpsReal): the area's
# executable ops over ℝ (formal/TensorEngine/OpsReal/Elementwise.lean)
LEAN_IMPORTS = ("TensorEngine.OpsReal.Elementwise",)

# ----- activations ---------------------------------------------------------------------------------------

ACT_RELU_FORWARD = Claim(
    name="act_relu_forward",
    used_by="rules.forward / rules.delta (act, relu: output scale = input scale), constants.act_rms (relu)",
    statement=("ReLU as executed (`Ops.relu`: max(x, 0); `torch_ops.act(x, 'relu')`). (1) It is positively "
               "homogeneous, relu(c z) = c relu(z) for c >= 0, so scaling the input by N^x scales the output by "
               "exactly the same factor whatever the input's distribution: exponent x (deterministic). (2) For "
               "a Gaussian pre-activation z ~ N(0, v) (the unit-scaling assumption of constants.py): "
               "E[relu(z)^2] = v / 2, exactly (relu(z)^2 + relu(-z)^2 = z^2 and z is symmetric); so the "
               "output's RMS is the input's times sqrt(1/2), a pure constant. The 1/2 is exact; "
               "Gauss-Hermite quadrature on the kink is not."),
    terms=((("x", F(1)),),),
    constants=(("second_moment", F(1, 2)),),
    lean_identity="""
(∀ (c z : ℝ), 0 ≤ c → Ops.relu (c * z) = c * Ops.relu z) ∧
  ∀ (v : NNReal), ∫ z, (Ops.relu z) ^ 2 ∂(gaussianReal 0 v) = (v : ℝ) * {k_second_moment}
""",
    lean_scaling="""
∀ (N ξ : ℝ), 0 < N →
  (N ^ ξ) ^ 2 * {k_second_moment} = (N ^ ({c0_x} * ξ)) ^ 2 * {k_second_moment}
""",
)

ACT_BOUNDED_FORWARD = Claim(
    name="act_bounded_forward",
    used_by="rules.forward / rules.delta (act: tanh, silu, gelu; the BOUNDED_INPUT requirement that the input be O(1))",
    statement=("tanh and SiLU as executed (`Ops.tanhAct`, `Ops.silu`; exact GELU needs the error function, which "
               "Lean's Float lacks, so it has no executable op and is not covered; it behaves like SiLU). "
               "Per entry, deterministic: |tanh z| <= |z|, |tanh z| <= 1, |tanh z| >= |z| / (1 + |z|); "
               "|silu z| <= |z|, |silu z| >= |z| / (1 + exp|z|). Hence for a vector with every entry "
               "bounded by R: ms(x) / (1 + R)^2 <= ms(tanh x) <= min(ms(x), 1) and "
               "ms(x) / (1 + exp R)^2 <= ms(silu x) <= ms(x) (ms = mean square). So for an O(1)-bounded input "
               "the output's scale is the input's up to constants (exponent x: the rule's [x]); for a large "
               "input tanh saturates at 1 (so [x] is only right for x <= 0, which is the BOUNDED_INPUT "
               "requirement). The two-sided bound needs |x_i| <= R for every entry; a Gaussian input has "
               "unbounded entries, which this claim does not cover (it needs a tail bound)."),
    terms=((("x", F(1)),),),
    lean_identity="""
(∀ z : ℝ, |Ops.tanhAct z| ≤ |z| ∧ |Ops.tanhAct z| ≤ 1 ∧ |z| / (1 + |z|) ≤ |Ops.tanhAct z|) ∧
  (∀ z : ℝ, |Ops.silu z| ≤ |z| ∧ |z| / (1 + Real.exp |z|) ≤ |Ops.silu z|) ∧
  ∀ (n : ℕ) (R : ℝ) (x : Fin n → ℝ), (∀ i, |x i| ≤ R) →
    Ops.meanSquare n (fun i => Ops.tanhAct (x i)) ≤ Ops.meanSquare n x ∧
    Ops.meanSquare n (fun i => Ops.tanhAct (x i)) ≤ 1 ∧
    Ops.meanSquare n x / (1 + R) ^ 2 ≤ Ops.meanSquare n (fun i => Ops.tanhAct (x i)) ∧
    Ops.meanSquare n (fun i => Ops.silu (x i)) ≤ Ops.meanSquare n x ∧
    Ops.meanSquare n x / (1 + Real.exp R) ^ 2 ≤ Ops.meanSquare n (fun i => Ops.silu (x i))
""",
    lean_scaling="""
∀ (N ξ : ℝ), 0 < N →
  (N ^ ξ) ^ 2 = (N ^ ({c0_x} * ξ)) ^ 2
""",
)

ACT_SIGMOID_FORWARD = Claim(
    name="act_sigmoid_forward",
    used_by="rules.forward (act, sigmoid: ENGINE DISCREPANCY, see statement)",
    statement=("The sigmoid as executed (`Ops.sigmoid`: 1 / (1 + exp(-x))) is strictly between 0 and 1 and, per "
               "entry, sigmoid(z) >= 1 / (1 + exp|z|); so for a vector with every entry bounded by R (and "
               "n > 0): 1 / (1 + exp R)^2 <= ms(sigmoid x) <= 1. The output's scale is therefore O(1) "
               "(exponent 0) whatever the input's scale: sigmoid(0) = 1/2, it does NOT shrink with a small "
               "input (the rule forward [x] for sigmoid is only right at x = 0 exactly, and under-estimates "
               "the scale for x < 0; for the change dsigmoid ~ dx / 4 the delta rule's [dx] is right). "
               "Deterministic."),
    terms=((),),
    lean_identity="""
(∀ z : ℝ, 0 < Ops.sigmoid z ∧ Ops.sigmoid z < 1 ∧ 1 / (1 + Real.exp |z|) ≤ Ops.sigmoid z) ∧
  ∀ (n : ℕ) (R : ℝ) (x : Fin n → ℝ), 0 < n → (∀ i, |x i| ≤ R) →
    1 / (1 + Real.exp R) ^ 2 ≤ Ops.meanSquare n (fun i => Ops.sigmoid (x i)) ∧
    Ops.meanSquare n (fun i => Ops.sigmoid (x i)) ≤ 1
""",
    lean_scaling="""
∀ (N : ℝ), 0 < N → (N ^ (0 : ℝ)) ^ 2 = 1
""",
)

ACT_BACKWARD_ADJOINT = Claim(
    name="act_backward_adjoint",
    used_by="rules.backward (act: the executed backward maps are the vector-Jacobian products of the activations)",
    statement=("`Ops.tanhVjp`, `Ops.sigmoidVjp`, `Ops.siluVjp` and `Ops.reluVjp` are the vector-Jacobian products "
               "of the executed activations (they are what torch autograd of `torch_ops.act` computes, checked "
               "by tests/test_lean_differential_elementwise.py): for every direction v, the derivative at t = 0 of "
               "t -> sum_i dy_i act(x_i + t v_i) is sum_i vjp(dy_i, x_i) v_i (HasDerivAt). ReLU needs x_i != 0 "
               "(at the kink torch's subgradient is 0, which is not a derivative). Deterministic. "
               "No exponent reading."),
    terms=(),
    lean_identity="""
∀ (n : ℕ) (dy x v : Fin n → ℝ),
  HasDerivAt (fun t : ℝ => ∑ i, dy i * Ops.tanhAct (x i + t * v i))
      (∑ i, Ops.tanhVjp (dy i) (x i) * v i) 0 ∧
    HasDerivAt (fun t : ℝ => ∑ i, dy i * Ops.sigmoid (x i + t * v i))
      (∑ i, Ops.sigmoidVjp (dy i) (x i) * v i) 0 ∧
    HasDerivAt (fun t : ℝ => ∑ i, dy i * Ops.silu (x i + t * v i))
      (∑ i, Ops.siluVjp (dy i) (x i) * v i) 0 ∧
    ((∀ i, x i ≠ 0) →
      HasDerivAt (fun t : ℝ => ∑ i, dy i * Ops.relu (x i + t * v i))
        (∑ i, Ops.reluVjp (dy i) (x i) * v i) 0)
""",
)

ACT_BACKWARD = Claim(
    name="act_backward",
    used_by="rules.backward (act: gradient scale = the output gradient's)",
    statement=("The backward maps of the activations as executed (`Ops.reluVjp`, `Ops.tanhVjp`, "
               "`Ops.sigmoidVjp`, `Ops.siluVjp`) multiply the incoming gradient entrywise by act'(x_i), a "
               "number bounded independent of x: |act'| <= 1 (relu, tanh), <= 1/4 (sigmoid), <= 3/2 (silu; "
               "the true supremum is about 1.1). Hence for every dy and x, ms(vjp) <= c^2 ms(dy) with "
               "c = 1, 1, 1/4, 3/2 respectively. Deterministic. The rule's gradient exponent g is therefore an "
               "upper bound; it is attained when act' is O(1) on a non-vanishing fraction of the entries "
               "(an O(1) input; for a saturated tanh / sigmoid the gradient is smaller). Exact GELU has no "
               "executable op and is not covered (|gelu'| <= 1.13)."),
    terms=((("g", F(1)),),),
    lean_identity="""
∀ (n : ℕ) (dy x : Fin n → ℝ),
  Ops.meanSquare n (fun i => Ops.reluVjp (dy i) (x i)) ≤ Ops.meanSquare n dy ∧
  Ops.meanSquare n (fun i => Ops.tanhVjp (dy i) (x i)) ≤ Ops.meanSquare n dy ∧
  Ops.meanSquare n (fun i => Ops.sigmoidVjp (dy i) (x i)) ≤ (1 / 4) ^ 2 * Ops.meanSquare n dy ∧
  Ops.meanSquare n (fun i => Ops.siluVjp (dy i) (x i)) ≤ (3 / 2) ^ 2 * Ops.meanSquare n dy
""",
    lean_scaling="""
∀ (N γ : ℝ), 0 < N →
  (N ^ γ) ^ 2 = (N ^ ({c0_g} * γ)) ^ 2
""",
)

ACT_GAUSSIAN_MOMENTS = Claim(
    name="act_gaussian_moments",
    used_by="constants.act_rms (unit-scaling constants of tanh / silu / sigmoid: provable brackets for the quadrature)",
    statement=("For a Gaussian pre-activation z ~ N(0, v) (the unit-scaling assumption of constants.py) and the "
               "activations as executed: E[tanh(z)^2] <= min(v, 1); E[silu(z)^2] <= v (|act z| <= |z|, "
               "`act_bounded_forward`); and sigmoid(z) = 1/2 + tanh(z/2)/2, so E[sigmoid(z)^2] = "
               "1/4 + E[tanh(z/2)^2] / 4 (the cross term is the mean of an odd function under a symmetric "
               "law), which lies in [1/4, 1]. These are brackets, not the constants: tanh, silu and gelu have "
               "no closed-form E[act^2] (it is a Gaussian integral that constants.py evaluates by "
               "quadrature); the brackets make that quadrature checkable (tests/test_claims_elementwise.py). "
               "Only relu's constant is exact: `act_relu_forward`. Exact GELU has no executable op (no erf "
               "in Float) and is not covered. No exponent reading."),
    terms=(),
    lean_identity="""
∀ (v : NNReal),
  ∫ z, (Ops.tanhAct z) ^ 2 ∂(gaussianReal 0 v) ≤ min (v : ℝ) 1 ∧
  ∫ z, (Ops.silu z) ^ 2 ∂(gaussianReal 0 v) ≤ (v : ℝ) ∧
  ∫ z, (Ops.sigmoid z) ^ 2 ∂(gaussianReal 0 v)
    = 1 / 4 + (∫ z, (Ops.tanhAct (z / 2)) ^ 2 ∂(gaussianReal 0 v)) / 4 ∧
  1 / 4 ≤ ∫ z, (Ops.sigmoid z) ^ 2 ∂(gaussianReal 0 v) ∧
  ∫ z, (Ops.sigmoid z) ^ 2 ∂(gaussianReal 0 v) ≤ 1
""",
)

ACT_LIPSCHITZ = Claim(
    name="act_lipschitz",
    used_by="rules.delta (act: the change of the output is bounded by the change of the input)",
    statement=("The activations as executed (`Ops.relu`, `Ops.tanhAct`, `Ops.sigmoid`, `Ops.silu`) are Lipschitz: "
               "|act(a) - act(b)| <= c |a - b| with c = 1, 1, 1/4, 3/2 (the same constants as the derivative "
               "bounds of `act_backward`; the true Lipschitz constant of silu is about 1.1). Hence the change of "
               "an activation's output caused by a change d of its input obeys, for every x and d: "
               "ms(act(x + d) - act(x)) <= c^2 ms(d). Deterministic, no assumption on the size of d (a large "
               "change saturates tanh / sigmoid and is smaller). The delta rule's [dx] is therefore an upper "
               "bound, attained when act' is O(1) on a non-vanishing fraction of the entries (for sigmoid the "
               "constant 1/4 is the maximum of act', at x = 0). Exact GELU has no executable op and is not "
               "covered (its Lipschitz constant is about 1.13)."),
    terms=((("dx", F(1)),),),
    lean_identity="""
∀ (n : ℕ) (x d : Fin n → ℝ),
  Ops.meanSquare n (fun i => Ops.relu (x i + d i) - Ops.relu (x i)) ≤ Ops.meanSquare n d ∧
  Ops.meanSquare n (fun i => Ops.tanhAct (x i + d i) - Ops.tanhAct (x i)) ≤ Ops.meanSquare n d ∧
  Ops.meanSquare n (fun i => Ops.sigmoid (x i + d i) - Ops.sigmoid (x i)) ≤ (1 / 4) ^ 2 * Ops.meanSquare n d ∧
  Ops.meanSquare n (fun i => Ops.silu (x i + d i) - Ops.silu (x i)) ≤ (3 / 2) ^ 2 * Ops.meanSquare n d
""",
    lean_scaling="""
∀ (N δ : ℝ), 0 < N →
  (N ^ δ) ^ 2 = (N ^ ({c0_dx} * δ)) ^ 2
""",
)

# ----- mul (GLU gates) -------------------------------------------------------------------------------------

MUL_FORWARD = Claim(
    name="mul_forward",
    used_by="rules.forward (mul: [a + b])",
    statement=("The elementwise product as executed (`Ops.mulElem`: a * b) of two independent random entries "
               "X, Y (both with finite second moment): E[(XY)^2] = E[X^2] E[Y^2]. No mean-zero assumption "
               "is needed, only independence of the two tensors' entries (as at init for a GLU's two "
               "projections x = W1 u, y = W2 u of independent matrices, which are uncorrelated and, if "
               "Gaussian, independent). Exponent: a + b. For dependent factors the exponent is the same for "
               "a Gaussian pair but the constant changes: X = Y gives E[X^4] = 3 E[X^2]^2 (not covered by "
               "this claim)."),
    terms=((("a", F(1)), ("b", F(1))),),
    lean_identity=PROBABILITY + """
  (X Y : Ω → ℝ),
  MemLp X 2 →
  MemLp Y 2 →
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
    used_by="rules.backward (mul: [g + b, g + a])",
    statement=("The gradient w.r.t. one factor of a product as executed (`Ops.mulElem dy other`, see "
               "`mul_backward_adjoint`) for an incoming gradient entry DY independent of the other factor's "
               "entry B (the standard gradient-independence approximation: in a real network the gradient is "
               "computed from a pass that used B, so this is exact only in the wide limit): "
               "E[(DY B)^2] = E[DY^2] E[B^2]. Exponent: g + other."),
    terms=((("g", F(1)), ("other", F(1))),),
    lean_identity=PROBABILITY + """
  (DY B : Ω → ℝ),
  MemLp DY 2 →
  MemLp B 2 →
  IndepFun DY B →
  ∫ ω, (Ops.mulElem (DY ω) (B ω)) ^ 2 = (∫ ω, (DY ω) ^ 2) * ∫ ω, (B ω) ^ 2
""",
    lean_scaling="""
∀ (N γ β : ℝ), 0 < N →
  (N ^ γ) ^ 2 * (N ^ β) ^ 2 = (N ^ ({c0_g} * γ + {c0_other} * β)) ^ 2
""",
)

MUL_DELTA = Claim(
    name="mul_delta",
    used_by="rules._product_delta (mul, and the bilinear ops contract / attend with their sum gain)",
    statement=("The change of a product as executed (`Ops.mulElem`) when its factors change by da, db: "
               "(a + da)(b + db) - a b = da b + a db + da db, exactly (the three terms of the rule's "
               "`_product_delta`). For vectors, ms(change) <= 3 (ms(da b) + ms(a db) + ms(da db)) "
               "(deterministic, (p + q + r)^2 <= 3 (p^2 + q^2 + r^2)), so the max of the three terms' scales "
               "is the change's scale up to a constant, with equality of the exponent unless the terms cancel."),
    terms=((("da", F(1)), ("b", F(1))), (("a", F(1)), ("db", F(1))), (("da", F(1)), ("db", F(1)))),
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
)

# ----- sums: bias, add, offset ---------------------------------------------------------------------------

ADD_FORWARD = Claim(
    name="add_forward",
    used_by="rules.forward (bias: [x, b]; add: [a, b]; offset: [x, 1])",
    statement=("The sum of two tensors as executed (`Ops.biasAdd`: x + b; the `add` op; `Ops.offsetBy` for a "
               "constant): for independent random entries X, Y with finite second moments and E[X] = 0 "
               "(one of the two mean-zero suffices): E[(X + Y)^2] = E[X^2] + E[Y^2], since "
               "E[XY] = E[X] E[Y] = 0. So the sum's scale exponent is the max of the parts' (the rule's "
               "[x, b] / list(xs)). For a constant offset c (Y = c): E[(X + c)^2] = E[X^2] + c^2 (X mean "
               "zero): exponent max(x, 0). If the parts are correlated or have non-zero means the sum can "
               "cancel (x = -b gives 0): the max is then only an upper bound up to a constant, see "
               "`add_bound`."),
    terms=((("a", F(1)),), (("b", F(1)),)),
    lean_identity=PROBABILITY + """
  (X Y : Ω → ℝ) (c : ℝ),
  (MemLp X 2 → MemLp Y 2 → IndepFun X Y → ∫ ω, X ω = 0 →
    ∫ ω, (Ops.biasAdd (X ω) (Y ω)) ^ 2 = (∫ ω, (X ω) ^ 2) + ∫ ω, (Y ω) ^ 2) ∧
  (MemLp X 2 → ∫ ω, X ω = 0 → ∫ ω, (Ops.offsetBy (X ω) c) ^ 2 = (∫ ω, (X ω) ^ 2) + c ^ 2)
""",
    lean_scaling="""
∀ (N α β : ℝ), 0 < N →
  (N ^ α) ^ 2 + (N ^ β) ^ 2 = (N ^ ({c0_a} * α)) ^ 2 + (N ^ ({c1_b} * β)) ^ 2
""",
)

ADD_BOUND = Claim(
    name="add_bound",
    used_by="rules.delta (bias, add, offset: the change of a sum is the sum of the changes)",
    statement=("For any two tensors, with no assumption on their relation (so also for changes, which are "
               "correlated by construction): (x + y)^2 <= 2 (x^2 + y^2) per entry and "
               "ms(x + y) <= 2 (ms(x) + ms(y)) for vectors (`Ops.biasAdd`). The scale of a sum is at most the "
               "max of the parts' scales up to the constant 2 (the rule's max of the terms); a lower bound "
               "needs the parts not to cancel (independent mean-zero parts: `add_forward`). If one part is "
               "zero (an absent change) the sum is the other, exactly."),
    terms=((("a", F(1)),), (("b", F(1)),)),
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
)

ADD_BACKWARD = Claim(
    name="add_backward",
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
    used_by="rules.forward (gain: [sigma + x]; scale: [x + factor])",
    statement=("A learned gain as executed (`Ops.gainMul`: x_i * w_i, `torch_ops.gain`; the `scale` op is the "
               "case of one fixed multiplier c, `Ops.scaleBy`): ms(x w) = (sum_i w_i^2 x_i^2) / n exactly, so "
               "for a uniform gain ms(c x) = c^2 ms(x) and, whenever lo <= w_i^2 <= hi for all i, "
               "lo ms(x) <= ms(x w) <= hi ms(x). Deterministic. Reading for the rule, which uses the gain's "
               "entry scale (exponent sigma) as the multiplier: exact when the entries share one scale, an "
               "upper bound by the largest entry otherwise, and a mean weighted by x_i^2 (not the gain's own "
               "RMS) when the gain is non-uniform and x is not flat (as for `rms_norm_output_nonuniform`)."),
    terms=((("sigma", F(1)), ("x", F(1))),),
    lean_identity="""
∀ (n : ℕ) (lo hi : ℝ) (w x : Fin n → ℝ),
  Ops.meanSquare n (fun i => Ops.gainMul (x i) (w i)) = (∑ i, w i ^ 2 * x i ^ 2) / n ∧
  (∀ c : ℝ, Ops.meanSquare n (fun i => Ops.scaleBy (x i) c) = c ^ 2 * Ops.meanSquare n x) ∧
  ((∀ i, lo ≤ w i ^ 2) → lo * Ops.meanSquare n x ≤ Ops.meanSquare n (fun i => Ops.gainMul (x i) (w i))) ∧
  ((∀ i, w i ^ 2 ≤ hi) → Ops.meanSquare n (fun i => Ops.gainMul (x i) (w i)) ≤ hi * Ops.meanSquare n x)
""",
    lean_scaling="""
∀ (N σ ξ : ℝ), 0 < N →
  (N ^ σ) ^ 2 * (N ^ ξ) ^ 2 = (N ^ ({c0_sigma} * σ + {c0_x} * ξ)) ^ 2
""",
)

GAIN_BACKWARD = Claim(
    name="gain_backward",
    used_by="rules.backward (gain: [g + sigma]; scale: [g + factor])",
    statement=("The backward map of a gain w.r.t. its input as executed (`Ops.gainVjpX dy w`: dy_i * w_i; "
               "what torch autograd of `torch_ops.gain` computes) is the vector-Jacobian product: the "
               "derivative at t = 0 of t -> sum_i dy_i (x_i + t v_i) w_i is sum_i (dy_i w_i) v_i; and "
               "ms(dy w) = (sum_i dy_i^2 w_i^2) / n, so for a uniform multiplier c (the `scale` op) "
               "ms = c^2 ms(dy), and lo ms(dy) <= ms(dy w) <= hi ms(dy) for lo <= w_i^2 <= hi. "
               "Deterministic. Same non-uniform caveat as `gain_forward`. Exponent g + sigma."),
    terms=((("g", F(1)), ("sigma", F(1))),),
    lean_identity="""
∀ (n : ℕ) (lo hi : ℝ) (dy w x v : Fin n → ℝ),
  HasDerivAt (fun t : ℝ => ∑ i, dy i * Ops.gainMul (x i + t * v i) (w i))
      (∑ i, Ops.gainVjpX (dy i) (w i) * v i) 0 ∧
    Ops.meanSquare n (fun i => Ops.gainVjpX (dy i) (w i)) = (∑ i, dy i ^ 2 * w i ^ 2) / n ∧
    (∀ c : ℝ, Ops.meanSquare n (fun i => Ops.gainVjpX (dy i) c) = c ^ 2 * Ops.meanSquare n dy) ∧
    ((∀ i, lo ≤ w i ^ 2) →
      lo * Ops.meanSquare n dy ≤ Ops.meanSquare n (fun i => Ops.gainVjpX (dy i) (w i))) ∧
    ((∀ i, w i ^ 2 ≤ hi) →
      Ops.meanSquare n (fun i => Ops.gainVjpX (dy i) (w i)) ≤ hi * Ops.meanSquare n dy)
""",
    lean_scaling="""
∀ (N γ σ : ℝ), 0 < N →
  (N ^ γ) ^ 2 * (N ^ σ) ^ 2 = (N ^ ({c0_g} * γ + {c0_sigma} * σ)) ^ 2
""",
)

GAIN_DELTA = Claim(
    name="gain_delta",
    used_by="rules.delta (gain: [sigma + dx, mu + x])",
    statement=("The change of a gain's output as executed (`Ops.gainMul`: x * w) when the input changes by dx and "
               "the gain by dw: (x + dx)(w + dw) - x w = dx w + x dw + dx dw, exactly; for vectors "
               "ms(change) <= 3 (ms(dx w) + ms(x dw) + ms(dx dw)) (deterministic). The first two terms are the "
               "rule's [sigma + dx, mu + x] (gain scale sigma, its update's scale mu); the second-order term "
               "dx dw (scale dx + mu) is NOT in the rule (it IS in `_product_delta`, the rule for mul / "
               "contract / attend): it is dominated by sigma + dx when mu <= sigma, i.e. when the gain's step "
               "is at most its own size, and would otherwise be missing."),
    terms=((("sigma", F(1)), ("dx", F(1))), (("mu", F(1)), ("x", F(1)))),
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
  (N ^ ({c1_mu} * μ + {c1_x} * ξ)) ^ 2 = (N ^ μ) ^ 2 * (N ^ ξ) ^ 2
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
    used_by="rules.param_activation (bias, norm: gradient_sum_gain) and rules.backward (expand)",
    statement=("The gradient of a bias broadcast over K rows (`Ops.biasVjpB`) or of a feature repeated K times "
               "(`Ops.expandVjp`) is the sum over the K incoming gradient entries dy_c = m + xi_c (xi_c independent, "
               "mean zero, second moment s^2; m a common part, e.g. what training aligns): "
               "E[(sum_c dy_c)^2] = K^2 m^2 + K s^2 (the same identity as `sum_of_mean_plus_noise`, here for "
               "the executed backward ops). With K = N^copies: exponent max(copies + mean, copies/2 + noise): "
               "coherent (m) when training has aligned the entries, a CLT sum (xi) at init. Independence "
               "across copies is the assumption, and fails for copies that see the same data (e.g. heads "
               "sharing a query)."),
    terms=((("copies", F(1)), ("mean", F(1))), (("copies", F(1, 2)), ("noise", F(1)))),
    lean_identity=PROBABILITY + """
  (K n : ℕ) (m s : ℝ) (ξ : Fin K → Ω → ℝ) (j : Fin n),
  (∀ c, MemLp (ξ c) 2) →
  iIndepFun ξ →
  (∀ c, ∫ ω, ξ c ω = 0) →
  (∀ c, ∫ ω, (ξ c ω) ^ 2 = s ^ 2) →
  ∫ ω, (Ops.biasVjpB (fun c _ => m + ξ c ω) j) ^ 2 = (K : ℝ) ^ 2 * m ^ 2 + (K : ℝ) * s ^ 2 ∧
  ∫ ω, (Ops.expandVjp (fun _ c => m + ξ c ω) j) ^ 2 = (K : ℝ) ^ 2 * m ^ 2 + (K : ℝ) * s ^ 2
""",
    lean_scaling="""
∀ (N k μ σ : ℝ), 0 < N →
  (N ^ k) ^ 2 * (N ^ μ) ^ 2 + N ^ k * (N ^ σ) ^ 2
    = (N ^ ({c0_copies} * k + {c0_mean} * μ)) ^ 2 + (N ^ ({c1_copies} * k + {c1_noise} * σ)) ^ 2
""",
)

GAIN_PARAM_GRADIENT = Claim(
    name="gain_param_gradient",
    used_by="rules.param_activation (gain, lerp weight, normalized-residual step: x + gradient_sum_gain)",
    statement=("The gradient of a gain vector broadcast over K rows (`Ops.gainVjpW dy x j = sum_c dy_cj x_cj`) for "
               "incoming gradient entries dy_c = m + xi_c (xi_c independent, mean zero, second moment s^2) and "
               "fixed x: E[(sum_c x_c (m + xi_c))^2] = (sum_c x_c)^2 m^2 + (sum_c x_c^2) s^2. With K = N^copies "
               "entries x_c of scale N^x that do not cancel in sum_c x_c (e.g. one sign, or a common part): "
               "exponent max(copies + x + mean, copies/2 + x + noise); for entries x_c of random sign "
               "(sum_c x_c)^2 ~ K x^2 and the coherent term is an over-estimate."),
    terms=((("copies", F(1)), ("x", F(1)), ("mean", F(1))), (("copies", F(1, 2)), ("x", F(1)), ("noise", F(1)))),
    lean_identity=PROBABILITY + """
  (K n : ℕ) (m s : ℝ) (ξ : Fin K → Ω → ℝ) (x : Fin K → Fin n → ℝ) (j : Fin n),
  (∀ c, MemLp (ξ c) 2) →
  iIndepFun ξ →
  (∀ c, ∫ ω, ξ c ω = 0) →
  (∀ c, ∫ ω, (ξ c ω) ^ 2 = s ^ 2) →
  ∫ ω, (Ops.gainVjpW (fun c _ => m + ξ c ω) x j) ^ 2
    = (∑ c, x c j) ^ 2 * m ^ 2 + (∑ c, x c j ^ 2) * s ^ 2
""",
    lean_scaling="""
∀ (N k ξ μ σ : ℝ), 0 < N →
  (N ^ k * N ^ ξ) ^ 2 * (N ^ μ) ^ 2 + (N ^ k * (N ^ ξ) ^ 2) * (N ^ σ) ^ 2
    = (N ^ ({c0_copies} * k + {c0_x} * ξ + {c0_mean} * μ)) ^ 2
      + (N ^ ({c1_copies} * k + {c1_x} * ξ + {c1_noise} * σ)) ^ 2
""",
)

# ----- residual -------------------------------------------------------------------------------------------

RESIDUAL_FORWARD = Claim(
    name="residual_forward",
    used_by="rules.forward (residual: branches summed over depth stay within the stream's scale at init)",
    statement=("A stream x0 through L residual blocks as executed (`Ops.residualStack`: L applications of "
               "`Ops.residualAdd`, h <- h + factor * branch_l, = torch_ops.residual L times) whose branches b_l "
               "are independent, mean zero and of second moment s^2 (and the stream's start x0 fixed, or random and "
               "independent of the branches, by conditioning, with x0^2 read as E[x0^2]): "
               "E[(output)^2] = x0^2 + L factor^2 s^2. This is the CLT stack identity the rule's depth term rests "
               "on; its hypothesis is an approximation at init, since block l's branch is computed from the "
               "stream, which contains the earlier branches (it is exact when the blocks' branches are "
               "independent of each other, as random-weight blocks make them to leading order). Exponent: "
               "max(stream, factor + depth/2 + branch); the rule requires the second term to be <= the first "
               "(the stream is not dominated by the branches) and returns [stream]. For branches that share a "
               "common part (what training aligns) the sum is coherent, L^2 instead of L: "
               "`sum_of_mean_plus_noise` (the rule's `sum_gains`)."),
    terms=((("stream", F(1)),), (("factor", F(1)), ("depth", F(1, 2)), ("branch", F(1)))),
    lean_identity=PROBABILITY + """
  (L : ℕ) (a x0 s : ℝ) (b : Fin L → Ω → ℝ),
  (∀ l, MemLp (b l) 2) →
  iIndepFun b →
  (∀ l, ∫ ω, b l ω = 0) →
  (∀ l, ∫ ω, (b l ω) ^ 2 = s ^ 2) →
  ∫ ω, (Ops.residualStack a x0 (fun l => b l ω)) ^ 2 = x0 ^ 2 + (L : ℝ) * (a ^ 2 * s ^ 2)
""",
    lean_scaling="""
∀ (N ς k κ β : ℝ), 0 < N →
  (N ^ ς) ^ 2 + N ^ k * ((N ^ κ) ^ 2 * (N ^ β) ^ 2)
    = (N ^ ({c0_stream} * ς)) ^ 2 + (N ^ ({c1_factor} * κ + {c1_depth} * k + {c1_branch} * β)) ^ 2
""",
)

RESIDUAL_BACKWARD = Claim(
    name="residual_backward",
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

NORMALIZED_RESIDUAL_FORWARD = Claim(
    name="normalized_residual_forward",
    used_by="rules.forward (residual, normalized: [ONE]: renormalised to unit RMS after every block)",
    statement=("The nGPT residual as executed (`Ops.normResidual` = torch_ops.normalized_residual: "
               "h_i = x_i + factor step_i (branch_i - x_i), then h * rsqrt(mean(h^2) + eps), eps >= 0 inside "
               "the root): h_i = (1 - c_i) x_i + c_i branch_i with c_i = factor step_i (an interpolation), and "
               "for every x, branch, step: ms(out) = ms(h) / (ms(h) + eps) <= 1. Deterministic. So the output "
               "has unit RMS up to the factor ms(h) / (ms(h) + eps) = 1 - O(eps / ms(h)) (exactly 1 for "
               "eps = 0, h != 0; it assumes ms(h) >> eps, i.e. a stream not at the 1e-6 RMS level); the "
               "rule's [ONE] is this. The unit RMS holds whatever the scales of the stream and the branch "
               "(it is the norm's output scale, `rms_norm_output` with gain 1)."),
    terms=((),),
    lean_identity="""
∀ (n : ℕ) (eps factor : ℝ) (step x br : Fin n → ℝ), 0 ≤ eps →
  (∀ i, Ops.normResidualMix factor step x br i
      = (1 - factor * step i) * x i + (factor * step i) * br i) ∧
  Ops.meanSquare n (Ops.normResidual eps factor step x br)
      = Ops.meanSquare n (Ops.normResidualMix factor step x br)
        / (Ops.meanSquare n (Ops.normResidualMix factor step x br) + eps) ∧
  Ops.meanSquare n (Ops.normResidual eps factor step x br) ≤ 1
""",
    lean_scaling="""
∀ (N : ℝ), 0 < N → (N ^ (0 : ℝ)) ^ 2 = 1
""",
)

NORMALIZED_RESIDUAL_BACKWARD = Claim(
    name="normalized_residual_backward",
    used_by="rules.backward (residual, normalized: [g, g + factor + step]) and rules.param_activation (the step)",
    statement=("The backward maps of the nGPT residual as executed (`Ops.normResidualVjpX / Branch / Step`, = what "
               "torch autograd of `torch_ops.normalized_residual` w.r.t. x, branch and step computes, checked by "
               "tests/test_lean_differential_elementwise.py) are the vector-Jacobian products: with u = "
               "`Ops.rmsnormVjp eps dy h` the gradient at the pre-norm mix h (the RMS norm's backward, "
               "`rms_norm_backward_adjoint`), dx_i = u_i (1 - c_i), dbranch_i = u_i c_i, "
               "dstep_i = u_i factor (branch_i - x_i), c_i = factor step_i; the derivatives at t = 0 of "
               "t -> <dy, normResidual (x + t v) ..> etc. are <dx, v> (HasDerivAt; needs ms(h) + eps > 0). "
               "And ms(dbranch) = (sum_i c_i^2 u_i^2) / n <= hi ms(u) for c_i^2 <= hi, with "
               "ms(u) <= ms(dy) / (ms(h) + eps) (`rms_norm_backward`): so the branch's gradient is "
               "factor * step times the incoming one up to the factor 1 / (ms(h) + eps) ~ 1 for a stream at "
               "unit scale (the rule's g + factor + step, with the step's scale added to the factor); the "
               "stream's gradient is (1 - c_i) u_i, of the incoming scale for small c_i (the rule's g). "
               "Deterministic. Exponent of the branch's gradient: g + factor (the claim's factor is the fixed "
               "factor times the step's scale)."),
    terms=((("g", F(1)), ("factor", F(1))),),
    lean_identity="""
∀ (n : ℕ) (eps factor hi : ℝ) (step x br dy vx vb vs : Fin n → ℝ),
  0 < Ops.meanSquare n (Ops.normResidualMix factor step x br) + eps →
  HasDerivAt (fun t : ℝ => ∑ i, dy i * Ops.normResidual eps factor step (fun j => x j + t * vx j) br i)
      (∑ i, Ops.normResidualVjpX eps factor step x br dy i * vx i) 0 ∧
    HasDerivAt (fun t : ℝ => ∑ i, dy i * Ops.normResidual eps factor step x (fun j => br j + t * vb j) i)
      (∑ i, Ops.normResidualVjpBranch eps factor step x br dy i * vb i) 0 ∧
    HasDerivAt (fun t : ℝ => ∑ i, dy i * Ops.normResidual eps factor (fun j => step j + t * vs j) x br i)
      (∑ i, Ops.normResidualVjpStep eps factor step x br dy i * vs i) 0 ∧
    Ops.meanSquare n (Ops.normResidualVjpBranch eps factor step x br dy)
      = (∑ i, (factor * step i) ^ 2 * Ops.rmsnormVjp eps dy (Ops.normResidualMix factor step x br) i ^ 2) / n ∧
    ((∀ i, (factor * step i) ^ 2 ≤ hi) →
      Ops.meanSquare n (Ops.normResidualVjpBranch eps factor step x br dy)
        ≤ hi * Ops.meanSquare n (Ops.rmsnormVjp eps dy (Ops.normResidualMix factor step x br)))
""",
    lean_scaling="""
∀ (N γ κ : ℝ), 0 < N →
  (N ^ γ) ^ 2 * (N ^ κ) ^ 2 = (N ^ ({c0_g} * γ + {c0_factor} * κ)) ^ 2
""",
)

# ----- lerp (HDiT skips) ----------------------------------------------------------------------------------

LERP_FORWARD = Claim(
    name="lerp_forward",
    used_by="rules.forward (lerp: [a, sigma + b, sigma + a])",
    statement=("`torch.lerp` as executed (`Ops.lerpMix`: ATen's two-branch formula start + w (end - start) for "
               "|w| < 1/2, end - (end - start)(1 - w) otherwise) equals a + w (b - a) exactly, for every weight. "
               "For independent, mean-zero entries X, Y and a fixed weight w: E[lerp(X, Y, w)^2] = "
               "(1 - w)^2 E[X^2] + w^2 E[Y^2]. Deterministically (any entries), lerp^2 <= 3 (a^2 + w^2 b^2 + w^2 a^2): "
               "the three terms of the rule's forward, so the output's scale is the max of them up to a "
               "constant, with an exponent equal to it unless terms cancel (at w = 1 the output is b and the "
               "a-term is absent: the rule's [a, ...] over-estimates there; the (1 - w)^2 factor is "
               "bounded below by 1/4 for |w| <= 1/2, the learned O(1) weight of the HDiT skips)."),
    terms=((("a", F(1)),), (("sigma", F(1)), ("b", F(1))), (("sigma", F(1)), ("a", F(1)))),
    lean_identity=PROBABILITY + """
  (X Y : Ω → ℝ) (w : ℝ),
  (∀ a b : ℝ, Ops.lerpMix a b w = a + w * (b - a)) ∧
  (∀ a b : ℝ, (Ops.lerpMix a b w) ^ 2 ≤ 3 * (a ^ 2 + w ^ 2 * b ^ 2 + w ^ 2 * a ^ 2)) ∧
  (MemLp X 2 → MemLp Y 2 → IndepFun X Y → ∫ ω, X ω = 0 → ∫ ω, Y ω = 0 →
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
    used_by="rules.delta (lerp: [da, sigma + db, sigma + da, mu + a, mu + b])",
    statement=("The change of `torch.lerp` as executed (`Ops.lerpMix`) when start, end and weight change by da, "
               "db, dw: lerp(a + da, b + db, w + dw) - lerp(a, b, w) = (1 - w) da + w db + dw (b - a) + "
               "dw (db - da), exactly. The first four terms are the rule's five (da with the O(1) factor 1 - w, "
               "sigma + db, sigma + da from the w da / w db parts, mu + a and mu + b from dw (b - a)); the "
               "second-order terms dw db and dw da (scales mu + db, mu + da) are NOT in the rule: they are "
               "dominated when the weight's own update mu is <= 0 (an O(1)-bounded step of the learned "
               "weight), and would otherwise be missing."),
    terms=((("da", F(1)),), (("sigma", F(1)), ("db", F(1))), (("sigma", F(1)), ("da", F(1))),
           (("mu", F(1)), ("a", F(1))), (("mu", F(1)), ("b", F(1)))),
    lean_identity="""
∀ a b w da db dw : ℝ,
  Ops.lerpMix (a + da) (b + db) (w + dw) - Ops.lerpMix a b w
    = (1 - w) * da + w * db + dw * (b - a) + dw * (db - da)
""",
    lean_scaling="""
∀ (N α β σ δa δb μ : ℝ), 0 < N →
  (N ^ ({c0_da} * δa)) ^ 2 = (N ^ δa) ^ 2 ∧
  (N ^ ({c1_sigma} * σ + {c1_db} * δb)) ^ 2 = (N ^ σ) ^ 2 * (N ^ δb) ^ 2 ∧
  (N ^ ({c2_sigma} * σ + {c2_da} * δa)) ^ 2 = (N ^ σ) ^ 2 * (N ^ δa) ^ 2 ∧
  (N ^ ({c3_mu} * μ + {c3_a} * α)) ^ 2 = (N ^ μ) ^ 2 * (N ^ α) ^ 2 ∧
  (N ^ ({c4_mu} * μ + {c4_b} * β)) ^ 2 = (N ^ μ) ^ 2 * (N ^ β) ^ 2
""",
)

# ----- structural: concat, expand ------------------------------------------------------------------------

RESHAPE_FORWARD = Claim(
    name="reshape_forward",
    used_by="rules.forward / rules.delta / rules.backward (reshape and slice: [x] / [dx] / [g])",
    statement=("A reshape, permutation or slice of the features as executed (`Ops.reindex sigma x`: entry i is "
               "x[sigma i]; flattened `torch.reshape`, `.transpose(..).reshape(..)` or `x[a:b]`): for an injective "
               "sigma (a slice or a permutation) m ms(out) <= n ms(x), so the output's scale is at most "
               "sqrt(n / m) times the input's; for a bijection (a reshape or a permutation, m = n) the mean "
               "square is exactly the input's. So [x] is exact for a reshape; for a slice (q out of a fused "
               "qkv, n / m = 3) it is exact up to that constant only if the kept entries are alike (an "
               "assumption: a slice of the features that holds all the energy has a larger scale than the "
               "whole's, one that holds none a smaller). The same identity applies to a change dx. The "
               "gradient: the backward of a gather is the scatter of dy into the kept positions (zero "
               "elsewhere); for a reshape / permutation it is the gather by the inverse, so the identity applies "
               "to dy; for a slice its mean square is m / n times dy's (the rule's [g] over-estimates a "
               "slice's gradient by that constant factor). Deterministic."),
    terms=((("x", F(1)),),),
    lean_identity="""
∀ (m n : ℕ) (σ : Fin m → Fin n) (x : Fin n → ℝ),
  (Function.Injective σ → (m : ℝ) * Ops.meanSquare m (Ops.reindex σ x) ≤ n * Ops.meanSquare n x) ∧
  (Function.Bijective σ → Ops.meanSquare m (Ops.reindex σ x) = Ops.meanSquare n x)
""",
    lean_scaling="""
∀ (N ξ : ℝ), 0 < N →
  (N ^ ξ) ^ 2 = (N ^ ({c0_x} * ξ)) ^ 2
""",
)

CONCAT_FORWARD = Claim(
    name="concat_forward",
    used_by="rules.forward / rules.delta (concat: [a, b], the max over the parts)",
    statement=("The concatenation of two feature vectors as executed (`Ops.concat2` = torch.cat) has mean square "
               "ms(cat(a, b)) = (m ms(a) + n ms(b)) / (m + n), a weighted average (exact), hence "
               "<= max(ms a, ms b), and >= m/(m+n) ms(a) and >= n/(m+n) ms(b). So the output's scale is the "
               "max of the parts' scales exactly when the parts' sizes are comparable (m/(m+n) and n/(m+n) "
               "bounded below: the rule's [a, b], e.g. the two halves of a rotary embedding); for a part "
               "whose size is a vanishing fraction of the total the true scale is smaller than the rule's "
               "max (an over-estimate). Deterministic; more than two parts follow by induction."),
    terms=((("a", F(1)),), (("b", F(1)),)),
    lean_identity="""
∀ (m n : ℕ) (a : Fin m → ℝ) (b : Fin n → ℝ),
  ((m : ℝ) + n) * Ops.meanSquare (m + n) (Ops.concat2 a b) = m * Ops.meanSquare m a + n * Ops.meanSquare n b ∧
  (0 < m + n → Ops.meanSquare (m + n) (Ops.concat2 a b) ≤ max (Ops.meanSquare m a) (Ops.meanSquare n b)) ∧
  ((m : ℝ) / (m + n) * Ops.meanSquare m a ≤ Ops.meanSquare (m + n) (Ops.concat2 a b)) ∧
  ((n : ℝ) / (m + n) * Ops.meanSquare n b ≤ Ops.meanSquare (m + n) (Ops.concat2 a b))
""",
    lean_scaling="""
∀ (N α β : ℝ), 0 < N →
  max ((N ^ α) ^ 2) ((N ^ β) ^ 2) = max ((N ^ ({c0_a} * α)) ^ 2) ((N ^ ({c1_b} * β)) ^ 2)
""",
)

EXPAND_FORWARD = Claim(
    name="expand_forward",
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
  (0 < K → (∑ j, ∑ c, (Ops.expandCopies K x j c) ^ 2) / ((n : ℝ) * K) = Ops.meanSquare n x)
""",
    lean_scaling="""
∀ (N ξ : ℝ), 0 < N →
  (N ^ ξ) ^ 2 = (N ^ ({c0_x} * ξ)) ^ 2
""",
)

CLAIMS: tuple[Claim, ...] = (
    ACT_RELU_FORWARD, ACT_BOUNDED_FORWARD, ACT_SIGMOID_FORWARD, ACT_GAUSSIAN_MOMENTS, ACT_LIPSCHITZ,
    ACT_BACKWARD_ADJOINT, ACT_BACKWARD,
    MUL_FORWARD, MUL_BACKWARD_ADJOINT, MUL_BACKWARD, MUL_DELTA,
    ADD_FORWARD, ADD_BOUND, ADD_BACKWARD,
    GAIN_FORWARD, GAIN_BACKWARD, GAIN_DELTA,
    BROADCAST_BACKWARD_ADJOINT, BROADCAST_BACKWARD_SUM, GAIN_PARAM_GRADIENT,
    RESIDUAL_FORWARD, RESIDUAL_BACKWARD, NORMALIZED_RESIDUAL_FORWARD, NORMALIZED_RESIDUAL_BACKWARD,
    LERP_FORWARD, LERP_BACKWARD, LERP_DELTA,
    RESHAPE_FORWARD, CONCAT_FORWARD, EXPAND_FORWARD,
)

# further Lean theorems (e.g. bridge lemmas about this area's ops) whose axioms the tests check
EXTRA_THEOREMS: tuple[str, ...] = ("gaussian_relu_sq", "integral_odd_gaussian", "Ops.residualStack_eq",
                                   "Ops.lerpMix_real")

# the claims, exported by name from `tensor_engine.claims`
__all__ = [name for name, value in list(globals().items()) if isinstance(value, Claim)]

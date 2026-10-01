"""Linear maps: forward at init, backward (W^T g), zero init.

Lean: statements generated into `formal/TensorEngine/Generated/Linear.lean`; proofs in
`formal/TensorEngine/Proofs/Linear.lean`."""
from __future__ import annotations

from .core import F, Claim, PROBABILITY

AREA = "Linear"

LINEAR_INIT_FORWARD = Claim(
    name="linear_init_forward",
    used_by="rules.forward (linear, random init)",
    statement=("A random linear map at init, as executed (`Ops.linear`: y_i = (sum_j W_ij x_j) * k with the "
               "fused factor k): row i's entries W_ij independent, mean zero, second moment s^2, x fixed: "
               "E[y_i^2] = k^2 s^2 sum_j x_j^2. With n = N^f inputs of RMS N^x, s = N^sigma and k = N^factor, "
               "the output's scale exponent is sigma + f/2 + x + factor."),
    terms=((("sigma", F(1)), ("fan_in", F(1, 2)), ("x", F(1)), ("factor", F(1))),),
    lean_identity=PROBABILITY + """
  (m n : ℕ) (k s : ℝ) (W : Fin m → Fin n → Ω → ℝ) (x : Fin n → ℝ) (i : Fin m),
  (∀ j, MemLp (W i j) 2) →
  iIndepFun (W i) →
  (∀ j, ∫ ω, W i j ω = 0) →
  (∀ j, ∫ ω, (W i j ω) ^ 2 = s ^ 2) →
  ∫ ω, (Ops.linear k (fun i' j => W i' j ω) x i) ^ 2 = k ^ 2 * (s ^ 2 * ∑ j, x j ^ 2)
""",
    lean_scaling="""
∀ (N f σ ξ κ : ℝ), 0 < N →
  (N ^ κ) ^ 2 * ((N ^ σ) ^ 2 * (N ^ f * (N ^ ξ) ^ 2))
    = (N ^ ({c0_sigma} * σ + {c0_fan_in} * f + {c0_x} * ξ + {c0_factor} * κ)) ^ 2
""",
)

LINEAR_BACKWARD_ADJOINT = Claim(
    name="linear_backward_adjoint",
    used_by="rules.backward (linear: the executed backward is the vector-Jacobian product of Ops.linear)",
    statement=("The backward map of the linear op as executed (`Ops.linearT`: y_j = (sum_i g_i W_ij) * k, "
               "which is what torch autograd of `torch_ops.linear` w.r.t. x computes, checked by "
               "tests/test_lean_differential_linear.py) is the exact adjoint of the forward map "
               "(`Ops.linear`, same fused factor k): sum_i g_i (linear k W x)_i = sum_j (linearT k W g)_j x_j "
               "for every W, x, g; equivalently, the directional derivative of <g, linear k W x> along a "
               "direction v is <linearT k W g, v> (HasDerivAt at t = 0 of t -> <g, linear k W (x + t v)>). "
               "Deterministic, no approximation. It has no exponent reading: the two claims below read the "
               "size of linearT's output."),
    terms=(),
    lean_identity="""
∀ (m n : ℕ) (k : ℝ) (W : Fin m → Fin n → ℝ) (g : Fin m → ℝ) (x v : Fin n → ℝ),
  ∑ i, g i * Ops.linear k W x i = ∑ j, Ops.linearT k W g j * x j ∧
  HasDerivAt (fun t : ℝ => ∑ i, g i * Ops.linear k W (fun j => x j + t * v j) i)
    (∑ j, Ops.linearT k W g j * v j) 0
""",
)

LINEAR_BACKWARD_RANDOM = Claim(
    name="linear_backward_random",
    used_by="rules.backward (linear, random part: CLT over fan_out)",
    statement=("The gradient w.r.t. the input of a random linear map (`Ops.linearT`: (linearT k W g)_j = "
               "(sum_i g_i W_ij) * k, the executed backward): column j's entries W_ij independent over i, "
               "mean zero, second moment s^2, the incoming gradient g fixed, i.e. independent of W. In a real "
               "network g is computed from a forward pass that used W, so this is the standard "
               "gradient-independence approximation (exact in the wide limit, an assumption at finite "
               "size); it is the init statement, the training case is the aligned claim: "
               "E[(linearT k W g)_j^2] = "
               "k^2 s^2 sum_i g_i^2. With m = N^f outputs (the sum's length), g of RMS N^g, s = N^sigma and "
               "k = N^factor, the gradient's scale exponent is sigma + f/2 + g + factor."),
    terms=((("sigma", F(1)), ("fan_out", F(1, 2)), ("g", F(1)), ("factor", F(1))),),
    lean_identity=PROBABILITY + """
  (m n : ℕ) (k s : ℝ) (W : Fin m → Fin n → Ω → ℝ) (g : Fin m → ℝ) (j : Fin n),
  (∀ i, MemLp (W i j) 2) →
  iIndepFun (fun i => W i j) →
  (∀ i, ∫ ω, W i j ω = 0) →
  (∀ i, ∫ ω, (W i j ω) ^ 2 = s ^ 2) →
  ∫ ω, (Ops.linearT k (fun i' j' => W i' j' ω) g j) ^ 2 = k ^ 2 * (s ^ 2 * ∑ i, g i ^ 2)
""",
    lean_scaling="""
∀ (N f σ γ κ : ℝ), 0 < N →
  (N ^ κ) ^ 2 * ((N ^ σ) ^ 2 * (N ^ f * (N ^ γ) ^ 2))
    = (N ^ ({c0_sigma} * σ + {c0_fan_out} * f + {c0_g} * γ + {c0_factor} * κ)) ^ 2
""",
)

LINEAR_BACKWARD_ALIGNED = Claim(
    name="linear_backward_aligned",
    used_by="rules.backward (linear, grown part with aligned update structure: acts on g like an update on x)",
    statement=("The gradient through the accumulated (grown) part of a weight, modelled as the rank-one "
               "'aligned' matrix W_ij = a_i x_j built from an input direction x and an output direction a "
               "(`Ops.linearT`): (linearT k W g)_j = k x_j sum_i a_i g_i exactly, for every a, x, g. When the "
               "output direction is aligned with the incoming gradient (a_i = c g_i: training has correlated "
               "the accumulated updates' output side with the backward signal; this alignment is an "
               "assumption, not derived) the sum is coherent: (linearT k W g)_j = k c x_j sum_i g_i^2. With "
               "m = N^f outputs, g of RMS N^g and c x_j of scale N^u (so W's entries c g_i x_j have scale "
               "grown = u + g), the gradient's exponent is grown + f + g + factor: the update action with the "
               "fans swapped (fan_out replaces fan_in)."),
    terms=((("grown", F(1)), ("fan_out", F(1)), ("g", F(1)), ("factor", F(1))),),
    lean_identity="""
∀ (m n : ℕ) (k : ℝ) (a g : Fin m → ℝ) (x : Fin n → ℝ) (c : ℝ) (j : Fin n),
  Ops.linearT k (fun i j' => a i * x j') g j = k * (x j * ∑ i, a i * g i) ∧
  Ops.linearT k (fun i j' => c * g i * x j') g j = k * (c * x j * ∑ i, g i ^ 2)
""",
    lean_scaling="""
∀ (N f γ υ κ : ℝ), 0 < N →
  N ^ κ * (N ^ υ * (N ^ f * (N ^ γ) ^ 2))
    = N ^ ({c0_grown} * (υ + γ) + {c0_fan_out} * f + {c0_g} * γ + {c0_factor} * κ)
""",
)

CLAIMS = (LINEAR_INIT_FORWARD, LINEAR_BACKWARD_ADJOINT, LINEAR_BACKWARD_RANDOM, LINEAR_BACKWARD_ALIGNED)

# further Lean theorems (e.g. bridge lemmas about this area's ops) whose axioms the tests check
EXTRA_THEOREMS: tuple[str, ...] = ()

# the claims, exported by name from `tensor_engine.claims`
__all__ = [name for name, value in list(globals().items()) if isinstance(value, Claim)]

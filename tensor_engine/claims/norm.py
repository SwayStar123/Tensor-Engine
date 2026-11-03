"""Norms: RMSNorm / unit-L2 output scale, non-uniform gains, backward.

The exponent readings are conditional on eps-dominance (the stated assumption `norm eps dominance`): the
identities hold for every eps >= 0, the `*_scaling` Props are pure power identities and do not state the condition.

Lean: statements generated into `formal/TensorEngine/Generated/Norm.lean`; proofs in
`formal/TensorEngine/Proofs/Norm.lean`."""
from __future__ import annotations

from ..assumptions import NORM_EPS_DOMINANCE
from .core import F, Claim, claim_exports

AREA = "Norm"
# Lean modules the generated statements import: the area's executable ops (`Ops/Norm.lean`) and the shared
# bridge to ℝ (`OpsReal.lean`)
LEAN_IMPORTS: tuple[str, ...] = ("TensorEngine.Ops.Norm", "TensorEngine.OpsReal")

RMS_NORM_OUTPUT = Claim(
    name="rms_norm_output",
    used_by="rules.forward / rules.delta (norm: output scale, and the saturation bound of its change)",
    statement=("RMSNorm as executed (`Ops.rmsnormGain`: x_i / sqrt(ms + eps) * g, ms = mean_j x_j^2, eps >= 0 "
               "inside the square root; torch_ops uses eps = 1e-12) with a uniform gain g (as at init, where "
               "the gain is all ones; a non-uniform gain is `rms_norm_output_nonuniform`), for every input x: "
               "mean_i out_i^2 = g^2 ms / (ms + eps), and hence <= g^2. Deterministic. So the output's scale is "
               "the gain's, independent of x's, up to the factor ms / (ms + eps) = 1 - O(eps / ms); every output, "
               "and so every change of the output, is bounded by |g| in RMS (the saturation of a norm's change). "
               "Exponent: gain, conditional on ms >> eps (inputs far above the 1e-6 RMS level; the stated "
               "assumption `norm eps dominance`): at ms ~ eps the output is smaller by ms / (ms + eps)."),
    terms=((("gain", F(1)),),),
    lean_identity="""
∀ (n : ℕ) (eps g : ℝ) (x : Fin n → ℝ), 0 ≤ eps →
  Ops.meanSquare n (Ops.rmsnormGain eps (fun _ => g) x)
      = g ^ 2 * (Ops.meanSquare n x / (Ops.meanSquare n x + eps)) ∧
    Ops.meanSquare n (Ops.rmsnormGain eps (fun _ => g) x) ≤ g ^ 2
""",
    lean_scaling="""
∀ (N γ : ℝ), 0 < N →
  (N ^ γ) ^ 2 = (N ^ ({c0_gain} * γ)) ^ 2
""",
    regime=NORM_EPS_DOMINANCE,
)

RMS_NORM_OUTPUT_NONUNIFORM = Claim(
    name="rms_norm_output_nonuniform",
    used_by="rules._norm_output (norm with a learned gain: the rule reads the gain's entry scale)",
    statement=("RMSNorm as executed (`Ops.rmsnormGain`, eps >= 0 inside the square root) with an arbitrary, "
               "non-uniform gain g and any input x with ms = mean_j x_j^2 > 0: mean_i out_i^2 = "
               "(sum_i g_i^2 w_i) ms / (ms + eps) with the convex weights w_i = x_i^2 / sum_j x_j^2 (they sum "
               "to 1). Hence lo ms/(ms+eps) <= mean_i out_i^2 <= hi ms/(ms+eps) whenever lo <= g_i^2 <= hi for "
               "all i. Deterministic. Reading for the rule, which uses the gain's entry scale (its exponent) as "
               "the output's scale: exact when the gain entries share one scale (all g_i^2 within constants "
               "of N^(2 gain): the output's mean square is then within the same constants of N^(2 gain)), an "
               "upper bound by the largest entry otherwise, and a mean over the entries weighted by x_i^2 "
               "(not the plain RMS of g) when the gain is non-uniform and x is not flat: a gain with a few "
               "large entries on small-|x_i| coordinates has output RMS far below its own RMS. The uniform "
               "case is `rms_norm_output`. The exponent reading is conditional on ms >> eps, as there."),
    terms=((("gain", F(1)),),),
    lean_identity="""
∀ (n : ℕ) (eps lo hi : ℝ) (g x : Fin n → ℝ), 0 ≤ eps → 0 < Ops.meanSquare n x →
  Ops.meanSquare n (Ops.rmsnormGain eps g x)
      = (∑ i, g i ^ 2 * (x i ^ 2 / ∑ j, x j ^ 2))
        * (Ops.meanSquare n x / (Ops.meanSquare n x + eps)) ∧
    ∑ i, x i ^ 2 / ∑ j, x j ^ 2 = 1 ∧
    ((∀ i, lo ≤ g i ^ 2) →
      lo * (Ops.meanSquare n x / (Ops.meanSquare n x + eps))
        ≤ Ops.meanSquare n (Ops.rmsnormGain eps g x)) ∧
    ((∀ i, g i ^ 2 ≤ hi) →
      Ops.meanSquare n (Ops.rmsnormGain eps g x)
        ≤ hi * (Ops.meanSquare n x / (Ops.meanSquare n x + eps)))
""",
    lean_scaling="""
∀ (N γ : ℝ), 0 < N →
  (N ^ γ) ^ 2 = (N ^ ({c0_gain} * γ)) ^ 2
""",
    regime=NORM_EPS_DOMINANCE,
)

RMS_NORM_BACKWARD = Claim(
    name="rms_norm_backward",
    used_by="rules.backward (norm, rms kind: gradient = gain times the output gradient over the input RMS)",
    statement=("The backward map of RMSNorm as executed (`Ops.rmsnormVjp`: dx_i = u_i / r - x_i (sum_j u_j x_j) "
               "/ (n r^3), r = sqrt(ms + eps), ms = mean_j x_j^2, u the gradient at the normalised output: "
               "gain * dy with a gain, dy without; this is the vector-Jacobian product torch autograd of "
               "`torch_ops.norm` w.r.t. x computes, checked by tests/test_lean_differential_norm.py; that it "
               "is the adjoint of the derivative of the forward op is `rms_norm_backward_adjoint`). For every "
               "u and x with n > 0, eps >= 0 and ms + eps > 0, with T = sum_j u_j x_j: "
               "mean(dx^2) = mean(u^2) / (ms + eps) - T^2 (2 - ms/(ms+eps)) / (n^2 (ms+eps)^2). Hence "
               "mean(dx^2) <= mean(u^2) / (ms + eps), with equality iff T = 0 (the gradient orthogonal to "
               "the input). The rule reads this bound as the gradient's scale: exponent g + gain - x (g the "
               "output gradient's, gain the gain's entry scale, x the input RMS), "
               "conditional on ms >> eps (the stated assumption `norm eps dominance`). With "
               "the radial share cos^2(u, x) = T^2 / (n^2 ms mean(u^2)) and r = ms/(ms+eps), exactly "
               "mean(dx^2) = (1 - cos^2 r (2 - r)) mean(u^2)/(ms+eps) (r (2 - r) = 1 - (eps/(ms+eps))^2 <= 1), "
               "and if cos^2 <= c then mean(dx^2) >= (1 - c) mean(u^2)/(ms+eps) (both proved). The reading "
               "assumes the radial share stays below a constant c < 1; then it is exact in exponent, "
               "two-sided within the factor 1 - c. Independent of x's direction (init) cos^2 ~ 1/n. A consumer "
               "reading the output's magnitude at a higher order than its direction (a loss on the norm output) "
               "gives 1 - cos^2 ~ 1/n: the bound over-estimates in exponent (stable, not transfer-preserving). "
               "In qk-norm transformers trained with the engine's Adam lrs (widths 64-256 in the test, to 512 "
               "measured in findings) every norm has cos^2 <= 0.3, flat in width, except a pre-norm stream's final "
               "norm before the readout, whose share rises with width (tangential slope about -1/4 at 64-256: "
               "width-constant or a small exponent, open). A purely radial "
               "gradient (u = lambda x) gives mean(u^2)/(ms+eps) (eps/(ms+eps))^2, but that would mean no "
               "gradient reaches the norm's input."),
    terms=((("g", F(1)), ("gain", F(1)), ("x", F(-1))),),
    lean_identity="""
∀ (n : ℕ) (eps : ℝ) (u x : Fin n → ℝ), 0 < n → 0 ≤ eps → 0 < Ops.meanSquare n x + eps →
  Ops.meanSquare n (Ops.rmsnormVjp eps u x)
      = Ops.meanSquare n u / (Ops.meanSquare n x + eps)
        - (∑ j, u j * x j) ^ 2 * (2 - Ops.meanSquare n x / (Ops.meanSquare n x + eps))
          / ((n : ℝ) ^ 2 * (Ops.meanSquare n x + eps) ^ 2) ∧
    Ops.meanSquare n (Ops.rmsnormVjp eps u x) ≤ Ops.meanSquare n u / (Ops.meanSquare n x + eps) ∧
    (Ops.meanSquare n (Ops.rmsnormVjp eps u x) = Ops.meanSquare n u / (Ops.meanSquare n x + eps)
      ↔ ∑ j, u j * x j = 0) ∧
    (∀ c : ℝ, (∑ j, u j * x j) ^ 2 = c * ((∑ j, u j ^ 2) * ∑ j, x j ^ 2) →
      Ops.meanSquare n (Ops.rmsnormVjp eps u x)
        = (1 - c * (Ops.meanSquare n x / (Ops.meanSquare n x + eps))
              * (2 - Ops.meanSquare n x / (Ops.meanSquare n x + eps)))
          * (Ops.meanSquare n u / (Ops.meanSquare n x + eps))) ∧
    (∀ c : ℝ, 0 ≤ c → (∑ j, u j * x j) ^ 2 ≤ c * ((∑ j, u j ^ 2) * ∑ j, x j ^ 2) →
      (1 - c) * (Ops.meanSquare n u / (Ops.meanSquare n x + eps)) ≤ Ops.meanSquare n (Ops.rmsnormVjp eps u x))
""",
    lean_scaling="""
∀ (N β γ ξ : ℝ), 0 < N →
  (N ^ β) ^ 2 * (N ^ γ) ^ 2 / (N ^ ξ) ^ 2
    = (N ^ ({c0_g} * β + {c0_gain} * γ + {c0_x} * ξ)) ^ 2
""",
    regime=NORM_EPS_DOMINANCE,
)

RMS_NORM_BACKWARD_ADJOINT = Claim(
    name="rms_norm_backward_adjoint",
    used_by="rules.backward (norm, rms kind: `Ops.rmsnormGainVjp` / `Ops.rmsnormVjp` are the true backward maps)",
    statement=("`Ops.rmsnormGainVjp eps g dy x` (and, without a gain, `Ops.rmsnormVjp eps dy x`) is the "
               "vector-Jacobian product of the forward op as executed: for every direction v the derivative "
               "at t = 0 of t -> <dy, rmsnormGain eps g (x + t v)> is <rmsnormGainVjp eps g dy x, v> "
               "(HasDerivAt; likewise for `Ops.rmsnorm`). Hypothesis: ms + eps > 0 (the square root is "
               "differentiable there). Deterministic. No exponent reading."),
    terms=(),
    lean_identity="""
∀ (n : ℕ) (eps : ℝ) (g dy x v : Fin n → ℝ), 0 < Ops.meanSquare n x + eps →
  HasDerivAt (fun t : ℝ => ∑ i, dy i * Ops.rmsnormGain eps g (fun j => x j + t * v j) i)
      (∑ j, Ops.rmsnormGainVjp eps g dy x j * v j) 0 ∧
    HasDerivAt (fun t : ℝ => ∑ i, dy i * Ops.rmsnorm eps (fun j => x j + t * v j) i)
      (∑ j, Ops.rmsnormVjp eps dy x j * v j) 0
""",
)

L2_NORM_OUTPUT = Claim(
    name="l2_norm_output",
    used_by="primitives.norm.L2_SHIFT (norm_kind l2: forward, delta, backward, param_activation)",
    statement=("The unit-L2 norm as executed (`Ops.l2normGain`: x_i / sqrt(S + eps) * g, S = sum_j x_j^2, "
               "eps >= 0 inside the square root; torch_ops.norm(kind='l2'), eps = 1e-12) with a uniform gain "
               "g, for every input x: sum_i out_i^2 = g^2 S / (S + eps) <= g^2, i.e. mean_i out_i^2 = "
               "g^2 (S/(S+eps)) / n. Deterministic. So the output is a vector of L2 norm |g| (up to the "
               "factor S/(S+eps) = 1 - O(eps/S)), whose D = n entries have RMS "
               "|g| D^-1/2: exponent gain - size/2 (size = the exponent of D = the total size of the "
               "normalised dims), conditional on S >> eps (the stated assumption `norm eps dominance`)."),
    terms=((("gain", F(1)), ("size", F(-1, 2))),),
    lean_identity="""
∀ (n : ℕ) (eps g : ℝ) (x : Fin n → ℝ), 0 ≤ eps →
  ∑ i, (Ops.l2normGain eps (fun _ => g) x i) ^ 2
      = g ^ 2 * (Ops.sumSq n x / (Ops.sumSq n x + eps)) ∧
    ∑ i, (Ops.l2normGain eps (fun _ => g) x i) ^ 2 ≤ g ^ 2 ∧
    Ops.meanSquare n (Ops.l2normGain eps (fun _ => g) x)
      = g ^ 2 * (Ops.sumSq n x / (Ops.sumSq n x + eps)) / n
""",
    lean_scaling="""
∀ (N γ f : ℝ), 0 < N →
  (N ^ γ) ^ 2 / N ^ f = (N ^ ({c0_gain} * γ + {c0_size} * f)) ^ 2
""",
    regime=NORM_EPS_DOMINANCE,
)

L2_NORM_BACKWARD = Claim(
    name="l2_norm_backward",
    used_by="rules.backward (norm, l2 kind: g + gain + L2_SHIFT - x)",
    statement=("The backward map of the unit-L2 norm as executed (`Ops.l2normVjp`: dx_i = u_i / r - x_i "
               "(sum_j u_j x_j) / r^3, r = sqrt(S + eps), S = sum_j x_j^2, u = gain * dy or dy; the "
               "vector-Jacobian product of `torch_ops.norm(kind='l2')` w.r.t. x, checked by "
               "tests/test_lean_differential_norm.py; adjoint of the derivative: `l2_norm_backward_adjoint`). "
               "For every u and x with n > 0, eps >= 0 and S + eps > 0, with T = sum_j u_j x_j: "
               "mean(dx^2) = mean(u^2) / (S + eps) - T^2 (2 - S/(S+eps)) / (n (S+eps)^2). Hence "
               "mean(dx^2) <= mean(u^2) / (S + eps), with equality iff T = 0. With S = D ms (D = n the "
               "size of the normalised dims, ms the input's mean square) the rule reads the bound as the "
               "gradient's scale: exponent g + gain - size/2 - x (the l2 shift of -size/2 plus the RMSNorm "
               "rule's g + gain - x), conditional on S >> eps (the stated assumption `norm eps dominance`). "
               "With cos^2(u, x) = T^2 / (n mean(u^2) S) and "
               "r = S/(S+eps), exactly mean(dx^2) = (1 - cos^2 r (2 - r)) mean(u^2)/(S+eps), and if cos^2 <= c "
               "then mean(dx^2) >= (1 - c) mean(u^2)/(S+eps) (both proved). Same reading as "
               "`rms_norm_backward`: it assumes the radial share stays below a constant c < 1 (init: ~1/n; "
               "trained: see there); a purely radial gradient would be an over-estimate."),
    terms=((("g", F(1)), ("gain", F(1)), ("size", F(-1, 2)), ("x", F(-1))),),
    lean_identity="""
∀ (n : ℕ) (eps : ℝ) (u x : Fin n → ℝ), 0 < n → 0 ≤ eps → 0 < Ops.sumSq n x + eps →
  Ops.meanSquare n (Ops.l2normVjp eps u x)
      = Ops.meanSquare n u / (Ops.sumSq n x + eps)
        - (∑ j, u j * x j) ^ 2 * (2 - Ops.sumSq n x / (Ops.sumSq n x + eps))
          / ((n : ℝ) * (Ops.sumSq n x + eps) ^ 2) ∧
    Ops.meanSquare n (Ops.l2normVjp eps u x) ≤ Ops.meanSquare n u / (Ops.sumSq n x + eps) ∧
    (Ops.meanSquare n (Ops.l2normVjp eps u x) = Ops.meanSquare n u / (Ops.sumSq n x + eps)
      ↔ ∑ j, u j * x j = 0) ∧
    (∀ c : ℝ, (∑ j, u j * x j) ^ 2 = c * ((∑ j, u j ^ 2) * ∑ j, x j ^ 2) →
      Ops.meanSquare n (Ops.l2normVjp eps u x)
        = (1 - c * (Ops.sumSq n x / (Ops.sumSq n x + eps)) * (2 - Ops.sumSq n x / (Ops.sumSq n x + eps)))
          * (Ops.meanSquare n u / (Ops.sumSq n x + eps))) ∧
    (∀ c : ℝ, 0 ≤ c → (∑ j, u j * x j) ^ 2 ≤ c * ((∑ j, u j ^ 2) * ∑ j, x j ^ 2) →
      (1 - c) * (Ops.meanSquare n u / (Ops.sumSq n x + eps)) ≤ Ops.meanSquare n (Ops.l2normVjp eps u x))
""",
    lean_scaling="""
∀ (N β γ f ξ : ℝ), 0 < N →
  (N ^ β) ^ 2 * (N ^ γ) ^ 2 / (N ^ f * (N ^ ξ) ^ 2)
    = (N ^ ({c0_g} * β + {c0_gain} * γ + {c0_size} * f + {c0_x} * ξ)) ^ 2
""",
    regime=NORM_EPS_DOMINANCE,
)

L2_NORM_BACKWARD_ADJOINT = Claim(
    name="l2_norm_backward_adjoint",
    used_by="rules.backward (norm, l2 kind: `Ops.l2normGainVjp` / `Ops.l2normVjp` are the true backward maps)",
    statement=("`Ops.l2normGainVjp eps g dy x` (without a gain, `Ops.l2normVjp eps dy x`) is the "
               "vector-Jacobian product of the executed unit-L2 norm: for every direction v the derivative "
               "at t = 0 of t -> <dy, l2normGain eps g (x + t v)> is <l2normGainVjp eps g dy x, v> "
               "(HasDerivAt; likewise for `Ops.l2norm`). Hypothesis: S + eps > 0. Deterministic. No exponent "
               "reading."),
    terms=(),
    lean_identity="""
∀ (n : ℕ) (eps : ℝ) (g dy x v : Fin n → ℝ), 0 < Ops.sumSq n x + eps →
  HasDerivAt (fun t : ℝ => ∑ i, dy i * Ops.l2normGain eps g (fun j => x j + t * v j) i)
      (∑ j, Ops.l2normGainVjp eps g dy x j * v j) 0 ∧
    HasDerivAt (fun t : ℝ => ∑ i, dy i * Ops.l2norm eps (fun j => x j + t * v j) i)
      (∑ j, Ops.l2normVjp eps dy x j * v j) 0
""",
)

CLAIMS = (RMS_NORM_OUTPUT, RMS_NORM_OUTPUT_NONUNIFORM, RMS_NORM_BACKWARD, RMS_NORM_BACKWARD_ADJOINT,
          L2_NORM_OUTPUT, L2_NORM_BACKWARD, L2_NORM_BACKWARD_ADJOINT)

# further Lean theorems (e.g. bridge lemmas about this area's ops) whose axioms the tests check
EXTRA_THEOREMS: tuple[str, ...] = ()

# the claims, exported by name from `tensor_engine.claims`
__all__ = claim_exports(globals())

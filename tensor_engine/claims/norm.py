"""Norms: RMSNorm / unit-L2 output scale, non-uniform gains, backward (RMS, centred, L2), and the nGPT normalised
residual.

The Lean identities bound individual statistic groups. The tensor-level backward reads their divisor at the
whole-tensor moment under the stated group-divisor premise. The RMS floor cap also holds after averaging.

Lean: statements generated into `formal/TensorEngine/Generated/Norm.lean`; proofs in
`formal/TensorEngine/Proofs/Norm.lean`."""
from __future__ import annotations

from .core import Bounds, F, Claim, claim_exports

AREA = "Norm"
# Lean modules the generated statements import: the area's executable ops (`Ops/Norm.lean`, `Ops/NormResidual.lean`)
# and the shared bridge to ℝ (`OpsReal.lean`)
LEAN_IMPORTS: tuple[str, ...] = ("TensorEngine.Ops.NormResidual", "TensorEngine.OpsReal")

RMS_NORM_OUTPUT = Claim(
    name="rms_norm_output",
    bounds=Bounds.EXACT,
    used_by="rules.forward / rules.delta (norm: output scale, and the saturation bound of its change)",
    statement=("Per nonempty statistic group with a uniform gain g, eps >= 0 and m = ms(x) with m + eps > 0, "
               "the RMSNorm output has ms = g^2 m / (m + eps) <= g^2. At fixed gain the difference of two outputs "
               "has RMS at most 2 |g|, attained by opposite nonzero rows at eps = 0. For eps > 0 the squared "
               "output is bounded by g^2 m / eps, and by that quantity divided by 2 from below if m <= eps. "
               "The upper bounds average across groups. The lower bound needs m <= eps on each group, whereas "
               "the engine selects its branch at E m. At zero eps a zero row is singular, and a learned nonuniform "
               "gain needs the stated entrywise scale premise. A nonzero row with m = eps and g != 0 attains the floor lower bound."),
    terms=((("gain", F(1)),),),
    lean_identity="""
∀ (n : ℕ) (eps g : ℝ) (x : Fin n → ℝ), 0 ≤ eps → 0 < Ops.meanSquare n x + eps →
  Ops.meanSquare n (Ops.rmsnormGain eps (fun _ => g) x)
      = g ^ 2 * (Ops.meanSquare n x / (Ops.meanSquare n x + eps)) ∧
    Ops.meanSquare n (Ops.rmsnormGain eps (fun _ => g) x) ≤ g ^ 2 ∧
    (0 < eps →
      Ops.meanSquare n (Ops.rmsnormGain eps (fun _ => g) x) ≤ g ^ 2 * (Ops.meanSquare n x / eps) ∧
      (Ops.meanSquare n x ≤ eps →
        g ^ 2 * (Ops.meanSquare n x / (2 * eps)) ≤ Ops.meanSquare n (Ops.rmsnormGain eps (fun _ => g) x)))
""",
    lean_scaling="""
∀ (N γ : ℝ), 0 < N →
  (N ^ γ) ^ 2 = (N ^ ({c0_gain} * γ)) ^ 2
""",
)

RMS_NORM_OUTPUT_NONUNIFORM = Claim(
    name="rms_norm_output_nonuniform",
    used_by=("none read it: the norm rule reads the gain's entry scale through RMS_NORM_OUTPUT (norm with a learned "
             "gain); this claim states the exact non-uniform-gain mean square"),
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
               "case is `rms_norm_output`. An upper bound at the gain RMS needs the stated entrywise scale premise."),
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
)

RMS_NORM_BACKWARD = Claim(
    name="rms_norm_backward",
    bounds=Bounds.UPPER,
    # read as an upper bound everywhere; attainment is `positivity.ATTAINS` / `Norm.unattained_inputs`
    terms_kind="bound",
    unattained="backward attainment needs two entries per statistic (Norm.unattained_inputs)",
    used_by="rules.backward (norm, rms kind: gradient = gain times the output gradient over the input RMS)",
    statement=("For one nonempty RMSNorm group, m = ms(x), D^2 = m + eps > 0, eps >= 0 and u = gain * dy, "
               "the VJP has mean square at most ms(u) / D^2 and attains it for a nonzero tangential u. "
               "Its radial multiplier relative to the tangential one is eps / D^2. For eps > 0 the mean square lies "
               "between ms(u) eps^2 / D^6 and ms(u) / eps. The lower bound is sharp for a nonzero radial u, "
               "giving ms(u) / (8 eps) at m = eps. The floor cap averages across groups, and the latter lower "
               "bound averages if every group has m <= eps. The engine instead reads the whole-tensor moment "
               "and the gain RMS. The divisor and gain premises can fail at init or in training through small "
               "groups or gain spikes. Attainment also needs retained cotangent energy at the read order."),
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
      (1 - c) * (Ops.meanSquare n u / (Ops.meanSquare n x + eps)) ≤ Ops.meanSquare n (Ops.rmsnormVjp eps u x)) ∧
    (0 < eps →
      Ops.meanSquare n (Ops.rmsnormVjp eps u x) ≤ Ops.meanSquare n u / eps ∧
      Ops.meanSquare n u * eps ^ 2 / (Ops.meanSquare n x + eps) ^ 3
        ≤ Ops.meanSquare n (Ops.rmsnormVjp eps u x) ∧
      (Ops.meanSquare n x ≤ eps →
        Ops.meanSquare n u / (8 * eps) ≤ Ops.meanSquare n (Ops.rmsnormVjp eps u x)))
""",
    lean_scaling="""
∀ (N β γ ξ : ℝ), 0 < N →
  (N ^ β) ^ 2 * (N ^ γ) ^ 2 / (N ^ ξ) ^ 2
    = (N ^ ({c0_g} * β + {c0_gain} * γ + {c0_x} * ξ)) ^ 2
""",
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

LAYER_NORM_BACKWARD = Claim(
    name="layer_norm_backward",
    bounds=Bounds.UPPER,
    # read as an upper bound everywhere; attainment is `positivity.ATTAINS` / `Norm.unattained_inputs`
    terms_kind="bound",
    unattained="backward attainment needs three centred entries per statistic (Norm.unattained_inputs)",
    used_by="rules.backward (norm, centred (layer) kind: gradient = gain times the output gradient over the centred RMS)",
    statement=("For one nonempty centred group, z = centre(x), D^2 = ms(z) + eps > 0 and eps >= 0, "
               "the VJP of u = gain * dy has mean square at most ms(u) / D^2. A nonzero u orthogonal to "
               "the constant and z attains the cap. The VJP erases constants and attenuates the z direction by "
               "eps / D^2 relative to the tangential multiplier. A share at most c in span{1, z} gives "
               "a lower factor 1 - c. The engine reads the tensor input RMS using LayerNorm uncorrelated "
               "coordinates, plus the stated group-divisor and gain premises. Unequal group moments, "
               "gain spikes and a vanishing retained share can break these readings at init or in training."),
    terms=((("g", F(1)), ("gain", F(1)), ("x", F(-1))),),
    lean_identity="""
∀ (n : ℕ) (eps : ℝ) (u x : Fin n → ℝ), 0 < n → 0 ≤ eps → 0 < Ops.meanSquare n (Ops.centre n x) + eps →
  Ops.meanSquare n (Ops.layernormVjp eps u x)
      = Ops.meanSquare n (Ops.centre n u) / (Ops.meanSquare n (Ops.centre n x) + eps)
        - (∑ j, u j * Ops.centre n x j) ^ 2
            * (2 - Ops.meanSquare n (Ops.centre n x) / (Ops.meanSquare n (Ops.centre n x) + eps))
          / ((n : ℝ) ^ 2 * (Ops.meanSquare n (Ops.centre n x) + eps) ^ 2) ∧
    Ops.meanSquare n (Ops.layernormVjp eps u x) ≤ Ops.meanSquare n u / (Ops.meanSquare n (Ops.centre n x) + eps) ∧
    (∀ a : ℝ, Ops.layernormVjp eps (fun _ => a) x = fun _ => 0) ∧
    (∀ c : ℝ, (∑ j, u j) ^ 2 / n + (∑ j, u j * Ops.centre n x j) ^ 2 / ∑ j, Ops.centre n x j ^ 2
        ≤ c * ∑ j, u j ^ 2 →
      (1 - c) * (Ops.meanSquare n u / (Ops.meanSquare n (Ops.centre n x) + eps))
        ≤ Ops.meanSquare n (Ops.layernormVjp eps u x))
""",
    lean_scaling="""
∀ (N β γ ξ : ℝ), 0 < N →
  (N ^ β) ^ 2 * (N ^ γ) ^ 2 / (N ^ ξ) ^ 2
    = (N ^ ({c0_g} * β + {c0_gain} * γ + {c0_x} * ξ)) ^ 2
""",
)

LAYER_NORM_BACKWARD_ADJOINT = Claim(
    name="layer_norm_backward_adjoint",
    used_by="rules.backward (norm, centred kind: `Ops.layernormGainVjp` / `Ops.layernormVjp` are the true backward maps)",
    statement=("`Ops.layernormGainVjp eps g dy x` (without a gain `Ops.layernormVjp eps dy x`) is the vector-Jacobian "
               "product of `Ops.layernormGain` (`Ops.layernorm`) as executed: for every direction v the derivative at "
               "t = 0 of t -> <dy, layernormGain eps g (x + t v)> is <layernormGainVjp eps g dy x, v> (HasDerivAt). "
               "Hypotheses: n > 0, ms(centre x) + eps > 0. Deterministic. No exponent reading."),
    terms=(),
    lean_identity="""
∀ (n : ℕ) (eps : ℝ) (g dy x v : Fin n → ℝ), 0 < n → 0 < Ops.meanSquare n (Ops.centre n x) + eps →
  HasDerivAt (fun t : ℝ => ∑ i, dy i * Ops.layernormGain eps g (fun j => x j + t * v j) i)
      (∑ j, Ops.layernormGainVjp eps g dy x j * v j) 0 ∧
    HasDerivAt (fun t : ℝ => ∑ i, dy i * Ops.layernorm eps (fun j => x j + t * v j) i)
      (∑ j, Ops.layernormVjp eps dy x j * v j) 0
""",
)

L2_NORM_OUTPUT = Claim(
    name="l2_norm_output",
    bounds=Bounds.EXACT,
    used_by="primitives.norm.L2_SHIFT (norm_kind l2: forward, delta, backward, param_activation)",
    statement=("For additive-eps L2 normalisation, the output sum of squares with uniform gain g is "
               "g^2 S / (S + eps) <= g^2, where S is the group sum of squares. At zero eps execution "
               "requires S > 0. The size shift is -size/2 for the RMS of a group of unit L2 norm. "
               "A clamp instead uses max(S, eps^2); its floor reading is conditional on the clamped divisor premise."),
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
)

L2_NORM_BACKWARD = Claim(
    name="l2_norm_backward",
    bounds=Bounds.UPPER,
    # read as an upper bound everywhere; attainment is `positivity.ATTAINS` / `Norm.unattained_inputs`
    terms_kind="bound",
    unattained="backward attainment needs two entries per statistic (Norm.unattained_inputs)",
    used_by="rules.backward (norm, l2 kind: g + gain + L2_SHIFT - x)",
    statement=("For one nonempty additive-eps L2 group, S = sum(x^2), D^2 = S + eps > 0, eps >= 0 and "
               "u = gain * dy, the VJP has mean square at most ms(u) / D^2. A nonzero tangential u "
               "attains it. The radial multiplier relative to the tangential one is eps / D^2. "
               "The tensor-level exponent uses the stated group-divisor and gain premises, and attainment "
               "requires retained cotangent energy. Unequal group moments or gain spikes can break these "
               "readings at init or in training. The clamped L2 route uses max(S, eps^2) and its own "
               "stated divisor premise."),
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
)

L2_NORM_BACKWARD_ADJOINT = Claim(
    name="l2_norm_backward_adjoint",
    used_by="rules.backward (norm, l2 kind: `Ops.l2normGainVjp` / `Ops.l2normVjp` are the true backward maps)",
    statement=("`Ops.l2normGainVjp eps g dy x` (without a gain, `Ops.l2normVjp eps dy x`) is the "
               "vector-Jacobian product of the additive-eps unit-L2 norm: for every direction v the derivative "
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

NORMALIZED_RESIDUAL_FORWARD = Claim(
    name="normalized_residual_forward",
    bounds=Bounds.EXACT,
    used_by="rules.forward (residual, normalized: [ONE]: renormalised to unit RMS after every block)",
    statement=("The nGPT residual as executed (`Ops.normResidual` = torch_ops.normalized_residual: "
               "h_i = x_i + factor step_i (branch_i - x_i), then h * rsqrt(mean(h^2) + eps), eps >= 0 inside "
               "the root): h_i = (1 - c_i) x_i + c_i branch_i with c_i = factor step_i (an interpolation), and "
               "for every x, branch, step: ms(out) = ms(h) / (ms(h) + eps) <= 1. Deterministic. So the output "
               "has unit RMS up to the factor ms(h) / (ms(h) + eps) = 1 - O(eps / ms(h)) (exactly 1 for "
               "eps = 0, h != 0); the rule's [ONE] is this, an upper bound at every eps (the row h itself where "
               "ms(h) is at most eps at the base build: ms(h) / (ms(h) + eps) <= ms(h) / eps). The unit RMS holds "
               "whatever the scales "
               "of the stream and the branch "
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
    bounds=Bounds.UPPER,
    used_by="rules.backward (residual, normalized: [g, g + factor + step])",
    statement=("For one group let c = factor * step and h = (1 - c) * x + c * branch entrywise. "
               "When ms(h) + eps > 0 the backward first sends dy through the RMS norm to u, then gives "
               "dx = (1 - c) * u, dbranch = c * u and dstep = factor * (branch - x) * u. "
               "If every c_i^2 <= hi, ms(dbranch) <= hi ms(u), attained at a uniform nonzero c with "
               "hi = c^2 and a nonzero tangential cotangent. An RMS reading of step supplies no entrywise cap. "
               "Transport from dy to u also depends on the group's divisor and retained energy. "
               "Spiky steps or a nearly cancelled mix can break the scaling reading at init or in training."),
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

CLAIMS = (RMS_NORM_OUTPUT, RMS_NORM_OUTPUT_NONUNIFORM, RMS_NORM_BACKWARD, RMS_NORM_BACKWARD_ADJOINT,
          LAYER_NORM_BACKWARD, LAYER_NORM_BACKWARD_ADJOINT,
          L2_NORM_OUTPUT, L2_NORM_BACKWARD, L2_NORM_BACKWARD_ADJOINT, NORMALIZED_RESIDUAL_FORWARD,
          NORMALIZED_RESIDUAL_BACKWARD)

# further Lean theorems (e.g. bridge lemmas about this area's ops) whose axioms the tests check
EXTRA_THEOREMS: tuple[str, ...] = ()

# the claims, exported by name from `tensor_engine.claims`
__all__ = claim_exports(globals())

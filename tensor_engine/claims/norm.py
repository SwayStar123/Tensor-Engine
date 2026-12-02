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
    statement=("For one real RMSNorm group with uniform gain g, eps >= 0 and m = ms(x) with m + eps > 0, "
               "the output mean square is g^2 m/(m + eps) <= g^2. For eps > 0 it is at most g^2 m/eps and at "
               "least (g^2/2) min(1, m/eps), with equality in the lower bound at m = eps > 0 and g != 0. "
               "Averaging the lower bound needs the stated row law to read min(1, E m/eps). Zero-floor singular "
               "rows or nonuniform gains can invalidate the engine reading at init or in training."),
    terms=((("gain", F(1)),),),
    lean_identity="""
∀ (n : ℕ) (eps g : ℝ) (x : Fin n → ℝ), 0 ≤ eps → 0 < Ops.meanSquare n x + eps →
  Ops.meanSquare n (Ops.rmsnormGain eps (fun _ => g) x)
      = g ^ 2 * (Ops.meanSquare n x / (Ops.meanSquare n x + eps)) ∧
    Ops.meanSquare n (Ops.rmsnormGain eps (fun _ => g) x) ≤ g ^ 2 ∧
    (0 < eps →
      Ops.meanSquare n (Ops.rmsnormGain eps (fun _ => g) x) ≤ g ^ 2 * (Ops.meanSquare n x / eps) ∧
      g ^ 2 / 2 * min 1 (Ops.meanSquare n x / eps) ≤ Ops.meanSquare n (Ops.rmsnormGain eps (fun _ => g) x))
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
    statement=("For an RMSNorm group with m = ms(x) > 0 and eps >= 0, ms(out) is m/(m + eps) times the "
               "average of g_i^2 with weights x_i^2/sum_j x_j^2. Entrywise bounds lo <= g_i^2 <= hi bound this "
               "average, sharply for nonzero uniform gain. Using the gain or update RMS for this product needs "
               "its own bound on the weighted average. Spikes can violate either reading at init or in training."),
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
    statement=("For one nonempty RMSNorm group with D^2 = ms(x) + eps > 0, eps >= 0 and u = gain*dy, the VJP "
               "has mean square at most ms(u)/D^2, attained by a nonzero tangential u. The sharp radial lower bound "
               "is ms(u) eps^2/D^6, giving ms(u)/(8 eps) at ms(x) = eps > 0. Floor caps average at shared eps. "
               "The engine's tensor-level reading needs the stated divisor and gain bounds and, for attainment, "
               "retained cotangent energy. Small groups or gain spikes can violate these at init or in training."),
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
    statement=("For real additive L2 normalisation with uniform gain g, eps >= 0 and S + eps > 0, the output sum of "
               "squares is g^2 S/(S + eps) <= g^2 for the group sum S. A nonzero group and gain at eps = 0 attain "
               "this cap, and a zero group at zero floor is singular at init or in training. The unit-norm RMS "
               "size shift is minus half the attained count exponent, with attainment subject to the row law. "
               "A clamp instead uses max(S, eps^2); its floor reading is conditional on the clamped divisor premise."),
    terms=((("gain", F(1)), ("size", F(-1, 2))),),
    lean_identity="""
∀ (n : ℕ) (eps g : ℝ) (x : Fin n → ℝ), 0 ≤ eps → 0 < Ops.sumSq n x + eps →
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
    bounds=Bounds.UPPER,
    used_by="rules.forward (residual, normalized: [ONE] caps the output RMS)",
    statement=("For a group of the real normalized residual, c = factor*step, h = (1 - c)*x + c*branch "
               "entrywise and m = ms(h). With eps >= 0 and m + eps > 0, ms(out) = m/(m + eps) <= 1. "
               "A nonzero mix at zero eps attains the cap, and m = eps > 0 gives mean square 1/2. "
               "The unit-order reading needs retained mix energy across groups. A nearly cancelled mix can "
               "violate that premise at init or in training even when both inputs have unit RMS."),
    terms=((),),
    lean_identity="""
∀ (n : ℕ) (eps factor : ℝ) (step x br : Fin n → ℝ), 0 ≤ eps →
  0 < Ops.meanSquare n (Ops.normResidualMix factor step x br) + eps →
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
    used_by="rules.backward (residual, normalized: branch, g + factor + step)",
    statement=("For one group let c = factor * step and h = (1 - c) * x + c * branch entrywise. "
               "When ms(h) + eps > 0 the backward first sends dy through the RMS norm to u, then gives "
               "dx = (1 - c) * u, dbranch = c * u and dstep = factor * (branch - x) * u. "
               "If every c_i^2 <= hi, ms(dbranch) <= hi ms(u). For eps >= 0 and n > 0 this bounds the branch "
               "VJP by hi ms(dy)/(ms(h) + eps), sharp for a uniform nonzero c with hi = c^2 and nonzero "
               "tangential dy. The engine's cap needs entrywise control of c at the read scale and a mix-divisor "
               "lower bound, which may fail at init or in training."),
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
        ≤ hi * Ops.meanSquare n (Ops.rmsnormVjp eps dy (Ops.normResidualMix factor step x br))) ∧
    (0 < n → 0 ≤ eps → (∀ i, (factor * step i) ^ 2 ≤ hi) →
      Ops.meanSquare n (Ops.normResidualVjpBranch eps factor step x br dy)
        ≤ hi * (Ops.meanSquare n dy / (Ops.meanSquare n (Ops.normResidualMix factor step x br) + eps)))
""",
    lean_scaling="""
∀ (N γ κ : ℝ), 0 < N →
  (N ^ γ) ^ 2 * (N ^ κ) ^ 2 = (N ^ ({c0_g} * γ + {c0_factor} * κ)) ^ 2
""",
)

NORMALIZED_RESIDUAL_STREAM_BACKWARD = Claim(
    name="normalized_residual_stream_backward",
    bounds=Bounds.UPPER,
    used_by="rules.backward (residual, normalized: stream, g)",
    statement=("For one nonempty group of the normalized residual let h be the executed mix and c = factor*step. "
               "With eps >= 0, ms(h) + eps > 0 and (1 - c_i)^2 <= hi on all entries, the stream VJP has mean "
               "square at most hi ms(dy)/(ms(h) + eps). A uniform c != 1 and nonzero tangential dy attain the "
               "cap at hi = (1 - c)^2. The engine needs a bound on 1 - c and a lower bound on the mix divisor. "
               "Spikes or cancellation can break either premise at init or in training."),
    terms=((("g", F(1)),),),
    lean_identity="""
∀ (n : ℕ) (eps factor hi : ℝ) (step x br dy : Fin n → ℝ),
  0 < n → 0 ≤ eps → 0 < Ops.meanSquare n (Ops.normResidualMix factor step x br) + eps →
  (∀ i, (1 - factor * step i) ^ 2 ≤ hi) →
    Ops.meanSquare n (Ops.normResidualVjpX eps factor step x br dy)
      ≤ hi * (Ops.meanSquare n dy / (Ops.meanSquare n (Ops.normResidualMix factor step x br) + eps))
""",
    lean_scaling="""
∀ (N γ : ℝ), 0 < N → (N ^ γ) ^ 2 = (N ^ ({c0_g} * γ)) ^ 2
""",
)

CLAIMS = (RMS_NORM_OUTPUT, RMS_NORM_OUTPUT_NONUNIFORM, RMS_NORM_BACKWARD, RMS_NORM_BACKWARD_ADJOINT,
          LAYER_NORM_BACKWARD, LAYER_NORM_BACKWARD_ADJOINT,
          L2_NORM_OUTPUT, L2_NORM_BACKWARD, L2_NORM_BACKWARD_ADJOINT, NORMALIZED_RESIDUAL_FORWARD,
          NORMALIZED_RESIDUAL_BACKWARD, NORMALIZED_RESIDUAL_STREAM_BACKWARD)

# further Lean theorems (e.g. bridge lemmas about this area's ops) whose axioms the tests check
EXTRA_THEOREMS: tuple[str, ...] = ()

# the claims, exported by name from `tensor_engine.claims`
__all__ = claim_exports(globals())

"""Norms: RMSNorm / unit-L2 output scale, non-uniform gains, backward (RMS, centred, L2), and the nGPT normalised
residual.

The identities hold for every eps >= 0 and the `*_scaling` Props are pure power identities of the eps-free reading,
an upper bound at every eps. Where the normalising moment m is at most eps at the base build the rules read the
other bound, m / (m + eps) <= m / eps (`defn.normalise.through_floor`, `primitives.base.floor_bound`); that the branch
read is attained is stated per op (`assumptions.floor_attained`).

Lean: statements generated into `formal/TensorEngine/Generated/Norm.lean`; proofs in
`formal/TensorEngine/Proofs/Norm.lean`."""
from __future__ import annotations

from ..assumptions import NONZERO_NORM_ROWS
from .core import Bounds, F, Claim, claim_exports

AREA = "Norm"
# Lean modules the generated statements import: the area's executable ops (`Ops/Norm.lean`, `Ops/NormResidual.lean`)
# and the shared bridge to ℝ (`OpsReal.lean`)
LEAN_IMPORTS: tuple[str, ...] = ("Mathlib.MeasureTheory.Constructions.Pi",
                                 "Mathlib.Probability.Distributions.Gaussian.Real",
                                 "TensorEngine.Ops.NormResidual", "TensorEngine.OpsReal")
LEAN_OPENS = ("MeasureTheory", "ProbabilityTheory")
# the proofs of the attained sides (`Proofs/NormAttained.lean`, built on `Proofs/Norm.lean`)
AXIOM_IMPORTS: tuple[str, ...] = ("TensorEngine.Proofs.NormAttained",)

RMS_NORM_OUTPUT = Claim(
    name="rms_norm_output",
    bounds=Bounds.EXACT,
    used_by="rules.forward / rules.delta (norm: output scale, and the saturation bound of its change)",
    statement=("RMSNorm as executed (`Ops.rmsnormGain`: x_i / sqrt(ms + eps) * g, ms = mean_j x_j^2, eps >= 0 "
               "inside the square root; torch_ops uses eps = 1e-12) with a uniform gain g (as at init, where "
               "the gain is all ones; a non-uniform gain is `rms_norm_output_nonuniform`), for every input x: "
               "mean_i out_i^2 = g^2 ms / (ms + eps), and hence <= g^2. Deterministic. So the output's scale is "
               "the gain's, independent of x's, up to the factor ms / (ms + eps) = 1 - O(eps / ms); every output, "
               "and so every change of the output, is bounded by |g| in RMS (the saturation of a norm's change). "
               "Exponent: gain, an upper bound at every eps; where ms is at most eps at the base build the rule "
               "reads gain + x (ms / (ms + eps) <= ms / eps, x the input RMS's exponent)."),
    terms=((("gain", F(1)),),),
    lean_identity="""
∀ (n : ℕ) (eps g : ℝ) (x : Fin n → ℝ), ∀ (hf_norm_epsilon : 0 ≤ eps),
  Ops.meanSquare n (Ops.rmsnormGain eps (fun _ => g) x)
      = g ^ 2 * (Ops.meanSquare n x / (Ops.meanSquare n x + eps)) ∧
    Ops.meanSquare n (Ops.rmsnormGain eps (fun _ => g) x) ≤ g ^ 2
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
               "case is `rms_norm_output`. The exponent is an upper bound at every eps, as there."),
    terms=((("gain", F(1)),),),
    lean_identity="""
∀ (n : ℕ) (eps lo hi : ℝ) (g x : Fin n → ℝ), ∀ (hf_norm_epsilon : 0 ≤ eps), 0 < Ops.meanSquare n x →
  Ops.meanSquare n (Ops.rmsnormGain eps g x)
      = (∑ i, g i ^ 2 * (x i ^ 2 / ∑ j, x j ^ 2))
        * (Ops.meanSquare n x / (Ops.meanSquare n x + eps)) ∧
    ∑ i, x i ^ 2 / ∑ j, x j ^ 2 = 1 ∧
    (∀ (hd_entry_envelope : ∀ i, lo ≤ g i ^ 2),
      lo * (Ops.meanSquare n x / (Ops.meanSquare n x + eps))
        ≤ Ops.meanSquare n (Ops.rmsnormGain eps g x)) ∧
    (∀ (hd_entry_envelope : ∀ i, g i ^ 2 ≤ hi),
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
    rests=(NONZERO_NORM_ROWS,),
    bounds=Bounds.UPPER,
    unattained="backward attainment needs two entries per statistic (defn.contract_premises.unattained_inputs)",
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
               "output gradient's, gain the gain's entry scale, x the input RMS), g + gain where ms is at most eps "
               "at the base build (1 / (ms + eps) <= 1 / eps). With "
               "the radial share cos^2(u, x) = T^2 / (n^2 ms mean(u^2)) and r = ms/(ms+eps), exactly "
               "mean(dx^2) = (1 - cos^2 r (2 - r)) mean(u^2)/(ms+eps) (r (2 - r) = 1 - (eps/(ms+eps))^2 <= 1), "
               "and if cos^2 <= c then mean(dx^2) >= (1 - c) mean(u^2)/(ms+eps) (both proved). The reading "
               "assumes the radial share stays below a constant c < 1; then it is exact in exponent, "
               "two-sided within the factor 1 - c. For u independent of x's direction cos^2 ~ 1/n; at init u "
               "need not be (a consumer's backward built from its own forward output, e.g. a loss on W y): there the "
               "share can be Theta(1) (`radial_share_bound`). A consumer "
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
∀ (n : ℕ) (eps : ℝ) (u x : Fin n → ℝ), ∀ (hr_at_least_one_term : 0 < n),
  ∀ (hf_norm_epsilon : 0 ≤ eps), ∀ (hp_nonzero_norm_rows : 0 < Ops.meanSquare n x + eps),
  Ops.meanSquare n (Ops.rmsnormVjp eps u x)
      = Ops.meanSquare n u / (Ops.meanSquare n x + eps)
        - (∑ j, u j * x j) ^ 2 * (2 - Ops.meanSquare n x / (Ops.meanSquare n x + eps))
          / ((n : ℝ) ^ 2 * (Ops.meanSquare n x + eps) ^ 2) ∧
    Ops.meanSquare n (Ops.rmsnormVjp eps u x) ≤ Ops.meanSquare n u / (Ops.meanSquare n x + eps) ∧
    (Ops.meanSquare n (Ops.rmsnormVjp eps u x) = Ops.meanSquare n u / (Ops.meanSquare n x + eps)
      ↔ ∑ j, u j * x j = 0) ∧
    (∀ c : ℝ, ∀ (hd_squared_alignment : (∑ j, u j * x j) ^ 2 = c * ((∑ j, u j ^ 2) * ∑ j, x j ^ 2)),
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
)

RMS_NORM_BACKWARD_ADJOINT = Claim(
    name="rms_norm_backward_adjoint",
    rests=(NONZERO_NORM_ROWS,),
    used_by="rules.backward (norm, rms kind: `Ops.rmsnormGainVjp` / `Ops.rmsnormVjp` are the true backward maps)",
    statement=("`Ops.rmsnormGainVjp eps g dy x` (and, without a gain, `Ops.rmsnormVjp eps dy x`) is the "
               "vector-Jacobian product of the forward op as executed: for every direction v the derivative "
               "at t = 0 of t -> <dy, rmsnormGain eps g (x + t v)> is <rmsnormGainVjp eps g dy x, v> "
               "(HasDerivAt; likewise for `Ops.rmsnorm`). Hypothesis: ms + eps > 0 (the square root is "
               "differentiable there). Deterministic. No exponent reading."),
    terms=(),
    lean_identity="""
∀ (n : ℕ) (eps : ℝ) (g dy x v : Fin n → ℝ), ∀ (hp_nonzero_norm_rows : 0 < Ops.meanSquare n x + eps),
  HasDerivAt (fun t : ℝ => ∑ i, dy i * Ops.rmsnormGain eps g (fun j => x j + t * v j) i)
      (∑ j, Ops.rmsnormGainVjp eps g dy x j * v j) 0 ∧
    HasDerivAt (fun t : ℝ => ∑ i, dy i * Ops.rmsnorm eps (fun j => x j + t * v j) i)
      (∑ j, Ops.rmsnormVjp eps dy x j * v j) 0
""",
)

LAYER_NORM_BACKWARD = Claim(
    name="layer_norm_backward",
    rests=(NONZERO_NORM_ROWS,),
    bounds=Bounds.UPPER,
    unattained="backward attainment needs three centred entries per statistic (defn.contract_premises.unattained_inputs)",
    used_by="rules.backward (norm, centred (layer) kind: gradient = gain times the output gradient over the centred RMS)",
    statement=("The backward map of a centred norm (LayerNorm; the same formula per BatchNorm / GroupNorm statistic) "
               "as executed "
               "(`Ops.layernormVjp` = centre (rmsnormVjp u (centre x)), centre z = z - mean z: the chain rule through "
               "`Ops.layernorm` = rmsnorm (centre x); checked against torch autograd of `torch_ops.norm(kind='layer')` "
               "by tests/test_lean_differential_norm.py, the adjoint is `layer_norm_backward_adjoint`). With z = "
               "centre x, R^2 = ms(z) + eps > 0, r = ms(z)/R^2, T = sum_j u_j z_j, n > 0, eps >= 0, for every u: "
               "mean(dx^2) = ms(centre u)/R^2 - T^2 (2 - r)/(n^2 R^4) <= mean(u^2)/R^2; a u constant over the "
               "entries gives dx = 0 exactly; and if u's share in span{1, z}, (sum u)^2/n + T^2/|z|^2 <= c |u|^2, "
               "then mean(dx^2) >= (1 - c) mean(u^2)/R^2. The rule reads mean(u^2)/R^2: exponent g + gain - x, x "
               "the centred RMS (the input's under `LayerNorm uncorrelated coordinates`), g + gain where ms(z) is "
               "at most eps at the base build, and exact in exponent while that share stays below c < 1 (`bounded "
               "centred share`). Deterministic."),
    terms=((("g", F(1)), ("gain", F(1)), ("x", F(-1))),),
    lean_identity="""
∀ (n : ℕ) (eps : ℝ) (u x : Fin n → ℝ), ∀ (hr_at_least_one_term : 0 < n),
  ∀ (hf_norm_epsilon : 0 ≤ eps), ∀ (hp_nonzero_norm_rows : 0 < Ops.meanSquare n (Ops.centre n x) + eps),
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
    rests=(NONZERO_NORM_ROWS,),
    used_by="rules.backward (norm, centred kind: `Ops.layernormGainVjp` / `Ops.layernormVjp` are the true backward maps)",
    statement=("`Ops.layernormGainVjp eps g dy x` (without a gain `Ops.layernormVjp eps dy x`) is the vector-Jacobian "
               "product of `Ops.layernormGain` (`Ops.layernorm`) as executed: for every direction v the derivative at "
               "t = 0 of t -> <dy, layernormGain eps g (x + t v)> is <layernormGainVjp eps g dy x, v> (HasDerivAt). "
               "Hypotheses: n > 0, ms(centre x) + eps > 0. Deterministic. No exponent reading."),
    terms=(),
    lean_identity="""
∀ (n : ℕ) (eps : ℝ) (g dy x v : Fin n → ℝ),
  ∀ (hr_at_least_one_term : 0 < n), ∀ (hp_nonzero_norm_rows : 0 < Ops.meanSquare n (Ops.centre n x) + eps),
  HasDerivAt (fun t : ℝ => ∑ i, dy i * Ops.layernormGain eps g (fun j => x j + t * v j) i)
      (∑ j, Ops.layernormGainVjp eps g dy x j * v j) 0 ∧
    HasDerivAt (fun t : ℝ => ∑ i, dy i * Ops.layernorm eps (fun j => x j + t * v j) i)
      (∑ j, Ops.layernormVjp eps dy x j * v j) 0
""",
)

L2_NORM_OUTPUT = Claim(
    name="l2_norm_output",
    bounds=Bounds.EXACT,
    used_by="defn.normalise.L2_SHIFT (norm_kind l2: forward, delta, backward, param_activation)",
    statement=("The unit-L2 norm as executed (`Ops.l2normGain`: x_i / sqrt(S + eps) * g, S = sum_j x_j^2, "
               "eps >= 0 inside the square root; torch_ops.norm(kind='l2'), eps = 1e-12) with a uniform gain "
               "g, for every input x: sum_i out_i^2 = g^2 S / (S + eps) <= g^2, i.e. mean_i out_i^2 = "
               "g^2 (S/(S+eps)) / n. Deterministic. So the output is a vector of L2 norm |g| (up to the "
               "factor S/(S+eps) = 1 - O(eps/S)), whose D = n entries have RMS "
               "|g| D^-1/2: exponent gain - size/2 (size = the exponent of D = the total size of the "
               "normalised dims), an upper bound at every eps; where S is at most eps at the base build the rule "
               "reads gain + x (S / (S + eps) <= S / eps)."),
    terms=((("gain", F(1)), ("size", F(-1, 2))),),
    lean_identity="""
∀ (n : ℕ) (eps g : ℝ) (x : Fin n → ℝ), ∀ (hf_norm_epsilon : 0 ≤ eps),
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
    rests=(NONZERO_NORM_ROWS,),
    bounds=Bounds.UPPER,
    unattained="backward attainment needs two entries per statistic (defn.contract_premises.unattained_inputs)",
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
               "rule's g + gain - x), g + gain where S is at most eps at the base build. "
               "With cos^2(u, x) = T^2 / (n mean(u^2) S) and "
               "r = S/(S+eps), exactly mean(dx^2) = (1 - cos^2 r (2 - r)) mean(u^2)/(S+eps), and if cos^2 <= c "
               "then mean(dx^2) >= (1 - c) mean(u^2)/(S+eps) (both proved). Same reading as "
               "`rms_norm_backward`: it assumes the radial share stays below a constant c < 1 (init: see there; "
               "trained: see there); a purely radial gradient would be an over-estimate."),
    terms=((("g", F(1)), ("gain", F(1)), ("size", F(-1, 2)), ("x", F(-1))),),
    lean_identity="""
∀ (n : ℕ) (eps : ℝ) (u x : Fin n → ℝ), ∀ (hr_at_least_one_term : 0 < n),
  ∀ (hf_norm_epsilon : 0 ≤ eps), ∀ (hp_nonzero_norm_rows : 0 < Ops.sumSq n x + eps),
  Ops.meanSquare n (Ops.l2normVjp eps u x)
      = Ops.meanSquare n u / (Ops.sumSq n x + eps)
        - (∑ j, u j * x j) ^ 2 * (2 - Ops.sumSq n x / (Ops.sumSq n x + eps))
          / ((n : ℝ) * (Ops.sumSq n x + eps) ^ 2) ∧
    Ops.meanSquare n (Ops.l2normVjp eps u x) ≤ Ops.meanSquare n u / (Ops.sumSq n x + eps) ∧
    (Ops.meanSquare n (Ops.l2normVjp eps u x) = Ops.meanSquare n u / (Ops.sumSq n x + eps)
      ↔ ∑ j, u j * x j = 0) ∧
    (∀ c : ℝ, ∀ (hd_squared_alignment : (∑ j, u j * x j) ^ 2 = c * ((∑ j, u j ^ 2) * ∑ j, x j ^ 2)),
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
    rests=(NONZERO_NORM_ROWS,),
    used_by="rules.backward (norm, l2 kind: `Ops.l2normGainVjp` / `Ops.l2normVjp` are the true backward maps)",
    statement=("`Ops.l2normGainVjp eps g dy x` (without a gain, `Ops.l2normVjp eps dy x`) is the "
               "vector-Jacobian product of the executed unit-L2 norm: for every direction v the derivative "
               "at t = 0 of t -> <dy, l2normGain eps g (x + t v)> is <l2normGainVjp eps g dy x, v> "
               "(HasDerivAt; likewise for `Ops.l2norm`). Hypothesis: S + eps > 0. Deterministic. No exponent "
               "reading."),
    terms=(),
    lean_identity="""
∀ (n : ℕ) (eps : ℝ) (g dy x v : Fin n → ℝ), ∀ (hp_nonzero_norm_rows : 0 < Ops.sumSq n x + eps),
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
∀ (n : ℕ) (eps factor : ℝ) (step x br : Fin n → ℝ), ∀ (hf_residual_epsilon : 0 ≤ eps),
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
  ∀ (hf_residual_epsilon : 0 < Ops.meanSquare n (Ops.normResidualMix factor step x br) + eps),
  HasDerivAt (fun t : ℝ => ∑ i, dy i * Ops.normResidual eps factor step (fun j => x j + t * vx j) br i)
      (∑ i, Ops.normResidualVjpX eps factor step x br dy i * vx i) 0 ∧
    HasDerivAt (fun t : ℝ => ∑ i, dy i * Ops.normResidual eps factor step x (fun j => br j + t * vb j) i)
      (∑ i, Ops.normResidualVjpBranch eps factor step x br dy i * vb i) 0 ∧
    HasDerivAt (fun t : ℝ => ∑ i, dy i * Ops.normResidual eps factor (fun j => step j + t * vs j) x br i)
      (∑ i, Ops.normResidualVjpStep eps factor step x br dy i * vs i) 0 ∧
    Ops.meanSquare n (Ops.normResidualVjpBranch eps factor step x br dy)
      = (∑ i, (factor * step i) ^ 2 * Ops.rmsnormVjp eps dy (Ops.normResidualMix factor step x br) i ^ 2) / n ∧
    (∀ (hd_entry_envelope : ∀ i, (factor * step i) ^ 2 ≤ hi),
      Ops.meanSquare n (Ops.normResidualVjpBranch eps factor step x br dy)
        ≤ hi * Ops.meanSquare n (Ops.rmsnormVjp eps dy (Ops.normResidualMix factor step x br)))
""",
    lean_scaling="""
∀ (N γ κ : ℝ), 0 < N →
  (N ^ γ) ^ 2 * (N ^ κ) ^ 2 = (N ^ ({c0_g} * γ + {c0_factor} * κ)) ^ 2
""",
)

RMS_NORM_BACKWARD_ATTAINED = Claim(
    name="rms_norm_backward_attained",
    rests=(NONZERO_NORM_ROWS,),
    used_by=("`rms_norm_backward`'s attained side on a witness: its bound is met in expectation, within the factor "
             "1/2, over a Gaussian gradient drawn independently of a fixed input with two or more entries (the entry "
             "count `unattained_inputs` asks for)"),
    statement=("A Gaussian witness (an assumed iid gradient, not a network's init gradient) for the attained side of "
               "`rms_norm_backward`. For every fixed input x "
               "(n > 0, eps >= 0, ms + eps > 0) and the gradient u at the normalised output drawn with n "
               "independent N(0, v) entries (`Measure.pi` of `gaussianReal 0 v`; no abstract hypothesis on u is "
               "left), the executed backward `Ops.rmsnormVjp` has E[ms(dx)] = (1 - r (2 - r) / n) v / (ms + eps), "
               "r = ms/(ms + eps); the bound the rule reads has E[ms(u) / (ms + eps)] = v / (ms + eps); so for "
               "n >= 2, E[ms(dx)] >= (1/2) E[ms(u) / (ms + eps)]: the bound v / (ms + eps) is attained within 1/2 "
               "(the content is v > 0); for eps <= C ms this is the reading g + gain - x in exponent. n = 1: the "
               "factor is 1 - r (2 - r) = (eps/(ms+eps))^2, no uniform constant (0 at eps = 0). An "
               "instance of `rms_norm_backward_lower_init` whose hypotheses are discharged. Not covered: a random "
               "input x, a gradient built from the norm's own output (`radial_share_bound`), training."),
    terms=(),
    lean_identity="""
∀ (n : ℕ) (eps : ℝ) (v : NNReal) (x : Fin n → ℝ), ∀ (hr_at_least_one_term : 0 < n),
  ∀ (hf_norm_epsilon : 0 ≤ eps), ∀ (hp_nonzero_norm_rows : 0 < Ops.meanSquare n x + eps),
  ∫ u, Ops.meanSquare n (Ops.rmsnormVjp eps u x) ∂(Measure.pi fun _ : Fin n => gaussianReal 0 v)
      = (1 - Ops.meanSquare n x / (Ops.meanSquare n x + eps)
            * (2 - Ops.meanSquare n x / (Ops.meanSquare n x + eps)) / n)
        * ((v : ℝ) / (Ops.meanSquare n x + eps)) ∧
    ∫ u, Ops.meanSquare n u / (Ops.meanSquare n x + eps) ∂(Measure.pi fun _ : Fin n => gaussianReal 0 v)
      = (v : ℝ) / (Ops.meanSquare n x + eps) ∧
    (2 ≤ n →
      1 / 2 * ∫ u, Ops.meanSquare n u / (Ops.meanSquare n x + eps) ∂(Measure.pi fun _ : Fin n => gaussianReal 0 v)
        ≤ ∫ u, Ops.meanSquare n (Ops.rmsnormVjp eps u x) ∂(Measure.pi fun _ : Fin n => gaussianReal 0 v))
""",
)

L2_NORM_STEP = Claim(
    name="l2_norm_step",
    rests=(NONZERO_NORM_ROWS,),
    used_by=("the executed unit-L2 norm at a fixed eps under a change x -> x + d of its input: an upper bound for "
             "every d, a matching lower bound only for tangential d (sum d x = 0); nothing about how training "
             "produces d; no rule reads it"),
    statement=("The unit-L2 norm as executed with a FIXED eps >= 0 (`Ops.l2norm`: x_i / sqrt(S + eps), "
               "S = sum_j x_j^2), under any change d of its input with S + eps > 0 and S' + eps > 0 "
               "(S' = sum_j (x_j + d_j)^2), D = sum_j d_j^2, P = sum_j d_j x_j, and the output's change "
               "Delta = l2norm(x + d) - l2norm(x). Deterministic, every n. (1) sum Delta^2 <= 4 D / (S' + eps): "
               "the change is at most twice the input's over the new radius. (2) S sum Delta^2 >= "
               "(D S - P^2) / (S' + eps): the change keeps at least the part of d orthogonal to x, over the new "
               "radius. "
               "(3) For a tangential d (P = 0): sum Delta^2 >= D / (S + D + eps), so (1) is attained within the "
               "factor 4 (a nonzero tangential d needs n >= 2 or x = 0). (4) The executed backward is tangential "
               "up to eps: sum_j l2normVjp(u, x)_j x_j = (sum_j u_j x_j) eps / (S + eps)^(3/2), zero at eps = 0. "
               "Reading, not a conjunct: by linearity d = -lr l2normVjp(u, x) would have P = -lr (sum u x) eps / "
               "(S + eps)^(3/2); at eps > 0 and sum u x != 0 it is not tangential, so (3) does not apply. Not "
               "covered: how training produces d, the infinite-width limit of the trained fixed-eps L2 network "
               "after init (`norm_l2_gauge`: eps-bar = eps / n -> 0), the gain's training."),
    terms=(),
    lean_identity="""
∀ (n : ℕ) (eps : ℝ) (x d : Fin n → ℝ), ∀ (hf_norm_epsilon : 0 ≤ eps),
  ∀ (hp_nonzero_norm_rows : 0 < Ops.sumSq n x + eps),
  0 < Ops.sumSq n (fun j => x j + d j) + eps →
  ∑ i, (Ops.l2norm eps (fun j => x j + d j) i - Ops.l2norm eps x i) ^ 2
      ≤ 4 * Ops.sumSq n d / (Ops.sumSq n (fun j => x j + d j) + eps) ∧
    (Ops.sumSq n d * Ops.sumSq n x - (∑ j, d j * x j) ^ 2) / (Ops.sumSq n (fun j => x j + d j) + eps)
      ≤ Ops.sumSq n x * ∑ i, (Ops.l2norm eps (fun j => x j + d j) i - Ops.l2norm eps x i) ^ 2 ∧
    (∑ j, d j * x j = 0 →
      Ops.sumSq n d / (Ops.sumSq n x + Ops.sumSq n d + eps)
        ≤ ∑ i, (Ops.l2norm eps (fun j => x j + d j) i - Ops.l2norm eps x i) ^ 2) ∧
    (∀ u : Fin n → ℝ, ∑ j, Ops.l2normVjp eps u x j * x j
      = (∑ j, u j * x j) * eps / (Real.sqrt (Ops.sumSq n x + eps) * (Ops.sumSq n x + eps)))
""",
)

RMS_NORM_GAIN_CHANGE = Claim(
    name="rms_norm_gain_change",
    used_by=("the norm's change through its gain's own change (rules.delta, norm: the gain passthrough): exact, "
             "and attained (constant 1/2) at a fixed input with eps <= ms when the gain's change has one entry "
             "scale; `positivity.ATTAINS` still lists that row upper_only"),
    statement=("RMSNorm as executed (`Ops.rmsnormGain`) is linear in its gain: with the input x fixed, a change dg "
               "of the gain changes the output by exactly `Ops.rmsnormGain eps dg x` (entrywise, every eps and x). "
               "Hence, for eps >= 0 and ms = mean_j x_j^2 > 0, the change's mean square (a convex mean of dg_i^2 "
               "times ms / (ms + eps): `rms_norm_output_nonuniform` at the gain dg, not restated) is "
               "between lo ms/(ms+eps) and hi ms/(ms+eps) when lo <= dg_i^2 <= hi for all i, and at "
               "least lo / 2 where eps <= ms. So the reading 'the output changes by the gain's change' is "
               "attained with constant 1/2 when the entries of dg share one scale and the input is above eps "
               "(reading: a dg concentrated on small-|x_i| coordinates changes the output by less). "
               "Deterministic. Not covered: the input changing in the same step (the cross term), the floor branch "
               "(ms below eps), a centred or L2 norm."),
    terms=(),
    lean_identity="""
∀ (n : ℕ) (eps lo hi : ℝ) (g dg x : Fin n → ℝ),
  (∀ i, Ops.rmsnormGain eps (fun j => g j + dg j) x i - Ops.rmsnormGain eps g x i = Ops.rmsnormGain eps dg x i) ∧
  (∀ (hf_norm_epsilon : 0 ≤ eps), 0 < Ops.meanSquare n x →
    (∀ (hd_entry_envelope : ∀ i, lo ≤ dg i ^ 2),
      lo * (Ops.meanSquare n x / (Ops.meanSquare n x + eps))
        ≤ Ops.meanSquare n
            (fun i => Ops.rmsnormGain eps (fun j => g j + dg j) x i - Ops.rmsnormGain eps g x i)) ∧
    (∀ (hd_entry_envelope : ∀ i, dg i ^ 2 ≤ hi),
      Ops.meanSquare n (fun i => Ops.rmsnormGain eps (fun j => g j + dg j) x i - Ops.rmsnormGain eps g x i)
        ≤ hi * (Ops.meanSquare n x / (Ops.meanSquare n x + eps))) ∧
    (∀ (hd_entry_envelope : ∀ i, lo ≤ dg i ^ 2), 0 ≤ lo → eps ≤ Ops.meanSquare n x →
      lo / 2 ≤ Ops.meanSquare n
          (fun i => Ops.rmsnormGain eps (fun j => g j + dg j) x i - Ops.rmsnormGain eps g x i)))
""",
)

CLAIMS = (RMS_NORM_OUTPUT, RMS_NORM_OUTPUT_NONUNIFORM, RMS_NORM_BACKWARD, RMS_NORM_BACKWARD_ADJOINT,
          LAYER_NORM_BACKWARD, LAYER_NORM_BACKWARD_ADJOINT,
          L2_NORM_OUTPUT, L2_NORM_BACKWARD, L2_NORM_BACKWARD_ADJOINT, NORMALIZED_RESIDUAL_FORWARD,
          NORMALIZED_RESIDUAL_BACKWARD, RMS_NORM_BACKWARD_ATTAINED, L2_NORM_STEP, RMS_NORM_GAIN_CHANGE)

# further Lean theorems (e.g. bridge lemmas about this area's ops) whose axioms the tests check
EXTRA_THEOREMS: tuple[str, ...] = ()

# the claims, exported by name from `tensor_engine.claims`
__all__ = claim_exports(globals())

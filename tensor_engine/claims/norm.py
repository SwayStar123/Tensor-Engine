"""Norms: RMSNorm / unit-L2 output scale, non-uniform gains, backward (RMS, centred, L2), and the nGPT normalised
residual.

The identities hold for every eps >= 0 and the `*_scaling` Props are pure power identities of the eps-free reading,
an upper bound at every eps. Where the normalising moment m is at most eps at the base build the rules read the
other bound, m / (m + eps) <= m / eps (`defn.normalise.through_floor`, `primitives.base.floor_bound`). The RMS norm's
forward reading is two-sided on each row with m <= eps (`floored_divisor_below_floor`); that the op's E m branch is
attained is stated per op (`assumptions.floor_attained`).

Lean: statements generated into `formal/TensorEngine/Generated/Norm.lean`; proofs in
`formal/TensorEngine/Proofs/Norm.lean`."""
from __future__ import annotations

from ..assumptions import NONZERO_NORM_ROWS
from .core import Bounds, F, Claim, claim_exports

AREA = "Norm"
# Lean modules the generated statements import: the area's executable ops (`Ops/Norm.lean`, `Ops/NormResidual.lean`)
# and the shared bridge to ℝ (`OpsReal.lean`)
LEAN_IMPORTS: tuple[str, ...] = ("TensorEngine.Ops.NormResidual", "TensorEngine.OpsReal")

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

FLOORED_DIVISOR_BELOW_FLOOR = Claim(
    name="floored_divisor_below_floor",
    bounds=Bounds.EXACT,
    used_by=("none read it: it certifies per row that the RMS norm's forward floor-bound reading with a uniform gain (`defn.normalise.through_floor`, "
             "chosen by `primitives.base.floor_bound`; forward row gain + x) is two-sided on rows below the floor"),
    statement=("RMSNorm as executed (`Ops.rmsnormGain`: x_i / sqrt(ms(x) + eps) * g_i, ms = mean_j x_j^2) with a "
               "uniform gain g and eps > 0, out(x) its row output. Deterministic, per row. (1) For every two rows "
               "x, y: mean (out(y) - out(x))^2 <= g^2 ms(y - x) / eps. (2) If ms(x) <= eps: g^2 ms(x) / (2 eps) "
               "<= ms(out(x)) <= g^2 ms(x) / eps; and for every gain vector h, out_i = (x_i / sqrt(ms(x) + eps)) "
               "h_i (linear in the gain, so that factor is d out_i / d h_i) with |x_i| / sqrt(2 eps) <= |factor| "
               "<= |x_i| / sqrt(eps). (3) If also ms(y) <= eps: mean (out(y) - out(x))^2 >= g^2 ms(y - x) / "
               "(8 eps). So on rows below the floor the output is linear in the input up to constants: exponent "
               "gain + x. Per row only: E ms <= eps does not put the rows below eps, and a population-level "
               "lower bound (which needs a row bound or a row-kurtosis factor) is not claimed."),
    terms=((("gain", F(1)), ("x", F(1))),),
    conditional_on=("an RMS norm with a uniform gain, each row's mean square at most eps (the floor branch is chosen "
                    "on E m at the base build, not per row)",),
    lean_identity="""
∀ (n : ℕ) (eps g : ℝ) (x y : Fin n → ℝ), ∀ (hd_positive_floor : 0 < eps),
  Ops.meanSquare n (fun i => Ops.rmsnormGain eps (fun _ => g) y i - Ops.rmsnormGain eps (fun _ => g) x i)
      ≤ g ^ 2 * Ops.meanSquare n (fun i => y i - x i) / eps ∧
    (∀ (hd_below_floor_row : Ops.meanSquare n x ≤ eps),
      g ^ 2 * Ops.meanSquare n x / (2 * eps) ≤ Ops.meanSquare n (Ops.rmsnormGain eps (fun _ => g) x) ∧
      Ops.meanSquare n (Ops.rmsnormGain eps (fun _ => g) x) ≤ g ^ 2 * Ops.meanSquare n x / eps ∧
      (∀ (h : Fin n → ℝ) (i : Fin n),
        Ops.rmsnormGain eps h x i = x i / Real.sqrt (Ops.meanSquare n x + eps) * h i ∧
          |x i| / Real.sqrt (2 * eps) ≤ |x i / Real.sqrt (Ops.meanSquare n x + eps)| ∧
          |x i / Real.sqrt (Ops.meanSquare n x + eps)| ≤ |x i| / Real.sqrt eps) ∧
      (∀ (hd_below_floor_row : Ops.meanSquare n y ≤ eps),
        g ^ 2 * Ops.meanSquare n (fun i => y i - x i) / (8 * eps)
          ≤ Ops.meanSquare n
              (fun i => Ops.rmsnormGain eps (fun _ => g) y i - Ops.rmsnormGain eps (fun _ => g) x i)))
""",
    lean_scaling="""
∀ (N γ ξ : ℝ), 0 < N →
  (N ^ γ) ^ 2 * (N ^ ξ) ^ 2 = (N ^ ({c0_gain} * γ + {c0_x} * ξ)) ^ 2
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

CLAIMS = (RMS_NORM_OUTPUT, RMS_NORM_OUTPUT_NONUNIFORM, FLOORED_DIVISOR_BELOW_FLOOR, RMS_NORM_BACKWARD,
          RMS_NORM_BACKWARD_ADJOINT,
          LAYER_NORM_BACKWARD, LAYER_NORM_BACKWARD_ADJOINT,
          L2_NORM_OUTPUT, L2_NORM_BACKWARD, L2_NORM_BACKWARD_ADJOINT, NORMALIZED_RESIDUAL_FORWARD,
          NORMALIZED_RESIDUAL_BACKWARD)

# further Lean theorems (e.g. bridge lemmas about this area's ops) whose axioms the tests check
EXTRA_THEOREMS: tuple[str, ...] = ()

# the claims, exported by name from `tensor_engine.claims`
__all__ = claim_exports(globals())

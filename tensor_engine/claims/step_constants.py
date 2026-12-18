"""Step-1 limit coefficients: the O(1) constants of a first optimizer step, as explicit Gaussian expectations.

The exponent engine says how each tensor, gradient and update scales; this area states the CONSTANTS in front of the
powers for the first step (from the init), proved in Lean and read by `tensor_engine.step_constants`, which composes them
through a graph into each parameter group's first-order function-space step.

What is stated. For a weight W (m x n, fused multiplier k) used at K positions, the summed gradient is
G_ij = k Sum_u delta_ui x_uj (delta_u: the backward signal of position u, x_u: its input). A transform T maps G to its step
dW = -eta T(G); its function-space effect on the loss is exact to first order (`first_step_descent`): the loss changes by
-eta <G, T(G)>. So the whole first-step content of an optimizer is the pairing <G, T(G)> (its "gain": SGD ||G||_F^2,
sign / Adam at eps = 0 ||G||_1, Muon the Newton-Schulz-weighted nuclear norm) and the step's own size ||T(G)||_F (which a
normalised sphere step divides by). Gaussian constants enter only through the expectation of these norms:
  * `step_gaussian_atoms`: E|Z| = sqrt(2/pi) (the sign step's constant), E Z^2, and sign^2 = 1 almost surely;
  * `step_first_order_gain`: the exact gains and step sizes of SGD, sign and Muon for a rank-one gradient (one use), with
    Muon's constant p^5(1) = 0.69643... (the executed quintic at its normalised singular value 1);
  * `step_gain_gaussian`: the expected gains for Gaussian backward signals and the forward values (or one-hot lookups) as
    given: E ||G||_1 = m |k| sigma sqrt(2/pi) Sum_j ||x_.j||_2 and E ||G||_F^2 = m k^2 sigma^2 Sum_j ||x_.j||_2^2, so a
    weight used at K positions has column energies X_j = Sum_u x_uj^2 and a sign step's gain scales like sqrt(X_j), SGD's like
    X_j, a lookup row's like sqrt(uses of that row);
  * `step_function_space_sign`: the same sign step seen from the logits. With the Jacobian from the weight's outputs to V
    logits Gaussian (J_wi iid N(0, sigma^2), the Tensor Programs init) and the loss gradient l, the row signals are
    delta_i = Sum_w l_w J_wi and the logit change of the step is Sum_i J_vi sign(delta_i): mean m sqrt(2/pi) sigma l_v / |l|
    and exact second moment m (m - 1) (2/pi) sigma^2 l_v^2 / |l|^2 + m sigma^2, an instance of `positions_sign_action` with the
    roles of positions and logits exchanged (so the aligned part of the function-space step is gain / |l|, the incoherent
    part is its own, larger-at-small-width, term);
  * `step_norm_mean`: E ||x|| over K iid Gaussian inputs is at most sigma sqrt(K) (Jensen) and exactly sqrt(2/pi) sigma at K = 1
    (the chi mean sigma sqrt(2) Gamma((K + 1)/2) / Gamma(K / 2) between them is classical, not proved here);
  * `softmax_backward_second_moment`: the exact second moment of the softmax backward map for uncorrelated weight
    gradients, Sum_k p_k^2 (1 - 2 p_k + Sum_j p_j^2) sigma^2 (attention's backward constant);
  * `sink_softmax_backward_second_moment`: the same for a sink row's scores, and the sink logit's gradient's
    sigma^2 p_sink^2 Sum_j p_j^2;
  * `weighted_sum_fourth_moment`: E (Sum_k c_k v_k)^4 = 3 (Sum c^2)^2 + (kappa - 3) Sum c^4 for independent unit v of
    fourth moment kappa (a pool's kurtoses).

What is NOT stated here: the forward and backward constants of linear maps, norms, activations and attention are the exact
identities of areas Linear, Norm, Elementwise, ActLower and Attention (`linear_init_forward`, `rms_norm_backward`,
`act_relu_forward`, `act_abs_mean`, ...); `tensor_engine.step_constants` composes them. The independence of backward signals
from forward inputs, Gaussian coordinates and (for many uses) independent uses of equal strength are the assumptions
listed there.

Lean: statements generated into `formal/TensorEngine/Generated/StepConstants.lean`; proofs in
`formal/TensorEngine/Proofs/StepConstants.lean` (lemmas under `Proofs/StepConstants/`)."""
from __future__ import annotations

import math
from dataclasses import dataclass
from fractions import Fraction
from typing import Callable

from ..assumptions import FIRST_STEP_COHERENCE_RATIOS, GAUSSIAN_COORDINATES
from .._scalar import exact_ratio, finite_real, integer_count
from .core import PROBABILITY, Bounds, Claim, _computed, claim_exports

AREA = "StepConstants"
LEAN_IMPORTS: tuple[str, ...] = ("Mathlib.Probability.Distributions.Gaussian.Real", "TensorEngine.Ops.Attention",
                                 "TensorEngine.Proofs.AdamPositions.General")
LEAN_OPENS = ("MeasureTheory", "ProbabilityTheory")

_NS_COEFFICIENTS = (("ns_a", Fraction(34445, 10000)), ("ns_b", Fraction(-47750, 10000)), ("ns_c", Fraction(20315, 10000)))
# The enclosure of p^5(1) proved in `step_first_order_gain`.
NS_FIVE_STEPS_ENCLOSURE = (Fraction(69643, 100000), Fraction(69644, 100000))


@dataclass(frozen=True)
class Exact:
    """An exact real constant that is not rational: its Lean term and its double-precision value. One object feeds the
    generated Lean statement (`ConstClaim.lean`) and the engine (`ConstClaim.value`), so they cannot diverge."""
    lean: str
    value: float


@dataclass(frozen=True)
class ConstClaim(Claim):
    """A `Claim` that also holds irrational constants (``exact``), filled into its Lean text as ``{k_<name>}`` and read
    by the engine with `value`, and optionally the identity as a function (``formula``) that the engine evaluates."""
    exact: tuple[tuple[str, Exact], ...] = ()
    formula: Callable | None = None

    def value(self, name: str):
        known = dict(self.exact)
        if name not in known:
            return super().value(name)
        _computed(self)
        self._read_rests()
        return known[name].value

    def _fill(self, template: str) -> str:
        for name, constant in self.exact:
            template = template.replace("{k_" + name + "}", f"({constant.lean})")
        return super()._fill(template)


SIGN_MEAN = Exact("Real.sqrt (2 / Real.pi)", math.sqrt(2 / math.pi))

_USED_BY_SIDE = "tensor_engine.step_constants (the first-step gains and function-space step of every transform)"

STEP_GAUSSIAN_ATOMS = ConstClaim(
    name="step_gaussian_atoms",
    bounds=Bounds.EXACT,    # v != 0: the constant is read at v = 1
    rests=(GAUSSIAN_COORDINATES,),
    used_by=_USED_BY_SIDE + ": the sign step's constant E|Z| = sqrt(2/pi)",
    statement=("The Gaussian atoms of a first step. For S ~ N(0, v) (v > 0, `gaussianReal 0 v`): E|S| = sqrt(2/pi) sqrt(v) "
               "(the constant of a sign step: the first-order gain of sign descent on a Gaussian gradient entry of variance v), "
               "E S^2 = v, E[S sign S] = E|S|, and sign(S)^2 = 1 almost surely (a Gaussian has no atom at 0), so a sign "
               "step has mean square exactly 1. The constant is the single object `SIGN_MEAN` of this module: the Lean text "
               "and the engine's value come from it."),
    terms=(),
    exact=(("sign_mean", SIGN_MEAN),),
    lean_identity="""
(∀ v : NNReal, ∀ (hp_gaussian_coordinates : v ≠ 0), ∫ z, |z| ∂(gaussianReal 0 v) = {k_sign_mean} * Real.sqrt v) ∧
(∀ v : NNReal, ∫ z, z ^ 2 ∂(gaussianReal 0 v) = (v : ℝ)) ∧
(∀ v : NNReal, ∀ (hp_gaussian_coordinates : v ≠ 0), ∫ z, z * Real.sign z ∂(gaussianReal 0 v) = {k_sign_mean} * Real.sqrt v) ∧
(∀ v : NNReal, ∀ (hp_gaussian_coordinates : v ≠ 0), ∀ᵐ z ∂(gaussianReal 0 v), Real.sign z ^ 2 = 1)
""",
)

STEP_FIRST_ORDER_GAIN = ConstClaim(
    name="step_first_order_gain",
    used_by=_USED_BY_SIDE + ": `Identity`, `Elementwise` and `Orthogonal` `first_step` (the gain <G, T(G)> and the step size ||T(G)||_F)",
    statement=("The first-order gain <G, T(G)> and the step's Frobenius norm ||T(G)||_F of each transform for a rank-one "
               "gradient G_ij = k delta_i x_j (one use: the backward signal delta of the weight's m outputs times its n inputs), "
               "exactly, for every delta, x, k. By `first_step_descent` the loss changes by -eta <G, T(G)> to first order, so "
               "this is the first-order loss decrease per unit lr, i.e. the part of the function-space step along the loss "
               "gradient (the incoherent part of the step is not in it). One use only: a weight used at K positions has a "
               "gradient of rank up to K, which this statement does not cover (the sign gain of such a sum is "
               "`step_gain_gaussian`'s expectation; Muon's is not proved). (1) SGD: T(G) = G, <G, G> = k^2 ||delta||_2^2 "
               "||x||_2^2. (2) Sign (Adam at eps = 0, Lion): <G, sign G> = |k| ||delta||_1 ||x||_1 (sign(k delta_i x_j) = "
               "sign(k) sign(delta_i) sign(x_j)), and ||sign G||_F^2 = (number of nonzero delta_i) (number of nonzero x_j) for k != 0 (0 for k = 0). "
               "(3) Muon, `steps` Newton-Schulz iterations at damping eps: G has the one singular value "
               "s = |k| ||delta||_2 ||x||_2 (G = 0 gives 0 = 0), the step is p^steps(t) times the rank-one unit matrix with t = s / (s + eps), so "
               "<G, NS(G)> = s p^steps(t) and ||NS(G)||_F^2 = p^steps(t)^2 (p(t) = a t + b t^3 + c t^5, "
               "`newton_schulz_spectral`). At eps = 0, t = 1 and p^5(1) lies in [0.69643, 0.69644]: Muon's rank-one step has "
               "Frobenius norm 0.6964 (not 1: the quintic does not converge to the polar factor) and gain 0.6964 ||G||_F. The enclosure is "
               "proved by exact rational arithmetic. (Muon's momentum at step 1 only rescales G by 1 + mu, which the "
               "normalisation removes at eps = 0.)"),
    terms=(),
    bounds=Bounds.EXACT,
    lean_identity="""
(∀ (m n : ℕ) (k : ℝ) (δ : Fin m → ℝ) (x : Fin n → ℝ),
  (∑ i, ∑ j, (k * (δ i * x j)) * (k * (δ i * x j)) = k ^ 2 * (∑ i, δ i ^ 2) * ∑ j, x j ^ 2) ∧
  (∑ i, ∑ j, (k * (δ i * x j)) * Real.sign (k * (δ i * x j)) = |k| * (∑ i, |δ i|) * ∑ j, |x j|) ∧
  ∑ i, ∑ j, Real.sign (k * (δ i * x j)) ^ 2
      = (if k = 0 then (0 : ℝ) else 1)
        * ((∑ i, if δ i = 0 then (0 : ℝ) else 1) * ∑ j, if x j = 0 then (0 : ℝ) else 1)) ∧
(∀ (m n steps : ℕ) (eps k : ℝ) (δ : Fin m → ℝ) (x : Fin n → ℝ),
    (∑ i, ∑ j, (k * (δ i * x j)) * Ops.orthogonalise steps eps (fun i j => k * (δ i * x j)) i j
        = (|k| * Real.sqrt (∑ i, δ i ^ 2) * Real.sqrt (∑ j, x j ^ 2))
          * (fun t : ℝ => 3.4445 * t + -4.7750 * t ^ 3 + 2.0315 * t ^ 5)^[steps]
              ((|k| * Real.sqrt (∑ i, δ i ^ 2) * Real.sqrt (∑ j, x j ^ 2))
                / ((|k| * Real.sqrt (∑ i, δ i ^ 2) * Real.sqrt (∑ j, x j ^ 2)) + eps))) ∧
    (∑ i, ∑ j, (Ops.orthogonalise steps eps (fun i j => k * (δ i * x j)) i j) ^ 2
        = ((fun t : ℝ => 3.4445 * t + -4.7750 * t ^ 3 + 2.0315 * t ^ 5)^[steps]
              ((|k| * Real.sqrt (∑ i, δ i ^ 2) * Real.sqrt (∑ j, x j ^ 2))
                / ((|k| * Real.sqrt (∑ i, δ i ^ 2) * Real.sqrt (∑ j, x j ^ 2)) + eps))) ^ 2)) ∧
(({k_ns_lo} : ℝ) ≤ (fun t : ℝ => 3.4445 * t + -4.7750 * t ^ 3 + 2.0315 * t ^ 5)^[5] 1 ∧
  (fun t : ℝ => 3.4445 * t + -4.7750 * t ^ 3 + 2.0315 * t ^ 5)^[5] 1 ≤ {k_ns_hi})
""",
    constants=(*_NS_COEFFICIENTS, ("ns_lo", NS_FIVE_STEPS_ENCLOSURE[0]), ("ns_hi", NS_FIVE_STEPS_ENCLOSURE[1])),
)

STEP_GAIN_GAUSSIAN = ConstClaim(
    name="step_gain_gaussian",
    used_by=_USED_BY_SIDE + ": the expected gain of a weight used at K positions (`Elementwise.first_step`, `Identity.first_step`)",
    statement=("Expected first-order gains for Gaussian backward signals and the forward values as given. A weight (m outputs, n "
               "inputs, fused multiplier k) used at K positions u has the summed gradient G_ij = k Sum_u delta_ui x_uj. Model: "
               "delta_ui = sigma Z_iu with Z_i = (Z_iu)_u standard Gaussian noise (the K positions' backward signals at output i "
               "independent N(0, sigma^2): positions are independent uses of equal strength), the forward values x_uj fixed "
               "(the batch's actual values, or one-hot for a lookup). Then, exactly, for every m, K, n, x: (1) G_ij is a "
               "linear functional of Z_i, so E|G_ij| = sqrt(2/pi) |k| sigma ||x_.j||_2, with ||x_.j||_2^2 = X_j = Sum_u x_uj^2 "
               "the column energy (a dense input: K times its mean square; a one-hot lookup: the number of uses of that "
               "row); (2) E G_ij^2 = k^2 sigma^2 X_j; (3) E ||G||_1 = m sqrt(2/pi) |k| sigma Sum_j sqrt(X_j) = the sign step's "
               "expected gain (`step_first_order_gain`: <G, sign G> = ||G||_1); (4) E ||G||_F^2 = m k^2 sigma^2 Sum_j X_j = SGD's. "
               "So the sign step's gain grows like the square root of the column energy and SGD's like the energy itself: with K "
               "positions the sign gain is sqrt(K) (not K) times the one-use value, and a lookup table's sign gain is "
               "sum over rows of sqrt(uses of the row). Approximations of the use in a network (not of this identity): the "
               "backward signals of different positions are independent Gaussians, independent of the forward values. Measured "
               "departures (findings, 2026-10-04, T11): the signals of positions that share a token, or a mean direction through "
               "attention's averaging, are correlated, which raises the gain of the norm gains and biases (up to 2.7x at "
               "width 64, 1.4x at 256)."),
    terms=(),
    exact=(("sign_mean", SIGN_MEAN),),
    lean_identity=PROBABILITY + """
  (m K n : ℕ) (k σ : ℝ) (Z : Fin m → Fin K → Ω → ℝ) (x : Fin K → Fin n → ℝ),
  ∀ (hp_gaussian_coordinates : ∀ i, AdamPositions.StdNoise (Z i)),
  (∀ (i : Fin m) (j : Fin n), ∫ ω, |k * ∑ u, (σ * Z i u ω) * x u j|
      = |k| * |σ| * {k_sign_mean} * Real.sqrt (∑ u, x u j ^ 2)) ∧
  (∀ (i : Fin m) (j : Fin n), ∫ ω, (k * ∑ u, (σ * Z i u ω) * x u j) ^ 2 = k ^ 2 * σ ^ 2 * ∑ u, x u j ^ 2) ∧
  (∫ ω, ∑ i, ∑ j, |k * ∑ u, (σ * Z i u ω) * x u j|
      = m * (|k| * |σ| * {k_sign_mean}) * ∑ j, Real.sqrt (∑ u, x u j ^ 2)) ∧
  (∫ ω, ∑ i, ∑ j, (k * ∑ u, (σ * Z i u ω) * x u j) ^ 2 = m * (k ^ 2 * σ ^ 2) * ∑ j, ∑ u, x u j ^ 2)
""",
    rests=(GAUSSIAN_COORDINATES,),
)

STEP_FUNCTION_SPACE_SIGN = ConstClaim(
    name="step_function_space_sign",
    used_by=(_USED_BY_SIDE + ": the aligned and incoherent parts of a sign step's function-space change; the check that the first-order "
             "gain is the whole aligned part"),
    statement=("The sign step from the logits' side. A weight's m outputs have Jacobian entries J_wi = sigma Z_iw to V logits "
               "(Z_i = (Z_iw)_w standard Gaussian noise, independent over the outputs i; sigma > 0: the Tensor Programs init of "
               "the backward map), the loss gradient on the logits is l in R^V with |l|^2 = Sum_w l_w^2 != 0, so the backward "
               "signal of output i is delta_i = Sum_w l_w J_wi, and a sign step moves the logit v by (the input side's factor c0 times) "
               "D_v = Sum_i J_vi sign(delta_i). Exactly, for every m, V: E D_v = m sqrt(2/pi) sigma l_v / |l| and "
               "E D_v^2 = m (m - 1) (2/pi) sigma^2 l_v^2 / |l|^2 + m sigma^2, so the step's function-space change is the aligned part "
               "m sqrt(2/pi) sigma l_v/|l| (a vector along l of norm m sqrt(2/pi) sigma, which is E||delta||_1 / |l|: "
               "the first-order gain over the loss gradient's norm) plus an independent incoherent part of variance "
               "m sigma^2 (1 - (2/pi) l_v^2/|l|^2) per logit that does not move the loss to first order. The aligned part "
               "dominates the incoherent one when m (2/pi) >> V (the logits are fewer than the outputs, in units of the "
               "step's coherence); at V = 256 and m = 128 the incoherent part is larger. This is `positions_sign_action` with "
               "the roles of the K positions and the logits exchanged (A = sigma I_V, g = l, q = v). Also Sum_v l_v E D_v = "
               "m sqrt(2/pi) sigma |l|, the aligned gain."),
    terms=(),
    exact=(("sign_mean", SIGN_MEAN),),
    lean_identity=PROBABILITY + """
  (m V : ℕ) (σ : ℝ) (l : Fin V → ℝ) (Z : Fin m → Fin V → Ω → ℝ) (v : Fin V),
  ∀ (hp_gaussian_coordinates : 0 < σ), ∑ w, l w ^ 2 ≠ 0 →
  ∀ (hp_gaussian_coordinates : ∀ i, AdamPositions.StdNoise (Z i)), ∀ (hp_gaussian_coordinates : iIndepFun (fun i ω w => Z i w ω) volume),
  (∫ ω, ∑ i, (σ * Z i v ω) * Real.sign (∑ w, l w * (σ * Z i w ω))
      = m * ({k_sign_mean} * σ * l v / Real.sqrt (∑ w, l w ^ 2))) ∧
  (∫ ω, (∑ i, (σ * Z i v ω) * Real.sign (∑ w, l w * (σ * Z i w ω))) ^ 2
      = m * (m - 1) * ((2 / Real.pi) * σ ^ 2 * l v ^ 2 / ∑ w, l w ^ 2) + m * σ ^ 2) ∧
  (∑ w, l w * (m * ({k_sign_mean} * σ * l w / Real.sqrt (∑ w', l w' ^ 2)))
      = m * ({k_sign_mean} * σ * Real.sqrt (∑ w, l w ^ 2)))
""",
    rests=(GAUSSIAN_COORDINATES,),
)

STEP_NORM_MEAN = ConstClaim(
    name="step_norm_mean",
    used_by=_USED_BY_SIDE + ": the expected input norm of a weight used at K positions with Gaussian inputs",
    statement=("The mean of the Euclidean norm of K iid N(0, sigma^2) inputs, which a sign step's gain on a dense layer reads "
               "(`step_gain_gaussian` with random x): exactly E||x|| = |sigma| sqrt(2) Gamma((K+1)/2) / Gamma(K/2) (the chi mean; "
               "sqrt(2/pi) |sigma| at K = 1, |sigma| sqrt(K) (1 - 1/(4K) + ...) at large K). Proof: the joint law has the product "
               "density (2 pi)^(-K/2) exp(-||x||^2/2) against Lebesgue measure; in polar coordinates (Mathlib's "
               "`integral_fun_norm_addHaar`) the mean of h(||x||) is a constant C times the radial integral of y^(K-1) h(y) "
               "exp(-y^2/2); C is fixed by total mass 1 (h = 1), and the two radial integrals are Gamma integrals "
               "(int_0^inf y^s exp(-y^2/2) dy = 2^((s-1)/2) Gamma((s+1)/2)), whose ratio is the stated constant. Two elementary "
               "consequences are kept as their own conjuncts, proved earlier by other routes: the upper bound |sigma| sqrt(K) "
               "(Jensen with E||x||^2 = K sigma^2) and the lower bound |sigma| K / sqrt(K + 2) (pointwise Y >= (3c/2) Y^2 - "
               "(c^3/2) Y^4 against E||x||^4 = K (K + 2) sigma^4, the Gaussian fourth moment by Stein's identity); the exact value "
               "lies between them (for K = 8: [0.894, 1] sigma sqrt(K), the chi mean 0.969). The engine's `chi_mean` is the "
               "exact formula, so its constant carries no interval."),
    terms=(),
    exact=(("sign_mean", SIGN_MEAN),),
    lean_identity=PROBABILITY + """
  (K : ℕ) (σ : ℝ) (Z : Fin K → Ω → ℝ), ∀ (hp_gaussian_coordinates : AdamPositions.StdNoise Z),
  (∫ ω, Real.sqrt (∑ u, (σ * Z u ω) ^ 2) ≤ |σ| * Real.sqrt K) ∧
  (|σ| * K / Real.sqrt (K + 2) ≤ ∫ ω, Real.sqrt (∑ u, (σ * Z u ω) ^ 2)) ∧
  (∀ (hd_case_split : K = 1), ∀ (hp_gaussian_coordinates : σ ≠ 0), ∫ ω, Real.sqrt (∑ u, (σ * Z u ω) ^ 2) = |σ| * {k_sign_mean}) ∧
  (∀ (hr_at_least_one_term : 0 < K), ∫ ω, Real.sqrt (∑ u, (σ * Z u ω) ^ 2) =
    |σ| * (Real.sqrt 2 * Real.Gamma (((K : ℝ) + 1) / 2) / Real.Gamma ((K : ℝ) / 2)))
""",
    rests=(GAUSSIAN_COORDINATES,),
)

def softmax_backward_energies(p):  # boundary: float — numeric step constants
    """E dS_k^2 / sigma^2 = p_k^2 (1 - 2 p_k + Sum_j p_j^2) per entry k of the last axis: the claim's identity (on an
    array or a `softmax_moments.KeyPoly`)."""
    return p ** 2 * (1.0 - 2.0 * p + (p ** 2).sum(axis=-1, keepdims=True))


def softmax_row_backward_energy(p):
    """Sum_k E dS_k^2 / sigma^2 along the last axis: the claim's row energy."""
    return softmax_backward_energies(p).sum(axis=-1)


SOFTMAX_BACKWARD_SECOND_MOMENT = ConstClaim(
    name="softmax_backward_second_moment",
    used_by=_USED_BY_SIDE + ": the backward constant of softmax attention (the score gradient of uncorrelated weight gradients)",
    statement=("The softmax backward map as executed (`Ops.causalSoftmaxBackRow`: dS_k = P_k (dP_k - Sum_j P_j dP_j) on the "
               "q + 1 unmasked keys of row q, for any scores s) applied to weight gradients dP_k that are pairwise uncorrelated with "
               "second moment sigma^2 (attention's dP_qk = <dO_q, v_k> at init: independent values): exactly "
               "E dS_k^2 = sigma^2 P_k^2 (1 - 2 P_k + Sum_j P_j^2) (the masked keys have P = 0, so the sum "
               "runs over the unmasked ones and a masked key's gradient is 0). Summed over the row: "
               "Sum_k E dS_k^2 = sigma^2 Sum_k P_k^2 (1 - 2 P_k + S) with S = Sum_j P_j^2; at uniform weights P = 1/K it is "
               "sigma^2 (K - 1) / K^2, matching `softmax_derivative` (Sum_k dS_k^2 = (Sum dP^2 - (Sum dP)^2 / K) / K^2) in "
               "expectation. The identity takes P as fixed (deterministic): the weights' dependence on the "
               "scores, which the engine averages over the assumed score law by quadrature, is not part of it."),
    terms=(),
    formula=softmax_row_backward_energy,
    lean_identity=PROBABILITY + """
  (T : ℕ) (q : Fin T) (s : Fin T → ℝ) (σ : ℝ) (dP : Fin T → Ω → ℝ),
  ∀ (hr_memlp_two : ∀ k, MemLp (dP k) 2 volume),
  (∀ k k', k ≠ k' → ∫ ω, dP k ω * dP k' ω = 0) →
  (∀ k, ∫ ω, (dP k ω) ^ 2 = σ ^ 2) →
  ∀ k, ∫ ω, (Ops.causalSoftmaxBackRow q s (fun k' => dP k' ω) k) ^ 2
    = σ ^ 2 * (Ops.causalSoftmaxRow q s k) ^ 2 *
        (1 - 2 * Ops.causalSoftmaxRow q s k + ∑ j, (Ops.causalSoftmaxRow q s j) ^ 2)
""",
)

SINK_SOFTMAX_BACKWARD_SECOND_MOMENT = ConstClaim(
    name="sink_softmax_backward_second_moment",
    used_by=_USED_BY_SIDE + ": the backward constant of sink attention (part 1: the score gradient of uncorrelated weight gradients; part 2, the sink logit's, is generalised to correlated values by `sink_moments`, checked against it in tests)",
    statement=("The sink softmax backward map as executed (`Ops.causalSinkBackRow` / `Ops.causalSinkBackSink`, row q of "
               "`sink_softmax`: softmax over the q + 1 unmasked keys and a sink slot of logit b, the slot's weight "
               "dropped, so its incoming gradient is 0; P = `Ops.causalSinkRow`, P_sink = `Ops.causalSinkWeight`) "
               "applied to weight gradients dP_k that are pairwise uncorrelated with second moment sigma^2. (1) The "
               "scores' gradient dS_k = P_k (dP_k - Sum_j P_j dP_j) has E dS_k^2 = sigma^2 P_k^2 (1 - 2 P_k + Sum_j "
               "P_j^2), `softmax_backward_second_moment`'s form at weights summing to 1 - P_sink. (2) The sink logit's "
               "gradient db = -P_sink Sum_j P_j dP_j has E db^2 = sigma^2 P_sink^2 Sum_j P_j^2. The weights are fixed "
               "(deterministic): the engine averages them over the assumed score law by quadrature. No mean-zero "
               "hypothesis: the identities are second moments of linear maps of the gradients."),
    terms=(),
    formula=softmax_row_backward_energy,
    lean_identity=PROBABILITY + """
  (T : ℕ) (q : Fin T) (s : Fin T → ℝ) (b σ : ℝ) (dP : Fin T → Ω → ℝ),
  ∀ (hr_memlp_two : ∀ k, MemLp (dP k) 2 volume),
  (∀ k k', k ≠ k' → ∫ ω, dP k ω * dP k' ω = 0) →
  (∀ k, ∫ ω, (dP k ω) ^ 2 = σ ^ 2) →
  (∀ k, ∫ ω, (Ops.causalSinkBackRow q s b (fun k' => dP k' ω) k) ^ 2
    = σ ^ 2 * (Ops.causalSinkRow q s b k) ^ 2 *
        (1 - 2 * Ops.causalSinkRow q s b k + ∑ j, (Ops.causalSinkRow q s b j) ^ 2)) ∧
  ∫ ω, (Ops.causalSinkBackSink q s b (fun k' => dP k' ω)) ^ 2
    = σ ^ 2 * (Ops.causalSinkWeight q s b) ^ 2 * ∑ j, (Ops.causalSinkRow q s b j) ^ 2
""",
)

def weighted_sum_fourth_moment(c2, c4, kappa):
    """E (Sum_k c_k v_k)^4 from Sum c^2 and Sum c^4 for independent zero-mean unit v of fourth moment ``kappa``."""
    return 3 * c2 ** 2 + (kappa - 3) * c4


WEIGHTED_SUM_FOURTH_MOMENT = ConstClaim(
    name="weighted_sum_fourth_moment",
    used_by=_USED_BY_SIDE + ": the kurtoses of a pool's output and gradients (`pool._slot_kurtoses`)",
    statement=("For independent zero-mean v_k of second moment 1 and fourth moment kappa and fixed weights c (a pool's "
               "softmax weights p for its output, p_s (e_s - p) for its logits' gradient): E (Sum_k c_k v_k)^4 = "
               "3 (Sum_k c_k^2)^2 + (kappa - 3) Sum_k c_k^4, the fourth moment of an independent sum "
               "(`SignStein.sum_fourth`). The weights' law, averaged by the classical Gamma/Laplace identity (DLMF 5.2.1, not formalised) "
               "(`softmax_moments`), is not part of it."),
    terms=(),
    formula=weighted_sum_fourth_moment,
    lean_identity=PROBABILITY + """
  (n : ℕ) (v : Fin n → Ω → ℝ) (c : Fin n → ℝ) (κ : ℝ),
  iIndepFun v → ∀ (hr_memlp_four : ∀ k, MemLp (v k) 4 volume), (∀ k, ∫ ω, v k ω = 0) → (∀ k, ∫ ω, v k ω ^ 2 = 1) →
  (∀ k, ∫ ω, v k ω ^ 4 = κ) →
  ∫ ω, (∑ k, c k * v k ω) ^ 4 = 3 * (∑ k, c k ^ 2) ^ 2 + (κ - 3) * ∑ k, c k ^ 4
""",
)


def shared_energy_factor(shared: float, share: float) -> float:  # boundary: float — numeric step constant
    """The coherent function-space energy of a step over its aligned energy: 1 + share^2 (R - 1), R = K tr((S M)^2) / tr(S M)^2
    (`use_kernels.Coherence.shared`) and ``share`` the correlation of two uses' Jacobians to the logits (the claim's prose
    derives it from the covariance identity with the row sums independent and gamma^2 / w replaced by its mean)."""
    return 1.0 + share ** 2 * (shared - 1.0)


STEP_FUNCTION_SPACE_COHERENT = ConstClaim(
    name="step_function_space_coherent",
    used_by=_USED_BY_SIDE + ": the function-space energy of a step beyond its aligned part (`ParamStep.shared_factor`, `StepConstants.function_space`)",
    statement=("The change of a logit by a step of a weight with m rows used at K positions, exactly, in the positions model of "
               "`positions_sign_action` (T3). Row i has backward signals g_i (a vector over the K positions, any, with "
               "w_i = Var G_i != 0), the K positions' inputs at coordinate j are linear images of independent standard Gaussians "
               "(covariance S = A A^T across positions, coordinates independent), the Jacobian entries J_i from the row's output "
               "to a logit are any reals, and s is the step function (|s| <= 1: the sign, Adam's damped first step). The change of "
               "the logit at position q is Sum_j Sum_i J_i x_qj s(G_ij). (1) Its second moment is EXACTLY "
               "n (n - 1) (Sum_i J_i mu_i)^2 + Sum_j E (term_j)^2 with mu_i = (gamma_i / w_i) coherentMean s w_i (for the sign "
               "sqrt(2/pi) gamma_i / sqrt(w_i), gamma_i = Sum_k g_ik S_qk): the sum over coordinates is a sum of independent "
               "terms (`sum_sq_indep`); the first part is the COHERENT energy (the rows' means add before they are squared), the "
               "second is nonnegative, so the second moment is at least the coherent part, and each term is at most "
               "(Sum_i |J_i|)^2 S_qq. (2) For Jacobian entries W_k,vi (position k, logit v, row i) with covariance "
               "E W_k,vi W_k',wi' = sigma^2 rho_kk' [v = w, i = i'] (second moments only) and row signals g_ki = Sum_w W_k,wi l_kw "
               "of the loss gradient l, the Jacobian and the row's gamma are correlated: E W_q,vi gamma_qi = sigma^2 Sum_k S_qk rho_qk "
               "l_kv (linearity). Consequence used by the engine (stated as `first-step coherence ratios`, not a "
               "Lean theorem: the rows' Jacobian entries "
               "independent, gamma^2 / w replaced by its mean tr(S Gamma S) / sum(Gamma o S), loss gradients independent "
               "across positions): the coherent part of the logit change at q is kappa (l_q + Sum_k r_qk l_k) with "
               "r_qk = S_qk rho_qk, its energy over all positions is (aligned energy) (1 + (K - 1) r^2) with r^2 the mean "
               "square of the r_qk, and with the uses' correlations S (inputs) and M = the Gram matrix of the Jacobians "
               "(M_kk' = Sum_t J_tk^T J_tk', the backward correlation of an i.i.d. loss gradient) it is aligned energy x "
               "K tr((S M)^2) / tr(S M)^2. A Jacobian shared between uses with correlation q scales the shared part: "
               "1 + q^2 (R - 1). A readout (Jacobian = identity) has no cross-row coherence: its coherent energy is "
               "in the incoherent term. Approximations: Gaussian inputs, Gaussian Jacobian entries independent over rows "
               "and logits, the realised Gram matrix of the inputs random with variance (1 + S^2) / n "
               "(`use_kernels.finite_width`), one step."),
    terms=(),
    formula=shared_energy_factor,
    lean_identity=PROBABILITY + """
  {K R n m : ℕ} (A : Fin K → Fin R → ℝ) (q : Fin K) (J : Fin m → ℝ) (g : Fin m → Fin K → ℝ)
  (Z : Fin n → Fin R → Ω → ℝ), ∀ (hp_gaussian_coordinates : ∀ j, AdamPositions.StdNoise (Z j)),
  ∀ (hp_gaussian_coordinates : iIndepFun (fun j ω l => Z j l ω) volume), ∀ (hp_gaussian_coordinates : ∀ i, AdamPositions.posVar A (g i) ≠ 0),
  (∀ s : ℝ → ℝ, Measurable s → (∀ x, |s x| ≤ 1) →
    (∫ ω, (∑ j, ∑ i, J i * (AdamPositions.lin (A q) (Z j) ω * s (∑ k, g i k * AdamPositions.lin (A k) (Z j) ω))) ^ 2
      = n * (n - 1) * (∑ i, J i * ((AdamPositions.posGamma A (g i) q / AdamPositions.posVar A (g i))
            * AdamPositions.coherentMean s (AdamPositions.posVar A (g i)))) ^ 2
        + ∑ j, ∫ ω, (∑ i, J i * (AdamPositions.lin (A q) (Z j) ω * s (∑ k, g i k * AdamPositions.lin (A k) (Z j) ω))) ^ 2) ∧
    (n * (n - 1) * (∑ i, J i * ((AdamPositions.posGamma A (g i) q / AdamPositions.posVar A (g i))
            * AdamPositions.coherentMean s (AdamPositions.posVar A (g i)))) ^ 2
      ≤ ∫ ω, (∑ j, ∑ i, J i * (AdamPositions.lin (A q) (Z j) ω * s (∑ k, g i k * AdamPositions.lin (A k) (Z j) ω))) ^ 2) ∧
    (∀ j, ∫ ω, (∑ i, J i * (AdamPositions.lin (A q) (Z j) ω * s (∑ k, g i k * AdamPositions.lin (A k) (Z j) ω))) ^ 2
      ≤ (∑ i, |J i|) ^ 2 * ∑ l, A q l * A q l)) ∧
  (∀ {V : ℕ} (W : Fin K → Fin V → Fin m → Ω → ℝ), ∀ (hr_memlp_two : ∀ k v i, MemLp (W k v i) 2 volume),
    ∀ (σ2 : ℝ) (ρ : Fin K → Fin K → ℝ) (S : Fin K → Fin K → ℝ) (l : Fin K → Fin V → ℝ),
    (∀ k k' v w i i', ∫ ω, W k v i ω * W k' w i' ω = if v = w ∧ i = i' then σ2 * ρ k k' else 0) →
    ∀ (v : Fin V) (i : Fin m),
      ∫ ω, W q v i ω * ∑ k, S q k * ∑ w, W k w i ω * l k w = σ2 * ∑ k, S q k * ρ q k * l k v)
""",
    rests=(FIRST_STEP_COHERENCE_RATIOS, GAUSSIAN_COORDINATES),
)

def wishart_inv_width(w: float, fan_in: float) -> float:  # boundary: float — numeric step constant
    """The Jacobian anisotropy after one more independent Gaussian map of fan-in n: the claim's identity gives
    V tr(H'^2) / tr(H')^2 = (1 + 1/n) V tr(H^2) / tr(H)^2 + V / n, i.e. with V tr(H^2) / tr(H)^2 = 1 + (V + 1) w,
    w' = w (1 + 1/n) + 1/n (exactly, as a ratio of the expectations)."""
    return w * (1.0 + 1.0 / fan_in) + 1.0 / fan_in


def _quintic(a, b, c, x):
    return a * x + b * x ** 3 + c * x ** 5


def _quintic_recurrence(a, b, c, u, v, divided, companion):
    """Yield the paired updates, leaving the final companion unevaluated."""
    local = a + b * (u ** 2 + v ** 2) + c * (u ** 4 + u ** 2 * v ** 2 + v ** 4)
    cross = u * v * (b + c * (u ** 2 + v ** 2))
    yield local * divided + cross * companion
    yield local * companion + cross * divided


_DIVIDED_START, _COMPANION_START = 1, 0


def quintic_divided_difference(constants, *, steps: int, s: float, t: float) -> float:  # boundary: float — numeric step constant
    """Evaluate the claim's recurrence, including the repeated-input limits."""
    try:
        steps = integer_count(steps, minimum=0)
    except (TypeError, ValueError) as exc:
        raise ValueError("quintic_divided_difference requires a nonnegative integer step count") from exc
    try:
        a, b, c = (float(finite_real(constants[name])) for name in ("ns_a", "ns_b", "ns_c"))
        s, t = map(finite_real, (s, t))
        exact_s, exact_t = exact_ratio(s), exact_ratio(t)
    except (AttributeError, TypeError, ValueError, OverflowError) as exc:
        raise ValueError("quintic_divided_difference requires finite real inputs and exact ratios for s and t") from exc
    if exact_s and exact_s == -exact_t:
        raise ValueError("quintic_divided_difference is undefined for opposite inputs")
    divided, companion = float(_DIVIDED_START), float(_COMPANION_START)
    try:
        for step in range(steps):
            recurrence = _quintic_recurrence(a, b, c, s, t, divided, companion)
            divided = next(recurrence)
            if step == steps - 1:
                break
            companion = next(recurrence)
            s = _quintic(a, b, c, s)
            t = _quintic(a, b, c, t)
        finite = math.isfinite(divided)
    except (OverflowError, FloatingPointError) as exc:
        raise ValueError("quintic_divided_difference requires a finite result") from exc
    if not finite:
        raise ValueError("quintic_divided_difference requires a finite result")
    return divided


@dataclass(frozen=True)
class _LeanTerm:
    """Render the recurrence's arithmetic with Lean's operator precedence."""

    text: str
    precedence: int = 4

    def _at(self, precedence: int) -> str:
        return self.text if self.precedence >= precedence else f"({self.text})"

    def __add__(self, other: _LeanTerm) -> _LeanTerm:
        return _LeanTerm(f"{self._at(1)} + {other._at(2)}", 1)

    def __mul__(self, other: _LeanTerm) -> _LeanTerm:
        return _LeanTerm(f"{self._at(2)} * {other._at(3)}", 2)

    def __pow__(self, exponent: int) -> _LeanTerm:
        return _LeanTerm(f"{self._at(4)} ^ {exponent}", 3)


def _quintic_lean() -> tuple[str, str, str]:
    a, b, c, x, u, v, d, e = map(_LeanTerm, ("a", "b", "c", "x", "p^[k] s", "p^[k] t", "D k s t", "C k s t"))
    divided, companion = _quintic_recurrence(a, b, c, u, v, d, e)
    return _quintic(a, b, c, x).text, divided.text, companion.text


_POLYNOMIAL, _DIVIDED_NEXT, _COMPANION_NEXT = _quintic_lean()

QUINTIC_DIVIDED_DIFFERENCE = ConstClaim(
    name="quintic_divided_difference",
    used_by=(_USED_BY_SIDE + ": `ns_divided_difference`, the composed Newton--Schulz quintic's scalar divided "
                             "difference"),
    statement=("The scalar divided difference of the composed Newton--Schulz quintic, as executed. For p(x) = a x + "
               "b x^3 + c x^5 "
               "and P = p^k, D = (t P(t) - s P(s)) / (t^2 - s^2) and its companion C = (s P(t) - t P(s)) / (t^2 - "
               "s^2) "
               "obey the odd-map chain rule D' = L D + M C, C' = L C + M D with L = a + b (u^2 + v^2) + c (u^4 + u^2 "
               "v^2 + v^4), "
               "M = u v (b + c (u^2 + v^2)) at (u, v) = (P(s), P(t)), from D_0 = 1, C_0 = 0 (the polynomial identity "
               "(t^2 - s^2) D_k = t P(t) - s P(s), (t^2 - s^2) C_k = s P(t) - t P(s) for all s, t). Hence for s != "
               "+-t "
               "the quotients; for s = t != 0 D = (P(s) + s P'(s)) / (2 s), C = (s P'(s) - P(s)) / (2 s); at 0, D = "
               "P'(0) = a^k, "
               "C = 0. The last conjunct identifies `Updates.nsPoly` with the coefficients read by "
               "the divided difference. "
               "The matrix derivative (Daleckii--Krein) and Stein bridge remain open (stated as `first-step "
               "coherence ratios`)."),
    terms=(),
    constants=_NS_COEFFICIENTS,
    evaluator=quintic_divided_difference,
    bounds=Bounds.EXACT,
    lean_identity=f"""
(∀ (a b c : ℝ) (p : ℝ → ℝ), ∀ (hd_quintic_iteration : ∀ x, p x = {_POLYNOMIAL}),
  ∀ (D C : ℕ → ℝ → ℝ → ℝ), ∀ (hd_quintic_iteration : ∀ s t, D 0 s t = {_DIVIDED_START} ∧ C 0 s t = {_COMPANION_START}),
  ∀ (hd_quintic_iteration : ∀ k s t, D (k + 1) s t = {_DIVIDED_NEXT} ∧
    C (k + 1) s t = {_COMPANION_NEXT}),
  ∀ k, (∀ s t, ∀ (hd_divided_difference_domain : s ≠ t), ∀ (hd_divided_difference_domain : s ≠ -t),
      D k s t = (t * p^[k] t - s * p^[k] s) / (t ^ 2 - s ^ 2) ∧
      C k s t = (s * p^[k] t - t * p^[k] s) / (t ^ 2 - s ^ 2)) ∧
    (∀ s, ∀ (hd_divided_difference_domain : s ≠ 0), D k s s = (p^[k] s + s * deriv (p^[k]) s) / (2 * s) ∧
      C k s s = (s * deriv (p^[k]) s - p^[k] s) / (2 * s)) ∧
    (D k 0 0 = a ^ k ∧ C k 0 0 = 0 ∧ deriv (p^[k]) 0 = a ^ k)) ∧
(∀ x : ℝ, Updates.nsPoly x = {{k_ns_a}} * x + {{k_ns_b}} * x ^ 3 + {{k_ns_c}} * x ^ 5)
""",
)


READOUT_COHERENCE = ConstClaim(
    name="readout_coherence",
    used_by=_USED_BY_SIDE + ": the anisotropy of the Jacobian to the logits (`step_constants.logit_moment`, `Stat.inv_width`), "
            "which multiplies the coherent part of a step's function-space change (`StepConstants.function_space`)",
    statement=("The second moments of a Gaussian random map composed after a fixed Jacobian. Let W be p x n with independent "
               "standard Gaussian entries (columns W_a, a < n, independent standard Gaussian vectors) and A a fixed symmetric "
               "p x p matrix (A = J^T J for the Jacobian J from the map's output to the logits). Then B = W^T A W has exactly "
               "E tr(B) = n tr(A) and E tr(B^2) = n (n + 1) tr(A^2) + n tr(A)^2 (the columns' quadratic forms: "
               "E (W_a^T A W_a)^2 = tr(A)^2 + 2 tr(A^2) for a Gaussian vector, E (W_a^T A W_b)^2 = tr(A^2) for two independent "
               "ones). Consequence used by the engine (ratio of expectations, stated as `first-step coherence "
               "ratios`, not a Lean theorem): the Gram matrix H' = J W W^T J^T "
               "of the composed Jacobian has V tr(H'^2) / tr(H')^2 = (1 + 1/n) V tr(H^2) / tr(H)^2 + V / n; starting from the "
               "logits (H = I: 1), a readout of fan-in d gives 1 + (V + 1) / d, and every further independent map of fan-in n "
               "adds (V + 1) / n up to the factor (1 + 1/n) (`wishart_inv_width`). The coherent part of a step's change of the "
               "logits is H l, not l, so its energy is the aligned energy times this moment: 1 + (V + 1) / d = 5 for a width-64 "
               "readout of 256 logits. Approximations: the maps independent of each other and Gaussian (the Tensor Programs "
               "init), elementwise derivative modulations between them not counted, paths that merge sharing their readout "
               "(their anisotropies averaged by energy, `step_constants._total`)."),
    terms=(),
    formula=wishart_inv_width,
    lean_identity=PROBABILITY + """
  {p n : ℕ} (W : Fin n → Fin p → Ω → ℝ), ∀ (hp_gaussian_coordinates : ∀ a, AdamPositions.StdNoise (W a)),
  ∀ (hp_gaussian_coordinates : iIndepFun (fun a ω i => W a i ω) volume),
  ∀ (A : Fin p → Fin p → ℝ), ∀ (hd_symmetric_gram : ∀ i j, A i j = A j i),
  (∫ ω, ∑ a, ∑ i, ∑ j, W a i ω * A i j * W a j ω = n * ∑ i, A i i) ∧
  (∫ ω, ∑ a, ∑ b, (∑ i, ∑ j, W a i ω * A i j * W b j ω) ^ 2
    = n * (n + 1) * ∑ i, ∑ j, A i j ^ 2 + n * (∑ i, A i i) ^ 2)
""",
    rests=(FIRST_STEP_COHERENCE_RATIOS, GAUSSIAN_COORDINATES),
)

CLAIMS = (STEP_GAUSSIAN_ATOMS, STEP_FIRST_ORDER_GAIN, STEP_GAIN_GAUSSIAN, STEP_FUNCTION_SPACE_SIGN, STEP_NORM_MEAN,
          SOFTMAX_BACKWARD_SECOND_MOMENT, SINK_SOFTMAX_BACKWARD_SECOND_MOMENT, WEIGHTED_SUM_FOURTH_MOMENT,
          STEP_FUNCTION_SPACE_COHERENT, READOUT_COHERENCE, QUINTIC_DIVIDED_DIFFERENCE)

# further Lean theorems whose axioms the tests check
EXTRA_THEOREMS: tuple[str, ...] = (
    "StepConstants.orthogonalise_rank_one",
    "StepConstants.orthogonalise_rank_one_ne_zero",
)

# the claims, exported by name from `tensor_engine.claims`
__all__ = claim_exports(globals())

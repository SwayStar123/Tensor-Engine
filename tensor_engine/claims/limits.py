"""L4: infinite-width limits (Tensor Programs style): Gaussian-process limit of an MLP at init.

Lean: statements generated into `formal/TensorEngine/Generated/Limits.lean`; proofs in
`formal/TensorEngine/Proofs/Limits.lean` (lemmas in `formal/TensorEngine/Proofs/Limits/`); the objects the
statements are about (the MLP at init built from the executed `Ops.linear`, its weight law, the kernel
recursion) in `formal/TensorEngine/Proofs/Limits/Defs.lean`.

These claims validate the composition of the per-layer forward rule (`linear_init_forward`) through depth:
they say why reading a hidden layer's mean square as a deterministic, width-independent scale is right at
init (concentration, and the limit is the kernel recursion). No rule computes from them; their exponent
reading is `linear_init_forward`'s coefficients (shared, not copied), composed.
"""
from __future__ import annotations

from . import linear as _linear
from .core import Bounds, Claim, claim_exports

AREA = "Limits"
# definitions the statements are about (the MLP at init, its weight law, the kernel recursion)
LEAN_IMPORTS: tuple[str, ...] = ("Mathlib.MeasureTheory.Measure.FiniteMeasurePi", "TensorEngine.OpsReal",
                                 "TensorEngine.Proofs.Limits.Defs")
LEAN_OPENS = ("MeasureTheory", "ProbabilityTheory")

MLP_LAYER_CONCENTRATION = Claim(
    name="mlp_layer_concentration",
    used_by=("validation of rules.forward (linear, random init) at finite width: the mean square of a layer's "
             "output concentrates around the value the rule reads (tests/test_claims_limits.py)"),
    statement=("One layer at finite width, exact. Weights: an m x d matrix W with iid N(0, 1) entries "
               "(`Limits.weightLaw`), executed as `Ops.linear (σ/√d) W a` (the init std σ/√d fused into the "
               "op's factor), input a in R^d FIXED (deterministic; in a network: conditionally on the previous "
               "layers, which are independent of W). Then (1) the outputs h_i are iid N(0, σ² ms(a)) (ms = "
               "`Ops.meanSquare`; the law of h is the product measure); (2) E ms(h) = σ² ms(a); (3) "
               "E[(ms(h) - σ² ms(a))²] = 2 (σ² ms(a))² / m exactly (uses E Z⁴ = 3 v²), so ms(h) -> σ² ms(a) in "
               "L² at rate 1/m. Needs m > 0 for (2), (3); d = 0 is allowed (then everything is 0). Gaussian "
               "weights are assumed (for other iid laws (3) gains a term (E W⁴ - 3) Σ a_j⁴ (σ²/d)² / m). "
               "No exponent reading (the mean is `linear_init_forward` summed over rows)."),
    terms=(),
    lean_identity="""
∀ (m d : ℕ) (σ : ℝ) (a : Fin d → ℝ) (hr_at_least_one_term : 0 < m),
  (Limits.weightLaw m d).map (fun W => Ops.linear (σ / Real.sqrt d) W a)
      = Measure.pi (fun _ : Fin m => gaussianReal 0 (σ ^ 2 * Ops.meanSquare d a).toNNReal) ∧
    ∫ W, Ops.meanSquare m (Ops.linear (σ / Real.sqrt d) W a) ∂(Limits.weightLaw m d)
      = σ ^ 2 * Ops.meanSquare d a ∧
    ∫ W, (Ops.meanSquare m (Ops.linear (σ / Real.sqrt d) W a) - σ ^ 2 * Ops.meanSquare d a) ^ 2
        ∂(Limits.weightLaw m d)
      = 2 * (σ ^ 2 * Ops.meanSquare d a) ^ 2 / m
""",
)

MLP_GAUSSIAN_PROCESS_LIMIT = Claim(
    name="mlp_gaussian_process_limit",
    bounds=Bounds.EXACT,
    used_by=("validation of rules.forward (linear, random init: `linear_init_forward`) composed over an MLP's "
             "hidden layers at init (tests/test_claims_limits.py: the engine's init activation exponents of "
             "tests/models.py mlp graphs; the numeric recursion check)"),
    statement=("Infinite-width (Gaussian-process) limit of an MLP at init, in probability, for a SINGLE input "
               "(the variance / diagonal kernel q_l; the cross-input covariance of two inputs is matrix reuse, not "
               "covered). Setting "
               "(`Limits.law`, `Limits.pre`): fixed input x in R^d0 (d0 FIXED as the width n -> infinity); layer "
               "l+1 computes h^(l+1) = `Ops.linear (σ/√fan_in) W^(l+1) a^l` with a^0 = x, a^l = φ(h^l) "
               "coordinatewise, fan_in = d0 for the first layer and n after, every hidden width n; the weight "
               "matrices are independent with iid N(0, 1) entries (a product measure over layers). Hypotheses on "
               "φ: continuous and polynomially bounded, |φ y| <= Cφ (1 + |y|^pφ) (covers relu, tanh, sigmoid, "
               "silu, gelu; NOT assumed Lipschitz). Then for every depth l and ε > 0: P(|ms(h^(l+1)) - q_l| >= ε) "
               "-> 0 as n -> infinity, where q_0 = σ² ms(x), q_(l+1) = σ² E φ(√(q_l) Z)², Z ~ N(0, 1) "
               "(`Limits.kernel`); more generally (1/n) Σ_i ψ(h^(l+1)_i) -> E ψ(√(q_l) Z) in probability for "
               "every continuous polynomially bounded ψ (the MLP case of the Tensor Programs master theorem, "
               "for test functions of one coordinate; no rate is stated, the proof gives O(1/n) + the previous "
               "layer's deviation probability). Gaussian weights are assumed (the proof uses that W a is exactly "
               "Gaussian given a), and no biases. Exponent reading: each layer is `linear_init_forward` "
               "(output exponent sigma + fan_in/2 + x + factor, the same coefficients); with the GP init "
               "(sigma + factor = -fan_in/2) the composed map leaves the exponent unchanged at every depth, i.e. "
               "hidden activations are Θ(1) (width-independent), provided the limit q_l is > 0; the last conjunct "
               "proves "
               "q_l > 0 at every depth when σ ≠ 0, ms(x) > 0 and φ is not identically zero."),
    terms=_linear.LINEAR_INIT_FORWARD.terms,
    lean_identity="""
∀ (d0 : ℕ) (x : Fin d0 → ℝ) (σ : ℝ) (φ : ℝ → ℝ) (Cφ : ℝ) (pφ : ℕ),
  Continuous φ → (∀ y, |φ y| ≤ Cφ * (1 + |y| ^ pφ)) →
  (∀ (l : ℕ) (ε : ℝ) (hd_probability_tolerance : 0 < ε),
    Filter.Tendsto (fun n => Limits.law d0 n (l + 1)
        {z | ε ≤ |Ops.meanSquare n (Limits.pre d0 n σ φ x l z) - Limits.kernel σ φ (Ops.meanSquare d0 x) l|})
      Filter.atTop (nhds 0) ∧
    ∀ (ψ : ℝ → ℝ) (C : ℝ) (p : ℕ), Continuous ψ → (∀ y, |ψ y| ≤ C * (1 + |y| ^ p)) →
      Filter.Tendsto (fun n => Limits.law d0 n (l + 1)
          {z | ε ≤ |(∑ i, ψ (Limits.pre d0 n σ φ x l z i)) / n
                    - Limits.gaussAvg ψ (Limits.kernel σ φ (Ops.meanSquare d0 x) l).toNNReal|})
        Filter.atTop (nhds 0)) ∧
  (σ ≠ 0 → 0 < Ops.meanSquare d0 x → (∃ y, φ y ≠ 0) → ∀ l, 0 < Limits.kernel σ φ (Ops.meanSquare d0 x) l)
""",
    lean_scaling="""
∀ (L : ℕ) (N f σe κ ξ : ℝ) (hd_scale_base : 0 < N), σe + κ = -(f / 2) →
  (N ^ (Nat.iterate (fun ξ' => {c0_sigma} * σe + {c0_fan_in} * f + {c0_x} * ξ' + {c0_factor} * κ) L ξ)) ^ 2
    = (N ^ ξ) ^ 2
""",
)

NETSOR_MASTER_THEOREM = Claim(
    name="netsor_master_theorem",
    used_by=("validation (tests/test_claims_limits.py): the Tensor Programs master theorem for NETSOR programs in "
             "which every matrix is used once: a single input (one position), untied, square hidden matrices, "
             "behind reading every hidden vector of such an init-time forward pass (skip connections, products of "
             "branches) as Θ(1) per coordinate. NOT covered: the same network on >= 2 inputs / positions (matrix "
             "reuse: the cross-input kernel; every transformer forward pass), tied weights, non-square input / "
             "readout layers, transposes"),
    statement=("Master theorem (Tensor Programs I) for NETSOR programs WITHOUT transposes in which EVERY MATRIX IS "
               "USED ONCE. Program (`Limits.gvars`, `Limits.progLaw`): instruction k multiplies a fresh n x n "
               "matrix W^k (iid N(0, 1) entries, independent across k; executed as `Ops.linear (σ_k/√n)`) by the "
               "vector x^k with coordinates x^k_j = φ_k(g^0_j, ..., g^(k-1)_j), a function of ALL previous G-vars "
               "(so skip connections, sums and products of branches are allowed; initial Gaussian vectors are "
               "φ_0 = constant), producing g^k = (σ_k/√n) W^k x^k. Hypotheses: every φ_k pseudo-Lipschitz, "
               "|φ(u) - φ(u')| <= L (1 + ‖u‖ + ‖u'‖)^p ‖u - u'‖ (sup norm; covers relu, tanh, sigmoid, silu, "
               "polynomials, products). Then for every k, every pseudo-Lipschitz test function ψ : R^k -> R and "
               "ε > 0: P(|(1/n) Σ_i ψ(g^0_i, ..., g^(k-1)_i) - E ψ(Z^0, ..., Z^(k-1))| >= ε) -> 0 as n -> infinity, "
               "where (Z^0, ..., Z^(k-1)) has the product law of INDEPENDENT N(0, v_m) (`Measure.pi`), "
               "v_m = σ_m² E φ_m(Z^0, ..., Z^(m-1))² (`Limits.progVar`: the first conjuncts state this recursion; "
               "internally the expectation is an iterated Gaussian integral, `Limits.gaussIter`, proved equal to "
               "the product-measure integral, `Limits.gaussIter_eq_integral`). Proof: apply the reuse theorem "
               "with distinct matrix indices. The nested and flat weight laws agree on executed rows, and the "
               "limit Cholesky factor is diagonal (`netsor_used_once_from_reuse`). NOT covered: "
               "reusing a matrix (W x and W y: correlated limits, and if y depends on W x the conditional law of "
               "W needs the projection correction of Gaussian conditioning), transposes (W and W^T, Tensor "
               "Programs II/III: backward passes), non-Gaussian weights; no rate is stated. No exponent reading."),
    terms=(),
    lean_identity="""
∀ (σ : ℕ → ℝ) (φ : (k : ℕ) → (Fin k → ℝ) → ℝ), (∀ k, ∃ (L : ℝ) (p : ℕ), Limits.PseudoLipschitz (φ k) L p) →
  (∀ (k : ℕ) (m : Fin k), Limits.progVar σ φ (k + 1) m.castSucc = Limits.progVar σ φ k m) ∧
  (∀ k : ℕ, (Limits.progVar σ φ (k + 1) (Fin.last k) : ℝ)
      = σ k ^ 2 * ∫ u, φ k u ^ 2 ∂(Measure.pi fun m => gaussianReal 0 (Limits.progVar σ φ k m))) ∧
  ∀ (k : ℕ) (ψ : (Fin k → ℝ) → ℝ) (L : ℝ) (p : ℕ), Limits.PseudoLipschitz ψ L p → ∀ (ε : ℝ) (hd_probability_tolerance : 0 < ε),
    Filter.Tendsto (fun n => Limits.progLaw n k
        {ω | ε ≤ |(∑ i, ψ (Limits.gvars σ φ n k ω i)) / n
                  - ∫ u, ψ u ∂(Measure.pi fun m => gaussianReal 0 (Limits.progVar σ φ k m))|})
      Filter.atTop (nhds 0)
""",
)

CLAIMS: tuple[Claim, ...] = (MLP_LAYER_CONCENTRATION, MLP_GAUSSIAN_PROCESS_LIMIT, NETSOR_MASTER_THEOREM)

# further Lean theorems (the lemmas the claims are built from) whose axioms the tests check
EXTRA_THEOREMS: tuple[str, ...] = (
    "Limits.map_linear_gaussian", "Limits.map_row_gaussian", "Limits.pi_avg", "Limits.lln_pi",
    "Limits.continuous_gaussAvg", "Limits.integral_pow_four_gaussianReal", "Limits.variance_sq_gaussianReal",
    "Limits.layer_concentration", "Limits.layer_step", "Limits.post_meanSquare_tendsto", "Limits.mlp_limit",
    "Limits.mlp_second_moment",
    "Limits.PseudoLipschitz.growth", "Limits.PseudoLipschitz.continuous", "Limits.PseudoLipschitz.sq",
    "Limits.pseudoLipschitz_one_add_norm_pow", "Limits.pseudoLipschitz_condAvg",
    "Limits.condSq_le", "Limits.cheb_pi", "Limits.netsor_master",
    "Limits.integral_pi_snoc", "Limits.gaussIter_eq_integral",
)

# the claims, exported by name from `tensor_engine.claims`
__all__ = claim_exports(globals())

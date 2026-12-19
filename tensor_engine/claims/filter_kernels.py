"""Frozen-filter claims behind `sde.BETA_CLOCK_KEPT` and `sde.FILTERED_RMS` (external derivation P47, reconciled
with the engine): what the clock transfer of an EMA beta changes and what a frozen linear filter's second
moment is. Lean: statements in `Generated/FilterKernels.lean`, proofs in `Proofs/FilterKernels.lean`."""
from __future__ import annotations

from .core import Claim, PROBABILITY, claim_exports

AREA = "FilterKernels"
LEAN_IMPORTS: tuple[str, ...] = ("Mathlib.Probability.Moments.Variance", "TensorEngine.OpsReal.Updates")
LEAN_OPENS = ("MeasureTheory", "ProbabilityTheory")

SDE_BETA_CLOCK_KERNEL = Claim(
    name="sde_beta_clock_kernel",
    used_by=("sde.BETA_CLOCK_KEPT, clock level, for (8r + 4)(1 - beta) <= 1: the gap transfer "
             "1 - beta' = r (1 - beta) that torch_bridge.param_groups executes against beta' = beta^r"),
    statement=("Lean: geometric EMA kernels g (1 - g)^j of gaps g, g' differ in l1 by at most 2 |g - g'| / min(g, g'). "
               "For q = 1 - beta, r > 0, (8r + 4) q <= 1: |(1 - q)^r - (1 - r q)| <= (4r^2 + 2r) q^2, so the two "
               "transfers' kernels differ by at most (16r + 8) q (O(h^a) at q = c h^a; witness r = 2, q = 1/100 is "
               "nonzero). Linear EMA kernels only; no weak error for nonlinear solutions."),
    terms=(),
    lean_identity="""
(∀ (g g' : ℝ) (n : ℕ), ∀ (hf_rendered_beta : 0 < g), ∀ (hf_rendered_beta : 0 < g'), ∀ (hf_rendered_beta : g ≤ 1),
  ∀ (hf_rendered_beta : g' ≤ 1),
  ∑ j ∈ Finset.range n, |g * (1 - g) ^ j - g' * (1 - g') ^ j| ≤ 2 * |g - g'| / min g g') ∧
(∀ (r q : ℝ), 0 < r → ∀ (hf_rendered_beta : 0 < q), (8 * r + 4) * q ≤ 1 →
  |(1 - q) ^ r - (1 - r * q)| ≤ (4 * r ^ 2 + 2 * r) * q ^ 2 ∧
  ∀ n : ℕ, ∑ j ∈ Finset.range n,
    |(r * q) * (1 - r * q) ^ j - (1 - (1 - q) ^ r) * (1 - (1 - (1 - q) ^ r)) ^ j| ≤ (16 * r + 8) * q
) ∧
∃ r q : ℝ, 0 < r ∧ 0 < q ∧ (8 * r + 4) * q ≤ 1 ∧
  0 < ∑ j ∈ Finset.range 1, |(r * q) * (1 - r * q) ^ j - (1 - (1 - q) ^ r) * (1 - (1 - (1 - q) ^ r)) ^ j|
""",
)

SDE_FROZEN_FILTER_MOMENTS = Claim(
    name="sde_frozen_filter_moments",
    used_by=("sde.FILTERED_RMS, frozen linear first moment: RMS^2 = mean^2 + noise x squared-weight sum, and the "
             "heavy-ball partial-sum factor"),
    statement=("Lean: for pairwise independent, mean-zero, unit-variance L2 noise at a frozen parameter (gradients "
               "f + s xi_k), E (sum a_k (f + s xi_k))^2 = (f sum a)^2 + s^2 sum a_k^2 exactly. Shipped EMA rows "
               "Ops.emaWeights (sum 1): f^2 + s^2 W, W in [max(1/t, (1 - b)/2), 2 max(1/t, 1 - b)]; heavy-ball rows: "
               "P^2 (f^2 + s^2 W), P = (1 - b^t)/(1 - b). Witness: two independent Rademacher signs with W > 0. "
               "Linear first moment only (not sde_rms_substitution-type nonlinear readouts)."),
    terms=(),
    lean_identity="(" + PROBABILITY + """
  (n : ℕ) (ξ : Fin n → Ω → ℝ),
  (∀ k, MemLp (ξ k) 2) → (∀ k, ∫ ω, ξ k ω = 0) → (∀ k, ∫ ω, ξ k ω ^ 2 = 1) →
  (Pairwise fun i j => IndepFun (ξ i) (ξ j)) →
  (∀ (a : Fin n → ℝ) (f s : ℝ),
    ∫ ω, (∑ k, a k * (f + s * ξ k ω)) ^ 2 = (f * ∑ k, a k) ^ 2 + s ^ 2 * ∑ k, a k ^ 2) ∧
  (∀ (hd_step_count : 1 ≤ n), ∀ (b f s : ℝ), ∀ (hf_rendered_beta : 0 ≤ b), ∀ (hf_rendered_beta : b < 1),
    let W := ∑ k, Ops.emaWeights b n k ^ 2
    let P := (1 - b ^ n) / (1 - b)
    (∫ ω, (∑ k, Ops.emaWeights b n k * (f + s * ξ k ω)) ^ 2 = f ^ 2 + s ^ 2 * W) ∧
      max (1 / (n : ℝ)) ((1 - b) / 2) ≤ W ∧ W ≤ 2 * max (1 / (n : ℝ)) (1 - b) ∧
      ∫ ω, (∑ k : Fin n, b ^ (n - 1 - (k : ℕ)) * (f + s * ξ k ω)) ^ 2 = P ^ 2 * (f ^ 2 + s ^ 2 * W))) ∧
∃ (Ω : Type) (_ : MeasureSpace Ω) (_ : IsProbabilityMeasure (volume : Measure Ω)) (ξ : Fin 2 → Ω → ℝ),
  (∀ k, MemLp (ξ k) 2) ∧ (∀ k, ∫ ω, ξ k ω = 0) ∧ (∀ k, ∫ ω, ξ k ω ^ 2 = 1) ∧
  (Pairwise fun i j => IndepFun (ξ i) (ξ j)) ∧ (∀ k ω, |ξ k ω| = 1) ∧
  ∃ f s : ℝ, s ≠ 0 ∧ f ^ 2 < ∫ ω, (∑ k, Ops.emaWeights (1 / 2) 2 k * (f + s * ξ k ω)) ^ 2
""",

)

CLAIMS = (SDE_BETA_CLOCK_KERNEL, SDE_FROZEN_FILTER_MOMENTS)
EXTRA_THEOREMS: tuple[str, ...] = ()
__all__ = claim_exports(globals())

"""Frozen-filter claims behind `sde.BETA_CLOCK_KEPT` and `sde.FILTERED_RMS` (pro answer P47, reconciled in
`pro_answers_compare/P47.md`): what the clock transfer of an EMA beta changes and what a frozen linear filter's second
moment is. Lean: statements in `Generated/FilterKernels.lean`, proofs in `Proofs/FilterKernels.lean`."""
from __future__ import annotations

from .core import Claim, PROBABILITY, claim_exports

AREA = "FilterKernels"
LEAN_IMPORTS: tuple[str, ...] = ("Mathlib.Analysis.SpecialFunctions.Pow.Real", "Mathlib.Analysis.SpecialFunctions.Log.Basic",
                                 "Mathlib.Probability.Moments.Variance", "TensorEngine.OpsReal.Updates")
LEAN_OPENS = ("MeasureTheory", "ProbabilityTheory")

SDE_BETA_CLOCK_KERNEL = Claim(
    name="sde_beta_clock_kernel",
    used_by=("sde.BETA_CLOCK_KEPT (the gap transfer 1 - beta' = (r'/r)(1 - beta), which torch_bridge.param_groups "
             "executes, against the power transfer beta' = beta^(r'/r))"),
    statement=("Lean: the geometric EMA kernel w_j = g (1 - g)^j of gap g in (0, 1]. (1) Two kernels of gaps g, g' "
               "differ in l1 by at most 2 |g - g'| / min(g, g') (every partial sum). (2) For a clock ratio r > 0 and "
               "q = 1 - beta with (8r + 4) q <= 1: |(1 - q)^r - (1 - r q)| <= (4 r^2 + 2 r) q^2, so the gap-transferred "
               "kernel (gap r q) and the power-transferred kernel (gap 1 - (1 - q)^r) differ in l1 by at most "
               "(16 r + 8) q: O(h^a) when q = c h^a. The distance is not zero (a witness r = 2, q = 1/100 has a positive first-tap "
               "gap). Covers only the linear EMA kernel (observables linear in the "
               "stream); a weak error for nonlinear solutions is not claimed. Reading: P47 6(d)."),
    terms=(),
    lean_identity="""
(∀ (g g' : ℝ) (n : ℕ), 0 < g → 0 < g' → g ≤ 1 → g' ≤ 1 →
  ∑ j ∈ Finset.range n, |g * (1 - g) ^ j - g' * (1 - g') ^ j| ≤ 2 * |g - g'| / min g g') ∧
(∀ (r q : ℝ), 0 < r → 0 < q → (8 * r + 4) * q ≤ 1 →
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
    used_by=("sde.FILTERED_RMS (the bias-corrected first moment's RMS^2 = mean^2 + noise x squared-weight sum, and "
             "the heavy-ball partial-sum factor)"),
    statement=("Lean: at a frozen parameter, gradients f + s xi_k with pairwise independent, mean-zero, unit-variance "
               "(L2) noise xi_k, any linear filter a satisfies EXACTLY E (sum_k a_k (f + s xi_k))^2 = (f sum a)^2 + "
               "s^2 sum a_k^2. For the shipped bias-corrected EMA rows Ops.emaWeights b t (the numerator of "
               "Ops.adamUpdate, sum = 1) this is f^2 + s^2 W with W = sum of squared weights in [max(1/t, (1 - b)/2), "
               "2 max(1/t, 1 - b)] (sde_filtered_noise); the uncorrected heavy-ball rows b^(t-1-k) are P times them, "
               "P = (1 - b^t)/(1 - b), so E m^2 = P^2 (f^2 + s^2 W). A linear first moment only: a nonlinear readout "
               "of the state is not covered (sde_rms_substitution). Reading: P47 6(e), frozen subclass."),
    terms=(),
    lean_identity=PROBABILITY + """
  (n : ℕ) (ξ : Fin n → Ω → ℝ),
  (∀ k, MemLp (ξ k) 2) → (∀ k, ∫ ω, ξ k ω = 0) → (∀ k, ∫ ω, ξ k ω ^ 2 = 1) →
  (Pairwise fun i j => IndepFun (ξ i) (ξ j)) →
  (∀ (a : Fin n → ℝ) (f s : ℝ),
    ∫ ω, (∑ k, a k * (f + s * ξ k ω)) ^ 2 = (f * ∑ k, a k) ^ 2 + s ^ 2 * ∑ k, a k ^ 2) ∧
  (1 ≤ n → ∀ (b f s : ℝ), 0 ≤ b → b < 1 →
    let W := ∑ k, Ops.emaWeights b n k ^ 2
    let P := (1 - b ^ n) / (1 - b)
    (∫ ω, (∑ k, Ops.emaWeights b n k * (f + s * ξ k ω)) ^ 2 = f ^ 2 + s ^ 2 * W) ∧
      max (1 / (n : ℝ)) ((1 - b) / 2) ≤ W ∧ W ≤ 2 * max (1 / (n : ℝ)) (1 - b) ∧
      ∫ ω, (∑ k : Fin n, b ^ (n - 1 - (k : ℕ)) * (f + s * ξ k ω)) ^ 2 = P ^ 2 * (f ^ 2 + s ^ 2 * W))
""",
)

CLAIMS = (SDE_BETA_CLOCK_KERNEL, SDE_FROZEN_FILTER_MOMENTS)
EXTRA_THEOREMS: tuple[str, ...] = ()
__all__ = claim_exports(globals())

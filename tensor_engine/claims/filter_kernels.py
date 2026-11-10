"""Frozen-filter claims behind `sde.BETA_CLOCK_KEPT` and `sde.FILTERED_RMS` (pro answer P47, reconciled in
`pro_answers_compare/P47.md`): what the clock transfer of an EMA beta changes and what a frozen linear filter's second
moment is. Lean: statements in `Generated/FilterKernels.lean`, proofs in `Proofs/FilterKernels.lean`."""
from __future__ import annotations

from .core import Claim, claim_exports

AREA = "FilterKernels"
LEAN_IMPORTS: tuple[str, ...] = ("Mathlib.Analysis.SpecialFunctions.Pow.Real", "Mathlib.Analysis.SpecialFunctions.Log.Basic")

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

CLAIMS = (SDE_BETA_CLOCK_KERNEL,)
EXTRA_THEOREMS: tuple[str, ...] = ()
__all__ = claim_exports(globals())

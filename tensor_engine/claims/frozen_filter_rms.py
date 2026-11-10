"""The frozen linear filter's step RMS behind `sde.FILTERED_RMS` for a linear first-moment readout (pro answer P47 §7,
reconciled in `pro_answers_compare/P47.md`). Lean: statements in `Generated/FrozenFilterRms.lean`, proofs in
`Proofs/FrozenFilterRms.lean`."""
from __future__ import annotations

from .core import Claim, PROBABILITY, claim_exports

AREA = "FrozenFilterRms"
LEAN_IMPORTS: tuple[str, ...] = ("Mathlib.Probability.Moments.Variance", "TensorEngine.OpsReal.Updates",
                                 "TensorEngine.Proofs.UpdateActions.Sgd")
LEAN_OPENS = ("MeasureTheory", "ProbabilityTheory")

SDE_FROZEN_FILTER_RMS = Claim(
    name="sde_frozen_filter_rms",
    discharges=("filtered step RMS",),
    used_by=("`sde.schedule`: proves `filtered step RMS` for a linear first-moment readout whose executed filter is the "
             "bias-corrected EMA (`Ops.emaWeights`) or the SGD heavy ball (`Rules.Actions.sgdBuf`), under iid Gaussian "
             "innovations at a frozen parameter (`sde.INNOVATION_MODEL`, stated at the same use)"),
    statement=("Lean: gradients r + s xi_k with pairwise independent, mean-zero, unit-variance L2 xi_k (variance s^2 "
               "per entry, mean r), 0 <= b < 1, n >= 1 steps, m = min(n, 1/(1 - b)). Bias-corrected EMA weights "
               "(sum 1): E m^2 = r^2 + s^2 W, W = (1 - b)(1 + b^n)/((1 + b)(1 - b^n)) in [max(1/n, (1 - b)/2), "
               "2 max(1/n, 1 - b)]. Heavy ball (uncorrected, weights b^j): E m^2 = P^2 r^2 + s^2 V with P = sum_{j<n} "
               "b^j in [m/2, m] and V = sum_{j<n} b^(2j) in [m/4, m]. The engine's reading is these two-sided "
               "orders: mean r times the gain, noise s times the root of the squared-weight sum (the gain times "
               "sqrt(1/m) = sqrt(m) for the heavy ball), the larger of the two (`sde._filter_rms`). Not proved here: "
               "that iid Gaussian innovations hold (`sde.INNOVATION_MODEL`, stated), the dominance's base mean and "
               "noise, a clock that is not a power of B/D (the engine refuses it). Another correlation of the noise "
               "gives another second moment (tests/test_frozen_filter_rms.py)."),
    terms=(),
    lean_identity="(" + PROBABILITY + """
  (ξ : ℕ → Ω → ℝ) (n : ℕ), 1 ≤ n → (∀ k < n, MemLp (ξ k) 2) → (∀ k < n, ∫ ω, ξ k ω = 0) →
  (∀ k < n, ∫ ω, ξ k ω ^ 2 = 1) → (∀ i < n, ∀ j < n, i ≠ j → IndepFun (ξ i) (ξ j)) →
  ∀ (b r s : ℝ), 0 ≤ b → b < 1 →
    let m := min (n : ℝ) (1 / (1 - b))
    let W := ∑ k : Fin n, Ops.emaWeights b n k ^ 2
    let P := ∑ j ∈ Finset.range n, b ^ j
    let V := ∑ j ∈ Finset.range n, (b ^ j) ^ 2
    (∑ k : Fin n, Ops.emaWeights b n k = 1 ∧
      ∫ ω, (∑ k : Fin n, Ops.emaWeights b n k * (r + s * ξ k ω)) ^ 2 = r ^ 2 + s ^ 2 * W ∧
      W = (1 - b) * (1 + b ^ n) / ((1 + b) * (1 - b ^ n)) ∧
      max (1 / (n : ℝ)) ((1 - b) / 2) ≤ W ∧ W ≤ 2 * max (1 / (n : ℝ)) (1 - b)) ∧
    (∫ ω, (Rules.Actions.sgdBuf b (fun k => r + s * ξ k ω) n) ^ 2 = P ^ 2 * r ^ 2 + s ^ 2 * V ∧
      m / 2 ≤ P ∧ P ≤ m ∧ m / 4 ≤ V ∧ V ≤ m)) ∧
∃ (Ω : Type) (_ : MeasureSpace Ω) (_ : IsProbabilityMeasure (volume : Measure Ω)) (ξ : ℕ → Ω → ℝ),
  (∀ k < 2, MemLp (ξ k) 2) ∧ (∀ k < 2, ∫ ω, ξ k ω = 0) ∧ (∀ k < 2, ∫ ω, ξ k ω ^ 2 = 1) ∧
  (∀ i < 2, ∀ j < 2, i ≠ j → IndepFun (ξ i) (ξ j)) ∧
  ∃ s : ℝ, s ≠ 0 ∧ 0 < ∫ ω, (Rules.Actions.sgdBuf (1 / 2) (fun k => s * ξ k ω) 2) ^ 2
""",
)

CLAIMS = (SDE_FROZEN_FILTER_RMS,)
EXTRA_THEOREMS: tuple[str, ...] = ()
__all__ = claim_exports(globals())

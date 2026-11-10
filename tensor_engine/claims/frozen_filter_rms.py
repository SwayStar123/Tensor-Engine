"""The frozen linear filter's step RMS behind `sde.FILTERED_RMS` for a linear first-moment readout (pro answer P47 §7,
reconciled in `pro_answers_compare/P47.md`). Lean: statements in `Generated/FrozenFilterRms.lean`, proofs in
`Proofs/FrozenFilterRms.lean`."""
from __future__ import annotations

from .core import Claim, PROBABILITY, claim_exports

AREA = "FrozenFilterRms"
LEAN_IMPORTS: tuple[str, ...] = ("Mathlib.Probability.Distributions.Gaussian.Real", "Mathlib.Probability.Moments.Variance",
                                 "TensorEngine.OpsReal.Updates",
                                 "TensorEngine.Proofs.UpdateActions.Sgd")
LEAN_OPENS = ("MeasureTheory", "ProbabilityTheory")

SDE_FROZEN_FILTER_RMS = Claim(
    name="sde_frozen_filter_rms",
    discharges=("filtered step RMS",),
    used_by=("`sde.schedule`: the second-moment identities of a linear first-moment readout of the executed SGD heavy ball "
             "(`Rules.Actions.sgdBuf`; the bias-corrected EMA half is `frozen_ratio_rms`'s first moment) at a frozen "
             "parameter, for pairwise independent unit-variance innovations (iid Gaussian ones satisfy this, "
             "`sde.INNOVATION_MODEL`, stated at the same use)"),
    statement=("Lean: g_k = r + s xi_k, xi_k (k < n) pairwise independent, mean 0, E xi^2 = 1 (second moment, not "
               "Gaussianity), constant b in [0, 1), m = min(n, 1/(1 - b)). EMA (`Ops.emaWeights`): E m^2 = r^2 + s^2 W, "
               "W in [max(1/n, (1 - b)/2), 2 max(1/n, 1 - b)]. Heavy ball: E m^2 = P^2 r^2 + s^2 V, P in [m/2, m], "
               "V in [m/4, m]. Witness: iid N(0, 1) for every n >= 1, with W > 0 and both moments > 0."),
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
∀ n : ℕ, 1 ≤ n → ∃ (Ω : Type) (_ : MeasureSpace Ω) (_ : IsProbabilityMeasure (volume : Measure Ω)) (ξ : ℕ → Ω → ℝ),
  (∀ k < n, MemLp (ξ k) 2) ∧ (∀ k < n, ∫ ω, ξ k ω = 0) ∧ (∀ k < n, ∫ ω, ξ k ω ^ 2 = 1) ∧
  (∀ i < n, ∀ j < n, i ≠ j → IndepFun (ξ i) (ξ j)) ∧
  iIndepFun (fun k : Fin n => ξ k) ∧ (∀ k : Fin n, HasLaw (ξ k) (gaussianReal 0 1) volume) ∧
  0 < ∑ k : Fin n, Ops.emaWeights (1 / 2) n k ^ 2 ∧
  ∃ r s : ℝ, s ≠ 0 ∧ 0 < ∫ ω, (∑ k : Fin n, Ops.emaWeights (1 / 2) n k * (r + s * ξ k ω)) ^ 2 ∧
    0 < ∫ ω, (Rules.Actions.sgdBuf (1 / 2) (fun k => r + s * ξ k ω) n) ^ 2
""",
)

CLAIMS = (SDE_FROZEN_FILTER_RMS,)
EXTRA_THEOREMS: tuple[str, ...] = ()
__all__ = claim_exports(globals())

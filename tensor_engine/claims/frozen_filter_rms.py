"""The frozen heavy-ball filter's step RMS behind `sde.FILTERED_RMS` for a linear first-moment readout (pro answer P47 §7,
reconciled in `pro_answers_compare/P47.md`). Lean: statements in `Generated/FrozenFilterRms.lean`, proofs in
`Proofs/FrozenFilterRms.lean`."""
from __future__ import annotations

from .core import Claim, PROBABILITY, claim_exports

AREA = "FrozenFilterRms"
LEAN_IMPORTS: tuple[str, ...] = ("Mathlib.Probability.Distributions.Gaussian.Real", "Mathlib.Probability.Moments.Variance",
                                 "TensorEngine.Proofs.UpdateActions.Sgd")
LEAN_OPENS = ("MeasureTheory", "ProbabilityTheory")

SDE_FROZEN_FILTER_RMS = Claim(
    name="sde_frozen_filter_rms",
    discharges=("filtered step RMS",),
    used_by=("`sde.schedule`: the second-moment identities of a linear first-moment readout of the SGD heavy-ball "
             "recursion buf <- b buf + g (`Rules.Actions.sgdBuf`; tied to `EngineOptimizer` by tests, not Lean) at a "
             "frozen parameter, for innovations with mean 0, unit variance, finite second moment and pairwise "
             "independence (iid Gaussian ones satisfy this, `sde.INNOVATION_MODEL`, stated at the same use). The "
             "bias-corrected EMA's W is `sde_filtered_noise`"),
    statement=("Lean: g_k = r + s xi_k, xi_k (k < n) in L^2, pairwise independent, mean 0, E xi^2 = 1, constant b in "
               "[0, 1), m = min(n, 1/(1 - b)). Heavy ball: E m^2 = P^2 r^2 + s^2 V, P = Sum_{j<n} b^j in [m/2, m], "
               "V = Sum_{j<n} b^(2j) in [m/4, m]. Witness at an operating point: iid N(0, 1), b = 9/10, n = 100 >= "
               "1/(1 - b), r = s = 1, with the mean term P^2 r^2 > 0 and E m^2 = P^2 r^2 + s^2 V > 0."),
    terms=(),
    lean_identity="(" + PROBABILITY + """
  (ξ : ℕ → Ω → ℝ) (n : ℕ), 1 ≤ n → (∀ k < n, MemLp (ξ k) 2) → (∀ k < n, ∫ ω, ξ k ω = 0) →
  (∀ k < n, ∫ ω, ξ k ω ^ 2 = 1) → (∀ i < n, ∀ j < n, i ≠ j → IndepFun (ξ i) (ξ j)) →
  ∀ (b r s : ℝ), 0 ≤ b → b < 1 →
    let m := min (n : ℝ) (1 / (1 - b))
    let P := ∑ j ∈ Finset.range n, b ^ j
    let V := ∑ j ∈ Finset.range n, (b ^ j) ^ 2
    ∫ ω, (Rules.Actions.sgdBuf b (fun k => r + s * ξ k ω) n) ^ 2 = P ^ 2 * r ^ 2 + s ^ 2 * V ∧
      m / 2 ≤ P ∧ P ≤ m ∧ m / 4 ≤ V ∧ V ≤ m) ∧
∃ (Ω : Type) (_ : MeasureSpace Ω) (_ : IsProbabilityMeasure (volume : Measure Ω)) (ξ : ℕ → Ω → ℝ),
  (∀ k < 100, MemLp (ξ k) 2) ∧ (∀ k < 100, ∫ ω, ξ k ω = 0) ∧ (∀ k < 100, ∫ ω, ξ k ω ^ 2 = 1) ∧
  (∀ i < 100, ∀ j < 100, i ≠ j → IndepFun (ξ i) (ξ j)) ∧
  iIndepFun (fun k : Fin 100 => ξ k) ∧ (∀ k : Fin 100, HasLaw (ξ k) (gaussianReal 0 1) volume) ∧
  (1 : ℝ) / (1 - 9 / 10) ≤ 100 ∧
  ∃ r s : ℝ, r ≠ 0 ∧ s ≠ 0 ∧ 0 < (∑ j ∈ Finset.range 100, (9 / 10 : ℝ) ^ j) ^ 2 * r ^ 2 ∧
    0 < ∫ ω, (Rules.Actions.sgdBuf (9 / 10) (fun k => r + s * ξ k ω) 100) ^ 2
""",
)

CLAIMS = (SDE_FROZEN_FILTER_RMS,)
EXTRA_THEOREMS: tuple[str, ...] = ()
__all__ = claim_exports(globals())

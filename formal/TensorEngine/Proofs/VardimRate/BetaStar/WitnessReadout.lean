-- owner: S-G9
import TensorEngine.Proofs.VardimRate.BetaStar.SpikeChain

open MeasureTheory ProbabilityTheory
open scoped ENNReal

noncomputable section

namespace TensorEngine.VardimReal.BetaStar

variable {C : Type} [Fintype C] [Nonempty C] [DecidableEq C]

/-- A large incoming spike boosts the variance test, with a fixed probability prefactor. -/
theorem variance_spike_readout (c : C) (D p : ℕ) (hD : 2 ≤ D) (terminal : Bool) :
    ∀ L > (0 : ℝ), ∃ T : ℝ, 1 ≤ T ∧ ∃ ε > (0 : ℝ), ε ≤ 1 ∧ ∃ k > (0 : ℝ), ∃ N : ℕ,
      ∀ n, (∀ c, 0 < n c) → N ≤ n c →
      let P := varianceWitness c D p T terminal
      ENNReal.ofReal k * law P.spec n {W |
        L * (n c : ℝ) ^ (1 / (2 * ((p : ℝ)+1))) ≤ spikeValue P n W (2*(D/2)-2)}
        ≤ P.tail ε n := by
  sorry

/-- A normalized polynomial readout converts one large coordinate into unit deviation. -/
theorem power_spike_readout (c : C) (D p out : ℕ) (hD : 1 ≤ D) (terminal : Bool) :
    ∀ L > (0 : ℝ), ∃ T : ℝ, 1 ≤ T ∧ ∃ N : ℕ, ∀ n, (∀ c, 0 < n c) → N ≤ n c →
      let P := powerWitness c D p out T terminal
      {W | L * (n c : ℝ) ^ (1 / ((out : ℝ)+1)) ≤ spikeValue P n W (D-1)}
        ⊆ {W | (1 : ℝ) ≤ |P.deviation n W|} := by
  sorry

end TensorEngine.VardimReal.BetaStar

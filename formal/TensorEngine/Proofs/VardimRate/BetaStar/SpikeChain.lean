-- owner: S-G9
import TensorEngine.Proofs.VardimRate.BetaStar.Witnesses
import TensorEngine.Proofs.VardimRate.BetaStar.Reflection

open MeasureTheory ProbabilityTheory
open scoped ENNReal

noncomputable section

namespace TensorEngine.VardimReal.BetaStar

variable {C : Type} [Fintype C] [Nonempty C] [DecidableEq C]

/-- The Gaussian innovation at one observed coordinate of a real MatMul slot. -/
def spikeValue (P : Program C) (n : C → ℕ) (W : WIdx P.spec n → ℝ) (j : ℕ) : ℝ :=
  execute P.spec n W (j+1) (Fin.last j) 0

/-- Successive independent square refocusing steps preserve high coordinates. -/
theorem chain_coordinate_tail (c : C) (D p : ℕ) (hD : 1 ≤ D) :
    ∃ k > (0 : ℝ), ∃ b > (0 : ℝ), ∃ N : ℕ, ∀ (f : ℝ → ℝ) (terminal : Bool)
      (scalarTest : ℝ → ℝ) (n : C → ℕ), (∀ c, 0 < n c) → N ≤ n c → ∀ u : ℝ, 0 ≤ u →
      let P := chain c D p f terminal scalarTest
      ENNReal.ofReal (k * Real.exp (-(b * u ^ (2 / ((p : ℝ)+1)^((D-1)/2))))) ≤
        law P.spec n {W | u ≤ spikeValue P n W (D-1)} := by
  have hr := @square_reflection
  sorry

/-- The variance witness shares its initial refocusing prefix with the chain. -/
theorem variance_coordinate_tail (c : C) (D p : ℕ) (hD : 2 ≤ D) :
    ∃ k > (0 : ℝ), ∃ b > (0 : ℝ), ∃ N : ℕ, ∀ T : ℝ,
      ∀ terminal : Bool, ∀ n, (∀ c, 0 < n c) → N ≤ n c → ∀ u : ℝ, 0 ≤ u →
        ENNReal.ofReal (k * Real.exp (-(b * u ^ (2 / ((p : ℝ)+1)^(D/2-1))))) ≤
        law (varianceWitness c D p T terminal).spec n
          {W | u ≤ spikeValue (varianceWitness c D p T terminal) n W (2*(D/2)-2)} := by
  have hc := chain_coordinate_tail c (2*(D/2)-1) p (by omega)
  sorry

end TensorEngine.VardimReal.BetaStar

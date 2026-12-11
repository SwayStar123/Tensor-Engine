-- owner: S-G9
import TensorEngine.Proofs.VardimRate.BetaStar.GaussianRows

open MeasureTheory ProbabilityTheory Finset
open scoped ENNReal InnerProductSpace

noncomputable section

namespace TensorEngine.VardimReal.BetaStar.Program

variable {C : Type} [Fintype C] [Nonempty C] [DecidableEq C] (P : Program C)

/-- Root-width Stein fluctuations and the innovation projections. -/
theorem fluctuation_probability (p q : ℕ) (hp : P.Valid p q) (hD : 1 ≤ P.depth)
    (R K : ℝ) (hR : 1 ≤ R) (hK : 0 < K) :
    let β := exponent P.depth p (P.outDegree p q)
    ∃ M₀ > (0 : ℝ), ∀ M ≥ M₀, ∀ δ c₀ : ℝ, 0 < δ → δ ≤ 1 → 0 < c₀ → c₀ ≤ 1 →
      P.EventRate R β (fun n => {x | ¬ P.FluctuationGood n x p q K M δ
        (c₀ * (minDim n : ℝ) ^ β)}) := by
  have hrow := P.gaussian_rows_law
  have hf := gaussian_root_fluctuation P.T
  sorry

end TensorEngine.VardimReal.BetaStar.Program

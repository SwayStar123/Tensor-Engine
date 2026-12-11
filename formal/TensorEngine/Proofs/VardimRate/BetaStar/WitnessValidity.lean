-- owner: S-G9
import TensorEngine.Proofs.VardimRate.BetaStar.Witnesses

open MeasureTheory ProbabilityTheory Finset
open scoped ENNReal NNReal

noncomputable section

namespace TensorEngine.VardimReal.BetaStar

variable {C : Type} [Fintype C] [Nonempty C] [DecidableEq C]

/-- Class membership for the constant-input linear obstruction. -/
theorem linear_valid (c : C) (D p q out : ℕ) (hD : 1 ≤ D) (hout : OutputLabel p q out) :
    let P := linear c D (out != q)
    P.Valid p q ∧ P.depth = D ∧ P.outDegree p q = out := by
  sorry

/-- The threshold does not affect class membership of the variance witness. -/
theorem variance_valid (c : C) (D p q out : ℕ) (hD : 2 ≤ D) (hp : 1 ≤ p)
    (hout : OutputLabel p q out) (T : ℝ) :
    let P := varianceWitness c D p T (out != q)
    P.Valid p q ∧ P.depth = D ∧ P.outDegree p q = out := by
  sorry

/-- Class membership for both direct and terminal-moment power readouts. -/
theorem power_valid (c : C) (D p q out : ℕ) (hD : 1 ≤ D) (hout : OutputLabel p q out) (T : ℝ) :
    let P := powerWitness c D p out T (out != q)
    P.Valid p q ∧ P.depth = D ∧ P.outDegree p q = out := by
  sorry

end TensorEngine.VardimReal.BetaStar

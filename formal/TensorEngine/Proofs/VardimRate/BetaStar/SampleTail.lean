-- owner: S-G9
import TensorEngine.Proofs.VardimRate.BetaStar.Conditioning
import TensorEngine.Proofs.ProgramsModes.ClassRows

open MeasureTheory Finset
open scoped ENNReal

noncomputable section

namespace TensorEngine.VardimReal.BetaStar

variable {C : Type} [Fintype C] [Nonempty C] [DecidableEq C]

/-- Finite-width PL execution and the centered readout are measurable. -/
theorem deviation_measurable (P : Program C) {p q : ℕ} (hp : P.Valid p q) (n : C → ℕ) :
    Measurable (P.deviation n) := by
  obtain ⟨L, hL⟩ := hp.regularity
  obtain ⟨Lψ, _, hψ⟩ := hp.test_regularity
  exact (ProgramsModes.continuous_classAverage P.testClass
    (fun _ h => hL.continuous_input h) (fun _ h => hL.continuous_moment h) n
      hψ.continuous).measurable.sub measurable_const

/-- Projection to the product's weight marginal preserves the tail event. -/
theorem tail_le_enlarged (P : Program C) (p q : ℕ) (hp : P.Valid p q)
    (n : C → ℕ) (ε : ℝ) (A : Set (P.Sample n))
    (hA : ∀ x, ε ≤ |P.deviation n x.1| → x ∈ A) :
    P.tail ε n ≤ P.sampleLaw n A := by
  let S := {W | ε ≤ |P.deviation n W|}
  have hs : MeasurableSet S := measurableSet_le measurable_const (deviation_measurable P hp n).abs
  have hfst : (P.sampleLaw n).map Prod.fst = law P.spec n := by
    unfold Program.sampleLaw
    exact measurePreserving_fst.map_eq
  change law P.spec n S ≤ _
  rw [← hfst, Measure.map_apply measurable_fst hs]
  exact measure_mono hA

end TensorEngine.VardimReal.BetaStar

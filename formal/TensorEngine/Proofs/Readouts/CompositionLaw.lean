import TensorEngine.Proofs.Readouts.Composition
import Mathlib.MeasureTheory.Function.ConvergenceInDistribution

/-!
# Random-readout composition in law

The causal execution of readout fields that converge in law converges in law (p20 Theorem 3.1, (3.3)):
the stage fields are a continuous function of a fluctuation part converging in law and a part converging
in probability to a deterministic limit (drift and remainder), so Slutsky's theorem and the continuity of
causal execution apply. Both parts must live in separable seminormed groups (Mathlib's Slutsky), e.g.
continuous fields on a compact metric domain under the uniform norm.
-/

namespace TensorEngine.Readouts

open Filter MeasureTheory

variable {H V : Type*} [TopologicalSpace H] [TopologicalSpace V]
variable [LocallyCompactSpace H] [LocallyCompactSpace V]

/-- Stage fields built continuously from a fluctuation converging in law and a part converging in
probability to a constant give causal executions converging in law. -/
theorem causalExecution_tendstoInDistribution {Ω Ω' E E' : Type*} [MeasurableSpace Ω]
    [MeasurableSpace Ω'] {μ : Measure Ω} {μ' : Measure Ω'} [IsProbabilityMeasure μ]
    [IsProbabilityMeasure μ'] [SeminormedAddCommGroup E] [SecondCountableTopology E] [MeasurableSpace E]
    [BorelSpace E] [SeminormedAddCommGroup E'] [SecondCountableTopology E'] [MeasurableSpace E']
    [BorelSpace E']
    [MeasurableSpace C(H, V)] [BorelSpace C(H, V)]
    (stages : E × E' → (ℕ → C(H × V, V)) × C(H, V)) (hstages : Continuous stages)
    (F : ℕ → Ω → E) (Fl : Ω' → E) (B : ℕ → Ω → E') (b : E')
    (hF : TendstoInDistribution F atTop Fl (fun _ ↦ μ) μ')
    (hB : TendstoInMeasure μ B atTop (fun _ ↦ b)) (hBm : ∀ n, AEMeasurable (B n) μ) (r : ℕ) :
    TendstoInDistribution
      (fun n ω ↦ causalExecution (stages (F n ω, B n ω)).1 (stages (F n ω, B n ω)).2 r) atTop
      (fun ω ↦ causalExecution (stages (Fl ω, b)).1 (stages (Fl ω, b)).2 r) (fun _ ↦ μ) μ' :=
  hF.continuous_comp_prodMk_of_tendstoInMeasure_const ((continuous_causalExecution r).comp hstages)
    hB hBm

end TensorEngine.Readouts

import TensorEngine.Proofs.Programs.OuterNG.General.Transcript.MeshEndpoint
import TensorEngine.Proofs.Programs.OuterNG.General.Transcript.MeshBounds
import TensorEngine.Proofs.Programs.OuterNG.General.Transcript.MeshPredictable
import TensorEngine.Proofs.Programs.OuterNG.General.Transcript.MeshGrid
import TensorEngine.Proofs.Programs.OuterNG.General.Transcript.MeshSum
import Mathlib.MeasureTheory.Integral.IntervalIntegral.Basic

open MeasureTheory ProbabilityTheory Set
open scoped ENNReal

noncomputable section

namespace TensorEngine.Programs.OuterNG.Transcript

variable {Ω A H : Type*} [MeasurableSpace Ω] [MeasurableSpace A]
  [NormedAddCommGroup H] [InnerProductSpace ℝ H] [CompleteSpace H] [MeasurableSpace H]
  [BorelSpace H] [StandardBorelSpace H]

/-- Integration inside the kernel fixes the mark and the current point. -/
def markedMean (μ : Measure Ω) [IsProbabilityMeasure μ] (mark : Ω → A) (X v : Ω → H) :
    Ω → H :=
  fun ω => ∫ u, u ∂condDistrib v (fun z => (mark z, X z)) μ (mark ω, X ω)

/-- Uniform, finite-width first- and second-order increment bounds on a compact time interval. -/
structure MeshRegular (μ : Measure Ω) (X v : ℝ → Ω → H) (τ : ℝ) : Prop where
  measurable_X : ∀ t, Measurable (X t)
  measurable_v : ∀ t, Measurable (v t)
  increments : ∃ B₁ B₂ : Ω → ℝ,
    (∀ r : ℝ, 1 ≤ r → MemLp B₁ (ENNReal.ofReal r) μ ∧ MemLp B₂ (ENNReal.ofReal r) μ) ∧
    ∀ ω s t, s ∈ Icc 0 τ → t ∈ Icc 0 τ →
      ‖X s ω - X t ω‖ ≤ |s - t| * B₁ ω ∧
      ‖X s ω - X t ω - (s - t) • v t ω‖ ≤ (s - t)^2 * B₂ ω

/-- Marked mesh transport: only the two endpoint marked marginals are prescribed. -/
theorem marked_mesh [StandardBorelSpace A] [Nonempty A] [FiniteDimensional ℝ H] (μ : Measure Ω) [IsProbabilityMeasure μ] {mark : Ω → A} (hm : Measurable mark)
    {X v : ℝ → Ω → H} {τ p η : ℝ} (hτ : 0 ≤ τ) (hp : 2 ≤ p) (hη : 0 < η)
    (hreg : MeshRegular μ X v τ) {f : ℝ → ℝ} (hf : ContinuousOn f (Icc 0 τ))
    (hvel : ∀ t ∈ Icc 0 τ, eLpNorm (markedMean μ mark (X t) (v t)) (ENNReal.ofReal p) μ
      ≤ ENNReal.ofReal (f t)) (hnn : ∀ t ∈ Icc 0 τ, 0 ≤ f t) :
    ∃ π : MarkedPlan (markedLaw μ mark (X 0)) (markedLaw μ mark (X τ)),
      eLpNorm (fun z => dist z.2.1 z.2.2) (ENNReal.ofReal p) π.law
        ≤ ENNReal.ofReal ((∫ t in (0 : ℝ)..τ, f t) + η) := by
  sorry

end TensorEngine.Programs.OuterNG.Transcript

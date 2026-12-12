import Mathlib.Probability.Kernel.CondDistrib
import Mathlib.MeasureTheory.Function.LpSeminorm.Basic

/-! Couplings of two output laws with the same initial input. -/

open MeasureTheory ProbabilityTheory
open scoped ENNReal

noncomputable section

namespace TensorEngine.Programs.OuterNG.Transcript

variable {A H Ω : Type*} [MeasurableSpace A] [MeasurableSpace H] [MeasurableSpace Ω]

abbrev MarkedSpace (A H : Type*) := A × H × H

def leftPoint (z : MarkedSpace A H) : A × H := (z.1, z.2.1)

def rightPoint (z : MarkedSpace A H) : A × H := (z.1, z.2.2)

@[fun_prop] theorem measurable_leftPoint : Measurable (leftPoint : MarkedSpace A H → A × H) :=
  measurable_fst.prodMk (measurable_fst.comp measurable_snd)

@[fun_prop] theorem measurable_rightPoint : Measurable (rightPoint : MarkedSpace A H → A × H) :=
  measurable_fst.prodMk (measurable_snd.comp measurable_snd)

structure MarkedPlan (ν₀ ν₁ : Measure (A × H)) where
  law : Measure (MarkedSpace A H)
  prob : IsProbabilityMeasure law
  left : law.map leftPoint = ν₀
  right : law.map rightPoint = ν₁

attribute [instance] MarkedPlan.prob

def markedLaw (μ : Measure Ω) (mark : Ω → A) (X : Ω → H) : Measure (A × H) :=
  μ.map fun ω => (mark ω, X ω)

/-- The original marked process gives an exact coupling before any improvement of its cost. -/
def MarkedPlan.ofDraw {μ : Measure Ω} [IsProbabilityMeasure μ] {mark : Ω → A} {X Y : Ω → H}
    (hm : Measurable mark) (hX : Measurable X) (hY : Measurable Y) :
    MarkedPlan (markedLaw μ mark X) (markedLaw μ mark Y) where
  law := μ.map fun ω => (mark ω, X ω, Y ω)
  prob := (Measure.isProbabilityMeasure_map_iff (hm.prodMk (hX.prodMk hY)).aemeasurable).2 inferInstance
  left := Measure.map_map measurable_leftPoint (hm.prodMk (hX.prodMk hY))
  right := Measure.map_map measurable_rightPoint (hm.prodMk (hX.prodMk hY))

end TensorEngine.Programs.OuterNG.Transcript

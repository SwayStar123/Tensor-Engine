/- The part of `Proofs/TrainedRules/NaturalThm.lean` with the lemmas that use neither the proven claims nor the rule
   model. -/
import Mathlib.Probability.Independence.Basic
import Mathlib.Probability.Moments.Basic
import TensorEngine.Proofs.TrainedRules.Natural

set_option linter.unusedSimpArgs false
set_option linter.deprecated false
set_option linter.unusedSectionVars false
set_option maxHeartbeats 4000000

open MeasureTheory ProbabilityTheory

namespace TensorEngine.Rules.Trained

open Exp TensorEngine.Rules

variable {A : Finset String} {r : String → ℝ}

variable {Ω : ℝ → Type} [∀ N, MeasureSpace (Ω N)] [∀ N, IsProbabilityMeasure (volume : Measure (Ω N))]

section Mlp2

variable {d0 n1 n2 n3 : ℝ → ℕ}

theorem measurableSet_mlp2Event (Z1 : ∀ N, Fin (n1 N) → Fin (d0 N) → Ω N → ℝ)
    (Z2 : ∀ N, Fin (n2 N) → Fin (n1 N) → Ω N → ℝ) (Z3 : ∀ N, Fin (n3 N) → Fin (n2 N) → Ω N → ℝ)
    (h1 : ∀ N i j, Measurable (Z1 N i j)) (h2 : ∀ N i j, Measurable (Z2 N i j))
    (h3 : ∀ N i j, Measurable (Z3 N i j)) (N : ℝ) : MeasurableSet (Mlp2Event Z1 Z2 Z3 N) :=
  ((measurableSet_gaussEv Z1 h1 N).inter (measurableSet_gaussEv Z2 h2 N)).inter (measurableSet_gaussEv Z3 h3 N)

end Mlp2

end TensorEngine.Rules.Trained

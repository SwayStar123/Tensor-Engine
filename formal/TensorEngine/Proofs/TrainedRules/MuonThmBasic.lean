/- The part of `Proofs/TrainedRules/MuonThm.lean` with the lemmas that use neither the proven claims nor the rule
   model. -/
import Mathlib.Probability.Moments.Basic
import TensorEngine.Proofs.RuleCheck.LinkMlp2Basic
import TensorEngine.Proofs.TrainedRules.MuonMlpBasic
import TensorEngine.Rules.ExamplesMore

set_option linter.unusedSimpArgs false
set_option linter.deprecated false
set_option linter.unusedSectionVars false
set_option maxHeartbeats 8000000

open MeasureTheory ProbabilityTheory

namespace TensorEngine.Rules.Trained

open Exp TensorEngine.Rules

variable {A : Finset String} {r : String → ℝ}

variable {Ω : ℝ → Type} [∀ N, MeasureSpace (Ω N)] [∀ N, IsProbabilityMeasure (volume : Measure (Ω N))]

section Mlp2

variable {d0 n1 n2 n3 : ℝ → ℕ}

/-- All three matrices' updates are Muon's, with the engine's scales for plain Muon (step / grown part: W_in 1,
    W_h1 width^-1/2, W_out width^-1). -/
def Mlp2Muon (M : Mlp2Net Ω d0 n1 n2 n3) (A : Finset String) (r : String → ℝ) : Prop :=
  MuonLayer M.L1 A r one one ∧ MuonLayer M.L2 A r (Ex.width (-1/2)) (Ex.width (-1/2)) ∧
  MuonLayer M.L3 A r (Ex.width (-1)) (Ex.width (-1))

end Mlp2

end TensorEngine.Rules.Trained

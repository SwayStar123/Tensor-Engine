/- The part of `Proofs/TrainedRules/WitnessHist3.lean` with the results that use proven claims. -/
import Mathlib.Probability.Moments.Basic
import TensorEngine.Proofs.TrainedRules.WitnessHist2
import TensorEngine.Proofs.TrainedRules.WitnessHist3

set_option linter.unusedSimpArgs false
set_option linter.deprecated false
set_option linter.unusedSectionVars false
set_option linter.unusedVariables false
set_option maxHeartbeats 8000000

open MeasureTheory ProbabilityTheory

namespace TensorEngine.Rules.Trained.Witness

open Exp TensorEngine.Rules

section Hyp

variable {b1 b2 ε : ℝ} (hb1 : 0 ≤ b1) (hb : b1 ^ 2 < b2) (hb2 : b2 < 1) (hε : 0 ≤ ε) {t : ℕ} (ht : 1 ≤ t) (c : ℝ)

include hb1 hb hb2 hε ht

/-- The history hypotheses (bounded measurable steps and grown parts) hold for the three layers. -/
theorem histAdamE_hist :
    History.HistLayer (histAdamE b1 b2 ε t c).L1 (Mlp2Event Z1 Z2 Z3) ∧
    History.HistLayer (histAdamE b1 b2 ε t c).L2 (Mlp2Event Z1 Z2 Z3) ∧
    History.HistLayer (histAdamE b1 b2 ε t c).L3 (Mlp2Event Z1 Z2 Z3) :=
  ⟨History.adamStep_hist lay1 hb1 hb hb2 hε (fun N ω i j _ => grad1 N ω i j)
      (fun N i j s => measurable_grad1 N i j) t ht (fun _ N => c) (fun N => |c|) (fun _ _ _ N => le_rfl) w0m1 w0b1,
    History.adamStep_hist lay2 hb1 hb hb2 hε (fun N ω i j _ => grad2 N ω i j)
      (fun N i j s => measurable_grad2 N i j) t ht (fun _ N => c * N ^ (-1 : ℝ))
      (fun N => |c * N ^ (-1 : ℝ)|) (fun _ _ _ N => le_rfl) w0m2 w0b2,
    History.adamStep_hist lay3 hb1 hb hb2 hε (fun N ω i j _ => grad3 N ω i j)
      (fun N i j s => measurable_grad3 N i j) t ht (fun _ N => c * N ^ (-1 : ℝ))
      (fun N => |c * N ^ (-1 : ℝ)|) (fun _ _ _ N => le_rfl) w0m3 w0b3⟩

/-- The base-point hypotheses of the truncated trained witness. -/
theorem histAdamE_tbase :
    Mlp2TBase (mlp2Trunc (Mlp2Event Z1 Z2 Z3) (histAdamE b1 b2 ε t c)) A r := by
  obtain ⟨h1, h2, h3⟩ := histAdamE_hist hb1 hb hb2 hε ht c
  exact tbase_of_hist _ _ _ _ _ _ h1 h2 h3

end Hyp

end TensorEngine.Rules.Trained.Witness

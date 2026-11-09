/- The per-op hypotheses of the sweep (`NodeHyp`). -/
import TensorEngine.Proofs.RuleCheck.BridgeHyp
import TensorEngine.Proofs.RuleCheck.SplitBasic
import TensorEngine.Proofs.RuleCheck.SweepBasic

set_option linter.unusedSimpArgs false
set_option linter.deprecated false
set_option maxHeartbeats 4000000

namespace TensorEngine.Rules

open Exp Claims

variable {A : Finset String} {r : String → ℝ}

/-! ### soundness at the fixed point -/

/-- The per-op hypotheses of one op of a graph: its forward split claim (`SplitHyp`) and its change claims (`DeltaHyp` for
    an ordinary op, `StreamHyp` for a stream op). -/
def NodeHyp (A : Finset String) (r : String → ℝ) (o : GOp) (qIn : List ChangeQ) (qOut : ChangeQ) : Prop :=
  SplitHyp A r o.split o.op o.p o.ctx (qIn.map (·.1)) qOut.1 ∧
  match o.stream with
  | none => DeltaHyp A r o.op o.p o.ctx qIn qOut ∧ Nonneg qOut.2.1 ∧ Nonneg qOut.2.2.1 ∧ Nonneg qOut.2.2.2.1 ∧
    Nonneg qOut.2.2.2.2
  | some _ => StreamHyp A r o qIn qOut

end TensorEngine.Rules

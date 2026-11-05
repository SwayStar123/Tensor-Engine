/- The node of the init composition: one op as the engine reads it, its executed op and constant map, and the
   precondition a kind's obligation is stated under. -/
import TensorEngine.AbsInt.Net
import TensorEngine.AbsInt.Stated
import TensorEngine.Proofs.RuleCheck.BridgeRule

namespace TensorEngine.AbsInt

open Rules MeasureTheory

variable {Ω : Type*}

/-- One op as the engine reads it (`op`: its forward rule's inputs), the executed op (weights drawn from `ω`) and the
    explicit constant map from its inputs' certificates. -/
structure Node (Ω : Type*) where
  op : FOp
  exec : ℝ → Ω → List (ℕ → ℝ) → ℕ → ℝ
  κ : List Cert → ℝ × Option ℝ × ℝ

/-- The stated assumptions the node's rules rest on: its kind's (`statedOf`, the primitive's `assumes`, which
    `Primitive.stated` reports to `Derivation.stated` unless a variant overrides it). -/
def Node.stated (n : Node Ω) : List String := statedOf n.op.op.kind

variable [MeasurableSpace Ω]

/-- A precondition at init, on the ray's axes and rates, the interpretation of the stated assumptions, the node, the
    law, its inputs and its output's size. -/
abbrev Precond (Ω : Type*) [MeasurableSpace Ω] :=
  Finset String → (String → ℝ) → (String → Prop) → Node Ω → Measure Ω → Inputs Ω → (ℝ → ℕ) → Prop

end TensorEngine.AbsInt

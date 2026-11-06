/- The node of the init composition: one op as the engine reads it, its executed op and constant map, and the
   precondition a kind's obligation is stated under. -/
import TensorEngine.AbsInt.Draws
import TensorEngine.AbsInt.Net
import TensorEngine.AbsInt.Stated
import TensorEngine.Proofs.RuleCheck.BridgeRule

namespace TensorEngine.AbsInt

open Rules MeasureTheory

variable {Ω : Type*}

/-- One op as the engine reads it (`op`: its forward rule's inputs), the executed op (weights drawn from `ω`), the
    explicit constant map and law map from its inputs' certificates, and the first fact its constants need of them
    that is missing (`missingFact`, e.g. an entry fourth moment; `none`: all present), which makes the transfer
    UNKNOWN with that reason (classical: a reason for proofs, not computed on a concrete graph), and the kind's
    stated assumptions its precondition discharges (`discharged`; only the attend, softmax and norm preconditions
    pin it, every other node keeps `[]`). -/
structure Node (Ω : Type*) where
  op : FOp
  exec : ℝ → Ω → List (ℕ → ℝ) → ℕ → ℝ
  κ : List Cert → ℝ × Option ℝ × ℝ
  law : List Cert → Law := fun _ => {}
  missingFact : List Cert → Option String := fun _ => none
  discharged : List String := []

/-- The sources the op draws itself (its kind's `drawOf`): its parameter's name when the parameter's init has a random
    part, `none` (untracked) for a draw that is no parameter (a dropout mask) or an unnamed parameter, else `[]`.
    Sound where the kind's precondition makes `exec` read the draw only through the inputs and this parameter's
    source (`Node.facts_of_outMeas`, a linear op's rows). -/
def _root_.TensorEngine.Rules.FOp.src (o : FOp) : Option (List String) :=
  match drawOf o.op.kind, o.p with
  | some .noise, _ => none
  | some .param, some ⟨some _, _, _⟩ => o.op.paramName.map ([·])
  | _, _ => some []

/-- The stated assumptions the node's certificate rests on: its kind's (`statedOf`, the primitive's `assumes`, which
    `Primitive.stated` reports to `Derivation.stated` unless a variant overrides it) but those its precondition
    discharges. -/
def Node.stated (n : Node Ω) : List String := (statedOf n.op.op.kind).filter (· ∉ n.discharged)

variable [MeasurableSpace Ω]

/-- A precondition at init, on the ray's axes and rates, the interpretation of the stated assumptions, the sources'
    σ-algebras, the node, the law, its inputs and its output's size. -/
abbrev Precond (Ω : Type*) [MeasurableSpace Ω] :=
  Finset String → (String → ℝ) → (String → Prop) → (String → ℝ → MeasurableSpace Ω) → Node Ω → Measure Ω →
    Inputs Ω → (ℝ → ℕ) → Prop

end TensorEngine.AbsInt

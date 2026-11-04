/- The per-kind obligations' shape: a primitive kind's transfer is sound under a precondition (which fixes the
   node's executed op and constant map), along every ray. With one for each node's kind and its precondition holding
   there, the composition theorems apply (`absint_of_kinds`, `absint_step_of_kinds`). -/
import TensorEngine.AbsInt.Step

namespace TensorEngine.AbsInt

open Rules MeasureTheory

variable {Ω : Type*} [MeasurableSpace Ω]

/-- A precondition at init: on the node, the law, the network and the node's output tensor. -/
abbrev Precond (Ω : Type*) [MeasurableSpace Ω] := Node Ω → Measure Ω → Net Ω → ℕ → Prop

/-- A precondition at step t: also on the declaration, the update and the step-t network. -/
abbrev StepPrecond (Ω : Type*) [MeasurableSpace Ω] :=
  UpdateDecl → StepNode Ω → Measure Ω → Update Ω → Net Ω → Net Ω → ℕ → Prop

/-- Kind `kind`'s transfer is sound at init wherever `pre` holds. -/
def KindSound (kind : String) (pre : Precond Ω) : Prop :=
  ∀ (A : Finset String) (r : String → ℝ), (∀ a, 0 ≤ r a) → ∀ n μ X out, n.op.op.kind = kind → pre n μ X out →
    n.Sound A r μ X out

/-- Kind `kind`'s transfer is sound at step t wherever `pre` holds. -/
def StepKindSound (kind : String) (pre : StepPrecond Ω) : Prop :=
  ∀ (A : Finset String) (r : String → ℝ), (∀ a, 0 ≤ r a) → ∀ d n μ U X0 X out, n.op.op.kind = kind →
    pre d n μ U X0 X out → n.Sound A r d μ U X0 X out

variable {A : Finset String} {r : String → ℝ}

/-- **Init soundness from per-kind obligations**: `absint_init_sound` with each node's local soundness from its
    kind's obligation and its precondition at the node. -/
theorem absint_of_kinds (hr : ∀ a, 0 ≤ r a) (μ : Measure Ω) (X : Net Ω) (nodes : List (Node Ω))
    (env final : List Cert) (h : certRun env nodes = some final)
    (henv : ∀ i (hi : i < env.length), Holds A r (X.q μ i) env[i])
    (hcomp : ∀ k (hk : k < nodes.length), X.Computes (env.length + k) nodes[k].op.inputs nodes[k].exec)
    (hkind : ∀ k (hk : k < nodes.length), ∃ pre, KindSound nodes[k].op.op.kind pre ∧ pre nodes[k] μ X (env.length + k)) :
    propagate (env.map (·.exp)) (nodes.map Node.rule) = some (final.map (·.exp)) ∧
      ∀ i (hi : i < final.length), Holds A r (X.q μ i) final[i] :=
  absint_init_sound μ X nodes env final h henv hcomp fun k hk =>
    let ⟨_, hs, hp⟩ := hkind k hk
    hs A r hr _ μ X _ rfl hp

/-- **Step-t soundness from per-kind obligations.** -/
theorem absint_step_of_kinds (hr : ∀ a, 0 ≤ r a) (d : UpdateDecl) (μ : Measure Ω) (U : Update Ω)
    (hU : d.Sat A r μ U) (X0 X : Net Ω) (nodes : List (StepNode Ω)) (env final : List StepVal)
    (h : stepRun d env nodes = some final) (henv : ∀ i (hi : i < env.length), StepHolds A r μ X0 X i env[i])
    (hcomp0 : ∀ k (hk : k < nodes.length), X0.Computes (env.length + k) nodes[k].op.inputs nodes[k].exec)
    (hcomp : ∀ k (hk : k < nodes.length), X.Computes (env.length + k) nodes[k].op.inputs nodes[k].execT)
    (hkind : ∀ k (hk : k < nodes.length),
      ∃ pre, StepKindSound nodes[k].op.op.kind pre ∧ pre d nodes[k] μ U X0 X (env.length + k)) :
    ∀ i (hi : i < final.length), StepHolds A r μ X0 X i final[i] :=
  absint_step_sound d μ U hU X0 X nodes env final h henv hcomp0 hcomp fun k hk =>
    let ⟨_, hs, hp⟩ := hkind k hk
    hs A r hr d _ μ U X0 X _ rfl hp

end TensorEngine.AbsInt

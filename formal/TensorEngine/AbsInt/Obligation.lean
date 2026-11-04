/- The per-kind obligation at init: a primitive kind's transfer is locally sound wherever a precondition on the
   node's own data holds (it fixes the executed op and the constant map), along every ray. With one for each node's
   kind and its precondition holding there, the composition theorem applies (`absint_of_kinds`). -/
import TensorEngine.AbsInt.Compose

namespace TensorEngine.AbsInt

open Rules MeasureTheory

variable {Ω : Type*} [MeasurableSpace Ω]

/-- A precondition at init, on the ray's axes and rates, the interpretation of the stated assumptions, the node, the
    law, its inputs and its output's size. -/
abbrev Precond (Ω : Type*) [MeasurableSpace Ω] :=
  Finset String → (String → ℝ) → (String → Prop) → Node Ω → Measure Ω → Inputs Ω → (ℝ → ℕ) → Prop

/-- Kind `kind`'s transfer is locally sound wherever `pre` holds, under any interpretation of the stated
    assumptions (which `pre` may read). -/
def KindSound (kind : String) (pre : Precond Ω) : Prop :=
  ∀ (A : Finset String) (r : String → ℝ), (∀ a, 0 ≤ r a) → ∀ (asm : String → Prop) n μ ins od,
    n.op.op.kind = kind → pre A r asm n μ ins od → n.LocalSound A r asm μ ins od

variable {A : Finset String} {r : String → ℝ} {asm : String → Prop}

/-- **Init soundness from per-kind obligations**: `absint_init_sound` with each node's local soundness from its
    kind's obligation and its precondition on the node's inputs in `X`. -/
theorem absint_of_kinds (hr : ∀ a, 0 ≤ r a) (μ : Measure Ω) (X : Net Ω) (nodes : List (Node Ω)) (env : List Cert)
    (final : List (Except String Cert)) (h : certRun env nodes = some final)
    (henv : ∀ i (hi : i < env.length), Conc A r asm μ (X.dim i) (X.val i) env[i])
    (hcomp : ∀ k (hk : k < nodes.length), X.Computes (env.length + k) nodes[k].op.inputs nodes[k].exec)
    (hkind : ∀ k (hk : k < nodes.length), ∃ pre, KindSound nodes[k].op.op.kind pre ∧
      pre A r asm nodes[k] μ (X.inputs nodes[k].op.inputs) (X.dim (env.length + k))) :
    (∀ i (hi : i < final.length), ConcE A r asm μ (X.dim i) (X.val i) final[i]) ∧
      ((∀ v ∈ final, ∃ c, v = .ok c) → ∃ es, propagate (env.map (·.exp)) (nodes.map Node.rule) = some es ∧
        List.Forall₂ (fun v e => ∃ c, v = .ok c ∧ c.exp = e) final es) :=
  absint_init_sound μ X nodes env final h henv hcomp fun k hk =>
    let ⟨_, hs, hp⟩ := hkind k hk
    hs A r hr asm _ μ _ _ rfl hp

end TensorEngine.AbsInt

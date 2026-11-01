/- Graph-level soundness: propagating exponents through a graph (a topologically ordered list of ops, each reading
   earlier tensors) with rules that are each locally sound gives every tensor a sound scale. Induction over the list.

   `forwardNode` makes an op's model rule (`Rules.forward`) a node: its output exponent is the max of the rule's terms,
   and the node fails if the rule fails or one of the `require_le` checks it made is violated (in the engine:
   `solve.evaluate` reports "violated: ..."). The per-op theorems (`Forward*.lean`) give local soundness for each
   op kind under the op's claim; `graph_sound` composes them. -/
import TensorEngine.Proofs.RuleCheck.Forward
import TensorEngine.Rules.Model
import TensorEngine.Proofs.RuleCheck.ModelSpec

namespace TensorEngine.Rules

open Exp

variable {A : Finset String} {r : String → ℝ}

/-- One op of a graph, abstractly: the tensors it reads (indices of earlier tensors) and its rule from their
    exponents to its output's (`none`: the rule fails, or a requirement it checks is violated). -/
structure GNode where
  inputs : List Nat
  rule : List Exp → Option Exp

/-- Propagate exponents in graph order: `env` holds the exponents of the tensors so far (the graph inputs first);
    each node appends its output's. `none` if a node reads a tensor not yet computed, or its rule fails. -/
def propagate (env : List Exp) : List GNode → Option (List Exp)
  | [] => some env
  | node :: nodes => do
    let es ← node.inputs.mapM (env[·]?)
    let e ← node.rule es
    propagate (env ++ [e]) nodes

/-- A node is sound for the given input and output quantities: whenever the inputs have scales `es`, the output
    has the scale the rule computes. -/
def LocalSound (A : Finset String) (r : String → ℝ) (node : GNode) (qIn : List (ℝ → ℝ)) (qOut : ℝ → ℝ) : Prop :=
  ∀ es e, node.rule es = some e → List.Forall₂ (fun q e => Upper A r q e) qIn es → Upper A r qOut e

theorem mapM_getElem_forall₂ (env : List Exp) (q : Nat → ℝ → ℝ)
    (henv : ∀ i (hi : i < env.length), Upper A r (q i) env[i]) :
    ∀ (ins : List Nat) (es : List Exp), ins.mapM (env[·]?) = some es →
      List.Forall₂ (fun q e => Upper A r q e) (ins.map q) es := by
  intro ins
  induction ins with
  | nil => intro es h; simp at h; subst h; exact List.Forall₂.nil
  | cons i ins ih =>
    intro es h
    simp only [List.mapM_cons, Option.bind_eq_bind] at h
    cases hi : env[i]? with
    | none => simp [hi] at h
    | some e =>
      cases hrest : ins.mapM (env[·]?) with
      | none => simp [hi, hrest] at h
      | some es' =>
        simp [hi, hrest] at h
        subst h
        obtain ⟨hlt, rfl⟩ := List.getElem?_eq_some_iff.mp hi
        exact List.Forall₂.cons (henv i hlt) (ih es' hrest)

/-- **Graph soundness.** If the graph inputs have their scales and every node is locally sound for the quantities of
    its inputs and output (tensor `env.length + k` is node k's output), then every tensor's quantity has the scale
    propagation computes. -/
theorem graph_sound (q : Nat → ℝ → ℝ) :
    ∀ (nodes : List GNode) (env final : List Exp), propagate env nodes = some final →
      (∀ i (hi : i < env.length), Upper A r (q i) env[i]) →
      (∀ k (hk : k < nodes.length), LocalSound A r nodes[k] (nodes[k].inputs.map q) (q (env.length + k))) →
      ∀ i (hi : i < final.length), Upper A r (q i) final[i] := by
  intro nodes
  induction nodes with
  | nil =>
    intro env final h henv _
    simp only [propagate, Option.some.injEq] at h
    subst h
    exact henv
  | cons node nodes ih =>
    intro env final h henv hloc
    simp only [propagate, Option.bind_eq_bind] at h
    cases hes : node.inputs.mapM (env[·]?) with
    | none => simp [hes] at h
    | some es =>
      cases he : node.rule es with
      | none => simp [hes, he] at h
      | some e =>
        simp only [hes, he, Option.bind_some] at h
        have hnew : Upper A r (q env.length) e := by
          have := hloc 0 (by simp)
          simp only [List.getElem_cons_zero, add_zero] at this
          exact this es e he (mapM_getElem_forall₂ env q henv node.inputs es hes)
        refine ih (env ++ [e]) final h ?_ ?_
        · intro i hi
          simp only [List.length_append, List.length_singleton] at hi
          by_cases hlt : i < env.length
          · rw [List.getElem_append_left hlt]; exact henv i hlt
          · have hi' : i = env.length := by omega
            subst hi'
            simpa using hnew
        · intro k hk
          have := hloc (k + 1) (by simp; omega)
          simp only [List.getElem_cons_succ] at this
          simpa [List.length_append, Nat.add_assoc, Nat.add_comm 1 k] using this

/-- Without a pretrained weight's grown part (`pretrainedShape p = false`: the weight has an update, no random part
    or no grown part) the model's `forward` is the primitive's forward alone. -/
theorem forward_of_noGrown {p : Option ParamScales} (h : pretrainedShape p = false) (op : OpInfo) (xs : List Exp)
    (ctx : Ctx) : forward op xs p ctx = forwardPrim op xs p ctx := by
  cases p with
  | none => simp [forward]
  | some q =>
    obtain ⟨σ, μ, g⟩ := q
    cases σ <;> cases μ <;> cases g <;> simp_all [forward, pretrainedShape]

/-- The node of an op's forward rule (the model of `rules.forward`): the max of its terms, provided every
    `require_le` check it made holds (componentwise `≤`). -/
def forwardNode (op : OpInfo) (inputs : List Nat) (p : Option ParamScales) (ctx : Ctx) : GNode where
  inputs := inputs
  rule es := match (forward op es p ctx).run {} with
    | .ok (ts, eff) => if eff.requires.all (fun b => b.1.le b.2) then maxList ts else none
    | .error _ => none

theorem forwardNode_ok {op : OpInfo} {inputs : List Nat} {p : Option ParamScales} {ctx : Ctx} {es : List Exp}
    {e : Exp} (h : (forwardNode op inputs p ctx).rule es = some e) :
    ∃ ts eff, (forward op es p ctx).run {} = .ok (ts, eff) ∧ (∀ b ∈ eff.requires, b.1.le b.2 = true) ∧
      maxList ts = some e := by
  unfold forwardNode at h
  simp only at h
  cases hr : (forward op es p ctx).run {} with
  | error _ => rw [hr] at h; cases h
  | ok v =>
    obtain ⟨ts, eff⟩ := v
    rw [hr] at h
    simp only at h
    split_ifs at h with hall
    · exact ⟨ts, eff, rfl, fun b hb => List.all_eq_true.mp hall b hb, h⟩

/-- Example of local soundness from a per-op theorem: a linear op at init, with its weight's and multiplier's
    scales and its claim (claims.LINEAR_INIT_FORWARD) holding for the actual quantities, is a sound node. -/
theorem localSound_linear_init (hr : ∀ a, 0 ≤ r a) (op : OpInfo) (hk : op.kind = "linear") (i : Nat)
    (σ k : Exp) (μ g : Option Exp) (ctx : Ctx) (hf : ctx.factor = some k)
    (hng : pretrainedShape (some ⟨some σ, μ, g⟩) = false)
    (hcoh : initCoherent op ctx.assumptions = false) (qx qy s2 kk n : ℝ → ℝ) (hs2 : Upper A r s2 σ) (hkk : Upper A r kk k)
    (hn : ∀ N : ℝ, 1 ≤ N → n N = N ^ val A r (fans op).1) (h0 : Nonneg s2 ∧ Nonneg qx ∧ Nonneg kk)
    (hid : ∀ N : ℝ, 1 ≤ N → qy N = kk N * s2 N * (n N * qx N)) :
    LocalSound A r (forwardNode op [i] (some ⟨some σ, μ, g⟩) ctx) [qx] qy := by
  intro es e he hes
  obtain ⟨ts, eff, hrun, _, hmax⟩ := forwardNode_ok he
  rw [forward_of_noGrown hng] at hrun
  cases hes with
  | cons hx hrest =>
    cases hrest
    obtain ⟨m, hm, hU⟩ := forward_linear_init_sound hr op hk _ σ k [] μ g ctx hf hcoh {} ts eff hrun qy s2 qx kk n hs2 hx
      hkk hn h0 hid
    rw [hm] at hmax
    cases hmax
    exact hU

end TensorEngine.Rules

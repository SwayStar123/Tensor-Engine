/- The composition theorem, proved once: abstract interpretation over a graph is sound when every node's transfer is
   (`absRun_sound`, any domain). Its init instance (`absint_init_sound`): certificates whose exponents are the
   engine's forward propagation (`propagate` over `forwardNode`, the generated rules) and whose explicit constants
   bound every executed tensor's expected mean square. -/
import TensorEngine.AbsInt.Cert
import TensorEngine.AbsInt.Net
import TensorEngine.Proofs.RuleCheck.BridgeRule
import TensorEngine.Proofs.RuleCheck.Graph

namespace TensorEngine.AbsInt

open Rules Exp MeasureTheory

section generic

variable {D E : Type*}

/-- Abstract interpretation in graph order: each node (its input indices, its transfer) appends its output's value;
    `none` if a node reads a value not yet computed or its transfer fails. -/
def absRun (env : List D) : List (List ℕ × (List D → Option D)) → Option (List D)
  | [] => some env
  | node :: nodes => do
    let ds ← node.1.mapM (env[·]?)
    let d ← node.2 ds
    absRun (env ++ [d]) nodes

theorem mapM_getElem_forall₂ (env : List D) (γ : ℕ → D → Prop) (henv : ∀ i (hi : i < env.length), γ i env[i]) :
    ∀ (ins : List ℕ) (ds : List D), ins.mapM (env[·]?) = some ds → List.Forall₂ γ ins ds := by
  intro ins
  induction ins with
  | nil => intro ds h; simp at h; subst h; exact List.Forall₂.nil
  | cons i ins ih =>
    intro ds h
    simp only [List.mapM_cons, Option.bind_eq_bind] at h
    cases hi : env[i]? with
    | none => simp [hi] at h
    | some d =>
      cases hrest : ins.mapM (env[·]?) with
      | none => simp [hi, hrest] at h
      | some ds' =>
        simp [hi, hrest] at h
        subst h
        obtain ⟨hlt, rfl⟩ := List.getElem?_eq_some_iff.mp hi
        exact List.Forall₂.cons (henv i hlt) (ih ds' hrest)

/-- **Abstract interpretation is sound.** If `γ` holds at the inputs and every node's transfer is locally sound
    (tensor `env.length + k` is node k's output), `γ` holds at every tensor of the run. -/
theorem absRun_sound (γ : ℕ → D → Prop) :
    ∀ (nodes : List (List ℕ × (List D → Option D))) (env final : List D), absRun env nodes = some final →
      (∀ i (hi : i < env.length), γ i env[i]) →
      (∀ k (hk : k < nodes.length) ds d, List.Forall₂ γ nodes[k].1 ds → nodes[k].2 ds = some d →
        γ (env.length + k) d) →
      ∀ i (hi : i < final.length), γ i final[i] := by
  intro nodes
  induction nodes with
  | nil =>
    intro env final h henv _
    simp only [absRun, Option.some.injEq] at h
    subst h
    exact henv
  | cons node nodes ih =>
    intro env final h henv hloc
    simp only [absRun, Option.bind_eq_bind] at h
    cases hds : node.1.mapM (env[·]?) with
    | none => simp [hds] at h
    | some ds =>
      cases hd : node.2 ds with
      | none => simp [hds, hd] at h
      | some d =>
        simp only [hds, hd, Option.bind_some] at h
        have hnew : γ env.length d := by
          simpa using hloc 0 (by simp) ds d (mapM_getElem_forall₂ env γ henv node.1 ds hds) hd
        refine ih (env ++ [d]) final h (fun i hi => ?_) (fun k hk => ?_)
        · simp only [List.length_append, List.length_singleton] at hi
          by_cases hlt : i < env.length
          · rw [List.getElem_append_left hlt]; exact henv i hlt
          · have hi' : i = env.length := by omega
            subst hi'
            simpa using hnew
        · have := hloc (k + 1) (by simp; omega)
          simp only [List.getElem_cons_succ] at this
          simpa [List.length_append, Nat.add_assoc, Nat.add_comm 1 k] using this

theorem mapM_getElem_map (f : D → E) (env : List D) :
    ∀ ins : List ℕ, ins.mapM ((env.map f)[·]?) = (ins.mapM (env[·]?)).map (List.map f) := by
  intro ins
  induction ins with
  | nil => rfl
  | cons i ins ih =>
    simp only [List.mapM_cons, Option.bind_eq_bind, ih]
    rw [List.getElem?_map]
    cases env[i]? <;> cases ins.mapM (env[·]?) <;> simp

/-- A run whose transfers commute with `f` maps to the run on the images. -/
theorem absRun_map (f : D → E) :
    ∀ (nodes : List (List ℕ × (List D → Option D))) (nodes' : List (List ℕ × (List E → Option E))) (env : List D),
      List.Forall₂ (fun n n' => n'.1 = n.1 ∧ ∀ ds, n'.2 (ds.map f) = (n.2 ds).map f) nodes nodes' →
      absRun (env.map f) nodes' = (absRun env nodes).map (List.map f) := by
  intro nodes nodes' env h
  induction h generalizing env with
  | nil => rfl
  | @cons n n' _ _ hn _ ih =>
    obtain ⟨hin, hrule⟩ := hn
    simp only [absRun, Option.bind_eq_bind, hin, mapM_getElem_map]
    cases hds : n.1.mapM (env[·]?) with
    | none => rfl
    | some ds =>
      simp only [Option.map_some, Option.bind_some, hrule]
      cases hd : n.2 ds with
      | none => rfl
      | some d =>
        simp only [Option.map_some, Option.bind_some]
        rw [← ih (env ++ [d])]
        simp

end generic

theorem propagate_eq_absRun : ∀ (nodes : List GNode) (env : List Exp),
    propagate env nodes = absRun env (nodes.map fun g => (g.inputs, g.rule)) := by
  intro nodes
  induction nodes with
  | nil => intro env; rfl
  | cons g nodes ih =>
    intro env
    simp only [propagate, absRun, List.map_cons, ih]

variable {Ω : Type*}

/-- One op as the engine reads it (`op`: its forward rule's inputs), the executed op (weights drawn from `ω`), the
    explicit constant map from its inputs' certificates, and the stated assumptions its transfer rests on. -/
structure Node (Ω : Type*) where
  op : FOp
  exec : ℝ → Ω → List (ℕ → ℝ) → ℕ → ℝ
  κ : List Cert → ℝ × Option ℝ × ℝ
  stated : List String := []

/-- The engine's forward rule for the node (`forwardNode`, the generated rules). -/
def Node.rule (n : Node Ω) : GNode := forwardNode n.op.op n.op.inputs n.op.p n.op.ctx

/-- The node's transfer: the engine's exponent, the node's constants, its and its inputs' stated assumptions. -/
def Node.transfer (n : Node Ω) (cs : List Cert) : Option Cert :=
  (n.rule.rule (cs.map (·.exp))).map fun e => Cert.of e (n.κ cs) (n.stated ++ cs.flatMap (·.stated))

/-- The certificates of a graph's tensors (inputs `env` first). -/
def certRun (env : List Cert) (nodes : List (Node Ω)) : Option (List Cert) :=
  absRun env (nodes.map fun n => (n.op.inputs, n.transfer))

variable [MeasurableSpace Ω] (A : Finset String) (r : String → ℝ)

/-- Local soundness: when tensor `out` executes the node, its transfer maps certificates holding at the inputs to one
    holding at `out`. -/
def Node.Sound (μ : Measure Ω) (X : Net Ω) (out : ℕ) (n : Node Ω) : Prop :=
  X.Computes out n.op.inputs n.exec → ∀ cs c, List.Forall₂ (fun j c => Holds A r (X.q μ j) c) n.op.inputs cs →
    n.transfer cs = some c → Holds A r (X.q μ out) c

variable {A r}

/-- **The engine's forward rules compose soundly at init.** For a graph executed by `X` (node k computes tensor
    `env.length + k`), with every node locally sound and the inputs within their certificates, the certificate run
    succeeds exactly as the engine's forward propagation does, its exponents are that propagation's, and every
    executed tensor's expected mean square lies within its certificate (explicit constants and threshold). -/
theorem absint_init_sound (μ : Measure Ω) (X : Net Ω) (nodes : List (Node Ω)) (env final : List Cert)
    (h : certRun env nodes = some final) (henv : ∀ i (hi : i < env.length), Holds A r (X.q μ i) env[i])
    (hcomp : ∀ k (hk : k < nodes.length), X.Computes (env.length + k) nodes[k].op.inputs nodes[k].exec)
    (hloc : ∀ k (hk : k < nodes.length), nodes[k].Sound A r μ X (env.length + k)) :
    propagate (env.map (·.exp)) (nodes.map Node.rule) = some (final.map (·.exp)) ∧
      ∀ i (hi : i < final.length), Holds A r (X.q μ i) final[i] := by
  refine ⟨?_, absRun_sound (fun j c => Holds A r (X.q μ j) c) _ env final h henv fun k hk cs c hcs hc => ?_⟩
  · rw [propagate_eq_absRun, List.map_map]
    refine (absRun_map (·.exp) _ _ env ?_).trans (by rw [← certRun, h])
    rw [List.forall₂_map_left_iff, List.forall₂_map_right_iff]
    refine List.forall₂_same.mpr fun n _ => ⟨rfl, fun cs => ?_⟩
    simp only [Function.comp, Node.transfer, Option.map_map]
    cases n.rule.rule (cs.map (·.exp)) <;> rfl
  · simp only [List.length_map] at hk
    simp only [List.getElem_map] at hcs hc
    exact hloc k hk (hcomp k hk) cs c hcs hc

end TensorEngine.AbsInt

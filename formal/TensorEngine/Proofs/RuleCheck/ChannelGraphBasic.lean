/- The part of `Proofs/RuleCheck/ChannelGraph.lean` with the lemmas that use neither the proven claims nor the rule
   model. -/
import TensorEngine.Proofs.RuleCheck.DeltaBasic
import TensorEngine.Proofs.RuleCheck.ForwardBasic
import TensorEngine.Rules.Values

set_option linter.unusedSimpArgs false
set_option linter.deprecated false
set_option maxHeartbeats 4000000

namespace TensorEngine.Rules

open Exp

variable {A : Finset String} {r : String → ℝ}

/-! ### graphs over any kind of value -/

structure VNode (V : Type) where
  inputs : List Nat
  rule : List V → Option V

def propagateV {V : Type} (env : List V) : List (VNode V) → Option (List V)
  | [] => some env
  | node :: nodes => do
    let vs ← node.inputs.mapM (env[·]?)
    let v ← node.rule vs
    propagateV (env ++ [v]) nodes

def LocalSoundV {V Q : Type} (R : Q → V → Prop) (node : VNode V) (qIn : List Q) (qOut : Q) : Prop :=
  ∀ vs v, node.rule vs = some v → List.Forall₂ R qIn vs → R qOut v

theorem mapM_getElem_forall₂V {V Q : Type} (R : Q → V → Prop) (env : List V) (q : Nat → Q)
    (henv : ∀ i (hi : i < env.length), R (q i) env[i]) :
    ∀ (ins : List Nat) (vs : List V), ins.mapM (env[·]?) = some vs → List.Forall₂ R (ins.map q) vs := by
  intro ins
  induction ins with
  | nil => intro vs h; simp at h; subst h; exact List.Forall₂.nil
  | cons i ins ih =>
    intro vs h
    simp only [List.mapM_cons, Option.bind_eq_bind] at h
    cases hi : env[i]? with
    | none => simp [hi] at h
    | some v =>
      cases hrest : ins.mapM (env[·]?) with
      | none => simp [hi, hrest] at h
      | some vs' =>
        simp [hi, hrest] at h
        subst h
        obtain ⟨hlt, rfl⟩ := List.getElem?_eq_some_iff.mp hi
        exact List.Forall₂.cons (henv i hlt) (ih vs' hrest)

/-- **Graph soundness over any value type**: the induction of `graph_sound`, for any semantic relation R between
    real quantities and propagated values. -/
theorem graph_soundV {V Q : Type} (R : Q → V → Prop) (q : Nat → Q) :
    ∀ (nodes : List (VNode V)) (env final : List V), propagateV env nodes = some final →
      (∀ i (hi : i < env.length), R (q i) env[i]) →
      (∀ k (hk : k < nodes.length), LocalSoundV R nodes[k] (nodes[k].inputs.map q) (q (env.length + k))) →
      ∀ i (hi : i < final.length), R (q i) final[i] := by
  intro nodes
  induction nodes with
  | nil =>
    intro env final h henv _
    simp only [propagateV, Option.some.injEq] at h
    subst h
    exact henv
  | cons node nodes ih =>
    intro env final h henv hloc
    simp only [propagateV, Option.bind_eq_bind] at h
    cases hes : node.inputs.mapM (env[·]?) with
    | none => simp [hes] at h
    | some vs =>
      cases he : node.rule vs with
      | none => simp [hes, he] at h
      | some v =>
        simp only [hes, he, Option.bind_some] at h
        have hnew : R (q env.length) v := by
          have := hloc 0 (by simp)
          simp only [List.getElem_cons_zero, add_zero] at this
          exact this vs v he (mapM_getElem_forall₂V R env q henv node.inputs vs hes)
        refine ih (env ++ [v]) final h ?_ ?_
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

/- `ChangeVal` (a tensor's forward scale and its change per channel) is `Rules/Sweep.lean`'s. -/

/-- The terms emitted to channel `c`, read back by the channel `c'` (`deltaChannels`'s `into`). -/
theorem filter_map_tag (c c' : String) (l : List Exp) :
    ((l.map fun e => (c, e)).filter (·.1 == c')).map (·.2) = if c = c' then l else [] := by
  induction l with
  | nil => simp
  | cons e l ih => by_cases h : c = c' <;> simp_all

/-- Its real quantities: the second moment and the change's mean square per channel (shared, local, prop,
    prop_grown). -/
abbrev ChangeQ := (ℝ → ℝ) × (ℝ → ℝ) × (ℝ → ℝ) × (ℝ → ℝ) × (ℝ → ℝ)

def ChangeR (A : Finset String) (r : String → ℝ) (q : ChangeQ) (v : ChangeVal) : Prop :=
  Upper A r q.1 v.1 ∧ OptScale A r q.2.1 v.2.1 ∧ OptScale A r q.2.2.1 v.2.2.1 ∧ OptScale A r q.2.2.2.1 v.2.2.2.1 ∧
    OptScale A r q.2.2.2.2 v.2.2.2.2

theorem optScale_of_upperSum (hr : ∀ a, 0 ≤ r a) {q : ℝ → ℝ} {ts : List Exp} (h : UpperSum A r q ts)
    (n : Nonneg q) : OptScale A r q (maxList ts) := by
  cases hm : maxList ts with
  | none =>
    have : ts = [] := by cases ts with
      | nil => rfl
      | cons e es => simp [maxList] at hm
    subst this
    intro N hN
    obtain ⟨C, hC⟩ := h
    have := hC N hN
    simp at this
    exact le_antisymm this (n N hN)
  | some m => exact upper_of_upperSum hr h hm

theorem forall₂_map_fst {qIn : List ChangeQ} {vs : List ChangeVal} (h : List.Forall₂ (ChangeR A r) qIn vs) :
    List.Forall₂ (fun q e => Upper A r q e) (qIn.map (·.1)) (vs.map (·.1)) := by
  induction h with
  | nil => exact List.Forall₂.nil
  | cons hqv _ ih => exact List.Forall₂.cons hqv.1 ih

end TensorEngine.Rules

/- A whole-draw flip suffices for depth. It asks the slice question with every coordinate selected, so
   neither the class partition nor the additional scalar oddness filter enters the proof. -/
import TensorEngine.Proofs.Core.SliceParity
import TensorEngine.Core.Dependence

noncomputable section

namespace TensorEngine.Core.DepthTie

open Dependence

abbrev Value := List Nat → ℝ
abbrev Op := Option Value → List Value → Value

/-- The op's valued term and fixed environment in one layer. `coord` indexes the output in the term's box;
    `other` supplies the steps outside TermEval, subject to the same locality as `sliceParity_odd`. -/
structure Kernel where
  t : Term.Valued
  xs : List Term.Dims
  y : Term.Dims
  param : Bool
  pz : Bool
  ext : Nat → Nat
  coord : List Nat → Term.Coord
  inside : ∀ a, t.Box ext (coord a)
  buffer : Nat → Value
  noise : Nat → Value
  other : Nat → (Nat → Term.Tensor ℝ) → Term.Tensor ℝ
  locality : t.Local ext other
  scale : ℝ

namespace Kernel

variable (K : Kernel)

def env (w : Option Value) (x : List Value) : Term.Env ℝ :=
  { ext := K.ext, input := fun i => x.getD i 0, draw := K.noise
    leaf := fun n => if K.t.val n == .param then (if K.pz then 0 else w.getD 0) else K.buffer n }

def apply (w : Option Value) (x : List Value) : Value :=
  fun a => K.scale * K.t.evalWith (K.env w x) K.other (K.coord a)

def info := K.t.carries K.xs K.y K.param K.pz

private theorem odd {q : Term.Ask} {m : Nat} (h : K.t.oddAt q m = true)
    (hz : q.pz = true → K.pz = true)
    {w w' : Option Value} {x x' : List Value}
    (hw : w'.getD 0 = if q.tgt = .param then -(w.getD 0) else w.getD 0)
    (hx : ∀ i, x'.getD i 0 = if q.tgt = .input i ∨ q.tgt = .inputs then -(x.getD i 0) else x.getD i 0) :
    K.apply w' x' = -K.apply w x := by
  have hf : K.t.Flip q (fun _ _ => true) (K.env w x) (K.env w' x') := by
    refine ⟨rfl, rfl, ?_, ?_, ?_, ?_, ?_, ?_, ?_⟩
    · intro n i ls hn hno
      change x'.getD i 0 = x.getD i 0
      rw [hx, ite_eq_right]
      cases he : q.tgt <;> simp [Term.Valued.flipped, hn, he] at hno ⊢
      exact Ne.symm hno
    · intro n i ls hn hy _ c
      have target : q.tgt = .input i ∨ q.tgt = .inputs := by
        cases he : q.tgt <;> simp [Term.Valued.flipped, hn, he] at hy ⊢
        exact hy.symm
      simp only [env, hx, ite_eq_left target, Term.sgn, ↓reduceIte, neg_one_mul, Pi.neg_apply]
    · intro n ls hn hno
      by_cases hp : (K.t.val n == .param) = true
      · have ht : q.tgt ≠ .param := by
          intro ht
          simp [Term.Valued.flipped, ht, hn, hp] at hno
        simp [env, hp, hw, ht]
      · simp [env, hp]
    · intro hq n ls _ hp
      have beq : (K.t.val n == .param) = true := by
        rw [hp]
        rfl
      simp [env, beq, hz hq]
      rfl
    · intro n ls hn hy _ c
      cases ht : q.tgt <;> simp [Term.Valued.flipped, ht, hn] at hy
      cases he : K.pz <;> simp [env, Term.sgn, hy, he, hw, ht]
    all_goals
      intros
      rfl
  funext a
  have he := Term.Valued.sliceParity_odd hf K.locality h (K.inside a)
  simp [apply, he, Term.sgn]

/-- Every plain carry is odd in the indicated slot (none denotes the parameter). -/
theorem carry {k : Nat} {e : Option (Nat × Nat)} (h : (k, e) ∈ K.info.carry)
    {w w' : Option Value} {x x' : List Value}
    (hw : w'.getD 0 = if e = none then -(w.getD 0) else w.getD 0)
    (hx : ∀ i, x'.getD i 0 = if e.map Prod.fst = some i then -(x.getD i 0) else x.getD i 0) :
    K.apply w' x' = -K.apply w x := by
  obtain ⟨m, q, _, _, hm, _⟩ := Term.Valued.mem_carries h
  obtain ⟨ho, _, hp, hi⟩ := Term.Valued.mem_found hm
  apply K.odd ho
  all_goals
    cases e with
    | none =>
      obtain ⟨_, _, ht, hz⟩ := hp rfl
      simp_all
    | some a =>
      obtain ⟨ht, hz, _⟩ := hi a.1 a.2 rfl
      simp_all

theorem joint {k : Nat} {srcs : List (Nat × Nat)} (h : (k, srcs) ∈ K.info.joint)
    {w : Option Value} {x x' : List Value} (hx : ∀ i, x'.getD i 0 = -(x.getD i 0)) :
    K.apply w x' = -K.apply w x := by
  obtain ⟨m, _, _, _, ho, _⟩ := Term.Valued.mem_joint h
  exact K.odd ho id (by simp) (by simpa)

end Kernel

/-- Execution contract: each op with carries implements a valued term with those carry tables.
    Fidelity to the engine's `vt` and execution is graph data, not proved by matching tables.
    Other ops may be arbitrary functions of their listed arguments. -/
def Bound (ns : List Node) (f : Nat → Nat → Op) : Prop :=
  ∀ i n, ns[i]? = some n → (n.carry ≠ [] ∨ n.joint ≠ []) → ∀ l, ∃ K : Kernel,
    n.carry = K.info.carry ∧ n.joint = K.info.joint ∧ f i l = K.apply

end TensorEngine.Core.DepthTie

/- A reported floor must originate in an actual clamp or reciprocal root.
   Epsilon dominance travels independently of exact zeros of whole tensors. -/
import Mathlib.Data.List.Induction
import TensorEngine.Core.ScalarTerm

namespace TensorEngine.Core.Scalar

inductive Signal
  | floor (b : Bool)
  | dominated

def Seed (env : Env) (st : Array Fact) (n : Node) (event : Signal) : Prop :=
  let i := n.args.getD 0 st.size
  let x := atNode st i
  match n.op, event with
  | .clamp q, .floor b => (literal env.precision q).pos = b
  | .clamp q, .dominated => x.hasZeroSlice ∧ (literal env.precision q).pos
  | .co "rsqrt", .floor b => ∃ k rms, x.form = .shifted k rms b
  | .co "rsqrt", .dominated => ∃ k rms, x.form = .shifted k rms true ∧ (atNode st k).hasZeroSlice
  | _, _ => False

def Origin (env : Env) (ns : List Node) (event : Signal) :=
  ∃ pre n post, ns = pre ++ n :: post ∧ Seed env (facts env pre) n event

structure Carries (P : Signal → Prop) (a : Fact) : Prop where
  floor : ∀ b, a.floor = some b → P (.floor b)
  dominated : a.dominated → P .dominated

variable {P : Signal → Prop} {x y : Fact}

theorem Carries.extend {Q : Signal → Prop} (h : Carries P x) (le : ∀ e, P e → Q e) : Carries Q x :=
  ⟨fun b hb => le _ (h.floor b hb), fun hd => le _ (h.dominated hd)⟩

theorem Carries.combine (a : Carries P x) (b : Carries P y) : Carries P (Scalar.combine x y) := by
  constructor
  · intro flag h
    change x.floor.or y.floor = some flag at h
    cases e : x.floor with
    | none =>
      rw [e] at h
      exact b.floor _ h
    | some v =>
      rw [e] at h
      cases h
      exact a.floor _ e
  · exact fun h => (Bool.or_eq_true_iff.mp h).elim a.dominated b.dominated

theorem fold_carries {f : Fact → Nat → Fact} (args : List Nat) (a : Carries P x)
    (step : ∀ t i, Carries P t → Carries P (f t i)) : Carries P (args.foldl f x) := by
  induction args generalizing x with
  | nil => exact a
  | cons i rest ih => exact ih (step _ i a)

theorem transfer_carries {env st n}
    (h : ∀ i, Carries P (atNode st i)) (seed : ∀ e, Seed env st n e → P e) :
    Carries P (transfer env st n) := by
  have a := h (n.args.getD 0 st.size)
  have b := h (n.args.getD 1 st.size)
  have ab : Carries P (combine (atNode st (n.args.getD 0 st.size)) (atNode st (n.args.getD 1 st.size))) := a.combine b
  have bare : ∀ r safe, Carries P { range := r, safe } := fun _ _ => ⟨by simp, by simp⟩
  rcases n with ⟨op,args⟩
  cases op with
  | «alias» | stop => exact h _
  | fold =>
    simp only [transfer]
    split
    · exact bare _ _
    · exact h _
  | copy | radix => exact ⟨a.floor, a.dominated⟩
  | cat =>
    exact fold_carries (f := fun acc k => cat acc (atNode st k)) (args.drop 1) a
      (fun t k prev => ⟨(prev.combine (h k)).floor, (prev.combine (h k)).dominated⟩)
  | ein =>
    have c := fold_carries (P := P) (x := {range := {sign := positive}})
      (f := fun acc k => product st.size k acc (atNode st k)) args ⟨by simp, by simp⟩
      (fun t k prev => ⟨(prev.combine (h k)).floor, (prev.combine (h k)).dominated⟩)
    exact ⟨by simp [transfer], c.dominated⟩
  | clamp q =>
    constructor
    · intro flag eq
      exact seed _ (Option.some.inj eq)
    · intro dom
      exact seed _ (Bool.and_eq_true_iff.mp dom)
  | red =>
    simp only [transfer]
    split
    · exact ⟨by simp [reduce], a.dominated⟩
    · exact ⟨by simp [top], a.dominated⟩
  | sharedMul => exact ⟨ab.floor, ab.dominated⟩
  | co fn =>
    simp only [transfer]
    split <;> try contradiction
    all_goals try
      rename_i eq
      injection eq with name
      subst fn
    · exact ⟨by simp, by simp⟩
    · exact ⟨ab.floor, ab.dominated⟩
    · exact ⟨ab.floor, ab.dominated⟩
    · exact ⟨ab.floor, ab.dominated⟩
    · exact ⟨ab.floor, ab.dominated⟩
    · cases e : (atNode st (args.getD 0 st.size)).form with
      | shifted k rms floor =>
        simp only [List.getD] at e
        constructor
        · intro flag eq
          simp [reciprocalRoot,List.getD,e] at eq
          subst flag
          exact seed (.floor _) ⟨k,rms,e⟩
        · intro dom
          simp [reciprocalRoot,List.getD,e] at dom
          obtain ⟨z,rfl⟩ := dom
          exact seed .dominated ⟨k,rms,e,z⟩
      | _ =>
        simp only [List.getD] at e
        exact ⟨by simp [reciprocalRoot,List.getD,e], by simp [reciprocalRoot,List.getD,e]⟩
    · split
      · exact ⟨by simp [unary], a.dominated⟩
      · exact ⟨by simp [top], ab.dominated⟩
  | param _ fixed => cases fixed <;> exact ⟨by simp [transfer], by simp [transfer]⟩
  | _ => exact ⟨by simp [transfer,top], by simp [transfer,top]⟩

theorem signals_sound (e : Env) (ns : List Node) :
    ∀ i, Carries (Origin e ns) (atNode (facts e ns) i) := by
  induction ns using List.reverseRecOn with
  | nil =>
    intro i
    simp only [facts, List.foldl_nil, atNode]
    exact ⟨by simp [top], by simp [top]⟩
  | append_singleton pre n ih =>
    have old : ∀ i, Carries (Origin e (pre ++ [n])) (atNode (facts e pre) i) := by
      intro i
      apply (ih i).extend
      rintro event ⟨l,node,r,eq,w⟩
      exact ⟨l,node,r ++ [n],by simp [eq],w⟩
    have push : facts e (pre ++ [n]) = (facts e pre).push (transfer e (facts e pre) n) := by
      simp [facts, List.foldl_append]
    intro i
    rw [push, atNode, Array.getElem?_push]
    split
    · exact transfer_carries old (fun event h => ⟨pre,n,[],rfl,h⟩)
    · exact old i

end TensorEngine.Core.Scalar

/- A reported floor must originate in an actual clamp or reciprocal root.
   A reported RMS form needs the self-paired raw source, not a shifted numerator.
   Epsilon dominance travels independently of exact zeros of whole tensors. -/
import Mathlib.Data.List.Induction
import TensorEngine.Core.ScalarTerm

namespace TensorEngine.Core.Scalar

inductive Signal
  | floor (b : Bool)
  | dominated
  | rms

def Seed (env : Env) (st : Array Fact) (n : Node) (event : Signal) : Prop :=
  let i := n.args.getD 0 st.size
  let j := n.args.getD 1 st.size
  let x := atNode st i
  let y := atNode st j
  match n.op, event with
  | .clamp q, .floor b => (literal env.precision q).pos = b
  | .clamp q, .dominated => x.hasZeroSlice ∧ (literal env.precision q).pos
  | .co "rsqrt", .floor b => ∃ k rms, x.form = .shifted k rms b
  | .co "rsqrt", .dominated => ∃ k rms, x.form = .shifted k rms true ∧ (atNode st k).hasZeroSlice
  | .co "mul", .rms =>
    (x.raw ∧ y.form = .inverse i true) ∨ (y.raw ∧ x.form = .inverse j true)
  | _, _ => False

def Origin (env : Env) (ns : List Node) (event : Signal) :=
  ∃ pre n post, ns = pre ++ n :: post ∧ Seed env (facts env pre) n event

structure Carries (P : Signal → Prop) (a : Fact) : Prop where
  floor : ∀ b, a.floor = some b → P (.floor b)
  dominated : a.dominated → P .dominated

structure Backed (P : Signal → Prop) (a : Fact) : Prop extends Carries P a where
  rms : a.form = .normalized → P .rms

variable {P : Signal → Prop} {x y : Fact}

theorem Backed.extend {Q : Signal → Prop} (h : Backed P x) (le : ∀ e, P e → Q e) : Backed Q x :=
  ⟨⟨fun b hb => le _ (h.floor b hb), fun hd => le _ (h.dominated hd)⟩, fun hr => le _ (h.rms hr)⟩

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

/-- A power (`power`) carries its operands' signals: their combination without a floor, or none (`top`). -/
theorem Carries.power (a : Carries P x) (b : Carries P y) : Backed P (Scalar.power x y) := by
  unfold Scalar.power
  by_cases hs : (x.safe && y.safe && x.sign.pos && x.range.finite && y.range.finite) = true
  · simp only [hs, ite_true]
    exact ⟨⟨by simp, (a.combine b).dominated⟩, by simp [Scalar.combine]⟩
  · simp only [hs, ite_false, Bool.false_eq_true]
    exact ⟨⟨by simp [top], by simp [top]⟩, by simp [top]⟩

theorem fold_carries {f : Fact → Nat → Fact} (args : List Nat) (a : Carries P x)
    (step : ∀ t i, Carries P t → Carries P (f t i)) : Carries P (args.foldl f x) := by
  induction args generalizing x with
  | nil => exact a
  | cons i rest ih => exact ih (step _ i a)

theorem product_origin (i j : Nat) (a : Backed P x) (b : Backed P y)
    (seed : ((x.raw ∧ y.form = .inverse i true) ∨ (y.raw ∧ x.form = .inverse j true)) → P .rms) :
    Backed P (product i j x y) := by
  refine ⟨⟨(a.toCarries.combine b.toCarries).floor, (a.toCarries.combine b.toCarries).dominated⟩,?_⟩
  simp only [product]
  split <;> intro hx <;> try contradiction
  · split at hx <;> try contradiction
    rename_i e eq
    obtain ⟨h,r⟩ := Bool.and_eq_true_iff.mp eq
    exact seed (.inl ⟨r,by rwa [← eq_of_beq h]⟩)
  · split at hx <;> try contradiction
    rename_i e _ eq
    obtain ⟨h,r⟩ := Bool.and_eq_true_iff.mp eq
    exact seed (.inr ⟨r,by rwa [← eq_of_beq h]⟩)
  all_goals first | exact a.rms (by assumption) | exact b.rms (by assumption)

theorem transfer_backed {env st n}
    (h : ∀ i, Backed P (atNode st i)) (seed : ∀ e, Seed env st n e → P e) :
    Backed P (transfer env st n) := by
  let i := n.args.getD 0 st.size
  let j := n.args.getD 1 st.size
  have a := (h i).toCarries
  have b := (h j).toCarries
  have bare : ∀ r, Backed P { range := r } := fun _ => ⟨⟨by simp,by simp⟩,by simp⟩
  rcases n with ⟨op,args⟩
  cases op with
  | «alias» | stop => exact h _
  | fold =>
    simp only [transfer]
    split
    · exact ⟨⟨by simp,by simp⟩,by simp⟩
    · exact h _
  | copy | radix => exact ⟨⟨a.floor, a.dominated⟩, by simp [transfer]⟩
  | cat =>
    have c := fold_carries (f := fun acc k => cat acc (atNode st k)) (args.drop 1) a
      (fun t k prev => ⟨(prev.combine (h k).toCarries).floor,(prev.combine (h k).toCarries).dominated⟩)
    refine ⟨⟨c.floor, c.dominated⟩,?_⟩
    cases eq : args.drop 1 using List.reverseRecOn with
    | nil =>
      simp only [transfer,eq,List.foldl_nil]
      exact (h _).rms
    | append_singleton => simp [transfer,eq,List.foldl_append,cat,combine]
  | ein =>
    have c := fold_carries (P := P) (x := {range := {sign := positive}})
      (f := fun acc k => product st.size k acc (atNode st k)) args (bare _).toCarries
      (fun t k prev => ⟨(prev.combine (h k).toCarries).floor,(prev.combine (h k).toCarries).dominated⟩)
    exact ⟨⟨by simp [transfer], c.dominated⟩, by simp [transfer]⟩
  | clamp q =>
    refine ⟨⟨?_,?_⟩,by simp [transfer,normFloor]⟩
    · intro flag eq
      exact seed _ (Option.some.inj eq)
    · intro dom
      exact seed _ (Bool.and_eq_true_iff.mp dom)
  | red =>
    simp only [transfer]
    split
    · refine ⟨⟨by simp [reduce], a.dominated⟩,?_⟩
      simp only [reduce]
      split <;> simp
    · refine ⟨⟨by simp [top], a.dominated⟩,?_⟩
      split
      · simp only [reduce]
        split <;> simp
      · simp
  | sharedMul => exact ⟨⟨(a.combine b).floor, (a.combine b).dominated⟩,by simp [transfer,combine]⟩
  | co fn =>
    simp only [transfer]
    split <;> try contradiction
    all_goals try
      rename_i eq
      injection eq with name
      subst fn
    · exact ⟨⟨by simp,by simp⟩,by simp⟩
    · refine ⟨⟨(a.combine b).floor, (a.combine b).dominated⟩,?_⟩
      simp only [add]
      split <;> simp
    · refine ⟨⟨(a.combine b).floor, (a.combine b).dominated⟩,?_⟩
      simp only [add]
      split <;> simp
    · exact product_origin _ _ (h _) (h _) (seed .rms)
    · exact ⟨⟨(a.combine b).floor, (a.combine b).dominated⟩, by simp [divide, combine]⟩
    · exact a.power b
    · cases e : (atNode st (args.getD 0 st.size)).form with
      | shifted k rms floor =>
        simp only [List.getD] at e
        refine ⟨⟨?_,?_⟩,by simp [reciprocalRoot,List.getD,e]⟩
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
        exact ⟨⟨by simp [reciprocalRoot,List.getD,e],by simp [reciprocalRoot,List.getD,e]⟩,by simp [reciprocalRoot,List.getD,e]⟩
    · split
      · refine ⟨⟨by simp [unary], a.dominated⟩,?_⟩
        simp only [unary]
        split <;> simp
      · exact ⟨⟨by simp [top],(a.combine b).dominated⟩,by simp [top]⟩
  | param _ fixed => cases fixed <;> exact ⟨⟨by simp [transfer],by simp [transfer]⟩,by simp [transfer]⟩
  | _ => exact ⟨⟨by simp [transfer,top],by simp [transfer,top]⟩,by simp [transfer,top]⟩

theorem signals_sound (e : Env) (ns : List Node) :
    ∀ i, Backed (Origin e ns) (atNode (facts e ns) i) := by
  induction ns using List.reverseRecOn with
  | nil =>
    intro i
    simp [facts, atNode]
    exact ⟨⟨by simp [top],by simp [top]⟩,by simp [top]⟩
  | append_singleton pre n ih =>
    have old : ∀ i, Backed (Origin e (pre ++ [n])) (atNode (facts e pre) i) := by
      intro i
      apply (ih i).extend
      rintro event ⟨l,node,r,eq,w⟩
      exact ⟨l,node,r ++ [n],by simp [eq],w⟩
    have push : facts e (pre ++ [n]) = (facts e pre).push (transfer e (facts e pre) n) := by
      simp [facts, List.foldl_append]
    intro i
    rw [push, atNode, Array.getElem?_push]
    split
    · exact transfer_backed old (fun event h => ⟨pre,n,[],rfl,h⟩)
    · exact old i

end TensorEngine.Core.Scalar

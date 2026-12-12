/- Structural witnesses for the whole pair reply. The labelled input layouts
   and alignments, mask literals and count bindings come from the codec. -/
import Mathlib.Data.List.Induction
import TensorEngine.Proofs.Core.ScalarKeys

namespace TensorEngine.Core.Scalar

inductive Trace (seed : List Nat) : List Layout → Nat → Prop
  | start {i} : i ∈ seed → Trace seed [] i
  | retained {ls l i} : Trace seed ls i → Trace seed (l :: ls) i
  | renamed {ls l i k old} : l.rename = some (k, old) → i ∈ old →
      Trace seed ls k → Trace seed (l :: ls) i

theorem retained_sound (shapes : List Layout) {i : Nat} (h : i ∈ retained shapes) :
    Trace (shapes.getLast?.map (·.keys) |>.getD []) shapes i := by
  unfold retained at h
  generalize (shapes.getLast?.map (·.keys) |>.getD []) = seed at *
  induction shapes generalizing i with
  | nil => exact .start h
  | cons l ls ih =>
    rw [List.foldr_cons] at h
    split at h
    · rename_i k old eq
      split at h
      · rename_i found
        rcases List.mem_append.mp h with m | m
        · exact .renamed eq m (ih (List.contains_iff_mem.mp found))
        · exact .retained (ih m)
      · exact .retained (ih h)
    · exact .retained (ih h)

/-- Rank data for an actual top-k: each visible group occurs at a slot below the requested count. -/
def SelectionSlots (size : Nat → Nat) (chosen : Nat → Nat → Prop) (q : Nat) : Guard → Prop
  | .selected n r => (∀ a, r = some a → 0 < size a) ∧
      ∃ read : Nat → Nat, ∀ k, chosen q k → ∃ j < size n, read j = k
  | _ => True

/-- A decoder on the returned finite extent covers all visible keys.
    A grouped key has two coordinates, the selection slot and the offset. -/
def BoundedKeys (size : Nat → Nat) (chosen : Nat → Nat → Prop) (q : Nat) (g : Guard) : Prop :=
  match g.cap with
  | [] => True
  | [n] => ∃ read : Nat → Nat, ∀ k, sees size chosen q k g → ∃ i < size n, read i = k
  | [n,r] => ∃ read : Nat → Nat → Nat, ∀ k, sees size chosen q k g →
      ∃ i < size n, ∃ j < size r, read i j = k
  | _ => False

theorem guard_bound (size : Nat → Nat) (chosen : Nat → Nat → Prop) (q : Nat) (g : Guard)
    (sel : SelectionSlots size chosen q g) : BoundedKeys size chosen q g := by
  cases g with
  | window n pos =>
    refine ⟨fun i => q-i, fun k h => ?_⟩
    exact ⟨q-k,window_cap size chosen q k n pos h⟩
  | selected n group =>
    obtain ⟨valid,read,all⟩ := sel
    cases group with
    | none => exact ⟨read, all⟩
    | some r =>
      refine ⟨fun i j => size r * read i + j, fun k h => ?_⟩
      obtain ⟨i,hi,e⟩ := all (k / size r) h
      refine ⟨i, hi, k % size r, Nat.mod_lt _ (valid r rfl), ?_⟩
      dsimp
      rw [e]
      exact Nat.div_add_mod _ _
  | _ => trivial

inductive Pattern (p : Array Node) (s : Array Layout) : Pair → Prop
  | none : Pattern p s .plain
  | unknown : Pattern p s .unknown
  | mask {m out i c key query sh} :
      p.back? = some m → maskedInput p m = some (i,c) → s.back? = some out →
      out.keys = [key] → out.queries.head? = some query → s[c]? = some sh →
      Pattern p s (.mask i ((selected p s c key).getD (guardOf key query sh.pred)))
  | weights {i x k sink out} :
      normalizedRow p (s.map (·.labels)) (p.size - 1) = some (x,k,sink) →
      s.back? = some out → out.keys = [k] → plainLogits p x k →
      (inputAt p x = some i ∨ ∃ n c, p[x]? = some n ∧ maskedInput p n = some (i,c)) →
      Pattern p s (.weights i sink)
  | weighted {a b x y out i j} :
      p.back? = some ⟨.ein,[a,b]⟩ → s[a]? = some x → s[b]? = some y → s.back? = some out →
      Scalar.weighted x y out → inputAt p a = some i → inputAt p b = some j →
      Pattern p s (.weighted i j)
  | unary {a i fn} :
      p.back? = some ⟨.co fn,[a]⟩ → inputAt p a = some i →
      Pattern p s (.point i .lost (if preservesZero fn then .narrowed else .lost))
  | bias {a b i action} :
      p.back? = some ⟨.co "add",[a,b]⟩ → inputAt p a = some i →
      (action = .released ∨ action = .lost) → Pattern p s (.point i .kept action)

theorem project_sound {p s pair} (h : project p s = some pair) : Pattern p s pair := by
  simp only [project, Option.bind_eq_bind, Option.bind_eq_some_iff] at h
  obtain ⟨n,hn,out,ho,h⟩ := h
  split at h
  · rename_i x k sink eq
    simp only [Option.bind_eq_some_iff] at h
    obtain ⟨_,hg,h⟩ := h
    have hg' : out.keys = [k] ∧ plainLogits p x k := by
      by_cases good : out.keys == [k] && plainLogits p x k
      · simpa using good
      · simp [guard,good] at hg
    split at h
    · rename_i i direct
      cases h
      exact .weights eq ho hg'.1 hg'.2 (.inl direct)
    · simp only [Option.bind_eq_some_iff] at h
      obtain ⟨m,hm,⟨i,c⟩,em,h⟩ := h
      cases h
      exact .weights eq ho hg'.1 hg'.2 (.inr ⟨m,c,hm,em⟩)
  · split at h
    · rename_i i c eq
      split at h <;> try contradiction
      split at h <;> try contradiction
      rename_i key ke query tail qe
      simp only [Option.bind_eq_some_iff] at h
      obtain ⟨sh,hs,h⟩ := h
      cases h
      exact .mask hn eq ho (by assumption) (by simp [qe]) hs
    · split at h <;> try contradiction
      · rename_i a b eq
        simp only [Option.bind_eq_some_iff] at h
        obtain ⟨x,hx,y,hy,_,hg,i,hi,j,hj,h⟩ := h
        cases h
        apply Pattern.weighted hn hx hy ho _ hi hj
        by_contra bad
        simp [guard,bad] at hg
      · rename_i a b eq
        simp only [Option.bind_eq_some_iff] at h
        obtain ⟨v,hv,h⟩ := h
        split_ifs at h
        · simp only [Option.bind_eq_some_iff] at h
          obtain ⟨i,hi,h⟩ := h
          cases h
          exact .bias hn hi (.inl rfl)
        · simp only [Option.bind_eq_some_iff] at h
          obtain ⟨w,_,h⟩ := h
          split at h <;> try contradiction
          simp only [Option.bind_eq_some_iff] at h
          obtain ⟨u,_,h⟩ := h
          split at h <;> try contradiction
          simp only [Option.bind_eq_some_iff] at h
          obtain ⟨sh,_,h⟩ := h
          split at h <;> try contradiction
          simp only [Option.bind_eq_some_iff] at h
          obtain ⟨i,hi,h⟩ := h
          cases h
          apply Pattern.bias hn hi
          split <;> simp
      · simp only [Option.bind_eq_some_iff] at h
        obtain ⟨i,hi,h⟩ := h
        cases h
        exact .unary hn hi

/-- Positive extents refer to this actual row. The encoder supplies the
    alignment proof and the executed group sizes, not a guess from dim names. -/
structure RowContext where
  q : Nat
  keys : Nat
  size : Nat → Nat
  chosen : Nat → Nat → Prop
  positive : 0 < keys

/-- A held entry has a path from an input, preserving the physical pair
    through copies. Multiplication and shifts refer to actual operand paths.
    Absence of such a witness warrants no restriction. -/
inductive Path (ls : Array Layout) (ns : List Node) : Nat → Flow → Prop
  | unknown {k} : Path ls ns k .lost
  | input {k a r} : (ns[k]?.map Node.op) = some (.input a r) → Path ls ns k .source
  | param {k a fixed s} : ns[k]?.map Node.op = some (.param a fixed s) → Path ls ns k .free
  | datum {k r} : ns[k]?.map Node.op = some (.leaf r) →
    Path ls ns k (.fixed r.sign.pos r.sign.nonzero (r.sign.nn && r.sign.np))
  | literal {k q} : ns[k]?.map Node.op = some (.const q) →
    Path ls ns k (.fixed (decide (0 < q)) (q != 0) (q == 0))
  | copy {k n f} : ns[k]? = some n →
    (n.op = .stop ∨ ((n.op = .copy ∨ n.op = .patch ∨ n.op = .radix) ∧
      samePairs (ls[n.args.getD 0 k]?.getD default) (ls[k]?.getD default))) →
    Path ls ns (n.args.getD 0 k) f → Path ls ns k f
  | mul {k n f g} : ns[k]? = some n → (n.op = .co "mul" ∨ n.op = .sharedMul) →
    Path ls ns (n.args.getD 0 k) f → Path ls ns (n.args.getD 1 k) g → Path ls ns k (f.timesBy g)
  | add {k n f g} : ns[k]? = some n → n.op = .co "add" →
    Path ls ns (n.args.getD 0 k) f → Path ls ns (n.args.getD 1 k) g → Path ls ns k (f.add g)
  | div {k n f p z} : ns[k]? = some n → n.op = .co "div" →
    Path ls ns (n.args.getD 0 k) f → Path ls ns (n.args.getD 1 k) (.fixed p true z) →
    Path ls ns k (f.scale p true)
  | cat {k n l old} : ns[k]? = some n → n.op = .cat →
    (ls[k]?.getD default).rename = some (l, old) →
    (l ∈ (ls[k]?.getD default).keys ∨ l ∈ (ls[k]?.getD default).queries) →
    (∀ i ∈ n.args, Path ls ns i .source) → Path ls ns k (.splice ((ls[k]?.getD default).keys.contains l))
  | remove {k args how axes loc one groups ne} :
    ns[k]? = some ⟨.red how axes loc one groups ne,args⟩ →
    Path ls ns (args.getD 0 k) .source →
    (∃ l ∈ (ls[args.getD 0 k]?.getD default).keys, l ∈ axes) →
    (ls[k]?.getD default).keys = [] → Path ls ns k .reduced

theorem advance_sound {ls ns} {st : Array Flow} {n}
    (prev : ∀ i, Path ls ns i (st[i]?.getD .lost)) (atPos : ns[st.size]? = some n) :
    Path ls ns st.size (advance ls st n) := by
  rcases n with ⟨op,args⟩
  have link := congrArg (Option.map Node.op) atPos
  cases op with
  | input => exact .input link
  | param => exact .param link
  | leaf => exact .datum link
  | const => exact .literal link
  | stop => exact .copy atPos (.inl rfl) (prev _)
  | sharedMul => exact .mul atPos (.inr rfl) (prev _) (prev _)
  | copy | patch | radix =>
    simp only [advance]
    split
    · exact .copy atPos (.inr ⟨by simp,by assumption⟩) (prev _)
    · exact .unknown
  | co fn =>
    simp only [advance]
    split <;> try contradiction
    all_goals try
      rename_i eq
      injection eq with name
      subst fn
    · exact .mul atPos (.inl rfl) (prev _) (prev _)
    · exact .add atPos rfl (prev _) (prev _)
    · split
      · rename_i eq
        exact .div atPos rfl (prev _) (eq ▸ prev (args.getD 1 st.size))
      · exact .unknown
    · exact .unknown
  | cat =>
    simp only [advance]
    split
    · rename_i l old e
      split
      · rename_i ok
        simp only [Bool.and_eq_true, List.all_eq_true, beq_iff_eq,
          Bool.or_eq_true, List.contains_iff_mem] at ok
        exact .cat atPos rfl e ok.2 fun i hi => (ok.1 i hi) ▸ prev i
      · exact .unknown
    · exact .unknown
  | red =>
    simp only [advance]
    split
    · rename_i ok
      simp only [Bool.and_eq_true, beq_iff_eq, List.any_eq_true,
        List.contains_iff_mem, List.isEmpty_iff] at ok
      exact .remove atPos (ok.1.1 ▸ prev (args.getD 0 st.size)) ok.1.2 ok.2
    · exact .unknown
  | _ => exact .unknown

theorem paths {ls : Array Layout} {ns pre : List Node} (hpre : pre <+: ns) :
    ∀ i, Path ls ns i ((flows ls pre)[i]?.getD .lost) := by
  induction pre using List.reverseRecOn with
  | nil => exact fun _ => .unknown
  | append_singleton pre n ih =>
    obtain ⟨post,rfl⟩ := hpre
    simp only [List.append_assoc] at *
    have old := ih ⟨_,rfl⟩
    have size : (flows ls pre).size = pre.length := by
      clear old ih
      induction pre using List.reverseRecOn <;> simp_all [flows,List.foldl_append]
    intro i
    have step : flows ls (pre ++ [n]) = (flows ls pre).push (advance ls (flows ls pre) n) := by
      simp [flows,List.foldl_append]
    rw [step,Array.getElem?_push]
    split
    · rename_i h
      subst i
      exact advance_sound old (by simp [size])
    · exact old i

theorem flow_sound (ls : Array Layout) (ns : List Node) :
    Path ls ns ((flows ls ns).size - 1) ((flows ls ns).back?.getD .lost) := by
  rw [Array.back?_eq_getElem?]
  exact paths (List.prefix_refl _) _

def CorrectKeys (p : Program) (s : List Layout) (own masked empty : Bool) (r : KeyReply) : Prop :=
  Path s.toArray p.nodes ((flows s.toArray p.nodes).size - 1) r.flow ∧
  Pattern p.nodes.toArray s.toArray r.pair ∧
  (∀ i ∈ r.kept, Trace (s.getLast?.map (·.keys) |>.getD []) s i) ∧
  (∀ l ∈ r.axes, ∃ d ∈ s, l ∈ d.keys ∨ l ∈ d.queries) ∧
  (∀ i g, r.pair = .mask i g → ∀ ctx : RowContext,
    (own → ctx.q < ctx.keys) → (∀ n, g = .window n true → 0 < ctx.size n) →
    SelectionSlots ctx.size ctx.chosen ctx.q g →
    (r.empty = false → masked = false ∧ ∃ k < ctx.keys, sees ctx.size ctx.chosen ctx.q k g) ∧
    BoundedKeys ctx.size ctx.chosen ctx.q g) ∧
  (∀ i sink, r.pair = .weights i sink → r.empty = false → empty = false ∧ sink = false)

theorem keyReply_sound (p : Program) (s : List Layout) (own masked empty : Bool) :
    CorrectKeys p s own masked empty (keyReply p s own masked empty) := by
  unfold CorrectKeys keyReply
  dsimp only
  generalize he : project p.nodes.toArray s.toArray = e
  have pattern : Pattern p.nodes.toArray s.toArray (e.getD (if p.nodes.any (fun n =>
      match n.op with | .mask | .co "div" | .unsupported => true | _ => false)
      then .unknown else .plain)) := by
    cases e with
    | none =>
      rw [Option.getD_none]
      split
      · exact .unknown
      · exact .none
    | some a => exact project_sound he
  refine ⟨flow_sound _ _, ?_, fun _ h => retained_sound _ h, ?_, ?_, ?_⟩
  · exact pattern
  · intro l h
    generalize (e.getD _) = pair at h
    split at h
    · generalize e : s[(_ : Nat)]? = r at h
      cases r with
      | none => simp [show (default : Layout).keys = [] from rfl, show (default : Layout).queries = [] from rfl] at h
      | some a =>
        refine ⟨a,List.mem_of_getElem? e,?_⟩
        exact (List.mem_append.mp h).imp List.mem_of_mem_take List.mem_of_mem_take
    · cases s with
      | nil => simp [show (default : Layout).keys = [] from rfl, show (default : Layout).queries = [] from rfl] at h
      | cons a rest =>
        refine ⟨(a::rest).getLast (by simp),List.getLast_mem _,?_⟩
        simp only [List.getLast?_eq_getLast_of_ne_nil (by simp : a::rest ≠ []), Option.getD_some] at h
        exact (List.mem_append.mp h).imp List.mem_of_mem_take List.mem_of_mem_take
  · intro i g eq ctx aligned counts slots
    rw [eq]
    refine ⟨?_, guard_bound _ _ _ _ slots⟩
    simp only [Pair.empty, Bool.or_eq_false_iff, Bool.not_eq_false']
    exact fun h => ⟨h.1, row_witness g _ _ _ _ ctx.positive aligned counts h.2⟩
  · intro i sink eq
    rw [eq]
    exact Bool.or_eq_false_iff.mp

end TensorEngine.Core.Scalar

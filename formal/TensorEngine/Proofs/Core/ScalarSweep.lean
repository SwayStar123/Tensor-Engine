/- The complete first jet: an arbitrary input direction, two executions,
   and a chain-rule tangent. Tensors can be embedded in one additive group
   by padding. Shape-only moves and deterministic choices are kernel premises. -/
import TensorEngine.Proofs.Core.ScalarJet

namespace TensorEngine.Core.Scalar

structure Sample (A : Type) where
  x : A
  y : A
  d : A

namespace Sample

variable {A : Type} [AddCommGroup A]

def Good (x : Sample A) (slot : Nat) (a : Jet) := Sound a x.x x.y x.d slot

def fixed (x : Sample A) := x.x = x.y ∧ x.d = 0

def zero : Sample A := ⟨0,0,0⟩

def nil (x : Sample A) := x.x = 0 ∧ x.y = 0 ∧ x.d = 0

def unary (a x : Sample A) (p : Bool) :=
  ∃ f df : A → A, (p → f 0 = 0) ∧ df 0 = 0 ∧ x = ⟨f a.x, f a.y, df a.d⟩

def binary (a b x : Sample A) :=
  ∃ f df : A → A → A, f 0 0 = 0 ∧ df 0 0 = 0 ∧ x = ⟨f a.x b.x, f a.y b.y, df a.d b.d⟩

def bilinear (a b x : Sample A) :=
  ∃ f : A → A → A, (∀ v, f 0 v = 0) ∧ (∀ u, f u 0 = 0) ∧
    x = ⟨f a.x b.x, f a.y b.y, f a.d b.x + f a.x b.d⟩

def choose (g a b x : Sample A) :=
  (a.x = 0 → b.x = 0 → x.x = 0) ∧ (a.y = 0 → b.y = 0 → x.y = 0) ∧
  (g.x = g.y → a.x = a.y → b.x = b.y → x.x = x.y) ∧ (a.d = 0 → b.d = 0 → x.d = 0)

def leaf (s : Step) (slot i : Nat) (x : Sample A) :=
  (s.start.getD i false → x.x = 0) ∧ (s.finish.getD i false → x.y = 0) ∧
  (s.moved.getD i true = false → x.x = x.y) ∧ (slot ≠ i → x.d = 0)

/-- Sequential factor contraction or concatenation, including its initial value. -/
inductive Chain (v : Nat → Sample A) (init : Sample A → Prop)
    (step : Sample A → Sample A → Sample A → Prop) : List Nat → Sample A → Prop
  | start {x} : init x → Chain v init step [] x
  | snoc {args i a x} : Chain v init step args a → step a (v i) x → Chain v init step (args ++ [i]) x

variable {slot : Nat} {s : Step} {g x y z : Sample A} {a b c : Jet}

theorem top (ok : slot < s.start.length) : x.Good slot (unknownJet s) :=
  ⟨by simp [unknownJet], by simp [unknownJet], by simp [unknownJet],
    fun h => (h (List.mem_range.mpr ok)).elim⟩

theorem fixed_good (h : x.fixed) : x.Good slot { same := true } :=
  ⟨by simp, by simp, fun _ => h.1, fun _ => h.2⟩

theorem nil_good (h : x.nil) : x.Good slot nilJet :=
  ⟨fun _ => h.1, fun _ => h.2.1, fun _ => h.1.trans h.2.1.symm, fun _ => h.2.2⟩

theorem unary_good {p} (hx : x.Good slot a) (h : unary x z p) : z.Good slot (a.map p) := by
  obtain ⟨f,df,hf,hd,rfl⟩ := h
  exact Sound.map hx f df hf hd

theorem binary_good (hx : x.Good slot a) (hy : y.Good slot b) (h : binary x y z) :
    z.Good slot (a.join b) := by
  obtain ⟨f,df,hf,hd,rfl⟩ := h
  exact Sound.join hx hy f df hf hd

theorem bilinear_good (hx : x.Good slot a) (hy : y.Good slot b) (h : bilinear x y z) :
    z.Good slot (a.bilinear b) := by
  obtain ⟨f,l,r,rfl⟩ := h
  exact Sound.bilinear hx hy f l r

theorem choose_good (hg : g.Good slot c) (hx : x.Good slot a) (hy : y.Good slot b) (h : choose g x y z) :
    z.Good slot { a.join b with same := c.same && a.same && b.same } := by
  unfold Good at *
  constructor
  · intro hn
    obtain ⟨l,r⟩ := Bool.and_eq_true_iff.mp hn
    exact h.1 (hx.now l) (hy.now r)
  · intro hn
    obtain ⟨l,r⟩ := Bool.and_eq_true_iff.mp hn
    exact h.2.1 (hx.later l) (hy.later r)
  · simp only [Bool.and_eq_true]
    rintro ⟨⟨p,l⟩,r⟩
    exact h.2.2.1 (hg.same p) (hx.same l) (hy.same r)
  · simp only [Jet.join, List.mem_eraseDups, List.mem_append, not_or]
    exact fun h0 => h.2.2.2 (hx.dead h0.1) (hy.dead h0.2)

theorem chain_good {v : Nat → Sample A} {init step} {args} (r : Chain v init step args z)
    (atArg : Nat → Jet) (f : Jet → Jet → Jet)
    (first : ∀ t, init t → Good t slot a)
    (next : ∀ u v w i j, Good u slot i → Good v slot j → step u v w → Good w slot (f i j))
    (ok : ∀ i, (v i).Good slot (atArg i)) :
    z.Good slot (args.foldl (fun j k => f j (atArg k)) a) := by
  induction r with
  | start h => exact first _ h
  | snoc _ h ih =>
    rw [List.foldl_append, List.foldl_cons, List.foldl_nil]
    exact next _ _ _ _ _ ih (ok _) h

/-- Local kernel equations. A selection or step leaf is detached, but fixed only at
    identical inputs. A division is used only on the domain of the reciprocal. -/
def Equation (s : Step) (slot : Nat) (state : Sample A) (v : Nat → Sample A) (k : Nat) (n : Node) : Prop :=
  let x := v (n.args.getD 0 k)
  let y := v (n.args.getD 1 k)
  let z := v k
  match n.op with
  | .input i _ | .param i _ => leaf s slot i z
  | .const q => if q == 0 then z.nil else z.fixed
  | .leaf sign fixed => z.d = 0 ∧ (fixed = true → z.x = z.y) ∧ ((sign.nn && sign.np) = true → z.x = 0 ∧ z.y = 0)
  | .draw | .mask | .epsilon | .relation .. => z.fixed
  | .sel _ | .partialSel _ => (x.x = x.y → z.x = z.y) ∧ z.d = 0
  | .co "where" => choose x y (v (n.args.getD 2 k)) z
  | .co "sub" => binary x y z ∧ (x = y → z.nil)
  | .co "add" | .co "min" | .co "max" => binary x y z
  | .co "mul" | .sharedMul => bilinear x y z
  | .co "div" => ∃ inv, unary y inv false ∧ bilinear x inv z
  | .co "sq" => bilinear x x z
  | .co fn => if detached fn then (x.x = x.y → z.x = z.y) ∧ z.d = 0
      else n.args.length = 1 → unary x z (preservesZero fn)
  | .clamp q => unary x z (decide (q ≤ 0))
  | .red how _ _ _ _ nonempty => (nonempty || how == "sum") → unary x z true
  | .ein => Chain v fixed bilinear n.args z
  | .cat => Chain v nil binary n.args z
  | .stop => z.x = x.x ∧ z.y = x.y ∧ z.d = 0
  | .patch | .copy | .alias | .fold | .radix => unary x z true
  | .state => z = state
  | .loop => False
  | .unsupported => True

def read (s : Step) (st : Tape) (i : Nat) := st[i]?.getD (i, unknownJet s)

theorem mapped (hx : x.Good slot a) (h : unary x y true) : y.Good slot a := by
  simpa [Jet.map] using unary_good hx h

theorem propagate_good (valid : slot < s.start.length) (st : Tape) (v : Nat → Sample A)
    (ok : ∀ i, (v i).Good slot (read s st i).2) (state : Sample A) (hs : state.Good slot a)
    (same : ∀ i j, (read s st i).1 = (read s st j).1 → v i = v j)
    (n : Node) (h : Equation s slot state v st.size n) :
    (v st.size).Good slot (propagate s a st n).2 := by
  let i := n.args.getD 0 st.size
  let j := n.args.getD 1 st.size
  have hx := ok i
  have hy := ok j
  rcases n with ⟨op,args⟩
  cases op with
  | input k _ | param k _ =>
    simp only [Equation, leaf] at h
    exact ⟨h.1,h.2.1,fun p => h.2.2.1 (by simpa [propagate, Step.input] using p), fun p => h.2.2.2 (by simpa [propagate, Step.input] using p)⟩
  | const q =>
    simp only [Equation,propagate] at *
    split <;> split at h <;> first | contradiction | exact nil_good h | exact fixed_good h
  | leaf sign fixed =>
    simp only [Equation] at h
    obtain ⟨hd, hf, hz⟩ := h
    simp only [propagate]
    split
    · rename_i e
      obtain ⟨x0, y0⟩ := hz e
      exact nil_good ⟨x0, y0, hd⟩
    · exact ⟨by simp, by simp, fun p => hf p, fun _ => hd⟩
  | draw | mask | epsilon | relation => exact fixed_good h
  | sel | partialSel =>
    simp only [Equation] at h
    exact ⟨by simp [propagate], by simp [propagate], fun p => h.1 (Sound.same hx p), fun _ => h.2⟩
  | sharedMul => exact bilinear_good hx hy h
  | clamp => exact unary_good hx h
  | red how axes loc one groups ne =>
    simp only [Equation] at h
    simp only [propagate]
    split
    · exact top valid
    · rename_i hn
      have u := mapped hx (h (by cases ne <;> simp_all))
      split <;> exact u
  | ein => exact chain_good h _ Jet.bilinear (fun _ => fixed_good) (fun _ _ _ _ _ => bilinear_good) ok
  | cat => exact chain_good h _ Jet.join (fun _ => nil_good) (fun _ _ _ _ _ => binary_good) ok
  | stop =>
    simp only [Equation] at h
    exact ⟨fun p => h.1.trans (Sound.now hx p), fun p => h.2.1.trans (Sound.later hx p),
      fun p => h.1.trans ((Sound.same hx p).trans h.2.1.symm), fun _ => h.2.2⟩
  | patch | copy | «alias» | fold | radix => exact mapped hx h
  | state =>
    simp only [Equation] at h
    rw [h]
    exact hs
  | loop => exact False.elim h
  | unsupported => exact top valid
  | co fn =>
    simp only [Equation] at h
    split at h <;> try contradiction
    all_goals try
      rename_i eq
      injection eq with name
      subst fn
    · exact choose_good hx hy (ok _) h
    · simp only [propagate]
      split
      · rename_i eq
        exact nil_good (h.2 (same i j (eq_of_beq eq)))
      · exact binary_good hx hy h.1
    · exact binary_good hx hy h
    · exact binary_good hx hy h
    · exact binary_good hx hy h
    · exact bilinear_good hx hy h
    · obtain ⟨inv,h1,h2⟩ := h
      exact bilinear_good hx (unary_good hy h1) h2
    · exact bilinear_good hx hx h
    · simp only [propagate]
      split
      · rename_i hd
        rw [if_pos hd] at h
        exact ⟨by simp, by simp, fun p => h.1 (Sound.same hx p), fun _ => h.2⟩
      · rename_i hd
        rw [if_neg hd] at h
        split <;> try contradiction
        · rename_i e
          exact unary_good hx (h (by simpa using e))
        · exact top valid

/-- Each slot denotes one arbitrary perturbation, never a sum of test directions. -/
def Run (s : Step) (slot : Nat) (state : Sample A) (v : Nat → Sample A) (prog : List Node) : Prop :=
  Singletons prog v ∧ ∀ left n right, prog = left ++ n :: right → Equation s slot state v left.length n

theorem Run.prefix {prog : List Node} {last : Node} {state : Sample A} {v}
    (h : Run s slot state v (prog ++ [last])) : Run s slot state v prog := by
  constructor
  · intro i n hi
    apply h.1 i n
    rw [List.getElem?_append_left (List.getElem?_eq_some_iff.mp hi).choose]
    exact hi
  · exact fun l n r eq => h.2 l n (r ++ [last]) (by simp [eq])

theorem sweep_sound {prog : List Node} {state : Sample A} {v}
    (ok : slot < s.start.length) (h : Run s slot state v prog) (hs : state.Good slot a) :
    ∀ i, (v i).Good slot (read s (sweep s prog a) i).2 := by
  induction prog using List.reverseRecOn with
  | nil => exact fun i => top ok
  | append_singleton pre n ih =>
    let st := sweep s pre a
    have old := ih h.prefix
    obtain ⟨len,agree⟩ := aliases s a pre v h.prefix.1
    have size : st.size = pre.length := len
    have same (i : Nat) : v i = v (read s st i).1 := by
      unfold read
      cases eq : st[i]? with
      | none => rfl
      | some p => exact agree _ p eq
    have aliasEq : ∀ i j, (read s st i).1 = (read s st j).1 → v i = v j :=
      fun i j eq => (same i).trans ((congrArg v eq).trans (same j).symm)
    have push : sweep s (pre ++ [n]) a = st.push (propagate s a st n) := by
      simp [sweep, List.foldl_append, st]
    intro i
    rw [push, read, Array.getElem?_push]
    split
    · subst i
      exact propagate_good ok st v old state hs aliasEq n (by simpa only [size] using h.2 pre n [] rfl)
    · exact old i

/-- A kernel premise: a node with operands is a function of them, so its two executions agree where theirs do. -/
def Steady (v : Nat → Sample A) (prog : List Node) : Prop :=
  ∀ k n, prog[k]? = some n → n.args ≠ [] → (∀ a ∈ n.args, (v a).x = (v a).y) → (v k).x = (v k).y

/-- Either a direct execution, or the observation at any position of one
    recurrence. Inputs include the parameter slot. A state starts at zero. Each node is `Steady`. -/
inductive Execution (s : Step) (slot : Nat) : List Node → Sample A → Prop
  | direct {p : List Node} {n : Node} {v} :
      (p ++ [n]).filterMap nextState = [] →
      Run s slot zero v (p ++ [n]) → Steady v (p ++ [n]) → Execution s slot (p ++ [n]) (v p.length)
  | loop {p : List Node} {k j : Nat} {u : Nat → Sample A} {v : Nat → Nat → Sample A} :
      p.filterMap nextState = [] → u 0 = zero →
      (∀ m, Run s slot (u m) (v m) p) → (∀ m, Steady (v m) p) → (∀ m, v m k = u (m+1)) →
      ∀ m, Execution s slot (p ++ [⟨.loop, [k,j]⟩]) (v m j)

/-- All returned bits: value now, after, no finite change and zero directional
    derivative. The tape induction discharges the feedback step at every position. -/
theorem jet_sound {p : List Node} {o : Sample A} (valid : slot < s.start.length)
    (run : Execution s slot p o) : o.Good slot (jet s p) := by
  cases run with
  | @direct pre node v simple r =>
    have h := sweep_sound valid r (nil_good (x := zero) ⟨rfl,rfl,rfl⟩) pre.length
    have size : (sweep s pre nilJet).size = pre.length := (aliases s nilJet pre v r.prefix.1).1
    unfold jet
    rw [simple]
    simp only [sweep, List.foldl_append, List.foldl_cons, List.foldl_nil, read] at h size ⊢
    rw [Array.getElem?_push, size] at h
    simpa [size] using h
  | @loop body k j u v single start run _ next m =>
    refine feedback_sound s body k j slot (fun n => (u n).x) (fun n => (u n).y) (fun n => (u n).d)
      (fun n => (v n j).x) (fun n => (v n j).y) (fun n => (v n j).d) ?_ single m
    refine ⟨valid, by simp [start, zero], ?_⟩
    intro state n h
    have atStep := sweep_sound valid (run n) (a := state) h
    exact ⟨next n ▸ atStep k, atStep j⟩

theorem stillAt_of_still {prog : List Node} (h : still s prog = true) {k : Nat} {n : Node}
    (hk : prog[k]? = some n) : stillAt s n k = true :=
  List.all_eq_true.mp h (n, k) (List.mem_zipIdx_iff_getElem?.mpr hk)

theorem still_prefix {l r : List Node} (h : still s (l ++ r) = true) : still s l = true := by
  unfold still at h ⊢
  rw [List.zipIdx_append, List.all_append, Bool.and_eq_true] at h
  exact h.1

/-- On a run of a program reading nothing that moves, from a state that does not move, no node moves. -/
theorem run_still {prog : List Node} {state : Sample A} {v : Nat → Sample A} (h : still s prog = true)
    (run : Run s slot state v prog) (steady : Steady v prog) (hs : state.x = state.y) :
    ∀ k, k < prog.length → (v k).x = (v k).y := by
  intro k
  induction k using Nat.strongRecOn with
  | _ k ih =>
    intro hk
    obtain ⟨n, hn⟩ : ∃ n, prog[k]? = some n := ⟨_, List.getElem?_eq_getElem hk⟩
    have here : prog[k] = n := by simpa [List.getElem?_eq_getElem hk] using hn
    have split : prog = prog.take k ++ n :: prog.drop (k+1) := by
      rw [← here, List.getElem_cons_drop, List.take_append_drop]
    have eq := run.2 _ n _ split
    rw [List.length_take_of_le (Nat.le_of_lt hk)] at eq
    have hst := stillAt_of_still h hn
    unfold stillAt at hst
    rw [Bool.and_eq_true] at hst
    obtain ⟨hargs, hop⟩ := hst
    have generic : n.args ≠ [] → (v k).x = (v k).y := fun ne =>
      steady k n hn ne fun a ha =>
        have lt : a < k := of_decide_eq_true (List.all_eq_true.mp hargs a ha)
        ih a lt (Nat.lt_trans lt hk)
    rcases n with ⟨op, args⟩
    cases op
    case input i r => exact (eq.2.2.1 (by simpa using hop))
    case param i f => exact (eq.2.2.1 (by simpa using hop))
    case const q =>
      simp only [Equation] at eq
      split at eq
      · exact eq.1.trans eq.2.1.symm
      · exact eq.1
    case leaf sign fixed => exact eq.2.1 (by simpa using hop)
    case draw => exact eq.1
    case mask => exact eq.1
    case epsilon => exact eq.1
    case relation => exact eq.1
    case state =>
      simp only [Equation] at eq
      rw [eq]
      exact hs
    all_goals exact generic (by simpa using hop)

/-- `still`: an execution of a program reading nothing that moves does not change, whatever its divisors (no
    division's domain is used: each node is a function of its operands, `Steady`). -/
theorem still_sound {p : List Node} {o : Sample A} (h : still s p = true) (run : Execution s slot p o) :
    o.x = o.y := by
  cases run with
  | @direct pre node v _ r steady =>
    exact run_still h r steady rfl _ (by simp)
  | @loop body k j u v _ start run steady next m =>
    have last := stillAt_of_still h (k := body.length) (n := ⟨.loop, [k, j]⟩) (by simp)
    simp only [stillAt, List.all_cons, List.all_nil, Bool.and_true, Bool.and_eq_true, decide_eq_true_eq] at last
    have body_still := still_prefix h
    have fixed : ∀ m, (u m).x = (u m).y := by
      intro m
      induction m with
      | zero => rw [start]; rfl
      | succ m ih => rw [← next m]; exact run_still body_still (run m) (steady m) ih k last.1.1
    exact run_still body_still (run m) (steady m) (fixed m) j last.1.2

end Sample
end TensorEngine.Core.Scalar

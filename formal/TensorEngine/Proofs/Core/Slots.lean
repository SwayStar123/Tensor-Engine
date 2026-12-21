/- Soundness of the slot projection ('slots'). X is the varying slot or the product of all slots.
   A is the common padded tensor space. Fixed coefficients include the actual draw; raw nonlinear
   parameter maps and lookup ids are functions, not linear projections. As in ScalarAffine the
   interpretation of kernel instructions (including the activation registry) is the trust boundary. -/
import Mathlib.LinearAlgebra.BilinearMap
import Mathlib.Basic.Real.Basic
import Mathlib.Algebra.Order.BigOperators.Ring.Finset
import TensorEngine.Core.Slots

namespace TensorEngine.Core.Slots

variable {R X A : Type} [CommRing R] [AddCommGroup X] [Module R X] [AddCommGroup A] [Module R A]

def D.Holds (R : Type) [CommRing R] [Module R X] [Module R A] : D → (X → A) → Prop
  | .fixed, f => ∀ x y, f x = f y
  | .linear, f => ∃ L : X →ₗ[R] A, ∀ x, f x = L x
  | .odd, f => ∀ x, f (-x) = -f x
  | .even, f => ∀ x, f (-x) = f x
  | .unknown, _ => True

variable {d b : D} {f g : X → A}

theorem D.sum_sound (hf : Holds R d f) (hg : Holds R b g) (L M : A →ₗ[R] A) :
    Holds R (d.sum b) (fun x => L (f x) + M (g x)) := by
  cases d <;> cases b <;> simp only [sum, Holds] at * <;> try trivial
  · intro x y
    rw [hf x y, hg x y]
  · intro x
    rw [hf (-x) x, hg]
  · obtain ⟨F, h⟩ := hf
    obtain ⟨G, k⟩ := hg
    exact ⟨L.comp F + M.comp G, fun x => by simp [h, k]⟩
  · obtain ⟨F, h⟩ := hf
    simp [h, hg, add_comm]
  · obtain ⟨G, k⟩ := hg
    simp [hf, k, add_comm]
  · simp [hf, hg, add_comm]
  · intro x
    rw [hf, hg (-x) x]
  · simp [hf, hg]

theorem D.product_sound (hf : Holds R d f) (hg : Holds R b g) (M : A →ₗ[R] A →ₗ[R] A) :
    Holds R (d.product b) (fun x => M (f x) (g x)) := by
  cases d <;> cases b <;> simp only [product, Holds] at * <;> try trivial
  · intro x y
    rw [hf x y, hg x y]
  · obtain ⟨G, h⟩ := hg
    exact ⟨(M (f 0)).comp G, fun x => by rw [hf x 0, h]; rfl⟩
  · intro x
    rw [hf (-x) x, hg, map_neg]
  · intro x
    rw [hf (-x) x, hg]
  · obtain ⟨F, h⟩ := hf
    exact ⟨(M.flip (g 0)).comp F, fun x => by rw [hg x 0, h]; rfl⟩
  all_goals
    try obtain ⟨F, h⟩ := hf
    try obtain ⟨G, k⟩ := hg
    first
    | (simp_all; done)
    | intro x; rw [hg (-x) x, hf] <;> simp

theorem D.apply_sound (hf : Holds R d f) (u : A → A) {o : Bool}
    (hu : o = true → ∀ a, u (-a) = -u a) : Holds R (apply o d) (fun x => u (f x)) := by
  cases d <;> cases o <;> simp only [apply, Holds, ↓reduceIte, Bool.false_eq_true] at * <;> try trivial
  all_goals try exact fun x y => congrArg u (hf x y)
  · obtain ⟨F, h⟩ := hf
    simp [h, hu]
  all_goals simp [hf, hu]

open Scalar

theorem D.map_sound (hf : Holds R d f) (L : A →ₗ[R] A) : Holds R d (fun x => L (f x)) := by
  cases d <;> simp only [Holds] at *
  · exact fun x y => congrArg L (hf x y)
  · obtain ⟨F, h⟩ := hf
    exact ⟨L.comp F, fun x => by simp [h]⟩
  · simp [hf]
  · simp [hf]

section Laws
variable (R : Type) [CommRing R] [Module R X] [Module R A]

def Image (u v : X → A) := ∃ L : A →ₗ[R] A, v = fun x => L (u x)
def Plus (u v w : X → A) := ∃ L M : A →ₗ[R] A, w = fun x => L (u x) + M (v x)
def Times (u v w : X → A) := ∃ M : A →ₗ[R] A →ₗ[R] A, w = fun x => M (u x) (v x)
def Unary (odd : Bool) (u v : X → A) :=
  ∃ h : A → A, (odd = true → ∀ x, h (-x) = -h x) ∧ v = fun x => h (u x)

/-- A mask or reciprocal is a fixed function of the control operand. -/
def Weighted (c u w : X → A) := ∃ v, Unary false c v ∧ Times R v u w

inductive Folded (v : Nat → X → A) (step : (X → A) → (X → A) → (X → A) → Prop) (i : Nat) :
    List Nat → (X → A) → Prop
  | start {u} : Image R (v i) u → Folded v step i [] u
  | snoc {args j u w} : Folded v step i args u → step u (v j) w → Folded v step i (args ++ [j]) w

def Source (active mapped : Bool) (v : X → A) :=
  (active = false → ∀ x y, v x = v y) ∧
  (active = true → mapped = false → ∃ L : X →ₗ[R] A, ∀ x, v x = L x)

/-- Per-instruction contracts on the original Program, not on an unfolded expression. At a Fold the
    executor returns the current step (defn.run._Interpreter); the graph, not this node, repeats layers. -/
def Law (ns : Array Node) (e : Evidence) (a : Nat → Bool) (s : X → A)
    (v : Nat → X → A) (q : Nat) (n : Node) : Prop :=
  let i := n.args.headD q
  let j := n.args.getD 1 q
  let k := n.args.getD 2 q
  let u := v i
  let w := v j
  let z := v k
  let y := v q
  match n.op with
  | .input r _ => Source R (a r) (e.ids.contains r) y
  | .param r _ => Source R (a r) e.mapped y
  | .state => y = s
  | .loop => True
  | .alias | .stop | .copy | .radix | .patch => Image R u y
  | .fold => y = u
  | .cat => Folded R v (Plus R) i n.args.tail y
  | .ein => Folded R v (Times R) i n.args.tail y
  | .sharedMul => Times R u w y
  | .co fn =>
    ((fn = "add" ∨ fn = "sub") → Plus R u w y) ∧
    (fn = "mul" → Times R u w y) ∧ (fn = "sq" → Times R u u y) ∧
    (fn = "abs" → ∃ z, Times R u u z ∧ Unary false z y) ∧
    (fn = "div" → Weighted R w u y) ∧
    (fn = "where" → ∃ f g, Weighted R u w f ∧ Weighted R u z g ∧ Plus R f g y ∧
      (zero (node ns j) = true → Image R g y) ∧ (zero (node ns k) = true → Image R f y)) ∧
    ((fn = "neg" ∨ fn = "identity") → Image R u y) ∧
    (n.args.length = 1 → Unary (e.acts[q]?.getD default).1 u y) ∧
    (∀ x y, (∀ r ∈ n.args, v r x = v r y) → v q x = v q y)
  | .red how .. => ((how = "sum" ∨ how = "mean") → Image R u y) ∧ Unary false u y ∧ n.args.length = 1
  | .unsupported => n.args.length = 1 → Unary false u y
  | .sel .. | .partialSel .. | .clamp .. => Unary false u y
  | .const .. | .mask | .epsilon | .draw | .leaf .. | .relation .. => ∀ x x', y x = y x'

end Laws

theorem leaf_sound {a m} (h : Source R a m f) : D.Holds R (leaf a m) f := by
  cases a <;> cases m <;> simp [leaf, D.Holds, Source] at * <;> assumption

theorem unary_sound {o} (hf : d.Holds R f) (h : Unary o f g) : (D.apply o d).Holds R g := by
  obtain ⟨u, h, rfl⟩ := h
  exact D.apply_sound hf u h

theorem image_sound (hf : d.Holds R f) (h : Image R f g) : d.Holds R g := by
  obtain ⟨L, rfl⟩ := h
  exact D.map_sound hf L

theorem plus_sound {w} (hf : d.Holds R f) (hg : b.Holds R g) (h : Plus R f g w) :
    (d.sum b).Holds R w := by
  obtain ⟨L, M, rfl⟩ := h
  exact D.sum_sound hf hg L M

theorem times_sound {w} (hf : d.Holds R f) (hg : b.Holds R g) (h : Times R f g w) :
    (d.product b).Holds R w := by
  obtain ⟨M, rfl⟩ := h
  exact D.product_sound hf hg M

theorem weighted_sound {w} (hf : d.Holds R f) (hg : b.Holds R g) (h : Weighted R f g w) :
    ((D.apply false d).product b).Holds R w := by
  obtain ⟨v, h, m⟩ := h
  exact times_sound (unary_sound hf h) hg m

theorem folded_sound {v : Nat → X → A} {step i args} {st : Array D}
    (ih : ∀ i, (get st i).Holds R (v i)) (h : Folded R v step i args f) (op : D → D → D)
    (ok : ∀ {d b : D} {u w z}, D.Holds R d u → D.Holds R b w → step u w z → (op d b).Holds R z) :
    D.Holds R (args.foldl (fun d j => op d (get st j)) (get st i)) f := by
  induction h with
  | start h => exact image_sound (ih _) h
  | snoc _ h ind =>
    rw [List.foldl_append, List.foldl_cons, List.foldl_nil]
    exact ok ind (ih _) h

theorem transfer_sound {v : Nat → X → A} {ns e a s n} {st : Array D} (hs : D.Holds R d s)
    (ih : ∀ i, (get st i).Holds R (v i)) (law : Law R ns e a s v st.size n) :
    (transfer ns e a d st n).Holds R (v st.size) := by
  rcases n with ⟨op, args⟩
  cases op with
  | input | param => exact leaf_sound law
  | state => rw [show v st.size = s from law]; exact hs
  | loop => exact trivial
  | «alias» | stop | copy | radix | patch => exact image_sound (ih _) law
  | fold => rw [show v st.size = v (args.headD st.size) from law]; exact ih _
  | cat => exact folded_sound ih law D.sum plus_sound
  | ein => exact folded_sound ih law D.product times_sound
  | sharedMul => exact times_sound (ih _) (ih _) law
  | co fn =>
    obtain ⟨add, mul, sq, absLaw, div, choice, lin, unary, det⟩ := law
    simp only [transfer, beq_iff_eq, Bool.or_eq_true]
    split
    · exact plus_sound (ih _) (ih _) (add ‹_›)
    split
    · exact times_sound (ih _) (ih _) (mul (by assumption))
    split
    · exact times_sound (ih _) (ih _) (sq (by assumption))
    split
    · obtain ⟨_, m, u⟩ := absLaw (by assumption)
      exact unary_sound (times_sound (ih _) (ih _) m) u
    split
    · exact weighted_sound (ih _) (ih _) (div (by assumption))
    split
    · obtain ⟨_, _, u, w, sum, l, r⟩ := choice (by assumption)
      split
      · exact image_sound (weighted_sound (ih _) (ih _) w) (l ‹_›)
      split
      · exact image_sound (weighted_sound (ih _) (ih _) u) (r ‹_›)
      · exact plus_sound (weighted_sound (ih _) (ih _) u) (weighted_sound (ih _) (ih _) w) sum
    split
    · exact image_sound (ih _) (lin ‹_›)
    split
    · exact unary_sound (ih _) (unary ‹_›)
    split
    · rename_i h
      intro x y
      apply det
      intro r hr
      have hh := ih r
      rw [beq_iff_eq.mp (List.all_eq_true.mp h r hr)] at hh
      exact hh x y
    · exact trivial
  | red how =>
    obtain ⟨lin, h, size⟩ := law
    simp only [transfer, size, ↓reduceIte, beq_iff_eq, Bool.or_eq_true]
    split
    · exact image_sound (ih _) (lin ‹_›)
    · exact unary_sound (ih _) h
  | unsupported =>
    simp only [transfer, beq_iff_eq]
    split
    · exact unary_sound (ih _) (law ‹_›)
    · exact trivial
  | sel | partialSel | clamp => exact unary_sound (ih _) law
  | «const» | mask | epsilon | draw | leaf | relation => exact law

theorem sweep_sound {ns e a} {nodes : List Node} {v : Nat → X → A} {s : X → A} (hs : d.Holds R s)
    (h : ∀ l n r, nodes = l ++ n :: r → Law R ns e a s v l.length n) :
    (sweep ns e a d nodes).size = nodes.length ∧ ∀ i, (get (sweep ns e a d nodes) i).Holds R (v i) := by
  induction nodes using List.reverseRecOn with
  | nil => exact ⟨rfl, fun _ => by simp [get, sweep, D.Holds]⟩
  | append_singleton pre n ih =>
    obtain ⟨size, ok⟩ := ih (fun l z r eq => h l z (r ++ [n]) (by simp [eq]))
    have eq : sweep ns e a d (pre ++ [n]) =
        (sweep ns e a d pre).push (transfer ns e a d (sweep ns e a d pre) n) := by
      simp [sweep, List.foldl_append]
    rw [eq]
    refine ⟨by simp [size], ?_⟩
    intro i
    unfold get
    rw [Array.getElem?_push]
    split
    · subst i
      apply transfer_sound hs ok
      rw [size]
      exact h pre n [] rfl
    · exact ok i

def Laws (R : Type) [CommRing R] [Module R X] [Module R A] (p : Program) (e : Evidence)
    (a : Nat → Bool) (s : X → A) (v : Nat → X → A) :=
  ∀ l n r, p.nodes = l ++ n :: r → Law R p.nodes.toArray e a s v l.length n

/-- For a scan, any output position after any number of previous writes, allowing distinct
    input projections at every step. For ordinary programs the last node is the output. -/
def Executes (R : Type) [CommRing R] [Module R X] [Module R A] (p : Program) (e : Evidence)
    (a : Nat → Bool) (f : X → A) : Prop :=
  match p.nodes.getLast? with
  | some ⟨.loop, [next, out]⟩ =>
    ∃ (s : Nat → X → A) (v : Nat → Nat → X → A) (n : Nat), s 0 = 0 ∧
      (∀ j, Laws R p e a (s j) (v j)) ∧ (∀ j, s (j+1) = v j next) ∧ f = v n out
  | _ => ∃ v, Laws R p e a 0 v ∧ f = v (p.nodes.length - 1)

theorem degree_sound {p e a} (h : Executes R p e a f) : D.Holds R (degree p e a) f := by
  unfold degree
  unfold Executes at h
  split at h
  · rename_i next out eq
    rw [eq]
    obtain ⟨s,v,n,h0,hv,hnext,rfl⟩ := h
    have inv (k : D) (hz : D.Holds R k (0 : X → A)) (hk : get (run p e a k) next = k) :
        D.Holds R (get (run p e a k) out) (v n out) := by
      have loop (j : Nat) : D.Holds R k (s j) := by
        induction j with
        | zero => rwa [h0]
        | succ j ind =>
          rw [hnext]
          have step : D.Holds R (get (run p e a k) next) (v j next) :=
            (sweep_sound ind (hv j)).2 next
          rwa [hk] at step
      exact (sweep_sound (loop n) (hv n)).2 out
    simp only [scan, beq_iff_eq]
    split
    · exact inv .fixed (fun _ _ => rfl) ‹_›
    split
    · exact inv .linear ⟨0, fun _ => rfl⟩ ‹_›
    exact trivial
  · rename_i noLoop
    obtain ⟨v,hv,rfl⟩ := h
    split
    · rename_i _ _ eq
      exact (noLoop _ _ eq).elim
    · exact (sweep_sound (d := .unknown) (s := (0 : X → A)) (R := R) trivial hv).2 _

theorem individual_sound {p e i} (h : Executes R p e (· == i) f) :
    D.Holds R (individual p e i) f := degree_sound h

theorem D.flip (hf : d.Holds R f) (ho : d.negates = true) : ∀ x, f (-x) = -f x := by
  cases d <;> try contradiction
  · obtain ⟨L, hl⟩ := hf
    simp [hl]
  · exact hf

theorem joint_sound {p e} (h : Executes R p e (fun _ => true) f)
    (hj : joint p e = true) : ∀ x, f (-x) = -f x := by
  apply D.flip (degree_sound h)
  rw [joint, beq_iff_eq] at hj
  rw [hj]
  rfl

namespace Diagram

variable {t : Diagram}

/-- Dataflow paths, not a claim that two paths cannot cancel. In particular selection reads its
    condition even when its derivative there is zero. A unit weight is constant. -/
inductive Path (t : Diagram) (a : Nat) : Nat → Prop
  | input {l n r u} : t.p.nodes = l ++ n :: r → n.op = .input a u → Path t a l.length
  | param {l n r u} : t.p.nodes = l ++ n :: r → n.op = .param a u → Path t a l.length
  | via {l n r i} : t.p.nodes = l ++ n :: r → t.unitWeight n = false →
      i ∈ n.args → Path t a i → Path t a l.length

theorem support_sound (t : Diagram) (ns : List Node) (pre : ∃ rest, t.p.nodes = ns ++ rest) :
    (t.support ns).size = ns.length ∧ ∀ i a, a ∈ src (t.support ns) i → Path t a i := by
  induction ns using List.reverseRecOn with
  | nil => simp [support, src]
  | append_singleton l n ih =>
    obtain ⟨rest, eq⟩ := pre
    have e : t.p.nodes = l ++ n :: rest := by simpa using eq
    obtain ⟨sz, h⟩ := ih ⟨_, e⟩
    rw [show t.support (l ++ [n]) = (t.support l).push (t.sources (t.support l) n) by
      simp [support, List.foldl_append]]
    refine ⟨by simp [sz], ?_⟩
    intro i a
    unfold src
    rw [Array.getElem?_push]
    split
    · subst i
      rw [sz]
      simp only [Option.getD_some, sources]
      split
      · simp
      rename_i hu
      split
      · rename_i k u hn
        simp only [List.mem_singleton]
        rintro rfl
        exact .input e hn
      · rename_i k u hn
        simp only [List.mem_singleton]
        rintro rfl
        exact .param e hn
      · simp only [List.mem_eraseDups, List.mem_flatMap]
        rintro ⟨i,hi,ha⟩
        exact .via e (by simpa using hu) hi (h i a ha)
    · exact h i a

def Origin (t : Diagram) (l : Link) : Prop :=
  let n := t.atN l.site
  match l.mode with
  | .recurrent => ∃ a b, n.op = .loop ∧ n.args = [a,b] ∧ (t.atN l.value).op = .alias ∧
      t.ls l.value = t.ls b ∧ l.weight = l.site
  | .selection => n.op = .co "where" ∧ n.args.head? = some l.weight ∧ l.value ∈ n.args.tail
  | m => (if m = .point then n.op = .co "mul" ∨ n.op = .sharedMul else n.op = .ein) ∧
      (n.args = [l.value,l.weight] ∨ n.args = [l.weight,l.value])

theorem orientations_sound {q i j m l} (h : l ∈ t.orientations q i j m) :
    l = ⟨q,i,j,m⟩ ∨ l = ⟨q,j,i,m⟩ := by
  simp only [orientations] at h
  split_ifs at h <;> simp only [List.mem_cons, List.not_mem_nil, or_false] at h <;>
    first | exact h | exact .inl h | exact .inr h

theorem links_sound {q l} (h : l ∈ t.links q) : Origin t l := by
  unfold links at h
  split at h
  · rename_i c i j he
    simp at h
    rcases h with rfl | rfl <;> simp [Origin, he]
  · rename_i i j he
    rcases orientations_sound h with rfl | rfl <;> simp [Origin, he]
  · rename_i i j he
    rcases orientations_sound h with rfl | rfl <;> simp [Origin, he]
  · rename_i i j he
    rcases orientations_sound h with rfl | rfl <;> simp [Origin, he]
  · simp at h

theorem candidate_sound {s l} (h : l ∈ t.candidates s) : Origin t l := by
  unfold candidates at h
  split at h
  · rename_i a b he
    obtain ⟨i, _, hi⟩ := List.mem_filterMap.mp h
    split at hi
    · rename_i aliasEq
      split at hi
      · rename_i matchEq
        cases hi
        have eq := beq_iff_eq.mp (Bool.and_eq_true_iff.mp matchEq).1
        simp [Origin, he, aliasEq, eq]
      · contradiction
    · contradiction
  · obtain ⟨_, _, hi⟩ := List.mem_flatMap.mp h
    exact links_sound hi

/-- Each reported gate witnesses a pointwise product with a path to the parameter on
    one side and a path to the input on the other. -/
theorem gates_sound {a} (h : a ∈ t.gates) :
    ∃ l, Origin t l ∧ l.mode = .point ∧ Path t a l.value ∧ Path t t.p.arity l.weight := by
  simp only [gates, List.mem_eraseDups, List.mem_flatMap] at h
  obtain ⟨l,hl,ha⟩ := h
  have hp := (support_sound t t.p.nodes ⟨[], by simp⟩).2
  unfold gatesAt at ha
  split at ha
  · rename_i h
    simp only [Bool.and_eq_true, beq_iff_eq] at h
    exact ⟨l, candidate_sound hl, h.1, hp _ _ (List.mem_filter.mp ha).1, hp _ _ (by rw [h.2]; simp)⟩
  · simp at ha

theorem pairs_sound {a b} (h : (a,b) ∈ t.pairs) :
    ∃ l, Origin t l ∧ a ≠ b ∧ Path t a l.value ∧ Path t b l.weight := by
  simp only [pairs] at h
  split at h
  · simp at h
  simp only [List.mem_eraseDups, List.mem_flatMap] at h
  obtain ⟨l,hl,ha⟩ := h
  have hp := (support_sound t t.p.nodes ⟨[], by simp⟩).2
  unfold pairsAt at ha
  split at ha
  · rename_i v eq
    simp at ha
    obtain ⟨_, _, ⟨hb, ne⟩, rfl⟩ := ha
    exact ⟨l, candidate_sound hl, Ne.symm ne, hp _ _ (by rw [eq]; simp), hp _ _ hb⟩
  · simp at ha

/-- The converse direction matters: a missing gate is used to rule out rescaling.
    No eligible pointwise incidence, in either orientation, is lost at collection. -/
theorem gates_complete {l : Link} {a : Nat}
    (used : l ∈ t.candidates (t.support t.p.nodes)) (point : l.mode = .point)
    (param : src (t.support t.p.nodes) l.weight = [t.p.arity])
    (input : a ∈ src (t.support t.p.nodes) l.value) (ne : a ≠ t.p.arity) : a ∈ t.gates := by
  simp only [gates, List.mem_eraseDups, List.mem_flatMap]
  exact ⟨l, used, by simp [gatesAt, point, param, input, ne]⟩

/-- All the weights of a single-source value are present. A pure parameter is handled
    separately above; recurrence weights may also read the value through the state. -/
theorem pairs_complete {l : Link} {a b : Nat}
    (notScore : t.score = false)
    (used : l ∈ t.candidates (t.support t.p.nodes))
    (input : src (t.support t.p.nodes) l.value = [a]) (ne : a ≠ t.p.arity)
    (weight : b ∈ src (t.support t.p.nodes) l.weight) (diff : b ≠ a)
    (mixed : src (t.support t.p.nodes) l.weight ≠ [t.p.arity])
    (apart : l.mode ≠ .recurrent → a ∉ src (t.support t.p.nodes) l.weight) :
    (a,b) ∈ t.pairs := by
  simp only [pairs, notScore, Bool.false_eq_true, ↓reduceIte, List.mem_eraseDups, List.mem_flatMap]
  exact ⟨l, used, by simpa [pairsAt, input, mixed, ne, weight, diff] using apart⟩

theorem carries_sound {q i} (h : t.carries q i = true) :
    ∃ l, l ∈ t.ls q ∧ l ∈ t.e.features ∧ l ∈ t.ls i := by
  unfold carries at h
  cases eq : ((t.ls q).filter t.e.features.contains).getLast? with
  | none => simp [eq] at h
  | some l =>
    obtain ⟨hl, hf⟩ := List.mem_filter.mp (List.mem_of_getLast? eq)
    exact ⟨l, hl, by simpa using hf, by simpa [eq] using h⟩

theorem score_sound {i : Nat} (h : t.score = true) (hi : i < t.p.arity)
    (exec : Executes R t.p t.e (· == i) f) : ∃ L : X →ₗ[R] A, ∀ x, f x = L x := by
  have hh := individual_sound exec
  have linear := List.all_eq_true.mp (Bool.and_eq_true_iff.mp h).2 i (List.mem_range.mpr hi)
  rw [beq_iff_eq.mp linear] at hh
  exact hh

/-- The pointwise kernel contract, with a different value per operand and coordinate.
    A joint flip acts on *one* coordinate at a time; a zero sibling is an exact identity,
    not merely a second-moment or global parity fact. -/
theorem plain_sound (h : t.plain = true) :
    let i := t.arg t.root 0
    let j := t.arg t.root 1
    t.co t.root "add" = true ∧ t.p.arity = 2 ∧
    (t.input i).isSome = true ∧ (t.input j).isSome = true ∧ t.input i ≠ t.input j ∧
    t.ls i = t.ls t.root ∧ t.ls j = t.ls t.root ∧
    ∀ x y : ℝ, ∀ hit : Bool,
      (if hit then -x else x) + (if hit then -y else y) = (if hit then -(x+y) else x+y) ∧
      x + 0 = x ∧ 0 + y = y := by
  simp only [plain, Bool.and_eq_true, beq_iff_eq, bne_iff_ne] at h
  obtain ⟨⟨⟨⟨⟨⟨⟨op,n⟩,i⟩,j⟩,ne⟩,li⟩,lj⟩,_⟩ := h
  refine ⟨op,n,i,j,ne,li,lj,?_⟩
  intro x y hit
  cases hit <;> simp [add_comm]

/-- At every input and parameter, not only at parameter zero. The first law evaluates
    the DAG with the input varying and each choice of weight fixed; the second varies
    raw storage at input zero. The same linear map works for *all* inputs. -/
theorem adds_sound {v : Nat → A → X → A} (h : t.adds = true)
    (xs : ∀ i, t.input (t.arg t.root 0) = some i → ∀ w,
      Laws R t.p t.e (· == i) 0 (fun k x => v k x w))
    (ws : Laws R t.p t.e (· == t.p.arity) 0 (fun k w => v k 0 w))
    (port : ∀ i, t.input (t.arg t.root 0) = some i → ∀ x w, v (t.arg t.root 0) x w = x)
    (add : t.co t.root "add" = true → ∀ x w, v t.root x w =
      v (t.arg t.root 0) x w + v (t.arg t.root 1) x w) :
    t.image (t.arg t.root 1) = true ∧
    ∃ L : X →ₗ[R] A, (∀ x w, v t.root x w = x + L w) ∧ (∀ x, v t.root x 0 = x) := by
  simp only [adds, Bool.and_eq_true, Option.any_eq_true, beq_iff_eq] at h
  obtain ⟨⟨⟨⟨hc,_⟩,_⟩,image⟩, i, hi, ⟨_, fixed⟩, linear⟩ := h
  have hh := (sweep_sound (R := R) (d := .unknown) (s := (0 : X → A)) trivial ws).2 (t.arg t.root 1)
  unfold run at linear fixed
  rw [linear] at hh
  obtain ⟨L, he⟩ := hh
  have decomposed (x : A) (w : X) : v t.root x w = x + L w := by
    have hu := (sweep_sound (R := R) (d := .unknown) (s := (0 : A → A)) trivial (xs i hi w)).2 (t.arg t.root 1)
    rw [fixed] at hu
    rw [add hc, port i hi]
    exact congrArg (x + ·) ((hu x 0).trans (he w))
  exact ⟨image,L,decomposed,fun x => by simp [decomposed]⟩

/-- At a zero input a raw additive port transports a flip on each linked storage label.
    At one output coordinate, v evaluates each node as a function of its raw parameter entry. -/
theorem rawShift_sound (h : t.rawShift = true) (v : Nat → ℝ → ℝ)
    (zero : ∀ i, t.input i = some 0 → t.ls i = t.ls t.root → ∀ w, v i w = 0)
    (raw : t.e.storageView = false → ∀ j, t.param j = true →
      (∀ l ∈ t.ls j, l ∈ t.ls t.root) → ∀ w, v j w = w)
    (add : t.co t.root "add" = true → ∀ w,
      v t.root w = v (t.arg t.root 0) w + v (t.arg t.root 1) w) :
    ∀ (w : ℝ) (hit : Bool), v t.root (if hit then -w else w) =
      if hit then -v t.root w else v t.root w := by
  simp only [rawShift, rawPorts, Bool.and_eq_true, Bool.or_eq_true, Bool.not_eq_true',
    beq_iff_eq, List.all_eq_true, List.contains_iff_mem] at h
  obtain ⟨⟨⟨hc, _⟩, stored⟩, ports⟩ := h
  have entry (w : ℝ) : v t.root w = w := by
    rw [add hc]
    rcases ports with ⟨⟨⟨hi, li⟩, hp⟩, lp⟩ | ⟨⟨⟨hi, li⟩, hp⟩, lp⟩
    · rw [zero _ hi li, raw stored _ hp lp, zero_add]
    · rw [zero _ hi li, raw stored _ hp lp, add_zero]
  intro w hit
  simp only [entry]

theorem shift_sound (h : t.shift = true) :
    t.co t.root "add" = true ∧ (t.plain = true ∨ t.adds = true) := by
  have cases := Bool.or_eq_true_iff.mp h
  refine ⟨?_, cases⟩
  rcases cases with direct | added
  · exact (plain_sound direct).1
  · simp only [adds, Bool.and_eq_true] at added
    exact added.1.1.1.1

theorem normalized_sound {n axis} (h : t.normalizer n = some axis) :
    ∃ i j localOnly single groups nonempty, n = ⟨.co "div", [i,j]⟩ ∧ t.co i "exp" = true ∧
      t.atN j = ⟨.red "sum" [axis] localOnly single groups nonempty, [i]⟩ := by
  unfold normalizer at h
  split at h
  · rename_i i j
    split at h
    · rename_i hsum
      split at h
      · rename_i eq
        obtain ⟨rfl, expEq⟩ := (by simpa using eq : i = _ ∧ t.co i "exp" = true)
        cases h
        exact ⟨_,_,_,_,_,_,rfl,expEq,hsum⟩
      · contradiction
    · contradiction
  · contradiction

/-- At each entry, the summation over the one coordinate is the numerator itself. -/
theorem unitWeight_sound {n} (h : t.unitWeight n = true) :
    ∃ i j l, n = ⟨.co "div", [i,j]⟩ ∧ l ∈ t.e.singleton ∧ t.co i "exp" = true ∧
      (t.atN j).args = [i] ∧ ∀ x : Fin 1 → ℝ, x 0 ≠ 0 → x 0 / (∑ k, x k) = 1 := by
  simp only [unitWeight, Option.any_eq_true] at h
  obtain ⟨l, hl, one⟩ := h
  obtain ⟨i,j,_,_,_,_,hn,hx,hs⟩ := normalized_sound hl
  refine ⟨i,j,l,hn,by simpa using one,hx,by rw [hs],?_⟩
  intro x hx
  simpa using div_self hx

/-- Named axes licensed by the uncentred one-group RMS/L2 theorem. -/
theorem radial_sound {l} (h : l ∈ t.radial) :
    ∃ q a r u s k how axes one nonempty,
      t.product q = true ∧ t.input a ≠ none ∧ t.arg q 0 = a ∧ t.arg q 1 = r ∧
      t.co r "rsqrt" = true ∧ t.arg r 0 = u ∧ t.co u "add" = true ∧ t.arg u 0 = s ∧
      t.scalarConst (t.arg u 1) = true ∧ (t.atN s).op = .red how axes true one 1 nonempty ∧
      t.arg s 0 = k ∧ t.co k "sq" = true ∧ t.arg k 0 = a ∧ l ∈ axes ∧ l ∈ t.e.features ∧
      ((how = "sum" ∧ t.e.l2 = true) ∨ (how = "mean" ∧ t.e.rms = true)) := by
  simp only [radial] at h
  split at h
  · rename_i hs
    simp only [Bool.and_eq_true, beq_iff_eq, Option.isSome_iff_ne_none] at hs
    obtain ⟨⟨⟨⟨⟨⟨⟨prod,inp⟩,_⟩,eps⟩,rt⟩,add⟩,sq⟩,same⟩ := hs
    split at h
    · rename_i how axes one nonempty eq
      split at h
      · rename_i guard
        simp only [Bool.and_eq_true, Bool.or_eq_true, beq_iff_eq] at guard
        exact ⟨_,_,_,_,_,_,how,axes,one,nonempty,prod,inp,rfl,rfl,rt,rfl,add,rfl,eps,eq,rfl,sq,same,h,
          by simpa using List.all_eq_true.mp guard.2 l h,guard.1⟩
      · simp at h
    · simp at h
  · simp at h

/-- Scale-order automorphisms: the only nonidentity output actions admitted locally are a
    score transpose or a feature block permutation. Every supplied reader must discharge its
    own side of that action. -/
inductive Symmetry (t : Diagram) (rs : List Reader) : Action → Prop
  | same : t.p.arity = 2 →
      (t.input (t.arg t.root 0)).isSome = true → (t.input (t.arg t.root 1)).isSome = true →
      t.input (t.arg t.root 0) ≠ t.input (t.arg t.root 1) →
      (t.product t.root = true ∨ t.co t.root "add" = true) →
      t.ls (t.arg t.root 0) = t.ls (t.arg t.root 1) →
      (∀ a b : ℝ, a*b = b*a ∧ a+b = b+a) → Symmetry t rs .same
  | transpose : t.score = true → t.symmetricCounts = true →
      rs = [] →
      (∀ n m : Nat, ∀ q k : Fin n → Fin m → ℝ, ∀ i j,
        (∑ d, q i d * k j d) = ∑ d, k j d * q i d) → Symmetry t rs .transpose
  | blocks {dim} : (t.atN t.root).op = .cat → t.e.inputShapes.eraseDups.length = 1 →
      (t.atN t.root).args.map t.input = (List.range t.p.arity).map some →
      (t.occurrences t.root dim).length = 1 →
      (∀ r ∈ rs, r.tied = false ∧ r.pretrained = false ∧ r.term.e.storageView = false ∧ r.term.absorbs dim = true) →
      (∀ x y : List (List ℝ), x.Perm y → x.flatten.Perm y.flatten) →
      (∀ n : Nat, ∀ σ : Equiv.Perm (Fin n), ∀ W x : Fin n → ℝ,
        (∑ i, W (σ i) * x (σ i)) = ∑ i, W i * x i) → Symmetry t rs (.blocks dim)

theorem exchange_sound {rs} (h : t.allowed rs = true) : Symmetry t rs t.exchange := by
  unfold allowed at h
  generalize eq : t.exchange = action at *
  simp only [exchange] at eq
  split at eq
  · rename_i ok
    subst action
    simp only [Bool.and_eq_true, Bool.or_eq_true, beq_iff_eq] at ok
    obtain ⟨⟨⟨⟨⟨arity, op⟩, i⟩, j⟩, ne⟩, labels⟩ := ok
    exact .same arity i j (by simpa using ne) op labels (fun a b => ⟨mul_comm a b, add_comm a b⟩)
  split at eq
  · rename_i score
    subst action
    have hs := Bool.and_eq_true_iff.mp score
    refine .transpose hs.1 hs.2 ?_ ?_
    · simpa [and_assoc] using h
    · intros
      simp [mul_comm]
  split at eq
  · rename_i axis op _
    split at eq
    · rename_i b
      subst action
      simp only [Bool.and_eq_true, beq_iff_eq] at b
      obtain ⟨once, readers⟩ := Bool.and_eq_true_iff.mp h
      exact .blocks op b.1.2 b.2 (beq_iff_eq.mp once) (by simpa [and_assoc] using readers) (fun _ _ hp => hp.flatten)
        (fun _ σ W x => Equiv.sum_comp σ fun i => W i * x i)
    · subst action
      contradiction
  · subst action
    contradiction

/-- A reachable joined dimension has only one occurrence, and that very occurrence
    is in the weight but absent at the output. No reindexing between the join and the dot. -/
theorem absorbs_sound {dim} (h : t.absorbs dim = true) :
    let i := t.arg t.stripped 0
    let w := t.arg t.stripped 1
    (t.input i).isSome = true ∧
    ∃ l, t.occurrences i dim = [l] ∧ l ∈ t.ls w ∧ l ∉ t.ls t.stripped := by
  simp only [absorbs, Bool.and_eq_true, beq_iff_eq, List.any_eq_true, List.contains_iff_mem] at h
  obtain ⟨⟨⟨⟨⟨⟨_,_⟩,eq⟩,inp⟩,_⟩,one⟩, l, mem, hw, ho⟩ := h
  have single : t.occurrences (t.arg (t.base t.stripped) 0) dim = [l] := by
    obtain ⟨x,hx⟩ := List.length_eq_one_iff.mp one
    rw [hx] at mem ⊢
    simp_all
  rw [eq] at inp hw ho single
  exact ⟨inp,l,single,hw,by simpa using ho⟩

/-- A direct matrix action propagates the component along the readout by W Wᵀ. The
    own-update term of W is checked on its *input* by the propagation reader. -/
theorem gram_nonnegative {n m : Nat} (W : Fin n → Fin m → ℝ) (x : Fin n → ℝ) :
    0 ≤ ∑ i, x i * ∑ j, W i j * ∑ k, W k j * x k := by
  let y (j : Fin m) := ∑ k, W k j * x k
  change 0 ≤ ∑ i, x i * ∑ j, W i j * y j
  simp_rw [Finset.mul_sum]
  rw [Finset.sum_comm]
  apply Finset.sum_nonneg
  intro j _
  simp_rw [← mul_assoc, ← Finset.sum_mul]
  simpa [y, mul_comm] using mul_self_nonneg (∑ i, W i j * x i)

/-- Monotonicity in the activation registry includes decreasing functions. -/
def Registry (t : Diagram) (φ : ℝ → ℝ) :=
  let laws := t.e.acts[t.root]?.getD default
  (laws.2.1 = true → Monotone φ ∨ Antitone φ) ∧
  (laws.2.2 = true → (∀ x, 0 ≤ φ x) ∨ (∀ x, φ x ≤ 0))

def slopeTerm (φ : ℝ → ℝ) (x y : ℝ) := (φ y - φ x) * (y - x)

/-- A local sign reading, exactly as scoped by readout_coherence. Matrix and
    shift propagation do not prove an own term. A scalar own term has no
    same-side restriction: the two arguments can be on opposite sides of zero. -/
inductive Positive (t : Diagram) (φ : ℝ → ℝ) (own : Bool) : Prop
  | matrix : t.matrix = true → own = false →
      (∀ n m : Nat, ∀ W : Fin n → Fin m → ℝ, ∀ x : Fin n → ℝ,
        0 ≤ ∑ a, x a * ∑ j, W a j * ∑ k, W k j * x k) → Positive t φ own
  | shift : t.co t.root "add" = true → own = false →
      (∀ x y c : ℝ, (y+c) - (x+c) = y-x) → Positive t φ own
  | image : t.activation = true →
      (∀ a b c d, 0 ≤ slopeTerm φ a b * slopeTerm φ c d) →
      (own = true → ∀ x y, 0 ≤ φ x * φ y) → Positive t φ own

theorem keepsSign_sound {own φ} (reg : t.Registry φ) (h : t.keepsSign own = true) :
    Positive t φ own := by
  simp only [keepsSign, Bool.or_eq_true, Bool.and_eq_true] at h
  rcases h with ⟨no, mat | shift⟩ | ⟨⟨act, mono⟩, side⟩
  · exact .matrix mat (by simpa using no) (fun _ _ => gram_nonnegative)
  · exact .shift (shift_sound shift).1 (by simpa using no) (fun x y c => add_sub_add_right_eq_sub y x c)
  · refine .image act ?_ ?_
    · intro a b c d
      rcases reg.1 mono with inc | dec
      · have pos (x y : ℝ) : 0 ≤ slopeTerm φ x y := by
          rcases le_total x y with h | h
          · exact mul_nonneg (sub_nonneg.mpr (inc h)) (sub_nonneg.mpr h)
          · exact mul_nonneg_of_nonpos_of_nonpos (sub_nonpos.mpr (inc h)) (sub_nonpos.mpr h)
        exact mul_nonneg (pos a b) (pos c d)
      · have neg (x y : ℝ) : slopeTerm φ x y ≤ 0 := by
          rcases le_total x y with h | h
          · exact mul_nonpos_of_nonpos_of_nonneg (sub_nonpos.mpr (dec h)) (sub_nonneg.mpr h)
          · exact mul_nonpos_of_nonneg_of_nonpos (sub_nonneg.mpr (dec h)) (sub_nonpos.mpr h)
        exact mul_nonneg_of_nonpos_of_nonpos (neg a b) (neg c d)
    · intro yes x y
      rcases side with no | signed
      · simp [yes] at no
      rcases reg.2 signed with pos | neg
      · exact mul_nonneg (pos x) (pos y)
      · exact mul_nonneg_of_nonpos_of_nonpos (neg x) (neg y)

end Diagram
end TensorEngine.Core.Slots
#print axioms TensorEngine.Core.Slots.individual_sound
#print axioms TensorEngine.Core.Slots.joint_sound
#print axioms TensorEngine.Core.Slots.D.flip
#print axioms TensorEngine.Core.Slots.Diagram.gates_complete
#print axioms TensorEngine.Core.Slots.Diagram.pairs_complete
#print axioms TensorEngine.Core.Slots.Diagram.score_sound
#print axioms TensorEngine.Core.Slots.Diagram.adds_sound
#print axioms TensorEngine.Core.Slots.Diagram.rawShift_sound
#print axioms TensorEngine.Core.Slots.Diagram.plain_sound
#print axioms TensorEngine.Core.Slots.Diagram.gates_sound
#print axioms TensorEngine.Core.Slots.Diagram.pairs_sound
#print axioms TensorEngine.Core.Slots.Diagram.carries_sound
#print axioms TensorEngine.Core.Slots.Diagram.normalized_sound
#print axioms TensorEngine.Core.Slots.Diagram.unitWeight_sound
#print axioms TensorEngine.Core.Slots.Diagram.radial_sound
#print axioms TensorEngine.Core.Slots.Diagram.exchange_sound
#print axioms TensorEngine.Core.Slots.Diagram.keepsSign_sound
#print axioms TensorEngine.Core.Slots.Diagram.shift_sound
#print axioms TensorEngine.Core.Slots.Diagram.absorbs_sound

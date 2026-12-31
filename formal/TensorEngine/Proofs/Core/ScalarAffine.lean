/- `scalar.affine` (`defn.scalar.affine`, read as `Primitive.affine` and `Primitive.parameter_jacobian`).
   A node denotes a function of the labelled constants' values τ and of the op's inputs x, into one additive group
   (tensors embedded by padding), in real arithmetic (a divisor's zero is excluded by the kernel contract). The
   encoder's `const`, `eps`, `leaf` and `rel` leaves (Const, Fac, Buf, Pred) read none of the op's inputs: unlabelled,
   one value; labelled (a table, buffer or index predicate), a function of τ. `Law` is the kernel contract: an input is
   an additive projection of the inputs as the op reads them (a lookup's: the one-hot encoding of its ids, the
   coordinate its Jacobian is taken along; ids are never perturbed), the parameter (fixed) one value, every other
   node a τ-free function of its operands, additive in those the decider reads as linear. A reply's first bit: f τ (x + d) - f τ x = f τ d - f τ 0
   (`affinity_sound`, `soundness.check_affine`'s property); its second: that increment does not depend on τ
   (`plain_sound`), so the input Jacobian reads the parameter and unlabelled constants only. -/
import Mathlib.Algebra.Group.Hom.Instances
import Mathlib.Data.List.Induction
import TensorEngine.Core.ScalarAffine

namespace TensorEngine.Core.Scalar

variable {T X A : Type} [AddCommGroup X] [AddCommGroup A]

def IsAffine (f : X → A) : Prop := ∀ x d, f (x + d) - f x = f d - f 0

def IsFixed (f : X → A) : Prop := ∀ x y, f x = f y

/-- One value at every τ and x. -/
def Unique (f : T → X → A) : Prop := ∀ τ τ' x y, f τ x = f τ' y

def Degree.Holds : Degree → (T → X → A) → Prop
  | .fixed p, f => (∀ τ, IsFixed (f τ)) ∧ (p = true → ∀ τ τ', f τ 0 = f τ' 0)
  | .affine p, f => (∀ τ, IsAffine (f τ)) ∧ (p = true → ∀ τ τ' d, f τ d - f τ 0 = f τ' d - f τ' 0)
  | .other, _ => True

abbrev Valuation (T X A : Type) := Nat → T → X → A

/-- A τ-free function of the operands' values. -/
def Determined (v : Valuation T X A) (k : Nat) (args : List Nat) : Prop :=
  ∃ g : List A → A, ∀ τ e, v k τ e = g (args.map (v · τ e))

def Linear (v : Valuation T X A) (k i : Nat) : Prop := ∃ L : A →+ A, ∀ τ e, v k τ e = L (v i τ e)

def Sum (v : Valuation T X A) (k i j : Nat) : Prop :=
  ∃ L M : A →+ A, ∀ τ e, v k τ e = L (v i τ e) + M (v j τ e)

def Product (v : Valuation T X A) (k i j : Nat) : Prop :=
  ∃ M : A →+ A →+ A, ∀ τ e, v k τ e = M (v i τ e) (v j τ e)

/-- Additive in the operand ``i`` at each value of the operand ``j`` (a division by ``j``). -/
def Family (v : Valuation T X A) (k i j : Nat) : Prop :=
  ∃ D : A → A →+ A, ∀ τ e, v k τ e = D (v j τ e) (v i τ e)

/-- `where(c, a, b)`: additive in a and in b at each condition c. -/
def Choice (v : Valuation T X A) (k c i j : Nat) : Prop :=
  ∃ L M : A → A →+ A, ∀ τ e, v k τ e = L (v c τ e) (v i τ e) + M (v c τ e) (v j τ e)

/-- A contraction or concatenation, one operand at a time from a start of one value. -/
inductive Folded (v : Valuation T X A) (step : (T → X → A) → (T → X → A) → (T → X → A) → Prop) :
    List Nat → (T → X → A) → Prop
  | start {f} : Unique f → Folded v step [] f
  | snoc {args i f g} : Folded v step args f → step f (v i) g → Folded v step (args ++ [i]) g

def Bilinear (f u g : T → X → A) : Prop := ∃ M : A →+ A →+ A, ∀ τ e, g τ e = M (f τ e) (u τ e)

def Additive (f u g : T → X → A) : Prop := ∃ L M : A →+ A, ∀ τ e, g τ e = L (f τ e) + M (u τ e)

def Law (v : Valuation T X A) (labels : Array (List Nat)) (k : Nat) (n : Node) : Prop :=
  let i := n.args.getD 0 k
  let j := n.args.getD 1 k
  match n.op with
  | .input .. => ∃ L : X →+ A, ∀ τ e, v k τ e = L e
  | .param .. => Unique (v k)
  | .const _ | .epsilon | .leaf .. | .relation .. =>
    (∀ τ, IsFixed (v k τ)) ∧ ((labels[k]?.getD []).isEmpty = true → Unique (v k))
  | .mask | .draw | .state | .loop | .unsupported => True
  | .co fn => Determined v k n.args ∧ (fn = "add" ∨ fn = "sub" → Sum v k i j) ∧
      (fn = "mul" → Product v k i j) ∧ (fn = "div" → Family v k i j) ∧
      (fn = "where" → Choice v k i j (n.args.getD 2 k)) ∧
      ((fn = "identity" ∨ fn = "neg") → n.args.length = 1 → Linear v k i)
  | .sharedMul => Product v k i j
  | .red how _ _ _ _ nonempty =>
    Determined v k n.args ∧ (how = "sum" ∨ how = "mean" ∧ nonempty = true → Linear v k i)
  | .ein => Folded v Bilinear n.args (v k)
  | .cat => Folded v Additive n.args (v k)
  | .patch | .copy | .radix | .fold | .stop | .alias => Linear v k i
  | _ => Determined v k n.args

variable {f g : T → X → A} {a b : Degree}

theorem IsFixed.affine {f : X → A} (h : IsFixed f) : IsAffine f := fun x d => by
  rw [h (x + d) x, h d 0, sub_self, sub_self]

theorem Unique.holds (h : Unique f) : (Degree.fixed true).Holds f :=
  ⟨fun τ x y => h τ τ x y, fun _ τ τ' => h τ τ' 0 0⟩

theorem Degree.Holds.congr (h : a.Holds f) (eq : ∀ τ e, g τ e = f τ e) : a.Holds g := by
  have : g = f := funext fun τ => funext (eq τ)
  exact this ▸ h

/-- A fixed node is affine with a zero linear part. -/
theorem Degree.Holds.lin (h : a.Holds f) (ne : a ≠ .other) : (Degree.affine a.lin).Holds f := by
  cases a with
  | fixed p =>
    refine ⟨fun τ => IsFixed.affine (h.1 τ), fun _ τ τ' d => ?_⟩
    rw [h.1 τ d 0, h.1 τ' d 0, sub_self, sub_self]
  | affine p => exact h
  | other => exact (ne rfl).elim

theorem Degree.Holds.scaled {p : Bool} (h : a.Holds g) (c : T → A) (hc : p = true → ∀ τ τ', c τ = c τ')
    (D : A → A →+ A) : (a.scale p).Holds (fun τ e => D (c τ) (g τ e)) := by
  cases a with
  | fixed q =>
    refine ⟨fun τ x y => congrArg (D (c τ)) (h.1 τ x y), fun pq τ τ' => ?_⟩
    obtain ⟨hp, hq⟩ := Bool.and_eq_true_iff.mp pq
    show D (c τ) (g τ 0) = D (c τ') (g τ' 0)
    rw [hc hp τ τ', h.2 hq τ τ']
  | affine q =>
    refine ⟨fun τ x d => ?_, fun pq τ τ' d => ?_⟩
    · show D (c τ) (g τ (x + d)) - D (c τ) (g τ x) = D (c τ) (g τ d) - D (c τ) (g τ 0)
      rw [← map_sub, h.1 τ x d, map_sub]
    · obtain ⟨hp, hq⟩ := Bool.and_eq_true_iff.mp pq
      show D (c τ) (g τ d) - D (c τ) (g τ 0) = D (c τ') (g τ' d) - D (c τ') (g τ' 0)
      rw [← map_sub, ← map_sub, h.2 hq τ τ' d, hc hp τ τ']
  | other => exact trivial

theorem Degree.Holds.map (h : a.Holds f) (L : A →+ A) : a.Holds (fun τ e => L (f τ e)) := by
  have := h.scaled (p := true) (fun _ => (0 : A)) (fun _ _ _ => rfl) (fun _ => L)
  cases a <;> exact this

theorem Degree.Holds.sum (h : a.Holds f) (k : b.Holds g) : (a.sum b).Holds (fun τ e => f τ e + g τ e) := by
  have both : ∀ {p q : Bool}, (Degree.affine p).Holds f → (Degree.affine q).Holds g →
      (Degree.affine (p && q)).Holds (fun τ e => f τ e + g τ e) := by
    intro p q hf hg
    refine ⟨fun τ x d => ?_, fun pq τ τ' d => ?_⟩
    · show f τ (x + d) + g τ (x + d) - (f τ x + g τ x) = f τ d + g τ d - (f τ 0 + g τ 0)
      rw [add_sub_add_comm, hf.1 τ x d, hg.1 τ x d, add_sub_add_comm]
    · obtain ⟨hp, hq⟩ := Bool.and_eq_true_iff.mp pq
      show f τ d + g τ d - (f τ 0 + g τ 0) = f τ' d + g τ' d - (f τ' 0 + g τ' 0)
      rw [add_sub_add_comm, hf.2 hp τ τ' d, hg.2 hq τ τ' d, add_sub_add_comm]
  have ne : ∀ {c : Degree} (p : Bool), c = .fixed p ∨ c = .affine p → c ≠ .other := by
    rintro c p (rfl | rfl) e <;> cases e
  cases a <;> cases b
  case fixed.fixed p q =>
    refine ⟨fun τ x y => congrArg₂ (· + ·) (h.1 τ x y) (k.1 τ x y), fun pq τ τ' => ?_⟩
    obtain ⟨hp, hq⟩ := Bool.and_eq_true_iff.mp pq
    exact congrArg₂ (· + ·) (h.2 hp τ τ') (k.2 hq τ τ')
  all_goals first
    | exact trivial
    | exact both (h.lin (ne _ (.inl rfl))) (k.lin (ne _ (.inl rfl)))
    | exact both (h.lin (ne _ (.inr rfl))) (k.lin (ne _ (.inl rfl)))
    | exact both (h.lin (ne _ (.inl rfl))) (k.lin (ne _ (.inr rfl)))
    | exact both (h.lin (ne _ (.inr rfl))) (k.lin (ne _ (.inr rfl)))

/-- The values of a fixed node, and whether they read τ. -/
theorem Degree.Holds.fixed (h : a.Holds f) (fx : a.isFixed = true) :
    (∀ τ, IsFixed (f τ)) ∧ (a.plain = true → ∀ τ τ', f τ 0 = f τ' 0) := by
  cases a with
  | fixed p => exact h
  | affine p => cases fx
  | other => cases fx

theorem Degree.Holds.product (h : a.Holds f) (k : b.Holds g) (M : A →+ A →+ A) :
    (a.product b).Holds (fun τ e => M (f τ e) (g τ e)) := by
  have left : ∀ p, a = .fixed p → ∀ d : Degree, d = b →
      (d.scale p).Holds (fun τ e => M (f τ e) (g τ e)) := by
    rintro p rfl d rfl
    exact (k.scaled (fun τ => f τ 0) (fun hp τ τ' => h.2 hp τ τ') (fun c => M c)).congr
      fun τ e => by simp only [h.1 τ e 0]
  have right : ∀ p, b = .fixed p → (a.scale p).Holds (fun τ e => M (f τ e) (g τ e)) := by
    rintro p rfl
    exact (h.scaled (fun τ => g τ 0) (fun hp τ τ' => k.2 hp τ τ') (fun c => M.flip c)).congr
      fun τ e => by simp only [AddMonoidHom.flip_apply, k.1 τ e 0]
  cases a <;> cases b
  all_goals first
    | exact left _ rfl _ rfl
    | exact right _ rfl
    | exact trivial

theorem Degree.Holds.divide {y : Degree} (h : a.Holds f) (k : y.Holds g) (D : A → A →+ A) :
    (a.divide y).Holds (fun τ e => D (g τ e) (f τ e)) := by
  cases y with
  | fixed p =>
    exact (h.scaled (fun τ => g τ 0) (fun hp τ τ' => k.2 hp τ τ') D).congr fun τ e => by simp only [k.1 τ e 0]
  | affine p => exact trivial
  | other => exact trivial

theorem Degree.Holds.choose {c : Degree} {fc : T → X → A} (hc : c.Holds fc) (h : a.Holds f) (k : b.Holds g)
    (L M : A → A →+ A) : (c.choose a b).Holds (fun τ e => L (fc τ e) (f τ e) + M (fc τ e) (g τ e)) := by
  cases c with
  | fixed p =>
    have same : p = true → ∀ τ τ', fc τ 0 = fc τ' 0 := hc.2
    exact ((h.scaled (fun τ => fc τ 0) same L).sum (k.scaled (fun τ => fc τ 0) same M)).congr
      fun τ e => by simp only [hc.1 τ e 0]
  | affine p => exact trivial
  | other => exact trivial

theorem Folded.holds {v : Valuation T X A} {step} {args : List Nat} {f : T → X → A} (st : Array Degree)
    (r : Folded v step args f) (ih : ∀ i, (st[i]?.getD Degree.other).Holds (v i))
    (op : Degree → Degree → Degree)
    (good : ∀ {a b : Degree} {u w g : T → X → A}, a.Holds u → b.Holds w → step u w g → (op a b).Holds g) :
    (args.foldl (fun d k => op d (st[k]?.getD Degree.other)) (.fixed true)).Holds f := by
  induction r with
  | start h => exact h.holds
  | snoc _ s ih' =>
    rw [List.foldl_append, List.foldl_cons, List.foldl_nil]
    exact good ih' (ih _) s

theorem determined_holds {v : Valuation T X A} {k : Nat} {args : List Nat} (st : Array Degree)
    (ih : ∀ i, (st[i]?.getD Degree.other).Holds (v i)) (h : Determined v k args)
    (all : args.all (fun i => (st[i]?.getD Degree.other).isFixed) = true) :
    (Degree.fixed (args.all fun i => (st[i]?.getD Degree.other).plain)).Holds (v k) := by
  obtain ⟨g, hg⟩ := h
  have each : ∀ i ∈ args, (∀ τ, IsFixed (v i τ)) ∧
      ((st[i]?.getD Degree.other).plain = true → ∀ τ τ', v i τ 0 = v i τ' 0) :=
    fun i m => (ih i).fixed (List.all_eq_true.mp all i m)
  refine ⟨fun τ x y => ?_, fun pl τ τ' => ?_⟩
  · rw [hg τ x, hg τ y]
    exact congrArg g (List.map_congr_left fun i m => (each i m).1 τ x y)
  · rw [hg τ 0, hg τ' 0]
    exact congrArg g (List.map_congr_left fun i m => (each i m).2 (List.all_eq_true.mp pl i m) τ τ')

theorem degree_sound {v : Valuation T X A} (labels : Array (List Nat)) (st : Array Degree)
    (ih : ∀ i, (st[i]?.getD Degree.other).Holds (v i)) (n : Node) (law : Law v labels st.size n) :
    (degree labels st n).Holds (v st.size) := by
  have det : Determined v st.size n.args →
      (if n.args.all (fun i => (st[i]?.getD Degree.other).isFixed) then
        Degree.fixed (n.args.all fun i => (st[i]?.getD Degree.other).plain) else .other).Holds (v st.size) := by
    intro h
    split
    · rename_i all
      exact determined_holds st ih h all
    · exact trivial
  have lin : ∀ i, Linear v st.size i → (st[i]?.getD Degree.other).Holds (v st.size) := by
    rintro i ⟨L, hL⟩
    exact ((ih i).map L).congr hL
  rcases n with ⟨op, args⟩
  cases op with
  | input =>
    obtain ⟨L, hL⟩ := law
    refine ⟨fun τ x d => ?_, fun _ τ τ' d => ?_⟩ <;> simp only [hL, map_add, map_zero]
    simp only [add_sub_cancel_left, sub_zero]
  | param => exact Unique.holds law
  | «const» | epsilon | leaf | relation =>
    obtain ⟨fx, un⟩ := law
    exact ⟨fx, fun e => (un e).holds.2 rfl⟩
  | mask | draw | state | loop | unsupported => exact trivial
  | co fn =>
    obtain ⟨hd, hsum, hmul, hdiv, hwhere, hid⟩ := law
    simp only [degree]
    split
    · rename_i e
      obtain ⟨L, M, h⟩ := hsum (by simpa using e)
      exact (((ih _).map L).sum ((ih _).map M)).congr h
    split
    · rename_i e
      obtain ⟨M, h⟩ := hmul (by simpa using e)
      exact ((ih _).product (ih _) M).congr h
    split
    · rename_i e
      obtain ⟨D, h⟩ := hdiv (by simpa using e)
      exact ((ih _).divide (ih _) D).congr h
    split
    · rename_i e
      obtain ⟨L, M, h⟩ := hwhere (by simpa using e)
      exact ((ih _).choose (ih _) (ih _) L M).congr h
    split
    · rename_i e
      simp only [Bool.and_eq_true, Bool.or_eq_true, beq_iff_eq] at e
      exact lin _ (hid e.1 e.2)
    · exact det hd
  | sharedMul =>
    obtain ⟨M, h⟩ := law
    exact ((ih _).product (ih _) M).congr h
  | red how axes loc one groups nonempty =>
    obtain ⟨hd, hl⟩ := law
    simp only [degree]
    split
    · rename_i e
      simp only [Bool.or_eq_true, Bool.and_eq_true, beq_iff_eq] at e
      exact lin _ (hl e)
    · exact det hd
  | ein =>
    exact law.holds st ih Degree.product fun ha hb ⟨M, h⟩ => (ha.product hb M).congr h
  | cat =>
    exact law.holds st ih Degree.sum fun ha hb ⟨L, M, h⟩ => ((ha.map L).sum (hb.map M)).congr h
  | patch | copy | radix | fold | stop | «alias» => exact lin _ law
  | sel | partialSel | clamp => exact det law

theorem degrees_valid {v : Valuation T X A} {labels : Array (List Nat)} {ns : List Node}
    (h : ∀ left n right, ns = left ++ n :: right → Law v labels left.length n) :
    (degrees labels ns).size = ns.length ∧ ∀ i, ((degrees labels ns)[i]?.getD Degree.other).Holds (v i) := by
  induction ns using List.reverseRecOn with
  | nil => exact ⟨rfl, fun _ => by simp [degrees, Degree.Holds]⟩
  | append_singleton pre n ih =>
    obtain ⟨size, ok⟩ := ih (fun l a r eq => h l a (r ++ [n]) (by simp [eq]))
    have eq : degrees labels (pre ++ [n]) = (degrees labels pre).push (degree labels (degrees labels pre) n) := by
      simp [degrees, List.foldl_append]
    rw [eq]
    refine ⟨by simp [size], ?_⟩
    intro i
    rw [Array.getElem?_push]
    split
    · subst i
      apply degree_sound _ _ ok
      rw [size]
      exact h pre n [] rfl
    · exact ok i

/-- The Program's laws: each node's at its offset. -/
def Laws (v : Valuation T X A) (p : Program) : Prop :=
  ∀ left n right, p.nodes = left ++ n :: right → Law v p.labels left.length n

theorem result_holds {v : Valuation T X A} {p : Program} (h : Laws v p) :
    (((degrees p.labels p.nodes).back?).getD Degree.other).Holds (v (p.nodes.length - 1)) := by
  obtain ⟨size, valid⟩ := degrees_valid h
  rw [Array.back?_eq_getElem?, size]
  exact valid _

theorem Degree.reply_affine {f : T → X → A} : ∀ {d : Degree}, d.Holds f → d.reply.1 = true → ∀ τ, IsAffine (f τ)
  | .fixed _, hv, _ => fun τ => IsFixed.affine (hv.1 τ)
  | .affine _, hv, _ => hv.1
  | .other, _, ok => absurd ok (by decide)

theorem Degree.reply_plain {f : T → X → A} :
    ∀ {d : Degree}, d.Holds f → d.reply.2 = true → ∀ τ τ' x d, f τ (x + d) - f τ x = f τ' (x + d) - f τ' x
  | .fixed _, hv, _ => fun τ τ' x d => by rw [hv.1 τ (x + d) x, hv.1 τ' (x + d) x, sub_self, sub_self]
  | .affine _, hv, ok => fun τ τ' x d => by rw [hv.1 τ x d, hv.1 τ' x d, hv.2 ok τ τ' d]
  | .other, _, ok => absurd ok (by decide)

/-- `scalar.affine`'s first bit (`Primitive.affine`): the output is affine in the inputs at every value of the
    labelled constants. -/
theorem affinity_sound {v : Valuation T X A} {p : Program} (h : Laws v p) (ok : (affinity p).1 = true) :
    ∀ τ, IsAffine (v (p.nodes.length - 1) τ) :=
  Degree.reply_affine (result_holds h) ok

/-- `scalar.affine`'s second bit (`Primitive.parameter_jacobian`): the output's increment along any input direction
    does not depend on the labelled constants either. -/
theorem plain_sound {v : Valuation T X A} {p : Program} (h : Laws v p) (ok : (affinity p).2 = true) :
    ∀ τ τ' x d, v (p.nodes.length - 1) τ (x + d) - v (p.nodes.length - 1) τ x =
      v (p.nodes.length - 1) τ' (x + d) - v (p.nodes.length - 1) τ' x :=
  Degree.reply_plain (result_holds h) ok

/-- Each `sq` node is its operand times itself under some product (the kernel's entrywise square). -/
def SquareLaw (v : Valuation T X A) (p : Program) : Prop :=
  ∀ left n right, p.nodes = left ++ n :: right → n.op = .co "sq" →
    ∃ B : A →+ A →+ A, ∀ τ e,
      v left.length τ e = B (v (n.args.getD 0 left.length) τ e) (v (n.args.getD 0 left.length) τ e)

/-- A fact about each node at its offset holds at each looked-up node with operands. -/
private theorem at_node {ns : List Node} {P : Nat → Node → Prop}
    (h : ∀ left n right, ns = left ++ n :: right → P left.length n) {k : Nat}
    (ne : (ns.getD k default).args ≠ []) : P k (ns.getD k default) := by
  by_cases hk : k < ns.length
  · rw [← List.getElem_eq_getD _]
    have := h (ns.take k) ns[k] (ns.drop (k + 1)) (by simp)
    rwa [List.length_take_of_le (Nat.le_of_lt hk)] at this
  · rw [List.getD_eq_getElem?_getD, List.getElem?_eq_none (by omega)] at ne
    exact absurd rfl ne

/-- At one τ, what `counts` counting `(c, d)` certifies of a node, `u` being `N`'s value: fixed, a linear image of
    `N`, a function of an additive image of `N`'s square plus a constant, or the product `additive_sound` states. -/
private def Shape (u : X → A) : Nat → Nat → (X → A) → Prop
  | 0, 0, f => IsFixed f
  | 1, 0, f => ∃ H : A →+ A, ∀ e, f e = H (u e)
  | 0, 1, f => ∃ (B : A →+ A →+ A) (L : A →+ A) (c : A) (ψ : A → A), ∀ e, f e = ψ (L (B (u e) (u e)) + c)
  | 1, 1, f => ∃ (G : A → A →+ A) (B : A →+ A →+ A) (L : A →+ A) (c : A) (φ : A → A),
      ∀ e, f e = G (φ (L (B (u e) (u e)) + c)) (u e)
  | _, _, _ => True

section Shape

variable {u f g : X → A} {c d c' d' : Nat}

omit [AddCommGroup X] in
private theorem Shape.congr (h : Shape u c d f) (eq : ∀ e, g e = f e) : Shape u c d g := by
  have : g = f := funext eq
  exact this ▸ h

omit [AddCommGroup X] in
private theorem Shape.comp (h : Shape u c d f) (K : A →+ A) : Shape u c d (fun e => K (f e)) := by
  match c, d, h with
  | 0, 0, h => exact fun x y => congrArg K (h x y)
  | 1, 0, ⟨H, h⟩ => exact ⟨K.comp H, fun e => by simp [h]⟩
  | 0, 1, ⟨B, L, c, ψ, h⟩ => exact ⟨B, L, c, fun y => K (ψ y), fun e => by simp [h]⟩
  | 1, 1, ⟨G, B, L, c, φ, h⟩ => exact ⟨fun y => K.comp (G y), B, L, c, φ, fun e => by simp [h]⟩
  | n + 2, _, _ => trivial
  | 0, n + 2, _ => trivial
  | 1, n + 2, _ => trivial

/-- At each value of a node of shape `(0, 1)`, an additive image of a fixed node or of a linear image of `N`. -/
private theorem Shape.apply (hg : Shape u 0 1 g) (hf : Shape u c 0 f) (D : A → A →+ A) :
    Shape u c 1 (fun e => D (g e) (f e)) := by
  obtain ⟨B, L, k, ψ, hg⟩ := hg
  match c, hf with
  | 0, hf => exact ⟨B, L, k, fun y => D (ψ y) (f 0), fun e => by simp only [hg, hf e 0]⟩
  | 1, ⟨H, hf⟩ => exact ⟨fun y => (D y).comp H, B, L, k, ψ, fun e => by simp [hg, hf]⟩
  | n + 2, _ => trivial

private theorem Shape.product (hf : Shape u c d f) (hg : Shape u c' d' g) (M : A →+ A →+ A) :
    Shape u (c + c') (d + d') (fun e => M (f e) (g e)) := by
  rcases c with _ | _ | c <;> rcases d with _ | _ | d <;> rcases c' with _ | _ | c' <;>
    rcases d' with _ | _ | d'
  all_goals first
    | trivial
    | exact (hg.comp (M (f 0))).congr fun e => by rw [hf e 0]
    | exact (hf.comp (M.flip (g 0))).congr fun e => by rw [hg e 0]; rfl
    | exact hf.apply hg fun y => M y
    | exact (hg.apply hf fun y => M.flip y).congr fun e => rfl

end Shape

section Additive

variable {v : Valuation T X A} {p : Program}

/-- `squares`: an additive image of `N`'s square. -/
private theorem squares_sound (h : Laws v p) (sq : SquareLaw v p) {q m : Nat} (ok : squares p.nodes q m = true) :
    ∃ (B : A →+ A →+ A) (L : A →+ A), ∀ τ e, v q τ e = L (B (v m τ e) (v m τ e)) := by
  have law := at_node h (k := q)
  unfold squares at ok
  generalize p.nodes.getD q default = N at law ok
  rcases N with ⟨op, args⟩
  split at ok
  next how _ _ _ _ _ s hop hargs =>
    simp only at hop hargs
    subst hop hargs
    simp only [Bool.and_eq_true, Bool.or_eq_true, beq_iff_eq] at ok
    obtain ⟨⟨⟨⟨hhow, -⟩, -⟩, -⟩, ok⟩ := ok
    obtain ⟨L, hL⟩ := (law (by simp)).2 hhow
    have sql := at_node (P := fun k n => n.op = .co "sq" → ∃ B : A →+ A →+ A, ∀ τ e,
      v k τ e = B (v (n.args.getD 0 k) τ e) (v (n.args.getD 0 k) τ e)) sq (k := s)
    generalize p.nodes.getD s default = N at sql ok
    rcases N with ⟨op, args⟩
    split at ok
    next m' hop hargs =>
      simp only at hop hargs
      subst hop hargs
      obtain ⟨B, hB⟩ := sql (by simp) rfl
      simp only [beq_iff_eq] at ok
      subst ok
      exact ⟨B, L, fun τ e => by simp only [hL, List.getD_cons_zero, hB]⟩
    all_goals simp at ok
  all_goals simp at ok

/-- A node `degrees` reads as fixed is fixed at each τ. -/
private theorem fixed_of (h : Laws v p) {a : Nat}
    (fx : ((degrees p.labels p.nodes)[a]?.getD .other).isFixed = true) : ∀ τ, IsFixed (v a τ) :=
  (((degrees_valid h).2 a).fixed fx).1

/-- `statistic`: at each τ, an additive image of `N`'s square plus a constant. -/
private theorem statistic_sound (h : Laws v p) (sq : SquareLaw v p) {s m : Nat}
    (ok : statistic (degrees p.labels p.nodes) p.nodes s m = true) (τ : T) :
    ∃ (B : A →+ A →+ A) (L : A →+ A) (c : A), ∀ e, v s τ e = L (B (v m τ e) (v m τ e)) + c := by
  unfold statistic at ok
  rw [Bool.or_eq_true] at ok
  rcases ok with ok | ok
  · obtain ⟨B, L, hL⟩ := squares_sound h sq ok
    exact ⟨B, L, 0, fun e => by rw [hL, add_zero]⟩
  have law := at_node h (k := s)
  generalize p.nodes.getD s default = N at law ok
  rcases N with ⟨op, args⟩
  split at ok
  next a b hop hargs =>
    simp only at hop hargs
    subst hop hargs
    obtain ⟨L, M, hLM⟩ := (law (by simp)).2.1 (.inl rfl)
    simp only [Bool.or_eq_true, Bool.and_eq_true] at ok
    rcases ok with ⟨fa, ok⟩ | ⟨fb, ok⟩
    · obtain ⟨B, K, hK⟩ := squares_sound h sq ok
      exact ⟨B, M.comp K, L (v a τ 0), fun e => by simp [hLM, hK, fixed_of h fa τ e 0, add_comm]⟩
    · obtain ⟨B, K, hK⟩ := squares_sound h sq ok
      exact ⟨B, L.comp K, M (v b τ 0), fun e => by simp [hLM, hK, fixed_of h fb τ e 0]⟩
  all_goals simp at ok

/-- `radial`: at each τ, a function of an additive image of `N`'s square plus a constant. -/
private theorem radial_sound (h : Laws v p) (sq : SquareLaw v p) {inv : Bool} {n m : Nat}
    (ok : radial (degrees p.labels p.nodes) p.nodes inv n m = true) (τ : T) : Shape (v m τ) 0 1 (v n τ) := by
  have law := at_node h (k := n)
  unfold radial at ok
  generalize p.nodes.getD n default = N at law ok
  rcases N with ⟨op, args⟩
  split at ok
  next s hop hargs =>
    simp only at hop hargs
    subst hop hargs
    obtain ⟨g, hg⟩ := (law (by simp)).1
    obtain ⟨B, L, c, hs⟩ := statistic_sound h sq ok τ
    exact ⟨B, L, c, fun y => g [y], fun e => by simp [hg, hs]⟩
  next q r hop hargs =>
    simp only at hop hargs
    subst hop hargs
    obtain ⟨g, hg⟩ := law (by simp)
    have law := at_node h (k := r)
    generalize p.nodes.getD r default = N at law ok
    rcases N with ⟨op, args⟩
    split at ok
    next s hop hargs =>
      simp only at hop hargs
      subst hop hargs
      obtain ⟨g', hg'⟩ := (law (by simp)).1
      obtain ⟨B, L, c, hs⟩ := statistic_sound h sq ok τ
      exact ⟨B, L, c, fun y => g [g' [y]], fun e => by simp [hg, hg', hs]⟩
    all_goals simp at ok
  all_goals simp at ok

/-- `counts`: at each τ, a node counted `(c, d)` has the `Shape` they name. -/
private theorem counts_shape (h : Laws v p) (sq : SquareLaw v p) (m : Nat) :
    ∀ fuel n c d, counts (degrees p.labels p.nodes) p.nodes m fuel n = some (c, d) →
      ∀ τ, Shape (v m τ) c d (v n τ) := by
  intro fuel
  induction fuel with
  | zero => intro n c d ok; cases ok
  | succ fuel ih =>
    intro n c d ok τ
    unfold counts at ok
    split at ok
    next e =>
      cases ok
      rw [beq_iff_eq] at e
      subst e
      exact ⟨AddMonoidHom.id A, fun _ => rfl⟩
    split at ok
    next fx =>
      cases ok
      exact fixed_of h fx τ
    split at ok
    next r =>
      cases ok
      exact radial_sound h sq r τ
    have law := at_node h (k := n)
    generalize p.nodes.getD n default = N at law ok
    rcases N with ⟨op, args⟩
    split at ok
    case h_1 a b hop hargs | h_2 a b hop hargs =>
      simp only at hop hargs
      subst hop hargs
      obtain ⟨M, hM⟩ : Product v n a b := by first | exact (law (by simp)).2.2.1 rfl | exact law (by simp)
      simp only [Option.bind_eq_bind, Option.bind_eq_some_iff, Option.pure_def, Option.some.injEq] at ok
      obtain ⟨⟨c, d⟩, ha, ⟨c', d'⟩, hb, ok⟩ := ok
      cases ok
      exact ((ih a c d ha τ).product (ih b c' d' hb τ) M).congr fun e => by simp [hM]
    next a _ hop hargs =>
      simp only at hop hargs
      subst hop hargs
      obtain ⟨L, hL⟩ := law (by simp)
      exact ((ih a c d ok τ).comp L).congr fun e => by simp [hL]
    next a b hop hargs =>
      simp only at hop hargs
      subst hop hargs
      obtain ⟨D, hD⟩ := (law (by simp)).2.2.2.1 rfl
      simp only [Option.bind_eq_bind, Option.bind_eq_some_iff] at ok
      obtain ⟨⟨c, d⟩, ha, ok⟩ := ok
      split at ok
      next fb =>
        cases ok
        exact ((ih a c d ha τ).comp (D (v b τ 0))).congr fun e => by simp [hD, fixed_of h fb τ e 0]
      split at ok
      next rb =>
        cases ok
        rcases d with _ | d
        · exact ((radial_sound h sq rb τ).apply (ih a c 0 ha τ) D).congr fun e => by simp [hD]
        · rcases c with _ | _ | c <;> trivial
      cases ok
    all_goals cases ok

/-- `scalar.additive` (`defn.operands.meetings`' sum), in the exact-real model: the output is affine in the inputs, or
    an affine node `N` mapped additively, at each value of one function of an additive image of `N`'s square plus a
    constant. The model does not see that image is a reduction (the decider checks it is one over feature axes), so
    this alone does not fix the output's moments by `N`'s cross moments: that rests on the reduction concentrating. -/
theorem additive_sound (h : Laws v p) (sq : SquareLaw v p) (ok : additive p = true) :
    (∀ τ, IsAffine (v (p.nodes.length - 1) τ)) ∨
    ∃ m, (∀ τ, IsAffine (v m τ)) ∧ ∀ τ, ∃ (G : A → A →+ A) (B : A →+ A →+ A) (L : A →+ A) (c : A) (φ : A → A),
      ∀ e, v (p.nodes.length - 1) τ e = G (φ (L (B (v m τ e) (v m τ e)) + c)) (v m τ e) := by
  simp only [additive, Bool.or_eq_true, List.any_eq_true, Bool.and_eq_true, bne_iff_ne, ne_eq,
    Bool.not_eq_true', beq_iff_eq] at ok
  rcases ok with ok | ⟨m, -, ⟨other, fixed⟩, ok⟩
  · exact .inl (affinity_sound h ok)
  refine .inr ⟨m, ?_, counts_shape h sq m _ _ 1 1 ok⟩
  have holds := (degrees_valid h).2 m
  generalize (degrees p.labels p.nodes)[m]?.getD .other = a at holds other fixed
  cases a with
  | fixed => cases fixed
  | affine => exact holds.1
  | other => exact (other rfl).elim

end Additive

end TensorEngine.Core.Scalar

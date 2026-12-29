/- Compact multiplicities of a sum circuit. A variable is `.c q`, a join is `.mul` (the
   logarithm of a product is a sum); other leaves contribute nothing. A shared node has
   one register. Reading the root with weight one distributes path counts in reverse order. -/
import TensorEngine.Core.NetsorDag

namespace TensorEngine.Core.Netsor

namespace Counts

/-- Slot `n` collects any out-of-range parameter. -/
def weight (n q : Nat) : Expr → Nat
  | .c i => if min i n = q then 1 else 0
  | .mul l r => weight n q l + weight n q r
  | _ => 0

def read (a : Array Nat) (i : Nat) : Nat := a[i]?.getD 0

def bump (a : Array Nat) (i w : Nat) : Array Nat := a.modify i (· + w)

@[simp] theorem bump_size (a : Array Nat) (i w : Nat) : (bump a i w).size = a.size := by simp [bump]

theorem read_self {a : Array Nat} {i : Nat} (hi : i < a.size) (w : Nat) :
    read (bump a i w) i = read a i + w := by simp [read, bump, Array.getElem_modify_self, hi]

theorem read_other (a : Array Nat) {i j : Nat} (h : i ≠ j) (w : Nat) :
    read (bump a i w) j = read a j := by simp [read, bump, Array.getElem?_modify, h]

theorem bump_comm (a : Array Nat) (i j u v : Nat) :
    bump (bump a i u) j v = bump (bump a j v) i u := by
  apply Array.ext_getElem?
  intro k
  simp only [bump, Array.getElem?_modify]
  by_cases h : j = k <;> by_cases g : i = k <;> cases a[k]? <;> simp [h, g, Nat.add_right_comm]

theorem bump_add (a : Array Nat) (i u v : Nat) :
    bump a i (u + v) = bump (bump a i u) i v := by
  apply Array.ext_getElem?
  intro k
  simp only [bump, Array.getElem?_modify]
  by_cases h : i = k <;> cases a[k]? <;> simp [h, Nat.add_assoc]

@[simp] theorem bump_zero (a : Array Nat) (i : Nat) : bump a i 0 = a := by
  apply Array.ext_getElem?
  intro k
  simp [bump, Array.getElem?_modify]

def send (j x y : Nat) (a : Array Nat) : Array Nat :=
  let w := read a j
  bump (bump a x w) y w

@[simp] theorem send_size (j x y : Nat) (a : Array Nat) : (send j x y a).size = a.size := by simp [send]

theorem send_other (a : Array Nat) {i j : Nat} (h : i ≠ j) (x y w : Nat) :
    send j x y (bump a i w) = bump (send j x y a) i w := by
  simp only [send]
  rw [read_other a h, bump_comm a i x, bump_comm _ i y]

theorem send_self {a : Array Nat} {j : Nat} (hj : j < a.size) (x y w : Nat) :
    send j x y (bump a j w) = bump (bump (bump (send j x y a) j w) x w) y w := by
  simp only [send]
  rw [read_self hj, bump_add _ x, bump_add _ y, bump_comm a j x, bump_comm _ x y, bump_comm _ j y]

/-- A reverse pass ignores unused input slots and is zero at zero demand. -/
structure Plan (n : Nat) where
  next : Nat
  run : Array Nat → Array Nat
  fresh : ∀ i, next ≤ i → ∀ a w q, q ≤ n → read (run (bump a i w)) q = read (run a) q
  zero : ∀ len q, read (run (Array.replicate len 0)) q = 0

variable {n : Nat}

theorem read_zero (len q : Nat) : read (Array.replicate len 0) q = 0 := by
  simp only [read, Array.getElem?_replicate]
  split <;> rfl

/-- Injecting `w` at slot `i` adds `w` copies of the expression to the output, at every parameter. -/
def Plan.Valid (t : Plan n) (e : Expr) (i : Nat) : Prop :=
  i < t.next ∧ ∀ a, t.next ≤ a.size → ∀ w q, q ≤ n →
    read (t.run (bump a i w)) q = read (t.run a) q + w * weight n q e

def Plan.Extends (t u : Plan n) : Prop := ∀ e i, t.Valid e i → u.Valid e i

def Plan.start (n : Nat) : Plan n :=
  ⟨n + 2, id, fun _ hi a w q hq => read_other a (by omega) w, read_zero⟩

def Plan.push (t : Plan n) (x y : Nat) : Plan n where
  next := t.next + 1
  run a := t.run (send t.next x y a)
  fresh i hi a w q hq := by
    rw [send_other a (show i ≠ t.next by omega), t.fresh i (by omega) _ w q hq]
  zero len q := by simp [send, read_zero, t.zero]

theorem Plan.push_extends (t : Plan n) (x y : Nat) : t.Extends (t.push x y) := by
  intro e i h
  refine ⟨Nat.lt_succ_of_lt h.1, fun a ha w q hq => ?_⟩
  have hn : t.next + 1 ≤ a.size := ha
  change read (t.run (send _ _ _ _)) _ = _
  rw [send_other a (Nat.ne_of_lt h.1)]
  exact h.2 _ (by simpa using Nat.le_of_succ_le hn) w q hq

theorem Plan.push_valid {t : Plan n} {l r : Expr} {x y : Nat} (hl : t.Valid l x) (hr : t.Valid r y) :
    (t.push x y).Valid (.mul l r) t.next := by
  refine ⟨Nat.lt_succ_self _, fun a ha w q hq => ?_⟩
  have hj : t.next < a.size := ha
  change read (t.run (send _ _ _ _)) _ = read (t.run (send _ _ _ a)) _ + _
  have hle := Nat.le_of_lt hj
  rw [send_self hj, hr.2 _ (by simpa using hle) w q hq, hl.2 _ (by simpa using hle) w q hq,
    t.fresh _ (Nat.le_refl _) _ _ _ hq, weight, Nat.mul_add, Nat.add_assoc]

theorem Plan.base (n q : Nat) : (start n).Valid (.c q) (min q n) := by
  refine ⟨Nat.lt_succ_of_lt (Nat.lt_succ_of_le (Nat.min_le_right q n)), fun a ha w j hj => ?_⟩
  have hn : n + 2 ≤ a.size := ha
  simp only [start, id_eq, weight]
  by_cases h : min q n = j
  · subst j
    rw [read_self (by omega), ite_eq_left rfl, Nat.mul_one]
  · rw [read_other a h, ite_eq_right h, Nat.mul_zero, Nat.add_zero]

theorem Plan.nil (n : Nat) (e : Expr) (h : ∀ q, weight n q e = 0) : (start n).Valid e (n + 1) := by
  refine ⟨Nat.lt_succ_self _, fun a _ w j hj => ?_⟩
  simp only [start, id_eq, h, Nat.mul_zero, Nat.add_zero]
  exact read_other a (by omega) w

theorem Plan.Extends.refl (p : Plan n) : p.Extends p := fun _ _ h => h

theorem Plan.Extends.trans {s t u : Plan n} (h : s.Extends t) (k : t.Extends u) : s.Extends u :=
  fun e i he => k e i (h e i he)

structure Build (n : Nat) where
  plan : Plan n
  base : (Plan.start n).Extends plan
  memo : Dag.Tree (Expr × Nat)
  valid : memo.All (fun x => plan.Valid x.1 x.2)

variable {β : Type} [Subsingleton β]

def Build.empty (n : Nat) : Build n :=
  ⟨Plan.start n, .refl _, .empty, .empty⟩

/-- A join emits exactly one reverse addition. Both edges are kept, including a repeated operand. -/
def Build.join (s : Build n) (i j : Nat) : Build n where
  plan := s.plan.push i j
  base := s.base.trans (s.plan.push_extends i j)
  memo := s.memo
  valid := s.valid.mono fun x hx => s.plan.push_extends i j x.1 x.2 hx

def Build.save (s : Build n) (e : Expr) (key i : Nat) (hi : s.plan.Valid e i) : Build n :=
  { s with memo := s.memo.put (e, i) key, valid := s.valid.put hi _ }

abbrev Next (s : Build n) (e : Expr) (β : Type) :=
  ∀ t : Build n, s.plan.Extends t.plan → ∀ i, t.plan.Valid e i → β

/-- Cache the original node, not a reconstruction of its constructor. -/
def cached (e : Expr) (s : Build n) (k : Next s e β) (miss : Next s e β → β) : β :=
  withPtrAddr e (fun ptr =>
    let key := ptr.toNat
    let fill := fun _ : Unit =>
      miss (fun t ht i hi => k (t.save e key i hi) ht i hi)
    match h : s.memo.get key with
    | none => fill ()
    | some (x, i) =>
      match withPtrEqDecEq x e (fun _ => inferInstance) with
      | isTrue he => k s (.refl _) i (he ▸ (show s.plan.Valid x i from s.valid.get_some h))
      | isFalse _ => fill ()) (fun _ _ => Subsingleton.elim _ _)

/-- A reference is checked against the expression it represents. The continuation may consume
    the resulting plan, but cannot distinguish two correct ways to number its nodes. -/
def build (e : Expr) (s : Build n) (k : Next s e β) : β :=
  cached e s k fun save =>
    match e with
    | .mul l r =>
      build l s fun t ht i hi =>
        build r t fun u hu j hj =>
          save (u.join i j) ((ht.trans hu).trans (u.plan.push_extends i j))
            u.plan.next (Plan.push_valid (hu _ _ hi) hj)
    | .c q => save s (.refl _) (min q n) (s.base _ _ (Plan.base n q))
    | .g _ | .v _ | .act .. | .vjp .. | .add .. | .map .. | .mom _ | .lit _ | .seed =>
      save s (.refl _) (n+1) (s.base _ _ (Plan.nil n _ (fun _ => rfl)))

theorem weight_out (e : Expr) {n q : Nat} (h : n < q) : weight n q e = 0 := by
  induction e with
  | c i => simp [weight, show min i n ≠ q by omega]
  | mul l r ihl ihr => simp [weight, ihl, ihr]
  | _ => rfl

/-- Every parameter gets a compact count, not a list of paths. The extra slot is for
    out-of-range keys, whose presence makes the gauge check fail. -/
def collect (n : Nat) (e : Expr) : {v : Nat → Nat // ∀ q, v q = weight n q e} :=
  haveI : Subsingleton {v : Nat → Nat // ∀ q, v q = weight n q e} :=
    ⟨fun a b => Subtype.ext (funext fun q => (a.property q).trans (b.property q).symm)⟩
  build e (.empty n) fun s _ i hi =>
    let input := Array.replicate s.plan.next 0
    let out := s.plan.run (bump input i 1)
    ⟨fun q => if q ≤ n then read out q else 0, fun q => by
      by_cases h : q ≤ n
      · have hv := hi.2 input (by simp [input]) 1 q h
        simpa [h, out, input, s.plan.zero] using hv
      · simp [h, weight_out e (show n < q by omega)]⟩

@[macro_inline] def total (n : Nat) (e : Expr) : Nat → Nat := (collect n e).val

theorem total_eq (n : Nat) (e : Expr) (q : Nat) : total n e q = weight n q e :=
  (collect n e).property q

end Counts
end TensorEngine.Core.Netsor

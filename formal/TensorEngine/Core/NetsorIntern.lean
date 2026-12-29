/- Interned first-match instruction index for construction and replay. -/
import TensorEngine.Core.NetsorStages

namespace TensorEngine.Core.Netsor

def Expr.sqRule (e : Expr) (l r same : Bool) : Bool := match e with
  | .mul .. => same
  | .lit q => decide (0 ≤ q)
  | .add .. => l && r
  | _ => false

/-- Sums of squares and nonnegative literals, without reading any moments. -/
def Expr.sqLike : Expr → Bool := Expr.checkFold false sqRule

def Expr.nonnegRule (ok : Nat → Bool) (e : Expr) (l r same : Bool) : Bool := match e with
  | .mom b => ok b
  | _ => sqRule e l r same

/-- `e` is syntactically non-negative: `sqLike`, a moment of a `sqLike` row, or a sum of such. -/
def Expr.nonneg (ins : List Instr) : Expr → Bool :=
  Expr.checkFold false (nonnegRule fun b =>
    (ins[b]?.map fun i => decide (i = Instr.moment i.input) && i.input.sqLike).getD false)

namespace Intern

open Dag

/-- Compute square syntax and nonnegativity in one pass. Only the latter
    can use the flags of earlier moment instructions. -/
def signStep (a : Array Bool) (e : Expr) (x y : Bool × Bool) (same : Bool) :=
  (Expr.sqRule e x.1 y.1 same, Expr.nonnegRule (a[·]?.getD false) e x.2 y.2 same)

def signs : Stages.Algebra Bool (Bool × Bool) where
  z := (false,false)
  step a := sqStep (signStep a)
  emit i v := decide (i = Instr.moment i.input) && v.1
  stable := by
    intro a v e h l r
    cases e <;> try rfl
    rename_i j
    have hj : j < a.size := h
    simp [sqStep, signStep, Expr.nonnegRule, Array.getElem?_push, hj, Nat.ne_of_lt hj]

theorem signs_eq (a : Array Bool) (e : Expr) :
    (Stages.run signs a e).1 =
      (e.sqLike, Expr.checkFold false (Expr.nonnegRule (a[·]?.getD false)) e) := by
  simp only [Stages.run_eq, signs, Expr.sqLike, Expr.checkFold]
  induction e <;> simp only [Expr.fold, *, sqStep, signStep]

def inspect {β : Type} [Subsingleton β] {a : Array Bool} (e : Expr) (m : Stages.Memo signs a)
    (k : Stages.Next signs a e β) : β :=
  Dag.visit (signs.z, 0) (Stages.combine signs a) Stages.cached (fun x y l r s save =>
    compareNodes x y s.comparisons fun d t =>
      let b := @decide (x = y) d
      save ⟨((b,b), Stages.needStep (.mul x y) l.2 r.2), by
        by_cases h : x = y <;> simp [Stages.combine, signs, sqStep, signStep, Expr.sqRule, Expr.nonnegRule, h, b]⟩
        {s with comparisons := t}) e m k

abbrev Stamp := Nat × Bool × Nat × Bool × Nat

def stamp (i : Instr) (n : Nat) : Stamp := (i.mat, i.tr, i.scale, i.mom, n)

abbrev Map := Tree (List (Stamp × Nat))

def Map.lookup (m : Map) (x : Stamp) :=
  (((m.get (hash x).toNat).getD []).find? (·.1 == x)).map Prod.snd

def Map.put (m : Map) (x : Stamp) (n : Nat) : Map :=
  let b := (hash x).toNat
  Tree.put ((x,n) :: (m.get b).getD []) m b

theorem Map.get_put (m : Map) (x y : Stamp) (n : Nat) :
    (Map.put m x n).lookup y = if y = x then some n else m.lookup y := by
  by_cases h : y = x
  · simp [Map.put, lookup, Tree.get_put, h]
  · by_cases hh : (hash y).toNat = (hash x).toNat <;>
      simp [Map.put, lookup, Tree.get_put, h, hh, Ne.symm h]

def first (xs : List Instr) (i : Instr) :=
  xs.findIdx? fun a => decide (a = i)

def flag (i : Instr) := decide (i = Instr.moment i.input) && i.input.sqLike

/-- An index is correct under every extension of the expression dictionary.
    A lookup must return the *first* matching instruction, including on replay. -/
structure Store (xs : List Instr) where
  names : Names
  slots : Map
  valid : ∀ t : Names, names.dict.Ext t.dict → ∀ i n, Link t.dict (some i.input) n →
    slots.lookup (stamp i n) = first xs i
  flags : Array Bool
  memo : Stages.Memo signs flags
  recorded : flags.toList = xs.map flag

variable {xs : List Instr}

def Store.extend (s : Store xs) (t : Names) (h : s.names.dict.Ext t.dict) : Store xs :=
  {s with names := t, valid := fun u hu => s.valid u (h.trans hu)}

theorem stamp_eq {i a : Instr} {n k : Nat} {t : Names}
    (hi : Link t.dict (some i.input) n) (ha : Link t.dict (some a.input) k) :
    stamp a k = stamp i n ↔ i = a := by
  constructor
  · intro h
    obtain ⟨hm,ht,hs,hb,rfl⟩ := (show a.mat = i.mat ∧ a.tr = i.tr ∧ a.scale = i.scale ∧
        a.mom = i.mom ∧ k = n by simpa [stamp] using h)
    have he := Option.some.inj (hi.inj ha t.injective)
    cases i
    cases a
    simp_all
  · rintro rfl
    rw [hi.unique ha]

def Store.add (s : Store xs) (i : Instr) (h : first xs i = none) (n : Nat)
    (hi : Link s.names.dict (some i.input) n) (v : Answer (Stages.run signs s.flags) i.input)
    (m : Stages.Memo signs s.flags) : Store (xs ++ [i]) where
  names := s.names
  slots := Map.put s.slots (stamp i n) s.flags.size
  valid t ht a k ha := by
    have size : s.flags.size = xs.length := by simpa using congrArg List.length s.recorded
    simp only [Map.get_put, s.valid t ht a k ha, stamp_eq (hi.mono ht) ha, size]
    by_cases eq : i = a
    · subst a
      unfold first at *
      simp [h]
    · simp [first, eq]
  flags := s.flags.push (signs.emit i v.val.1)
  memo := m.next (signs.emit i v.val.1)
  recorded := by
    rw [Array.toList_push, s.recorded, v.property, signs_eq]
    simp [signs, flag]

/-- All valid layouts for the same instruction list are interchangeable.
    This keeps pointer hints private even across monadic binds. -/
abbrev Token (xs : List Instr) := Quot (fun _ _ : Store xs => True)

instance : Subsingleton (Token xs) where
  allEq a b := Quot.inductionOn a fun _ => Quot.inductionOn b fun _ => Quot.sound (show True from trivial)

def empty : Token [] :=
  Quot.mk _ ⟨.empty, .empty, by simp [Map.lookup, Tree.get, first], #[], {keep := .empty, valid := .empty}, rfl⟩

abbrev Found (xs : List Instr) (i : Instr) := {n // n = first xs i}

instance (i : Instr) : Subsingleton (Found xs i) :=
  ⟨fun a b => Subtype.ext (a.property.trans b.property.symm)⟩

def query (s : Token xs) (i : Instr) : Found xs i × Token xs :=
  Quot.liftOn s (fun a =>
    name i.input a.names fun t ht n h =>
      (⟨a.slots.lookup (stamp i n), a.valid t ht i n h⟩, Quot.mk _ (a.extend t ht)))
    (fun _ _ _ => Subsingleton.elim _ _)

def push (s : Token xs) (i : Instr) (h : first xs i = none) : Token (xs ++ [i]) :=
  Quot.liftOn s (fun a =>
    name i.input a.names fun t ht n hi =>
      inspect i.input a.memo fun v m =>
        Quot.mk _ ((a.extend t ht).add i h n hi v m))
    (fun _ _ _ => Subsingleton.elim _ _)

abbrev Positive (xs : List Instr) (e : Expr) := Answer (Expr.nonneg xs) e

instance (e : Expr) : Subsingleton (Positive xs e) :=
  ⟨fun a b => Subtype.ext (a.property.trans b.property.symm)⟩

theorem positive_eq (s : Store xs) (e : Expr) :
    (Stages.run signs s.flags e).1.2 = e.nonneg xs := by
  have h : s.flags = (xs.map flag).toArray := by simp [← s.recorded]
  rw [signs_eq, h]
  simp only [List.getElem?_toArray, List.getElem?_map, Expr.nonneg]
  rfl

def positive (s : Token xs) (e : Expr) : Positive xs e × Token xs :=
  Quot.liftOn s (fun a =>
    inspect e a.memo fun v m =>
      (⟨v.val.1.2, by rw [v.property, positive_eq]⟩, Quot.mk _ {a with memo := m}))
    (fun _ _ _ => Subsingleton.elim _ _)

def classify (s : Token xs) (e : Expr) : Token xs :=
  Quot.liftOn s (fun a =>
    name e a.names fun t ht _ _ => Quot.mk _ (a.extend t ht)) (fun _ _ _ => Subsingleton.elim _ _)

def compare : (as bs : List Row) → Names → Decidable (as = bs)
  | [], [], _ => isTrue rfl
  | [], _ :: _, _ | _ :: _, [], _ => isFalse (by simp)
  | ⟨x,b,e⟩ :: l, ⟨y,c,f⟩ :: r, s =>
    compareNodes e f s fun d t =>
      letI := d
      letI := compare l r t
      decidable_of_iff ((x = y ∧ b = c ∧ e = f) ∧ l = r) (by simp)

def same (s : Token xs) (a b : List Row) : Decidable (a = b) :=
  Quot.liftOn s (fun t => compare a b t.names) (fun _ _ _ => Subsingleton.elim _ _)

end Intern

end TensorEngine.Core.Netsor

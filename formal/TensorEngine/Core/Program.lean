/- Straight-line programs over ℝ with parameters, read at several output slots (shared subterms are computed once
   for all outputs), their evaluation in any algebra `Ops`, and the interval and interval-jet algebras. Real
   semantics and soundness: `Proofs/Core/Program.lean`. Lean core only. -/
import TensorEngine.Core.Atan

namespace TensorEngine.Core.Interval

/-- One instruction; its slot arguments are absolute indices of earlier slots (slot k is the k-th instruction). -/
inductive Instr
  | rat (q : Rat)
  | pi
  | param (i : Nat)
  | var
  | add (i j : Nat)
  | sub (i j : Nat)
  | mul (i j : Nat)
  | neg (i : Nat)
  | sq (i : Nat)
  | inv (i : Nat)
  | sqrt (i : Nat)
  | exp (i : Nat)
  | log1p (i : Nat)
  | tanh (i : Nat)
  | erf (i : Nat)
  | sin (i : Nat)
  | softplus (i : Nat)
  | atan (i : Nat)
  | abs (i : Nat)
  | sign (i : Nat)

/-- Partial operations refuse (`none`) when no enclosure or jet rule applies. -/
structure Ops (α : Type) where
  rat : Rat → α
  pi : α
  param : Nat → α
  var : α
  add : α → α → α
  sub : α → α → α
  mul : α → α → α
  neg : α → α
  sq : α → α
  inv : α → Option α
  sqrt : α → Option α
  exp : α → α
  log1p : α → Option α
  tanh : α → α
  erf : α → α
  sin : α → Option α
  softplus : α → Option α
  atan : α → Option α
  abs : α → Option α
  sign : α → Option α

/-- The k-th entry of a list, `d` past its end. -/
def nth {α : Type} (d : α) : List α → Nat → α
  | [], _ => d
  | a :: _, 0 => a
  | _ :: l, k + 1 => nth d l k

/-- A complete binary tree of slots, the newest at the root. -/
inductive SlotTree (α : Type)
  | leaf (a : α)
  | node (a : α) (l r : SlotTree α)

/-- The evaluated slots, newest first, as complete trees with their sizes (Okasaki's skew-binary random-access list):
a push compares two sizes, and the slot d places back is O(log d) steps away, also in kernel reduction. -/
abbrev Slots (α : Type) := List (Nat × SlotTree α)

/-- Entry i (in preorder) of a tree of w slots (comparisons by truncated subtraction, which `dsimp` evaluates). -/
def SlotTree.get {α : Type} : SlotTree α → Nat → Nat → α
  | leaf a, _, _ => a
  | node a _ _, _, 0 => a
  | node _ l r, w, i + 1 => bif w / 2 - i == 0 then r.get (w / 2) (i - w / 2) else l.get (w / 2) i

namespace Slots

variable {α : Type}

/-- The slot d places back (`w - d = 0`: beyond the first tree), `x` past the oldest. -/
def get (x : α) : Slots α → Nat → α
  | [], _ => x
  | (w, t) :: ts, d => bif w - d == 0 then get x ts (d - w) else t.get w d

/-- Pushes a new slot. -/
def push (a : α) : Slots α → Slots α
  | [] => [(1, .leaf a)]
  | [p] => [(1, .leaf a), p]
  | (w₁, t₁) :: (w₂, t₂) :: ts =>
    bif w₁ == w₂ then (2 * w₁ + 1, .node a t₁ t₂) :: ts
    else (1, .leaf a) :: (w₁, t₁) :: (w₂, t₂) :: ts

end Slots

namespace Ops

variable {α : Type}

/-- Slot i of the n slots `st`. -/
def slot (o : Ops α) (st : Slots α) (n i : Nat) : α := st.get o.var (n - 1 - i)

/-- The value of one instruction given the n earlier slots `st`. -/
def step (o : Ops α) (st : Slots α) (n : Nat) : Instr → Option α
  | .rat q => some (o.rat q)
  | .pi => some o.pi
  | .param i => some (o.param i)
  | .var => some o.var
  | .add i j => some (o.add (o.slot st n i) (o.slot st n j))
  | .sub i j => some (o.sub (o.slot st n i) (o.slot st n j))
  | .mul i j => some (o.mul (o.slot st n i) (o.slot st n j))
  | .neg i => some (o.neg (o.slot st n i))
  | .sq i => some (o.sq (o.slot st n i))
  | .inv i => o.inv (o.slot st n i)
  | .sqrt i => o.sqrt (o.slot st n i)
  | .exp i => some (o.exp (o.slot st n i))
  | .log1p i => o.log1p (o.slot st n i)
  | .tanh i => some (o.tanh (o.slot st n i))
  | .erf i => some (o.erf (o.slot st n i))
  | .sin i => o.sin (o.slot st n i)
  | .softplus i => o.softplus (o.slot st n i)
  | .atan i => o.atan (o.slot st n i)
  | .abs i => o.abs (o.slot st n i)
  | .sign i => o.sign (o.slot st n i)

/-- Runs a program, pushing each slot. -/
def run (o : Ops α) : List Instr → Slots α → Nat → Option (Slots α)
  | [], st, _ => some st
  | ins :: p, st, n => (o.step st n ins).bind fun a => o.run p (st.push a) (n + 1)

/-- The slots ks of a finished run of a program. -/
def outs (o : Ops α) (p : List Instr) (ks : List Nat) : Option (List α) :=
  (o.run p [] 0).map fun st => ks.map (o.slot st p.length)

end Ops

def Ival.abs (A : Ival) : Ival :=
  if A.pos then A else if A.neg.pos then A.neg else ⟨0, A.mag⟩

namespace Ival

/-- Log of a positive dyadic: check a Newton proposal against exp on both sides. -/
def logPt (n : Int) : Option Ival := do
  guard (0 < n)
  let y := n * pow2 (W - P)
  let guess := ((n.toNat.log2 : Int) - P) * 12786308645202655660
  let m := logNewton y 9 guess
  guard ((expPt (m - 4) P).hi ≤ y ∧ y ≤ (expPt (m + 4) P).lo)
  return ⟨m - 4, m + 4⟩

end Ival

def Ival.log1p (A : Ival) : Option Ival := do
  let B := Ival.one.add A
  let L ← Ival.logPt B.lo
  if B.lo = B.hi then return L
  let U ← Ival.logPt B.hi
  return ⟨L.lo, U.hi⟩

def Ival.sign (A : Ival) : Ival :=
  ⟨(ofInt A.lo.sign).lo, (ofInt A.hi.sign).hi⟩

/-- Interval values of the slots for parameters in `box` and x in `X`. -/
def ivalOps (box : List Ival) (X : Ival) : Ops Ival where
  rat q := Ival.ofRat q q
  pi := Ival.pi
  param i := nth Ival.zero box i
  var := X
  add := Ival.add
  sub := Ival.sub
  mul := Ival.mul
  neg := Ival.neg
  sq := Ival.sq
  inv A := bif A.invOk then some A.inv else none
  sqrt A := bif Ival.nonneg A.lo then some A.sqrt else none
  exp := Ival.exp
  log1p := Ival.log1p
  tanh := Ival.tanh
  erf := Ival.erf
  sin A := some A.sin
  softplus A := some A.softplus
  atan A := some A.atan
  abs A := some A.abs
  sign A := some A.sign

/-- Intervals for a value, its first derivative and half its second derivative. -/
structure IJ where
  v : Ival
  d1 : Ival
  d2 : Ival

namespace IJ

/-- A constant jet. -/
def const (C : Ival) : IJ := ⟨C, Ival.zero, Ival.zero⟩

/-- Both derivative enclosures are [0, 0] (the slot is constant on the input interval): the jet rules then skip
    the derivative products. -/
def isConst (A : IJ) : Bool :=
  Ival.nonneg A.d1.lo && Ival.nonneg (-A.d1.hi) && Ival.nonneg A.d2.lo && Ival.nonneg (-A.d2.hi)

/-- The jet of g ∘ a from enclosures G, G1, G2 of g, g′, g″/2 at a (G1, G2 are not evaluated for a constant a). -/
def comp (A : IJ) (G G1 G2 : Ival) : IJ :=
  bif A.isConst then ⟨G, Ival.zero, Ival.zero⟩
  else ⟨G, Ival.mul G1 A.d1, Ival.add (Ival.mul G1 A.d2) (Ival.mul G2 (Ival.sq A.d1))⟩

/-- ½. -/
def half : Ival := Ival.ofRat (1 / 2) (1 / 2)

/-- ⅛. -/
def eighth : Ival := Ival.ofRat (1 / 8) (1 / 8)

end IJ

/-- Interval jets of the slots for parameters in `box` and x in `X`. -/
def jetIOps (box : List Ival) (X : Ival) : Ops IJ where
  rat q := IJ.const (Ival.ofRat q q)
  pi := IJ.const Ival.pi
  param i := IJ.const (nth Ival.zero box i)
  var := ⟨X, Ival.one, Ival.zero⟩
  add A B := ⟨A.v.add B.v, A.d1.add B.d1, A.d2.add B.d2⟩
  sub A B := ⟨A.v.sub B.v, A.d1.sub B.d1, A.d2.sub B.d2⟩
  mul A B := bif A.isConst then ⟨A.v.mul B.v, A.v.mul B.d1, A.v.mul B.d2⟩
    else bif B.isConst then ⟨A.v.mul B.v, A.d1.mul B.v, A.d2.mul B.v⟩
    else ⟨A.v.mul B.v, (A.v.mul B.d1).add (A.d1.mul B.v), ((A.v.mul B.d2).add (A.d1.mul B.d1)).add (A.d2.mul B.v)⟩
  neg A := ⟨A.v.neg, A.d1.neg, A.d2.neg⟩
  sq A := ⟨A.v.sq, (A.v.mul A.d1).mulNat 2, ((A.v.mul A.d2).mulNat 2).add A.d1.sq⟩
  inv A := bif A.v.invOk then some (A.comp A.v.inv A.v.inv.sq.neg (A.v.inv.mul A.v.inv.sq)) else none
  sqrt A := bif A.v.pos && A.v.sqrt.invOk then
      some (A.comp A.v.sqrt (IJ.half.mul A.v.sqrt.inv) (IJ.eighth.mul (A.v.inv.mul A.v.sqrt.inv)).neg)
    else none
  exp A := A.comp A.v.exp A.v.exp (A.v.exp.mul IJ.half)
  log1p A := A.v.log1p.map fun L =>
    let R := (Ival.one.add A.v).inv
    A.comp L R (IJ.half.mul R.sq).neg
  tanh A := A.comp A.v.tanh (Ival.one.sub A.v.tanh.sq) (A.v.tanh.mul (Ival.one.sub A.v.tanh.sq)).neg
  erf A := A.comp A.v.erf (Ival.erfC.mul A.v.sq.neg.exp) (A.v.mul (Ival.erfC.mul A.v.sq.neg.exp)).neg
  sin A := some (A.comp A.v.sin A.v.cos (A.v.sin.mul IJ.half).neg)
  -- softplus′ = σ = (1 + tanh(x/2))/2, σ′ = σ(1 − σ)
  softplus A :=
    let S := IJ.half.mul (Ival.one.add (IJ.half.mul A.v).tanh)
    some (A.comp A.v.softplus S ((S.mul (Ival.one.sub S)).mul IJ.half))
  -- atan′ = 1/(1 + x²), atan″/2 = −x/(1 + x²)²
  atan A :=
    let D := Ival.one.add A.v.sq
    bif D.invOk then some (A.comp A.v.atan D.inv (A.v.mul D.inv.sq).neg) else none
  -- No smoothness claim even when zero is an endpoint.
  abs A := bif A.v.invOk then some (A.comp A.v.abs A.v.sign Ival.zero) else none
  sign A := bif A.v.invOk then some (A.comp A.v.sign Ival.zero Ival.zero) else none

end TensorEngine.Core.Interval

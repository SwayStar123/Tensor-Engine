/- Scalar abstraction of labelled terms. Strict inequalities are uniform floors. Except for
   constants and nonempty sums we drop strictness on rounding, including on squaring. -/
namespace TensorEngine.Core.Scalar

structure Sign where
  nn : Bool := false
  np : Bool := false
  pos : Bool := false
  neg : Bool := false
  deriving Inhabited

def zero : Sign := { nn := true, np := true }
def positive : Sign := { nn := true, pos := true }
def negative : Sign := { np := true, neg := true }
def Sign.nonzero (a : Sign) := a.pos || a.neg

def Sign.flip (a : Sign) : Sign := ⟨a.np, a.nn, a.neg, a.pos⟩

def Sign.add (a b : Sign) : Sign :=
  ⟨a.nn && b.nn, a.np && b.np, (a.pos && b.nn) || (b.pos && a.nn),
    (a.neg && b.np) || (b.neg && a.np)⟩

def Sign.mul (a b : Sign) : Sign :=
  { nn := (a.nn && b.nn) || (a.np && b.np), np := (a.nn && b.np) || (a.np && b.nn) }

def Sign.join (a b : Sign) : Sign :=
  ⟨a.nn && b.nn, a.np && b.np, a.pos && b.pos, a.neg && b.neg⟩

/-- Literal conversion format. Without a dtype the narrowest exponent range wins. -/
inductive Precision
  | exact | half | brain | single | double
  deriving BEq

def Precision.halfUlp : Precision → Rat
  | .exact => 0
  | .half => 1 / 2^25
  | .brain => 1 / 2^134
  | .single => 1 / 2^150
  | .double => 1 / 2^1075

/-- The tie rounds to zero. A smaller positive addend still precludes a negative floor. -/
def literal (p : Precision) (x : Rat) : Sign :=
  ⟨decide (0 ≤ x), decide (x ≤ 0), decide (p.halfUlp < x), decide (x < -p.halfUlp)⟩

structure Range where
  sign : Sign := {}
  finite : Bool := true
  masked : Bool := false
  bounds : Option (Int × Int) := none
  deriving Inhabited

def unknown : Range := { finite := false }

def activation (fn : String) (x : Range) : Range :=
  let near := x.sign.nn || x.bounds.any (fun b => decide (-6 ≤ b.1))
  let nn : Sign := { nn := true }
  let gate := if near then positive else nn
  match fn with
  | "bounded_decay" => { sign := positive, bounds := some (0, 1) }
  | "sigmoid" => { sign := gate, bounds := some (0, 1) }
  | "exp" | "softplus" | "sqrt_softplus" => { sign := gate }
  | "hardsigmoid" => { sign := nn, bounds := some (0, 1) }
  | "relu6" => { sign := nn, bounds := some (0, 6) }
  | "relu" | "abs" | "sq" => { sign := { nn with np := x.sign.nn && x.sign.np } }
  | "sqrt" => { sign := { nn := x.sign.nn, np := x.sign.nn && x.sign.np, pos := x.sign.pos }, finite := x.sign.nn }
  | "sin" | "tanh" => { bounds := some (-1, 1) }
  | "neg" => { sign := x.sign.flip }
  | "identity" => x
  | "gelu" | "gelu_tanh" | "silu" | "hardswish" | "leaky_relu" => {}
  | _ => unknown

/-- Uniform pieces, including endpoints. Interior values elsewhere are not evaluated. -/
def flat (fn : String) (x : Rat) : Option Rat :=
  match fn with
  | "relu" => if x ≤ 0 then some 0 else none
  | "relu6" => if x ≤ 0 then some 0 else if 6 ≤ x then some 6 else none
  | "hardsigmoid" => if x ≤ -3 then some 0 else if 3 ≤ x then some 1 else none
  | "hardswish" => if x ≤ -3 then some 0 else none
  | _ => none

/-- A positive, non-empty selection can lose strictness entrywise, but not in its sum. -/
structure Selection where
  axis : Nat
  chosen : Sign

/-- Shape of a normalising expression. Indices name shared nodes in the DAG. -/
inductive Form
  | other
  | fixed
  | square (source : Nat)
  | statistic (source : Nat) (rms : Bool)
  | shifted (source : Nat) (rms floor : Bool)
  | inverse (source : Nat) (rms : Bool)
  | normalized
  | selector (axis : Nat)
  | selected (s : Selection)
  deriving Inhabited

structure Fact where
  range : Range := {}
  form : Form := .other
  safe : Bool := true
  floor : Option Bool := none
  dominated : Bool := false
  keeps : Bool := false
  deriving Inhabited

def top : Fact := { range := unknown, safe := false }

def Fact.sign (x : Fact) := x.range.sign

def combine (x y : Fact) : Fact :=
  { safe := x.safe && y.safe, floor := x.floor.or y.floor, dominated := x.dominated || y.dominated }

def product (i j : Nat) (x y : Fact) : Fact :=
  let form := match x.form, y.form with
    | .selector a, _ => Form.selected ⟨a, y.sign⟩
    | _, .selector a => .selected ⟨a, x.sign⟩
    | _, .inverse k true => if k == i && x.keeps then .normalized else .other
    | .inverse k true, _ => if k == j && y.keeps then .normalized else .other
    | .normalized, .fixed | .fixed, .normalized => .normalized
    | _, _ => .other
  { combine x y with form, range := ⟨x.sign.mul y.sign, x.range.finite && y.range.finite, false, none⟩ }

def add (x y : Fact) (sub : Bool) : Fact :=
  let b := if sub then y.sign.flip else y.sign
  let form := match x.form with
    | .statistic k m => Form.shifted k m b.pos
    | _ => .other
  { combine x y with form, range := ⟨x.sign.add b, x.range.finite && y.range.finite, false, none⟩ }

def reduce (x : Fact) (axes : List Nat) (mean localOnly : Bool) (row : Option Sign) : Fact :=
  let form := match x.form with
    | .square k => Form.statistic k (mean && localOnly)
    | _ => .other
  let s := match x.form with
    | .selected sel => if axes == [sel.axis] then sel.chosen else x.sign
    | .square _ => row.getD x.sign
    | _ => x.sign
  { x with form, keeps := false, range := { sign := s, finite := x.range.finite } }

def reciprocalRoot (x : Fact) (statZero : Bool) : Fact :=
  let (form, floor) := match x.form with
    | .shifted k m f => (Form.inverse k m, some f)
    | _ => (.other, none)
  { x with
    form, floor, safe := x.safe && x.sign.pos, dominated := statZero && floor == some true,
    keeps := false, range := { sign := positive, finite := x.range.finite && x.sign.pos } }

def divide (x y : Fact) : Fact :=
  let safe := x.safe && y.safe && y.sign.nonzero
  { combine x y with
    safe,
    range := { sign := x.sign.mul y.sign, finite := x.range.finite && y.range.finite && safe } }

/-- A known row overrides its producer's sign. Endpoints are rounded in the execution dtype. -/
def rowSign (lo hi : Rat) : Sign :=
  ⟨decide (0 ≤ lo), decide (hi ≤ 0), decide (0 < lo), decide (hi < 0)⟩

/-- A centred statistic must exceed the kernel's rounding residue as well as zero. -/
def statisticSign (stat residue : Rat) : Sign :=
  if 0 < stat && residue < stat then positive else { nn := true }

end TensorEngine.Core.Scalar

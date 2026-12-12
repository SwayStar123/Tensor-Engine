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
  | .half => 1 / 2^25 + 1 / 2^49
  | .brain => 1 / 2^134 + 1 / 2^150
  | .single => 1 / 2^150
  | .double => 1 / 2^1075

/-- Include the half-step of the intermediate binary32 conversion at the half/bfloat tie. -/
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
  | "sqrt" | "sqrt0" => { sign := { nn := x.sign.nn, np := x.sign.nn && x.sign.np, pos := x.sign.pos }, finite := x.sign.nn }
  | "sin" | "cos" | "tanh" => { bounds := some (-1, 1) }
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

def uniformValues (fn : String) (values : List Rat) := values.mapM (flat fn)

/-- A positive, non-empty selection can lose strictness entrywise, but not in its sum. -/
structure Selection where
  axis : Nat
  source : Nat

/-- Shape of a normalising expression. Indices name shared nodes in the DAG. -/
inductive Form
  | other
  | fixed
  | literal (nonzero nonneg : Bool)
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
  raw : Bool := false
  zeroSlice : Bool := false
  deriving Inhabited

def top : Fact := { range := unknown, safe := false }

def Fact.sign (x : Fact) := x.range.sign

def combine (x y : Fact) : Fact :=
  { safe := x.safe && y.safe, floor := x.floor.or y.floor, dominated := x.dominated || y.dominated }

def product (i j : Nat) (x y : Fact) : Fact :=
  let form := match x.form, y.form with
    | .selector a, _ => Form.selected ⟨a, j⟩
    | _, .selector a => .selected ⟨a, i⟩
    | _, .inverse k true => if k == i && x.raw then .normalized else .other
    | .inverse k true, _ => if k == j && y.raw then .normalized else .other
    | .normalized, .fixed | .fixed, .normalized
    | .normalized, .literal true _ | .literal true _, .normalized => .normalized
    | _, _ => .other
  { combine x y with form, range := ⟨x.sign.mul y.sign, x.range.finite && y.range.finite, false, none⟩ }

def add (x y : Fact) (sub : Bool) : Fact :=
  let b := if sub then y.sign.flip else y.sign
  let form := match x.form, y.form with
    | .statistic k m, .literal _ true => Form.shifted k (m && !sub) b.pos
    | _, _ => .other
  { combine x y with form, range := ⟨x.sign.add b, x.range.finite && y.range.finite, false, none⟩ }

def Fact.hasZeroSlice (x : Fact) : Bool := x.zeroSlice || (x.sign.nn && x.sign.np)

def cat (x y : Fact) : Fact :=
  { combine x y with
    range := { sign := x.sign.join y.sign, finite := x.range.finite && y.range.finite }
    zeroSlice := x.hasZeroSlice || y.hasZeroSlice }

/-- A selected sum reduces a nonempty subrow of the unmasked operand. -/
def source (get : Nat → Fact) (i : Nat) (axes : List Nat) (groups : Nat) : Nat :=
  match (get i).form with
  | .selected sel => if groups == 1 && axes == [sel.axis] then sel.source else i
  | _ => i

def reduce (get : Nat → Fact) (i : Nat) (axes : List Nat) (mean localOnly : Bool) (groups : Nat) (row : Option Sign) : Fact :=
  let x := get i
  let base := get (source get i axes groups)
  let form := match x.form with
    | .square k => Form.statistic k (mean && localOnly)
    | _ => .other
  let s := match x.form with
    | .square _ => row.getD base.sign
    | _ => base.sign
  { x with form, raw := false, zeroSlice := false, range := { sign := s, finite := base.range.finite } }

def reciprocalRoot (x : Fact) (statZero : Bool) : Fact :=
  let (form, floor) := match x.form with
    | .shifted k m f => (Form.inverse k m, some f)
    | _ => (.other, none)
  { x with
    form, floor, safe := x.safe && x.sign.pos, dominated := statZero && floor == some true,
    raw := false, range := { sign := positive, finite := x.range.finite && x.sign.pos } }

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

/-- Per-entry execution with holes. For a contraction, annihilated means
    every product has a zero. For division, enabled is a proved guard. -/
inductive CellOp
  | eval | product | quotient | difference | selection | weights | guarded
  deriving BEq

inductive Take
  | unknown | value | zero | one
  deriving BEq

structure Evidence where
  complete : Bool
  enabled : Bool
  special : Bool
  single : Bool

def cell (k : CellOp) (v : Evidence) : Take :=
  let ordinary := if v.complete then Take.value else .unknown
  match k with
  | .eval => ordinary
  | .selection => if v.special then .zero else .unknown
  | .product | .difference => if v.enabled && v.special then .zero else ordinary
  | .quotient => if !v.enabled then .unknown else if v.special then .zero else ordinary
  | .weights =>
    if !v.enabled then .unknown
    else if v.special then .zero
    else if v.single then .one
    else ordinary
  | .guarded => if v.enabled then ordinary else .unknown

def evidenceAt (i : Nat) : Evidence :=
  ⟨i.testBit 0, i.testBit 1, i.testBit 2, i.testBit 3⟩

def cells (op : CellOp) : List Take := (List.range 16).map (fun i => cell op (evidenceAt i))
/-- Gain times row length is bounded below along every scaling axis. -/
def scaledFloor (s : Sign) (fixed positiveGain stable : Bool) : Sign :=
  { nn := fixed && positiveGain && s.nn, pos := fixed && positiveGain && stable && s.pos }

def multiplicities (ns : List Nat) : Bool × Bool :=
  (ns.any (fun n => decide (1 < n)), ns.all (fun n => n % 2 == 0))

/-- A window starts at start-padding. Even on the left edge a real tap
    lands in it if the dilation fits and the final tap reaches the input. -/
def taps (padding dilation width lower : Nat) : Bool :=
  decide (0 < dilation ∧ 0 < width ∧ padding ≤ (width-1)*dilation ∧ (padding = 0 ∨ dilation ≤ lower))

end TensorEngine.Core.Scalar

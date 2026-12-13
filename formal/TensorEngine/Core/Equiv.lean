/- Actions on a labelled term. Node data elided by the read projection is sent in node order.
   The sign projection runs Support on one generator at a time: an arbitrary many-source
   parity need not enumerate the span of all the sources. -/
import TensorEngine.Core.Support
import TensorEngine.Core.Term

namespace TensorEngine.Core.Equiv

open Term

structure Detail where
  tag : String := ""
  groups : Nat := 1
  extents : List Nat := []
  widths : List Nat := []
  values : Array Rat := #[]
  sides : List String := []
  axes : Bool := false
  rank : Nat := 0
  coefficient : Option Rat := none
  fixedPower : Bool := false
  deriving Inhabited

/-- Count laws are interned together, including the two counts seen by a pairwise use. -/
structure Counts where
  ids : Array Nat
  growth : Array Bool
  queries : Nat
  keys : Nat
  explicitKey : Bool
  deriving Inhabited

structure Program where
  t : Term
  xs : List Dims
  y : Dims
  param : Bool
  detail : Array Detail
  counts : Counts
  facts : List String

def nonpositive : Size → Bool
  | .lit n => n ≤ 0
  | .round _ q => q ≤ 0
  | _ => false

/-- A crop with no positive padding never reads the fill, whatever its value. -/
def Program.tag (p : Program) (i : Nat) : String := Id.run do
  let tag := (p.detail.getD i {}).tag
  if tag == "fill" || tag == "infinity" then
    if let .move _ [(_,_,.affine _ _ frames)] := node p.t i then
      if frames.all fun f => nonpositive f.lo && nonpositive f.hi then return "_"
  return tag

def Program.storage (p : Program) := p.t.labels.any (·.sort == .storage)

/-- A slice whose domain was not recorded has no coordinate witness. -/
def Program.unplaced (p : Program) := p.detail.any (·.tag == "unplaced")

def Program.count (p : Program) := p.xs.length + p.param.toNat

def Program.grows (p : Program) (l : Nat) := p.counts.growth.getD l false

def Program.feature (p : Program) (l : Nat) := (labelOf p.t l).sort == .feature

def Program.labels (p : Program) (n : Nat) := (node p.t n).labels

def Program.bound (p : Program) (n : Nat) : List Nat :=
  let x := node p.t n
  ((x.operands.flatMap p.labels).filter fun l => !x.labels.contains l).eraseDups

def Program.slot (p : Program) (i : Nat) : Option Nat :=
  match node p.t i with
  | .input j _ => some j
  | _ => if p.tag i == "param" then some p.xs.length else none

/-- The suffix of the storage shape is broadcast against the named labels.
    All digits of a packed axis use the same test. -/
def Detail.constantAt (d : Detail) (slot : Nat) : Bool := Id.run do
  if d.tag != "literal" || d.values.isEmpty then return false
  let mut k := slot
  let mut axis := 0
  for width in d.widths do
    if k < width then break
    axis := axis + 1
    k := k - width
  let fromEnd := d.widths.length - axis
  if fromEnd == 0 then return false
  if fromEnd > d.extents.length then return true
  let extents := d.extents.reverse
  let step := (extents.take (fromEnd - 1)).prod
  let n := extents.getD (fromEnd - 1) 0
  if n == 0 || step == 0 then return false
  return (List.range d.values.size).all fun j =>
    d.values.getD j 0 == d.values.getD (j - (j / step % n) * step) 0

def varies (p : Program) (i l : Nat) : Bool :=
  let ls := p.labels i
  ls.contains l && !(p.detail.getD i {}).constantAt (ls.idxOf l)

inductive Sign where
  | zero | even | odd | unknown
  deriving DecidableEq, Inhabited

namespace Sign

open Support

def classify (cs : List Nat) : Sign :=
  match cs with
  | [] => .zero
  | [0] => .even
  | [1] => .odd
  | _ => .unknown

/-- Slot zero of the support program carries the generator itself. A mixed input can
    be any function of it, a zero is the zero polynomial. -/
def source : Sign → Instr
  | .zero => .num 0
  | .even => .const
  | .odd => .gen 0
  | .unknown => .map [0]

structure Code where
  st : State := []
  ops : List Instr := []
  refs : Array Nat := #[]
  sound : run ops.reverse = .ok st

def Code.ref (c : Code) (i : Nat) := c.refs.getD i 0

def Code.sign (c : Code) (i : Nat) := classify (supportAt c.st (c.ref i))

def emit (ins : Instr) : StateT Code (Except String) Nat := do
  let c ← get
  match h : step c.st ins with
  | .error msg => throw msg
  | .ok st =>
    have prev := c.sound
    have valid : run (ins :: c.ops).reverse = .ok st := by
      unfold run at prev
      rw [List.reverse_cons, run, List.foldlM_append, prev]
      simp [bind, Except.bind, h, pure, Except.pure]
    set { c with st, ops := ins :: c.ops, sound := valid }
    return c.st.length

def linear (a : Nat) : StateT Code (Except String) Nat := do
  let one ← emit (.num 1)
  emit (.bil a one)

def unary (c : Code) (f : String) (i : Nat) : Instr :=
  let a := c.ref i
  if ["identity", "neg"].contains f then .lin [(if f == "neg" then -1 else 1, a)]
  else if c.sign i == .odd then
    if ["sin", "tanh"].contains f then .odd 1 [a]
    else if ["abs", "cos"].contains f then .even 1 [a]
    else .map [a]
  else .map [a]

def project (p : Program) (inputs : Array Sign) (state : Sign) (i : Nat) :
    StateT Code (Except String) Nat := do
  let c ← get
  if let some j := p.slot i then return ← emit (source (inputs.getD j .unknown))
  let tag := p.tag i
  let x := node p.t i
  let args := x.operands.map c.ref
  match x with
  | .slot _ =>
    for r in p.t.nodes do
      if let .recur _ ins s at_ .. := r then
        if s == i then return ← emit (source state)
        for (u, a) in at_.zip ins do
          if u == i then return ← linear (c.ref a)
    emit (source .unknown)
  | .recur _ _ _ _ _ out => linear (c.ref out)
  | .fold _ a _ | .stop _ a => pure (c.ref a)
  | .ein _ [a, b] => emit (.bil (c.ref a) (c.ref b))
  | .ein _ [a] => linear (c.ref a)
  | .red _ _ a _ =>
    if tag == "sum" || tag == "mean" then linear (c.ref a) else emit (.map args)
  | .move _ _ =>
    let parts ← args.mapM linear
    let parts ← if ["fill", "infinity"].contains tag then do pure ((← emit .const) :: parts) else pure parts
    emit (.lin (parts.map (1, ·)))
  | .co _ "add" [a,b] => emit (.lin [(1, c.ref a), (1, c.ref b)])
  | .co _ "sub" [a,b] => emit (.lin [(1, c.ref a), (-1, c.ref b)])
  | .co _ "mul" [a,b] => emit (.mul (c.ref a) (c.ref b))
  | .co _ "sq" [a] => emit (.mul (c.ref a) (c.ref a))
  | .co _ "div" [a,b] =>
    let u ← emit (if c.sign b == .odd then .odd 1 [c.ref b] else .map [c.ref b])
    emit (.mul (c.ref a) u)
  | .co _ "where" [g,a,b] =>
    let f ← emit (.map [c.ref g])
    let h ← emit (.map [c.ref g])
    let l ← emit (.mul f (c.ref a))
    let r ← emit (.mul h (c.ref b))
    emit (.lin [(1,l), (1,r)])
  | .co _ f [a] => emit (unary c f a)
  | .co .. | .sel .. | .ein .. | .opaque .. => emit (.map args)
  | _ => emit (if tag == "zero" then .num 0 else .const)

/-- Unroll the body symbolically once. A proposed state character must be inductive;
    zero is a valid starting state for either character. -/
def compile (p : Program) (inputs : Array Sign) (state : Sign) : Except String Code := do
  let build : StateT Code (Except String) Unit := do
    let _ ← emit (.gen 0)
    for i in [:p.t.nodes.size] do
      let k ← project p inputs state i
      modify fun c => { c with refs := c.refs.push k }
  let (_, c) ← build.run { sound := rfl }
  return c

def closed (p : Program) (c : Code) (s : Sign) : Bool :=
  p.t.nodes.toList.all fun x => match x with
    | .recur _ _ _ _ nx _ => s == .unknown || c.sign nx == s || c.sign nx == .zero
    | _ => true

structure Witness (p : Program) (inputs : Array Sign) where
  state : Sign
  code : Code
  built : compile p inputs state = .ok code
  inductiveStep : closed p code state = true

def witness (p : Program) (inputs : Array Sign) : Option (Witness p inputs) := Id.run do
  for s in [Sign.even, .odd, .unknown] do
    match h : compile p inputs s with
    | .error _ => pure ()
    | .ok c =>
      if hc : closed p c s then return some ⟨s,c,h,hc⟩
  return none

def result (p : Program) (inputs : Array Sign) : Sign :=
  match witness p inputs with
  | none => .unknown
  | some w => w.code.sign p.t.root

def oddSlots (p : Program) : List Nat :=
  (List.range p.count).filter fun j =>
    result p ((Array.replicate p.count .even).set! j .odd) == .odd

end Sign
end TensorEngine.Core.Equiv

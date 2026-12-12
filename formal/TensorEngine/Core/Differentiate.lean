/- Differentiate a Gaussian integrand in its variable, then check the emitted program by symbolic replay.
   Soundness: Proofs/Core/Differentiate.lean. -/
import TensorEngine.Core.Program

namespace TensorEngine.Core.Interval

/-- Slot expressions. No abs: we require differentiability everywhere. -/
inductive Form
  | rat (q : Rat)
  | pi
  | param (i : Nat)
  | var
  | add (a b : Form)
  | sub (a b : Form)
  | mul (a b : Form)
  | neg (a : Form)
  | sq (a : Form)
  | inv (a : Form)
  | sqrt (a : Form)
  | exp (a : Form)
  | tanh (a : Form)
  | erf (a : Form)
  | sin (a : Form)
  | softplus (a : Form)
  deriving DecidableEq

def formOps : Ops Form where
  rat := .rat
  pi := .pi
  param := .param
  var := .var
  add := .add
  sub := .sub
  mul := .mul
  neg := .neg
  abs _ := none
  sq := .sq
  inv a := some (.inv a)
  sqrt a := some (.sqrt a)
  exp := .exp
  tanh := .tanh
  erf := .erf
  sin a := some (.sin a)
  softplus a := some (.softplus a)

namespace Form

/-- Independent of the variable, even at a singularity of inv or sqrt. -/
def fixed : Form → Bool
  | .var => false
  | .rat _ | .pi | .param _ => true
  | .add a b | .sub a b | .mul a b => a.fixed && b.fixed
  | .neg a | .sq a | .inv a | .sqrt a | .exp a | .tanh a | .erf a | .sin a | .softplus a => a.fixed

/-- Forward differentiation. The growth algebra only admits constant denominators. -/
def diff : Form → Option Form
  | .var => some (.rat 1)
  | .rat _ | .pi | .param _ => some (.rat 0)
  | .add a b => do return .add (← a.diff) (← b.diff)
  | .sub a b => do return .sub (← a.diff) (← b.diff)
  | .mul a b => do return .add (.mul (← a.diff) b) (.mul a (← b.diff))
  | .neg a => do return .neg (← a.diff)
  | .sq a => do return .mul (.mul (.rat 2) a) (← a.diff)
  | .inv a | .sqrt a => if a.fixed then some (.rat 0) else none
  | .exp a => do return .mul (.exp a) (← a.diff)
  | .tanh a => do return .mul (.sub (.rat 1) (.sq (.tanh a))) (← a.diff)
  | .erf a => do return .mul (.mul (.mul (.rat 2) (.inv (.sqrt .pi))) (.exp (.neg (.sq a)))) (← a.diff)
  | .sin a => do return .mul (.sin (.add a (.mul .pi (.rat (1 / 2))))) (← a.diff)
  | .softplus a => do
    let half := rat (1 / 2)
    return .mul (.mul half (.add (.rat 1) (.tanh (.mul half a)))) (← a.diff)

/-- Substitute r·x for x after differentiating, so the factor in a backward map is f′(r·x), not r f′(r·x). -/
def scale (r : Rat) : Form → Form
  | .var => .mul (.rat r) .var
  | .rat q => .rat q
  | .pi => .pi
  | .param i => .param i
  | .add a b => .add (a.scale r) (b.scale r)
  | .sub a b => .sub (a.scale r) (b.scale r)
  | .mul a b => .mul (a.scale r) (b.scale r)
  | .neg a => .neg (a.scale r)
  | .sq a => .sq (a.scale r)
  | .inv a => .inv (a.scale r)
  | .sqrt a => .sqrt (a.scale r)
  | .exp a => .exp (a.scale r)
  | .tanh a => .tanh (a.scale r)
  | .erf a => .erf (a.scale r)
  | .sin a => .sin (a.scale r)
  | .softplus a => .softplus (a.scale r)

/-- Emit shared subexpressions once. Slot numbers are checked by replay in formOps. -/
abbrev Code := List (Form × Nat × Instr)

def emit (f : Form) : StateM Code Nat := do
  if let some (_, i, _) := (← get).find? (fun p => decide (p.1 = f)) then return i
  let op ← match f with
    | .rat q => pure (Instr.rat q)
    | .pi => pure .pi
    | .param i => pure (.param i)
    | .var => pure .var
    | .add a b => pure (.add (← a.emit) (← b.emit))
    | .sub a b => pure (.sub (← a.emit) (← b.emit))
    | .mul a b => pure (.mul (← a.emit) (← b.emit))
    | .neg a => pure (.neg (← a.emit))
    | .sq a => pure (.sq (← a.emit))
    | .inv a => pure (.inv (← a.emit))
    | .sqrt a => pure (.sqrt (← a.emit))
    | .exp a => pure (.exp (← a.emit))
    | .tanh a => pure (.tanh (← a.emit))
    | .erf a => pure (.erf (← a.emit))
    | .sin a => pure (.sin (← a.emit))
    | .softplus a => pure (.softplus (← a.emit))
  let i := (← get).length
  modify ((f, i, op) :: ·)
  return i

end Form

def expression (p : List Instr) (k : Nat) : Option Form :=
  (formOps.run p [] 0).map fun st => formOps.slot st p.length k

/-- A new straight-line program and slot computing the derivative of slot k at r·x, or a refusal. -/
def differentiate (p : List Instr) (k : Nat) (r : Rat) : Option (List Instr × Nat) := do
  let d ← (← expression p k).diff
  let (j, code) := (d.scale r).emit.run []
  let q := code.reverse.map (·.2.2)
  if expression q j = some (d.scale r) then some (q, j) else none

end TensorEngine.Core.Interval

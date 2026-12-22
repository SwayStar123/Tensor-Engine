/- Scalar-map projection. Keep references as indices; no reconstruction of expression
   trees. Each instruction consumes only the summaries of its immediate operands. -/
import TensorEngine.Core.Protocol

namespace TensorEngine.Core.ScalarMap

inductive Op
  | input (slot : Nat)
  | literal (q : Rat)
  | fac
  | act (slot : Nat)
  | stop (i : Nat)
  | neg (i : Nat)
  | sq (i : Nat)
  | add (i j : Nat)
  | sub (i j : Nat)
  | mul (i j : Nat)
  | other (args : List Nat)

structure Algebra (α : Type) where
  input : Nat → α
  literal : Rat → α
  fac : α
  act : Nat → α
  stop : α → α
  add : α → α → α
  mul : α → α → α
  other : Nat → α → α → α

def step {α} (a : Algebra α) (st : Array α) (op : Op) : α :=
  let get := fun (i : Nat) => st[i]?.getD (a.literal 0)
  let neg := fun x => a.mul (a.literal (-1)) x
  match op with
  | .input i => a.input i
  | .literal q => a.literal q
  | .fac => a.fac
  | .act i => a.act i
  | .stop i => a.stop (get i)
  | .neg i => neg (get i)
  | .sq i => a.mul (get i) (get i)
  | .add i j => a.add (get i) (get j)
  | .sub i j => a.add (get i) (neg (get j))
  | .mul i j => a.mul (get i) (get j)
  | .other args =>
    let z := a.literal 0
    args.foldl (fun x i => a.other st.size x (get i)) (a.other st.size z z)

def runDAG {α} (alg : Algebra α) (ops : List Op) : Array α :=
  ops.foldl (fun st op => st.push (step alg st op)) #[]

inductive Form
  | input (slot : Nat)
  | literal (q : Rat)
  | fac
  | times (slot : Nat) (literal : Option Rat)
  | other

def product : Form → Form → Form
  | .input i, .fac | .fac, .input i => .times i none
  | .input i, .literal q | .literal q, .input i => .times i (some q)
  | _, _ => .other

structure Facts where
  degree : Option Nat := some 0  -- only zero or one; higher powers and internal uses are unknown
  scalar : Bool := true
  plain : Bool := true           -- scalar even without a value for Fac
  form : Form := .other

def fixed (x y : Facts) : Option Nat :=
  if x.degree == some 0 && y.degree == some 0 then some 0 else none

def analyze : Algebra Facts where
  input i := { form := .input i }
  literal q := { form := .literal q }
  act _ := {}
  fac := { degree := some 1, plain := false, form := .fac }
  stop x := { x with degree := fixed x x, form := .other }
  add x y := ⟨fixed x y, x.scalar && y.scalar, x.plain && y.plain, .other⟩
  mul x y :=
    let d := if x.degree == some 0 then y.degree else if y.degree == some 0 then x.degree else none
    ⟨d, x.scalar && y.scalar, x.plain && y.plain, product x.form y.form⟩
  other _ x y := ⟨fixed x y, false, false, .other⟩

def scalar (fixed : Bool) (x : Facts) : Bool := if fixed then x.scalar else x.plain

/-- Slot, coefficient, and whether to attach the op's monomial. Zero needs no solved power. -/
def multiple (base : Rat) (known : Bool) (x : Facts) : Option (Nat × Rat × Bool) :=
  match x.form with
  | .times i none =>
    if base == 0 then some (i, 0, false) else if known then some (i, base, true) else none
  | .times i (some q) => some (i, q, false)
  | _ => none

open Protocol

def node (size : Nat) : Parser Op := do
  let arg : Parser Nat := do
    let i ← nat
    if i ≥ size then throw "bad scalar reference"
    return i
  match ← token with
  | "in" => .input <$> nat
  | "act" => .act <$> nat
  | "lit" => .literal <$> rat
  | "fac" => return .fac
  | "stop" => .stop <$> arg
  | "add" => .add <$> arg <*> arg
  | "sub" => .sub <$> arg <*> arg
  | "neg" => .neg <$> arg
  | "mul" => .mul <$> arg <*> arg
  | "sq" => .sq <$> arg
  | "other" => .other <$> repeatP arg (← nat)
  | t => throw s!"unknown scalar map instruction {t}"

def bit (b : Bool) : String := if b then "1" else "0"

def run : Parser String := do
  let base ← rat
  let known ← flag
  let unit ← flag
  let ops ← (List.range (← nat)).mapM node
  if !(← get).isEmpty then throw "trailing input"
  let some x := (runDAG analyze ops).back? | throw "empty scalar map"
  let coefficient := match multiple base known x with
    | some (i, q, power) => s!"{i} {q.num}/{q.den} {bit power}"
    | none => "_"
  return " ".intercalate [bit (x.degree == some 1), bit (scalar true x),
    bit (scalar (unit || base == 0) x), coefficient]

end TensorEngine.Core.ScalarMap
